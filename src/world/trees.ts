import { readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { Kind, leafy, woody } from './cells.ts';
import { GROVE, heightOf, treeAt as groveTreeAt, treeOf, trunkOf } from './land.ts';
import { crownOf, FULL, TOP_SHIFT, type Library, type Recipes } from './recipes.ts';
import type { Terrain } from '../terrain/terrain.ts';

const ASKED = 128;
const CELLS = 2048;
/** Horizontal and vertical query bounds for generated firs and birches */
const GROVE_REACH = 7;
const GROVE_TOP = 24;

/** under is the shaped column. word is the packed recipe returned by recipes.treeAt */
export type Found = { trunk: readonly [x: number, z: number]; under: number; word: number };

/**
 * A recipe tree's run under a cell thick, as the world's twigs draw it: its box in world cells,
 * its kind, whether it stands at any distance, as the wood carrying a mass or a palm's does, and
 * whether it is the tree's stem rather than a branch off it
 */
export type Twig = {
  readonly low: readonly [x: number, y: number, z: number];
  readonly high: readonly [x: number, y: number, z: number];
  readonly kind: number;
  readonly carries: boolean;
  readonly stem: boolean;
};

/** Trunk layers start at the foot and end at the first layer without wood; a recipe tree's thin wood is its `twigs` */
export type LandTree = {
  trunk: readonly [x: number, z: number];
  foot: readonly [x: number, y: number, z: number];
  low: readonly [x: number, y: number, z: number];
  high: readonly [x: number, y: number, z: number];
  layers: (readonly [x: number, y: number, z: number])[][];
  kindAt(x: number, y: number, z: number): number;
  cells: Map<number, number>;
  twigs?: readonly Twig[];
};

type Get = (x: number, y: number, z: number) => number;

export const keyOf = (x: number, y: number, z: number) => ((x + 32768) * 65536 + z + 32768) * 4096 + y + 1024;
export const cellOf = (key: number) => {
  const y = (key % 4096) - 1024;
  const xz = Math.floor(key / 4096);
  return [Math.floor(xz / 65536) - 32768, y, (xz % 65536) - 32768] as const;
};

/** Keep the CPU inverse transform in sync with recipes.unturned */
function unturned(x: number, z: number, turn: number) {
  for (let k = 0; k < (turn & 3); k++) [x, z] = [z, -x];
  return [(turn & 4) !== 0 ? -x : x, z] as const;
}

/** A tree's trunk from its wood: the layers from its foot up, each with wood, to the first without */
function layersOf(foot: readonly [number, number, number], cells: Map<number, number>) {
  const layers: (readonly [number, number, number])[][] = [];
  for (const [key, kind] of cells) {
    const cell = cellOf(key);
    if (cell[1] >= foot[1] && !leafy(kind)) (layers[cell[1] - foot[1]] ??= []).push(cell);
  }
  const first = layers.findIndex((layer) => layer !== undefined);
  if (first < 0) return [];
  const end = layers.findIndex((layer, rise) => rise > first && layer === undefined);
  return layers.slice(first, end < 0 ? layers.length : end);
}

function treeFrom(
  found: Found,
  cells: Map<number, number>,
  low: readonly [number, number, number],
  high: readonly [number, number, number],
): LandTree {
  const foot = [found.trunk[0], heightOf(found.under), found.trunk[1]] as const;
  return { trunk: found.trunk, foot, low, high, layers: layersOf(foot, cells), kindAt: (x, y, z) => cells.get(keyOf(x, y, z)) ?? 0, cells };
}

/** Keep in sync with recipes.turnedBounds: the mirror first, then quarter-turns about the foot cell's centre */
function turnedBounds(low: ArrayLike<number>, high: ArrayLike<number>, turn: number) {
  let a = [low[0]!, low[1]!, low[2]!];
  let b = [high[0]!, high[1]!, high[2]!];
  if ((turn & 4) !== 0)
    [a, b] = [
      [1 - b[0]!, a[1]!, a[2]!],
      [1 - a[0]!, b[1]!, b[2]!],
    ];
  for (let k = 0; k < (turn & 3); k++)
    [a, b] = [
      [1 - b[2]!, a[1]!, a[0]!],
      [1 - a[2]!, b[1]!, b[0]!],
    ];
  return [a, b] as const;
}

/** A recipe tree's thin runs where the world's twigs draw them, those carrying a mass and a palm's all marked to stand at any distance */
function twigsOf(library: Library, word: number, foot: readonly [number, number, number]): Twig[] {
  const row = library.templateRows[word & 0xff]!;
  const turn = (word >>> 8) & 7;
  const fronds = crownOf(word) === Kind.frond;
  const twigs: Twig[] = [];
  for (let n = 0; n < row.runs.y; n++) {
    const run = library.runRows[row.runs.x + n]!;
    if (run.radius >= FULL) continue;
    const [a, b] = turnedBounds(run.low as ArrayLike<number>, run.high as ArrayLike<number>, turn);
    twigs.push({
      low: [foot[0] + a[0]!, foot[1] + a[1]!, foot[2] + a[2]!],
      high: [foot[0] + b[0]!, foot[1] + b[1]!, foot[2] + b[2]!],
      kind: run.kind,
      carries: fronds || n < row.boxed,
      stem: library.stems[row.runs.x + n]!,
    });
  }
  return twigs;
}

/** Decode the same stamp and dents as recipes.kindIn so CPU cuts match the GPU tree */
function recipeTreeOf(library: Library, found: Found): LandTree | undefined {
  if (found.word === 0) return undefined;
  const [tx, tz] = found.trunk;
  const footY = heightOf(found.under);
  const word = found.word & ((1 << TOP_SHIFT) - 1);
  const [turn, leaves] = [(word >>> 8) & 7, (word >>> 11) & 0x1f];
  const row = library.templateRows[word & 0xff]!;
  const size = [row.high.x - row.low.x, row.high.z - row.low.z];
  const reach = Math.max(-row.low.x, row.high.x, -row.low.z, row.high.z);
  const cells = new Map<number, number>();
  for (let y = row.low.y; y < row.high.y; y++) {
    for (let dz = -reach; dz <= reach; dz++) {
      for (let dx = -reach; dx <= reach; dx++) {
        const [qx, qz] = unturned(dx, dz, turn);
        if (qx < row.low.x || qx >= row.high.x || qz < row.low.z || qz >= row.high.z) continue;
        const at = qx - row.low.x + size[0]! * (qz - row.low.z + size[1]! * (y - row.low.y));
        const code = (library.stamps[row.stamp + (at >>> 4)]! >>> ((at & 15) * 2)) & 3;
        if (code !== 0) cells.set(keyOf(tx + dx, footY + y, tz + dz), code === 1 ? row.wood : leaves);
      }
    }
  }
  const tree = treeFrom(found, cells, [tx - reach, footY + row.low.y, tz - reach], [tx + reach + 1, footY + row.high.y, tz + reach + 1]);
  return { ...tree, twigs: twigsOf(library, word, [tx, footY, tz]) };
}

/** Candidate cells include the trunk column and surviving cells of this species' leaf kind */
function groveCellsOf(found: Found, get: Get) {
  const tree = treeOf(found.under);
  if (found.word !== 0 || tree.tall === 0 || tree.leaf === Kind.leaf || tree.leaf === Kind.rust) return undefined;
  const [tx, tz] = found.trunk;
  const footY = heightOf(found.under);
  const low = [tx - GROVE_REACH, footY - 1, tz - GROVE_REACH] as const;
  const high = [tx + GROVE_REACH + 1, footY + GROVE_TOP, tz + GROVE_REACH + 1] as const;
  const keys: number[] = [];
  for (let y = low[1]; y < high[1]; y++) {
    for (let z = low[2]; z < high[2]; z++) {
      for (let x = low[0]; x < high[0]; x++) if ((x === tx && z === tz) || get(x, y, z) === tree.leaf) keys.push(keyOf(x, y, z));
    }
  }
  return { keys, low, high };
}

/**
 * Each trunk layer needs surviving wood and the lowest needs non-wood support. Return the
 * height of the first cut relative to the foot
 */
export function cutOf(tree: LandTree, get: (x: number, y: number, z: number) => number) {
  for (const [n, layer] of tree.layers.entries()) {
    const kept = layer.filter(([x, y, z]) => woody(get(x, y, z)));
    const rests = n > 0 || kept.some(([x, y, z]) => get(x, y - 1, z) !== Kind.air && !woody(get(x, y - 1, z)));
    if (!rests || kept.length === 0) return layer[0]![1] - tree.foot[1];
  }
  return undefined;
}

export const meet = (a: LandTree, b: LandTree) => [0, 1, 2].every((k) => a.low[k]! < b.high[k]! && b.low[k]! < a.high[k]!);

/** Batch requests up to size items with one dispatch in flight at a time */
function queueOf<I, O>(size: number, record: (frame: Frame, items: I[]) => Promise<O[]>) {
  const waiting: { items: readonly I[]; answer: (outs: O[]) => void; fail: (error: unknown) => void }[] = [];
  let flying = false;
  return {
    async ask(items: readonly I[]) {
      const parts = Array.from({ length: Math.ceil(items.length / size) }, (_, n) => items.slice(n * size, (n + 1) * size));
      return (
        await Promise.all(parts.map((part) => new Promise<O[]>((answer, fail) => waiting.push({ items: part, answer, fail }))))
      ).flat();
    },
    record(frame: Frame) {
      if (flying || waiting.length === 0) return;
      const taken: typeof waiting = [];
      let total = 0;
      while (waiting.length && total + waiting[0]!.items.length <= size) {
        taken.push(waiting.shift()!);
        total += taken.at(-1)!.items.length;
      }
      flying = true;
      record(
        frame,
        taken.flatMap((ask) => ask.items),
      ).then(
        (outs) => {
          flying = false;
          let n = 0;
          for (const ask of taken) ask.answer(outs.slice(n, (n += ask.items.length)));
        },
        (error) => {
          flying = false;
          for (const ask of taken) ask.fail(error);
        },
      );
    },
    destroy() {
      for (const ask of waiting.splice(0)) ask.fail(new Error('The trees were destroyed'));
    },
  };
}

export function create(root: TgpuRoot, terrain: Terrain, recipes: Recipes, library: Library) {
  const squares = root.createBuffer(d.arrayOf(d.vec2i, ASKED)).$usage('storage');
  const found = root.createBuffer(d.arrayOf(d.vec4i, ASKED)).$usage('storage');
  const count = root.createUniform(d.u32);
  const [square, out] = [squares.as('readonly'), found.as('mutable')];
  const askTrees = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= count.$) return;
      const trunk = trunkOf(square.$[id.x] * GROVE);
      const under = terrain.uneditedAt(trunk);
      out.$[id.x] = d.vec4i(trunk, under, recipes.treeAt(trunk, under).w);
    }),
  });
  const reply = readback.create(root, found, { bytes: true, decode: (bytes) => new Int32Array(bytes.slice(0)) });
  const squareWords = new Int32Array(ASKED * 2);
  const squaresAsked = queueOf<readonly [number, number], Found>(ASKED, (frame, asked) => {
    asked.forEach((square, n) => squareWords.set(square, n * 2));
    squares.write(squareWords.subarray(0, asked.length * 2));
    count.write(asked.length);
    const pass = frame.encoder.beginComputePass({ label: 'ask trees' });
    askTrees.with(pass).dispatchWorkgroups(Math.ceil(asked.length / 64));
    pass.end();
    const read = reply.next();
    reply.capture(frame);
    return read.then((words) =>
      asked.map((_, n) => ({
        trunk: [words[4 * n]!, words[4 * n + 1]!] as const,
        under: words[4 * n + 2]! >>> 0,
        word: words[4 * n + 3]! >>> 0,
      })),
    );
  });

  // Each cell query names its tree by index in groves
  const cellsIn = root.createBuffer(d.arrayOf(d.vec4i, CELLS)).$usage('storage');
  const grovesIn = root.createBuffer(d.arrayOf(d.vec4i, ASKED)).$usage('storage');
  const kindsOut = root.createBuffer(d.arrayOf(d.atomic(d.u32), CELLS / 4)).$usage('storage');
  const cellCount = root.createUniform(d.u32);
  const [cellAt, groveAt, kindsAt] = [cellsIn.as('readonly'), grovesIn.as('readonly'), kindsOut.as('mutable')];
  const growTrees = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= cellCount.$) return;
      const cell = cellAt.$[id.x];
      const grove = groveAt.$[cell.w];
      const kind = groveTreeAt(cell.xyz - grove.xwy, treeOf(d.u32(grove.z)), grove.xy);
      std.atomicOr(kindsAt.$[id.x >>> 2], kind << ((id.x & 3) * 8));
    }),
  });
  const kinds = readback.create(root, kindsOut, { bytes: true, decode: (bytes) => new Uint8Array(bytes.slice(0)) });
  const groveWords = new Int32Array(ASKED * 4);
  const cellWords = new Int32Array(CELLS * 4);
  const groveOf = new Map<Found, number>();
  const cellsAsked = queueOf<{ key: number; found: Found }, number>(CELLS, (frame, asked) => {
    groveOf.clear();
    asked.forEach(({ key, found }, n) => {
      let grove = groveOf.get(found);
      if (grove === undefined) {
        grove = groveOf.size;
        groveOf.set(found, grove);
        groveWords[grove * 4] = found.trunk[0];
        groveWords[grove * 4 + 1] = found.trunk[1];
        groveWords[grove * 4 + 2] = found.under;
        groveWords[grove * 4 + 3] = heightOf(found.under);
      }
      cellWords.set(cellOf(key), n * 4);
      cellWords[n * 4 + 3] = grove;
    });
    grovesIn.write(groveWords.subarray(0, groveOf.size * 4));
    cellsIn.write(cellWords.subarray(0, asked.length * 4));
    cellCount.write(asked.length);
    kindsOut.clear(frame.encoder);
    const pass = frame.encoder.beginComputePass({ label: 'grow grove trees' });
    growTrees.with(pass).dispatchWorkgroups(Math.ceil(asked.length / 64));
    pass.end();
    const read = kinds.next();
    kinds.capture(frame);
    return read.then((bytes) => [...bytes.subarray(0, asked.length)]);
  });
  const made = new Map<string, LandTree | undefined>();

  return {
    ask: (asked: readonly (readonly [sx: number, sz: number])[]) => squaresAsked.ask(asked),
    /**
     * The land trees the queries found, as the world holds them now: a recipe tree from its stamp,
     * made once, and a grove's own from the GPU's kinds at the cells it may hold, by what `get` reads.
     */
    async grow(founds: readonly Found[], get: Get) {
      const groves = founds.map((one) => groveCellsOf(one, get));
      const asked = founds.flatMap((one, n) => groves[n]?.keys.map((key) => ({ key, found: one })) ?? []);
      const grown = asked.length > 0 ? await cellsAsked.ask(asked) : [];
      let at = 0;
      return founds.map((one, n) => {
        const grove = groves[n];
        if (grove) {
          const cells = new Map<number, number>();
          for (const key of grove.keys) if (grown[at++] !== 0) cells.set(key, grown[at - 1]!);
          return treeFrom(one, cells, grove.low, grove.high);
        }
        const key = `${one.trunk},${one.under},${one.word}`;
        if (!made.has(key)) made.set(key, recipeTreeOf(library, one));
        return made.get(key);
      });
    },
    initAsync: () => Promise.all([askTrees.initAsync(), growTrees.initAsync()]),
    record(frame: Frame) {
      squaresAsked.record(frame);
      cellsAsked.record(frame);
    },
    destroy() {
      squaresAsked.destroy();
      cellsAsked.destroy();
      reply.destroy();
      kinds.destroy();
      for (const buffer of [squares, found, cellsIn, grovesIn, kindsOut]) buffer.destroy();
    },
  };
}

export type Trees = ReturnType<typeof create>;
