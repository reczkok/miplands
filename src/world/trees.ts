import { readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { Kind, leafy, woody } from './cells.ts';
import { GROVE, heightOf, treeAt as groveTreeAt, treeOf, trunkOf } from './land.ts';
import { TOP_SHIFT, type Library, type Recipes } from './recipes.ts';
import type { Terrain } from '../terrain/terrain.ts';

/** How many grove squares one query reads. */
const ASKED = 128;
/** How many cells one query of grove trees' cells reads, a byte each. */
const CELLS = 2048;
/** How far a grove's tree, a fir or a birch, reaches from its trunk across, and over its foot. */
const GROVE_REACH = 7;
const GROVE_TOP = 24;

/** A grove square's land tree as the volume fill finds it: its trunk's column, the shaped column word there, and `recipes.treeAt`'s w. */
export type Found = { trunk: readonly [x: number, z: number]; under: number; word: number };

/**
 * A land tree as the volume fill stamps it: its trunk's column, its foot and its box; its trunk,
 * the layers of wood from its foot up to the first layer without, each layer's cells; the kind its
 * stamp grows at a cell, 0 for none; and the cells it may hold now, by key with their kinds.
 */
export type LandTree = {
  trunk: readonly [x: number, z: number];
  foot: readonly [x: number, y: number, z: number];
  low: readonly [x: number, y: number, z: number];
  high: readonly [x: number, y: number, z: number];
  layers: (readonly [x: number, y: number, z: number])[][];
  kindAt(x: number, y: number, z: number): number;
  cells: Map<number, number>;
};

type Get = (x: number, y: number, z: number) => number;

/** A world cell's key among a tree's cells. */
export const keyOf = (x: number, y: number, z: number) => ((x + 32768) * 65536 + z + 32768) * 4096 + y + 1024;
/** The world cell a key names. */
export const cellOf = (key: number) => {
  const y = (key % 4096) - 1024;
  const xz = Math.floor(key / 4096);
  return [Math.floor(xz / 65536) - 32768, y, (xz % 65536) - 32768] as const;
};

/** A cell from a tree's foot, turned back into its template, as `recipes.unturned` turns it. */
function unturned(x: number, z: number, turn: number) {
  for (let k = 0; k < (turn & 3); k++) [x, z] = [z, -x];
  return [(turn & 4) !== 0 ? -x : x, z] as const;
}

/** A tree's trunk from its wood: the layers from its foot up, each with wood, to the first without. */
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

/** A land tree from the kinds it grows at its cells, by key. */
function treeFrom(found: Found, cells: Map<number, number>, low: readonly [number, number, number], high: readonly [number, number, number]): LandTree {
  const foot = [found.trunk[0], heightOf(found.under), found.trunk[1]] as const;
  return { trunk: found.trunk, foot, low, high, layers: layersOf(foot, cells), kindAt: (x, y, z) => cells.get(keyOf(x, y, z)) ?? 0, cells };
}

/**
 * The world recipe tree a grove square grows, from its template's stamp as `recipes.kindIn` reads
 * it, the CPU's twin of its GPU code: undefined where a grove's own tree, or none, grows.
 */
export function recipeTreeOf(library: Library, found: Found): LandTree | undefined {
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
  return treeFrom(found, cells, [tx - reach, footY + row.low.y, tz - reach], [tx + reach + 1, footY + row.high.y, tz + reach + 1]);
}

/**
 * The cells a grove square's own tree, a fir or a birch, may grow and hold now, its box's: the
 * column over its trunk, and the cells holding its leaves; undefined where none grows.
 */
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
 * Where a land tree was cut, if it no longer stands: it stands while every layer of its trunk
 * keeps a cell of wood, and its lowest layer rests on a cell of ground that is not wood. The cut is
 * the lowest layer with no wood left, or the lowest layer when nothing holds it up, as a rise over
 * its foot.
 */
export function cutOf(tree: LandTree, get: (x: number, y: number, z: number) => number) {
  for (const [n, layer] of tree.layers.entries()) {
    const kept = layer.filter(([x, y, z]) => woody(get(x, y, z)));
    const rests = n > 0 || kept.some(([x, y, z]) => get(x, y - 1, z) !== Kind.air && !woody(get(x, y - 1, z)));
    if (!rests || kept.length === 0) return layer[0]![1] - tree.foot[1];
  }
  return undefined;
}

/** Whether two trees' boxes meet. */
export const meet = (a: LandTree, b: LandTree) => [0, 1, 2].every((k) => a.low[k]! < b.high[k]! && b.low[k]! < a.high[k]!);

/**
 * The grove squares' land trees, asked of the GPU: each square's trunk, its shaped column and its
 * world tree's word, as the volume fill reads them, `ASKED` squares a query and one query at a time.
 */
/**
 * A GPU query asked in parts of at most `size` items, one dispatch in flight at a time, which
 * takes every part waiting that fits: `record` records it for the items given and answers each.
 */
function queueOf<I, O>(size: number, record: (frame: Frame, items: I[]) => Promise<O[]>) {
  const waiting: { items: readonly I[]; answer: (outs: O[]) => void; fail: (error: unknown) => void }[] = [];
  let flying = false;
  return {
    async ask(items: readonly I[]) {
      const parts = Array.from({ length: Math.ceil(items.length / size) }, (_, n) => items.slice(n * size, (n + 1) * size));
      return (await Promise.all(parts.map((part) => new Promise<O[]>((answer, fail) => waiting.push({ items: part, answer, fail }))))).flat();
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
      record(frame, taken.flatMap((ask) => ask.items)).then(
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

/**
 * The land trees, asked of the GPU: each grove square's trunk, its shaped column and its world
 * tree's word, as the volume fill reads them; and the kinds a grove's own tree grows at cells, as
 * the fill's `land.treeAt` gives them. A world recipe tree's cells come from its stamp on the CPU.
 */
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
      out.$[id.x] = d.vec4i(trunk.x, trunk.y, d.i32(under), recipes.treeAt(trunk, under).w);
    }),
  });
  const reply = readback.create(root, found, { bytes: true, decode: (bytes) => new Int32Array(bytes.slice(0)) });
  const squaresAsked = queueOf<readonly [number, number], Found>(ASKED, (frame, asked) => {
    squares.patch(Object.fromEntries(asked.map(([sx, sz], n) => [n, d.vec2i(sx, sz)])));
    count.write(asked.length);
    const pass = frame.encoder.beginComputePass({ label: 'ask trees' });
    askTrees.with(pass).dispatchWorkgroups(Math.ceil(asked.length / 64));
    pass.end();
    const read = reply.next();
    reply.capture(frame);
    return read.then((words) => asked.map((_, n) => ({ trunk: [words[4 * n]!, words[4 * n + 1]!] as const, under: words[4 * n + 2]! >>> 0, word: words[4 * n + 3]! >>> 0 })));
  });

  // A cell asked: its place, and its tree's in `groves`, whose trunk, column and foot each holds;
  // a query's cells hold whole columns, `GROVE_TOP` and more cells a tree, so fewer than `ASKED` trees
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
      const kind = groveTreeAt(d.vec3i(cell.x - grove.x, cell.y - grove.w, cell.z - grove.y), treeOf(d.u32(grove.z)), grove.xy);
      std.atomicOr(kindsAt.$[id.x >>> 2], kind << ((id.x & 3) * 8));
    }),
  });
  const kinds = readback.create(root, kindsOut, { bytes: true, decode: (bytes) => new Uint8Array(bytes.slice(0)) });
  const cellsAsked = queueOf<{ key: number; found: Found }, number>(CELLS, (frame, asked) => {
    const groves = [...new Set(asked.map(({ found }) => found))];
    grovesIn.patch(Object.fromEntries(groves.map(({ trunk, under }, n) => [n, d.vec4i(trunk[0], trunk[1], under | 0, heightOf(under))])));
    cellsIn.patch(Object.fromEntries(asked.map(({ key, found }, n) => [n, d.vec4i(...cellOf(key), groves.indexOf(found))])));
    cellCount.write(asked.length);
    root.unwrap(frame.encoder).clearBuffer(root.unwrap(kindsOut));
    const pass = frame.encoder.beginComputePass({ label: 'grow grove trees' });
    growTrees.with(pass).dispatchWorkgroups(Math.ceil(asked.length / 64));
    pass.end();
    const read = kinds.next();
    kinds.capture(frame);
    return read.then((bytes) => [...bytes.subarray(0, asked.length)]);
  });
  /** The world recipe trees made from what the queries found, by it: a trunk, its column and its word name one stamp. */
  const made = new Map<string, LandTree | undefined>();

  return {
    /** The land trees of grove squares, from the queries later frames record. */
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
    /** Records the queries waiting, each when none of its own is in flight. */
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
