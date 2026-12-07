import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { barky, Kind, SEA } from './cells.ts';
import {
  columnAt,
  downhillOf,
  GIANT_TALL,
  GROVE,
  GROVE_SHIFT,
  heightOf,
  OAK_TALL,
  PALM_TALL,
  SMALL_GIANT_TALL,
  SPIRE_TALL,
  treeOf,
} from './land.ts';
import { type Library, rowsNow } from './recipes/library.ts';
import {
  Bounds,
  CellBox,
  Cluster,
  crownOf,
  DENTED,
  Felled,
  FELLED_HALF,
  FELLED_SQUARES,
  LAYER_REACH,
  MAX_TREES,
  Recipe,
  Run,
  SLOTS,
  Template,
  TOP_SHIFT,
  treeTemplateOf,
  treeTopOf,
  treeTurnOf,
  treeWordOf,
  WOODEN,
} from './recipes/schema.ts';
import { GIANT_SEEDS, GIANT_SIZES, OAK_SEEDS, OAK_SIZES, PALM_LEANS, PALM_SEEDS, type Planted, SPIRE_SEEDS } from './recipes/species.ts';

export { BENCH, BENCH_SPAWN, type Planted } from './recipes/species.ts';
export { farBoxesOf, MASS_REACH, type Mass } from './recipes/far.ts';
export { HELD, joined, rowOf } from './recipes/carrying.ts';
export { bake, libraryOf, rowsOf, type Library } from './recipes/library.ts';
export {
  Bounds,
  CARRYING_ONLY,
  crownOf,
  FULL,
  LAYERS,
  SLOTS,
  TEMPLATES,
  TOP_SHIFT,
  treeTemplateOf,
  treeTopOf,
  treeTurnOf,
  treeWordOf,
} from './recipes/schema.ts';

/** One workgroup settles SETTLING tree bases on the ground */
const SETTLING = 16;
const NONE = tgpu.const(
  d.arrayOf(d.i32, SLOTS),
  Array.from({ length: SLOTS }, () => -1),
);
const SQUARE_SHIFT = 4;
const SQUARE = 1 << SQUARE_SHIFT;

/**
 * Bench trees each have their own template. World trees share templates selected by grove square.
 * Coordinates are relative to the foot, the first air cell above the ground at the trunk
 */
export function create(root: TgpuRoot, planted: readonly Planted[] = [], library: Library = rowsNow(planted)) {
  const { templates, OAKS, templateRows, runRows, clusterRows, stamps } = library;
  const GIANTS = OAKS + OAK_SIZES.length * OAK_SEEDS;
  const PALMS = GIANTS + GIANT_SIZES.length * GIANT_SEEDS;
  const SPIRES = PALMS + PALM_LEANS.length * PALM_SEEDS;

  // Bench runs form a contiguous prefix for the twig draw
  const benchRuns = OAKS ? templateRows[OAKS - 1]!.runs.x + templateRows[OAKS - 1]!.runs.y : 0;

  const LOWEST = Math.min(0, ...templateRows.map((row) => row.low.y));
  const HIGHEST = Math.max(0, ...templateRows.slice(0, OAKS).map((row) => row.high.y));

  const table: d.Infer<typeof Recipe>[] = [];
  for (const [id, tree] of planted.slice(0, MAX_TREES).entries()) {
    const row = templateRows[id]!;
    const { built, clear } = templates[id]!;
    const leaf = built.clusters[0]?.kind ?? Kind.leaf;
    table.push({
      foot: d.vec3i(tree.at[0], 0, tree.at[1]),
      word: treeWordOf(id, 0, leaf),
      low: row.low,
      high: row.high,
      clusters: row.clusters,
      crownTop: row.crown.y,
      clear,
    });
  }
  const TREES = table.length;

  const footprints = table.map(({ foot, clear }) => ({
    left: Math.floor((foot.x - clear) / SQUARE),
    right: Math.floor((foot.x + clear) / SQUARE),
    back: Math.floor((foot.z - clear) / SQUARE),
    front: Math.floor((foot.z + clear) / SQUARE),
  }));
  const left = OAKS ? Math.min(...footprints.map((box) => box.left)) : 0;
  const back = OAKS ? Math.min(...footprints.map((box) => box.back)) : 0;
  const width = OAKS ? Math.max(...footprints.map((box) => box.right)) - left + 1 : 1;
  const height = OAKS ? Math.max(...footprints.map((box) => box.front)) - back + 1 : 1;
  const index = Array.from({ length: width * height }, () => Array<number>(SLOTS).fill(-1));
  for (const [id, footprint] of footprints.entries()) {
    for (let z = footprint.back; z <= footprint.front; z++) {
      for (let x = footprint.left; x <= footprint.right; x++) {
        const ids = index[(z - back) * width + x - left]!;
        const free = ids.indexOf(-1);
        if (free < 0) throw new Error(`More than ${SLOTS} trees reach the square at ${x * SQUARE}, ${z * SQUARE}`);
        ids[free] = id;
      }
    }
  }

  const Table = d.struct({
    trees: d.arrayOf(Recipe, Math.max(OAKS, 1)),
    squares: d.arrayOf(d.arrayOf(d.i32, SLOTS), index.length),
    templates: d.arrayOf(Template, Math.max(templateRows.length, 1)),
    runs: d.arrayOf(Run, Math.max(runRows.length, 1)),
    clusters: d.arrayOf(Cluster, Math.max(clusterRows.length, 1)),
    stamps: d.arrayOf(d.u32, Math.max(stamps.length, 1)),
  });
  // Keep recipe data in one storage binding for shaders that also read terrain. Padding past the rows stays zero
  const held = root
    .createBuffer(Table, (buffer) =>
      buffer.patch({ trees: table, squares: index, templates: templateRows, runs: runRows, clusters: clusterRows, stamps }),
    )
    .$usage('storage');
  const read = held.as('readonly');
  const fellings = root.createBuffer(Felled).$usage('storage');
  const felled = fellings.as('readonly');
  const felledBytes = fellings.arrayBuffer;
  const felledOrigin = new Int32Array(felledBytes, d.memoryLayoutOf(Felled, (state) => state.centre).offset, 2);
  const felledBits = new Uint32Array(
    felledBytes,
    d.memoryLayoutOf(Felled, (state) => state.bits).offset,
    (FELLED_SQUARES * FELLED_SQUARES) / 32,
  );
  /** The session map retains felled trees outside the current GPU bitset */
  const fellAt = new Map<string, [number, number]>();
  let centred = false;
  let felledX = 0;
  let felledZ = 0;
  const writeFelled = () => {
    felledOrigin[0] = felledX;
    felledOrigin[1] = felledZ;
    felledBits.fill(0);
    for (const [sx, sz] of fellAt.values()) {
      if (Math.abs(sx - felledX) >= FELLED_HALF || Math.abs(sz - felledZ) >= FELLED_HALF) continue;
      const bit = ((sz & (FELLED_SQUARES - 1)) << 8) | (sx & (FELLED_SQUARES - 1));
      felledBits[bit >>> 5]! |= 1 << (bit & 31);
    }
    fellings.write(felledBytes);
  };
  const felledAt = (trunk: d.v2i) => {
    'use gpu';
    const square = std.bitShiftRight(trunk, d.vec2u(GROVE_SHIFT));
    const off = std.abs(square - felled.$.centre);
    if (std.max(off.x, off.y) >= FELLED_HALF) return false;
    const bit = d.u32(((square.y & (FELLED_SQUARES - 1)) << 8) | (square.x & (FELLED_SQUARES - 1)));
    return ((felled.$.bits[bit >>> 5] >>> (bit & 31)) & 1) === 1;
  };

  if (TREES) {
    const settled = held.as('mutable');
    root
      .createComputePipeline({
        compute: tgpu.computeFn({ workgroupSize: [SETTLING], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
          'use gpu';
          if (id.x >= TREES) return;
          const foot = settled.$.trees[id.x].foot;
          settled.$.trees[id.x].foot = d.vec3i(foot.x, heightOf(columnAt(foot.xz, 1, d.vec4f(99, 0, 0, 0)).column), foot.z);
        }),
      })
      .dispatchWorkgroups(Math.ceil(TREES / SETTLING));
  }

  /** Unused tree slots contain -1 */
  const idsAt = (xz: d.v2i) => {
    'use gpu';
    if (OAKS === 0) return std.copy(NONE.$);
    const square = std.bitShiftRight(xz, d.vec2u(SQUARE_SHIFT)) - d.vec2i(left, back);
    if (std.any(std.lt(square, d.vec2i())) || std.any(std.ge(square, d.vec2i(width, height)))) return std.copy(NONE.$);
    return std.copy(read.$.squares[square.y * width + square.x]);
  };
  const inside = (q: d.v3f, low: d.v3f, high: d.v3f) => {
    'use gpu';
    return std.all(std.gt(q, low)) && std.all(std.lt(q, high));
  };
  /** Height and leaf kind of the tallest bench crown rooted in this map cell */
  const crownIn = (cell: d.v2i, spacing: number) => {
    'use gpu';
    let crown = d.vec2u();
    for (let id = d.u32(0); id < TREES; id++) {
      const tree = read.$.trees[id];
      if (std.any(std.lt(tree.foot.xz, cell)) || std.any(std.ge(tree.foot.xz, cell + spacing))) continue;
      const top = d.u32(tree.foot.y + tree.crownTop);
      if (top > crown.x) crown = d.vec2u(top, read.$.clusters[tree.clusters.x].kind);
    }
    return crown;
  };
  const layerOf = (cluster: d.Infer<typeof Cluster>, n: number) => {
    'use gpu';
    const reach = cluster.half * LAYER_REACH.$[n];
    return Bounds({ low: cluster.centre - reach, high: cluster.centre + reach });
  };

  /** Invert quarter-turns first, then the mirror */
  const unturned = (q: d.v3i, turn: number) => {
    'use gpu';
    let x = q.x;
    let z = q.z;
    for (let k = d.u32(0); k < (turn & 3); k++) {
      const was = x;
      x = z;
      z = -was;
    }
    if ((turn & 4) !== 0) x = -x;
    return d.vec3i(x, q.y, z);
  };
  /** Mirror and rotate about the foot cell's centre so the box covers exactly the cells that unturned selects */
  const turnedBounds = (low: d.v3f, high: d.v3f, turn: number) => {
    'use gpu';
    let a = d.vec3f(low);
    let b = d.vec3f(high);
    if ((d.u32(turn) & 4) !== 0) {
      a = d.vec3f(1 - high.x, low.yz);
      b = d.vec3f(1 - low.x, high.yz);
    }
    for (let k = d.u32(0); k < (d.u32(turn) & 3); k++) {
      const was = d.vec3f(a);
      const wasHigh = d.vec3f(b);
      a = d.vec3f(1 - wasHigh.z, was.yx);
      b = d.vec3f(1 - was.z, wasHigh.yx);
    }
    return Bounds({ low: a, high: b });
  };
  const codeAt = (template: number, q: d.v3i) => {
    'use gpu';
    const held = read.$.templates[template];
    if (std.any(std.lt(q, held.low)) || std.any(std.ge(q, held.high))) return d.u32(0);
    const size = held.high - held.low;
    const p = q - held.low;
    const at = d.u32(p.x + size.x * (p.z + size.z * p.y));
    return (read.$.stamps[held.stamp + (at >>> 4)] >>> ((at & 15) * 2)) & 3;
  };
  /** Dent the outer leaves in two-cell clumps to limit exposed faces */
  const kindIn = (word: number, foot: d.v3i, cell: d.v3i) => {
    'use gpu';
    const template = treeTemplateOf(word);
    const code = codeAt(template, unturned(cell - foot, treeTurnOf(word)));
    if (code === 0) return d.u32(0);
    if (code === WOODEN) return read.$.templates[template].wood;
    if (code === DENTED) {
      randf.seed3(std.floor(d.vec3f(cell) * 0.5) + 0.37);
      if (randf.sample() < 0.22) return d.u32(0);
    }
    return crownOf(word);
  };

  /** `n` wrapped into `[0, period)` */
  const wrap = (n: number, period: number) => {
    'use gpu';
    return ((n % period) + period) % period;
  };
  /** Choose the template from the grove and packed column, returning zero for a missing tree */
  const wordOf = (trunk: d.v2i, under: number) => {
    'use gpu';
    const tree = treeOf(under);
    if (tree.tall === 0 || (tree.leaf !== Kind.leaf && tree.leaf !== Kind.rust) || felledAt(trunk)) return d.u32(0);
    const square = std.bitShiftRight(trunk, d.vec2u(GROVE_SHIFT));
    randf.seed2(d.vec2f(square) + 0.61);
    let turn = d.u32(randf.sample() * 8) & 7;
    const pick = randf.sample();
    let template =
      d.u32(OAKS) + d.u32(std.clamp(tree.tall - OAK_TALL, 0, 2)) * OAK_SEEDS + d.u32(wrap(square.x * 5 + square.y * 3, OAK_SEEDS));
    if (tree.leaf === Kind.leaf && tree.tall === PALM_TALL) {
      // The strongest lean points over the water
      const lean = std.select(d.u32(pick * 3.99), PALM_LEANS.length - 1, heightOf(under) < SEA + 2);
      template = PALMS + lean * PALM_SEEDS + d.u32(wrap(square.x * 3 + square.y, PALM_SEEDS));
      turn = downhillOf(trunk);
    } else if ((tree.leaf === Kind.leaf && tree.tall === GIANT_TALL) || tree.tall === SMALL_GIANT_TALL) {
      const grown = tree.tall === GIANT_TALL;
      template =
        GIANTS +
        (d.u32(pick * 1.99) + std.select(d.u32(0), 2, grown)) * GIANT_SEEDS +
        d.u32(wrap(square.x * 5 + square.y * 3, GIANT_SEEDS));
    } else if (tree.tall === SPIRE_TALL) {
      template = SPIRES + d.u32(pick * 1.99) * SPIRE_SEEDS + d.u32(wrap(square.x * 5 + square.y * 3, SPIRE_SEEDS));
    }
    const leaves = std.select(tree.leaf, Kind.frond, template >= PALMS && template < SPIRES);
    return treeWordOf(template, turn, leaves);
  };
  const replaces = (under: number) => {
    'use gpu';
    const tree = treeOf(under);
    return tree.tall > 0 && (tree.leaf === Kind.leaf || tree.leaf === Kind.rust);
  };

  /** Bench wood takes precedence over leaves where trees overlap */
  const benchKindAt = (cell: d.v3i) => {
    'use gpu';
    const ids = idsAt(cell.xz);
    let leaf = d.u32(0);
    for (let k = 0; k < SLOTS; k++) {
      const id = ids[k];
      if (id < 0) break;
      const tree = read.$.trees[id];
      const kind = kindIn(tree.word, tree.foot, cell);
      if (barky(kind)) return kind;
      if (leaf === 0) leaf = kind;
    }
    return leaf;
  };

  /** xyz is the tree's foot. w packs its word and template top, or zero for an empty grove */
  const treeAt = (trunk: d.v2i, under: number) => {
    'use gpu';
    const word = wordOf(trunk, under);
    if (word === 0) return d.vec4i(trunk.x, 0, trunk.y, 0);
    return d.vec4i(trunk.x, heightOf(under), trunk.y, word | (d.u32(read.$.templates[treeTemplateOf(word)].high.y) << TOP_SHIFT));
  };

  /** Four consecutive x cells share one grove. Sample nearby trees once for the whole word */
  const kindsAtWith = (oakNear: (square: d.v2i) => d.v4i) => (cell: d.v3i) => {
    'use gpu';
    let kinds = d.vec4u();
    for (let k = 0; k < 4; k++) kinds[k] = benchKindAt(cell + d.vec3i(k, 0, 0));
    const square = std.bitShiftRight(cell.xz, d.vec2u(GROVE_SHIFT));
    for (let n = 0; n < 25; n++) {
      const oak = oakNear(square + d.vec2i(n % 5, std.intdiv(n, 5)) - 2);
      const rise = cell.y - oak.y;
      if (oak.w === 0 || rise < LOWEST || rise >= treeTopOf(oak.w)) continue;
      for (let k = 0; k < 4; k++) {
        if (barky(kinds[k])) continue;
        const grown = kindIn(d.u32(oak.w), oak.xyz, cell + d.vec3i(k, 0, 0));
        if (barky(grown) || kinds[k] === 0) kinds[k] = grown;
      }
    }
    return kinds;
  };

  const clears = (trunk: d.v2i) => {
    'use gpu';
    const ids = idsAt(trunk);
    let cleared = false;
    for (let k = 0; k < SLOTS; k++) {
      const id = ids[k];
      if (id < 0) break;
      const tree = read.$.trees[id];
      if (std.distance(d.vec2f(trunk), d.vec2f(tree.foot.xz)) < tree.clear) cleared = true;
    }
    return cleared;
  };

  /** Choose the nearest cluster relative to its size, among trees whose bounds contain the point */
  const centreNear = (at: d.v3f, otherwise: d.v2f) => {
    'use gpu';
    const ids = idsAt(d.vec2i(std.floor(at.xz)));
    let centre = d.vec2f(otherwise);
    let best = d.f32(4);
    for (let k = 0; k < SLOTS; k++) {
      const id = ids[k];
      if (id < 0) break;
      const tree = read.$.trees[id];
      const q = at - d.vec3f(tree.foot);
      if (!inside(q, d.vec3f(tree.low), d.vec3f(tree.high))) continue;
      for (let n = d.u32(0); n < tree.clusters.y; n++) {
        const cluster = read.$.clusters[tree.clusters.x + n];
        const off = (q - cluster.centre) / (cluster.half + 0.5);
        const e = std.dot(off, off);
        if (e < best) {
          best = e;
          centre = d.vec2f(tree.foot.xz) + cluster.centre.xz;
        }
      }
    }
    return centre;
  };

  /** Include cells whose centres lie strictly inside the box */
  const cellsOf = (low: d.v3f, high: d.v3f) => {
    'use gpu';
    const first = d.vec3i(std.floor(low - 0.5)) + 1;
    const end = d.vec3i(std.ceil(high - 0.5));
    return CellBox({ low: d.vec3i(first), size: std.max(end - first, d.vec3i()) });
  };

  return {
    /** Bench rows before GPU ground placement */
    rows: table,
    table: read,
    idsAt,
    kindsAtWith,
    treeAt,
    wordOf,
    felledAt,
    replaces,
    clears,
    crownIn,
    centreNear,
    cellsOf,
    layerOf,
    turnedBounds,
    runCount: benchRuns,
    highest: HIGHEST,
    tallest: Math.max(0, ...templateRows.map((row) => row.high.y)),
    // Trunks lie in grove columns 1–6, so a hit within 1.5 cells identifies the grove
    felled: (x: number, z: number) => fellAt.has(`${Math.floor((x + 0.5) / GROVE)},${Math.floor((z + 0.5) / GROVE)}`),
    fell(x: number, z: number) {
      const square: [number, number] = [Math.floor((x + 0.5) / GROVE), Math.floor((z + 0.5) / GROVE)];
      fellAt.set(`${square[0]},${square[1]}`, square);
      writeFelled();
    },
    /** Rebuild the GPU mask around the centre of the coarsest level that reads felled trees */
    centre(x: number, z: number) {
      const sx = Math.floor(x / GROVE);
      const sz = Math.floor(z / GROVE);
      if (centred && felledX === sx && felledZ === sz) return;
      centred = true;
      felledX = sx;
      felledZ = sz;
      writeFelled();
    },
    destroy() {
      held.destroy();
      fellings.destroy();
    },
  };
}
export type Recipes = ReturnType<typeof create>;
