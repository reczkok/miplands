import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { barky, Kind, SEA } from './cells.ts';
import { columnAt, downhillOf, GIANT_TALL, GROVE, GROVE_SHIFT, heightOf, OAK_TALL, PALM_TALL, SMALL_GIANT_TALL, SPIRE_TALL, treeOf } from './land.ts';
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

/**
 * Trees built from a recipe: wood as axis-aligned runs with a radius in sixteenths of a cell, and
 * leaves as clusters at the branch ends. A recipe is a pure function of its seed, built once on the
 * CPU into a small table that the volume fill, the rings, the map fill and the twigs all read, so
 * the far tree is the body of the near one.
 *
 * Wood of radius 8 and over fills whole cells; thinner wood is a twig, drawn as a narrow post of its
 * own. A recipe's cells are relative to its foot, the first cell of air over the ground at the
 * trunk; the trunk's axis stands on a cell's corner for an even trunk and on its middle for an odd.
 *
 * The recipes build on the CPU in `recipes/`: the tables' layout and tree words in `schema`, the
 * builder in `builder`, the species in `species` and `palm`, the far boxes and the wood that
 * carries them in `far` and `carrying`, and the library's rows in `library`. This module creates
 * the GPU table and the shader functions that read it.
 */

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

/** How many trees' feet one workgroup settles. */
const SETTLING = 16;
/** An index square's slots with no tree in them. */
const NONE = tgpu.const(d.arrayOf(d.i32, SLOTS), Array.from({ length: SLOTS }, () => -1));
/** The index of the bench's trees holds them by squares this many columns wide. */
const SQUARE_SHIFT = 4;
const SQUARE = 1 << SQUARE_SHIFT;

/**
 * Creates the template library and the table of `planted`'s trees. The bench's trees each stand as
 * a template of their own. The world picks its templates from the library by grove square. Their feet settle on the ground on the GPU, from the
 * land itself; everything else is built here, once.
 */
export function create(root: TgpuRoot, planted: readonly Planted[] = [], library: Library = rowsNow(planted)) {
  const { templates, OAKS, templateRows, runRows, clusterRows, stamps } = library;
  const GIANTS = OAKS + OAK_SIZES.length * OAK_SEEDS;
  const PALMS = GIANTS + GIANT_SIZES.length * GIANT_SEEDS;
  const SPIRES = PALMS + PALM_LEANS.length * PALM_SEEDS;

  // The bench's runs come first, so the twigs draw those alone
  const benchRuns = OAKS ? templateRows[OAKS - 1]!.runs.x + templateRows[OAKS - 1]!.runs.y : 0;

  // The lowest cell any template reaches from its foot, and the highest a bench template does
  const LOWEST = Math.min(0, ...templateRows.map((row) => row.low.y));
  const HIGHEST = Math.max(0, ...templateRows.slice(0, OAKS).map((row) => row.high.y));

  const table: d.Infer<typeof Recipe>[] = [];
  for (const [id, tree] of planted.slice(0, MAX_TREES).entries()) {
    const row = templateRows[id]!;
    const { built, clear } = templates[id]!;
    const leaf = built.clusters[0]?.kind ?? Kind.leaf;
    table.push({ foot: d.vec3i(tree.at[0], 0, tree.at[1]), word: treeWordOf(id, 0, leaf), low: row.low, high: row.high, clusters: row.clusters, crownTop: row.crown.y, clear });
  }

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

  /** The bench's rows, the index's squares, the library's templates, and the runs, clusters and stamps the templates hold. */
  const Table = d.struct({
    trees: d.arrayOf(Recipe, Math.max(OAKS, 1)),
    squares: d.arrayOf(d.arrayOf(d.i32, SLOTS), index.length),
    templates: d.arrayOf(Template, Math.max(templateRows.length, 1)),
    runs: d.arrayOf(Run, Math.max(runRows.length, 1)),
    clusters: d.arrayOf(Cluster, Math.max(clusterRows.length, 1)),
    stamps: d.arrayOf(d.u32, Math.max(stamps.length, 1)),
  });
  // One buffer, so a kernel that reads the trees binds one buffer for them
  const held = root.createBuffer(Table).$usage('storage');
  const padded = <T>(rows: T[], length: number, empty: T) => [...rows, ...Array.from({ length: length - rows.length }, () => empty)];
  held.write({
    trees: padded(table, Math.max(OAKS, 1), { foot: d.vec3i(), word: 0, low: d.vec3i(), high: d.vec3i(), clusters: d.vec2u(), crownTop: 0, clear: 0 }),
    squares: index,
    templates: padded(templateRows, Math.max(templateRows.length, 1), { low: d.vec3i(), high: d.vec3i(), runs: d.vec2u(), clusters: d.vec2u(), crown: d.vec2i(), wood: 0, stamp: 0, boxed: 0, rings: [d.vec2u(), d.vec2u(), d.vec2u(), d.vec2u()], far: d.vec2u() }),
    runs: padded(runRows, Math.max(runRows.length, 1), { low: d.vec3f(), high: d.vec3f(), radius: 0, tree: 0, kind: 0 }),
    clusters: padded(clusterRows, Math.max(clusterRows.length, 1), { centre: d.vec3f(), half: d.vec3f(), box: 0, kind: 0 }),
    stamps: padded(stamps, Math.max(stamps.length, 1), 0),
  });
  const read = held.as('readonly');
  const fellings = root.createBuffer(Felled).$usage('storage');
  const felled = fellings.as('readonly');
  const felledBytes = fellings.arrayBuffer;
  const felledOrigin = new Int32Array(felledBytes, d.memoryLayoutOf(Felled, (state) => state.centre).offset, 2);
  const felledBits = new Uint32Array(felledBytes, d.memoryLayoutOf(Felled, (state) => state.bits).offset, (FELLED_SQUARES * FELLED_SQUARES) / 32);
  /** Every square felled this session, by key, which the bits hold round their centre. */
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
  /** Whether the world tree with its trunk at `trunk` was felled. */
  const felledAt = (trunk: d.v2i) => {
    'use gpu';
    const square = std.bitShiftRight(trunk, d.vec2u(GROVE_SHIFT));
    const off = std.abs(square - felled.$.centre);
    if (std.max(off.x, off.y) >= FELLED_HALF) return false;
    const bit = d.u32(((square.y & (FELLED_SQUARES - 1)) << 8) | (square.x & (FELLED_SQUARES - 1)));
    return ((felled.$.bits[bit >>> 5] >>> (bit & 31)) & 1) === 1;
  };

  // The feet, SETTLING to a workgroup, settle on the land's own height at their columns
  if (table.length) {
    const settled = held.as('mutable');
    root
      .createComputePipeline({
        compute: tgpu.computeFn({ workgroupSize: [SETTLING], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
          'use gpu';
          if (id.x >= d.u32(table.length)) return;
          const foot = settled.$.trees[id.x].foot;
          settled.$.trees[id.x].foot = d.vec3i(foot.x, heightOf(columnAt(foot.xz, 1, d.vec4f(99, 0, 0, 0)).column), foot.z);
        }),
      })
      .dispatchWorkgroups(Math.ceil(table.length / SETTLING));
  }

  /** The trees reaching into the square of the index over `xz`, -1 for none. */
  const idsAt = (xz: d.v2i) => {
    'use gpu';
    if (OAKS === 0) return std.copy(NONE.$);
    const square = std.bitShiftRight(xz, d.vec2u(SQUARE_SHIFT)) - d.vec2i(left, back);
    if (std.any(std.lt(square, d.vec2i())) || std.any(std.ge(square, d.vec2i(width, height)))) return std.copy(NONE.$);
    return std.copy(read.$.squares[square.y * width + square.x]);
  };
  /** Whether a point `q` from a tree's foot lies inside a box from `low` to `high`. */
  const inside = (q: d.v3f, low: d.v3f, high: d.v3f) => {
    'use gpu';
    return std.all(std.gt(q, low)) && std.all(std.lt(q, high));
  };
  /**
   * The crown of the tallest tree whose foot stands in the square from `cell`, `spacing` wide, as a
   * far level draws a tree: one column up to its crown's top, of its leaves' kind; or 0s.
   */
  const crownIn = (cell: d.v2i, spacing: number) => {
    'use gpu';
    let crown = d.vec2u();
    for (let id = d.u32(0); id < d.u32(table.length); id++) {
      const tree = read.$.trees[id];
      if (std.any(std.lt(tree.foot.xz, cell)) || std.any(std.ge(tree.foot.xz, cell + spacing))) continue;
      const top = d.u32(tree.foot.y + tree.crownTop);
      if (top > crown.x) crown = d.vec2u(top, read.$.clusters[tree.clusters.x].kind);
    }
    return crown;
  };
  /** A blob's body, the same in the volume and the rings: box `n` of `LAYERS`, from its wide middle to its narrow top and bottom. */
  const layerOf = (cluster: d.Infer<typeof Cluster>, n: number) => {
    'use gpu';
    const reach = cluster.half * LAYER_REACH.$[n];
    return Bounds({ low: cluster.centre - reach, high: cluster.centre + reach });
  };

  /** A cell from a tree's foot, turned back into its template: undoing `turn`'s quarter turns about the cell at the foot, then its mirror. */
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
  /**
   * A box from a template's foot, turned as a tree's `turn` turns its template: its mirror, then its
   * quarter turns, each about the middle of the foot's cell, so a box covers the cells `unturned`
   * takes back to it.
   */
  const turnedBounds = (low: d.v3f, high: d.v3f, turn: number) => {
    'use gpu';
    let a = d.vec3f(low);
    let b = d.vec3f(high);
    if ((d.u32(turn) & 4) !== 0) {
      a = d.vec3f(1 - high.x, low.y, low.z);
      b = d.vec3f(1 - low.x, high.y, high.z);
    }
    for (let k = d.u32(0); k < (d.u32(turn) & 3); k++) {
      const was = d.vec3f(a);
      const wasHigh = d.vec3f(b);
      a = d.vec3f(1 - wasHigh.z, was.y, was.x);
      b = d.vec3f(1 - was.z, wasHigh.y, wasHigh.x);
    }
    return Bounds({ low: a, high: b });
  };
  /** A template's stamp at a cell `q` from its foot: air, wood, a leaf, or a leaf the dents may take. */
  const codeAt = (template: number, q: d.v3i) => {
    'use gpu';
    const held = read.$.templates[template];
    if (std.any(std.lt(q, held.low)) || std.any(std.ge(q, held.high))) return d.u32(0);
    const size = held.high - held.low;
    const p = q - held.low;
    const at = d.u32(p.x + size.x * (p.z + size.z * p.y));
    return (read.$.stamps[held.stamp + (at >>> 4)] >>> ((at & 15) * 2)) & 3;
  };
  /**
   * What a tree grows in the world's cell `cell`: its wood, its leaves, or 0. Its `word` holds its
   * template, its turn and mirror over that, and its leaves' kind over those; its foot stands at
   * `foot`. A blob's outer cells take dents, in clumps of two cells each way, which show half the
   * faces single cells would.
   */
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

  /**
   * The word of the world's recipe tree standing for the grove's tree of the packed column `under`
   * at its trunk `trunk`, or 0 for a felled tree or one without a recipe. The recipes grow a
   * palm leaning down the land, a giant, grown where it is its square's, or an oak. Its size follows
   * the tree's height or a roll, its seed its square, so that no two neighbours share one, and its
   * turn a roll of its square.
   */
  const wordOf = (trunk: d.v2i, under: number) => {
    'use gpu';
    const tree = treeOf(under);
    if (tree.tall === 0 || (tree.leaf !== Kind.leaf && tree.leaf !== Kind.rust) || felledAt(trunk)) return d.u32(0);
    const square = std.bitShiftRight(trunk, d.vec2u(GROVE_SHIFT));
    randf.seed2(d.vec2f(square) + 0.61);
    let turn = d.u32(randf.sample() * 8) & 7;
    const pick = randf.sample();
    let template = d.u32(OAKS) + d.u32(std.clamp(tree.tall - OAK_TALL, 0, 2)) * OAK_SEEDS + d.u32((((square.x * 5 + square.y * 3) % OAK_SEEDS) + OAK_SEEDS) % OAK_SEEDS);
    if (tree.leaf === Kind.leaf && tree.tall === PALM_TALL) {
      // A palm at the water's edge leans furthest, out over the water
      const lean = std.select(d.u32(pick * 3.99), d.u32(PALM_LEANS.length - 1), heightOf(under) < SEA + 2);
      template = d.u32(PALMS) + lean * PALM_SEEDS + d.u32((((square.x * 3 + square.y) % PALM_SEEDS) + PALM_SEEDS) % PALM_SEEDS);
      turn = downhillOf(trunk);
    } else if ((tree.leaf === Kind.leaf && tree.tall === GIANT_TALL) || tree.tall === SMALL_GIANT_TALL) {
      const grown = tree.tall === GIANT_TALL;
      template = d.u32(GIANTS) + (d.u32(pick * 1.99) + std.select(d.u32(0), d.u32(2), grown)) * GIANT_SEEDS + d.u32((((square.x * 5 + square.y * 3) % GIANT_SEEDS) + GIANT_SEEDS) % GIANT_SEEDS);
    } else if (tree.tall === SPIRE_TALL) {
      template = d.u32(SPIRES) + d.u32(pick * 1.99) * SPIRE_SEEDS + d.u32((((square.x * 5 + square.y * 3) % SPIRE_SEEDS) + SPIRE_SEEDS) % SPIRE_SEEDS);
    }
    const leaves = std.select(tree.leaf, d.u32(Kind.frond), template >= PALMS && template < SPIRES);
    return treeWordOf(template, turn, leaves);
  };
  /** Whether a grove's tree, of the packed column `under`, gives way to a world recipe tree. */
  const replaces = (under: number) => {
    'use gpu';
    const tree = treeOf(under);
    return tree.tall > 0 && (tree.leaf === Kind.leaf || tree.leaf === Kind.rust);
  };

  /** What the bench's trees grow in the world's cell `cell`: wood over leaves, or 0. */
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

  /**
   * The world's recipe tree standing for the grove's tree whose trunk is `trunk` and its packed
   * column `under`: its foot, and in w its word with its template's top over the foot from `TOP_SHIFT`;
   * a w of 0 where none stands.
   */
  const treeAt = (trunk: d.v2i, under: number) => {
    'use gpu';
    const word = wordOf(trunk, under);
    if (word === 0) return d.vec4i(trunk.x, 0, trunk.y, 0);
    return d.vec4i(trunk.x, heightOf(under), trunk.y, d.i32(word | (d.u32(read.$.templates[treeTemplateOf(word)].high.y) << TOP_SHIFT)));
  };

  /**
   * What the recipes grow in the four cells from `cell` along x, which share a grove's square: a
   * tree's wood, its leaves, or 0. The world's trees stand on the groves within two squares, as
   * `oakNear` gives each square's from `treeAt`.
   */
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

  /** Whether a grove's tree with its trunk at `trunk` gives way to one of the bench's. */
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

  /**
   * Where the leaves at `at` turn out from, across the ground: the middle of the bench's cluster
   * nearest them, by its own size, of the trees whose box holds them; else `otherwise`.
   */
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

  /** The integer box of cells whose middles lie strictly inside `low` and `high`. */
  const cellsOf = (low: d.v3f, high: d.v3f) => {
    'use gpu';
    const first = d.vec3i(std.floor(low - 0.5)) + 1;
    const end = d.vec3i(std.ceil(high - 0.5));
    return CellBox({ low: d.vec3i(first), size: std.max(end - first, d.vec3i()) });
  };

  return {
    /** The bench's rows as built, their feet before they settle. */
    rows: table,
    /** The bench's rows, and the library's templates, runs, clusters and stamps, for the rings and the twigs. */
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
    /** How many runs the bench's trees hold, thin and full. */
    runCount: benchRuns,
    /** How many cells over its foot the bench's tallest tree reaches. */
    highest: HIGHEST,
    /** How many cells over its foot the library's tallest tree reaches, the bench's or the world's. */
    tallest: Math.max(0, ...templateRows.map((row) => row.high.y)),
    /**
     * Fells the world's tree whose trunk stands nearest the point `x, z`, in cells, from the next
     * fill on, for the session. Trunks stand in a square's columns 1 to 6, so a point within a cell
     * and a half of one names its square.
     */
    /** Whether the world's tree whose trunk stands nearest the point `x, z` was felled, as `fell` names it. */
    felled: (x: number, z: number) => fellAt.has(`${Math.floor((x + 0.5) / GROVE)},${Math.floor((z + 0.5) / GROVE)}`),
    fell(x: number, z: number) {
      const square: [number, number] = [Math.floor((x + 0.5) / GROVE), Math.floor((z + 0.5) / GROVE)];
      fellAt.set(`${square[0]},${square[1]}`, square);
      writeFelled();
    },
    /** Centres the felled squares' bits on the column `x, z`, the centre of the farthest level that fills the volume's trees. */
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
