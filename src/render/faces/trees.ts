import { d, std, tgpu } from 'typegpu';
import { Kind } from '../../world/cells.ts';
import { GROVE, groveBox, SHAPE_BOXES, shapeBox, treeOf, trunkOf, turnOf } from '../../world/land.ts';
import * as recipesOf from '../../world/recipes.ts';
import type { Terrain } from '../../terrain/terrain.ts';
import { crownBits, NO_TRUNK } from './pack.ts';

/** How many world trees a ring's tile lists across its lanes. */
const GROWN = 32;
const NO_JOB = 0xffffffff;
/** How far a blob's one box reaches past the finest ring, as the rings' wood leaves room for it. */
const MASS_REACH = d.vec3f(...recipesOf.MASS_REACH);
/** A world tree a ring's tile lists: its template's runs and clusters to list, where and how it stands. */
const Grown = d.struct({ trunk: d.vec2i, foot: d.vec3i, top: d.i32, turn: d.u32, leaf: d.u32, start: d.u32, runs: d.u32, first: d.u32, count: d.u32, crown: d.vec2i });
/** The cells a world tree's run covers before it reaches down to the land, and whether it is thin. */
const RunCells = d.struct({ low: d.vec3i, size: d.vec3i, thin: d.u32 });
/** A ring's cell: its least corner in the world, its column, and the column's top and kind. */
export const RingCell = d.struct({ at: d.vec2i, column: d.u32, top: d.i32, kind: d.u32 });
/** A lane's world tree: its word, 0 for none, and its place among the tile's shared trees, past `GROWN` its own. */
export const Claim = d.struct({ word: d.u32, job: d.u32 });

/** Lists the faces of a box that `sides` names, a bit per direction, a world tree's leaves turning out from `trunk`. */
type Box = (region: number, low: d.v3i, size: d.v3i, sides: number, kind: number, shade: number, trunk: d.v2i) => void;

/**
 * The trees a ring's cell lists, each in a few boxes: a world recipe tree, its boxes shared over
 * the tile's lanes, the land's own grove tree, and the bench's trees whose foot stands in it.
 */
export function createTrees(terrain: Terrain, box: Box) {
  const { recipes } = terrain;
  const grownJobs = tgpu.workgroupVar(d.arrayOf(Grown, GROWN));
  const grownCount = tgpu.workgroupVar(d.atomic(d.u32));

  /**
   * Lists a recipe tree's boxes as the volume grows it, from its foot `foot` in a ring's cell
   * `spacing` wide over ground `top` high: the whole wood and the clusters' bodies of its template
   * `template`, turned by `turn`, its leaves of the kind `leaf`; the wood alone where it stands `bare`.
   * World trees use baked wood and fewer crown boxes at each step. Bench trees use their own
   * wood runs, leaving thin wood to the twig drawing at spacing 1.
   */
  const grownBoxes = (region: number, template: number, foot: d.v3i, turn: number, leaf: number, spacing: number, top: number, bare: boolean, bench: boolean, trunk: d.v2i) => {
    'use gpu';
    const grown = recipes.table.$.templates[template];
    // A world tree's wood as its template baked it for the ring, but a bare one's, which no
    // leaves hide: its runs the rings draw, which come first
    const ringed = !bench && !bare;
    const baked = grown.rings[region - 1];
    const from = std.select(grown.runs.x, baked.x, ringed);
    const runs = std.select(std.min(grown.boxed, grown.runs.y), baked.y, ringed);
    let last = d.vec3i(1 << 30);
    let lastSize = d.vec3i();
    for (let n = d.u32(0); n < runs; n++) {
      const run = recipes.table.$.runs[from + n];
      let low = d.vec3f(run.low);
      let high = d.vec3f(run.high);
      const thin = run.radius < recipesOf.FULL;
      if (thin) {
        // Thin wood that carries, past the twigs' reach, a cell across where it is thinner than one
        if (bench && spacing === 1) continue;
        const narrow = std.lt(high - low, d.vec3f(1));
        const middle = std.floor((low + high) * 0.5);
        low = std.select(low, middle, narrow);
        high = std.select(high, middle + 1, narrow);
      }
      const turned = recipes.turnedBounds(low, high, turn);
      const cells = recipes.cellsOf(turned.low, turned.high);
      let first = foot + cells.low;
      let size = d.vec3i(cells.size);
      // A rod's boxes overlap, so most fall in the cell its last one took
      if (thin && std.all(std.eq(first, last)) && std.all(std.eq(size, lastSize))) continue;
      if (thin) {
        last = d.vec3i(first);
        lastSize = d.vec3i(size);
      }
      // Wood standing on the foot reaches down to the cell's top
      if (cells.low.y === 0 && top < foot.y) {
        size = size + d.vec3i(0, foot.y - top, 0);
        first = d.vec3i(first.x, top, first.z);
      }
      // Under its crown, darker than a grove's trunk in the open
      box(region, first, size, 0x3f, run.kind, 0x55, trunk);
    }
    if (bare) return;
    const far = !bench && spacing > 2 && grown.far.y > 0;
    let first = grown.clusters.x;
    let count = grown.clusters.y;
    if (far) {
      first = std.select(grown.far.x, grown.far.x + (grown.far.y & 0xff), spacing >= GROVE);
      count = std.select(grown.far.y & 0xff, grown.far.y >>> 8, spacing >= GROVE);
    }
    for (let n = d.u32(0); n < count; n++) {
      const cluster = recipes.table.$.clusters[first + n];
      for (let c = d.u32(0); c < recipesOf.LAYERS; c++) {
        // A world tree's blob in the finest ring keeps its wide base and its tall core
        if ((cluster.box === 1 || spacing > 1 || (!bench && c === 1)) && c > 0) continue;
        let bounds = recipes.layerOf(cluster, c);
        if (spacing > 1) bounds = recipesOf.Bounds({ low: cluster.centre - cluster.half * MASS_REACH, high: cluster.centre + cluster.half * MASS_REACH });
        if (cluster.box === 1) bounds = recipesOf.Bounds({ low: cluster.centre - cluster.half, high: cluster.centre + cluster.half });
        const turned = recipes.turnedBounds(bounds.low, bounds.high, turn);
        const cells = recipes.cellsOf(turned.low, turned.high);
        const size = cells.size;
        if (std.any(std.le(size, d.vec3i()))) continue;
        const placed = crownBits(cells.low.y - grown.crown.x, grown.crown.y - cells.low.y - size.y);
        box(region, foot + cells.low, size, 0x3f, std.select(cluster.kind, leaf, cluster.kind === Kind.leaf), placed, trunk);
      }
    }
  };
  /** A ring's world tree as `grownBoxes` lists it, for the tile's lanes to share. */
  const grownJob = (region: number, template: number, foot: d.v3i, turn: number, leaf: number, spacing: number, top: number, bare: boolean, trunk: d.v2i) => {
    'use gpu';
    const grown = recipes.table.$.templates[template];
    const baked = grown.rings[region - 1];
    let first = grown.clusters.x;
    let count = grown.clusters.y;
    if (spacing > 2 && grown.far.y > 0) {
      first = std.select(grown.far.x, grown.far.x + (grown.far.y & 0xff), spacing >= GROVE);
      count = std.select(grown.far.y & 0xff, grown.far.y >>> 8, spacing >= GROVE);
    }
    return Grown({
      trunk,
      foot,
      top,
      turn,
      leaf,
      start: std.select(baked.x, grown.runs.x, bare),
      runs: std.select(baked.y, std.min(grown.boxed, grown.runs.y), bare),
      first,
      count: std.select(count, d.u32(0), bare),
      crown: grown.crown,
    });
  };
  const runCells = (job: d.Infer<typeof Grown>, n: number) => {
    'use gpu';
    const run = recipes.table.$.runs[job.start + n];
    let low = d.vec3f(run.low);
    let high = d.vec3f(run.high);
    const thin = run.radius < recipesOf.FULL;
    if (thin) {
      const narrow = std.lt(high - low, d.vec3f(1));
      const middle = std.floor((low + high) * 0.5);
      low = std.select(low, middle, narrow);
      high = std.select(high, middle + 1, narrow);
    }
    const turned = recipes.turnedBounds(low, high, job.turn);
    const cells = recipes.cellsOf(turned.low, turned.high);
    return RunCells({ low: cells.low, size: d.vec3i(cells.size), thin: std.select(d.u32(0), d.u32(1), thin) });
  };
  /**
   * Lists box `n` of a world tree for a tile's lane: its runs, then its clusters, as `grownBoxes`
   * lists them one after another. A thin run falling in the cells of the thin run before it is
   * left out, as there.
   */
  const grownItem = (region: number, job: d.Infer<typeof Grown>, n: number, spacing: number) => {
    'use gpu';
    if (n < job.runs) {
      const own = runCells(job, n);
      if (own.thin === 1) {
        let k = d.i32(n) - 1;
        while (k >= 0 && runCells(job, d.u32(k)).thin === 0) k--;
        if (k >= 0) {
          const before = runCells(job, d.u32(k));
          if (std.all(std.eq(before.low, own.low)) && std.all(std.eq(before.size, own.size))) return;
        }
      }
      let first = job.foot + own.low;
      let size = d.vec3i(own.size);
      if (own.low.y === 0 && job.top < job.foot.y) {
        size = size + d.vec3i(0, job.foot.y - job.top, 0);
        first = d.vec3i(first.x, job.top, first.z);
      }
      box(region, first, size, 0x3f, recipes.table.$.runs[job.start + n].kind, 0x55, job.trunk);
      return;
    }
    const cluster = recipes.table.$.clusters[job.first + n - job.runs];
    for (let c = d.u32(0); c < recipesOf.LAYERS; c++) {
      if ((cluster.box === 1 || spacing > 1 || c === 1) && c > 0) continue;
      let bounds = recipes.layerOf(cluster, c);
      if (spacing > 1) bounds = recipesOf.Bounds({ low: cluster.centre - cluster.half * MASS_REACH, high: cluster.centre + cluster.half * MASS_REACH });
      if (cluster.box === 1) bounds = recipesOf.Bounds({ low: cluster.centre - cluster.half, high: cluster.centre + cluster.half });
      const turned = recipes.turnedBounds(bounds.low, bounds.high, job.turn);
      const cells = recipes.cellsOf(turned.low, turned.high);
      const size = cells.size;
      if (std.any(std.le(size, d.vec3i()))) continue;
      const placed = crownBits(cells.low.y - job.crown.x, job.crown.y - cells.low.y - size.y);
      box(region, job.foot + cells.low, size, 0x3f, std.select(cluster.kind, job.leaf, cluster.kind === Kind.leaf), placed, job.trunk);
    }
  };

  /** Starts the tile's shared world trees, from one lane before the others claim theirs. */
  const start = () => {
    'use gpu';
    std.atomicStore(grownCount.$, 0);
  };
  /**
   * A lane's world tree, if its cell of `level`'s ring holds one: its word, read once as a palm's
   * reads the ground round it, and its place among the trees whose boxes the tile's lanes share,
   * as many as it has room for.
   */
  const claim = (level: number, cell: d.Infer<typeof RingCell>) => {
    'use gpu';
    if (!recipes.replaces(cell.column)) return Claim({ word: 0, job: NO_JOB });
    const trunk = trunkOf(cell.at);
    const word = recipes.wordOf(trunk, cell.column);
    // A felled tree's word is 0: nothing stands there, where template 0 would stand with leaves of air
    if (word === 0) return Claim({ word: 0, job: NO_JOB });
    const job = std.atomicAdd(grownCount.$, 1);
    if (job < GROWN) {
      const foot = d.vec3i(trunk.x, cell.top + treeOf(cell.column).rise, trunk.y);
      grownJobs.$[job] = grownJob(level + 1, recipesOf.treeTemplateOf(word), foot, recipesOf.treeTurnOf(word), recipesOf.crownOf(word), d.i32(1) << level, cell.top, cell.kind === Kind.ash, d.vec2i(trunk));
    }
    return Claim({ word, job });
  };
  /** The tile's world trees, their boxes shared out over its lanes. */
  const listGrown = (level: number, lane: number, lanes: number) => {
    'use gpu';
    const jobs = std.min(std.atomicLoad(grownCount.$), GROWN);
    for (let j = d.u32(0); j < jobs; j++) {
      const job = Grown(grownJobs.$[j]);
      for (let n = lane; n < job.runs + job.count; n += d.u32(lanes)) grownItem(level + 1, job, n, d.i32(1) << level);
    }
  };
  /**
   * Lists the trees of a cell of `level`'s ring but the world tree the tile's lanes share: a world
   * recipe tree of its own as `claimed`, the land's own tree in a few boxes, and the bench's trees
   * whose foot stands in it.
   */
  const list = (level: number, cell: d.Infer<typeof RingCell>, claimed: d.Infer<typeof Claim>) => {
    'use gpu';
    const region = level + 1;
    const spacing = d.i32(1) << level;
    const at = cell.at;
    const top = cell.top;
    const low = d.vec3i(at.x, top, at.y);
    const tree = treeOf(cell.column);
    if (recipes.replaces(cell.column)) {
      // A world recipe tree, as the volume grows it, on its foot at the grove's trunk; its thin wood
      // that carries a mass, a palm's trunk too, stands a cell across in every ring, as far as its leaves
      if (claimed.word !== 0 && claimed.job >= GROWN) {
        const trunk = trunkOf(at);
        const foot = d.vec3i(trunk.x, top + tree.rise, trunk.y);
        const word = claimed.word;
        grownBoxes(region, recipesOf.treeTemplateOf(word), foot, recipesOf.treeTurnOf(word), recipesOf.crownOf(word), spacing, top, cell.kind === Kind.ash, false, d.vec2i(trunk));
      }
    } else if (tree.tall > 0 && !recipes.felledAt(at)) {
      // A grove's own tree felled this session stands nowhere, as a felled world tree's word is 0
      const offset = std.select(tree.offset, tree.offset * 2 + 1, spacing === GROVE);
      const foot = low + d.vec3i(offset.x, tree.rise, offset.y);
      // The crowns of `land.treeAt` in a few boxes each, on a trunk that reaches down to the
      // cell's top where the cell lies under the tree's own column
      const tall = tree.tall;
      const leaf = tree.leaf;
      const sunk = std.max(tree.rise, 0);
      const trunk = d.vec3i(foot.x, top + std.min(tree.rise, 0), foot.z);
      const bark = std.select(d.u32(Kind.wood), d.u32(Kind.bark), leaf === Kind.birch);
      const turn = turnOf(foot.xz);
      if (cell.kind === Kind.ash) {
        // A tree on burnt ground stands bare, its trunk alone
        const part = shapeBox(leaf, tall, turn, 0);
        box(region, trunk, part.size + d.vec3i(0, sunk, 0), 0x33, bark, 0xaa, d.vec2i(NO_TRUNK));
      } else if (spacing < GROVE) {
        // The tree's shape, box for box as the volume grows it, each placed in the crown's height
        let crownLow = d.i32(64);
        let crownHigh = d.i32(-64);
        for (let n = d.u32(1); n < SHAPE_BOXES; n++) {
          const part = shapeBox(leaf, tall, turn, n);
          if (part.size.y <= 0) continue;
          crownLow = std.min(crownLow, part.low.y);
          crownHigh = std.max(crownHigh, part.low.y + part.size.y);
        }
        for (let n = d.u32(0); n < SHAPE_BOXES; n++) {
          const part = shapeBox(leaf, tall, turn, n);
          if (part.size.y <= 0) continue;
          const placed = crownBits(part.low.y - crownLow, crownHigh - part.low.y - part.size.y);
          if (n === 0) box(region, trunk, part.size + d.vec3i(0, sunk, 0), 0x33, bark, 0xaa, d.vec2i(NO_TRUNK));
          else if (n === 3) {
            // The cross's second box stands as its two arms past the first, which would otherwise
            // list its top and bottom twice over where they cross
            const across = shapeBox(leaf, tall, turn, 2);
            const near = across.low.z - part.low.z;
            const far = part.low.z + part.size.z - across.low.z - across.size.z;
            if (near > 0) box(region, foot + part.low, d.vec3i(part.size.x, part.size.y, near), 0x2f, leaf, placed, d.vec2i(NO_TRUNK));
            if (far > 0) box(region, foot + d.vec3i(part.low.x, part.low.y, across.low.z + across.size.z), d.vec3i(part.size.x, part.size.y, far), 0x1f, leaf, placed, d.vec2i(NO_TRUNK));
          } else box(region, foot + part.low, part.size, 0x3f, leaf, placed, d.vec2i(NO_TRUNK));
        }
      } else {
        // A grove's cell holds its tree in two boxes, its trunk under its crown or a fir's two tiers
        for (let n = d.u32(0); n < 2; n++) {
          const part = groveBox(leaf, tall, turn, n);
          const trunked = n === 0 && leaf !== Kind.fir;
          const kind = std.select(leaf, bark, trunked);
          const first = std.select(foot + part.low, trunk, trunked);
          const size = part.size + d.vec3i(0, std.select(d.i32(0), sunk, trunked), 0);
          box(region, first, size, std.select(d.u32(0x37), d.u32(0x33), trunked), kind, std.select(crownBits(0, 0), d.u32(0xaa), trunked), d.vec2i(NO_TRUNK));
        }
      }
    }
    // The bench's trees whose foot stands in this cell
    const ids = recipes.idsAt(at);
    for (let k = 0; k < recipesOf.SLOTS; k++) {
      const id = ids[k];
      if (id < 0) break;
      const foot = recipes.table.$.trees[id].foot;
      if (std.any(std.lt(foot.xz, at)) || std.any(std.ge(foot.xz, at + spacing))) continue;
      grownBoxes(region, d.u32(id), foot, d.u32(0), d.u32(Kind.leaf), spacing, top, cell.kind === Kind.ash, true, d.vec2i(NO_TRUNK));
    }
  };

  return { start, claim, list, listGrown };
}
