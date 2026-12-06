import { cameras, passes, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { VIEW } from '../app/reach.ts';
import { FADE, FADING, keptOf, TURNS } from '../render/lod.ts';
import { cornerOf } from '../render/faces/pack.ts';
import { LEVELS, levelReach, MARGIN, SPAN, STRIP, WATERS, WETS, type Terrain } from '../terrain/terrain.ts';
import { CEILING, LEVEL, STOREYS, VOLUME } from '../world/cells.ts';
import { seaOf, surfaceOf, wetOf } from '../world/land.ts';
import { banksOf, edgeOf, lipOf, riseOf } from './edges.ts';
import { beds, boxCorners, lineOf, Wave, WET, waterline, type Fluid } from './fluid.ts';
import type { Levels } from './held.ts';
import type { Land } from './optics.ts';

/**
 * Far water past level 0 joins a higher neighbour only while the neighbour stands less than this
 * many cells a cell over it: a coarser level's ground under a cell that straddles a cliff lies at
 * the cliff's foot, so the side's edge, taken against that ground alone, would join water across
 * the cliff. A cell of level 0 is one column, its ground its own, so it joins as the window's do.
 */
const JOINS = 2;
const Surface = d.struct({ position: d.vec4f, world: d.vec3f });
/**
 * The runs the list holds, of every run level, tops and shelves together, in each of its two
 * halves: roughly three times the peak observed in dense water views (~11 000).
 */
const POOL = (1 << 15) * VIEW * VIEW;
/** The most cells a run covers, a top whose corners meet as one along x or a shelf's. */
const RUN = 32 * VIEW;
/**
 * A run of cells along x that hold water, from its first cell's corner: its `kind`, as `kindOf`
 * reads it, the lowest ground under it, and the heights its top's corners meet the tops beside it
 * at, at its low then high x, along its low z then its high z. A shelf's bed is its floor and its
 * corners its surface.
 */
const Run = d.struct({ x: d.i32, z: d.i32, kind: d.u32, bed: d.f32, corners: d.vec4f });
/** The fields of a run's `kind` word: its cells in the low bits, its level from bit `levelAt`, and the `shelf` bit. */
export const RUN_FIELDS = { cells: 0xffff, levelAt: 16, levels: 0xff, shelf: 1 << 24 } as const;
/** What a run's `kind` word holds: how many cells it covers, its level, and whether it stands on a space other than its cells' grounds'. */
export const RunKind = d.struct({ cells: d.u32, level: d.u32, shelf: d.bool });
/** A run's `kind` word, of `cells` cells at `level`, a shelf's or a ground's. */
export const kindWord = (cells: number, level: number, shelf: boolean) => {
  'use gpu';
  return d.u32(cells) | (d.u32(level) << RUN_FIELDS.levelAt) | std.select(d.u32(0), d.u32(RUN_FIELDS.shelf), shelf);
};
/** What a run's `kind` word holds. */
export const kindOf = (word: number) => {
  'use gpu';
  return RunKind({ cells: word & RUN_FIELDS.cells, level: (word >>> RUN_FIELDS.levelAt) & RUN_FIELDS.levels, shelf: (word & RUN_FIELDS.shelf) !== 0 });
};
/** Whether the box from `low` to `high` reaches into a plane's side of clip space: its corner farthest along the plane's normal does. */
const reachesInto = (plane: d.v4f, low: d.v3f, high: d.v3f) => {
  'use gpu';
  return std.dot(plane, d.vec4f(std.select(low, high, std.ge(plane.xyz, d.vec3f())), 1)) >= 0;
};
/**
 * Whether a box, grown `BOUNDS` each way, may lie in the view, its sides widened by `EDGES`: false
 * only where it lies wholly outside one of the view's six planes, as `cameras.sees` tests a sphere.
 * A box takes the planes far closer than a sphere about it where it stands tall or long.
 */
const seesBox = (view: cameras.Camera, low: d.v3f, high: d.v3f) => {
  'use gpu';
  const rows = std.transpose(view.viewProjection);
  const x = rows.columns[0];
  const y = rows.columns[1];
  const z = rows.columns[2];
  const w = rows.columns[3];
  const wide = w * EDGES;
  const from = low - BOUNDS;
  const to = high + BOUNDS;
  return (
    reachesInto(wide + x, from, to) &&
    reachesInto(wide - x, from, to) &&
    reachesInto(wide + y, from, to) &&
    reachesInto(wide - y, from, to) &&
    reachesInto(z, from, to) &&
    reachesInto(w - z, from, to)
  );
};
/** The four cells beside one. */
const BESIDE = tgpu.const(d.arrayOf(d.vec2i, 4), [d.vec2i(-1, 0), d.vec2i(1, 0), d.vec2i(0, -1), d.vec2i(0, 1)]);
/** A run's top and the four sides that stand from it, six vertices each. */
const FACES = 5;
/** A draw of boxed cells, `CELL` vertices each, or of runs, `FACES` quads each, and how many runs it has had no room to list. */
const Draw = d.struct({ vertexCount: d.atomic(d.u32), instanceCount: d.u32, firstVertex: d.u32, firstInstance: d.u32, lost: d.atomic(d.u32) });
const DRAW = d.sizeOf(Draw);
/**
 * The levels below this draw each boxed cell's top through corners it shares with the cells
 * beside, so a slope is one surface, listed from chunks of `CHUNK` by `CHUNK` cells; the levels
 * from it draw runs.
 */
const CHUNKED = 2;
const CHUNK = 16 * VIEW;
const CHUNKS = (SPAN / CHUNK) ** 2;
/** The cells of a level's map, the most a chunked level may box. */
const CELLS = SPAN * SPAN;
/** A cell's top and its two sides that may face the eye, six vertices each. */
const CELL = 18;
/** The vertices of a chunked level's draw, and where the runs' start, a run's `FACES` quads each. */
const CHUNKED_VERTICES = CELLS * CELL;
const RUNS_FROM = CHUNKED * CHUNKED_VERTICES;
const RUN_VERTICES = FACES * 6;
/** A chunk of a level's map that holds boxed cells, by its first cell, with a bit for each of its cells that is boxed. */
const Chunk = d.struct({ cell: d.vec2i, boxed: d.arrayOf(d.u32, (CHUNK * CHUNK) / 32) });
/**
 * The strips of a level's map, the rows whose changes the terrain reports together and a chunk's:
 * a change lists again only the strips it reaches, and the rest of the list carries over.
 */
const STRIPS = SPAN / STRIP;
/** Chunks along a level's map, and the words of a chunk's bits. */
const CHUNKS_ALONG = SPAN / CHUNK;
const CHUNK_WORDS = (CHUNK * CHUNK) / 32;
/** The four cells about a level's corner: each one's ground, its water's top or, dry, its ground's, and its water's surface. */
const Stands = d.struct({ floors: d.vec4f, levels: d.vec4f, surfaces: d.vec4f });
/**
 * A corner of a box, from the eye, with its level, its normal, how deep the water stands under it
 * as the window's corners say it, or -1 where the land's depth says it, and, on a side, the way it faces.
 */
const Top = d.struct({ position: d.vec4f, near: d.vec3f, level: d.u32, normal: d.vec3f, deep: d.f32, facing: d.vec2f });
const NOWHERE = d.vec4f(0, 0, 2, 1);
/**
 * Over any height a box may stand: its top no higher than water over the tallest column, its
 * sides no lower than a cell under the ground, which never lies under 0.
 */
const TALLEST = 2 * CEILING;
/** How far past its own a box's bounds reach, so rounding never culls a box the view holds. */
const BOUNDS = 1;
/**
 * How much wider than the view the culling takes the screen, so the jitter the pass adds, under a
 * pixel, never moves onto it a box culled past its edge, down to a picture 40 pixels across.
 */
const EDGES = 1.05;
/** How far the surface's plane reaches from the eye, past the farthest level. */
const REACH = 36000;
/** How far over the window's water at its edge a far box's side may stand and still not show. */
const SLIVER = 0.1;
/**
 * The plane's eight quads around the window, as which side of the window each corner takes on x
 * and z: 0 the far side, 1 the window's near edge, 2 its far edge, 3 the far side beyond. They
 * share every edge they meet along, so no pixel falls between them.
 */
const AROUND = tgpu.const(d.arrayOf(d.vec4u, 8), [
  d.vec4u(0, 1, 0, 1),
  d.vec4u(1, 2, 0, 1),
  d.vec4u(2, 3, 0, 1),
  d.vec4u(0, 1, 1, 2),
  d.vec4u(2, 3, 1, 2),
  d.vec4u(0, 1, 2, 3),
  d.vec4u(1, 2, 2, 3),
  d.vec4u(2, 3, 2, 3),
]);

/**
 * The water's geometry past the window: the sea's plane around it in depth, and boxes over the
 * cells whose water stands other than the sea's, listed from the levels' maps into runs and chunks
 * and drawn into the waterline the sea reads.
 */
export function create(
  root: TgpuRoot,
  land: Land,
  terrain: Terrain,
  fluid: Fluid,
  maps: Levels,
  faces: {
    /** The finer and coarser levels whose land a pixel may draw at a depth, with the nearest depth its fades laid. */
    readonly levelsAt: (pixel: d.v2f, land: number, nearer: number) => d.v2i;
  },
) {
  const { map, where, spacingOf, indexOf, cellIn, heldIn, wetsIn, caveIn, wetIn, shelfIn, waterWordAt, bandOf } = maps;
  /** The run list's two halves: the draw reads one while a listing fills the other from it. */
  const runs = root.createBuffer(d.arrayOf(Run, 2 * POOL)).$usage('storage');
  const listed = runs.as('readonly');
  const listing = runs.as('mutable');
  /** Each chunked level's draw, then a draw of each half of the run list. */
  const draws = root.createBuffer(d.arrayOf(Draw, CHUNKED + 2)).$usage('storage', 'indirect');
  const counts = draws.as('mutable');
  /** The boxed cells each chunked level's draw reads, `CELLS` places a level, a cell's x in the low 16 bits and its z in the high. */
  const boxedCells = root.createBuffer(d.arrayOf(d.u32, CHUNKED * CELLS)).$usage('storage');
  const boxedListed = boxedCells.as('readonly');
  const boxing = boxedCells.as('mutable');
  const stale = root.createUniform(d.u32);
  /** The strips each listing level lists again, `STRIPS` bits a level, two levels a word. */
  const strips = root.createUniform(d.vec4u);
  /** The half of the run list a listing fills. */
  const filling = root.createUniform(d.u32);
  /** Each chunk of the chunked levels, in its own place, kept between listings. */
  const stripChunks = root.createBuffer(d.arrayOf(Chunk, CHUNKED * CHUNKS)).$usage('storage');
  const stripping = stripChunks.as('mutable');
  /** How many times the window has stepped, and how many it had when each level was last listed. */
  let stepped = 0;
  const listedAt = Array.from({ length: LEVELS }, () => -1);
  /** The half of the run list the draws read. */
  let half = 0;
  draws.write(
    Array.from({ length: CHUNKED + 2 }, (_, draw) => ({
      vertexCount: 0,
      instanceCount: 1,
      firstVertex: draw < CHUNKED ? draw * CHUNKED_VERTICES : RUNS_FROM + (draw - CHUNKED) * POOL * RUN_VERTICES,
      firstInstance: 0,
      lost: 0,
    })),
  );

  /** Whether a level lists its strip again. */
  const listsStrip = (level: number, strip: number) => {
    'use gpu';
    return ((strips.$[level >>> 1] >>> ((level & 1) * STRIPS + strip)) & 1) !== 0;
  };
  /**
   * Puts a run into the half of the list a listing fills, or, where that half is full, counts it
   * lost: the list's room is the one budget every level's runs share.
   */
  const append = (x: number, z: number, kind: number, bed: number, corners: d.v4f) => {
    'use gpu';
    const draw = CHUNKED + filling.$;
    const slot = std.intdiv(std.atomicAdd(counts.$[draw].vertexCount, RUN_VERTICES), RUN_VERTICES);
    if (slot >= POOL) {
      std.atomicSub(counts.$[draw].vertexCount, RUN_VERTICES);
      std.atomicAdd(counts.$[draw].lost, 1);
      return;
    }
    listing.$[filling.$ * POOL + slot] = Run({ x, z, kind, bed, corners });
  };

  /**
   * The surface of the water over a cell of a level's map and how deep it stands over the stretch
   * it lies on, on level 0 the window's own column there; a surface of -1e9 where it is dry or past
   * the map.
   */
  const waterIn = (level: number, cell: d.v2i) => {
    'use gpu';
    const column = d.vec2i(where.$.levels[level].xy) + cell * (d.i32(1) << d.u32(level));
    if (level === 0 && fluid.inside(column)) {
      const held = fluid.columnAt(column);
      return d.vec2f(std.select(d.f32(-1e9), held.x + held.y, held.y > WET), held.y);
    }
    if (std.any(std.lt(cell, d.vec2i())) || std.any(std.ge(cell, d.vec2i(SPAN)))) return d.vec2f(-1e9, 0);
    const held = heldIn(indexOf(level, cell));
    return d.vec2f(std.select(d.f32(-1e9), held.surface, held.wet), std.max(held.surface - held.ground, 0));
  };
  /** The surface of the water over a cell of a level's map, on level 0 the window's own column there, and -1e9 where it is dry. */
  const surfaceIn = (level: number, cell: d.v2i) => {
    'use gpu';
    return waterIn(level, cell).x;
  };
  /**
   * What a cell of a level's map stands on, how high its water's top or, dry, its ground stands,
   * and its water's surface, -1e9 where it is dry; on level 0 the window's own column there, and a
   * top of 1e9 past the map.
   */
  const standIn = (level: number, cell: d.v2i) => {
    'use gpu';
    const column = d.vec2i(where.$.levels[level].xy) + cell * (d.i32(1) << d.u32(level));
    if (level === 0 && fluid.inside(column)) {
      const held = fluid.columnAt(column);
      const top = held.x + held.y;
      return d.vec3f(held.x, top, std.select(d.f32(-1e9), top, held.y > WET));
    }
    if (std.any(std.lt(cell, d.vec2i())) || std.any(std.ge(cell, d.vec2i(SPAN)))) return d.vec3f(0, 1e9, -1e9);
    const held = heldIn(indexOf(level, cell));
    return d.vec3f(held.ground, std.select(held.ground, std.max(held.surface, held.ground), held.wet), std.select(d.f32(-1e9), held.surface, held.wet));
  };
  /** The four cells about a level's corner as `standIn` reads them, each read once. */
  const standsAt = (level: number, corner: d.v2i) => {
    'use gpu';
    let floors = d.vec4f();
    let levels = d.vec4f();
    let surfaces = d.vec4f();
    for (let n = 0; n < 4; n++) {
      const stand = standIn(level, corner - d.vec2i(n & 1, n >> 1));
      floors[n] = stand.x;
      levels[n] = stand.y;
      surfaces[n] = stand.z;
    }
    return Stands({ floors, levels, surfaces });
  };
  /**
   * How high a level's corner of a cell whose top is `own` rises towards the water of a cell about
   * it, its surface and depth, and how much of it it joins, as the window's corners do.
   */
  const riseIn = (held: d.v2f, own: number, spacing: number, level: number) => {
    'use gpu';
    if (held.x < -1e8 || (level > 0 && held.x - own >= JOINS * spacing)) return d.vec2f(own, 0);
    return riseOf(d.vec2f(held.x - held.y, held.x), d.vec2f(own));
  };
  /**
   * About a corner of a level's cells, as the window's corners take it: the height a cell whose
   * water's top and depth are `own` meets it at, the mean depth of the water about it it joins, and
   * how much of that water is one body with its own, the weight its tilt takes the corner at. Water
   * below the cell's across an open side, as the pool under a fall, runs apart from it: it shares
   * as far as the side between them would join, so a lip keeps its own depth and its tilt the lake's.
   */
  const aroundAt = (level: number, corner: d.v2i, own: d.v2f) => {
    'use gpu';
    const spacing = spacingOf(level);
    const stands = standsAt(level, corner);
    let top = d.f32(-1e9);
    let deep = d.f32(0);
    let shares = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const held = d.vec2f(stands.surfaces[n], stands.levels[n] - stands.floors[n]);
      const rise = riseIn(held, own.x, spacing, level);
      if (rise.y <= 0) continue;
      top = std.max(top, rise.x);
      let share = rise.y;
      if (held.x < own.x) share *= edgeOf(d.vec2f(own.x - own.y, own.x), d.vec2f(held.x - held.y, held.x)).joined;
      deep += held.y * share;
      shares += share;
    }
    const lip = lipOf(stands.floors, stands.levels);
    if (lip.y > 0) top = std.mix(top, std.min(top, lip.x), lip.y);
    return d.vec3f(top, deep / std.max(shares, 1e-4), shares);
  };
  /** The height the tops about a corner of a level's cells meet a cell whose top is `own` at, as the window's corners do. */
  const cornerAt = (level: number, corner: d.v2i, own: number) => {
    'use gpu';
    const spacing = spacingOf(level);
    const stands = standsAt(level, corner);
    let top = own;
    for (let n = 0; n < 4; n++) {
      const rise = riseIn(d.vec2f(stands.surfaces[n], stands.levels[n] - stands.floors[n]), own, spacing, level);
      if (rise.y > 0) top = std.max(top, rise.x);
    }
    const lip = lipOf(stands.floors, stands.levels);
    if (lip.y > 0) top = std.mix(top, std.min(top, lip.x), lip.y);
    return top;
  };
  /** The heights a cell's top meets the tops about it at: at its low then high x, along its low z then its high z. */
  const cornersOf = (level: number, cell: d.v2i) => {
    'use gpu';
    const own = surfaceIn(level, cell);
    return d.vec4f(cornerAt(level, cell, own), cornerAt(level, cell + d.vec2i(1, 0), own), cornerAt(level, cell + d.vec2i(0, 1), own), cornerAt(level, cell + d.vec2i(1, 1), own));
  };
  /**
   * The lowest the land a level draws over the cells from `from` to `to` may stand: the ground of
   * those cells and the cells about them, which its smoothing blends, and of the coarser level's
   * there, which its morph slides it towards.
   */
  const lowestOver = (level: number, from: d.v2i, to: d.v2i) => {
    'use gpu';
    const spacing = spacingOf(level);
    const low = d.vec2f(where.$.levels[level].xy);
    let lowest = d.f32(1e9);
    for (let z = from.y - 1; z <= to.y + 1; z++) {
      for (let x = from.x - 1; x <= to.x + 1; x++) {
        const at = low + (d.vec2f(d.f32(x), d.f32(z)) + 0.5) * spacing;
        lowest = std.min(lowest, heldIn(cellIn(level, at)).ground);
        if (level + 1 < LEVELS) lowest = std.min(lowest, heldIn(cellIn(level + 1, at)).ground);
      }
    }
    return lowest;
  };
  /**
   * Whether a cell of a level's map draws its water as a box: water other than the sea, even under
   * its map's ground, which the land drawn there may dip below, or the sea beside a cell whose
   * water, or land as low as the morph may slide it, may lie lower than the sea's surface, or
   * beside the window, whose water meets it there; never a cell wholly in the window, so a run
   * ends at the window's edge with a side there.
   */
  const boxed = (level: number, cell: d.v2i) => {
    'use gpu';
    const spacing = d.i32(1) << d.u32(level);
    const corner = d.vec2i(where.$.levels[level].xy) + cell * spacing;
    if (fluid.inside(corner) && fluid.inside(corner + spacing - 1)) return false;
    const held = heldIn(indexOf(level, cell));
    if (held.wet && !held.sea) return true;
    if (!held.sea) return false;
    let lower = false;
    for (let n = 0; n < 4; n++) {
      const there = heldIn(indexOf(level, cell + BESIDE.$[n]));
      const top = std.select(there.ground, std.max(there.surface, there.ground), there.wet);
      const beside = corner + BESIDE.$[n] * spacing;
      if (!there.sea && top - d.f32(spacing * TURNS) < held.surface) lower = true;
      if (fluid.inside(beside) && fluid.inside(beside + spacing - 1)) lower = true;
    }
    return lower;
  };

  /**
   * The sea's plane around the window, in depth alone: eight quads reaching past the far land,
   * framing the window, where the fluid's water stands instead.
   */
  const planeAt = (vertexIndex: number) => {
    'use gpu';
    const corner = d.vec2u(cornerOf(vertexIndex));
    const sides = AROUND.$[std.intdiv(vertexIndex, 6)];
    const eye = cameras.current.$.position.xz;
    const window = d.vec2f(fluid.cornerOf());
    // The edges by selects: an array value indexed at runtime is what took Chrome's GPU process
    // down on Adreno 7xx in snowfall
    const x = sides[corner.x];
    const z = sides[2 + corner.y];
    const xz = d.vec2f(
      std.select(std.select(eye.x - REACH, window.x, x === 1), std.select(window.x + VOLUME, eye.x + REACH, x === 3), x >= 2),
      std.select(std.select(eye.y - REACH, window.y, z === 1), std.select(window.y + VOLUME, eye.y + REACH, z === 3), z >= 2),
    );
    const world = d.vec3f(xz.x, LEVEL, xz.y);
    return Surface({ position: cameras.current.$.viewProjection * d.vec4f(world, 1), world });
  };

  /**
   * Lists, on the levels whose bit `stale` has past the volume's, the runs of cells whose water
   * draws as a box, each from its first cell to where the surface strays a hundredth from the
   * first's, the boxes end or a `RUN`-cell segment does, with the lowest the land drawn over it may
   * stand. A thread walks a segment, so every such cell lies in exactly one run however its surface
   * slopes.
   */
  const listTops = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const level = id.z + CHUNKED;
      if (((stale.$ >>> (level + 1)) & 1) === 0) return;
      const strip = std.intdiv(id.y, STRIP);
      if (!listsStrip(level, strip)) return;
      const spacing = d.i32(1) << level;
      const end = (id.x + 1) * RUN;
      let x = id.x * RUN;
      while (x < end) {
        let length = d.u32(1);
        const cell = d.vec2i(d.i32(x), d.i32(id.y));
        if (boxed(level, cell)) {
          // A run goes on while its cells' corners keep to the slope along x of its first's, so its
          // top is one quad however a plane of water tilts
          const first = cornersOf(d.i32(level), cell);
          const slope = d.vec4f(first.y - first.x, first.y - first.x, first.w - first.z, first.w - first.z);
          while (x + length < end && boxed(level, cell + d.vec2i(d.i32(length), 0))) {
            const next = cornersOf(d.i32(level), cell + d.vec2i(d.i32(length), 0));
            if (std.any(std.ge(std.abs(next - first - slope * d.f32(length)), d.vec4f(0.01)))) break;
            length++;
          }
          const corners = d.vec4f(first.x, first.y + slope.y * d.f32(length - 1), first.z, first.w + slope.w * d.f32(length - 1));
          const bed = lowestOver(d.i32(level), cell, d.vec2i(d.i32(x + length) - 1, d.i32(id.y)));
          const corner = where.$.levels[level].xy + d.vec2i(d.i32(x), d.i32(id.y)) * spacing;
          append(corner.x, corner.y, kindWord(length, level, false), bed, corners);
        }
        x += length;
      }
    }),
  });

  /** The wet list for a cell whose shelves are not drawn by the live window. */
  const shelvesOf = (level: number, cell: d.v2i) => {
    'use gpu';
    const spacing = d.i32(1) << d.u32(level);
    const corner = d.vec2i(where.$.levels[level].xy) + cell * spacing;
    if (fluid.ownsShelves(corner) && fluid.ownsShelves(corner + spacing - 1)) return d.u32(0);
    return map.$[WETS + indexOf(level, cell)];
  };
  /**
   * The space the wet list at `block` lists on the floor of `wet`, a floor and surface, with its
   * surface within 2/256 of the surface of `wet`; a surface of -1e9 where it lists none. For a
   * `cave`, any band of caves with that surface: rock hides the floors, which change cell to cell.
   */
  const matchIn = (block: number, wet: d.v2f, cave: boolean) => {
    'use gpu';
    let found = d.vec2f(0, -1e9);
    for (let i = d.u32(0); i < wetsIn(block); i++) {
      const other = wetIn(block, i);
      if (caveIn(block, i) === cave && (cave || other.x === wet.x) && std.abs(other.y - wet.y) <= 2 / 256) found = d.vec2f(other);
    }
    return found;
  };
  /**
   * Lists, on the levels whose bit `stale` has past the volume's, the runs of cells past the window
   * that hold water in a space other than their grounds', one for each space, each from its first cell to
   * where the floor changes, the surface strays 2/256 from the cell before's or a `RUN`-cell
   * segment ends; a run of caves keeps on over floors that change, on its first cell's.
   */
  const listShelves = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const level = id.z;
      if (((stale.$ >>> (level + 1)) & 1) === 0) return;
      const strip = std.intdiv(id.y, STRIP);
      if (!listsStrip(level, strip)) return;
      const spacing = d.i32(1) << level;
      const start = id.x * RUN;
      const end = start + RUN;
      for (let x = start; x < end; x++) {
        const cell = d.vec2i(d.i32(x), d.i32(id.y));
        const block = shelvesOf(d.i32(level), cell);
        for (let i = d.u32(0); i < wetsIn(block); i++) {
          const first = wetIn(block, i);
          const cave = caveIn(block, i);
          if (x > start && matchIn(shelvesOf(d.i32(level), cell - d.vec2i(1, 0)), first, cave).y > -1e8) continue;
          let length = d.u32(1);
          let wet = d.vec2f(first);
          while (x + length < end) {
            const next = matchIn(shelvesOf(d.i32(level), cell + d.vec2i(d.i32(length), 0)), wet, cave);
            if (next.y < -1e8) break;
            wet = d.vec2f(next);
            length++;
          }
          const corner = where.$.levels[level].xy + cell * spacing;
          append(corner.x, corner.y, kindWord(length, level, true), first.x, d.vec4f(first.y));
        }
      }
    }),
  });

  /**
   * Lists, on the chunked levels whose bit `stale` has past the volume's, each chunk of the strips
   * they list again into its own place, with a bit for each of its cells that is boxed.
   */
  const listChunks = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const level = id.z;
      if (((stale.$ >>> (level + 1)) & 1) === 0) return;
      if (!listsStrip(level, id.y)) return;
      const first = d.vec2i(d.i32(id.x * CHUNK), d.i32(id.y * CHUNK));
      const cells = d.arrayOf(d.u32, (CHUNK * CHUNK) / 32)();
      for (let n = d.u32(0); n < CHUNK * CHUNK; n++) {
        if (boxed(level, first + d.vec2i(d.i32(n % CHUNK), d.i32(std.intdiv(n, CHUNK))))) cells[n >>> 5] = cells[n >>> 5] | (d.u32(1) << (n & 31));
      }
      stripping.$[level * CHUNKS + id.y * CHUNKS_ALONG + id.x] = Chunk({ cell: first, boxed: cells });
    }),
  });

  /**
   * Carries into the half of the run list a listing fills each run of the other half whose strip
   * its level does not list again. A run whose row lies off its level's map no longer draws.
   */
  const carry = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const from = 1 - filling.$;
      if (id.x >= std.intdiv(std.atomicLoad(counts.$[CHUNKED + from].vertexCount), RUN_VERTICES)) return;
      const run = Run(listing.$[from * POOL + id.x]);
      const kind = kindOf(run.kind);
      const row = (run.z - where.$.levels[kind.level].y) >> kind.level;
      if (row < 0 || row >= SPAN) return;
      if (((stale.$ >>> (kind.level + 1)) & 1) !== 0 && listsStrip(kind.level, std.intdiv(d.u32(row), STRIP))) return;
      append(run.x, run.z, run.kind, run.bed, run.corners);
    }),
  });

  /**
   * Gathers a listing chunked level's boxed cells, a workgroup to a strip of its chunks and a thread
   * to a chunk, into the list its draw reads: a chunk takes room for exactly the cells it boxes, so
   * the draw runs over boxed cells alone. A level boxes at most every cell of its map, so none goes
   * unlisted.
   */
  const gatherChunks = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [CHUNKS_ALONG], in: { group: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ group, lid }) => {
      'use gpu';
      const strip = group.x;
      const level = group.y;
      if (((stale.$ >>> (level + 1)) & 1) === 0) return;
      const chunk = level * CHUNKS + strip * CHUNKS_ALONG + lid;
      let count = d.u32(0);
      for (let n = 0; n < CHUNK_WORDS; n++) count += std.countOneBits(stripping.$[chunk].boxed[n]);
      if (count === 0) return;
      let slot = level * CELLS + std.intdiv(std.atomicAdd(counts.$[level].vertexCount, count * CELL), CELL);
      const first = stripping.$[chunk].cell;
      for (let n = d.u32(0); n < CHUNK_WORDS; n++) {
        let bits = stripping.$[chunk].boxed[n];
        while (bits !== 0) {
          const at = n * 32 + std.countTrailingZeros(bits);
          const cell = first + d.vec2i(d.i32(at % CHUNK), d.i32(std.intdiv(at, CHUNK)));
          boxing.$[slot] = d.u32(cell.x) | (d.u32(cell.y) << 16);
          slot++;
          bits = bits & (bits - 1);
        }
      }
    }),
  });

  /**
   * A corner of a boxed cell of a chunked level: its top, through corners it shares with the cells
   * beside, each at the height and with the normal and depth the window's corners would take
   * there, so a slope is one surface and the window's edge meets it; or the side of the two that
   * may face the eye, from those corners down past the lowest the land drawn there may stand.
   * Behind water its top meets, a side lies under that water's top and shows only where that top
   * is not drawn, so the box stays whole. Nowhere where the cell is dry now, lies wholly outside the
   * view or past its level's band, or where the side faces away.
   */
  const cellAt = (vertexIndex: number) => {
    'use gpu';
    const level = std.intdiv(vertexIndex, CHUNKED_VERTICES);
    const packed = boxedListed.$[level * CELLS + std.intdiv(vertexIndex % CHUNKED_VERTICES, CELL)];
    const face = std.intdiv(vertexIndex % CELL, 6);
    const quad = boxCorners.$[vertexIndex % 6];
    const view = cameras.current.$;
    const nowhere = Top({ position: NOWHERE, near: d.vec3f(), level, normal: d.vec3f(), deep: 0, facing: d.vec2f() });
    const cell = d.vec2i(d.i32(packed & 0xffff), d.i32(packed >>> 16));
    const spacing = spacingOf(level);
    const origin = d.vec2f(where.$.levels[level].xy);
    const low = origin + d.vec2f(cell) * spacing;
    // The box's top and sides keep over its cell, from a cell under the ground to water over the tallest column
    if (!seesBox(view, d.vec3f(low.x, -spacing, low.y), d.vec3f(low.x + spacing, TALLEST, low.y + spacing))) return nowhere;
    const own = waterIn(d.i32(level), cell);
    if (own.x < -1e8) return nowhere;
    const off = std.max(std.max(low - view.position.xz, view.position.xz - low - spacing), d.vec2f());
    const above = std.max(std.max(own.x - own.y - spacing - view.position.y, view.position.y - own.x), 0);
    if (levelReach(d.vec3f(off.x, above, off.y)) >= (FADE + FADING) * spacing) return nowhere;
    if (face === 0) {
      const corner = cell + d.vec2i(quad);
      const here = aroundAt(d.i32(level), corner, own);
      let heights = d.vec4f();
      for (let side = 0; side < 4; side++) {
        const there = aroundAt(d.i32(level), corner + BESIDE.$[side], own);
        heights += d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3)) * std.mix(here.x, there.x, std.min(there.z, 1));
      }
      const world = d.vec3f(origin.x + d.f32(corner.x) * spacing, here.x, origin.y + d.f32(corner.y) * spacing);
      return Top({
        position: view.viewProjection * d.vec4f(world, 1),
        near: world - view.position,
        level,
        normal: d.vec3f(heights.x - heights.y, 2 * spacing, heights.z - heights.w),
        deep: here.y,
        facing: d.vec2f(),
      });
    }
    // The side along z at the cell's low or high x that faces the eye, or along x at its low or high z
    const middle = low + spacing * 0.5;
    const toward = std.select(d.i32(-1), d.i32(1), std.select(view.position.z > middle.y, view.position.x > middle.x, face === 1));
    const way = std.select(d.vec2i(0, toward), d.vec2i(toward, 0), face === 1);
    // A side stands only against a dry bank or the map's edge, as the window's water stands against
    // land alone: against water or over a drop the water runs on or falls
    const across = standIn(d.i32(level), cell + way);
    if (across.y < 1e8 && !banksOf(d.vec2f(own.x - own.y, own.x), across.xy)) return nowhere;
    const first = cell + std.max(way, d.vec2i());
    const last = first + std.select(d.vec2i(1, 0), d.vec2i(0, 1), face === 1);
    const tops = d.vec2f(aroundAt(d.i32(level), first, own).x, aroundAt(d.i32(level), last, own).x);
    const bottoms = d.vec2f(lowestOver(d.i32(level), cell, cell) - spacing);
    const facing = d.vec2f(way);
    const edge = origin + d.vec2f(std.select(first, last, quad.x > 0.5)) * spacing;
    if (std.dot(view.position.xz - edge, facing) <= 0) return nowhere;
    const height = std.mix(std.mix(bottoms.x, bottoms.y, quad.x), std.mix(tops.x, tops.y, quad.x), quad.y);
    // A hundredth of a cell inside the box, so the face the land draws on the cell's edge holds the pixel
    const inside = edge - facing * (spacing * 0.01);
    const world = d.vec3f(inside.x, height, inside.y);
    return Top({ position: view.viewProjection * d.vec4f(world, 1), near: world - view.position, level, normal: d.vec3f(facing.x, 0, facing.y), deep: -1, facing });
  };

  /**
   * A corner of a run's box: its top, at the heights it meets the tops about it at, or a side that
   * faces the eye, from there down past the lowest the land drawn over the run may stand. A ray
   * that reaches a bed under the surface entered its box through one of these, so the water is
   * whole whatever the cells beside hold; behind water its top meets, a side lies under that
   * water's top. Nowhere where its first cell is dry now, the run lies wholly past its level's
   * band or the side faces away. A run over water in a space over the grounds' stands on that
   * space's floor, and its level is past `LEVELS`.
   */
  const runAt = (vertexIndex: number) => {
    'use gpu';
    const run = listed.$[std.intdiv(vertexIndex, RUN_VERTICES)];
    const face = d.i32(std.intdiv(vertexIndex % RUN_VERTICES, 6));
    const quad = boxCorners.$[vertexIndex % 6];
    const kind = kindOf(run.kind);
    const level = kind.level;
    const shelved = kind.shelf;
    const spacing = spacingOf(level);
    const low = d.vec2f(d.f32(run.x), d.f32(run.z));
    const size = d.vec2f(d.f32(kind.cells) * spacing, spacing);
    const cell = cellIn(d.i32(level), low + spacing * 0.5);
    let surface = d.f32(-1e9);
    let wet = false;
    if (shelved) {
      surface = shelfIn(cell, run.bed).y;
      wet = surface > -1e8;
    } else {
      const word = map.$[WATERS + cell];
      surface = surfaceOf(word);
      wet = wetOf(word);
    }
    const view = cameras.current.$;
    const off = std.max(std.max(d.vec2f(low - view.position.xz), d.vec2f(view.position.xz - low - size)), d.vec2f());
    // Past its level's band no land the level draws lies behind the box; nearer, land beyond may
    const bottom = std.select(run.bed - spacing, run.bed, shelved);
    const above = std.max(std.max(bottom - view.position.y, view.position.y - surface), 0);
    const banded = level === LEVELS - 1 || levelReach(d.vec3f(off.x, above, off.y)) < (FADE + FADING) * spacing;
    // A side: 1 and 2 along x at the run's low and high z, 3 and 4 along z at its low and high x
    const fixed = d.f32((face - 1) & 1);
    const along = std.select(std.select(d.vec2f(fixed, quad.x), d.vec2f(quad.x, fixed), face < 3), quad, face === 0);
    const facing = std.select(std.select(d.vec2f(fixed * 2 - 1, 0), d.vec2f(0, fixed * 2 - 1), face < 3), d.vec2f(), face === 0);
    const edge = low + along * size;
    const tagged = std.select(level, level + LEVELS, shelved);
    const corners = run.corners;
    // The box from its bottom to its highest corner, over the run's cells
    const lowest = std.min(bottom, std.min(std.min(corners.x, corners.y), std.min(corners.z, corners.w)));
    const highest = std.max(bottom, std.max(std.max(corners.x, corners.y), std.max(corners.z, corners.w)));
    const seen = seesBox(view, d.vec3f(low.x, lowest, low.y), d.vec3f(low.x + size.x, highest, low.y + size.y));
    if (!wet || !banded || !seen || (face > 0 && std.dot(view.position.xz - edge, facing) <= 0)) {
      return Top({ position: NOWHERE, near: d.vec3f(), level: tagged, normal: d.vec3f(), deep: 0, facing: d.vec2f() });
    }
    const height = std.mix(std.mix(corners.x, corners.y, along.x), std.mix(corners.z, corners.w, along.x), along.y);
    const world = d.vec3f(edge.x, std.select(height, std.mix(bottom, height, quad.y), face > 0), edge.y);
    // The top's slope as the window's corners give it, a side its own way
    const slope = d.vec2f(corners.y - corners.x + corners.w - corners.z, corners.z - corners.x + corners.w - corners.y) / (2 * size);
    const normal = std.select(std.normalize(d.vec3f(-slope.x, 1, -slope.y)), d.vec3f(facing.x, 0, facing.y), face > 0);
    return Top({ position: view.viewProjection * d.vec4f(world, 1), near: world - view.position, level: tagged, normal, deep: -1, facing });
  };
  const topAt = (vertexIndex: number) => {
    'use gpu';
    if (vertexIndex < RUNS_FROM) return cellAt(vertexIndex);
    return runAt(vertexIndex - RUNS_FROM);
  };
  /** The point of a box's own cells a pixel of it shows: on a side, just inside the side. */
  const ownedOf = (top: d.Infer<typeof Top>) => {
    'use gpu';
    const at = top.near + cameras.current.$.position;
    return at.xz - top.facing * (spacingOf(top.level % LEVELS) * 0.01);
  };
  /** Whether a pixel of a box lies off its water: over the window, which draws its own, or where its cell is dry now. */
  const unowned = (top: d.Infer<typeof Top>) => {
    'use gpu';
    const owned = ownedOf(top);
    const level = d.i32(top.level % LEVELS);
    const column = d.vec2i(std.floor(owned));
    const cell = cellIn(level, owned);
    if (top.level >= LEVELS) {
      return fluid.ownsShelves(column) || !(shelfIn(cell, top.near.y + cameras.current.$.position.y).y > -1e8);
    }
    if (fluid.inside(column)) return true;
    // A side the window's water stands against shows only where it stands over that water, so
    // the two meet without a sliver of side where their levels differ by a little
    const across = d.vec2i(std.floor(owned + top.facing * (spacingOf(top.level % LEVELS) * 0.02)));
    if (std.any(std.ne(top.facing, d.vec2f())) && fluid.inside(across)) {
      const held = fluid.columnAt(across);
      if (held.y > WET && top.near.y + cameras.current.$.position.y < held.x + held.y + SLIVER) return true;
    }
    return !wetOf(map.$[WATERS + cell]);
  };
  /** Whether a box's corner lies off the levels a pixel's land may draw, `levels` as `bandOf` or the land gives them. */
  const offLevels = (top: d.Infer<typeof Top>, levels: d.v2i) => {
    'use gpu';
    const level = d.i32(top.level % LEVELS);
    return levels.x !== level && levels.y !== level;
  };
  const drawTops = (pass: Parameters<NonNullable<Parameters<typeof passes.drawing>[0]['draw']>>[0]) => {
    for (let level = 0; level < CHUNKED; level++) pass.drawIndirect(draws, level * DRAW);
    pass.drawIndirect(draws, (CHUNKED + half) * DRAW);
  };

  return {
    /**
     * The sea's surface in the depth buffer, drawn after the sea, which reads the land's depth: TAA
     * then moves a water pixel's history with the water, not with the bed under it.
     */
    surface: passes.drawing({
      label: 'sea depth',
      Vertex: Surface,
      at: planeAt,
      cutout: (surface: d.Infer<typeof Surface>) => {
        'use gpu';
        const band = bandOf(surface.world);
        return !seaOf(waterWordAt(band.x, surface.world.xz)) && !seaOf(waterWordAt(band.y, surface.world.xz));
      },
      draw: (pass) => pass.draw(48),
    }),
    /** The land's depth the far water's boxes read, for their pass to share and to replace on a resize. */
    beds: beds.bind(
      { depth: land.depth, land: land.land, nearest: land.nearest },
      { unshared: 'The far water reads the land\'s depth: give its `beds` to the pass that draws its boxes as `shared`.' },
    ),
    /**
     * The far water as boxes into the waterline the sea reads, in a pass of their own whose depth
     * starts as the land's, so the nearest box's fragment in front of the land holds each pixel.
     */
    tops: passes.drawing({
      label: 'water boxes',
      Vertex: Top,
      at: topAt,
      // Each pixel keeps the water of the levels whose land it may draw, wherever on its ray the
      // boxes that water fills are entered
      cutout: (top: d.Infer<typeof Top>) => {
        'use gpu';
        const pixel = d.vec2i(top.position.xy);
        const depth = std.textureLoad(beds.$.depth, pixel, 0);
        const kept = keptOf(std.textureLoad(beds.$.land, pixel, 0).w);
        if (kept >= 0) return kept !== d.i32(top.level % LEVELS) || unowned(top);
        // Over the sky no land says a level, and a coarse box near the eye would hang in it: each
        // keeps to its own band there, as in depth
        const levels = std.select(faces.levelsAt(top.position.xy, depth, std.textureLoad(beds.$.nearest, pixel, 0)), bandOf(top.near + cameras.current.$.position), depth === cameras.farDepth());
        return offLevels(top, levels) || unowned(top);
      },
      // As deep as the land drawn behind it lies under it, with a side's own normal
      pixelOf: (top: d.Infer<typeof Top>) => {
        'use gpu';
        const view = cameras.current.$;
        const direction = std.normalize(top.near);
        const land = cameras.distanceOf(view, std.textureLoad(beds.$.depth, d.vec2i(top.position.xy), 0)) / std.dot(direction, cameras.forwardOf(view));
        const deep = std.select(std.max(top.near.y - direction.y * land, 0), top.deep, top.deep >= 0);
        // Far water carries no flux, so it neither runs nor whitens with air: a known limit
        return lineOf(Wave({ position: top.position, near: top.near, normal: top.normal, deep, drift: d.vec2f(), churn: 0 }));
      },
      color: waterline,
      flat: ['level', 'facing'],
      draw: drawTops,
    }),
    /** The boxes in depth alone, as the sea's surface is. */
    topsDepth: passes.drawing({
      label: 'water boxes depth',
      Vertex: Top,
      at: topAt,
      cutout: (top: d.Infer<typeof Top>) => {
        'use gpu';
        return unowned(top) || offLevels(top, bandOf(top.near + cameras.current.$.position));
      },
      flat: ['level', 'facing'],
      draw: drawTops,
    }),

    /**
     * Lists the tops again on the levels whose bit `wet` has past the volume's, as the terrain's
     * `record` gives them, and on those whose band may reach the window, seen from `eye`, when the
     * window stepped (`moved`'s level-0 bit) since they were listed: a cell wholly in the window is
     * never boxed, so the cells it hands back are boxed in that frame. A coarser level lists again
     * once the eye rises far enough for its band to reach the window. A level that did not follow
     * the eye and reaches no new window lists again only the strips its bit in `changed` names.
     */
    record(frame: Frame, wet: number, moved: number, eye: ArrayLike<number>, changed: ArrayLike<number>) {
      if (moved & 1) stepped++;
      let reached = 0;
      const [x, z] = [terrain.origins[0]!.x + MARGIN, terrain.origins[0]!.y + MARGIN];
      const across = Math.max(Math.abs(eye[0]! - x), Math.abs(eye[0]! - x - VOLUME), Math.abs(eye[2]! - z), Math.abs(eye[2]! - z - VOLUME));
      // The window's water lies over its floor, which the terrain holds under the land
      const height = Math.max(Math.abs(eye[1]! - terrain.floor), Math.abs(eye[1]! - terrain.floor - STOREYS));
      for (let level = 0; level < LEVELS; level++) {
        // The farthest cell beside the window, as `bandOf` reads it, and the coarser level it may fade to
        const reach = Math.hypot(across + (2 << level), height);
        if (level <= Math.floor(Math.log2(Math.max(reach, 1) / FADE)) + 1 && listedAt[level] !== stepped) {
          wet |= 1 << (level + 1);
          reached |= 1 << level;
        }
        if ((wet >> (level + 1)) & 1) listedAt[level] = stepped;
      }
      if (wet >> 1 === 0) return;
      stale.write(wet);
      for (let level = 0; level < CHUNKED; level++) {
        if ((wet >> (level + 1)) & 1) draws.patch({ [level]: { vertexCount: 0 } });
      }
      // The listing fills the half the draws don't read from the one they do, and the draws read it from then on
      half = 1 - half;
      filling.write(half);
      draws.patch({ [CHUNKED + half]: { vertexCount: 0 } });
      // A level that followed the eye or may reach the window lists again whole
      const listed = new Uint32Array(4);
      for (let level = 0; level < LEVELS; level++) {
        const whole = ((moved | reached) >> level) & 1 ? (1 << STRIPS) - 1 : changed[level]!;
        listed[level >> 1]! |= whole << ((level & 1) * STRIPS);
      }
      strips.write(d.vec4u(listed[0]!, listed[1]!, listed[2]!, listed[3]!));
      const pass = frame.encoder.beginComputePass();
      if (wet & ((1 << (CHUNKED + 1)) - 2)) {
        listChunks.with(pass).dispatchWorkgroups(SPAN / CHUNK / 8, SPAN / CHUNK / 8, CHUNKED);
        gatherChunks.with(pass).dispatchWorkgroups(STRIPS, CHUNKED);
      }
      if (wet >> (CHUNKED + 1)) listTops.with(pass).dispatchWorkgroups(SPAN / RUN / 8, SPAN / 8, LEVELS - CHUNKED);
      listShelves.with(pass).dispatchWorkgroups(SPAN / RUN / 8, SPAN / 8, LEVELS);
      carry.with(pass).dispatchWorkgroups(POOL / 64);
      pass.end();
    },

    /**
     * The run list, read back: how many runs the draws read, the room it has, and how many runs
     * found no room since the sea was made, none, or its water may break.
     */
    runs: async () => {
      const read = await draws.read();
      return { listed: read[CHUNKED + half]!.vertexCount / RUN_VERTICES, room: POOL, lost: read[CHUNKED]!.lost + read[CHUNKED + 1]!.lost };
    },

    initAsync: () => Promise.all([listTops, listChunks, listShelves, carry, gatherChunks].map((kernel) => kernel.initAsync())).then(() => undefined),

    destroy() {
      for (const made of [runs, boxedCells, draws, stripChunks]) made.destroy();
    },
  };
}
