import { cameras, passes, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { VIEW } from '../app/reach.ts';
import { FADE, FADING, keptOf, TURNS } from '../render/lod.ts';
import { cornerOf } from '../render/faces/pack.ts';
import { LEVELS, levelReach, MARGIN, SPAN, spacingOf, STRIP, WATERS, WETS, type Terrain } from '../terrain/terrain.ts';
import { CEILING, LEVEL, STOREYS, VOLUME } from '../world/cells.ts';
import { seaOf, surfaceOf, wetOf } from '../world/land.ts';
import { banksOf, edgeOf, lipOf, riseOf } from './edges.ts';
import { beds, boxCorners, lineOf, Wave, WET, waterline, type Fluid } from './fluid.ts';
import { maskOf } from './fluid/schema.ts';
import type { Levels } from './held.ts';
import type { Land } from './optics.ts';

/** Limit corner joins across coarse cells so a higher pool cannot pull a lower surface up a cliff */
const JOINS = 2;
const BESIDE = tgpu.const(d.arrayOf(d.vec2i, 4), [d.vec2i(-1, 0), d.vec2i(1, 0), d.vec2i(0, -1), d.vec2i(0, 1)]);

/** Both run-list halves need space for all listed levels, including shelves */
const POOL = (1 << 15) * VIEW * VIEW;
const RUN = 32 * VIEW;
/** Run corners are x-fastest, first at low z, then high z. Shelf runs store the interval floor as the bed */
const Run = d.struct({ x: d.i32, z: d.i32, kind: d.u32, bed: d.f32, corners: d.vec4f });
/** Cell count occupies the low 16 bits. The level and shelf flag share the upper bits */
export const RUN_FIELDS = { cells: 0xffff, levelAt: 16, levels: 0xff, shelf: 1 << 24 } as const;
export const RunKind = d.struct({ cells: d.u32, level: d.u32, shelf: d.bool });

export const kindWord = (cells: number, level: number, shelf: boolean) => {
  'use gpu';
  return d.u32(cells) | (d.u32(level) << RUN_FIELDS.levelAt) | std.select(d.u32(0), RUN_FIELDS.shelf, shelf);
};

export const kindOf = (word: number) => {
  'use gpu';
  return RunKind({
    cells: word & RUN_FIELDS.cells,
    level: (word >>> RUN_FIELDS.levelAt) & RUN_FIELDS.levels,
    shelf: (word & RUN_FIELDS.shelf) !== 0,
  });
};

/** A run's top and the four sides that stand from it, six vertices each */
const FACES = 5;
const RUN_VERTICES = FACES * 6;
const Draw = d.struct({
  vertexCount: d.atomic(d.u32),
  instanceCount: d.u32,
  firstVertex: d.u32,
  firstInstance: d.u32,
  lost: d.atomic(d.u32),
});
const DRAW = d.sizeOf(Draw);

/** Use shared-corner cells at the two finest levels. Coarser surfaces merge coplanar cells into runs */
const CHUNKED = 2;
const CHUNK = 16 * VIEW;
const CHUNKS_ALONG = SPAN / CHUNK;
const CHUNKS = (SPAN / CHUNK) ** 2;
const CHUNK_WORDS = (CHUNK * CHUNK) / 32;
const CELLS = SPAN * SPAN;
/** A cell's top and its two sides that may face the eye, six vertices each */
const CELL = 18;
const CHUNKED_VERTICES = CELLS * CELL;
const RUNS_FROM = CHUNKED * CHUNKED_VERTICES;
/** One occupancy bit per cell of a chunk */
const Chunk = d.struct({ cell: d.vec2i, boxed: d.arrayOf(d.u32, CHUNK_WORDS) });
/**
 * The strips of a level's map, the rows whose changes the terrain reports together and a chunk's:
 * a change lists again only the strips it reaches, and the rest of the list carries over.
 */
const STRIPS = SPAN / STRIP;

/** The four cells about a level's corner: each one's ground, its water's top or, dry, its ground's, and its water's surface */
const Stands = d.struct({ floors: d.vec4f, levels: d.vec4f, surfaces: d.vec4f });
const Surface = d.struct({ position: d.vec4f, world: d.vec3f });
const Top = d.struct({ position: d.vec4f, near: d.vec3f, level: d.u32, normal: d.vec3f, deep: d.f32, facing: d.vec2f });
const NOWHERE = d.vec4f(0, 0, 2, 1);

/**
 * Over any height a box may stand: its top no higher than water over the tallest column, its
 * sides no lower than a cell under the ground, which never lies under 0.
 */
const TALLEST = 2 * CEILING;
/** Pad culling bounds for rounding error */
const BOUNDS = 1;
/** Widen the frustum to include geometry shifted onto the screen by jitter */
const EDGES = 1.05;

/** Whether the box from `low` to `high` reaches into a plane's side of clip space: its corner farthest along the plane's normal does */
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

const REACH = 36000;
/** How far over the window's water at its edge a far box's side may stand and still not show */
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

/** Draw the sea plane in depth and far map water into the waterline. The live window supplies its own geometry */
export function create(
  root: TgpuRoot,
  land: Land,
  terrain: Terrain,
  fluid: Fluid,
  maps: Levels,
  faces: {
    /** The finer and coarser levels whose land a pixel may draw at a depth, with the nearest depth its fades laid */
    readonly levelsAt: (pixel: d.v2f, land: number, nearer: number) => d.v2i;
  },
) {
  const { map, where, indexOf, cellIn, heldIn, wetsIn, caveIn, wetIn, shelfIn, waterWordAt, bandOf } = maps;

  /** Keep the old run list readable while rebuilding changed strips into the other half */
  const runs = root.createBuffer(d.arrayOf(Run, 2 * POOL)).$usage('storage');
  const listed = runs.as('readonly');
  const listing = runs.as('mutable');
  /** Each chunked level's draw, then a draw of each half of the run list */
  const draws = root
    .createBuffer(d.arrayOf(Draw, CHUNKED + 2), (buffer) => {
      for (let draw = 0; draw < CHUNKED + 2; draw++) {
        const firstVertex = draw < CHUNKED ? draw * CHUNKED_VERTICES : RUNS_FROM + (draw - CHUNKED) * POOL * RUN_VERTICES;
        buffer.patch({ [draw]: { instanceCount: 1, firstVertex } });
      }
    })
    .$usage('storage', 'indirect');
  const counts = draws.as('mutable');
  /** The boxed cells each chunked level's draw reads, `CELLS` places a level, a cell's x in the low 16 bits and its z in the high */
  const boxedCells = root.createBuffer(d.arrayOf(d.u32, CHUNKED * CELLS)).$usage('storage');
  const boxedListed = boxedCells.as('readonly');
  const boxing = boxedCells.as('mutable');

  const stale = root.createUniform(d.u32);
  const filling = root.createUniform(d.u32);
  /** The strips each listing level lists again, `STRIPS` bits a level, two levels a word */
  const strips = root.createUniform(d.vec4u);
  const stripWords = new Uint32Array(4);
  const stripChunks = root.createBuffer(d.arrayOf(Chunk, CHUNKED * CHUNKS)).$usage('storage');
  const stripping = stripChunks.as('mutable');

  let stepped = 0;
  const listedAt = Array.from({ length: LEVELS }, () => -1);
  let half = 0;

  const listsStrip = (level: number, strip: number) => {
    'use gpu';
    return ((strips.$[level >>> 1] >>> ((level & 1) * STRIPS + strip)) & 1) !== 0;
  };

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

  /** The surface of the water over a cell of a level's map, on level 0 the window's own column there, and -1e9 where it is dry */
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
    return d.vec3f(
      held.ground,
      std.select(held.ground, std.max(held.surface, held.ground), held.wet),
      std.select(d.f32(-1e9), held.surface, held.wet),
    );
  };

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

  /** The height the tops about a corner of a level's cells meet a cell whose top is `own` at, as the window's corners do */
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

  const cornersOf = (level: number, cell: d.v2i) => {
    'use gpu';
    const own = surfaceIn(level, cell);
    return d.vec4f(
      cornerAt(level, cell, own),
      cornerAt(level, cell + d.vec2i(1, 0), own),
      cornerAt(level, cell + d.vec2i(0, 1), own),
      cornerAt(level, cell + d.vec2i(1, 1), own),
    );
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
        const at = low + (d.vec2f(x, z) + 0.5) * spacing;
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
    // Select these edges explicitly. Dynamic indexing of a local edge array can crash Chrome on Adreno 7xx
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
        const cell = d.vec2i(x, id.y);
        if (boxed(level, cell)) {
          // Extend a run while both edges keep the first cell's slope. A single quad then matches every cell top
          const first = cornersOf(d.i32(level), cell);
          const slope = first.yyww - first.xxzz;
          while (x + length < end && boxed(level, cell + d.vec2i(length, 0))) {
            const next = cornersOf(d.i32(level), cell + d.vec2i(length, 0));
            if (std.any(std.ge(std.abs(next - first - slope * d.f32(length)), d.vec4f(0.01)))) break;
            length++;
          }
          const corners = d.vec4f(first.x, first.y + slope.y * d.f32(length - 1), first.z, first.w + slope.w * d.f32(length - 1));
          const bed = lowestOver(d.i32(level), cell, d.vec2i(d.i32(x + length) - 1, id.y));
          const corner = where.$.levels[level].xy + d.vec2i(x, id.y) * spacing;
          append(corner.x, corner.y, kindWord(length, level, false), bed, corners);
        }
        x += length;
      }
    }),
  });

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
        const cell = d.vec2i(x, id.y);
        const block = shelvesOf(d.i32(level), cell);
        for (let i = d.u32(0); i < wetsIn(block); i++) {
          const first = wetIn(block, i);
          const cave = caveIn(block, i);
          if (x > start && matchIn(shelvesOf(d.i32(level), cell - d.vec2i(1, 0)), first, cave).y > -1e8) continue;
          let length = d.u32(1);
          let wet = d.vec2f(first);
          while (x + length < end) {
            const next = matchIn(shelvesOf(d.i32(level), cell + d.vec2i(length, 0)), wet, cave);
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

  const listChunks = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const level = id.z;
      if (((stale.$ >>> (level + 1)) & 1) === 0) return;
      if (!listsStrip(level, id.y)) return;
      const first = d.vec2i(id.xy * CHUNK);
      const cells = d.arrayOf(d.u32, CHUNK_WORDS)();
      for (let n = d.u32(0); n < CHUNK * CHUNK; n++) {
        if (boxed(level, first + d.vec2i(n % CHUNK, std.intdiv(n, CHUNK)))) cells[n >>> 5] |= d.u32(1) << (n & 31);
      }
      stripping.$[level * CHUNKS + id.y * CHUNKS_ALONG + id.x] = Chunk({ cell: first, boxed: cells });
    }),
  });

  /** Retain runs from unchanged strips while rebuilding the other half */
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
    compute: tgpu.computeFn({ workgroupSize: [CHUNKS_ALONG], in: { group: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(
      ({ group, lid }) => {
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
            const cell = first + d.vec2i(at % CHUNK, std.intdiv(at, CHUNK));
            boxing.$[slot] = d.u32(cell.x) | (d.u32(cell.y) << 16);
            slot++;
            bits &= bits - 1;
          }
        }
      },
    ),
  });

  /** Share corner heights with adjacent boxes and the live window. Extend the visible sides below the lowest possible terrain */
  const cellAt = (vertexIndex: number) => {
    'use gpu';
    const level = std.intdiv(vertexIndex, CHUNKED_VERTICES);
    const packed = boxedListed.$[level * CELLS + std.intdiv(vertexIndex % CHUNKED_VERTICES, CELL)];
    const face = std.intdiv(vertexIndex % CELL, 6);
    const quad = boxCorners.$[vertexIndex % 6];
    const view = cameras.current.$;
    const nowhere = Top({ position: NOWHERE, near: d.vec3f(), level, normal: d.vec3f(), deep: 0, facing: d.vec2f() });
    const cell = d.vec2i(packed & 0xffff, packed >>> 16);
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
        heights += maskOf(side) * std.mix(here.x, there.x, std.min(there.z, 1));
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

    const middle = low + spacing * 0.5;
    const toward = std.select(d.i32(-1), 1, std.select(view.position.z > middle.y, view.position.x > middle.x, face === 1));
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
    // Inset the side to let the terrain face at the cell boundary win the depth test
    const inside = edge - facing * (spacing * 0.01);
    const world = d.vec3f(inside.x, height, inside.y);
    return Top({
      position: view.viewProjection * d.vec4f(world, 1),
      near: world - view.position,
      level,
      normal: d.vec3f(facing.x, 0, facing.y),
      deep: -1,
      facing,
    });
  };

  /** A ground run extends below the lowest terrain along its length. A shelf run ends at the interval floor */
  const runAt = (vertexIndex: number) => {
    'use gpu';
    const run = listed.$[std.intdiv(vertexIndex, RUN_VERTICES)];
    const face = d.i32(std.intdiv(vertexIndex % RUN_VERTICES, 6));
    const quad = boxCorners.$[vertexIndex % 6];
    const kind = kindOf(run.kind);
    const level = kind.level;
    const shelved = kind.shelf;
    const spacing = spacingOf(level);
    const low = d.vec2f(run.x, run.z);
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
    const off = std.max(std.max(low - view.position.xz, view.position.xz - low - size), d.vec2f());

    // Past its level's band no land the level draws lies behind the box; nearer, land beyond may
    const bottom = std.select(run.bed - spacing, run.bed, shelved);
    const above = std.max(std.max(bottom - view.position.y, view.position.y - surface), 0);
    const banded = level === LEVELS - 1 || levelReach(d.vec3f(off.x, above, off.y)) < (FADE + FADING) * spacing;
    const fixed = d.f32((face - 1) & 1);
    const along = std.select(std.select(d.vec2f(fixed, quad.x), d.vec2f(quad.x, fixed), face < 3), quad, face === 0);
    const facing = std.select(std.select(d.vec2f(fixed * 2 - 1, 0), d.vec2f(0, fixed * 2 - 1), face < 3), d.vec2f(), face === 0);
    const edge = low + along * size;
    const tagged = std.select(level, level + LEVELS, shelved);
    const corners = run.corners;
    const lowest = std.min(bottom, std.min(std.min(corners.x, corners.y), std.min(corners.z, corners.w)));
    const highest = std.max(bottom, std.max(std.max(corners.x, corners.y), std.max(corners.z, corners.w)));
    const seen = seesBox(view, d.vec3f(low.x, lowest, low.y), d.vec3f(low.x + size.x, highest, low.y + size.y));
    if (!wet || !banded || !seen || (face > 0 && std.dot(view.position.xz - edge, facing) <= 0)) {
      return Top({ position: NOWHERE, near: d.vec3f(), level: tagged, normal: d.vec3f(), deep: 0, facing: d.vec2f() });
    }
    const height = std.mix(std.mix(corners.x, corners.y, along.x), std.mix(corners.z, corners.w, along.x), along.y);
    const world = d.vec3f(edge.x, std.select(height, std.mix(bottom, height, quad.y), face > 0), edge.y);

    const slope = d.vec2f(corners.y - corners.x + corners.w - corners.z, corners.z - corners.x + corners.w - corners.y) / (2 * size);
    const normal = std.select(std.normalize(d.vec3f(-slope.x, 1, -slope.y)), d.vec3f(facing.x, 0, facing.y), face > 0);
    return Top({ position: view.viewProjection * d.vec4f(world, 1), near: world - view.position, level: tagged, normal, deep: -1, facing });
  };

  const topAt = (vertexIndex: number) => {
    'use gpu';
    if (vertexIndex < RUNS_FROM) return cellAt(vertexIndex);
    return runAt(vertexIndex - RUNS_FROM);
  };

  /** The point of a box's own cells a pixel of it shows: on a side, just inside the side */
  const ownedOf = (top: d.Infer<typeof Top>) => {
    'use gpu';
    const at = top.near + cameras.current.$.position;
    return at.xz - top.facing * (spacingOf(top.level % LEVELS) * 0.01);
  };

  /** Whether a pixel of a box lies off its water: over the window, which draws its own, or where its cell is dry now */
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

  /** Whether a box's corner lies off the levels a pixel's land may draw, `levels` as `bandOf` or the land gives them */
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

    beds: beds.bind(
      { depth: land.depth, land: land.land, nearest: land.nearest },
      { unshared: "The far water reads the land's depth: give its `beds` to the pass that draws its boxes as `shared`." },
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
        const levels = std.select(
          faces.levelsAt(top.position.xy, depth, std.textureLoad(beds.$.nearest, pixel, 0)),
          bandOf(top.near + cameras.current.$.position),
          depth === cameras.farDepth(),
        );
        return offLevels(top, levels) || unowned(top);
      },
      pixelOf: (top: d.Infer<typeof Top>) => {
        'use gpu';
        const view = cameras.current.$;
        const direction = std.normalize(top.near);
        const land =
          cameras.distanceOf(view, std.textureLoad(beds.$.depth, d.vec2i(top.position.xy), 0)) /
          std.dot(direction, cameras.forwardOf(view));
        const deep = std.select(std.max(top.near.y - direction.y * land, 0), top.deep, top.deep >= 0);
        // Far maps carry depth only, so their water contributes no drift or aeration
        return lineOf(Wave({ position: top.position, near: top.near, normal: top.normal, deep, drift: d.vec2f(), churn: 0 }));
      },
      color: waterline,
      flat: ['level', 'facing'],
      draw: drawTops,
    }),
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
     * Rebuild full levels after a scroll or when the live window moves within their reach.
     * Otherwise only the strips marked by terrain changes need new runs
     */
    record(frame: Frame, wet: number, moved: number, eye: ArrayLike<number>, changed: ArrayLike<number>) {
      if (moved & 1) stepped++;
      let reached = 0;
      const [x, z] = [terrain.origins[0]!.x + MARGIN, terrain.origins[0]!.y + MARGIN];
      const across = Math.max(Math.abs(eye[0]! - x), Math.abs(eye[0]! - x - VOLUME), Math.abs(eye[2]! - z), Math.abs(eye[2]! - z - VOLUME));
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

      // Build into the opposite half so unchanged runs can still be read from the previous list
      half = 1 - half;
      filling.write(half);
      draws.patch({ [CHUNKED + half]: { vertexCount: 0 } });

      // A level that followed the eye or may reach the window lists again whole
      stripWords.fill(0);
      for (let level = 0; level < LEVELS; level++) {
        const whole = ((moved | reached) >> level) & 1 ? (1 << STRIPS) - 1 : changed[level]!;
        stripWords[level >> 1]! |= whole << ((level & 1) * STRIPS);
      }
      strips.buffer.write(stripWords.buffer);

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

    runs: async () => {
      const read = await draws.read();
      return { listed: read[CHUNKED + half]!.vertexCount / RUN_VERTICES, room: POOL, lost: read[CHUNKED]!.lost + read[CHUNKED + 1]!.lost };
    },

    initAsync: () =>
      Promise.all([listTops, listChunks, listShelves, carry, gatherChunks].map((kernel) => kernel.initAsync())).then(() => undefined),

    destroy() {
      for (const made of [runs, boxedCells, draws, stripChunks]) made.destroy();
    },
  };
}
