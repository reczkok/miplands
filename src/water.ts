import { bindings, cameras, environment, materials, passes, shading, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuBuffer, type TgpuRoot, type TgpuUniform, type UniformFlag } from 'typegpu';
import type { Weather } from './sheet.ts';
import { heightOf, seaOf, surfaceOf, wetOf } from './land.ts';
import { VIEW } from './reach.ts';
import { LEVELS, levelReach, MARGIN, octaveOf, SHELVES, SPAN, STRIP, UNDER_BAND, WATERS, WETS, type Terrain } from './terrain.ts';
import { LEVEL, NEAR, STOREYS, VOLUME } from './cells.ts';
import { beds, boxCorners, DEEP, frictionOf, FROTH, lineOf, SHALLOW, Wave, WET, waterline, waveOf, type Fluid } from './fluid.ts';
import type { Caustics } from './caustics.ts';
import { cornerOf, FADE, FADING, fadeOf, HANDOVER, keptOf, QUARTERED, smoothedIn, TURNS, turnedIn, type Shown } from './faces.ts';
import * as fallsOf from './falls.ts';
import { aerationOf, banksOf, edgeOf, FILM, lipOf, riseOf } from './edges.ts';
/** Running water's edges foam from this fast, in cells a second. */
const FRONTS = 0.5;
/**
 * Water whose surface tilts from `STEEP[0]` to `STEEP[1]` off level runs down steep ground: there
 * it loses the height its surface falls along its flow, and whitens in the strands running water
 * whitens in, as much as that loss gives it air, but over at most `STRANDS` of it, so its body
 * shows between them however hard it runs.
 */
const STEEP = [0.02, 0.12] as const;
const STRANDS = 0.55;
/** Steep water runs this rough, its sun's glint spread over the churned surface. */
const CHURNED = 0.35;
/**
 * Running water carries its ripples along in two layers half this many seconds apart, each
 * fading out as it drifts too far and back in where it started.
 */
const CARRIES = 1.2;
/**
 * Far water past level 0 joins a higher neighbour only while the neighbour stands less than this
 * many cells a cell over it: a coarser level's ground under a cell that straddles a cliff lies at
 * the cliff's foot, so the side's edge, taken against that ground alone, would join water across
 * the cliff. A cell of level 0 is one column, its ground its own, so it joins as the window's do.
 */
const JOINS = 2;

/**
 * Under the water: what a cell of it takes from the light, red, green and blue, and the colour
 * it scatters back; the light dims with depth `DIMS` times faster than along a ray, as the sun's
 * way down is longer. The bed's caustics fade by e every `CAUSTICS.fades` cells deeper and are
 * gone past `CAUSTICS.deepest`. Water bends light by `IOR`; the picture darkens towards its
 * corners by `CORNERS`.
 */
const ABSORBS = d.vec3f(0.22, 0.045, 0.05);
const SCATTERS = d.vec3f(0.09, 0.55, 0.58);
const DIMS = 1.6;
const CAUSTICS = { light: 1, fades: 12, deepest: 30, reach: 60 } as const;
const IOR = 1.333;
/** How far past the near plane a falling ray may meet the surface and count as entering it there, in cells. */
const HAND = 0.5;
/**
 * The surface seen from under it: the water's own colour, and over it the light from above, the
 * sky's at the zenith `UNDERSIDE.sky` of it and the light's `UNDERSIDE.light`, by the ray's
 * steepness to the power `UNDERSIDE.opens` against the surface tilted `UNDERSIDE.tilt` a texel at
 * a time; the caustics' lines brighten it all `UNDERSIDE.lines` more within `UNDERSIDE.fades` cells,
 * cut to the texels looking up more steeply than `UNDERSIDE.crisp[1]` and smooth under `UNDERSIDE.crisp[0]`,
 * where the texels would stretch into streaks.
 * Towards the sun, as the water bends it, a glare `UNDERSIDE.glare` sharp as `UNDERSIDE.sharp`
 * and a halo `UNDERSIDE.halo` as wide as `UNDERSIDE.spread`.
 */
const UNDERSIDE = { sky: 3, light: 0.35, opens: 1.5, tilt: 0.06, lines: 0.7, fades: 25, crisp: [0.25, 0.6], glare: 4, sharp: 800, halo: 0.15, spread: 40 } as const;
const CORNERS = 0.1;
/**
 * Shafts of sun under the surface: the caustics' lines spread `SHAFTS.spread` times wider, cast
 * down the sun's ray, read at `SHAFTS.taps` points over the nearest `SHAFTS.reach` cells of a ray,
 * brightest looking towards the sun as the water bends its light.
 */
const SHAFTS = { spread: 5, taps: 4, reach: 14, light: 0.12, fades: 0.12 } as const;

/** Water churned this hard, by water falling into it, is white with foam. */
const CHURNING = [0.3, 2.5] as const;

/**
 * The land as it was drawn, its depth and its colour, which say where the sea covers it and what
 * it mirrors, and the water of the window over it.
 */
const scenery = bindings.layout({
  depth: { texture: d.textureDepth2d() },
  land: { texture: d.texture2d(d.f32) },
  waterline: { texture: d.texture2d(d.u32) },
  nearest: { texture: d.textureDepth2d() },
});
type Land = Parameters<typeof scenery.bind>[0];
const Seen = d.struct({ color: d.vec4f });
/** The pixels of the picture drawn, which may fill only part of its targets. */
const drawn = tgpu.privateVar(d.vec2f);
/** Whether the pixel's clouds were laid already, seen through the water from under it. */
const clouded = tgpu.privateVar(d.bool);
/** How far over the water's surface the pixel's point on the near plane lies, in pixels. */
const meniscus = tgpu.privateVar(d.f32);
/** How much of the pixel the water's moving surface covers, which TAA takes as how little history to keep. */
const stirred = tgpu.privateVar(d.f32);
/** How much of the pixel's water is foam, which the moon lights whole while it glints dimly off smooth water. */
const frothed = tgpu.privateVar(d.f32);
/**
 * The meniscus where the surface crosses the near plane: a dark line `MENISCUS.dark` pixels wide
 * under it, dimming by `MENISCUS.dims`, and a bright one `MENISCUS.bright` wide over it.
 */
const MENISCUS = { dark: 2.5, dims: 0.6, bright: 1.5, brightens: 0.8 } as const;
/** How high the surface's fine ripples stand at the waterline, in cells. */
const RIPPLES = 0.03;
/**
 * The brightest a channel of the picture TAA and bloom read may be: a value past what a half
 * float holds would spread through them as a blot.
 */
const BRIGHTEST = 4096;

/** Whether a float is a number, read from its bits, which fast maths cannot fold away. */
const finite = (value: number) => {
  'use gpu';
  return (std.bitcastF32toU32(value) & 0x7f800000) !== 0x7f800000;
};

/**
 * The colour the picture holds for a pixel: one that is not finite, which no surface should
 * make, turns black, and a brighter one stops at `BRIGHTEST`. Its alpha holds how much of the
 * pixel moving water covers, over which translucent drawings blend their own cover, for TAA.
 */
const seen = (color: d.v3f, moving: number) => {
  'use gpu';
  const kept = finite(color.x) && finite(color.y) && finite(color.z);
  return Seen({ color: d.vec4f(std.select(d.vec3f(), std.clamp(color, d.vec3f(), d.vec3f(BRIGHTEST)), kept), moving) });
};
const Surface = d.struct({ position: d.vec4f, world: d.vec3f });
/**
 * The runs the list holds, of every run level, tops and shelves together, in each of its two
 * halves: three times the most 085101 ever listed at once, about 11 000.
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
/** What a level's cell holds: whether it is wet and whether with the sea, its surface, and the ground the land draws there. */
const Held = d.struct({ wet: d.bool, sea: d.bool, surface: d.f32, ground: d.f32 });
/** The four cells beside one. */
const BESIDE = tgpu.const(d.arrayOf(d.vec2i, 4), [d.vec2i(-1, 0), d.vec2i(1, 0), d.vec2i(0, -1), d.vec2i(0, 1)]);
/** A run's top and the four sides that stand from it, six vertices each. */
const FACES = 5;
/** A draw of chunks or of runs, `FACES` quads each, and how many runs it has had no room to list. */
const Draw = d.struct({ vertexCount: d.atomic(d.u32), instanceCount: d.u32, firstVertex: d.u32, firstInstance: d.u32, lost: d.atomic(d.u32) });
const DRAW = d.sizeOf(Draw);
/**
 * The levels below this draw each boxed cell's top through corners it shares with the cells
 * beside, in chunks of `CHUNK` by `CHUNK` cells, so a slope is one surface; the levels from it
 * draw runs.
 */
const CHUNKED = 2;
const CHUNK = 16 * VIEW;
const CHUNKS = (SPAN / CHUNK) ** 2;
/** A cell's top and its two sides that may face the eye, six vertices each. */
const CELL = 18;
const CHUNK_VERTICES = CHUNK * CHUNK * CELL;
/** The vertices of a chunked level's draw, and where the runs' start, a run's `FACES` quads each. */
const CHUNKED_VERTICES = CHUNKS * CHUNK_VERTICES;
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
/** A quad's corners as two triangles, from 0 to 1 along x and z. */
/** How far the surface's plane reaches from the eye, past the farthest level. */
const REACH = 36000;
/** The cells past the window's edge over which a drained lake's plane eases from the window's level to its own. */
const EASED = 16;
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
// Wider steps extend the reflection's reach but flicker more as the eye turns.
const STEPS = 12;
const FIRST = 1;
const GROWTH = 1.55;
/** By night, the share of the sea's roughness and of the moon's light its glint off the sea keeps. */
const MOON_GLINT = { sharper: 0.45, light: 0.05 } as const;
/**
 * The mirror traces the land only this near, fading over the span: further off a step of the
 * depth buffer spans cells, so whether a ray finds a shore would change with every small move.
 */
const TRACED = [600, 1200] as const;
/**
 * From how far to how far from the eye the land the sea mirrors sees the ripples softened, as the
 * clouds do: nearer, a ripple spans many pixels and bends what it mirrors; further, neighbouring
 * pixels hold different ripples, and as a hit on the land is all or nothing, full ripples scatter
 * far shores into blocks.
 */
const CALMED = [12, 32] as const;
/** The height of the view, `2 tan(fov / 2)` at the camera's field of view. */
const PIXEL = 1.16;

/**
 * The slope of the ripples at a point of the surface: two layers of noise drifting across, the
 * finer only where it is near enough to show.
 */
const slopeAt = (xz: d.v2f, time: number, near: number) => {
  'use gpu';
  const wide = xz * 0.55 + d.vec2f(time * 0.33, time * 0.21);
  let slope = d.vec2f(perlin2d.sample(wide), perlin2d.sample(wide + 31.7));
  if (near > 0) {
    const fine = xz * 1.7 + d.vec2f(time * -0.52, time * 0.38);
    slope += d.vec2f(perlin2d.sample(fine), perlin2d.sample(fine + 12.4)) * (0.6 * near);
  }
  return slope;
};

/**
 * Ripples running water carries along: noise slid downstream by its drift in two layers half a
 * period apart, as slopes over x and z and a foam pattern.
 */
const carriedAt = (xz: d.v2f, drift: d.v2f, time: number) => {
  'use gpu';
  let slope = d.vec2f();
  for (let layer = 0; layer < 2; layer++) {
    const phase = std.fract(time / CARRIES + d.f32(layer) * 0.5);
    const weight = 1 - std.abs(phase * 2 - 1);
    const at = (xz - drift * (phase * CARRIES)) * 0.5 + d.f32(layer) * 17.3;
    const ripple = d.vec2f(perlin2d.sample(at), perlin2d.sample(at + 31.7));
    slope += ripple * weight;
  }
  return slope;
};

/**
 * Creates the water: over the window, the surface the fluid's columns hold, drawn into the
 * waterline; beyond it, what the maps' water words hold, from the level the land there is drawn
 * from: one plane at sea level where they hold the sea, and tops over the cells into the waterline
 * where they hold water at another height. Either is laid over the finished land wherever the
 * land's depth lies under it. Seen from under the surface, the water tints and dims everything.
 */
export function create(
  root: TgpuRoot,
  land: Land,
  terrain: Terrain,
  time: TgpuUniform<d.F32>,
  clouds: {
    /** The clouds a ray from a point meets, as light and cover, for the sea to mirror. */
    readonly mirrored: (from: d.v3f, direction: d.v3f) => d.v4f;
    /** The clouds before a pixel's land, by its place and depth, as light and what they let through. */
    readonly over: (uv: d.v2f, depth: number) => d.v4f;
    /** The weather, for how far the night has come. */
    readonly weather: TgpuBuffer<typeof Weather> & UniformFlag;
  },
  fluid: Fluid,
  shown: TgpuUniform<typeof Shown>,
  faces: {
    /** The finer and coarser levels whose land a pixel may draw at a depth, with the nearest depth its fades laid. */
    readonly levelsAt: (pixel: d.v2f, land: number, nearer: number) => d.v2i;
  },
  caustics: Caustics,
  { shafts = true }: {
    /** Hangs shafts of sunlight in the water under its surface. Default on. */
    shafts?: boolean;
  } = {},
) {
  const map = terrain.maps.as('readonly');
  const { where } = terrain;
  /** The run list's two halves: the draw reads one while a listing fills the other from it. */
  const runs = root.createBuffer(d.arrayOf(Run, 2 * POOL)).$usage('storage');
  const listed = runs.as('readonly');
  const listing = runs.as('mutable');
  /** Each chunked level's draw, then a draw of each half of the run list. */
  const draws = root.createBuffer(d.arrayOf(Draw, CHUNKED + 2)).$usage('storage', 'indirect');
  const counts = draws.as('mutable');
  const chunks = root.createBuffer(d.arrayOf(Chunk, CHUNKED * CHUNKS)).$usage('storage');
  const chunked = chunks.as('readonly');
  const chunking = chunks.as('mutable');
  const stale = root.createUniform(d.u32);
  /** The strips each listing level lists again, `STRIPS` bits a level, two levels a word. */
  const strips = root.createUniform(d.vec4u);
  /** The half of the run list a listing fills. */
  const filling = root.createUniform(d.u32);
  /** Each chunk of the chunked levels, in its own place, kept between listings. */
  const stripChunks = root.createBuffer(d.arrayOf(Chunk, CHUNKED * CHUNKS)).$usage('storage');
  const stripping = stripChunks.as('mutable');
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

  /** The cell of `level`'s map a point lies over, clamped to the map, as an index. */
  const cellIn = (level: number, xz: d.v2f) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const cell = std.clamp(d.vec2i(std.floor((xz - d.vec2f(where.$.levels[level].xy)) / spacing)), d.vec2i(), d.vec2i(SPAN - 1));
    return d.u32((level * SPAN + cell.y) * SPAN + cell.x);
  };
  /**
   * What the cell at an index of the levels' maps holds. Wet, its ground is the stretch the water
   * lies on, the highest top of its runs at or under the surface, not a roof over it.
   */
  const heldIn = (cell: number) => {
    'use gpu';
    const word = map.$[WATERS + cell];
    const wet = wetOf(word);
    const surface = surfaceOf(word);
    const ground = std.select(d.f32(heightOf(map.$[cell])), fluid.groundUnder(cell, surface), wet);
    return Held({ wet, sea: seaOf(word), surface, ground });
  };
  /** How many spaces the wet list at `block` of the maps lists, none where `block` is 0. */
  const wetsIn = (block: number) => {
    'use gpu';
    return std.select(std.min((map.$[block] & 0xffff) >>> 1, SHELVES), d.u32(0), block === 0);
  };
  /** Whether the `i`th space the wet list at `block` lists is a band of caves, under the grounds. */
  const caveIn = (block: number, i: number) => {
    'use gpu';
    return (map.$[block + 1 + i * 2] & UNDER_BAND) !== 0;
  };
  /** The floor and surface of the `i`th space the wet list at `block` lists. */
  const wetIn = (block: number, i: number) => {
    'use gpu';
    return d.vec2f(d.f32(map.$[block + 1 + i * 2] & ~d.u32(UNDER_BAND)), std.bitcastU32toF32(map.$[block + 2 + i * 2]));
  };
  /**
   * The floor and surface of the water in the highest space other than the ground's of the cell at
   * an index of the levels' maps whose floor lies under height `y`, a surface of -1e9 where none
   * does. A cave counts only for a `y` under the cell's ground, so what stands over a lake reads the lake.
   */
  const shelfIn = (cell: number, y: number) => {
    'use gpu';
    const block = map.$[WETS + cell];
    let shelf = d.vec2f(0, -1e9);
    for (let i = d.u32(0); i < wetsIn(block); i++) {
      const wet = wetIn(block, i);
      if (wet.x - 0.5 <= y && (!caveIn(block, i) || y < d.f32(heightOf(map.$[cell])) - 0.5)) shelf = d.vec2f(wet);
    }
    return shelf;
  };
  /**
   * What the cell at an index of the levels' maps holds about height `y`: the water in a space other
   * than its ground's where `y` stands in or over that space, else what `heldIn` gives.
   */
  const withShelf = (cell: number, shelf: d.v2f) => {
    'use gpu';
    if (shelf.y > -1e8) return Held({ wet: true, sea: false, surface: shelf.y, ground: shelf.x });
    return heldIn(cell);
  };
  const wetAt = (cell: number, y: number) => {
    'use gpu';
    return withShelf(cell, shelfIn(cell, y));
  };
  /**
   * Whether the sea's plane reaches past the sea's cells into the cell of `level`'s map at `xz`: a
   * dry cell whose land stands over the sea's surface, beside a cell of the sea, where the land's
   * blended heights find the shore as the land far off is drawn smoothed across its cells. A cell
   * under the surface that holds no sea, a pit or a basin, stays dry.
   */
  const besideSea = (level: number, xz: d.v2f) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const cell = std.clamp(d.vec2i(std.floor((xz - d.vec2f(where.$.levels[level].xy)) / spacing)), d.vec2i(1), d.vec2i(SPAN - 2));
    const own = d.u32((level * SPAN + cell.y) * SPAN + cell.x);
    if (wetOf(map.$[WATERS + own]) || d.f32(heightOf(map.$[own])) < LEVEL) return false;
    for (let n = 0; n < 9; n++) {
      const there = cell + d.vec2i(n % 3 - 1, std.intdiv(n, 3) - 1);
      const word = map.$[WATERS + d.u32((level * SPAN + there.y) * SPAN + there.x)];
      if (seaOf(word) && surfaceOf(word) > LEVEL - 0.05) return true;
    }
    return false;
  };
  /** The surface of the highest lake of `level`'s map within `within`, at most half a cell, of `xz`, or -1 where none lies so near. */
  const lakeNear = (level: number, xz: d.v2f, within: number) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const p = (xz - d.vec2f(where.$.levels[level].xy)) / spacing;
    const corner = std.clamp(d.vec2i(std.floor(p - 0.5)), d.vec2i(), d.vec2i(SPAN - 2));
    let lake = d.f32(-1);
    for (let n = 0; n < 4; n++) {
      const there = corner + d.vec2i(n & 1, n >> 1);
      const word = map.$[WATERS + d.u32((level * SPAN + there.y) * SPAN + there.x)];
      const off = std.max(std.max(d.vec2f(there) - p, p - d.vec2f(there) - 1), d.vec2f());
      if (wetOf(word) && !seaOf(word) && std.length(off) <= within) lake = std.max(lake, surfaceOf(word));
    }
    return lake;
  };
  /**
   * The surface of the highest lake over `level`'s land at `xz`, or -1 where none lies there: a
   * lake's own cells, and the half cell beside them its bank holds over the land its shore draws
   * under it, as far as the land there has `smoothed` from blocks to its shore, and once the land
   * has `turned` toward the coarser level's, the coarser level's lakes' own cells, where it sinks
   * toward their floor.
   */
  const lakeBeside = (level: number, xz: d.v2f, smoothed: number, turned: number) => {
    'use gpu';
    const lake = lakeNear(level, xz, 0.5 * smoothed);
    if (turned <= 0) return lake;
    return std.max(lake, lakeNear(level + 1, xz, d.f32(0)));
  };
  /** The ground of the cell at an index of the levels' maps about height `y`, at least `least` unless it holds the sea. */
  const groundOver = (cell: number, least: number, y: number) => {
    'use gpu';
    const held = wetAt(cell, y);
    return std.select(std.max(held.ground, least), held.ground, held.sea);
  };
  const waterWordAt = (level: number, xz: d.v2f) => {
    'use gpu';
    return map.$[WATERS + cellIn(level, xz)];
  };
  /**
   * The level of a lake drained under the sea's surface at a point of a level's map, blended
   * between the cells' middles as the land's heights are, so a lake that slopes as it drains draws
   * as one surface rather than a flat step a cell; a cell that holds no such lake takes `own`.
   */
  const drainedAt = (level: number, xz: d.v2f, own: number) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const local = (xz - d.vec2f(where.$.levels[level].xy)) / spacing - 0.5;
    const cell = d.vec2i(std.floor(local));
    const t = local - d.vec2f(cell);
    let levels = d.vec4f(own);
    for (let n = 0; n < 4; n++) {
      const at = std.clamp(cell + d.vec2i(n & 1, n >> 1), d.vec2i(), d.vec2i(SPAN - 1));
      const word = map.$[WATERS + d.u32((level * SPAN + at.y) * SPAN + at.x)];
      if (seaOf(word) && surfaceOf(word) < LEVEL - 0.05) levels[n] = surfaceOf(word);
    }
    return std.mix(std.mix(levels.x, levels.y, t.x), std.mix(levels.z, levels.w, t.x), t.y);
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
      return d.vec2f(std.select(d.f32(-1e9), held.x + held.z + held.y, held.y > WET), held.y);
    }
    if (std.any(std.lt(cell, d.vec2i())) || std.any(std.ge(cell, d.vec2i(SPAN)))) return d.vec2f(-1e9, 0);
    const held = heldIn(d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x));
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
      const top = held.x + held.z + held.y;
      return d.vec3f(held.x + held.z, top, std.select(d.f32(-1e9), top, held.y > WET));
    }
    if (std.any(std.lt(cell, d.vec2i())) || std.any(std.ge(cell, d.vec2i(SPAN)))) return d.vec3f(0, 1e9, -1e9);
    const held = heldIn(d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x));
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
    const spacing = d.f32(d.i32(1) << d.u32(level));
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
    const spacing = d.f32(d.i32(1) << d.u32(level));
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
    const spacing = d.f32(d.i32(1) << d.u32(level));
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
    const held = heldIn(d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x));
    if (held.wet && !held.sea) return true;
    if (!held.sea) return false;
    let lower = false;
    for (let n = 0; n < 4; n++) {
      const next = std.clamp(cell + BESIDE.$[n], d.vec2i(), d.vec2i(SPAN - 1));
      const there = heldIn(d.u32((d.i32(level) * SPAN + next.y) * SPAN + next.x));
      const top = std.select(there.ground, std.max(there.surface, there.ground), there.wet);
      const beside = corner + BESIDE.$[n] * spacing;
      if (!there.sea && top - d.f32(spacing * TURNS) < held.surface) lower = true;
      if (fluid.inside(beside) && fluid.inside(beside + spacing - 1)) lower = true;
    }
    return lower;
  };

  /**
   * The two levels whose land a point may show, the finer and the coarser, as the land's rings
   * trade them across a fade band, or one level twice outside one. With `levels` at 2 the finer
   * level fills each band alone, at 3 the coarser.
   */
  const bandOf = (at: d.v3f) => {
    'use gpu';
    const reach = levelReach(std.abs(at - cameras.current.$.position));
    const octave = d.i32(std.floor(std.log2(std.max(reach, 1) / FADE)));
    if (octave < 0) return d.vec2i(0, 0);
    if (octave >= LEVELS - 1) return d.vec2i(LEVELS - 1, LEVELS - 1);
    const faded = fadeOf(octave, reach);
    let finer = std.select(octave, octave + 1, faded >= 1);
    let coarser = std.select(octave, octave + 1, faded > 0);
    if (shown.$.levels === 2) coarser = finer;
    if (shown.$.levels === 3) finer = coarser;
    return d.vec2i(finer, coarser);
  };
  /** The level of a point's band whose water a point shows: the finer where it is wet, else the coarser. */
  const servedAt = (at: d.v3f) => {
    'use gpu';
    const band = bandOf(at);
    return std.select(band.y, band.x, wetOf(waterWordAt(band.x, at.xz)));
  };

  /**
   * The land under a point of the surface, from the level that serves it: the ground of its
   * column, the stretch its water lies on, blended by `smooth`, and wherever that level's land is
   * drawn as one surface rather than blocks, towards the heights around it, so a shore follows the
   * land's contour rather than its cells, how far the point lies from the nearest column that
   * stands out of the water, and the level's spacing. The sea's depth, tint and foam come from
   * these exact heights, not from the depth buffer, whose precision far off is coarser than a
   * shore's lip.
   * Over the window, whose columns level 0 holds, a column stands out where the fluid holds no
   * water, so the window's water and the sea's find their shores alike. The blend takes the land
   * of cells that hold no sea at `least`, so a dry cell under the sea's surface, a pit or a basin,
   * draws no shore toward it.
   */
  const shoreAt = (at: d.v3f, smooth: number, served: number, least: number) => {
    'use gpu';
    const xz = at.xz;
    const windowed = fluid.inside(d.vec2i(std.floor(xz)));
    const level = std.select(served, 0, windowed);
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const blend = std.max(smooth, smoothedIn(level + 1, levelReach(std.abs(at - cameras.current.$.position))));
    const local = (xz - d.vec2f(where.$.levels[level].xy)) / spacing;
    const cell = d.vec2i(std.floor(local));
    const base = level * SPAN * SPAN;
    const own = d.u32(base + cell.y * SPAN + cell.x);
    const shelf = shelfIn(own, at.y);
    const here = withShelf(own, shelf);
    // On water in a space over the ground's, water standing lower beside is no more than land
    const shelved = shelf.y > -1e8;
    const inside = local - d.vec2f(cell);
    // The floor the window's water at `at` stands on
    const floor = fluid.spaceAt(d.vec2i(std.floor(xz)), at.y).x;
    let nearest = d.f32(2);
    for (let n = 0; n < 9; n++) {
      const offset = d.vec2i(n % 3 - 1, std.intdiv(n, 3) - 1);
      const there = cell + offset;
      const column = d.vec2i(where.$.levels[0].xy) + there;
      let dry = false;
      if (windowed && fluid.inside(column)) {
        // A dry column is shore where land stands at the surface or its floor about as high as the
        // water's; one stepping down from it is a drop past an open lip, which water falls over
        const space = fluid.spaceAt(column, at.y);
        dry = fluid.waterBy(column, at.y) < -1e8 && (space.z === -1 || space.x >= floor - 0.5);
      } else {
        let held = Held(here);
        if (n !== 4) held = wetAt(d.u32(base + there.y * SPAN + there.x), at.y);
        dry = !held.wet || held.surface <= held.ground || (shelved && held.surface < at.y - 1);
      }
      if (dry) {
        const apart = std.max(std.abs(inside - d.vec2f(offset) - 0.5) - 0.5, d.vec2f());
        nearest = std.min(nearest, std.length(apart));
      }
    }
    const corner = d.vec2i(std.floor(local - 0.5));
    const t = local - 0.5 - d.vec2f(corner);
    const row = base + corner.y * SPAN + corner.x;
    const near = std.mix(groundOver(d.u32(row), least, at.y), groundOver(d.u32(row + 1), least, at.y), t.x);
    const far = std.mix(groundOver(d.u32(row + SPAN), least, at.y), groundOver(d.u32(row + SPAN + 1), least, at.y), t.x);
    const blended = std.mix(near, far, t.y);
    return d.vec2f(std.mix(here.ground, blended, blend), nearest * spacing);
  };

  const under = beds.bind(
    { depth: land.depth, land: land.land, nearest: land.nearest },
    { unshared: 'The far water reads the land\'s depth: give its `beds` to the pass that draws its boxes as `shared`.' },
  );
  const part = scenery.bind(
    land,
    { unshared: 'The sea reads the land\'s targets: give its `part` to the pass as `shared`.' },
  );

  /**
   * The land a reflected ray meets on the screen, and how surely: it steps over the land's depth
   * and halves its last step four times where it passes behind something drawn.
   */
  const traced = (from: d.v3f, direction: d.v3f) => {
    'use gpu';
    const view = cameras.current.$;
    const forward = cameras.forwardOf(view);
    const size = drawn.$;
    let near = d.f32(0);
    let far = d.f32(FIRST);
    let step = d.f32(FIRST);
    for (let n = 0; n < STEPS; n++) {
      const clip = view.viewProjection * d.vec4f(from + direction * far, 1);
      const screen = clip.xy / clip.w;
      if (clip.w <= 0 || std.max(std.abs(screen.x), std.abs(screen.y)) > 1) return d.vec4f();
      const pixel = d.vec2i((d.vec2f(screen.x, -screen.y) * 0.5 + 0.5) * size);
      const held = std.textureLoad(scenery.$.depth, pixel, 0);
      const behind = std.dot(from + direction * far - view.position, forward) - cameras.distanceOf(view, held);
      if (held !== cameras.farDepth() && behind > 0 && behind < step * 2 + 0.5) {
        for (let half = 0; half < 4; half++) {
          const middle = (near + far) * 0.5;
          const at = view.viewProjection * d.vec4f(from + direction * middle, 1);
          const there = d.vec2i((d.vec2f(at.x, -at.y) / at.w * 0.5 + 0.5) * size);
          const past = std.dot(from + direction * middle - view.position, forward) - cameras.distanceOf(view, std.textureLoad(scenery.$.depth, there, 0));
          if (past > 0) far = middle;
          else near = middle;
        }
        const hit = view.viewProjection * d.vec4f(from + direction * far, 1);
        const found = d.vec2f(hit.x, -hit.y) / hit.w;
        // Hits fade near the screen's edge, where the ray would soon leave what was drawn
        const edge = std.saturate((1 - std.max(std.abs(found.x), std.abs(found.y))) * 6);
        return d.vec4f(std.textureLoad(scenery.$.land, d.vec2i((found * 0.5 + 0.5) * size), 0).xyz, edge);
      }
      near = far;
      step *= GROWTH;
      far += step;
    }
    return d.vec4f();
  };

  /**
   * The light the sea mirrors, in place of the sky's alone: the land the screen holds along the
   * reflected ray, else the clouds and the sky. Ripples bend the ray; the clouds see them softened,
   * since the deck's edges would glint pixel by pixel, and the land past `CALMED`. Under rock the
   * water sees as little of the sky, and takes as little of its light, as the land there does.
   */
  const mirror = (material: shading.Material, point: shading.Point) => {
    'use gpu';
    const direction = shading.reflectionOf(point, material.roughness);
    const soft = std.reflect(std.neg(point.view), std.normalize(std.mix(d.vec3f(0, 1, 0), point.normal, 0.3)));
    const mirrored = clouds.mirrored(point.position, soft);
    const sky = terrain.shelterAt(point.position + d.vec3f(0, 0.5, 0), d.f32(1));
    let reflection = std.mix(environment.reflection(direction, material.roughness), mirrored.xyz, mirrored.w) * sky;
    // Looking down into the water the mirror is too faint to be worth the trace
    const glancing = std.pow(1 - std.saturate(std.dot(point.normal, point.view)), 5);
    const away = std.distance(point.position, cameras.current.$.position);
    const near = 1 - std.smoothstep(TRACED[0], TRACED[1], away);
    if (glancing > 0.03 && near > 0) {
      const land = traced(point.position + d.vec3f(0, 0.02, 0), std.normalize(std.mix(direction, soft, std.smoothstep(CALMED[0], CALMED[1], away))));
      reflection = std.mix(reflection, land.xyz, land.w * near);
    }
    return shading.surrounded(material, point, environment.irradiance(point.normal) * sky, reflection);
  };

  const weather = clouds.weather.as('uniform');
  /**
   * The light off the sea from one direction: by night the moon's, off smooth water at
   * `MOON_GLINT.sharper` of the sea's roughness and `MOON_GLINT.light` of its light, a narrow dim
   * path rather than a blot, but whole on foam, which the moon lights as it lights the land;
   * the lamps' as they fall.
   */
  const glint = (material: shading.Material, point: shading.Point, direction: d.v3f, radiance: d.v3f) => {
    'use gpu';
    const moon = std.select(d.f32(0), weather.$.night, std.dot(direction, shading.towardsSun()) > 0.99999);
    const sharpened = shading.Material(material);
    const smooth = moon * (1 - frothed.$);
    sharpened.roughness = material.roughness * std.mix(1, MOON_GLINT.sharper, smooth);
    return shading.pbr(sharpened, point, direction, radiance * std.mix(1, MOON_GLINT.light, smooth));
  };

  /**
   * The surface over the eye's column: the water the window's column holds, else level 0's word's,
   * or that of the space other than its ground's the eye stands in, a cave's under the column's
   * ground.
   */
  const surfaceOver = (eye: d.v3f) => {
    'use gpu';
    const column = d.vec2i(std.floor(eye.xz));
    if (!fluid.inside(column)) {
      const held = wetAt(cellIn(0, eye.xz), eye.y);
      return std.select(d.f32(-1e9), held.surface, held.wet && eye.y >= held.ground);
    }
    const held = fluid.columnAt(column);
    return std.select(d.f32(-1e9), held.x + held.z + held.y, held.y > WET && eye.y >= held.x);
  };
  /** The surface of the water in the other space of the eye's column the eye stands in, as a tunnel flooded under a lake; -1e9 where it stands in none that holds water. */
  const shelfOver = (eye: d.v3f) => {
    'use gpu';
    const shelves = fluid.shelvesOf(d.vec2i(std.floor(eye.xz)));
    for (let k = d.u32(0); k < shelves.y; k++) {
      const space = fluid.shelfAt(shelves.x + k);
      if (space.water > WET && space.floor <= eye.y && eye.y < space.ceiling) return space.floor + space.water;
    }
    return d.f32(-1e9);
  };

  /**
   * The sea in the levels' tints, keeping its brightness: blue where the sea reads an even level
   * and orange where it reads an odd one, with a blue line where it steps; red over the land's
   * fade bands and the volume's hand-over; green over the span where the mirror's trace fades;
   * yellow where the plane hands over to the levels' exact heights; magenta over the window.
   */
  const tinted = (color: d.v3f, at: d.v3f, exact: number, patch: number) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const off = std.abs(at - eye);
    const reach = levelReach(off);
    const octave = octaveOf(at);
    let tint = std.select(d.vec3f(0.25, 0.45, 1), d.vec3f(1, 0.6, 0.2), d.i32(std.floor(octave)) % 2 === 1);
    const fading = reach / std.exp2(std.max(std.floor(std.log2(reach / FADE)), 0));
    const handing = std.max(std.max(off.x, off.z), off.y);
    if ((fading >= FADE && fading <= FADE + FADING) || (handing >= HANDOVER[0] && handing <= HANDOVER[1])) tint = d.vec3f(1, 0.1, 0.06);
    const far = std.distance(at, eye);
    if (far > TRACED[0] && far < TRACED[1]) tint = std.mix(tint, d.vec3f(0.2, 1, 0.2), 0.5);
    if (exact > 0 && exact < 1) tint = std.mix(tint, d.vec3f(1, 0.9, 0.1), 0.5);
    if (fluid.inside(d.vec2i(std.floor(at.xz)))) tint = d.vec3f(1, 0.1, 1);
    // An octave of the reader spans `reach` ln 2 cells here
    if (std.abs(octave - std.round(octave)) * reach * 0.69 < patch * 1.5) tint = d.vec3f(0.1, 0.2, 1);
    return tint * (std.dot(color, d.vec3f(0.3, 0.6, 0.1)) * 2 + 0.005);
  };

  /**
   * What an eye under the water sees along a ray from `eye`, the surface at `over`: the land, dimmed
   * by the water over it on the sun's way down and on the way to the eye, with caustics on a bed in
   * the sun, and the light the water scatters on the way. Looking up, the surface's underside, lit
   * from over it. `sky` says the ray met no land.
   */
  const beneath = (eye: d.v3f, direction: d.v3f, land: d.v3f, sky: boolean, reach: number, over: number, ndc: d.v2f) => {
    'use gpu';
    const sun = shading.towardsSun();
    // The light at the surface over the eye, and the share the sun gives it, which falls at night
    const light = shading.incoming(d.vec3f(eye.x, over, eye.z));
    const sunny = std.saturate(sun.y * 4) * (1 - weather.$.night * 0.85);
    const toSurface = std.select(d.f32(1e9), (over - eye.y) / direction.y, direction.y > 1e-4);
    const through = std.min(std.min(reach, toSurface), 400);
    let seen = d.vec3f(land);
    if (toSurface < reach) {
      // The water's own colour, and the light from over it, brightest looking straight up and
      // rippling a texel at a time, with the caustics' lines and the sun's glare as the water bends it
      const hit = eye + direction * toSurface;
      const tilt = caustics.tilt(hit.xz, time.$) * UNDERSIDE.tilt;
      const up = std.saturate(std.dot(direction, std.normalize(d.vec3f(tilt.x, 1, tilt.y))));
      const crisp = std.smoothstep(UNDERSIDE.crisp[0], UNDERSIDE.crisp[1], up);
      let pattern = caustics.soft(hit.xz + time.$ * 0.15, 1);
      if (crisp > 0) pattern = std.mix(pattern, caustics.at(hit.xz, time.$), crisp);
      const lines = std.smoothstep(0.55, 0.95, pattern) * std.exp(-toSurface / UNDERSIDE.fades);
      const zenith = environment.reflection(d.vec3f(0, 1, 0), d.f32(1));
      const lit = (zenith * UNDERSIDE.sky + light * UNDERSIDE.light) * std.pow(up, UNDERSIDE.opens);
      const toward = std.saturate(-std.dot(direction, std.refract(std.neg(sun), d.vec3f(0, 1, 0), 1 / IOR)));
      const air = shading.settings();
      const glare = air.sunColor * (air.sunIntensity * sunny * (std.pow(toward, UNDERSIDE.sharp) * UNDERSIDE.glare + std.pow(toward, UNDERSIDE.spread) * UNDERSIDE.halo) * (0.5 + lines));
      seen = (SCATTERS * light * (std.exp(-ABSORBS * DIMS * std.max(over - eye.y, 0)) * 0.6) + lit) * (1 + lines * UNDERSIDE.lines) + glare;
    } else {
      const bed = eye + direction * reach;
      const depth = std.max(over - bed.y, 0);
      seen = land * std.exp(-ABSORBS * DIMS * depth);
      const fade = std.exp(-depth / CAUSTICS.fades) * (1 - std.smoothstep(CAUSTICS.deepest * 0.6, CAUSTICS.deepest, depth)) * (1 - std.smoothstep(CAUSTICS.reach * 0.6, CAUSTICS.reach, reach));
      if (fade * sunny > 0.01 && !sky) {
        // Cast down the sun's ray from the surface, in the blocks' texels
        const cast = bed.xz + (sun.xz / std.max(sun.y, 0.2)) * depth;
        const lines = std.smoothstep(0.72, 0.92, caustics.at(cast, time.$));
        const lit = shading.sunShadowed(shading.pointAt(bed, d.vec3f(0, 1, 0)));
        seen *= 1 + lines * CAUSTICS.light * sunny * lit * fade;
      }
    }
    // Absorbed on the way to the eye, and lit by the scattered light of the way's middle depth
    const passed = std.exp(-ABSORBS * through);
    const middle = eye.y + direction.y * through * 0.5;
    let color = seen * passed + SCATTERS * light * std.exp(-ABSORBS * DIMS * std.max(over - middle, 0)) * (1 - passed) * 0.6;
    if (shafts && sunny > 0.01) {
      const below = std.refract(std.neg(sun), d.vec3f(0, 1, 0), 1 / IOR);
      const towards = std.saturate(-std.dot(direction, below));
      const far = std.min(through, SHAFTS.reach);
      let gathered = d.f32(0);
      for (let n = 0; n < SHAFTS.taps; n++) {
        const t = ((d.f32(n) + 0.5) / SHAFTS.taps) * far;
        const p = eye + direction * t;
        const cast = p.xz + (sun.xz / std.max(sun.y, 0.2)) * std.max(over - p.y, 0);
        gathered += std.smoothstep(0.35, 0.8, caustics.soft(cast, SHAFTS.spread)) * std.exp(-SHAFTS.fades * t);
      }
      color += SCATTERS * light * sunny * (gathered / SHAFTS.taps) * far * SHAFTS.light * (0.3 + 1.5 * towards * towards * towards);
    }
    return color * (1 - CORNERS * std.dot(ndc, ndc) * 0.5);
  };

  /** The land at a pixel with the water over it, if any. */
  const watered = (corner: d.Infer<typeof passes.fullScreen.Vertex>) => {
    'use gpu';
    const view = cameras.current.$;
    const ndc = d.vec2f(corner.uv.x * 2 - 1, 1 - corner.uv.y * 2);
    const ray = cameras.rayOf(view, ndc);
    const pixel = d.vec2i(corner.position.xy);
    drawn.$ = corner.position.xy / corner.uv;
    const held = std.textureLoad(scenery.$.depth, pixel, 0);
    const landed = std.textureLoad(scenery.$.land, pixel, 0);
    const land = landed.xyz;
    const reach = cameras.distanceOf(view, held) / std.dot(ray.direction, cameras.forwardOf(view));
    // Under the water or not, a pixel at a time: where its point on the near plane lies, against the
    // surface the water's quads draw there, so the line follows the waves as the eye passes through,
    // and the ripples' fine layer, where the sea draws it
    const shelf = shelfOver(view.position);
    const over = std.select(surfaceOver(view.position), shelf, shelf > -1e8);
    const nearest = cameras.distanceOf(view, d.f32(1 - cameras.farDepth())) / std.dot(ray.direction, cameras.forwardOf(view));
    let line = view.position.y - over;
    let sunken = line < 0;
    meniscus.$ = 1e9;
    if (std.abs(line) < 1) {
      const lens = ray.origin + ray.direction * nearest;
      let surface = fluid.surfaceAt(lens.xz);
      if (surface < -1e8 || shelf > -1e8) surface = over;
      surface += perlin2d.sample(lens.xz * 1.7 + d.vec2f(time.$ * -0.52, time.$ * 0.38)) * RIPPLES;
      line = lens.y - surface;
      sunken = line < 0;
      meniscus.$ = (line * shown.$.focal) / nearest;
      // Over the water at the near plane, a ray falling steeply enough to meet the surface within
      // `HAND` past it may find the quads there behind the near plane: if it finds no water in front
      // of land under the surface, it entered it there. Any shallower ray meets the water where the
      // quads or the sea's plane draw it
      if (!sunken && line < -ray.direction.y * HAND && held !== cameras.farDepth() && ray.origin.y + ray.direction.y * reach < surface) {
        sunken = waveOf(std.textureLoad(scenery.$.waterline, pixel, 0)).distance >= reach;
      }
    }
    if (sunken) {
      clouded.$ = true;
      stirred.$ = 1;
      return beneath(ray.origin, ray.direction, land, held === cameras.farDepth(), reach, over, ndc);
    }
    // Over the water from an eye just under it: the ray rose through the surface before the near plane
    if (view.position.y < over) return d.vec3f(land);
    const down = -ray.direction.y;
    let meets = (view.position.y - LEVEL) / std.select(down, d.f32(1e-5), std.abs(down) < 1e-5);
    const wave = waveOf(std.textureLoad(scenery.$.waterline, pixel, 0));
    // How far the land's depth may be off along the ray, from one step of the depth buffer there,
    // and as far as it may be at the nearest near plane, which no move of the eye changes
    const step = std.abs(cameras.distanceOf(view, held * (1 - 1.2e-7)) - cameras.distanceOf(view, held));
    const coarsest = (reach * reach * 1.2e-7) / NEAR;
    // Far off, where a step of the depth buffer may span cells, the plane's water takes how deep
    // it lies from the levels' exact heights, or its depth and rims would turn with every move or
    // with the near plane; the depth then only finds land standing well in front of it
    const exact = std.smoothstep(0.5, 2, coarsest);
    const blur = std.mix(0.03 + step * 1.5, coarsest * 5.5, exact);
    // A far lake's surface, which reaches into the dry cells beside it over the land its shore draws under it
    let lake = d.f32(-1);
    let lakeT = d.f32(1e9);
    if (held > 0 && down > 1e-4) {
      let kept = keptOf(landed.w);
      if (kept < 0) kept = faces.levelsAt(corner.position.xy, held, std.textureLoad(scenery.$.nearest, pixel, 0)).x;
      if (kept >= QUARTERED) {
        const at = ray.origin + ray.direction * reach;
        const far = levelReach(std.abs(at - view.position));
        lake = lakeBeside(kept, at.xz, smoothedIn(kept + 1, far), turnedIn(kept + 1, far));
        if (lake >= 0) lakeT = std.select(d.f32(1e9), (view.position.y - lake) / down, view.position.y > lake);
      }
    }
    // No water lies in front of the land: neither the window's nor a box's, nor the sea's plane or a lake's
    if (wave.distance >= reach + blur && (meets <= 0 || meets >= reach + blur) && lakeT >= reach) return d.vec3f(land);
    // Where the ray meets the sea's plane, which holds beyond the window where either level whose
    // land the pixel may draw holds the sea, or over the sky either level about the crossing, or
    // the cell it crosses lies beside the sea, and the window's water and the far boxes
    let crossing = ray.origin + ray.direction * meets;
    const band = bandOf(crossing);
    let shows = d.vec2i(band);
    if (held > 0) {
      const kept = keptOf(landed.w);
      shows = d.vec2i(kept, kept);
      if (kept < 0) shows = faces.levelsAt(corner.position.xy, held, std.textureLoad(scenery.$.nearest, pixel, 0));
    }
    // A sea-level lake drained under the sea's surface draws as the sea at its own level. A ray
    // that meets the sea's surface over the window and leaves the window before meeting its water
    // finds that level where it leaves, and across the `EASED` cells past the window's edge the
    // plane eases from the window's level there to its own, so the two meet without a gap or step
    let flat = d.f32(LEVEL);
    let probe = crossing.xz;
    let leaves = d.f32(0);
    let exits = d.f32(-1);
    let across = d.f32(0);
    if (down > 1e-4 && fluid.inside(d.vec2i(std.floor(ray.origin.xz)))) {
      const low = d.vec2f(fluid.cornerOf());
      const side = std.select(low, low + VOLUME, std.gt(ray.direction.xz, d.vec2f()));
      const toward = std.select((side - ray.origin.xz) / ray.direction.xz, d.vec2f(1e9), std.lt(std.abs(ray.direction.xz), d.vec2f(1e-6)));
      exits = std.min(toward.x, toward.y);
      across = std.select(std.abs(ray.direction.x), std.abs(ray.direction.z), toward.y < toward.x);
      if (fluid.inside(d.vec2i(std.floor(crossing.xz))) && wave.distance >= exits + 0.01) {
        leaves = exits + 0.01;
        probe = ray.origin.xz + ray.direction.xz * leaves;
      }
    }
    // The ray meets a drained lake between where it leaves the window, or meets the sea's surface,
    // and where it meets the land, which a draining lake may slope across: its level at each end,
    // where that end holds it, else the other end's, and in between, the line that joins them
    const finest = seaOf(waterWordAt(shows.x, probe));
    const met = std.select(waterWordAt(shows.y, probe), waterWordAt(shows.x, probe), finest);
    const from = std.max(meets, leaves);
    const ground = (ray.origin + ray.direction * std.min(reach, from + 1e5)).xz;
    const landWord = std.select(waterWordAt(shows.y, ground), waterWordAt(shows.x, ground), seaOf(waterWordAt(shows.x, ground)));
    const near = seaOf(met) && surfaceOf(met) < LEVEL - 0.05;
    const beyond = held > 0 && reach > from && seaOf(landWord) && surfaceOf(landWord) < LEVEL - 0.05;
    if ((near || beyond) && down > 1e-4) {
      const start = std.select(surfaceOf(landWord), surfaceOf(met), near);
      const end = std.select(start, surfaceOf(landWord), beyond);
      const rise = (end - start) / std.max(reach - from, 1e-3);
      const sloped = from + std.max(view.position.y - down * from - start, 0) / std.max(down + rise, 1e-4);
      // Where the ray meets the level blended about where it meets that line
      flat = view.position.y - down * sloped;
      flat = drainedAt(std.select(shows.y, shows.x, finest), (ray.origin + ray.direction * sloped).xz, flat);
      meets = std.max((view.position.y - flat) / down, leaves);
      // Where that crossing finds no lake, over a crater's pool or a rim past the window, the ray
      // goes on towards the land under the lake, half a cell at a time, to where it first stands
      // under the lake's surface
      if (beyond) {
        let at = (ray.origin + ray.direction * meets).xz;
        let word = std.select(waterWordAt(shows.y, at), waterWordAt(shows.x, at), seaOf(waterWordAt(shows.x, at)));
        if (!seaOf(word) && !besideSea(shows.y, at)) {
          const step = (d.f32(d.i32(1) << d.u32(shows.y)) * 0.5) / std.max(std.length(ray.direction.xz), 1e-3);
          const steps = d.i32(std.ceil((reach - meets) / step));
          for (let n = 1; n <= steps; n++) {
            const t = std.min(meets + d.f32(n) * step, reach);
            at = (ray.origin + ray.direction * t).xz;
            word = std.select(waterWordAt(shows.y, at), waterWordAt(shows.x, at), seaOf(waterWordAt(shows.x, at)));
            if (seaOf(word) && view.position.y - down * t <= surfaceOf(word)) {
              flat = surfaceOf(word);
              meets = t;
              break;
            }
          }
        }
      }
      // A ray that meets the plane past the ramp's end meets no part of it
      const span = EASED / std.max(across, 1e-3);
      if (exits > 0 && meets > exits && meets <= exits + span) {
        const edge = fluid.columnAt(d.vec2i(std.floor(ray.origin.xz + ray.direction.xz * (exits - 0.01))));
        const inner = std.select(flat, edge.x + edge.y + edge.z, edge.y > WET);
        const height = view.position.y - down * exits;
        const falls = down + (flat - inner) / span;
        const ramp = std.select(exits + (height - inner) / falls, exits, height <= inner);
        if (height <= inner || (falls > 0 && ramp <= exits + span)) meets = std.max(ramp, leaves);
        flat = view.position.y - down * meets;
      }
      crossing = ray.origin + ray.direction * meets;
    }
    const finer = seaOf(waterWordAt(shows.x, crossing.xz));
    const crossed = std.select(shows.y, shows.x, finer);
    const sea = finer || seaOf(waterWordAt(shows.y, crossing.xz));
    const reaching = !sea && besideSea(crossed, crossing.xz);
    const plane = meets > 0 && !fluid.inside(d.vec2i(std.floor(crossing.xz))) && (sea || reaching);
    // A box's top at the sea's height ties the plane where it holds, and the jitter would choose
    // between them a cell at a time: the plane shades it, a side still in front of it
    const boxed = ray.origin.y + ray.direction.y * wave.distance;
    const tied = wave.normal.y > 0.99 && std.abs(boxed - flat) < 0.1;
    const onPlane = plane && (meets < wave.distance || tied);
    // So does a far lake's box top its lake's plane, so a far lake shades as one surface
    const lakeTied = wave.normal.y > 0.99 && std.abs(boxed - lake) < 0.1;
    const onLake = lakeT < reach && (lakeT < std.select(wave.distance, meets, onPlane) || lakeTied);
    const distance = std.select(std.select(wave.distance, meets, onPlane), lakeT, onLake);

    if (distance >= reach + blur) {
      return d.vec3f(land);
    }

    const at = ray.origin + ray.direction * distance;
    // The bed under the water, how far the nearest shore lies, the surface's own tilt and how fast it runs
    let bed = wave.deep;
    const under = shoreAt(at, exact, std.select(std.select(servedAt(at), std.select(shows.y, shows.x, wetOf(waterWordAt(shows.x, at.xz))), held > 0), crossed, onPlane), std.select(d.f32(-1e9), flat, onPlane && reaching));
    // Beside the sea, land whose blended heights stand over the surface stands in front of it
    if (onPlane && reaching && under.x >= flat) return d.vec3f(land);
    let ashore = under.y;
    let tilt = d.vec3f(wave.normal);
    let drift = d.vec2f(wave.drift);
    let churn = wave.churn;
    if (onLake) {
      bed = (reach - distance) * down;
      ashore = bed * 3;
      tilt = d.vec3f(0, 1, 0);
      drift = d.vec2f();
      churn = 0;
    }
    if (onPlane && !onLake) {
      bed = std.select(flat - under.x, std.max(reach - distance, 0) * down, under.x < 0);
      tilt = d.vec3f(0, 1, 0);
      drift = d.vec2f();
      churn = 0;
    }
    const swift = std.length(drift);
    const through = bed / std.max(down, 0.05);
    const covered = std.mix(std.smoothstep(-blur, blur, reach - distance), 1, exact);
    const sunk = std.mix(std.min(std.max(reach - distance, 0), through), through, exact);
    // Ripples flatten with distance before they turn finer than a pixel
    const calm = 1 / (1 + distance * 0.03);
    const fine = std.saturate((70 - distance) / 25);
    // Still water ripples where the wind drifts them, running water where it runs
    const running = std.smoothstep(0.2, 1, swift);
    let ripples = slopeAt(at.xz, time.$, fine * (1 - running));
    let broken = perlin2d.sample(at.xz * 0.9 + time.$ * 0.2) * 0.5 + 0.5;
    if (running > 0) {
      const carried = carriedAt(at.xz, drift, time.$);
      ripples = std.mix(ripples, carried, running);
      broken = std.mix(broken, std.saturate(carried.x * 0.8 + 0.5), running);
    }
    // Water whitens with air by the power it spends, the flux it carries times the height it loses
    // over a cell: to friction against its bed, or down steep ground as far as its surface falls
    // along its flow. The surface's tilt spans two cells, so the white is smooth across steps
    const steep = std.smoothstep(STEEP[0], STEEP[1], 1 - tilt.y);
    const friction = frictionOf(wave.deep, swift);
    const fall = std.max(std.dot(tilt.xz, drift), 0) / (std.max(swift, 1e-3) * std.max(tilt.y, 0.1));
    const air = aerationOf(swift * std.max(wave.deep, FILM), std.mix(friction, std.max(friction, fall), steep));
    // Water running fast foams in thin streaks of the falls', laid along its flow, the bed seen
    // between them, where still water foams in a broken rim and along its edges. Its air whitens
    // that share of it in strands, full white and round as a fall's, that close as it fills, and
    // steep water no more than `STRANDS` of it
    const sheeting = std.smoothstep(FRONTS, FRONTS * 4, swift);
    let strands = d.f32(1);
    let white = air;
    let ridges = d.vec2f();
    if (sheeting > 0) {
      const runs = fallsOf.runAt(at.xz, drift, air * std.mix(1, STRANDS, steep), time.$);
      strands = std.mix(1, 0.85 * runs.x, sheeting);
      white = std.mix(air, runs.y, sheeting);
      ridges = (d.vec2f(-drift.y, drift.x) / std.max(swift, 1e-3)) * (runs.z * air * sheeting);
    }
    const slope = ripples * (0.16 * calm) + ridges;
    const normal = std.normalize(tilt + d.vec3f(-slope.x, 0, -slope.y));
    // Foam: a broken rim where the water meets the land, laps that run up the shallows, white
    // water where it spends its power and along its moving edges, and the churn where a fall lands
    const lap = std.fract(time.$ * 0.22 - ashore * 0.9 + broken * 0.35);
    const rim = (1 - std.smoothstep(0.04, 0.3 + broken * 0.3, ashore)) * strands;
    const laps = std.smoothstep(0.82, 0.95, lap) * (1 - std.smoothstep(0.3, 1.8, ashore)) * broken;
    const fronts = (1 - std.smoothstep(0.2, 1, ashore)) * sheeting * std.mix(broken, strands, sheeting);
    const churned = std.smoothstep(CHURNING[0], CHURNING[1], churn) * (0.45 + 0.55 * broken);
    const shore = std.saturate(rim + laps + white + fronts + churned) * calm;

    const body = std.mix(std.mix(SHALLOW, DEEP, std.saturate(bed / 5)), FROTH, shore);
    // Ripples smaller than a pixel would glint on one frame and not the next: they roughen instead,
    // by how much their slope turns across the patch of sea a shown pixel covers
    const patch = (distance * PIXEL * shown.$.resolved) / (drawn.$.y * std.max(down, 0.03));
    const spread = 0.16 * calm * patch * (0.55 + 1.7 * 0.6 * fine) * 2;
    const smooth = std.mix(0.3, 0.09, calm);
    const rough = std.min(std.sqrt(smooth * smooth + spread * spread), 0.4);
    const material = materials.glossy(body, std.mix(std.mix(rough, CHURNED, steep), d.f32(0.8), shore));
    // Foam and water thick with air are too pale to see through far
    const opacity = std.max(1 - std.exp(-sunk * 0.45), shore * 0.9);
    frothed.$ = shore;
    const color = shading.shadeClear(material, shading.pointAt(at, normal), opacity);
    const water = std.max(color.xyz + land * (1 - color.w), d.vec3f());
    const shaded = std.mix(land, water, covered);
    stirred.$ = covered;
    if (shown.$.levels === 1) return tinted(shaded, at, exact, patch);
    return d.vec3f(shaded);
  };

  // The clouds lie over the land and the sea alike, from the land's depth: under the sea's
  // surface no cloud lies
  const pixelOf = (corner: d.Infer<typeof passes.fullScreen.Vertex>) => {
    'use gpu';
    let color = watered(corner);
    let clear = d.f32(1);
    if (!clouded.$) {
      const cloud = clouds.over(corner.uv, std.textureLoad(scenery.$.depth, d.vec2i(corner.position.xy), 0));
      color = color * cloud.w + cloud.xyz;
      clear = cloud.w;
    }
    const line = meniscus.$;
    if (std.abs(line) < MENISCUS.dark + 1) {
      const dark = std.select(d.f32(0), 1 - std.smoothstep(MENISCUS.dark * 0.4, MENISCUS.dark, -line), line < 0);
      const bright = std.select(d.f32(0), 1 - std.smoothstep(MENISCUS.bright * 0.4, MENISCUS.bright, line), line >= 0);
      color *= (1 - MENISCUS.dims * dark) * (1 + MENISCUS.brightens * bright);
    }
    // Water under a veil of cloud keeps its history as the cloud does
    return seen(color, stirred.$ * clear);
  };

  /**
   * The sea's plane around the window, in depth alone: eight quads reaching past the far land,
   * framing the window, where the fluid's water stands instead.
   */
  const surfaceAt = (vertexIndex: number) => {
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
    return map.$[WETS + d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x)];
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
   * Gathers a listing chunked level's chunks that hold boxed cells, a workgroup to a strip of
   * them, into the list its draw reads. Every chunk has its place, so none goes unlisted.
   */
  const gatherChunks = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [CHUNKS_ALONG], in: { group: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ group, lid }) => {
      'use gpu';
      const strip = group.x;
      const level = group.y;
      if (((stale.$ >>> (level + 1)) & 1) === 0) return;
      const chunk = stripping.$[level * CHUNKS + strip * CHUNKS_ALONG + lid];
      let any = false;
      for (let n = 0; n < CHUNK_WORDS; n++) if (chunk.boxed[n] !== 0) any = true;
      if (!any) return;
      const slot = std.intdiv(std.atomicAdd(counts.$[level].vertexCount, CHUNK_VERTICES), CHUNK_VERTICES);
      chunking.$[level * CHUNKS + slot] = Chunk(chunk);
    }),
  });

  /**
   * A corner of a boxed cell of a chunked level: its top, through corners it shares with the cells
   * beside, each at the height and with the normal and depth the window's corners would take
   * there, so a slope is one surface and the window's edge meets it; or the side of the two that
   * may face the eye, from those corners down past the lowest the land drawn there may stand.
   * Behind water its top meets, a side lies under that water's top and shows only where that top
   * is not drawn, so the box stays whole. Nowhere where the cell is not boxed, is dry now or lies
   * wholly past its level's band, or where the side faces away.
   */
  const cellAt = (vertexIndex: number) => {
    'use gpu';
    const level = std.intdiv(vertexIndex, CHUNKED_VERTICES);
    const inLevel = vertexIndex % CHUNKED_VERTICES;
    const chunk = chunked.$[level * CHUNKS + std.intdiv(inLevel, CHUNK_VERTICES)];
    const n = std.intdiv(inLevel % CHUNK_VERTICES, CELL);
    const face = std.intdiv(vertexIndex % CELL, 6);
    const quad = boxCorners.$[vertexIndex % 6];
    const view = cameras.current.$;
    const nowhere = Top({ position: NOWHERE, near: d.vec3f(), level, normal: d.vec3f(), deep: 0, facing: d.vec2f() });
    if (((chunk.boxed[n >>> 5] >>> (n & 31)) & 1) === 0) return nowhere;
    const cell = chunk.cell + d.vec2i(d.i32(n % CHUNK), d.i32(std.intdiv(n, CHUNK)));
    const spacing = d.f32(d.i32(1) << level);
    const origin = d.vec2f(where.$.levels[level].xy);
    const low = origin + d.vec2f(cell) * spacing;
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
    const spacing = d.f32(d.i32(1) << level);
    const low = d.vec2f(d.f32(run.x), d.f32(run.z));
    const length = kind.cells;
    const size = d.vec2f(d.f32(length) * spacing, spacing);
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
    if (!wet || !banded || (face > 0 && std.dot(view.position.xz - edge, facing) <= 0)) {
      return Top({ position: NOWHERE, near: d.vec3f(), level: tagged, normal: d.vec3f(), deep: 0, facing: d.vec2f() });
    }
    const corners = run.corners;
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
    return at.xz - top.facing * (d.f32(d.i32(1) << (top.level % LEVELS)) * 0.01);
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
    const across = d.vec2i(std.floor(owned + top.facing * (d.f32(d.i32(1) << (top.level % LEVELS)) * 0.02)));
    if (std.any(std.ne(top.facing, d.vec2f())) && fluid.inside(across)) {
      const held = fluid.columnAt(across);
      if (held.y > WET && top.near.y + cameras.current.$.position.y < held.x + held.y + held.z + SLIVER) return true;
    }
    return !wetOf(map.$[WATERS + cell]);
  };
  const drawTops = (pass: Parameters<NonNullable<Parameters<typeof passes.drawing>[0]['draw']>>[0]) => {
    for (let level = 0; level < CHUNKED; level++) pass.drawIndirect(draws, level * DRAW);
    pass.drawIndirect(draws, (CHUNKED + half) * DRAW);
  };

  return {
    /** The land's targets the sea reads, for the pass that draws it to share and to replace on a resize. */
    part,
    /**
     * The sea's surface in the depth buffer, drawn after the sea, which reads the land's depth: TAA
     * then moves a water pixel's history with the water, not with the bed under it.
     */
    surface: passes.drawing({
      label: 'sea depth',
      Vertex: Surface,
      at: surfaceAt,
      cutout: (surface: d.Infer<typeof Surface>) => {
        'use gpu';
        const band = bandOf(surface.world);
        return !seaOf(waterWordAt(band.x, surface.world.xz)) && !seaOf(waterWordAt(band.y, surface.world.xz));
      },
      draw: (pass) => pass.draw(48),
    }),
    /** The land's depth the far water's boxes read, for their pass to share and to replace on a resize. */
    beds: under,
    /**
     * The far water as boxes into the waterline the sea reads, in a pass of their own whose depth
     * starts clear, so the nearest box's fragment holds each pixel; each drops behind the land.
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
        const land = std.textureLoad(beds.$.depth, pixel, 0);
        if (top.position.z <= land) return true;
        const kept = keptOf(std.textureLoad(beds.$.land, pixel, 0).w);
        if (kept >= 0) return kept !== d.i32(top.level % LEVELS) || unowned(top);
        // Over the sky no land says a level, and a coarse box near the eye would hang in it: each
        // keeps to its own band there, as in depth
        const levels = std.select(faces.levelsAt(top.position.xy, land, std.textureLoad(beds.$.nearest, pixel, 0)), bandOf(top.near + cameras.current.$.position), land === cameras.farDepth());
        return (levels.x !== d.i32(top.level % LEVELS) && levels.y !== d.i32(top.level % LEVELS)) || unowned(top);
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
        const band = bandOf(top.near + cameras.current.$.position);
        return unowned(top) || (band.x !== d.i32(top.level % LEVELS) && band.y !== d.i32(top.level % LEVELS));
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
    /** What the cell at an index of the levels' maps holds, its ground the stretch its water lies on. */
    heldIn,

    initAsync: () => Promise.all([listTops, listChunks, listShelves, carry, gatherChunks].map((kernel) => kernel.initAsync())).then(() => undefined),

    destroy() {
      for (const made of [runs, chunks, draws, stripChunks]) made.destroy();
    },
    drawing: passes.drawing({
      ...passes.fullScreen,
      label: 'sea',
      pixelOf,
      color: passes.shaded,
      inject: () => (cfg) => cfg.with(shading.ambient, mirror).with(shading.reflect, glint),
      draw: (pass) => pass.draw(3),
    }),
  };
}
