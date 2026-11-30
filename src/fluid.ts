import { bindings, cameras, clock, materials, passes, readback, shading, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { sequence } from './blasts.ts';
import { Edge, edgeOf, FILM, riseOf, WET } from './edges.ts';
import { placeOf, SIDE, SIDE_OFFSETS, SIDE_SHIFT, SIDES, tileKey } from './bricks.ts';
import { Kind, LEVEL, SEA, STOREYS, VOLUME, woody } from './cells.ts';
import { heightOf, stillOf, surfaceOf, volcanoNear, wetOf } from './land.ts';
import { topOf } from './runs.ts';
import { WATER } from './reach.ts';
import { AWAKE, HANDLES, MARGIN, RECORD, RESTS, SKY, SPAN, WATERS, type Terrain } from './terrain.ts';
/**
 * The step the sim's constants are given for, how hard a difference of surfaces drives a flow, and
 * how much of a flow lasts such a step. The Water setting splits each into `steps` finer ones, each
 * keeping the share of a flow that makes a `STEP` keep `KEEPS`, so a second of water runs the same
 * at every setting and only moves in smaller strides.
 */
const STEP = 1 / 60;
const PULL = 30;
const KEEPS = 0.985;
/**
 * Water deep across a face runs as deep water does, not as a film: it is drawn as many times as
 * hard as it is deep, up to this many, and keeps more of its flow, losing a share over the root of
 * its depth past the first cell. A hole blasted in the sea or a lake draws water in from afar in
 * seconds, while films, falls and streams a cell deep run as they did.
 */
const DEEPEST = 16;

/** The share of its flow water `deep` across a face keeps over a `STEP`, as the module's comments above say. */
const keepsOf = (deep: number) => {
  'use gpu';
  return 1 - std.inverseSqrt(std.max(std.clamp(deep, 1, DEEPEST) - 1, 1)) * (1 - KEEPS);
};

/**
 * The height water `deep` running at `drift`, in cells a second, loses to its bed over a cell: the
 * difference of surfaces that keeps such a flow running against what it loses each second.
 */
export const frictionOf = (deep: number, drift: number) => {
  'use gpu';
  return (((1 - keepsOf(deep)) / STEP) * drift) / PULL;
};
/**
 * How far ahead, in seconds, a flow reads the head across its face from how fast the two surfaces
 * part. A ripple a few cells across settles in a fraction of a second, while waves, surges and the
 * rush into a hole, far slower, keep their way.
 */
const TAU = 0.005;
/**
 * Lava keeps less of its flow than water. Its heat runs from 1 as it wells to `SOLID`, where it
 * sets to rock, and it stiffens as it cools: runny, it flows at a share of water's pull, holds
 * only a gentle slope at rest and leaves a thin film where it ran; nearly set, it barely moves,
 * holds a steep slope and a thick film.
 */
const LAVA_KEEPS = 0.92;
const SOLID = 0.1;
const RUNNY = { pull: 0.3, holds: 0.03, film: 0.06 };
const STIFF = { pull: 0.02, holds: 0.5, film: 0.4 };
/** The heat lava loses a second, and more over its depth as it thins, so its edges set first. */
const COOLS = { base: 0.006, thin: 0.004 };
/** Rock lava just set into keeps glowing on what stands by it at this share of molten lava's, fading over this many seconds. */
const EMBERS = { glow: 0.35, seconds: 40 };
export { WET };
/** Water thinner than `WET` dries away this fast. */
const DRIES = 0.05;
/**
 * A crater's floor, this near its volcano's centre in its radii, holds a lake of lava this deep
 * that stays molten, refilling this fast in cells a second.
 */
const LAKE = { reach: 0.085, depth: 1.2, rate: 2 };
/** The share of a volcano's radius from its centre that is hot rock, where a blast lets lava out. */
const HOT = 0.6;
/** Lava set to rock where it meets water, in cells a second, and water boiled off for each cell of it. */
const QUENCH = 1.5;
const BOILS = 0.6;
/**
 * Water falling into a column from a surface this much higher churns it, by the flow times the
 * drop past this, the churn following it at this share a `STEP`. Only water that leaves a floor
 * over the column's surface falls through air: a surge's front in one pool runs, it does not churn.
 */
const CHURNS = { drop: 1.5, follows: 0.04 };
/** Water churned this hard throws up spray, from this many columns at most. */
const SPRAYS = 0.5;
const SPRAYING = 48;
/** The share of lava's glow that spreads to each column further from it, and the share of the way to it a column's glow goes a `STEP`. */
const SPREADS = 0.82;
const GLOWS = 0.2;
/** Lava this deep and this hot burns what grows where it lies. */
const BURNS = { deep: 0.1, hot: 0.3 };

/**
 * What the GPU tells the CPU of: a cell of glass set where lava met water, a column lava burned,
 * and a cell of rock lava cooled into, a new cell over the ground or the ground's top turned.
 */
export const Event = { glass: 0, burn: 1, cool: 2 } as const;
/**
 * The events the GPU holds for the CPU at once: a column with more to tell than the CPU has room
 * for waits a step, so none is lost.
 */
const RING = 4096;
/** What `reserve` returns where the ring has no room. */
const NO_ROOM = 0xffffffff;
/** The times a column tries for room in the ring in one step before it waits. */
const TRIES = 16;
/** The side of the tiles lava's pools are counted in, in columns. */
const TILE = 16;
/** The side of the square of columns about the player read back every frame, in columns. */
const PROBED = 8;
/** The side of the square of columns about the player whose other spaces' water is read back too, and how many of each column's wet ones. */
const SHELVED = 3;
const SHELVES = 4;
/** Seconds a pour waits for a tile it reaches to be stepped before it is dropped. */
const WAITS = 30;
/** Pours running at once. */
const POURS = 16;

const LAKED = 1;
const HEATED = 2;
const BURNT = 4;
/** A slot that holds a column, not the empty one it starts with. */
const OWNED = 8;
/** A column come into the window whose other spaces have not yet taken its tile's records' water. */
const ARRIVED = 16;
/**
 * The side of the square of world columns whose lava is kept when they leave the window and given
 * back when they return, a column's place being its world column wrapped to it. Water goes back to
 * the tiles.
 */
const KEPT = 512;
/** A column's lava as it left the window. */
const Kept = d.struct({ owner: d.vec2i, lava: d.f32, melt: d.f32, kept: d.u32 });
/** The window's tiles a side, and a tile's columns. */
const TILES = VOLUME / SIDE;
const COLUMNS = SIDE * SIDE;
/** A tile that holds no water of its own. */
const SHUT = 0xffffffff;
/**
 * The tiles of the window as it stood when it last took its columns, and as it stands now, by
 * their least tile: the slot of each one's water in the pools, the old window's first, or `SHUT`.
 */
const Tiles = d.struct({
  before: d.vec2i,
  after: d.vec2i,
  slots: d.arrayOf(d.vec4u, (2 * TILES * TILES) / 4),
  /** The awake index each tile of this window had as it came in, or `SHUT`. */
  awake: d.arrayOf(d.vec4u, (TILES * TILES) / 4),
  /** The awake index each tile of the old window that left it woke to, for its columns' flows, or `SHUT`. */
  leaving: d.arrayOf(d.vec4u, (TILES * TILES) / 4),
});
/** Tiles of the window whose water moved or that took a slot, to write into their slots: each one's least column over 16 and its slot. */
const Stored = d.arrayOf(d.vec4i, TILES * TILES);
/**
 * What lies past an awake tile's side, or past the window's edge, besides another awake tile by
 * its index: the window, a tile no one touched, which holds the generator's water and gives the
 * sea's, or a touched tile asleep, a wall. A tile woken and waiting for its bed holds the flows
 * across its faces as they stand, and no water crosses them until it steps.
 */
const WAITING = 0xfffffffc;
const WINDOW = 0xfffffffd;
const UNTOUCHED = 0xfffffffe;
const ASLEEP = SHUT;
/**
 * An awake tile: where it is, its water's slot in the pools, or `SHUT` where the index is free,
 * whether its flows need clearing, what lies past its sides, and the slot of the water past each
 * side that is not awake, or `SHUT` where that water is the generator's.
 */
const Awake = d.struct({ tile: d.vec2i, slot: d.u32, fresh: d.u32, sides: d.vec4u, slots: d.vec4u, edited: d.u32 });
/** Of `Awake.edited`: a bit for each side whose tile's land was edited, then one for the tile's own. */
const EDITED = 16;
const Far = d.struct({ tiles: d.arrayOf(Awake, AWAKE) });
/**
 * Storage buffers the far kernels bind at once: past a uniform's 64 KiB, as at the farthest Water
 * step, the awake tiles' entries go into storage too, one past the 8 a stage every GPU allows.
 */
export const STORAGE_BUFFERS = d.sizeOf(Far) <= 65536 ? 8 : 9;
/** The window's tiles with one more each way, by their place from its least tile less one. */
const AROUND = TILES + 2;
/** What lies past each tile about the window, as `Awake.sides` gives it, and its water's slot where it has one. */
const Ring = d.struct({
  codes: d.arrayOf(d.vec3u, AROUND * AROUND),
  /** A bit for each tile of the window whose land was edited. */
  edited: d.vec2u,
});
/** Words of the window's ring of activity bits, a bit a tile about it. */
const RINGED = Math.ceil((AROUND * AROUND) / 32);
/**
 * Words of activity, kept by the steps until a packet copies them out: two for each awake tile,
 * the depth its columns moved, summed step by step in millionths of a cell, and its marks, then
 * the window's ring.
 */
const ACTIVITY = AWAKE * 2 + RINGED + 4;
/** Where the window's tiles' bits begin in the activity: those whose water is not at rest, then those that hold water. */
const WINDOWED = AWAKE * 2 + RINGED;
const MILLIONTHS = 1e6;
/** Marks: a bit for each side whose closed face has a head past it, then that water crosses a face fast. */
const FLOWING = 16;
/** A mark of a tile whose water is not at rest, as the generator left it. */
const DIFFERS = 32;
/**
 * A wet side standing this much over the other side's surface, or its bed, across a closed face
 * asks for the tile past it.
 */
const WAKE_HEAD = 0.05;
/** A face whose flux passes this, in cells a second, keeps its tile awake. */
const FLUX = 0.05;
/** An awake tile's words are laid again once its depths moved this much since they last were; one that moved less keeps quiet. */
const LAYS_AT = 0.02;
/** Quiet packets in a row that put an awake tile to sleep, and the seconds between packets. */
const SLEEPS = 10;
const PACKET = 0.1;

/** A column of the window: whose it is, the fluids it holds and their flows to its four sides. */
const Cell = d.struct({
  owner: d.vec2i,
  water: d.f32,
  lava: d.f32,
  /** Flows out towards +x, -x, +z and -z, in cells a second. */
  waterOut: d.vec4f,
  lavaOut: d.vec4f,
  /** Lava set to rock short of a whole cell, and the cells of rock told of but not yet in the ground. */
  rock: d.f32,
  built: d.f32,
  /** The ground the column stood on at the last step. */
  seen: d.f32,
  flags: d.u32,
  /** The glow of lava around the column. */
  heat: d.f32,
  /** The column's other spaces, as `shelvesOf` reads them: the first's index, then how many. */
  shelves: d.u32,
  /**
   * How fast its surface runs, in cells a second along x and z: what it sends across its sides
   * over its depth, less what leaves over an open side, which its fall carries.
   */
  drift: d.vec2f,
  /**
   * The top of the column's fluids as the last flows were set, for its neighbours to know how far
   * their water falls from it, and how hard water falling into the column churns it.
   */
  top: d.f32,
  churn: d.f32,
  /** The glow the column takes on at the next step, spread from its neighbours'. */
  glow: d.f32,
  /** The lava's heat, from 1 as it wells to `SOLID`, and the same as the last flows were set, for the neighbours its lava runs to. */
  melt: d.f32,
  melted: d.f32,
  /** What is left of the heat of rock the lava set into here, from 1 as it sets. */
  embers: d.f32,
  /** The bottom of the stretch over the ground, `SKY` under none, and the share of the water flowing in that the column takes this step. */
  ceiling: d.f32,
  scale: d.f32,
  /** The flows out as they crossed at the last step, once what lay past each side took them. */
  kept: d.vec4f,
  /** The water and lava before the last step, which the drawings blend towards the column's own. */
  before: d.vec2f,
});
/**
 * A space of a column other than the ground's, the open cells between two stretches of rock or
 * over the highest: its water and flows as a column's, between its floor and its ceiling.
 */
const Space = d.struct({
  out: d.vec4f,
  kept: d.vec4f,
  floor: d.f32,
  ceiling: d.f32,
  water: d.f32,
  top: d.f32,
  scale: d.f32,
  /** The slot of the column it lies in. */
  slot: d.u32,
});
/** The spaces the window holds at once, twice over: those of the last laying and those of the next. */
const SPACES = 65536;
/** The window's columns and their spaces, where the half the last listing filled begins first. */
const Cells = d.struct({ base: d.u32, columns: d.arrayOf(Cell, VOLUME * VOLUME), spaces: d.arrayOf(Space, 2 * SPACES) });
/**
 * One quad for each space the last listing filled; then the spaces the next one asks for, those
 * it has listed so far and where its half begins.
 */
const ShelfDraw = d.struct({
  vertexCount: d.u32,
  instanceCount: d.atomic(d.u32),
  firstVertex: d.u32,
  firstInstance: d.u32,
  wanted: d.atomic(d.u32),
  listed: d.atomic(d.u32),
  toward: d.u32,
});
/** The events told so far, the times a column waited for room, and the ring the events go round. */
const Events = d.struct({ written: d.atomic(d.u32), waited: d.atomic(d.u32), items: d.arrayOf(d.vec4i, RING) });
/**
 * Water or lava poured on the columns within `reach` of a column, in cells a second each; lava
 * only on hot rock when `hot`. The water goes into the space of each column at height `y`, or
 * the one over a floor `y` lies less than a cell under. Water with a `top` over 0 tops the ground's
 * space up to that surface and no higher.
 */
const Pour = d.struct({ at: d.vec2i, reach: d.f32, water: d.f32, lava: d.f32, hot: d.u32, y: d.f32, top: d.f32 });
const Pours = d.struct({ count: d.u32, items: d.arrayOf(Pour, POURS) });

/** The columns at the window's edge over which its water's drift fades to the far water's none. */
const EDGE_RUNS = 8;

/** Which component of a side's flows is the side's, by its index in `SIDES`. */
const sideOf = (side: number) => {
  'use gpu';
  return d.vec4b(side === 0, side === 1, side === 2, side === 3);
};
/** The flow along a side of `flows`, by the side's index in `SIDES`. */
const along = (flows: d.v4f, side: number) => {
  'use gpu';
  return flows[side];
};

/**
 * How much of a flux from a space between `floor` and `ceiling` with its water's top at `top`
 * goes into a space of the column past the face: the height of the opening between the two its
 * water stands in, times how far it stands over the other's top; -1 where the two do not meet
 * or the other is full, which takes no share.
 */
const weightOf = (floor: number, ceiling: number, top: number, gap: d.v3f) => {
  'use gpu';
  const low = std.max(floor, gap.x);
  const high = std.min(ceiling, gap.y);
  if (low >= high || gap.z >= gap.y) return d.f32(-1);
  return std.max(std.min(high, top) - low, 0) * std.max(top - gap.z, 0);
};
function spaceFlows<Column>(
  countOf: (column: Column) => number,
  gapOf: (column: Column, at: number, k: number, now: boolean) => d.v3f,
  outOf: (column: Column, at: number, k: number) => d.v4f,
  scaleOf: (column: Column, at: number, k: number) => number,
) {
  /**
   * The share of a space's flux across a face, the space `gap`, that goes into space `to` of the
   * column past it. If no space stands under its water, the lowest one it meets takes all of it.
   */
  const shareOf = (gap: d.v3f, column: Column, at: number, count: number, to: number) => {
    'use gpu';
    let total = d.f32(0);
    let mine = d.f32(0);
    let lowest = d.i32(-1);
    let floor = d.f32(1e9);
    for (let k = d.i32(0); k <= d.i32(count); k++) {
      const other = gapOf(column, at, d.u32(k), false);
      const weight = weightOf(gap.x, gap.y, gap.z, other);
      if (weight < 0) continue;
      // The ground's space stands over the others where they lie under an overhang
      if (other.x < floor) {
        lowest = k;
        floor = other.x;
      }
      total += weight;
      if (k === d.i32(to)) mine = weight;
    }
    if (total > 0) return mine / total;
    return std.select(d.f32(0), d.f32(1), lowest === d.i32(to));
  };
  /** What space k sends across a side after the spaces past it accept their shares. */
  const sentOf = (column: Column, at: number, k: number, side: number, there: Column, beside: number) => {
    'use gpu';
    const gap = gapOf(column, at, k, false);
    const out = along(outOf(column, at, k), side);
    const count = countOf(there);
    let sent = d.f32(0);
    for (let j = d.u32(0); j <= count; j++) {
      const share = shareOf(gap, there, beside, count, j);
      if (share > 0) sent += out * share * scaleOf(there, beside, j);
    }
    return sent;
  };
  /**
   * How far a space between `floor` and `ceiling`, its water's top at `top`, stands over the
   * spaces it meets of the next column: most over any, and 1 where it meets one.
   */
  const fallOf = (floor: number, ceiling: number, top: number, column: Column, at: number) => {
    'use gpu';
    const count = countOf(column);
    let fall = d.f32(-1e9);
    let meets = d.f32(0);
    for (let k = d.u32(0); k <= count; k++) {
      const gap = gapOf(column, at, k, true);
      if (weightOf(floor, ceiling, top, gap) < 0) continue;
      meets = 1;
      fall = std.max(fall, top - gap.z);
    }
    return d.vec2f(fall, meets);
  };

  /**
   * The space of a column a pour at height `y` fills: -1 none, 0 the ground's, then its others,
   * by the space `y` lies in or the one whose floor it lies less than a cell under.
   */
  const pouredInto = (column: Column, at: number, y: number) => {
    'use gpu';
    const count = countOf(column);
    for (let k = d.u32(0); k <= count; k++) {
      const gap = gapOf(column, at, k, false);
      if (gap.x - 1 <= y && y < gap.y) return d.i32(k);
    }
    return d.i32(-1);
  };

  return { shareOf, sentOf, fallOf, pouredInto };
}

/**
 * The depth of water across a face between two spaces, each its floor, ceiling and top: from the
 * higher floor to the higher top, under the lower ceiling, a film's 1 up to `DEEPEST`.
 */
const deepOf = (here: d.v3f, there: d.v3f) => {
  'use gpu';
  return std.clamp(std.min(std.max(here.z, there.z), std.min(here.y, there.y)) - std.max(here.x, there.x), 1, DEEPEST);
};

const QUAD_CORNERS = [[0, 0], [0, 1], [1, 0], [1, 0], [0, 1], [1, 1]] as const;
const QUAD = tgpu.const(d.arrayOf(d.vec2i, 6), QUAD_CORNERS.map(([x, z]) => d.vec2i(x, z)));
export const boxCorners = tgpu.const(d.arrayOf(d.vec2f, 6), QUAD_CORNERS.map(([x, z]) => d.vec2f(x, z)));
const NOWHERE = d.vec4f(0, 0, 2, 1);

/** A corner of the water's surface, from the eye, with its normal and what the water does there. */
/**
 * The land's depth, which the water drawn into the waterline stands in front of in a pass whose
 * depth is the water's own, so the nearest water holds each pixel; the land's colour, whose alpha
 * says what level it was drawn from; and the nearest depth its fades laid, which says it with the
 * depth where no level's land drew the pixel.
 */
export const beds = bindings.layout({ depth: { texture: d.textureDepth2d() }, land: { texture: d.texture2d(d.f32) }, nearest: { texture: d.textureDepth2d() } });
export const Wave = d.struct({
  position: d.vec4f,
  near: d.vec3f,
  normal: d.vec3f,
  /** How deep the water is, and how it runs and churns. */
  deep: d.f32,
  drift: d.vec2f,
  churn: d.f32,
});
/** A corner of the lava's surface, from the eye, and the lava's heat there. */
const Flow = d.struct({ position: d.vec4f, world: d.vec3f, near: d.vec3f, melt: d.f32 });
const Seen = d.struct({ color: d.vec4f });
/** Water's colour deep and shallow, and its foam's. */
export const DEEP = d.vec3f(0.003, 0.03, 0.055);
export const SHALLOW = d.vec3f(0.02, 0.17, 0.16);
export const FROTH = d.vec3f(0.75, 0.8, 0.78);
/** No water: the distance a pixel of the waterline holds where none was drawn, as bits. */
const DRY = 0x7f7fffff;
/**
 * The water's surface over the window as the sea reads it, a pixel at a time: its distance from
 * the eye along the pixel's ray, its normal's x and z, its depth and churn, and its drift, packed
 * into bits.
 */
export const waterline = passes.output(d.vec4u, {
  clear: d.vec4u(DRY, 0, 0, 0),
  write: (line: d.Infer<typeof Line>) => {
    'use gpu';
    return d.vec4u(line.bits);
  },
});
const Line = d.struct({ bits: d.vec4u });
/** A pixel of the water's surface as the waterline holds it. */
export const lineOf = (wave: d.Infer<typeof Wave>) => {
  'use gpu';
  const normal = std.normalize(wave.normal);
  return Line({
    bits: d.vec4u(
      std.bitcastF32toU32(std.length(wave.near)),
      std.pack2x16float(normal.xz),
      std.pack2x16float(d.vec2f(wave.deep, wave.churn)),
      std.pack2x16float(wave.drift),
    ),
  });
};
const Around = d.struct({ top: d.f32, deep: d.f32, churn: d.f32, drift: d.vec2f, melt: d.f32, wet: d.f32 });
const Unpacked = d.struct({ distance: d.f32, normal: d.vec3f, deep: d.f32, drift: d.vec2f, churn: d.f32 });
/** Unpacks a pixel of the waterline: its distance, normal, depth, drift and churn. */
export const waveOf = (bits: d.v4u) => {
  'use gpu';
  const xz = std.unpack2x16float(bits.y);
  const held = std.unpack2x16float(bits.z);
  return Unpacked({
    distance: std.bitcastU32toF32(bits.x),
    normal: d.vec3f(xz.x, std.sqrt(std.max(1 - std.dot(xz, xz), 0)), xz.y),
    deep: held.x,
    drift: std.unpack2x16float(bits.w),
    churn: held.y,
  });
};
/**
 * Lava's crust, hot and nearly set, its glow where the crust breaks, deep red at a crack's edge
 * and orange in a hot one's middle, and how fast the crust drifts.
 */
const CRUST = d.vec3f(0.008, 0.0065, 0.006);
const COLD = d.vec3f(0.035, 0.033, 0.032);
const GLOW = d.vec3f(1.1, 0.1, 0.008);
const BLAZE = d.vec3f(3, 1.05, 0.12);
const DRIFT = 0.07;
/** The side of the square of plates whose middles lava's crust draws, repeating past it. */
const PLATES = 128;
/** The light lava casts on what stands by it, at full glow. */
const WARMTH = d.vec3f(2.2, 0.75, 0.15);

/** What a pour pours, where and for how long, as `pour` reads it. */
interface PourOptions {
  seconds: number;
  reach?: number;
  water?: number;
  lava?: number;
  hot?: boolean;
  y?: number;
  top?: number;
  dropped?: () => unknown;
  ended?: () => unknown;
}

/** A pour the CPU keeps running for a while. */
interface Running {
  at: [number, number];
  reach: number;
  water: number;
  lava: number;
  hot: boolean;
  top: number;
  left: number;
  /** Seconds it has been held back for, since it last ran. */
  held: number;
  y: number;
  dropped?: () => unknown;
  ended?: () => unknown;
}

/**
 * The seconds of water a step runs, its share of a `STEP`, and how far the frame lies past the
 * last step towards the next, which the drawings blend the last two steps' depths by.
 */
const Pace = d.struct({ step: d.f32, share: d.f32, alpha: d.f32 });

/**
 * A column keeps its slot as the window moves, by wrapping its world coordinates to the window.
 * Water and flows cross the window edge into awake tiles; lava is cached until its column returns.
 */
export function create(root: TgpuRoot, terrain: Terrain, time: TgpuUniform<d.F32>) {
  /**
   * How many steps the water takes in each 60th of a second, and the clock that runs them, which
   * gives a slow frame as many seconds of steps as 60 a second would.
   */
  let steps: number = WATER;
  let sim = clock.fixedStep({ step: STEP / steps, maxSteps: 3 * steps });
  const pace = { step: sim.step, share: 1 / steps, alpha: 0 };
  const paced = root.createUniform(Pace, pace);
  /** What lasts a step of what lasts a `STEP` at a share `keeps`. */
  const lasting = (keeps: number) => {
    'use gpu';
    return std.pow(keeps, paced.$.share);
  };
  /** The flows of a column's ground space from the last step's, the falls across its sides and their depths. */
  const pulled = (kept: d.v4f, falls: d.v4f, deep: d.v4f, open: d.v4f) => {
    'use gpu';
    const keeps = std.pow(d.vec4f(keepsOf(deep.x), keepsOf(deep.y), keepsOf(deep.z), keepsOf(deep.w)), d.vec4f(paced.$.share));
    return (kept * keeps + falls * deep * (paced.$.step * PULL)) * open;
  };
  const limitedFlow = (out: d.v4f, water: number) => {
    'use gpu';
    return out * std.min(1, water / std.max(std.dot(out, d.vec4f(paced.$.step)), 1e-6));
  };
  /**
   * The water a pour adds to a column in a step: its rate, or with a `top`, toward the top and no
   * further, filling up to it, or with a negative rate drawing down to it.
   */
  const pouredStep = (rate: number, top: number, ground: number, water: number) => {
    'use gpu';
    const step = paced.$.step * rate;
    return std.select(step, std.clamp(std.max(top - ground, 0) - water, std.min(step, 0), std.max(step, 0)), top > 0);
  };
  const cells = root.createBuffer(Cells).$usage('storage');
  const shelfDraws = root.createBuffer(ShelfDraw).$usage('storage', 'indirect');
  shelfDraws.write({ vertexCount: 6, instanceCount: 0, firstVertex: 0, firstInstance: 0, wanted: 0, listed: 0, toward: 0 });
  const shelfCount = shelfDraws.as('mutable');
  let raised = -1;
  const events = root.createBuffer(Events).$usage('storage');
  /** How many events the CPU has heard of: the ring holds `RING` past them. */
  const heard = root.createUniform(d.u32);
  const pours = root.createBuffer(Pours).$usage('storage');
  // Water, lava, heat and churn by slot, followed by the shelf overflow flag in z.
  const depths = root.createBuffer(d.arrayOf(d.vec4f, VOLUME * VOLUME + 1)).$usage('storage');
  const keeps = root.createBuffer(d.arrayOf(Kept, KEPT * KEPT)).$usage('storage');
  const keep = keeps.as('mutable');
  const cell = cells.as('mutable');
  const held = cells.as('readonly');
  const told = events.as('mutable');
  const poured = pours.as('readonly');
  const depth = depths.as('mutable');
  /**
   * The columns about a column, its corner first, read back every frame, so the CPU knows where
   * the player swims without waiting for the window's: the corner, then each column's water, lava,
   * heat and the ground its water lies on, then two columns' drift to each vector, then for the
   * columns nearest it the floor and the top of the water of its other spaces that hold some, two to
   * each vector.
   */
  const probeAt = root.createUniform(d.vec2i);
  const probes = root.createBuffer(d.arrayOf(d.vec4f, (PROBED * PROBED * 3) / 2 + 1 + (SHELVED * SHELVED * SHELVES) / 2)).$usage('storage');
  const probed = probes.as('mutable');
  const grounds = terrain.grounds.as('readonly');
  const map = terrain.maps.as('readonly');
  const stills = terrain.stills.as('readonly');
  const pool = terrain.pools.as('mutable');
  const tiled = root.createUniform(Tiles);
  const storing = root.createUniform(Stored);
  /**
   * Each awake tile's flows, as the window's columns keep theirs, 16 × 16 a tile by its index;
   * then each column's top as its flows were set, the share of what comes in that it takes and
   * how far its water rose at the last step;
   * then the flows that moved water at the last step, which the next step's flows build on.
   */
  const farFlows = root.createBuffer(d.arrayOf(d.vec4f, 3 * AWAKE * COLUMNS)).$usage('storage');
  const SET = AWAKE * COLUMNS;
  const MOVED = 2 * AWAKE * COLUMNS;
  const { records } = terrain;
  const flowed = farFlows.as('mutable');
  /**
   * What the steps of a frame did, for the CPU to keep the awake tiles: each awake tile's largest
   * change of a depth in a step, as bits, and which of its sides water came moving up to; then a
   * bit for each tile about the window water came moving up to; then the window's tiles' bits.
   */
  const activities = root.createBuffer(d.arrayOf(d.atomic(d.u32), ACTIVITY)).$usage('storage');
  const activity = activities.as('mutable');
  /** The activity as a packet copied it out, for the CPU to read back. */
  const packets = root.createBuffer(d.arrayOf(d.u32, ACTIVITY));
  const far = STORAGE_BUFFERS > 8 ? root.createReadonly(Far) : root.createUniform(Far);
  const ringed = root.createUniform(Ring);
  /** Whether each tile about the window is wholly the generator's sea, by its place in the ring. */
  const ringSeas = root.createBuffer(d.arrayOf(d.u32, AROUND * AROUND)).$usage('storage');
  const ringSea = ringSeas.as('mutable');
  const bed = terrain.beds.as('readonly');
  const rim = terrain.rims.as('readonly');
  const seaSides = terrain.seas.as('readonly');
  /** Of a tile's columns in a step: the most a depth moved, as bits, and the marks they set. */
  const stirring = tgpu.workgroupVar(d.atomic(d.u32));
  const marking = tgpu.workgroupVar(d.atomic(d.u32));
  const { where } = terrain;
  /**
   * Each slot's glow and the height of its lava's top, texel for slot, for what lava lights to
   * read without binding the sim's buffers: wrapping, a texel's neighbours are its column's.
   */
  const warmth = root.createTexture({ size: [VOLUME, VOLUME], format: 'rgba16float' }).$usage('storage', 'sampled');
  const warming = warmth.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const warmed = warmth.createView(d.texture2d(d.f32));
  const wrapping = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  /** Where in its square each plate of lava's crust has its middle, scattered once. */
  const random = sequence(0x1a7a);
  const middles = root
    .createBuffer(d.arrayOf(d.vec2f, PLATES * PLATES), Array.from({ length: PLATES * PLATES }, () => d.vec2f(random(), random())))
    .$usage('storage');
  const middle = middles.as('readonly');

  /**
   * How far a point of lava's crust lies from the seam between its plate and the next: plates a
   * cell or two across about middles scattered one to a square, and the distance from the nearest
   * middle to the second nearest's.
   */
  const seamAt = (p: d.v2f) => {
    'use gpu';
    const square = d.vec2i(std.floor(p));
    let nearest = d.f32(9);
    let second = d.f32(9);
    for (let n = 0; n < 9; n++) {
      const cell = square + d.vec2i(n % 3 - 1, std.intdiv(n, 3) - 1);
      const wrapped = ((cell % PLATES) + PLATES) % PLATES;
      const away = std.distance(p, d.vec2f(cell) + middle.$[wrapped.y * PLATES + wrapped.x]);
      second = std.min(second, std.max(nearest, away));
      nearest = std.min(nearest, away);
    }
    return second - nearest;
  };

  /** The window's corner: the volume's, in world columns. */
  const cornerOf = () => {
    'use gpu';
    return where.$.levels[0].xy + MARGIN;
  };
  /** The slot that holds a world column. */
  const slotOf = (column: d.v2i) => {
    'use gpu';
    const wrapped = ((column % VOLUME) + VOLUME) % VOLUME;
    return d.u32(wrapped.y * VOLUME + wrapped.x);
  };
  const within = (local: d.v2i) => {
    'use gpu';
    return local.x >= 0 && local.y >= 0 && local.x < VOLUME && local.y < VOLUME;
  };
  /** The place a world column's fluids are kept in while it is out of the window. */
  const keptOf = (column: d.v2i) => {
    'use gpu';
    const wrapped = ((column % KEPT) + KEPT) % KEPT;
    return d.u32(wrapped.y * KEPT + wrapped.x);
  };
  /** A cell of level 0's map by a column's place in the window, which the map holds 64 columns past. */
  const mapped = (local: d.v2i) => {
    'use gpu';
    return d.u32((local.y + MARGIN) * SPAN + local.x + MARGIN);
  };
  /** The slot of the water of a world column's tile, in the window by its least tile `corner`, `half` 0 for the old window and 1 for this one. */
  const poolOf = (column: d.v2i, corner: d.v2i, half: number) => {
    'use gpu';
    const tile = std.bitShiftRight(column, d.vec2u(SIDE_SHIFT)) - corner;
    if (std.any(std.lt(tile, d.vec2i())) || std.any(std.ge(tile, d.vec2i(TILES)))) return d.u32(SHUT);
    const n = d.u32(half * TILES * TILES + tile.y * TILES + tile.x);
    return tiled.$.slots[n >>> 2][n & 3];
  };
  /** A world column's place in its tile's slot. */
  const inTile = (column: d.v2i) => {
    'use gpu';
    return d.u32((column.y & (SIDE - 1)) * SIDE + (column.x & (SIDE - 1)));
  };
  /** The ground of a column by its place in the window. */
  const groundAt = (local: d.v2i) => {
    'use gpu';
    return d.f32(grounds.$[local.y * VOLUME + local.x]);
  };
  /** The place about the window of the tile of a world column just past its edge. */
  const ringAt = (column: d.v2i) => {
    'use gpu';
    const tile = std.bitShiftRight(column, d.vec2u(SIDE_SHIFT)) - std.bitShiftRight(cornerOf(), d.vec2u(SIDE_SHIFT)) + 1;
    return d.u32(tile.y * AROUND + tile.x);
  };
  /** The column across side `side` of a column at `local` in its tile, as a place in its own tile. */
  const acrossOf = (local: d.v2i, side: number) => {
    'use gpu';
    return inTile(local + SIDES.$[side]);
  };

  /** The water at rest over a column of the window, as the generator left it: its still water over the land and lava. */
  const restAt = (local: d.v2i, ground: number, lava: number) => {
    'use gpu';
    const top = stills.$[mapped(local)];
    return std.select(d.f32(0), std.max(stillOf(top) - ground - lava, 0), top > 0);
  };

  /** Of a column's packed `shelves`: its first other space's index, and how many it has. */
  const firstOf = (shelves: number) => {
    'use gpu';
    return shelves & 0x1ffff;
  };
  const countOf = (shelves: number) => {
    'use gpu';
    return std.min(shelves >>> 17, STOREYS);
  };
  /**
   * Space `k` of the column at `slot`, whose ground is `ground`: 0 the ground's, then its others
   * from the lowest; its top as the last flows were set, or with `now` as it stands.
   */
  const gapOf = (slot: number, ground: number, k: number, now: boolean) => {
    'use gpu';
    if (k === 0) {
      const top = std.select(cell.$.columns[slot].top, ground + cell.$.columns[slot].lava + cell.$.columns[slot].water, now);
      return d.vec3f(ground, cell.$.columns[slot].ceiling, top);
    }
    const space = Space(cell.$.spaces[firstOf(cell.$.columns[slot].shelves) + d.u32(k) - 1]);
    return d.vec3f(space.floor, space.ceiling, std.select(space.top, space.floor + space.water, now));
  };
  /** The flows space `k` of the column at `slot` would send, and the share of what comes into it that it takes. */
  const outOf = (slot: number, _ground: number, k: number) => {
    'use gpu';
    if (k === 0) return d.vec4f(cell.$.columns[slot].waterOut);
    return d.vec4f(cell.$.spaces[firstOf(cell.$.columns[slot].shelves) + d.u32(k) - 1].out);
  };
  const scaleOf = (slot: number, _ground: number, k: number) => {
    'use gpu';
    if (k === 0) return cell.$.columns[slot].scale;
    return cell.$.spaces[firstOf(cell.$.columns[slot].shelves) + d.u32(k) - 1].scale;
  };
  /** How far the water and lava of the column at `slot` rose at the last step. */
  const roseOf = (slot: number) => {
    'use gpu';
    return cell.$.columns[slot].water + cell.$.columns[slot].lava - cell.$.columns[slot].before.x - cell.$.columns[slot].before.y;
  };
  const windowCount = (slot: number) => {
    'use gpu';
    return countOf(cell.$.columns[slot].shelves);
  };
  const { shareOf, sentOf, fallOf, pouredInto } = spaceFlows(windowCount, gapOf, outOf, scaleOf);
  /**
   * What comes into space `k` of the column at `slot`, on `ground`, across side `side` from the
   * spaces of the column past it at `there`, on `beside`, before it takes its share: as `x`, and
   * as `y` the flux times how far it falls from a floor over this space's water, which churns it.
   */
  const comingOf = (slot: number, ground: number, k: number, side: number, there: number, beside: number, scale: number) => {
    'use gpu';
    const own = windowCount(slot);
    const space = gapOf(slot, ground, k, true);
    const top = space.z;
    const count = windowCount(there);
    let coming = d.vec2f();
    for (let j = d.u32(0); j <= count; j++) {
      const gap = gapOf(there, beside, j, false);
      const share = shareOf(gap, slot, ground, own, k);
      if (share <= 0) continue;
      const inflow = along(outOf(there, beside, j), side ^ 1) * share * scale;
      // Deep water runs as fast as shallow under more of it: what churns is how fast it falls,
      // and only water leaving a floor over this surface falls
      const drop = std.select(d.f32(0), gap.z - top - CHURNS.drop, gap.x > top);
      coming += d.vec2f(inflow, (inflow / deepOf(gap, space)) * std.max(drop, 0));
    }
    return coming;
  };
  /**
   * The thread's column: the world column its slot holds while the window stands where it does,
   * then that column's place in the window.
   */
  const threadOf = (id: d.v3u) => {
    'use gpu';
    const corner = cornerOf();
    const local = (((d.vec2i(id.xy) - corner) % VOLUME) + VOLUME) % VOLUME;
    return d.vec4i(corner + local, local);
  };

  /**
   * Takes each slot whose column left the window for the one that came in: the column leaving
   * writes its water into its tile's slot in the pools, if it has one, and the column coming in
   * takes its tile's, or else the generator's still water over the land as it was.
   */
  const admit = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x === 0 && id.y === 0) depth.$[VOLUME * VOLUME] = d.vec4f();
      const thread = threadOf(id);
      const slot = id.y * VOLUME + id.x;
      const leaving = Cell(cell.$.columns[slot]);
      if (std.all(std.eq(leaving.owner, thread.xy))) return;
      // The column leaving keeps its lava, and the one coming in takes back what it kept, if it
      // was here before, else a crater's lake
      if ((leaving.flags & OWNED) !== 0) {
        keep.$[keptOf(leaving.owner)] = Kept({ owner: leaving.owner, lava: leaving.lava, melt: leaving.melt, kept: 1 });
        const out = poolOf(leaving.owner, tiled.$.before, 0);
        if (out !== SHUT) {
          const at = inTile(leaving.owner);
          pool.$.depths[out * COLUMNS + at] = leaving.water;
          // Its other spaces' water goes to the records its slot lists for it: each to the one its
          // floor lies in, or the lowest over it, or with none, to the ground's; a record on a
          // space's floor takes its flows, as the ground's go to the tile
          const block = records.blockOf(out);
          const entry = records.entryOf(block, at);
          const first = records.firstIn(block, entry);
          for (let n = d.u32(0); n < records.countIn(entry); n++) {
            records.setFlows(first + n * RECORD, 4, d.vec4f());
            records.setFlows(first + n * RECORD, 8, d.vec4f());
          }
          for (let k = d.u32(0); k < countOf(leaving.shelves); k++) {
            const space = Space(cell.$.spaces[firstOf(leaving.shelves) + k]);
            for (let n = d.u32(0); n < records.countIn(entry); n++) {
              if (records.floorOf(first + n * RECORD) !== space.floor) continue;
              records.setFlows(first + n * RECORD, 4, space.out);
              records.setFlows(first + n * RECORD, 8, space.kept);
            }
            if (space.water <= 0) continue;
            let to = d.i32(-1);
            let over = d.i32(-1);
            let lowest = d.f32(SKY);
            for (let n = d.u32(0); n < records.countIn(entry); n++) {
              const floor = records.floorOf(first + n * RECORD);
              if (floor <= space.floor && space.floor < records.ceilingOf(first + n * RECORD)) to = d.i32(n);
              else if (floor > space.floor && floor < lowest) {
                over = d.i32(n);
                lowest = floor;
              }
            }
            if (to < 0) to = over;
            if (to < 0) pool.$.depths[out * COLUMNS + at] += space.water;
            else {
              const record = first + d.u32(to) * RECORD;
              records.setValue(record, 1, records.valueOf(record, 1) + space.water);
            }
          }
        }
        // The tile it leaves for takes its flows with its depths
        const gone = std.bitShiftRight(leaving.owner, d.vec2u(SIDE_SHIFT)) - tiled.$.before;
        if (std.all(std.ge(gone, d.vec2i())) && std.all(std.lt(gone, d.vec2i(TILES)))) {
          const m = d.u32(gone.y * TILES + gone.x);
          const index = tiled.$.leaving[m >>> 2][m & 3];
          if (index !== SHUT) {
            flowed.$[index * COLUMNS + inTile(leaving.owner)] = d.vec4f(leaving.waterOut);
            flowed.$[MOVED + index * COLUMNS + inTile(leaving.owner)] = d.vec4f(leaving.kept);
          }
        }
      }
      const kept = Kept(keep.$[keptOf(thread.xy)]);
      const back = kept.kept === 1 && std.all(std.eq(kept.owner, thread.xy));
      const ground = groundAt(thread.zw);
      const off = volcanoNear(d.vec2f(thread.xy) + 0.5);
      let flags = d.u32(OWNED | ARRIVED);
      if (off < HOT) flags |= HEATED;
      if (off < LAKE.reach) flags |= LAKED;
      const lava = std.select(std.select(d.f32(0), LAKE.depth, off < LAKE.reach), kept.lava, back);
      // What the tile holds, or where it holds none of its own, the generator's still water at its
      // surface over the land; an awake tile's flows come with it
      const into = poolOf(thread.xy, tiled.$.after, 1);
      let water = restAt(thread.zw, ground, lava);
      if (into !== SHUT) water = pool.$.depths[into * COLUMNS + inTile(thread.xy)];
      const tile = std.bitShiftRight(thread.xy, d.vec2u(SIDE_SHIFT)) - tiled.$.after;
      const n = d.u32(tile.y * TILES + tile.x);
      const woke = tiled.$.awake[n >>> 2][n & 3];
      let waterOut = d.vec4f();
      let moved = d.vec4f();
      if (woke !== SHUT) {
        waterOut = d.vec4f(flowed.$[woke * COLUMNS + inTile(thread.xy)]);
        moved = d.vec4f(flowed.$[MOVED + woke * COLUMNS + inTile(thread.xy)]);
      }
      const melt = std.select(std.select(d.f32(0), 1, lava > 0), kept.melt, back);
      depth.$[slot] = d.vec4f(water, lava, melt, 0);
      cell.$.columns[slot] = Cell({
        owner: thread.xy,
        water,
        lava,
        waterOut,
        lavaOut: d.vec4f(),
        rock: 0,
        built: 0,
        seen: ground,
        flags,
        heat: 0,
        shelves: 0,
        drift: d.vec2f(),
        top: 0,
        churn: 0,
        glow: 0,
        melt,
        melted: 0,
        embers: 0,
        ceiling: SKY,
        scale: 1,
        kept: moved,
        before: d.vec2f(water, lava),
      });
    }),
  });

  /** Whether a cell of the volume, by its place in the window and its storey, is open to water: air or a tree's. */
  const openAt = (local: d.v2i, storey: number) => {
    'use gpu';
    const kind = terrain.voxelAt(d.vec3i(local.x, storey, local.y));
    return kind === Kind.air || woody(kind);
  };
  /** Whether a run of open cells from `start`, a storey or -1 from under the volume's floor, is the ground's space. */
  const isGround = (start: number, floor: number, ground: number) => {
    'use gpu';
    return std.select(d.f32(floor + start) === ground, ground <= d.f32(floor), start < 0);
  };

  /**
   * A column's spaces in the volume, by its place in the window, its ground and the volume's
   * floor: the ceiling of the ground's, `SKY` for none, and how many others it has, each a run of
   * open cells with rock under it in the volume.
   */
  const spacesIn = (local: d.v2i, ground: number, floor: number) => {
    'use gpu';
    let ceiling = d.f32(SKY);
    let count = d.u32(0);
    let start = d.i32(-1);
    let open = false;
    for (let y = d.i32(0); y <= STOREYS; y++) {
      const air = y < STOREYS && openAt(local, y);
      if (air && !open) {
        open = true;
        start = std.select(y, d.i32(-1), y === 0);
      }
      if (air || !open) continue;
      open = false;
      const top = std.select(d.f32(floor + y), d.f32(SKY), y === STOREYS);
      if (isGround(start, floor, ground)) ceiling = top;
      else if (start > 0) count++;
    }
    return d.vec2f(ceiling, d.f32(count));
  };

  /** Counts the spaces every column of the window asks for, before `remap` lists them, and picks the half they go to. */
  const want = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x === 0 && id.y === 0) shelfCount.$.toward = SPACES - cell.$.base;
      const thread = threadOf(id);
      std.atomicAdd(shelfCount.$.wanted, d.u32(spacesIn(thread.zw, groundAt(thread.zw), terrain.where.$.floor).y));
    }),
  });

  /**
   * Lists each column's spaces anew from the volume, after it filled or was edited: the ground's,
   * between `grounds` and the stretch over it, and the others from the lowest, into the half of the
   * spaces the last listing left alone. The water of each space as it was goes into the space its
   * floor lies in now, or where rock fills that, the lowest one over it; a space holding more than
   * it has room for passes the rest up to the next. Where the window asks for more spaces than a
   * half holds, nothing is listed: every column keeps its spaces and their water, and the CPU
   * hears of it to refuse edits until a listing fits.
   */
  const remap = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const wanted = std.atomicLoad(shelfCount.$.wanted);
      const fits = wanted <= SPACES;
      if (id.x === 0 && id.y === 0) {
        depth.$[VOLUME * VOLUME].z = std.select(d.f32(1), d.f32(0), fits);
        if (fits) {
          cell.$.base = shelfCount.$.toward;
          std.atomicStore(shelfCount.$.instanceCount, wanted);
        }
      }
      if (!fits) return;
      const thread = threadOf(id);
      const slot = id.y * VOLUME + id.x;
      const here = Cell(cell.$.columns[slot]);
      const ground = groundAt(thread.zw);
      const floor = terrain.where.$.floor;
      const listed = spacesIn(thread.zw, ground, floor);
      const ceiling = listed.x;
      const count = d.u32(listed.y);
      const first = shelfCount.$.toward + std.atomicAdd(shelfCount.$.listed, count);
      let start = d.i32(-1);
      let open = false;
      let k = d.u32(0);
      for (let y = d.i32(0); y <= STOREYS && k < count; y++) {
        const air = y < STOREYS && openAt(thread.zw, y);
        if (air && !open) {
          open = true;
          start = std.select(y, d.i32(-1), y === 0);
        }
        if (air || !open) continue;
        open = false;
        if (isGround(start, floor, ground) || start <= 0) continue;
        const bottom = d.f32(floor + start);
        cell.$.spaces[first + k] = Space({
          out: d.vec4f(),
          kept: d.vec4f(),
          floor: bottom,
          ceiling: std.select(d.f32(floor + y), d.f32(SKY), y === STOREYS),
          water: 0,
          top: bottom,
          scale: 1,
          slot,
        });
        k++;
      }
      // Each space as it was gives its water to the space its floor lies in now, or the lowest over
      // it; one that stands as it was keeps its flows. A column just come in takes its tile's
      // records' water the same way, those of the spaces the volume holds, and the flows of a
      // record on a space's floor
      let water = d.f32(0);
      const was = countOf(here.shelves);
      const arrived = (here.flags & ARRIVED) !== 0;
      let block = d.u32(0);
      if (arrived) {
        const pooled = poolOf(thread.xy, tiled.$.after, 1);
        if (pooled !== SHUT) block = records.blockOf(pooled);
      }
      const entry = records.entryOf(block, inTile(thread.xy));
      const kept = records.firstIn(block, entry);
      for (let j = d.u32(0); j <= was + records.countIn(entry); j++) {
        let from = d.vec2f(here.seen, here.water);
        if (j > was) {
          const record = kept + (j - was - 1) * RECORD;
          const bottom = records.floorOf(record);
          if (bottom < d.f32(floor) || bottom >= d.f32(floor + STOREYS)) continue;
          from = d.vec2f(bottom, records.valueOf(record, 1));
          records.setValue(record, 1, 0);
          for (let n = d.u32(0); n < count; n++) {
            if (cell.$.spaces[first + n].floor !== bottom) continue;
            cell.$.spaces[first + n].out = records.flowsOf(record, 4);
            cell.$.spaces[first + n].kept = records.flowsOf(record, 8);
          }
        } else if (j > 0) {
          const old = Space(cell.$.spaces[firstOf(here.shelves) + j - 1]);
          from = d.vec2f(old.floor, old.water);
          for (let n = d.u32(0); n < count; n++) {
            const now = cell.$.spaces[first + n];
            if (now.floor === old.floor && now.ceiling === old.ceiling) {
              cell.$.spaces[first + n].out = d.vec4f(old.out);
              cell.$.spaces[first + n].kept = d.vec4f(old.kept);
            }
          }
        }
        let into = d.i32(-1);
        let over = d.i32(-1);
        let lowest = d.f32(SKY);
        if (ground <= from.x && from.x < ceiling) into = 0;
        else if (ground > from.x) {
          over = 0;
          lowest = ground;
        }
        for (let n = d.u32(0); n < count; n++) {
          const now = cell.$.spaces[first + n];
          if (now.floor <= from.x && from.x < now.ceiling) into = d.i32(n) + 1;
          else if (now.floor > from.x && now.floor < lowest) {
            over = d.i32(n) + 1;
            lowest = now.floor;
          }
        }
        if (into < 0) into = std.max(over, 0);
        if (into === 0) water += from.y;
        else cell.$.spaces[first + d.u32(into) - 1].water += from.y;
      }
      // From the lowest space up, what one has no room for passes to the next; the highest keeps
      // all that reaches it, whatever its ceiling, so no water is ever pushed down
      let carry = d.f32(0);
      let grounded = false;
      for (let n = d.u32(0); n <= count; n++) {
        const shelf = n < count && cell.$.spaces[first + n].floor < ground;
        if (!grounded && !shelf) {
          grounded = true;
          const held = water + carry;
          carry = std.select(std.max(held - std.max(ceiling - ground - here.lava, 0), 0), d.f32(0), n === count);
          water = held - carry;
        }
        if (n === count) break;
        const space = Space(cell.$.spaces[first + n]);
        const held = space.water + carry;
        carry = std.select(std.max(held - (space.ceiling - space.floor), 0), d.f32(0), grounded && n + 1 === count);
        cell.$.spaces[first + n].water = held - carry;
        cell.$.spaces[first + n].top = space.floor + held - carry;
      }
      cell.$.columns[slot].water = water;
      cell.$.columns[slot].before = d.vec2f(water, here.lava);
      cell.$.columns[slot].ceiling = ceiling;
      cell.$.columns[slot].shelves = first | (count << 17);
      cell.$.columns[slot].flags = here.flags & ~d.u32(ARRIVED);
    }),
  });

  /**
   * Sets the share of the water flowing into each space at this step that it takes: all it has
   * room for under its ceiling, the same share of every flow into it.
   */
  const accept = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const thread = threadOf(id);
      const slot = id.y * VOLUME + id.x;
      const ground = groundAt(thread.zw);
      const count = countOf(cell.$.columns[slot].shelves);
      for (let k = d.u32(0); k <= count; k++) {
        let coming = d.f32(0);
        for (let side = 0; side < 4; side++) {
          const next = thread.zw + SIDES.$[side];
          if (!within(next)) continue;
          coming += comingOf(slot, ground, k, side, slotOf(thread.xy + SIDES.$[side]), groundAt(next), d.f32(1)).x;
        }
        const gap = gapOf(slot, ground, k, false);
        const scale = std.min(1, std.max(gap.y - gap.z, 0) / std.max(coming * paced.$.step, 1e-9));
        if (k === 0) cell.$.columns[slot].scale = scale;
        else cell.$.spaces[firstOf(cell.$.columns[slot].shelves) + k - 1].scale = scale;
      }
    }),
  });

  /**
   * Writes the water of tiles in the window into their slots, a workgroup to a tile, so what the
   * levels lay from a slot is what the window holds, and its water at rest beside it.
   */
  const store = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const tile = storing.$[wid.x];
      const column = tile.xy * SIDE + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const slot = slotOf(column);
      if (std.any(std.ne(cell.$.columns[slot].owner, column))) return;
      pool.$.depths[d.u32(tile.z) * COLUMNS + lid] = cell.$.columns[slot].water;
      const local = column - cornerOf();
      pool.$.depths[RESTS + d.u32(tile.z) * COLUMNS + lid] = restAt(local, groundAt(local), cell.$.columns[slot].lava);
    }),
  });

  /**
   * Marks each tile of the window whose water is not at rest, by more than a film, and each that
   * holds water, a workgroup to a tile.
   */
  const differ = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const local = d.vec2i(d.i32(wid.x % TILES), d.i32(std.intdiv(wid.x, TILES))) * SIDE + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const here = held.$.columns[slotOf(cornerOf() + local)];
      if (std.abs(here.water - restAt(local, groundAt(local), here.lava)) > WET) std.atomicOr(marking.$, 1);
      if (here.water > WET) std.atomicOr(marking.$, 2);
      // Water in the column's other spaces is never the generator's
      for (let k = d.u32(0); k < countOf(here.shelves); k++) if (held.$.spaces[firstOf(here.shelves) + k].water > WET) std.atomicOr(marking.$, 3);
      std.workgroupBarrier();
      if (lid !== 0) return;
      const marked = std.atomicLoad(marking.$);
      const bit = d.u32(1) << (wid.x & 31);
      if ((marked & 1) !== 0) std.atomicOr(activity.$[WINDOWED + (wid.x >>> 5)], bit);
      if ((marked & 2) !== 0) std.atomicOr(activity.$[WINDOWED + 2 + (wid.x >>> 5)], bit);
    }),
  });

  /** How fast all of a column's water moves, in cells a second along x and z, falls and all, as what carries a swimmer. */
  const currentOf = (slot: number) => {
    'use gpu';
    return (held.$.columns[slot].kept.xz - held.$.columns[slot].kept.yw) / std.max(held.$.columns[slot].water, FILM);
  };
  /** Copies the depths and grounds of the columns about the probed column for the CPU to read back. */
  const probe = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [PROBED, PROBED], in: { id: d.builtin.localInvocationId } })(({ id }) => {
      'use gpu';
      const corner = probeAt.$ - d.i32(PROBED / 2);
      if (id.x === 0 && id.y === 0) probed.$[0] = d.vec4f(d.vec2f(corner), 0, 0);
      const column = corner + d.vec2i(id.xy);
      const local = column - cornerOf();
      const at = 1 + id.y * PROBED + id.x;
      if (within(local)) probed.$[at] = d.vec4f(depth.$[slotOf(column)].xyz, groundAt(local));
      else probed.$[at] = d.vec4f(-1, 0, 0, 0);
      if (id.x < d.u32(PROBED / 2)) {
        const pair = corner + d.vec2i(d.i32(id.x * 2), d.i32(id.y));
        const first = std.select(d.vec2f(), currentOf(slotOf(pair)), within(pair - cornerOf()));
        const second = std.select(d.vec2f(), currentOf(slotOf(pair + d.vec2i(1, 0))), within(pair + d.vec2i(1, 0) - cornerOf()));
        probed.$[d.u32(1 + PROBED * PROBED) + id.y * d.u32(PROBED / 2) + id.x] = d.vec4f(first, second);
      }
      if (id.x < SHELVED && id.y < SHELVED) {
        const beside = probeAt.$ + d.vec2i(id.xy) - d.i32((SHELVED - 1) / 2);
        let low = d.vec4f();
        let high = d.vec4f();
        let n = d.u32(0);
        if (within(beside - cornerOf())) {
          const shelves = held.$.columns[slotOf(beside)].shelves;
          for (let k = d.u32(0); k < countOf(shelves) && n < SHELVES; k++) {
            const space = held.$.spaces[firstOf(shelves) + k];
            if (space.water <= WET) continue;
            const wet = d.vec2f(space.floor, space.floor + space.water);
            if (n === 0) low = d.vec4f(wet, low.zw);
            else if (n === 1) low = d.vec4f(low.xy, wet);
            else if (n === 2) high = d.vec4f(wet, high.zw);
            else high = d.vec4f(high.xy, wet);
            n++;
          }
        }
        const at = d.u32((PROBED * PROBED * 3) / 2 + 1) + (id.y * SHELVED + id.x) * d.u32(SHELVES / 2);
        probed.$[at] = d.vec4f(low);
        probed.$[at + 1] = d.vec4f(high);
      }
    }),
  });

  /** Sets each column's flows out from how far its surfaces stand over its neighbours'. */
  const flow = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const thread = threadOf(id);
      const slot = id.y * VOLUME + id.x;
      const here = Cell(cell.$.columns[slot]);
      const ground = groundAt(thread.zw);
      // Lava stiffens as it cools, flowing less and holding a steeper slope
      const runny = std.smoothstep(SOLID, 0.8, here.melt);
      const holds = std.mix(STIFF.holds, RUNNY.holds, runny);
      const pull = std.mix(STIFF.pull, RUNNY.pull, runny);
      const film = std.mix(STIFF.film, RUNNY.film, runny);
      let falls = d.vec4f();
      let slides = d.vec4f();
      let around = d.f32(0);
      // Past the window's edge an awake tile trades water with it as a column of the window would;
      // an untouched tile wholly the sea stands at its level, giving and taking water; anything
      // else holds still, a wall to the window's water and lava, which a head across it wakes
      let fed = d.vec4f();
      let open = d.vec4f();
      let waits = d.vec4f();
      let deep = d.vec4f(1);
      let parting = d.vec4f();
      let wakes = d.u32(0);
      const top = ground + here.lava + here.water;
      const rose = roseOf(slot);
      const mine = d.vec3f(ground + here.lava, here.ceiling, top);
      const own = std.bitShiftRight(thread.zw, d.vec2u(SIDE_SHIFT));
      const ownAt = d.u32(own.y * TILES + own.x);
      const offHere = ((ringed.$.edited[ownAt >>> 5] >>> (ownAt & 31)) & 1) !== 0 || std.abs(here.water - restAt(thread.zw, ground, here.lava)) > WET;
      for (let side = 0; side < 4; side++) {
        const next = thread.zw + SIDES.$[side];
        const mask = d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
        if (!within(next)) {
          const n = ringAt(thread.xy + SIDES.$[side]);
          const past = ringed.$.codes[n];
          const land = d.f32(heightOf(map.$[mapped(next)]));
          const at = inTile(thread.xy + SIDES.$[side]);
          if (past.x < AWAKE) {
            // Its ground's space, as the window's meet, so a roof over it holds as one over a column of the window does
            const floor = bed.$[past.x * COLUMNS + at];
            const gap = d.vec3f(floor, records.roofIn(farColumnOf(past.x, at).w), floor + pool.$.depths[past.y * COLUMNS + at]);
            if (weightOf(ground, here.ceiling, top, gap) >= 0) {
              falls += mask * (top - gap.z);
              open += mask;
              deep += mask * (deepOf(mine, gap) - 1);
            }
          } else if (past.x === WAITING) {
            waits += mask;
          } else if (past.x === UNTOUCHED && ringSea.$[n] !== 0) {
            fed += mask;
            open += mask;
            falls += mask * (top - std.max(LEVEL, land));
            deep += mask * (deepOf(mine, d.vec3f(land, here.ceiling, std.max(LEVEL, land))) - 1);
          } else {
            const still = stills.$[mapped(next)];
            let other = std.select(land, std.max(stillOf(still), land), still > 0);
            let offThere = past.z !== 0;
            if (past.y !== SHUT) {
              const there = pool.$.depths[past.y * COLUMNS + at];
              other = land + there;
              offThere = offThere || std.abs(there - pool.$.depths[RESTS + past.y * COLUMNS + at]) > WET;
            }
            if (offHere || offThere) {
              if ((here.water > WET && top > other + WAKE_HEAD) || (other > land + WET && other > top + WAKE_HEAD)) wakes |= d.u32(1) << d.u32(side);
            }
          }
          continue;
        }
        // A neighbour's members this phase does not write, while its own thread writes the rest
        const there = slotOf(thread.xy + SIDES.$[side]);
        const beside = groundAt(next);
        around += cell.$.columns[there].heat;
        const slide = ground + here.lava - (beside + cell.$.columns[there].lava);
        slides += mask * ((std.abs(slide) - holds) * std.sign(slide));
        // The water stands against the spaces past the side it meets, most over the lowest top
        const meets = fallOf(ground, here.ceiling, top, there, beside);
        if (meets.y > 0) {
          falls += mask * meets.x;
          open += mask;
          const lies = beside + cell.$.columns[there].lava;
          deep += mask * (deepOf(mine, d.vec3f(lies, cell.$.columns[there].ceiling, lies + cell.$.columns[there].water)) - 1);
          parting += mask * (rose - roseOf(there));
        }
      }
      const flows = pulled(here.kept, falls + parting * (TAU / paced.$.step), deep, open);
      const waterOut = std.max(flows, d.vec4f());
      for (let side = 0; side < 4; side++) {
        const n = ringAt(thread.xy + SIDES.$[side]);
        if ((wakes & (d.u32(1) << d.u32(side))) !== 0) std.atomicOr(activity.$[AWAKE * 2 + (n >>> 5)], d.u32(1) << (n & 31));
      }
      const lavaOut = std.max(here.lavaOut * lasting(LAVA_KEEPS) + slides * (paced.$.step * PULL * pull), d.vec4f());
      // No column gives more than it holds, nor lava its film; the sea gives as much as is drawn
      cell.$.columns[slot].waterOut = limitedFlow(waterOut, here.water) + std.min(flows, d.vec4f()) * fed + here.waterOut * waits;
      cell.$.columns[slot].lavaOut = lavaOut * std.min(1, std.max(here.lava - film, 0) / std.max(std.dot(lavaOut, d.vec4f(paced.$.step)), 1e-6));
      cell.$.columns[slot].melted = here.melt;
      cell.$.columns[slot].top = top;
      // Lava glows where it lies, as hot as it is, and the glow spreads, fading a share with each
      // column it crosses
      const source = std.max(std.min(here.lava, 1) * here.melt, here.embers * EMBERS.glow);
      cell.$.columns[slot].glow = std.mix(here.heat, std.max(source, around * (SPREADS / 4)), 1 - lasting(1 - GLOWS));
      // The column's other spaces flow as the ground's does, to the spaces past each side they
      // meet; the window's edge walls them in
      const count = countOf(here.shelves);
      for (let k = d.u32(0); k < count; k++) {
        const index = firstOf(here.shelves) + k;
        const space = Space(cell.$.spaces[index]);
        const surface = space.floor + space.water;
        let rises = d.vec4f();
        let meets = d.vec4f();
        for (let side = 0; side < 4; side++) {
          const next = thread.zw + SIDES.$[side];
          if (!within(next)) continue;
          const mask = d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
          const fall = fallOf(space.floor, space.ceiling, surface, slotOf(thread.xy + SIDES.$[side]), groundAt(next));
          rises += mask * fall.x;
          meets += mask * fall.y;
        }
        const out = std.max((space.kept * lasting(KEEPS) + rises * (paced.$.step * PULL)) * meets, d.vec4f());
        cell.$.spaces[index].out = limitedFlow(out, space.water);
        cell.$.spaces[index].top = surface;
      }
    }),
  });

  /**
   * Takes `count` slots in a row of the ring the CPU reads, the first's number, or `NO_ROOM` where
   * they would reach an event the CPU has not heard of yet.
   */
  const reserve = (count: number) => {
    'use gpu';
    let first = std.atomicLoad(told.$.written);
    for (let tries = 0; tries < TRIES; tries++) {
      if (first + count - heard.$ > RING) break;
      const taken = std.atomicCompareExchangeWeak(told.$.written, first, first + count);
      if (taken.exchanged) return first;
      first = taken.old_value;
    }
    std.atomicAdd(told.$.waited, 1);
    return d.u32(NO_ROOM);
  };
  /** Tells the CPU, in slot `n` of the ring, of a cell of glass or rock, or a burned column. */
  const tell = (n: number, at: d.v3i, kind: number) => {
    'use gpu';
    told.$.items[n % RING] = d.vec4i(at, kind);
  };

  /**
   * Moves the fluids along the flows with the lava's heat, keeps the crater lakes full and molten,
   * adds the pours, cools lava and sets it to rock, to glass where it meets water, burns what hot
   * lava reaches.
   */
  const move = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const thread = threadOf(id);
      const slot = id.y * VOLUME + id.x;
      const here = Cell(cell.$.columns[slot]);
      const ground = groundAt(thread.zw);
      // What crosses each side as the spaces past it take it; past the window's edge, all of it
      let sent = d.vec4f(here.waterOut);
      // and the share of it that leaves over an open side, falling from the column's ground
      let leaves = d.vec4f();
      const own = d.vec2f(ground + here.lava, ground + here.lava + here.water);
      for (let side = 0; side < 4; side++) {
        const next = thread.zw + SIDES.$[side];
        if (!within(next)) continue;
        const there = slotOf(thread.xy + SIDES.$[side]);
        sent = std.select(sent, d.vec4f(sentOf(slot, ground, 0, side, there, groundAt(next))), sideOf(side));
        const beside = d.vec2f(groundAt(next), cell.$.columns[there].top);
        if (beside.y < own.y) leaves = std.select(leaves, d.vec4f(1 - edgeOf(own, beside).joined), sideOf(side));
      }
      let water = here.water - paced.$.step * std.dot(sent, d.vec4f(1));
      let lava = here.lava - paced.$.step * std.dot(here.lavaOut, d.vec4f(1));
      // The lava's heat, as heat times depth, goes with it
      let heat = lava * here.melt;
      let falling = d.f32(0);
      for (let side = 0; side < 4; side++) {
        if (!within(thread.zw + SIDES.$[side])) {
          const past = ringed.$.codes[ringAt(thread.xy + SIDES.$[side])];
          if (past.x < AWAKE) water += paced.$.step * along(flowed.$[past.x * COLUMNS + inTile(thread.xy + SIDES.$[side])], side ^ 1);
          // The flow held across a waiting tile's face stays here
          if (past.x === WAITING) water += paced.$.step * along(here.waterOut, side);
          continue;
        }
        // A neighbour's flow towards this column runs along the opposite side; flows and tops are
        // the members this phase does not write
        const there = slotOf(thread.xy + SIDES.$[side]);
        const inflow = comingOf(slot, ground, 0, side, there, groundAt(thread.zw + SIDES.$[side]), here.scale);
        water += paced.$.step * inflow.x;
        falling += inflow.y;
        const coming = paced.$.step * along(cell.$.columns[there].lavaOut, side ^ 1);
        lava += coming;
        heat += coming * cell.$.columns[there].melted;
      }
      // Lava poured or welling in a lake comes molten
      let welled = d.f32(0);
      for (let n = d.u32(0); n < poured.$.count; n++) {
        const pour = poured.$.items[n];
        const off = d.vec2f(thread.xy - pour.at);
        if (std.dot(off, off) > pour.reach * pour.reach) continue;
        if (pour.water !== 0 && pouredInto(slot, ground, pour.y) === 0) water += pouredStep(pour.water, pour.top, ground, water);
        if (pour.hot === 0 || (here.flags & HEATED) !== 0) welled += paced.$.step * pour.lava;
      }
      const laked = (here.flags & LAKED) !== 0;
      if (laked) welled += std.max(std.min(LAKE.depth - lava, paced.$.step * LAKE.rate), 0);
      lava += welled;
      heat += welled;
      if (water < WET) water -= paced.$.step * DRIES;
      water = std.max(water, 0);
      lava = std.max(lava, 0);
      // A lake stays molten; other lava cools, its thin edges faster
      let melt = std.saturate(heat / std.max(lava, 1e-6));
      if (laked) melt = 1;
      else melt = std.max(melt - paced.$.step * (COOLS.base + COOLS.thin / (lava + 0.1)), 0);

      let flags = here.flags;
      let rock = here.rock;
      let embers = std.max(here.embers - paced.$.step / EMBERS.seconds, 0);
      // The ground rose under the column by the rock it told of, or by a block set in it
      let built = std.max(here.built - std.max(ground - here.seen, 0), 0);
      if (lava > WET && water > WET) {
        const set = std.min(lava, paced.$.step * QUENCH);
        lava -= set;
        rock += set;
        water = std.max(water - set * BOILS, 0);
      }
      // A whole cell of rock sets to glass; lava cooled to set turns to rock, a cell for each whole
      // cell of it, a thin sheet the ground's top; hot lava burns the column. Each is told of, so
      // the column takes room for all it tells first, or waits a step for it
      const glass = rock >= 1;
      const cools = lava > WET && melt < SOLID;
      const cells = d.i32(lava + 0.5);
      const burns = !cools && lava > BURNS.deep && melt > BURNS.hot && (flags & BURNT) === 0;
      const tells = std.select(d.u32(0), d.u32(1), glass) + std.select(d.u32(0), std.select(d.u32(std.min(cells, 4)), d.u32(1), cells === 0), cools) + std.select(d.u32(0), d.u32(1), burns);
      let n = d.u32(0);
      if (tells > 0) n = reserve(tells);
      if (n !== NO_ROOM && glass) {
        tell(n, d.vec3i(thread.x, d.i32(ground + built), thread.y), Event.glass);
        n++;
        rock -= 1;
        built += 1;
      }
      if (n !== NO_ROOM && cools) {
        if (cells === 0) tell(n, d.vec3i(thread.x, d.i32(ground + built) - 1, thread.y), Event.cool);
        for (let up = d.i32(0); up < std.min(cells, 4); up++) tell(n + d.u32(up), d.vec3i(thread.x, d.i32(ground + built) + up, thread.y), Event.cool);
        built += d.f32(cells);
        lava = 0;
        melt = 0;
        embers = 1;
      }
      if (n !== NO_ROOM && burns) {
        tell(n, d.vec3i(thread.x, d.i32(ground), thread.y), Event.burn);
        flags |= BURNT;
      }
      cell.$.columns[slot].water = water;
      cell.$.columns[slot].lava = lava;
      cell.$.columns[slot].rock = rock;
      cell.$.columns[slot].built = built;
      cell.$.columns[slot].seen = ground;
      cell.$.columns[slot].flags = flags;
      cell.$.columns[slot].heat = here.glow;
      cell.$.columns[slot].melt = melt;
      cell.$.columns[slot].embers = embers;
      std.textureStore(warming.$, id.xy, d.vec4f(here.glow, ground + lava, 0, 1));
      const runs = sent * (d.vec4f(1) - leaves);
      cell.$.columns[slot].drift = (runs.xz - runs.yw) / std.max(water, FILM);
      cell.$.columns[slot].churn = std.mix(here.churn, falling, 1 - lasting(1 - CHURNS.follows));
      cell.$.columns[slot].kept = d.vec4f(sent);
      cell.$.columns[slot].before = d.vec2f(here.water, here.lava);
      depth.$[slot] = d.vec4f(water, lava, melt, here.churn);
      // The column's other spaces trade water as the ground's does, and take what is poured at their height
      const count = countOf(here.shelves);
      for (let k = d.u32(1); k <= count; k++) {
        const index = firstOf(here.shelves) + k - 1;
        const space = Space(cell.$.spaces[index]);
        let out = d.vec4f();
        let coming = d.f32(0);
        for (let side = 0; side < 4; side++) {
          const next = thread.zw + SIDES.$[side];
          if (!within(next)) continue;
          const there = slotOf(thread.xy + SIDES.$[side]);
          out = std.select(out, d.vec4f(sentOf(slot, ground, k, side, there, groundAt(next))), sideOf(side));
          coming += comingOf(slot, ground, k, side, there, groundAt(next), space.scale).x;
        }
        let held = space.water - paced.$.step * std.dot(out, d.vec4f(1)) + paced.$.step * coming;
        for (let n = d.u32(0); n < poured.$.count; n++) {
          const pour = poured.$.items[n];
          const off = d.vec2f(thread.xy - pour.at);
          if (std.dot(off, off) <= pour.reach * pour.reach && pour.water > 0 && pouredInto(slot, ground, pour.y) === d.i32(k)) held += paced.$.step * pour.water;
        }
        if (held < WET) held -= paced.$.step * DRIES;
        cell.$.spaces[index].water = std.max(held, 0);
        cell.$.spaces[index].kept = d.vec4f(out);
      }
    }),
  });

  /** Gives each awake tile that just woke with no flows of its own still ones, once, before the frame's steps. */
  const prime = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      if (far.$.tiles[wid.x].fresh === 0) return;
      flowed.$[wid.x * COLUMNS + lid] = d.vec4f();
      flowed.$[SET + wid.x * COLUMNS + lid] = d.vec4f();
      flowed.$[MOVED + wid.x * COLUMNS + lid] = d.vec4f();
    }),
  });

  /** Finds which tiles about the window are wholly the generator's sea, a workgroup to a tile. */
  const seaRing = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const tile = d.vec2i(d.i32(wid.x % AROUND), d.i32(std.intdiv(wid.x, AROUND))) - 1;
      const local = tile * SIDE + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const at = mapped(local);
      if (stills.$[at] !== SEA || heightOf(map.$[at]) >= SEA) std.atomicOr(marking.$, 1);
      std.workgroupBarrier();
      if (lid === 0) ringSea.$[wid.x] = std.select(d.u32(1), d.u32(0), std.atomicLoad(marking.$) !== 0);
    }),
  });

  /**
   * An awake tile's column, by the tile's index and the column's place in it: the index, its
   * slot, the slot's block of records and the column's entry there.
   */
  const farColumnOf = (index: number, at: number) => {
    'use gpu';
    const slot = far.$.tiles[index].slot;
    const block = records.blockOf(slot);
    return d.vec4u(index, slot, block, records.entryOf(block, at));
  };
  /**
   * Space `k` of an awake tile's column, as `gapOf` gives the window's: 0 its ground's, then its
   * records' from the lowest; its top as the flows were set, or with `now` as it stands.
   */
  const farGapOf = (column: d.v4u, at: number, k: number, now: boolean) => {
    'use gpu';
    if (k === 0) {
      const floor = bed.$[column.x * COLUMNS + at];
      const top = std.select(flowed.$[SET + column.x * COLUMNS + at].x, floor + pool.$.depths[column.y * COLUMNS + at], now);
      return d.vec3f(floor, records.roofIn(column.w), top);
    }
    const record = records.firstIn(column.z, column.w) + (k - 1) * RECORD;
    const floor = records.floorOf(record);
    return d.vec3f(floor, records.ceilingOf(record), std.select(records.valueOf(record, 2), floor + records.valueOf(record, 1), now));
  };
  /** The flows space `k` of an awake tile's column would send, and the share of what comes into it that it takes. */
  const farOutOf = (column: d.v4u, at: number, k: number) => {
    'use gpu';
    if (k === 0) return d.vec4f(flowed.$[column.x * COLUMNS + at]);
    return records.flowsOf(records.firstIn(column.z, column.w) + (k - 1) * RECORD, 4);
  };
  const farScaleOf = (column: d.v4u, at: number, k: number) => {
    'use gpu';
    if (k === 0) return flowed.$[SET + column.x * COLUMNS + at].y;
    return records.valueOf(records.firstIn(column.z, column.w) + (k - 1) * RECORD, 3);
  };
  const farCount = (column: d.v4u) => {
    'use gpu';
    return records.countIn(column.w);
  };
  const { shareOf: farShareOf, sentOf: farSentOf, fallOf: farFallOf, pouredInto: farPouredInto } = spaceFlows(farCount, farGapOf, farOutOf, farScaleOf);
  /** What comes into space `k` of an awake column across side `side` from the awake column past it, at the share `scale` it takes. */
  const farComingOf = (column: d.v4u, at: number, k: number, side: number, there: d.v4u, across: number, scale: number) => {
    'use gpu';
    const own = farCount(column);
    let coming = d.f32(0);
    for (let j = d.u32(0); j <= records.countIn(there.w); j++) {
      const share = farShareOf(farGapOf(there, across, j, false), column, at, own, k);
      if (share > 0) coming += along(farOutOf(there, across, j), side ^ 1) * share * scale;
    }
    return coming;
  };
  /**
   * Sets the flows of the awake tiles' columns as `flow` sets the window's, a workgroup to a tile:
   * across a side, another awake tile and the window trade water, an untouched tile wholly the sea
   * gives and takes it, and anything else is a wall, which a head across it from either side
   * wakes. A column's other spaces flow to the awake columns beside as the ground's does, walled
   * in elsewhere. Marks the sides with a head and a face crossed fast.
   */
  const farFlow = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const me = Awake(far.$.tiles[wid.x]);
      if (me.slot === SHUT) return;
      const local = d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const column = me.tile * SIDE + local;
      const own = farColumnOf(wid.x, lid);
      const water = pool.$.depths[me.slot * COLUMNS + lid];
      const floor = bed.$[wid.x * COLUMNS + lid];
      const top = floor + water;
      const mine = d.vec3f(floor, records.roofIn(own.w), top);
      const seas = seaSides.$[wid.x];
      // The generator's own disagreements are no head: one side or the other must be off its rest
      const offHere = (me.edited & EDITED) !== 0 || std.abs(water - pool.$.depths[RESTS + me.slot * COLUMNS + lid]) > WET;
      let falls = d.vec4f();
      let fed = d.vec4f();
      let open = d.vec4f();
      let waits = d.vec4f();
      let deep = d.vec4f(1);
      let parting = d.vec4f();
      const rose = flowed.$[SET + wid.x * COLUMNS + lid].z;
      let marks = d.u32(0);
      for (let side = 0; side < 4; side++) {
        const mask = d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
        const next = local + SIDES.$[side];
        const inside = next.x >= 0 && next.y >= 0 && next.x < SIDE && next.y < SIDE;
        const past = std.select(me.sides[side], wid.x, inside);
        const at = acrossOf(local, side);
        if (past < AWAKE) {
          const meets = farFallOf(floor, records.roofIn(own.w), top, farColumnOf(past, at), at);
          if (meets.y > 0) {
            falls += mask * meets.x;
            open += mask;
            deep += mask * (deepOf(mine, farGapOf(farColumnOf(past, at), at, d.u32(0), true)) - 1);
            parting += mask * (rose - flowed.$[SET + past * COLUMNS + at].z);
          }
        } else if (past === WINDOW) {
          const beside = column + SIDES.$[side];
          const there = held.$.columns[slotOf(beside)];
          const land = groundAt(beside - cornerOf());
          const gap = d.vec3f(land, there.ceiling, land + there.lava + there.water);
          if (weightOf(floor, records.roofIn(own.w), top, gap) >= 0) {
            falls += mask * (top - gap.z);
            open += mask;
            deep += mask * (deepOf(mine, d.vec3f(land + there.lava, gap.y, gap.z)) - 1);
          }
        } else if (past === WAITING) {
          waits += mask;
        } else {
          const edge = rim.$[wid.x * 4 * SIDE + d.u32(side) * SIDE + d.u32(std.select(local.x, local.y, side < 2))];
          if (past === UNTOUCHED && ((seas >>> d.u32(side)) & 1) !== 0) {
            fed += mask;
            open += mask;
            falls += mask * (top - std.max(LEVEL, edge.x));
            deep += mask * (deepOf(mine, d.vec3f(edge.x, mine.y, std.max(LEVEL, edge.x))) - 1);
          } else {
            let other = edge.y;
            let offThere = ((me.edited >>> d.u32(side)) & 1) !== 0;
            const slot = me.slots[side];
            if (slot !== SHUT) {
              const there = pool.$.depths[slot * COLUMNS + at];
              other = edge.x + there;
              offThere = offThere || std.abs(there - pool.$.depths[RESTS + slot * COLUMNS + at]) > WET;
            }
            if (offHere || offThere) {
              if ((water > WET && top > other + WAKE_HEAD) || (other > edge.x + WET && other > top + WAKE_HEAD)) marks |= d.u32(1) << d.u32(side);
            }
          }
        }
      }
      // As the window's, the flows build on what moved at the last step, not on what was offered
      const flows = pulled(flowed.$[MOVED + wid.x * COLUMNS + lid], falls + parting * (TAU / paced.$.step), deep, open);
      const out = std.max(flows, d.vec4f());
      const flux = limitedFlow(out, water) + std.min(flows, d.vec4f()) * fed + flowed.$[wid.x * COLUMNS + lid] * waits;
      flowed.$[wid.x * COLUMNS + lid] = d.vec4f(flux);
      // Its neighbours read how far it rose at this step, so only the rest is written
      flowed.$[SET + wid.x * COLUMNS + lid].x = top;
      flowed.$[SET + wid.x * COLUMNS + lid].y = 1;
      let fastest = std.max(std.max(std.abs(flux.x), std.abs(flux.y)), std.max(std.abs(flux.z), std.abs(flux.w)));
      // The column's other spaces flow as the ground's does, to the awake columns beside; water
      // standing in one against a column asleep wakes it
      for (let k = d.u32(0); k < records.countIn(own.w); k++) {
        const record = records.firstIn(own.z, own.w) + k * RECORD;
        const bottom = records.floorOf(record);
        const ceiling = records.ceilingOf(record);
        const holds = records.valueOf(record, 1);
        const surface = bottom + holds;
        let rises = d.vec4f();
        let meets = d.vec4f();
        for (let side = 0; side < 4; side++) {
          const next = local + SIDES.$[side];
          const inside = next.x >= 0 && next.y >= 0 && next.x < SIDE && next.y < SIDE;
          const past = std.select(me.sides[side], wid.x, inside);
          const mask = d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
          if (past < AWAKE) {
            const at = acrossOf(local, side);
            const fall = farFallOf(bottom, ceiling, surface, farColumnOf(past, at), at);
            rises += mask * fall.x;
            meets += mask * fall.y;
          } else if (past !== WINDOW && past !== WAITING && holds > WET) {
            const edge = rim.$[wid.x * 4 * SIDE + d.u32(side) * SIDE + d.u32(std.select(local.x, local.y, side < 2))];
            if (surface > edge.x + WAKE_HEAD) marks |= d.u32(1) << d.u32(side);
          }
        }
        const sends = std.max((records.flowsOf(record, 8) * lasting(KEEPS) + rises * (paced.$.step * PULL)) * meets, d.vec4f());
        const sent = limitedFlow(sends, holds);
        records.setFlows(record, 4, sent);
        records.setValue(record, 2, surface);
        fastest = std.max(fastest, std.max(std.max(sent.x, sent.y), std.max(sent.z, sent.w)));
      }
      if (fastest > FLUX) marks |= FLOWING;
      if (marks !== 0) std.atomicOr(marking.$, marks);
      std.workgroupBarrier();
      if (lid !== 0) return;
      const marked = std.atomicLoad(marking.$);
      if (marked !== 0) std.atomicOr(activity.$[wid.x * 2 + 1], marked);
    }),
  });

  /** Sets the share of the water flowing into each space of the awake tiles' columns at this step that it takes, as `accept` sets the window's. */
  const farAccept = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const me = Awake(far.$.tiles[wid.x]);
      if (me.slot === SHUT) return;
      const local = d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const own = farColumnOf(wid.x, lid);
      for (let k = d.u32(0); k <= records.countIn(own.w); k++) {
        let coming = d.f32(0);
        for (let side = 0; side < 4; side++) {
          const next = local + SIDES.$[side];
          const inside = next.x >= 0 && next.y >= 0 && next.x < SIDE && next.y < SIDE;
          const past = std.select(me.sides[side], wid.x, inside);
          if (past >= AWAKE) continue;
          const at = acrossOf(local, side);
          coming += farComingOf(own, lid, k, side, farColumnOf(past, at), at, d.f32(1));
        }
        const gap = farGapOf(own, lid, k, false);
        const scale = std.min(1, std.max(gap.y - gap.z, 0) / std.max(coming * paced.$.step, 1e-9));
        if (k === 0) flowed.$[SET + wid.x * COLUMNS + lid].y = scale;
        else records.setValue(records.firstIn(own.z, own.w) + (k - 1) * RECORD, 3, scale);
      }
    }),
  });

  /**
   * Moves the awake tiles' water along their flows, as `move` moves the window's, and adds the
   * most a depth moved to its tile's sum; water coming in fast from the window marks it.
   */
  const farMove = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const me = Awake(far.$.tiles[wid.x]);
      if (me.slot === SHUT) return;
      const local = d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const column = me.tile * SIDE + local;
      const own = farColumnOf(wid.x, lid);
      const was = pool.$.depths[me.slot * COLUMNS + lid];
      const scale = flowed.$[SET + wid.x * COLUMNS + lid].y;
      // What crosses each side as the spaces past it take it; past a side not awake, all of it
      let sent = d.vec4f(flowed.$[wid.x * COLUMNS + lid]);
      let water = was;
      let coming = d.f32(0);
      for (let side = 0; side < 4; side++) {
        const next = local + SIDES.$[side];
        const inside = next.x >= 0 && next.y >= 0 && next.x < SIDE && next.y < SIDE;
        const past = std.select(me.sides[side], wid.x, inside);
        if (past < AWAKE) {
          const at = acrossOf(local, side);
          const there = farColumnOf(past, at);
          sent = std.select(sent, d.vec4f(farSentOf(own, lid, d.u32(0), side, there, at)), sideOf(side));
          water += paced.$.step * farComingOf(own, lid, d.u32(0), side, there, at, scale);
        }
        // The flow held across a waiting tile's face stays here
        else if (past === WAITING) water += paced.$.step * along(flowed.$[wid.x * COLUMNS + lid], side);
        else if (past === WINDOW) {
          const inflow = along(held.$.columns[slotOf(column + SIDES.$[side])].waterOut, side ^ 1);
          water += paced.$.step * inflow;
          coming = std.max(coming, inflow);
        }
      }
      water -= paced.$.step * std.dot(sent, d.vec4f(1));
      flowed.$[MOVED + wid.x * COLUMNS + lid] = d.vec4f(sent);
      // The water poured on its columns, as the window's take it
      for (let n = d.u32(0); n < poured.$.count; n++) {
        const pour = poured.$.items[n];
        const off = d.vec2f(column - pour.at);
        if (std.dot(off, off) <= pour.reach * pour.reach && pour.water !== 0 && farPouredInto(own, lid, pour.y) === 0) water += pouredStep(pour.water, pour.top, bed.$[own.x * COLUMNS + lid], water);
      }
      if (water < WET) water -= paced.$.step * DRIES;
      water = std.max(water, 0);
      pool.$.depths[me.slot * COLUMNS + lid] = water;
      flowed.$[SET + wid.x * COLUMNS + lid].z = water - was;
      let moved = std.abs(water - was);
      let differs = std.abs(water - pool.$.depths[RESTS + me.slot * COLUMNS + lid]) > WET;
      // The column's other spaces trade water with the awake columns beside as the ground's does
      for (let k = d.u32(1); k <= records.countIn(own.w); k++) {
        const record = records.firstIn(own.z, own.w) + (k - 1) * RECORD;
        const before = records.valueOf(record, 1);
        const share = records.valueOf(record, 3);
        let out = d.vec4f();
        let held = before;
        for (let side = 0; side < 4; side++) {
          const next = local + SIDES.$[side];
          const inside = next.x >= 0 && next.y >= 0 && next.x < SIDE && next.y < SIDE;
          const past = std.select(me.sides[side], wid.x, inside);
          if (past >= AWAKE) continue;
          const at = acrossOf(local, side);
          const there = farColumnOf(past, at);
          out = std.select(out, d.vec4f(farSentOf(own, lid, k, side, there, at)), sideOf(side));
          held += paced.$.step * farComingOf(own, lid, k, side, there, at, share);
        }
        held -= paced.$.step * std.dot(out, d.vec4f(1));
        for (let n = d.u32(0); n < poured.$.count; n++) {
          const pour = poured.$.items[n];
          const off = d.vec2f(column - pour.at);
          if (std.dot(off, off) <= pour.reach * pour.reach && pour.water > 0 && farPouredInto(own, lid, pour.y) === d.i32(k)) held += paced.$.step * pour.water;
        }
        if (held < WET) held -= paced.$.step * DRIES;
        held = std.max(held, 0);
        records.setValue(record, 1, held);
        records.setFlows(record, 8, out);
        moved = std.max(moved, std.abs(held - before));
        differs = differs || held > WET;
      }
      std.atomicMax(stirring.$, std.bitcastF32toU32(moved));
      if (coming > FLUX) std.atomicOr(marking.$, FLOWING);
      if (differs) std.atomicOr(marking.$, DIFFERS);
      std.workgroupBarrier();
      if (lid !== 0) return;
      const most = std.bitcastU32toF32(std.atomicLoad(stirring.$));
      std.atomicAdd(activity.$[wid.x * 2], d.u32(std.min(most, 10) * MILLIONTHS));
      const marked = std.atomicLoad(marking.$);
      if (marked !== 0) std.atomicOr(activity.$[wid.x * 2 + 1], marked);
    }),
  });

  /** An awake tile's place in tiles, and 1 where it holds a slot, else 0, by its index. */
  const farTileOf = (index: number) => {
    'use gpu';
    const me = Awake(far.$.tiles[index]);
    return d.vec3i(me.tile, std.select(d.i32(1), d.i32(0), me.slot === SHUT));
  };
  /** How many spaces over its ground's an awake tile's column at `at` has, by the tile's index. */
  const farSpacesOf = (index: number, at: number) => {
    'use gpu';
    return records.countIn(farColumnOf(index, at).w);
  };
  /** The floor of space `k` of an awake tile's column, 0 its ground's. */
  const farFloorOf = (index: number, at: number, k: number) => {
    'use gpu';
    return farGapOf(farColumnOf(index, at), at, k, true).x;
  };
  /** The awake tile's index and place in it of the column across side `side` of an awake tile's column, an index of `AWAKE` or more where none is awake. */
  const farBesideOf = (index: number, at: number, side: number) => {
    'use gpu';
    const me = Awake(far.$.tiles[index]);
    const local = d.vec2i(d.i32(at & (SIDE - 1)), d.i32(at >>> SIDE_SHIFT));
    const next = local + SIDES.$[side];
    const inside = next.x >= 0 && next.y >= 0 && next.x < SIDE && next.y < SIDE;
    return d.vec2u(std.select(me.sides[side], index, inside), acrossOf(local, side));
  };
  /**
   * The fall across side `side` of an awake tile's column from its space `k` over its ground's,
   * as the window's `shelfCrossing` finds one, onto the space past the face that holds the floor's
   * height: its lip, foot, flux and way along the side's axis, or none, with flux 0.
   */
  const farFallOver = (index: number, at: number, k: number, side: number) => {
    'use gpu';
    const own = farColumnOf(index, at);
    if (far.$.tiles[index].slot === SHUT || k < 1 || k > records.countIn(own.w)) return d.vec4f();
    const beside = farBesideOf(index, at, side);
    if (beside.x >= AWAKE) return d.vec4f();
    const record = records.firstIn(own.z, own.w) + (k - 1) * RECORD;
    const flux = along(records.flowsOf(record, 8), side);
    if (flux <= 0.05) return d.vec4f();
    const floor = d.f32(records.floorOf(record));
    const lip = floor + records.valueOf(record, 1);
    const there = farColumnOf(beside.x, beside.y);
    let landing = d.vec2f(-1e9, -1e9);
    for (let j = d.u32(0); j <= records.countIn(there.w); j++) {
      const gap = farGapOf(there, beside.y, j, true);
      if (gap.x <= floor && gap.y > floor) landing = d.vec2f(gap.z, gap.y);
    }
    const edge = edgeOf(d.vec2f(floor, lip), d.vec2f(landing.x));
    if (landing.y <= floor || edge.kind !== Edge.open || std.min(records.ceilingOf(record), landing.y) <= lip) return d.vec4f();
    return d.vec4f(edge.lip, edge.foot, flux, std.select(d.f32(-1), d.f32(1), side === 0 || side === 2));
  };

  /**
   * The water and lava over a slot's ground as drawn: between the last two steps', as far as the
   * frame lies past the last step, so they move on every frame whatever the steps' rate.
   */
  const shownAt = (slot: number) => {
    'use gpu';
    return std.mix(held.$.columns[slot].before, d.vec2f(held.$.columns[slot].water, held.$.columns[slot].lava), paced.$.alpha);
  };
  /** A space's water as drawn, from the depth its flows were set at to its own. */
  const shownIn = (space: d.Infer<typeof Space>) => {
    'use gpu';
    return std.mix(space.top - space.floor, space.water, paced.$.alpha);
  };
  /** The ground, water and lava of a world column in the window as drawn; a ground of -1 outside it. */
  const columnAt = (column: d.v2i) => {
    'use gpu';
    const local = column - cornerOf();
    if (!within(local)) return d.vec3f(-1, 0, 0);
    return d.vec3f(groundAt(local), shownAt(slotOf(column)));
  };

  /**
   * A column by where its water steps, in the window or an awake tile: its world column, then the
   * awake tile's index and the column's place in it, an index of -1 in the window and -2 where it
   * is neither. Of a world column in the window or a tile about it.
   */
  const placeAt = (column: d.v2i) => {
    'use gpu';
    if (within(column - cornerOf())) return d.vec4i(column, -1, 0);
    const tile = std.bitShiftRight(column, d.vec2u(SIDE_SHIFT)) - std.bitShiftRight(cornerOf(), d.vec2u(SIDE_SHIFT)) + 1;
    if (std.any(std.lt(tile, d.vec2i())) || std.any(std.ge(tile, d.vec2i(AROUND)))) return d.vec4i(column, -2, 0);
    const code = ringed.$.codes[ringAt(column)].x;
    return d.vec4i(column, std.select(d.i32(-2), d.i32(code), code < AWAKE), d.i32(inTile(column)));
  };
  /** The place across side `side` of a place, as `placeAt` gives them. */
  const placeBeside = (place: d.v4i, side: number) => {
    'use gpu';
    const column = place.xy + SIDES.$[side];
    if (place.z === -1) return placeAt(column);
    if (place.z < 0) return d.vec4i(column, -2, 0);
    const there = farBesideOf(d.u32(place.z), d.u32(place.w), side);
    if (there.x < AWAKE) return d.vec4i(column, d.i32(there.x), d.i32(there.y));
    return d.vec4i(column, std.select(d.i32(-2), d.i32(-1), there.x === WINDOW), 0);
  };
  /** A place's ground, the top of its fluids as they stand and the ceiling over them; a ground of -1 where the place is none. */
  const groundOf = (place: d.v4i) => {
    'use gpu';
    if (place.z === -1) {
      const here = columnAt(place.xy);
      return d.vec3f(here.x, here.x + here.y + here.z, held.$.columns[slotOf(place.xy)].ceiling);
    }
    if (place.z < 0 || far.$.tiles[place.z].slot === SHUT) return d.vec3f(-1, 0, 0);
    const index = d.u32(place.z);
    const at = d.u32(place.w);
    const column = farColumnOf(index, at);
    const floor = bed.$[index * COLUMNS + at];
    return d.vec3f(floor, floor + pool.$.depths[column.y * COLUMNS + at], records.roofIn(column.w));
  };
  /** The water a place's ground space sent across its sides at the last step, in cells a second towards +x, -x, +z and -z. */
  const sentFrom = (place: d.v4i) => {
    'use gpu';
    if (place.z === -1) return d.vec4f(held.$.columns[slotOf(place.xy)].kept);
    if (place.z < 0) return d.vec4f();
    return d.vec4f(flowed.$[MOVED + d.u32(place.z) * COLUMNS + d.u32(place.w)]);
  };

  /** The warm light lava casts on a point near it, fading with the height over the lava's top. */
  const warmthAt = (point: d.v3f) => {
    'use gpu';
    if (!within(d.vec2i(std.floor(point.xz)) - cornerOf())) return d.vec3f();
    const there = std.textureSampleLevel(warmed.$, wrapping.$, point.xz / VOLUME, 0);
    const over = std.max(point.y - there.y, 0);
    return WARMTH * (there.x / (1 + over * over * 0.04));
  };

  /**
   * The ground a wet cell of the levels' maps holds its water on: the highest top of its runs at or
   * under `surface`, not a roof over it, or its column's height.
   */
  const groundUnder = (cell: number, surface: number) => {
    'use gpu';
    let ground = d.f32(heightOf(map.$[cell]));
    const block = map.$[HANDLES + cell];
    if (block === 0) return ground;
    const count = map.$[block] & 0xffff;
    for (let i = d.u32(0); i < count; i++) {
      const top = d.f32(topOf(map.$[block + 1 + i]));
      if (top <= surface) ground = top;
    }
    return ground;
  };

  /**
   * About a corner where four columns meet, the height a quad over a column whose water stands on
   * `own.x` up to `own.y` meets it at, the mean depth, water's drift and churn or lava's heat of
   * the fluid it joins there, and how much of it it joins. Lava's quads all meet at the highest
   * lava. Water rises to each column's as the side between them is, by `edgeOf`: wholly to a lower
   * top or up a submerged side, partly over the hand-over, not at all up an open side, where a fall
   * carries the water down instead. It rises in turn to what those columns' water rises to, so
   * every quad of one body of water meets the corner at one height, also where the ground steps
   * under it. Past the window's edge the far water, as level 0 lays it, joins by the same rule,
   * so the window's edge meets the far water's tops.
   */
  const aroundCorner = (corner: d.v2i, lava: boolean, own: d.v2f) => {
    'use gpu';
    let top = d.f32(-1e9);
    let sums = d.vec4f();
    let melt = d.f32(0);
    let wet = d.f32(0);
    let past = d.f32(0);
    // Each column's ground and top, how high its fluid raises the corner and how much of it joins;
    // a column without the fluid joins none
    let grounds = d.vec4f();
    let surfaces = d.vec4f();
    let heights = d.vec4f(-1e9);
    let joined = d.vec4f();
    for (let n = 0; n < 4; n++) {
      const column = corner - d.vec2i(n & 1, n >> 1);
      const local = column - cornerOf();
      if (!within(local)) {
        const word = map.$[WATERS + mapped(local)];
        if (lava || !wetOf(word)) continue;
        const surface = surfaceOf(word);
        const rise = riseOf(d.vec2f(groundUnder(mapped(local), surface), surface), own);
        if (rise.y > 0) top = std.max(top, rise.x);
        past += rise.y;
        continue;
      }
      const shown = shownAt(slotOf(column));
      if (std.select(shown.x, shown.y, lava) <= WET) continue;
      grounds[n] = groundAt(local) + shown.y;
      surfaces[n] = grounds[n] + std.select(shown.x, d.f32(0), lava);
      const rise = std.select(riseOf(d.vec2f(grounds[n], surfaces[n]), own), d.vec2f(surfaces[n], 1), lava);
      heights[n] = rise.x;
      joined[n] = rise.y;
    }
    // A chain through four columns is at most three sides long
    for (let link = 0; link < 3 && !lava; link++) {
      for (let n = 0; n < 4; n++) {
        for (let m = 0; m < 4; m++) {
          if (joined[m] <= 0 || joined[n] >= 1 || surfaces[n] <= surfaces[m]) continue;
          const edge = edgeOf(d.vec2f(grounds[n], surfaces[n]), d.vec2f(grounds[m], surfaces[m]));
          // As far up as the side lets it, and no further than the column it rises through is joined
          heights[n] = std.max(heights[n], std.mix(heights[m], surfaces[n], joined[m] * edge.joined));
          joined[n] = std.max(joined[n], joined[m] * edge.joined);
        }
      }
    }
    for (let n = 0; n < 4; n++) {
      if (joined[n] <= 0) continue;
      const slot = slotOf(corner - d.vec2i(n & 1, n >> 1));
      const there = held.$.columns[slot];
      const shown = shownAt(slot);
      top = std.max(top, heights[n]);
      sums += d.vec4f(std.select(shown.x, shown.y, lava), there.churn, there.drift) * joined[n];
      melt += there.melt * joined[n];
      wet += joined[n];
    }
    const mean = 1 / std.max(wet, 1e-4);
    return Around({ top, deep: sums.x * mean, churn: sums.y * mean, drift: sums.zw * mean, melt: melt * mean, wet: wet + past });
  };

  /** The corner of the quad over a column the fluid covers, and whether it covers it. */
  const quadOf = (vertexIndex: number, lava: boolean) => {
    'use gpu';
    const quad = std.intdiv(vertexIndex, 6);
    const column = d.vec2i(d.i32(quad % VOLUME), d.i32(std.intdiv(quad, VOLUME))) + cornerOf();
    const there = columnAt(column);
    const covered = std.select(there.y, there.z, lava) > WET;
    return d.vec3i(column + QUAD.$[vertexIndex % 6], d.i32(covered));
  };

  /** The water's surface: a quad over each column that holds water, a corner's normal across its neighbours. */
  const waveAt = (vertexIndex: number) => {
    'use gpu';
    const corner = quadOf(vertexIndex, false);
    if (corner.z === 0) return Wave({ position: NOWHERE, near: d.vec3f(), normal: d.vec3f(0, 1, 0), deep: 0, drift: d.vec2f(), churn: 0 });
    const column = columnAt(corner.xy - QUAD.$[vertexIndex % 6]);
    const own = d.vec2f(column.x + column.z, column.x + column.y + column.z);
    const here = aroundCorner(corner.xy, false, own);
    let heights = d.vec4f();
    for (let side = 0; side < 4; side++) {
      const there = aroundCorner(corner.xy + SIDES.$[side], false, own);
      heights += d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3)) * std.mix(here.top, there.top, std.min(there.wet, 1));
    }
    const world = d.vec3f(d.f32(corner.x), here.top, d.f32(corner.y));
    const view = cameras.current.$;
    // The far water past the window's edge runs nowhere: the drift, with its white water and carried
    // ripples, fades out over the outermost columns so the two meet without a line
    const local = corner.xy - cornerOf();
    const edge = std.min(std.min(local.x, local.y), std.min(VOLUME - local.x, VOLUME - local.y));
    return Wave({
      position: view.viewProjection * d.vec4f(world, 1),
      near: world - view.position,
      normal: d.vec3f(heights.y - heights.x, 2, heights.w - heights.z),
      deep: here.deep,
      drift: here.drift * std.saturate(d.f32(edge) / EDGE_RUNS),
      churn: here.churn,
    });
  };

  /**
   * The height of the water's surface over a point in the window, as its quads draw it across the
   * column's corners; -1e9 outside the window or where the column holds no water.
   */
  const surfaceAt = (xz: d.v2f) => {
    'use gpu';
    const column = d.vec2i(std.floor(xz));
    const own = columnAt(column);
    if (own.x < 0 || own.y <= WET) return d.f32(-1e9);
    const water = d.vec2f(own.x + own.z, own.x + own.y + own.z);
    const low = aroundCorner(column, false, water).top;
    const across = aroundCorner(column + d.vec2i(1, 0), false, water).top;
    const along = aroundCorner(column + d.vec2i(0, 1), false, water).top;
    const high = aroundCorner(column + d.vec2i(1, 1), false, water).top;
    // The quad's two triangles meet along the diagonal from its +x corner to its +z corner
    const f = xz - d.vec2f(column);
    if (f.x + f.y < 1) return low + (across - low) * f.x + (along - low) * f.y;
    return high + (along - high) * (1 - f.x) + (across - high) * (1 - f.y);
  };

  /** A world column's other spaces in the window: the first's index and how many, none outside it. */
  const shelvesOf = (column: d.v2i) => {
    'use gpu';
    if (!within(column - cornerOf())) return d.vec2u();
    const packed = held.$.columns[slotOf(column)].shelves;
    return d.vec2u(packed & 0x1ffff, packed >>> 17);
  };
  /** A space by its index, as `shelvesOf` gives them, its water as drawn. */
  const shelfAt = (index: number) => {
    'use gpu';
    const space = Space(held.$.spaces[index]);
    space.water = shownIn(space);
    return space;
  };

  /**
   * About a corner where four columns meet, the height a quad over the space on `floor` with its
   * surface at `surface` meets it at, of the water in the spaces open to it, the ground's and the
   * others', their mean depth and drift, and how much of them it joins. A space is open to it where
   * its ceiling lies over `floor`, and it joins their water as `aroundCorner` joins the window's,
   * by the side between them, so water stepping down from space to space meets at the steps
   * rather than lying flat in each column.
   */
  const aroundShelf = (corner: d.v2i, floor: number, surface: number) => {
    'use gpu';
    const own = d.vec2f(floor, surface);
    let top = d.f32(-1e9);
    let sums = d.vec3f();
    let wet = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const column = corner - d.vec2i(n & 1, n >> 1);
      const local = column - cornerOf();
      if (!within(local)) continue;
      const there = held.$.columns[slotOf(column)];
      const shown = shownAt(slotOf(column));
      const ground = groundAt(local) + shown.y;
      if (shown.x > WET && there.ceiling > floor) {
        const rise = riseOf(d.vec2f(ground, ground + shown.x), own);
        if (rise.y > 0) top = std.max(top, rise.x);
        sums += d.vec3f(shown.x, there.drift) * rise.y;
        wet += rise.y;
      }
      const shelves = shelvesOf(column);
      for (let k = d.u32(0); k < shelves.y; k++) {
        const space = shelfAt(shelves.x + k);
        if (space.water <= WET || space.ceiling <= floor) continue;
        const rise = riseOf(d.vec2f(space.floor, space.floor + space.water), own);
        if (rise.y > 0) top = std.max(top, rise.x);
        sums += d.vec3f(space.water, (space.kept.xz - space.kept.yw) / std.max(space.water, FILM)) * rise.y;
        wet += rise.y;
      }
    }
    const mean = 1 / std.max(wet, 1e-4);
    return Around({ top, deep: sums.x * mean, churn: 0, drift: sums.yz * mean, melt: 0, wet });
  };

  /** The water of the spaces over the ground's: a quad over each space that holds water, the last laying's. */
  const shelfWave = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const space = shelfAt(held.$.base + instanceIndex);
    if (space.water <= WET) return Wave({ position: NOWHERE, near: d.vec3f(), normal: d.vec3f(0, 1, 0), deep: 0, drift: d.vec2f(), churn: 0 });
    const corner = held.$.columns[space.slot].owner + QUAD.$[vertexIndex % 6];
    const surface = space.floor + space.water;
    const here = aroundShelf(corner, space.floor, surface);
    let heights = d.vec4f();
    for (let side = 0; side < 4; side++) {
      const there = aroundShelf(corner + SIDES.$[side], space.floor, surface);
      heights += d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3)) * std.mix(here.top, there.top, std.min(there.wet, 1));
    }
    const world = d.vec3f(d.f32(corner.x), here.top, d.f32(corner.y));
    const view = cameras.current.$;
    return Wave({
      position: view.viewProjection * d.vec4f(world, 1),
      near: world - view.position,
      normal: d.vec3f(heights.y - heights.x, 2, heights.w - heights.z),
      deep: here.deep,
      drift: here.drift,
      churn: 0,
    });
  };

  /** The lava's surface: a quad over each column that holds lava. */
  const flowAt = (vertexIndex: number) => {
    'use gpu';
    const corner = quadOf(vertexIndex, true);
    if (corner.z === 0) return Flow({ position: NOWHERE, world: d.vec3f(), near: d.vec3f(), melt: 0 });
    const around = aroundCorner(corner.xy, true, d.vec2f(1e9));
    const world = d.vec3f(d.f32(corner.x), around.top, d.f32(corner.y));
    const view = cameras.current.$;
    return Flow({ position: view.viewProjection * d.vec4f(world, 1), world, near: world - view.position, melt: around.melt });
  };

  /**
   * Lava: a crust drifting over a glow that shows through its cracks and lights itself. Hot lava
   * runs bright between thin plates; as it cools the plates darken and close until only faint
   * seams glow, and the edges, thinnest, go first.
   */
  const lavaPixel = (flow: d.Infer<typeof Flow>) => {
    'use gpu';
    const normal = std.normalize(std.cross(std.dpdy(flow.near), std.dpdx(flow.near)));
    const hot = std.smoothstep(SOLID, 1, flow.melt);
    const drift = d.vec2f(time.$ * DRIFT, time.$ * DRIFT * 0.6) * hot;
    // Plates of crust a cell or two across, warped a little, split by seams that widen where the
    // flow pulls them apart and close as it cools
    const warp = d.vec2f(perlin2d.sample(flow.world.xz * 0.3 + drift), perlin2d.sample(flow.world.xz * 0.3 + 17.1 - drift)) * 0.6;
    const seam = seamAt(flow.world.xz * 0.6 + warp + drift);
    const widen = (0.03 + 0.17 * hot) * (0.6 + 0.4 * std.saturate(perlin2d.sample(flow.world.xz * 0.15 - drift) + 0.5));
    // A cooling seam's glow comes and goes along it
    const fades = std.smoothstep(-0.45, 0.15, perlin2d.sample(flow.world.xz * 0.45 + 31.7));
    const cracks = (1 - std.smoothstep(0, widen, seam)) * std.mix(fades, 1, hot * hot);
    const pulse = 0.75 + 0.25 * perlin2d.sample(flow.world.xz * 0.2 + time.$ * 0.4);
    const material = materials.matte(std.mix(COLD, CRUST, hot));
    material.roughness = std.mix(0.9, 0.75, hot);
    material.occlusion = terrain.shelterAt(flow.world + d.vec3f(0, 0.5, 0), d.f32(1));
    // The freshest lava glows through its plates too
    const blaze = std.mix(GLOW, BLAZE, cracks * cracks * hot);
    material.emission = blaze * (cracks * pulse * (0.04 + 0.96 * hot * hot)) + GLOW * (0.01 * std.pow(hot, 4));
    return Seen({ color: d.vec4f(shading.shade(material, shading.pointAt(flow.world, std.faceForward(normal, std.neg(normal), flow.near))), 1) });
  };

  /** The events read so far, the times a column waited for room in their ring, and the last depths and probe the CPU adopted. */
  let seen = 0;
  let waited = 0;
  let read: Float32Array | undefined;
  let near: Float32Array | undefined;
  const eventCopies = Array.from({ length: 2 }, () => new Int32Array(d.sizeOf(events.dataType) / 4));
  const depthCopies = Array.from({ length: 3 }, () => new Float32Array(d.sizeOf(depths.dataType) / 4));
  const probeCopies = Array.from({ length: 3 }, () => new Float32Array(d.sizeOf(probes.dataType) / 4));
  const eventReader = readback.create(root, events, {
    bytes: true,
    hz: 20,
    decode(bytes): Int32Array {
      const copy = eventReader.latest === eventCopies[0] ? eventCopies[1]! : eventCopies[0]!;
      copy.set(new Int32Array(bytes));
      return copy;
    },
  });
  // Keep the data currently in use and the newest unread result safe from late copies
  const depthReader = readback.create(root, depths, {
    bytes: true,
    hz: 10,
    decode(bytes): Float32Array {
      const latest = depthReader.latest;
      const copy = depthCopies.find((depths) => depths !== read && depths !== latest)!;
      copy.set(new Float32Array(bytes));
      return copy;
    },
  });
  const probeReader = readback.create(root, probes, {
    bytes: true,
    decode(bytes): Float32Array {
      const latest = probeReader.latest;
      const copy = probeCopies.find((probe) => probe !== near && probe !== latest)!;
      copy.set(new Float32Array(bytes));
      return copy;
    },
  });
  let churned: { x: number; z: number; churn: number }[] = [];

  function probeSlot(cx: number, cz: number) {
    if (!near) return undefined;
    const px = cx - near[0]!;
    const pz = cz - near[1]!;
    const at = 4 + (pz * PROBED + px) * 4;
    return px >= 0 && pz >= 0 && px < PROBED && pz < PROBED && near[at]! >= 0 ? at : undefined;
  }

  function depthSlot(cx: number, cz: number) {
    if (!read) return undefined;
    const origin = terrain.origins[0]!;
    const lx = cx - origin.x - MARGIN;
    const lz = cz - origin.y - MARGIN;
    if (lx < 0 || lz < 0 || lx >= VOLUME || lz >= VOLUME) return undefined;
    const slot = (((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME);
    return slot * 4;
  }

  /** The columns churned enough to spray in a read of the depths, the hardest first. */
  const churnedIn = (depths: Float32Array) => {
    const origin = terrain.origins[0]!;
    const [cornerX, cornerZ] = [origin.x + MARGIN, origin.y + MARGIN];
    const found: { x: number; z: number; churn: number }[] = [];
    for (let slot = 0; slot < VOLUME * VOLUME; slot++) {
      const churn = depths[slot * 4 + 3]!;
      if (churn < SPRAYS || depths[slot * 4]! < WET) continue;
      // A slot holds the column of the window that wraps to it
      const x = cornerX + (((((slot % VOLUME) - cornerX) % VOLUME) + VOLUME) % VOLUME);
      const z = cornerZ + ((((Math.floor(slot / VOLUME) - cornerZ) % VOLUME) + VOLUME) % VOLUME);
      found.push({ x: x + 0.5, z: z + 0.5, churn });
    }
    return found.sort((a, b) => b.churn - a.churn).slice(0, SPRAYING);
  };
  const running: Running[] = [];
  const pouring: Running[] = [];
  const pourUpload = { count: 0, items: Array.from({ length: POURS }, () => ({ at: d.vec2i(), reach: 0, water: 0, lava: 0, hot: 0, y: 0, top: 0 })) };
  const probePoint = d.vec2i();

  /** The window's least tile when it last took its columns. */
  let corner: [number, number] | undefined;
  const windowCorner: [number, number] = [0, 0];
  const tileBytes = tiled.buffer.arrayBuffer;
  const tileBefore = new Int32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.before).offset, 2);
  const tileAfter = new Int32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.after).offset, 2);
  const tileSlots = new Uint32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.slots).offset, 2 * TILES * TILES);
  const tileAwake = new Uint32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.awake).offset, TILES * TILES);
  const tileLeaving = new Uint32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.leaving).offset, TILES * TILES);
  const stats = { claimed: 0, refused: 0, woken: 0, slept: 0, released: 0, awake: 0, stepping: 0 };
  /** The tiles to write into their slots this frame, by key, and the list the GPU takes. */
  const writes = new Set<number>();
  const stored = Array.from({ length: TILES * TILES }, () => d.vec4i());

  const activityReader = readback.create(root, packets, { bytes: true, decode: (bytes) => new Uint32Array(bytes.slice(0)) });
  /**
   * Each awake index's tile by key, or -1 where it is free, whether its bed is in, whether the
   * window handed it flows, how many packets in a row it was quiet, how far its depths moved since
   * its words were last laid, and its generation, which changes whenever its entry does; each
   * awake tile's index by key; what the GPU takes of them and of the tiles about the window, and
   * the awake index of each tile coming into the window and of each leaving it.
   */
  const awakeKeys = new Array<number>(AWAKE).fill(-1);
  const ready = new Uint8Array(AWAKE);
  const handed = new Uint8Array(AWAKE);
  const quiet = new Uint8Array(AWAKE);
  const sinceLaid = new Float32Array(AWAKE);
  const generations = new Uint32Array(AWAKE);
  const awakeOf = new Map<number, number>();
  const farTiles = Array.from({ length: AWAKE }, () => ({ tile: d.vec2i(), slot: SHUT, fresh: 0, sides: d.vec4u(ASLEEP), slots: d.vec4u(SHUT), edited: 0 }));
  /** The awake tiles' and the ring's words, and those the GPU holds, so that only what changed is sent. */
  const farWords = new Uint32Array(far.buffer.arrayBuffer);
  const ringWords = new Uint32Array(ringed.buffer.arrayBuffer);
  const farSent = farWords.slice();
  const ringSent = ringWords.slice();
  const wordOf = (pick: (awake: d.Infer<typeof Awake>) => unknown) => d.memoryLayoutOf(Awake, pick).offset / 4;
  const [TILE_AT, SLOT_AT, FRESH_AT] = [wordOf((a) => a.tile), wordOf((a) => a.slot), wordOf((a) => a.fresh)];
  const [SIDES_AT, SLOTS_AT, EDITED_AT] = [wordOf((a) => a.sides), wordOf((a) => a.slots), wordOf((a) => a.edited)];
  const AWAKE_WORDS = d.sizeOf(Awake) / 4;
  const RING_EDITED = d.memoryLayoutOf(Ring, (ring) => ring.edited).offset / 4;
  const CODE_WORDS = RING_EDITED / (AROUND * AROUND);
  /** Sends the words of `buffer` that differ from those the GPU holds, from the first to the last. */
  const sendChanged = (buffer: { write(data: ArrayBuffer, options: { startOffset: number; endOffset: number }): void }, words: Uint32Array, sent: Uint32Array) => {
    let first = 0;
    while (first < words.length && words[first] === sent[first]) first++;
    if (first === words.length) return;
    let last = words.length - 1;
    while (words[last] === sent[last]) last--;
    sent.set(words.subarray(first, last + 1), first);
    buffer.write(words.buffer as ArrayBuffer, { startOffset: first * 4, endOffset: (last + 1) * 4 });
  };
  const past = { code: ASLEEP, slot: SHUT };
  /** Whether the awake tiles changed since the GPU last took them, the indices it steps and the window's moves. */
  let farChanged = false;
  let high = 0;
  let moves = 0;
  /**
   * The packet the steps add to, and the one copied out and not yet read: the generations and
   * window moves as it began.
   */
  let filling = { generations: generations.slice(), moves };
  let copied: typeof filling | undefined;
  let packetAt = 0;
  /** Packets in a row each window tile with a slot was at rest with none beside it off its rest. */
  const calm = new Map<number, number>();
  let seaFrames = 0;
  const SEA_FRAMES = 30;

  const queue = new Set<number>();
  let serving = false;
  /** Wakes the waiting tiles into the free entries, nearest the eye first. */
  const serve = () => {
    while (queue.size > 0 && corner) {
      const free = awakeKeys.indexOf(-1);
      if (free < 0) return;
      const [cx, cz] = [corner[0] + TILES / 2, corner[1] + TILES / 2];
      let [nearest, near] = [-1, Infinity];
      for (const key of queue) {
        const [bx, bz] = placeOf(key);
        const away = Math.hypot(bx + 0.5 - cx, bz + 0.5 - cz);
        if (away < near) [nearest, near] = [key, away];
      }
      queue.delete(nearest);
      serving = true;
      wake(...placeOf(nearest));
      serving = false;
    }
  };
  const inWindow = (bx: number, bz: number) => !!corner && bx >= corner[0] && bz >= corner[1] && bx < corner[0] + TILES && bz < corner[1] + TILES;
  /**
   * Wakes the tile at `bx, bz` past the window, its bed and water laid at the next upload, and
   * returns its awake index; an awake tile asked again stays awake a second longer.
   */
  const wake = (bx: number, bz: number) => {
    const key = tileKey(bx, bz);
    if (inWindow(bx, bz)) return -1;
    const had = awakeOf.get(key);
    if (had !== undefined) {
      quiet[had] = 0;
      return had;
    }
    if (terrain.claimedOf(bx, bz) < 0 && !terrain.roomy) {
      stats.refused++;
      return -1;
    }
    // Past the budget a wake waits, its faces closed, until an entry sleeps; while any waits, a
    // free entry goes to the waiting tile nearest the eye
    const index = awakeKeys.indexOf(-1);
    if (index < 0 || (queue.size > 0 && !serving)) {
      queue.add(key);
      return -1;
    }
    queue.delete(key);
    awakeKeys[index] = key;
    ready[index] = 0;
    handed[index] = 0;
    quiet[index] = 0;
    sinceLaid[index] = 0;
    generations[index]!++;
    awakeOf.set(key, index);
    terrain.bed(bx, bz, index);
    farChanged = true;
    stats.woken++;
    return index;
  };
  const sleep = (index: number) => {
    const [bx, bz] = placeOf(awakeKeys[index]!);
    terrain.unbed(bx, bz, index);
    awakeOf.delete(awakeKeys[index]!);
    awakeKeys[index] = -1;
    farChanged = true;
    ready[index] = 0;
    generations[index]!++;
  };
  /** What lies past a tile's side, as `Awake.sides` gives it, and the slot of its water where it is not awake and has one. */
  const readPast = (bx: number, bz: number) => {
    past.slot = SHUT;
    if (inWindow(bx, bz)) {
      past.code = WINDOW;
      return;
    }
    const index = awakeOf.get(tileKey(bx, bz));
    if (index !== undefined) {
      past.code = ready[index] ? index : WAITING;
      if (ready[index]) past.slot = farTiles[index]!.slot;
      return;
    }
    const slot = terrain.poolOf(bx, bz);
    past.code = slot >= 0 || terrain.touched(bx, bz) ? ASLEEP : UNTOUCHED;
    if (slot >= 0) past.slot = slot;
  };
  /** The least and the most tile, by x then z, of the columns a pour reaches. */
  const spanOf = ({ at, reach }: Running) =>
    [Math.ceil(at[0] - reach), Math.ceil(at[1] - reach), Math.floor(at[0] + reach), Math.floor(at[1] + reach)].map((column) => Math.floor(column / SIDE));
  /** Calls `each` with every tile a pour of water reaches. */
  const sourcedTiles = (pour: Running, each: (bx: number, bz: number) => unknown) => {
    if (pour.water === 0) return;
    const [x0, z0, x1, z1] = spanOf(pour);
    for (let bz = z0!; bz <= z1!; bz++) for (let bx = x0!; bx <= x1!; bx++) each(bx, bz);
  };
  /**
   * Takes a packet: lays the tiles that moved far enough, wakes what a head asks for, and puts to
   * sleep the tiles quiet for `SLEEPS` packets in a row. An entry that changed since the packet
   * began, and the ring when the window moved, are dropped: a head stands until it is answered,
   * so the next packet asks again.
   */
  const keepAwake = (act: Uint32Array, packet: typeof filling) => {
    farChanged = true;
    // The tiles each pour of water reaches, once a packet rather than once an awake tile
    const spans = running.filter((pour) => pour.water !== 0).map(spanOf);
    const sourced = (bx: number, bz: number) => spans.some(([x0, z0, x1, z1]) => bx >= x0! && bx <= x1! && bz >= z0! && bz <= z1!);
    for (let index = 0; index < high; index++) {
      if (!ready[index] || generations[index] !== packet.generations[index]) continue;
      const [bx, bz] = placeOf(awakeKeys[index]!);
      const moved = act[index * 2]! / MILLIONTHS;
      const marks = act[index * 2 + 1]!;
      // A head at a tile waiting for an entry keeps nothing awake: the tile asked, and the entry
      // it waits for is freed by a sleep
      let heads = marks & 15;
      SIDE_OFFSETS.forEach(([dx, dz], side) => {
        if (queue.has(tileKey(bx + dx, bz + dz))) heads &= ~(1 << side);
      });
      let loud = (marks & FLOWING) !== 0 || heads !== 0 || terrain.bedding(index) || sourced(bx, bz);
      if (sinceLaid[index]! + moved >= LAYS_AT) {
        terrain.watered(bx, bz);
        sinceLaid[index] = 0;
        loud = true;
      } else sinceLaid[index]! += moved;
      SIDE_OFFSETS.forEach(([dx, dz], side) => {
        if (marks & (1 << side)) wake(bx + dx, bz + dz);
      });
      quiet[index] = loud ? 0 : quiet[index]! + 1;
      if (quiet[index]! >= SLEEPS) {
        sleep(index);
        stats.slept++;
        // Back at rest, its slot goes back to the free list
        if ((marks & DIFFERS) === 0 && terrain.release(bx, bz)) stats.released++;
        else terrain.watered(bx, bz);
      }
    }
    if (!corner || packet.moves !== moves) return;
    // The window's tiles off their rest take slots, and those beside them that hold water; a
    // tile with a slot at rest, with none beside it off its rest, for `SLEEPS` packets gives it back
    const windowed = (from: number, n: number) => (act[from + (n >>> 5)]! >>> (n & 31)) & 1;
    const stirring = new Set<number>();
    for (let n = 0; n < TILES * TILES; n++) {
      if (!windowed(WINDOWED, n)) continue;
      const [tx, tz] = [corner[0] + (n % TILES), corner[1] + Math.floor(n / TILES)];
      stirring.add(tileKey(tx, tz));
      claimFor(tx, tz);
      for (const [dx, dz] of SIDE_OFFSETS) {
        const [mx, mz] = [n % TILES + dx, Math.floor(n / TILES) + dz];
        if (mx < 0 || mz < 0 || mx >= TILES || mz >= TILES) continue;
        stirring.add(tileKey(tx + dx, tz + dz));
        if (windowed(WINDOWED + 2, mz * TILES + mx)) claimFor(tx + dx, tz + dz);
      }
    }
    for (let n = 0; n < TILES * TILES; n++) {
      const [tx, tz] = [corner[0] + (n % TILES), corner[1] + Math.floor(n / TILES)];
      const key = tileKey(tx, tz);
      if (stirring.has(key)) {
        calm.set(key, 0);
        continue;
      }
      if (terrain.claimedOf(tx, tz) < 0) continue;
      const calmed = (calm.get(key) ?? 0) + 1;
      calm.set(key, calmed);
      if (calmed === 1) writes.add(key);
      if (calmed >= SLEEPS && terrain.release(tx, tz)) {
        stats.released++;
        calm.delete(key);
      }
    }
    for (let n = 0; n < AROUND * AROUND; n++) {
      const [rx, rz] = [corner[0] + (n % AROUND) - 1, corner[1] + Math.floor(n / AROUND) - 1];
      if ((act[AWAKE * 2 + (n >>> 5)]! >>> (n & 31)) & 1) wake(rx, rz);
    }
  };

  /** Gives the tile at `bx, bz` in the window a slot of its own water, written at this frame's store. */
  const claimFor = (bx: number, bz: number) => {
    if (!inWindow(bx, bz)) return;
    const had = terrain.claimedOf(bx, bz);
    if (terrain.claim(bx, bz) < 0) stats.refused++;
    else {
      if (had < 0) stats.claimed++;
      writes.add(tileKey(bx, bz));
    }
  };

  return {
    cells,
    columnAt,
    surfaceAt,
    /** The ceiling over a world column's ground in the window, `SKY` where none stands. */
    ceilingOf: (column: d.v2i) => {
      'use gpu';
      if (!within(column - cornerOf())) return d.f32(SKY);
      return held.$.columns[slotOf(column)].ceiling;
    },
    warmthAt,
    /** The window's corner, in world columns. */
    cornerOf,
    /** The water's surface over the window into the waterline the sea reads, behind the land. */
    water: passes.drawing({
      label: 'water',
      Vertex: Wave,
      at: waveAt,
      cutout: (wave: d.Infer<typeof Wave>) => {
        'use gpu';
        return wave.position.z <= std.textureLoad(beds.$.depth, d.vec2i(wave.position.xy), 0);
      },
      pixelOf: lineOf,
      color: waterline,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.draw(6 * VOLUME * VOLUME),
    }),
    /** The water in the spaces over the ground's, into the waterline as `water` draws. */
    shelves: passes.drawing({
      label: 'shelves',
      Vertex: Wave,
      at: shelfWave,
      cutout: (wave: d.Infer<typeof Wave>) => {
        'use gpu';
        return wave.position.z <= std.textureLoad(beds.$.depth, d.vec2i(wave.position.xy), 0);
      },
      pixelOf: lineOf,
      color: waterline,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.drawIndirect(shelfDraws),
    }),
    /** The same in depth alone. */
    shelvesDepth: passes.drawing({
      label: 'shelves depth',
      Vertex: Wave,
      at: shelfWave,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.drawIndirect(shelfDraws),
    }),
    shelvesOf,
    shelfAt,
    farTileOf,
    farSpacesOf,
    farFloorOf,
    farFallOver,
    placeAt,
    placeBeside,
    groundOf,
    groundUnder,
    sentFrom,
    /** How many steps the water takes in each 60th of a second, from the next frame: more move it in smaller strides, at the same pace. */
    get steps() {
      return steps;
    },
    set steps(value: number) {
      if (value === steps) return;
      steps = value;
      sim = clock.fixedStep({ step: STEP / steps, maxSteps: 3 * steps });
      pace.step = sim.step;
      pace.share = 1 / steps;
    },

    /** How many awake tiles' indices the far kernels last ran over. */
    get awakeCount() {
      return high;
    },
    /** The water's surface in depth alone, for TAA to follow it and for what flies over it. */
    waterDepth: passes.drawing({
      label: 'water depth',
      Vertex: Wave,
      at: waveAt,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.draw(6 * VOLUME * VOLUME),
    }),
    /** The lava over the window, drawn with the land. */
    lava: passes.drawing({
      label: 'lava',
      Vertex: Flow,
      at: flowAt,
      pixelOf: lavaPixel,
      color: passes.shaded,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.draw(6 * VOLUME * VOLUME),
    }),
    /**
     * The surface of the water a world column of the window holds about height `y`, in its highest
     * space whose floor lies within half a cell under `y`, the ground's among them; -1e9 where that
     * space is dry, closes under `y` or the column lies past the window.
     */
    waterBy: (column: d.v2i, y: number) => {
      'use gpu';
      const local = column - cornerOf();
      if (!within(local)) return d.f32(-1e9);
      const there = held.$.columns[slotOf(column)];
      const shown = shownAt(slotOf(column));
      const ground = groundAt(local) + shown.y;
      // A space under the ground's, a cave under a lake's bed, holds water the ground's never reaches
      let found = d.vec3f(-1e9, 0, 0);
      if (ground - 0.5 <= y) found = d.vec3f(ground, there.ceiling, shown.x);
      const shelves = shelvesOf(column);
      for (let k = d.u32(0); k < shelves.y; k++) {
        const space = shelfAt(shelves.x + k);
        if (space.floor - 0.5 <= y && space.floor > found.x) found = d.vec3f(space.floor, space.ceiling, space.water);
      }
      return std.select(d.f32(-1e9), found.x + found.z, found.z > WET && found.y > y);
    },
    /** The water over a world column's ground in the window as drawn, in cells deep, or 0 past it. */
    wetAt: (column: d.v2i) => {
      'use gpu';
      if (!within(column - cornerOf())) return d.f32(0);
      return shownAt(slotOf(column)).x;
    },
    /** Whether a world column lies in the window, where the columns, not the sea's plane, hold the water. */
    inside: (column: d.v2i) => {
      'use gpu';
      return within(column - cornerOf());
    },

    /**
     * Pours water and lava, in cells a second, on each column within `reach` of a point for
     * `seconds` of the steps, the water into each column's space at height `y`, or over a floor
     * less than a cell over it, its highest without. With `hot`, lava wells only from hot rock, a volcano's. Lava pours
     * only in the window. Returns whether it runs: past 16 running at once, a pour is refused. A
     * pour held back for 30 seconds by a tile past the window that is never stepped is
     * dropped, and calls `dropped`; one that runs its time calls `ended`. With `top`, the water
     * tops each column's ground space up to that surface and pours none past it; a negative `water`
     * with a `top` draws it down to that surface.
     */
    pour(x: number, z: number, options: PourOptions) {
      return this.stream(x, z, options) !== undefined;
    },

    /**
     * Starts a pour as `pour` does, and returns its handle, or undefined where refused: `move`
     * pours it on another column with the options it changes for `seconds` more from then, and
     * says whether it still ran; `stop` ends it before the next step.
     */
    stream(x: number, z: number, options: PourOptions) {
      if (running.length >= POURS) return undefined;
      const { seconds, reach = 0.5, water = 0, lava = 0, hot = false, y = SKY / 2, top = 0, dropped, ended } = options;
      const pour: Running = { at: [Math.floor(x), Math.floor(z)], reach, water, lava, hot, top, left: seconds, held: 0, y, dropped, ended };
      // Whoever steps a column pours on it: the window's tiles take slots, the tiles past it wake
      const source = () =>
        sourcedTiles(pour, (bx, bz) => {
          claimFor(bx, bz);
          wake(bx, bz);
        });
      running.push(pour);
      source();
      return {
        move(x: number, z: number, changes: { seconds: number; reach?: number; water?: number; y?: number; top?: number }) {
          if (!running.includes(pour)) return false;
          pour.at = [Math.floor(x), Math.floor(z)];
          pour.left = changes.seconds;
          pour.reach = changes.reach ?? pour.reach;
          pour.water = changes.water ?? pour.water;
          pour.y = changes.y ?? pour.y;
          pour.top = changes.top ?? pour.top;
          source();
          return true;
        },
        stop() {
          pour.left = -1;
        },
      };
    },

    /**
     * Whether the last listing of the window's spaces fit, as last read back: while it does not,
     * every column keeps the spaces it had, and the land should take no more changes.
     */
    get roomy() {
      return !read || read[VOLUME * VOLUME * 4 + 2] === 0;
    },

    /** Wakes the tile at `bx, bz` past the window: its water runs from the next frame on, until it is quiet for a second. */
    wake,

    /** The awake tiles stepping, each one's tile, slot and awake index. */
    awakeSlots: () => farTiles.flatMap((tile, index) => (tile.slot === SHUT ? [] : [[tile.tile.x, tile.tile.y, tile.slot, index] as const])),

    /** Each awake tile's flows, as the window's columns keep theirs, 16 × 16 a tile by its awake index. */
    farFlows,

    /**
     * The tiles given their own water so far and those refused it with the pools full; those woken,
     * put to sleep and whose slots went back; those awake and stepping now, and waiting.
     */
    /** The events handed to the CPU so far, and the times a column waited a step for room to tell of its own, as last read. */
    get events() {
      return { heard: seen, waited };
    },
    get pooled() {
      return { ...stats, waiting: queue.size };
    },

    /**
     * The largest pools of molten lava in the window as last read back, the largest first: the
     * middle of each tile of `TILE` columns' lava and how many columns of it hold lava, each
     * counted by its heat.
     */
    pools(count: number) {
      if (!read) return [];
      const origin = terrain.origins[0]!;
      const [cornerX, cornerZ] = [origin.x + MARGIN, origin.y + MARGIN];
      const side = VOLUME / TILE;
      const tiles = Array.from({ length: side * side }, () => ({ x: 0, z: 0, columns: 0 }));
      for (let z = 0; z < VOLUME; z++) {
        for (let x = 0; x < VOLUME; x++) {
          const slot = (((cornerZ + z) % VOLUME) + VOLUME) % VOLUME * VOLUME + ((((cornerX + x) % VOLUME) + VOLUME) % VOLUME);
          const glow = read[slot * 4 + 1]! > WET ? read[slot * 4 + 2]! : 0;
          if (glow <= 0) continue;
          const tile = tiles[Math.floor(z / TILE) * side + Math.floor(x / TILE)]!;
          tile.x += (cornerX + x + 0.5) * glow;
          tile.z += (cornerZ + z + 0.5) * glow;
          tile.columns += glow;
        }
      }
      return tiles
        .filter(({ columns }) => columns > 0)
        .sort((a, b) => b.columns - a.columns)
        .slice(0, count)
        .map(({ x, z, columns }) => ({ x: x / columns, z: z / columns, columns }));
    },

    /**
     * The columns of the window whose water churns hardest as last read back, where falls land,
     * the hardest first, at most `SPRAYING`: each column's middle and its churn.
     */
    churning: () => churned,

    /** Water depth at a column, as last read back, or undefined where unknown. */
    waterAt(x: number, z: number) {
      const cx = Math.floor(x);
      const cz = Math.floor(z);
      const probe = probeSlot(cx, cz);
      if (probe !== undefined) return near![probe];
      const at = depthSlot(cx, cz);
      return at === undefined ? undefined : read![at];
    },

    /**
     * The water and lava over a world column as last read back, in cells deep, and the lava's
     * heat, or undefined outside the window and before the first read. About the probed column it
     * also gives the ground they lie on, the top of the stretch under them, not a roof over them.
     */
    depthsAt(x: number, z: number) {
      const cx = Math.floor(x);
      const cz = Math.floor(z);
      const probe = probeSlot(cx, cz);
      if (probe !== undefined) return { water: near![probe]!, lava: near![probe + 1]!, melt: near![probe + 2]!, ground: near![probe + 3] };
      const at = depthSlot(cx, cz);
      if (at === undefined) return undefined;
      return { water: read![at]!, lava: read![at + 1]!, melt: read![at + 2]! };
    },

    /** How fast the water runs at a column about the probed one, in cells a second along x and z, or undefined away from it. */
    driftAt(x: number, z: number): [number, number] | undefined {
      const probe = probeSlot(Math.floor(x), Math.floor(z));
      if (probe === undefined) return undefined;
      const at = 4 + PROBED * PROBED * 4 + (probe / 4 - 1) * 2;
      return [near![at]!, near![at + 1]!];
    },

    /** Whether a point lies in the water of one of its column's other spaces, as last read back about the probed column. */
    inShelf(x: number, y: number, z: number) {
      if (!near) return false;
      const px = Math.floor(x) - near[0]! - PROBED / 2 + (SHELVED - 1) / 2;
      const pz = Math.floor(z) - near[1]! - PROBED / 2 + (SHELVED - 1) / 2;
      if (px < 0 || pz < 0 || px >= SHELVED || pz >= SHELVED) return false;
      const at = ((PROBED * PROBED * 3) / 2 + 1) * 4 + (pz * SHELVED + px) * SHELVES * 2;
      for (let n = 0; n < SHELVES; n++) if (near[at + n * 2]! <= y && y < near[at + n * 2 + 1]!) return true;
      return false;
    },

    /**
     * Runs the steps due for the frame's time, after the terrain records, hands `told` the cells
     * of glass and rock and the burned columns the GPU told of since the last read, and reads back
     * the columns about `x`, `z`, where the player stands.
     */
    record(frame: Frame, told: (kind: number, x: number, y: number, z: number) => void, x: number, z: number, mapChanged: boolean) {
      const bytes = eventReader.take();
      if (bytes) {
        // The ring never runs past the events heard of, so every one since is still in it
        const written = bytes[0]! >>> 0;
        for (let n = seen; n < written; n++) {
          const at = 4 + (n % RING) * 4;
          told(bytes[at + 3]!, bytes[at]!, bytes[at + 1]!, bytes[at + 2]!);
        }
        if (written !== seen) heard.write(written);
        seen = written;
        waited = bytes[1]! >>> 0;
      }
      const taken = depthReader.take();
      if (taken) {
        read = taken;
        churned = churnedIn(taken);
      }
      near = probeReader.take() ?? near;
      probePoint.x = Math.floor(x);
      probePoint.y = Math.floor(z);
      probeAt.write(probePoint);

      const due = sim.update(frame.dt);
      pace.alpha = sim.alpha;
      paced.write(pace);
      // A tile a pour reaches stays awake past the window, which may have left it since it began
      if (due > 0) for (const pour of running) sourcedTiles(pour, wake);
      for (const [index, key] of terrain.bedded) {
        if (awakeKeys[index] !== key || ready[index]) continue;
        ready[index] = 1;
        quiet[index] = 0;
        generations[index]!++;
        farTiles[index]!.fresh = handed[index] ? 0 : 1;
        farChanged = true;
      }
      // A tile whose bed was refused, the pools full, sleeps again, so that no face holds for it
      for (const index of awakeOf.values()) if (!ready[index] && !terrain.bedding(index)) sleep(index);
      // As the window moves, the tiles leaving give their water and flows to their slots and wake,
      // and those coming in take theirs, and an awake tile's flows; bed work for a tile the window
      // takes is cancelled with its entry
      const origin = terrain.origins[0]!;
      const nowX = (origin.x + MARGIN) / SIDE;
      const nowZ = (origin.y + MARGIN) / SIDE;
      const moved = !corner || corner[0] !== nowX || corner[1] !== nowZ;
      if (moved) {
        const was = corner !== undefined;
        const fromX = corner?.[0] ?? nowX;
        const fromZ = corner?.[1] ?? nowZ;
        windowCorner[0] = nowX;
        windowCorner[1] = nowZ;
        corner = windowCorner;
        for (let n = 0; n < TILES * TILES; n++) {
          const tx = n % TILES;
          const tz = Math.floor(n / TILES);
          const lx = fromX + tx;
          const lz = fromZ + tz;
          const leaves = lx < nowX || lz < nowZ || lx >= nowX + TILES || lz >= nowZ + TILES;
          let out = was && leaves ? terrain.claimedOf(lx, lz) : -1;
          // A tile leaving at rest goes back to the generator's water, and nothing wakes
          if (out >= 0 && (calm.get(tileKey(lx, lz)) ?? 0) >= 1 && terrain.release(lx, lz)) {
            stats.released++;
            out = -1;
          }
          if (leaves) calm.delete(tileKey(lx, lz));
          tileSlots[n] = out >= 0 ? out : SHUT;
          tileLeaving[n] = SHUT;
          if (out >= 0) {
            terrain.watered(lx, lz);
            const index = wake(lx, lz);
            if (index >= 0) {
              handed[index] = 1;
              tileLeaving[n] = index;
            }
          }
          const into = terrain.poolOf(nowX + tx, nowZ + tz);
          tileSlots[TILES * TILES + n] = into >= 0 ? into : SHUT;
          const woke = awakeOf.get(tileKey(nowX + tx, nowZ + tz));
          tileAwake[n] = woke !== undefined && ready[woke] ? woke : SHUT;
          if (woke !== undefined) sleep(woke);
        }
        tileBefore[0] = fromX;
        tileBefore[1] = fromZ;
        tileAfter[0] = nowX;
        tileAfter[1] = nowZ;
        tiled.buffer.write(tileBytes);
        moves++;
        seaFrames = SEA_FRAMES;
      }
      // An edit wakes its tiles past the window and the eight about each, or lays an awake one's bed
      // and rims again
      if (terrain.edited.length) farChanged = true;
      for (const key of terrain.edited) {
        const [bx, bz] = placeOf(key);
        for (let dz = -1; dz <= 1; dz++) {
          for (let dx = -1; dx <= 1; dx++) {
            const index = awakeOf.get(tileKey(bx + dx, bz + dz));
            if (index !== undefined && ready[index]) {
              terrain.bed(bx + dx, bz + dz, index);
              quiet[index] = 0;
            }
            wake(bx + dx, bz + dz);
          }
        }
      }
      const act = activityReader.take();
      if (act && copied) {
        keepAwake(act, copied);
        copied = undefined;
      }
      serve();
      if (farChanged || moved) {
        high = 0;
        let stepping = 0;
        for (let index = 0; index < AWAKE; index++) {
          const tile = farTiles[index]!;
          if (!ready[index]) {
            tile.slot = SHUT;
            continue;
          }
          high = index + 1;
          stepping++;
          const [bx, bz] = placeOf(awakeKeys[index]!);
          tile.tile.x = bx;
          tile.tile.y = bz;
          tile.slot = terrain.poolOf(bx, bz);
        }
        for (let index = 0; index < high; index++) {
          if (!ready[index]) continue;
          const tile = farTiles[index]!;
          const { x: bx, y: bz } = tile.tile;
          tile.edited = terrain.touched(bx, bz) ? EDITED : 0;
          for (let side = 0; side < SIDE_OFFSETS.length; side++) {
            const [dx, dz] = SIDE_OFFSETS[side]!;
            readPast(bx + dx, bz + dz);
            tile.sides[side] = past.code;
            tile.slots[side] = past.slot;
            if (terrain.touched(bx + dx, bz + dz)) tile.edited |= 1 << side;
          }
        }
        farTiles.forEach((tile, index) => {
          const at = index * AWAKE_WORDS;
          farWords[at + TILE_AT] = tile.tile.x;
          farWords[at + TILE_AT + 1] = tile.tile.y;
          farWords[at + SLOT_AT] = tile.slot;
          farWords[at + FRESH_AT] = tile.fresh;
          farWords.set(tile.sides, at + SIDES_AT);
          farWords.set(tile.slots, at + SLOTS_AT);
          farWords[at + EDITED_AT] = tile.edited;
        });
        sendChanged(far.buffer, farWords, farSent);
        for (let n = 0; n < AROUND * AROUND; n++) {
          const bx = nowX + (n % AROUND) - 1;
          const bz = nowZ + Math.floor(n / AROUND) - 1;
          readPast(bx, bz);
          ringWords[n * CODE_WORDS] = past.code === WINDOW ? ASLEEP : past.code;
          ringWords[n * CODE_WORDS + 1] = past.slot;
          ringWords[n * CODE_WORDS + 2] = terrain.touched(bx, bz) ? 1 : 0;
        }
        ringWords[RING_EDITED] = ringWords[RING_EDITED + 1] = 0;
        for (let n = 0; n < TILES * TILES; n++) if (terrain.touched(nowX + (n % TILES), nowZ + Math.floor(n / TILES))) ringWords[RING_EDITED + (n >>> 5)]! |= 1 << (n & 31);
        sendChanged(ringed.buffer, ringWords, ringSent);
        stats.awake = awakeOf.size;
        stats.stepping = stepping;
        farChanged = false;
      }
      // A pour runs, and its clock with it, only while every column its water reaches is stepped: a
      // tile past the window waiting for an entry or a slot holds it back, so it owes nothing
      if (due > 0) {
        pouring.length = 0;
        for (const pour of running) {
          let stepped = true;
          sourcedTiles(pour, (bx, bz) => {
            const index = awakeOf.get(tileKey(bx, bz));
            if (!inWindow(bx, bz) && (index === undefined || !ready[index] || farTiles[index]!.slot === SHUT)) stepped = false;
          });
          pour.held = stepped ? 0 : pour.held + due * sim.step;
          if (stepped && (pour.left -= due * sim.step) >= 0) pouring.push(pour);
        }
        for (let n = running.length - 1; n >= 0; n--) {
          const pour = running[n]!;
          if (pour.left >= 0 && pour.held < WAITS) continue;
          running.splice(n, 1);
          if (pour.left >= 0) pour.dropped?.();
          else pour.ended?.();
        }
        pourUpload.count = pouring.length;
        for (let n = 0; n < POURS; n++) {
          const pour = pouring[n];
          const item = pourUpload.items[n]!;
          item.at.x = pour?.at[0] ?? 0;
          item.at.y = pour?.at[1] ?? 0;
          item.reach = pour?.reach ?? 0;
          item.water = pour?.water ?? 0;
          item.lava = pour?.lava ?? 0;
          item.hot = pour?.hot ? 1 : 0;
          item.y = pour?.y ?? 0;
          item.top = pour?.top ?? 0;
        }
        pours.write(pourUpload);
      }
      // Tiles whose water moved, and those given a slot, write all of it there for the levels to lay
      let writing = 0;
      for (const key of writes) {
        const [tx, tz] = placeOf(key);
        const slot = terrain.claimedOf(tx, tz);
        if (slot < 0 || !inWindow(tx, tz)) continue;
        const tile = stored[writing++]!;
        tile.x = tx;
        tile.y = tz;
        tile.z = slot;
        terrain.watered(tx, tz);
      }
      writes.clear();
      if (writing > 0) storing.write(stored);
      const priming = farTiles.some((tile) => tile.fresh !== 0);
      const packing = !copied && frame.time - packetAt >= PACKET;
      // The volume filled again or was edited: the spaces are listed anew into the other half
      const relisting = terrain.raised !== raised;
      raised = terrain.raised;
      if (relisting) root.unwrap(frame.encoder).clearBuffer(root.unwrap(shelfDraws), 16, 8);
      const pass = frame.encoder.beginComputePass();
      if (moved) admit.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
      if (relisting) {
        want.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
        remap.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
      }
      // During the post-move window, the classification stays valid until level 0 changes.
      if (seaFrames > 0) {
        if (moved || mapChanged) seaRing.with(pass).dispatchWorkgroups(AROUND * AROUND);
        seaFrames--;
      }
      if (priming && high > 0) prime.with(pass).dispatchWorkgroups(high);
      // The far tiles step beside the window's, each reading the other's flows across their faces
      for (let n = 0; n < due; n++) {
        flow.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
        if (high > 0) farFlow.with(pass).dispatchWorkgroups(high);
        accept.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
        if (high > 0) farAccept.with(pass).dispatchWorkgroups(high);
        move.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
        if (high > 0) farMove.with(pass).dispatchWorkgroups(high);
      }
      if (priming) for (const tile of farTiles) tile.fresh = 0;
      if (writing > 0) store.with(pass).dispatchWorkgroups(writing);
      if (packing) differ.with(pass).dispatchWorkgroups(TILES * TILES);
      probe.with(pass).dispatchWorkgroups(1);
      pass.end();
      // A packet copies the activity out and clears it, with the next read waiting for the last
      if (packing) {
        const raw = root.unwrap(frame.encoder);
        raw.copyBufferToBuffer(root.unwrap(activities), 0, root.unwrap(packets), 0, ACTIVITY * 4);
        raw.clearBuffer(root.unwrap(activities));
        copied = filling;
        filling = { generations: generations.slice(), moves };
        packetAt = frame.time;
        activityReader.request();
      }
      eventReader.capture(frame);
      depthReader.capture(frame);
      activityReader.capture(frame);
      probeReader.request();
      probeReader.capture(frame);
    },

    initAsync: () => Promise.all([admit, want, remap, flow, accept, move, store, differ, probe, prime, seaRing, farFlow, farAccept, farMove].map((kernel) => kernel.initAsync())),

    destroy() {
      for (const made of [cells, shelfDraws, events, pours, depths, keeps, probes, middles, warmth, farFlows, activities, packets, ringSeas, eventReader, depthReader, probeReader, activityReader]) made.destroy();
    },
  };
}

export type Fluid = ReturnType<typeof create>;
