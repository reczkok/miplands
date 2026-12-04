import { bindings, cameras, clock, materials, passes, readback, shading, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuMutable, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { sequence } from './blasts.ts';
import { Edge, edgeOf, FILM, riseOf, WET } from './edges.ts';
import { placeOf, SIDE, SIDE_OFFSETS, SIDE_SHIFT, SIDES, tileKey } from './bricks.ts';
import { Kind, LEVEL, SEA, STOREYS, VOLUME } from './cells.ts';
import { columnAt as generatedColumn, heightOf, OPEN, openCellOf, stillOf, surfaceOf, UNBLASTED, volcanoNear, wetOf } from './land.ts';
import { BANKED, create as createLake, find as findLake, type Lake } from './lakes.ts';
import { topOf } from './runs.ts';
import { Flows, remapOver } from './interval-remap.ts';
import { Lava, openToWater, packFloors, seaColumn, WINDOW_SPACES, WINDOW_TILES } from './pools.ts';
import { WATER } from './reach.ts';
import { AWAKE, HANDLES, MARGIN, RESTS, settledIn, SKY, SPAN, WATERS, type Terrain } from './terrain.ts';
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
const SPRAY_HALF = std.pack2x16float(d.vec2f(0, 0.5)) >>> 16;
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
export const RING = 4096;
/** What `reserve` returns where the ring has no room. */
export const NO_ROOM = 0xffffffff;
/** The side of the tiles lava's pools are counted in, in columns. */
const TILE = 16;
/** The side of the square of columns about the player read back every frame, in columns. */
const PROBED = 8;
/** The side of the square of columns whose spaces at the player's height are read back. */
const BODY_PROBED = 3;
const DRIFT_OFFSET = 1 + PROBED * PROBED;
const BODY_OFFSET = DRIFT_OFFSET + (PROBED * PROBED) / 2;
/** Pours running at once. */
const POURS = 16;

const LAKED = 1;
const HEATED = 2;
const BURNT = 4;
/** A slot that holds a column, not the empty one it starts with. */
const OWNED = 8;
/** A column come into the window whose other spaces have not yet taken its tile's records' water. */
const ARRIVED = 16;
/** The upper flag bits remember the volume floor this column's spaces were projected into. */
const SLICE_SHIFT = 5;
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
  reproject: d.vec2u,
  versions: d.arrayOf(d.vec4u, (TILES * TILES) / 4),
  slots: d.arrayOf(d.vec4u, (2 * TILES * TILES) / 4),
  /** The awake index each tile of this window had as it came in, or `SHUT`. */
  awake: d.arrayOf(d.vec4u, (TILES * TILES) / 4),
  /** The awake index each tile of the old window that left it woke to, for its columns' flows, or `SHUT`. */
  leaving: d.arrayOf(d.vec4u, (TILES * TILES) / 4),
});
/** Tiles of the window whose water moved or that took a slot, to write into their slots: each one's least column over 16 and its slot. */
const Stored = d.arrayOf(d.vec4i, TILES * TILES);
/** The kinds of face past a column, in the high byte above its awake index. */
export const FACE = { sealed: 0, tile: 1, window: 2, sea: 3, held: 4, lake: 5 } as const;
const FACE_SHIFT = 24;

export const faceKind = (code: number) => {
  'use gpu';
  return d.u32(code) >>> FACE_SHIFT;
};
export const faceIndex = (code: number) => {
  'use gpu';
  return d.u32(code) & 0xffffff;
};
export const tileFace = (index: number) => {
  'use gpu';
  return (d.u32(FACE.tile) << FACE_SHIFT) | d.u32(index);
};
/**
 * An awake tile: where it is, its water's slot in the pools, or `SHUT` where the index is free,
 * whether its flows need clearing, what lies past its sides, and the slot of the water past each
 * side that is not awake, or `SHUT` where that water is the generator's.
 */
const Awake = d.struct({ tile: d.vec2i, slot: d.u32, fresh: d.u32, sides: d.vec4u, slots: d.vec4u, edited: d.u32, generation: d.u32 });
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
  codes: d.arrayOf(d.vec4u, AROUND * AROUND),
  /** A bit for each tile of the window whose land was edited. */
  edited: d.vec2u,
  slotted: d.vec2u,
  capped: d.u32,
});
/** Words of the window's ring of activity bits, a bit a tile about it. */
const RINGED = Math.ceil((AROUND * AROUND) / 32);
/**
 * Words of activity, kept by the steps until a packet copies them out: two for each awake tile,
 * the depth its columns moved, summed step by step in millionths of a cell, and its marks, then
 * the window's ring.
 */
const ACTIVITY = AWAKE * 2 + RINGED + 6 + AWAKE * 3;
/** Where the window's tiles' bits begin in the activity: those whose water is not at rest, then those that hold water. */
const WINDOWED = AWAKE * 2 + RINGED;
/**
 * Where each awake tile's levels begin in the activity, three words a tile in 1024ths of a cell:
 * its highest wet surface, then `LEVELLED_TOP` less its lowest wet surface and its lowest dry
 * bed, each the most the steps saw, 0 where none was.
 */
const LEVELLED = WINDOWED + 6;
const LEVELLED_TOP = 4096;
/** How far apart a tile's wet surfaces may stand for its water to settle at one level. */
const FLAT = 0.05;
const MILLIONTHS = 1e6;
/** Marks: a bit for each side whose closed face has a head past it, then that water crosses a face fast. */
const FLOWING = 16;
/** A mark of a tile whose water is not at rest, as the generator left it. */
const DIFFERS = 32;
/** A mark of a tile with water in a space over a column's ground. */
const SPACED = 64;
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
  /** The ground of the live slice, updated with its shelves. */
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
  /** The lava's surface when the step's water flows were proposed. */
  bottom: d.f32,
  rest: d.f32,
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
const SPACES = WINDOW_SPACES;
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
/**
 * The events told so far, the times a column waited for room, the first slot refused since the
 * last probe, `NO_ROOM` if none, and the ring the events go round.
 */
export const Events = d.struct({ written: d.atomic(d.u32), waited: d.atomic(d.u32), cut: d.atomic(d.u32), items: d.arrayOf(d.vec4i, RING) });

/**
 * Taking slots in the ring `told` holds for the CPU, which has heard of the first `heard` events.
 *
 * Safari 27.2 fails to compile any shader that calls `atomicCompareExchangeWeak` on OS 27's Metal
 * compiler, so a take only adds. A refused take keeps its slots until `settle` gives them back:
 * every take after it is refused too, so the slots taken lie in one row up to `cut`.
 */
export function ringOf(told: TgpuMutable<typeof Events>, heard: TgpuUniform<d.U32>) {
  return {
    /** Takes `count` slots in a row, the first's number, or `NO_ROOM` where they would reach an event the CPU has not heard of yet. */
    reserve: (count: number) => {
      'use gpu';
      const first = std.atomicAdd(told.$.written, count);
      if (first + count - heard.$ <= RING) return first;
      std.atomicMin(told.$.cut, first);
      std.atomicAdd(told.$.waited, 1);
      return d.u32(NO_ROOM);
    },
    /** Gives back the slots refused since it last ran, from one thread after the takes. */
    settle: () => {
      'use gpu';
      const cut = std.atomicExchange(told.$.cut, NO_ROOM);
      if (cut !== NO_ROOM) std.atomicStore(told.$.written, cut);
    },
  };
}
/**
 * Water or lava poured on the columns within `reach` of a column, in cells a second each; lava
 * only on hot rock when `hot`. The water goes into the open space of each column at height `y`.
 * Water with a `top` over 0 tops the ground's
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

const fastestOf = (flows: d.v4f) => {
  'use gpu';
  const speed = std.abs(flows);
  return std.max(std.max(speed.x, speed.y), std.max(speed.z, speed.w));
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
  standingOf: (column: Column, at: number, k: number) => d.v3f,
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
    const out = along(outOf(column, at, k), side);
    if (out === 0) return d.f32(0);
    const gap = gapOf(column, at, k, false);
    const count = countOf(there);
    let sent = d.f32(0);
    for (let j = d.u32(0); j <= count; j++) {
      const share = shareOf(gap, there, beside, count, j);
      if (share > 0) sent += out * share * scaleOf(there, beside, j);
    }
    return sent;
  };
  const comingOf = (column: Column, at: number, k: number, side: number, there: Column, beside: number, scale: number, churn: boolean) => {
    'use gpu';
    const own = countOf(column);
    const count = countOf(there);
    const space = gapOf(column, at, k, false);
    let coming = d.vec2f();
    for (let j = d.u32(0); j <= count; j++) {
      const out = along(outOf(there, beside, j), side ^ 1);
      if (out === 0) continue;
      const gap = gapOf(there, beside, j, false);
      const share = shareOf(gap, column, at, own, k);
      if (share <= 0) continue;
      const inflow = out * share * scale;
      coming.x += inflow;
      if (churn && gap.x > space.z) {
        coming.y += (inflow / deepOf(gap, space)) * std.max(gap.z - space.z - CHURNS.drop, 0);
      }
    }
    return coming;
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
      const gap = standingOf(column, at, k);
      if (weightOf(floor, ceiling, top, gap) < 0) continue;
      meets = 1;
      fall = std.max(fall, top - gap.z);
    }
    return d.vec2f(fall, meets);
  };

  /** The interval containing `y`: -1 for solid, 0 for ground, then each other space. */
  const intervalAt = (column: Column, at: number, y: number) => {
    'use gpu';
    const count = countOf(column);
    for (let k = d.u32(0); k <= count; k++) {
      const gap = gapOf(column, at, k, false);
      if (gap.x <= y && y < gap.y) return d.i32(k);
    }
    return d.i32(-1);
  };

  return { sentOf, comingOf, fallOf, intervalAt };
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
/** A quad's two triangles: split along the diagonal from its +x corner to its +z corner, then along the one from its own corner to its far corner. */
const QUAD = tgpu.const(
  d.arrayOf(d.vec2i, 12),
  [...QUAD_CORNERS, [0, 0], [0, 1], [1, 1], [0, 0], [1, 1], [1, 0]].map(([x, z]) => d.vec2i(x!, z!)),
);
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
/**
 * The churn the sea reads for water `white` with falling water's air, from 0 to 1: none at 0, and
 * as far across the span the sea whitens churned water over, smoothly, as whitens it that much.
 */
export const foamChurn = (white: number) => {
  'use gpu';
  const across = 0.5 - std.sin(std.asin(1 - 2 * std.saturate(white)) / 3);
  return std.select(d.f32(0), 0.3 + 2.2 * across, white > 0);
};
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
  ended?: () => unknown;
}

type Grant =
  | { kind: 'granted' }
  | { kind: 'blocked'; reason: 'window capacity' | 'queued' | 'bed pending' }
  | { kind: 'ended' };

/** A pour the CPU keeps running for a while. */
interface Running {
  at: [number, number];
  reach: number;
  water: number;
  lava: number;
  hot: boolean;
  top: number;
  left: number;
  share: number;
  y: number;
  ended?: () => unknown;
}

/**
 * The seconds of water a step runs, its share of a `STEP`, and how far the frame lies past the
 * last step towards the next, which the drawings blend the last two steps' depths by.
 */
const Pace = d.struct({ step: d.f32, share: d.f32, alpha: d.f32, lake: d.f32 });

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
  const pace = { step: sim.step, share: 1 / steps, alpha: 0, lake: LEVEL };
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
  events.patch({ cut: NO_ROOM });
  /** How many events the CPU has heard of: the ring holds `RING` past them. */
  const heard = root.createUniform(d.u32);
  const pours = root.createBuffer(Pours).$usage('storage');
  // Water, lava, packed melt and churn, and floor by slot. The last row is the corner and listing flag.
  const depths = root.createBuffer(d.arrayOf(d.vec4u, VOLUME * VOLUME + 1)).$usage('storage');
  const cell = cells.as('mutable');
  const held = cells.as('readonly');
  const told = events.as('mutable');
  const { reserve, settle } = ringOf(told, heard);
  const poured = pours.as('readonly');
  const depth = depths.as('mutable');
  // The probe corner, ground depths and drift, then the intervals at and above the player's height
  // and their two drifts, three rows per column of the smaller square.
  const probeAt = root.createUniform(d.struct({ column: d.vec2i, height: d.f32 }));
  const probes = root.createBuffer(d.arrayOf(d.vec4f, BODY_OFFSET + BODY_PROBED * BODY_PROBED * 3)).$usage('storage');
  const probed = probes.as('mutable');
  const grounds = terrain.grounds.as('readonly');
  const map = terrain.maps.as('readonly');
  const stills = terrain.stills.as('readonly');
  const pool = terrain.pools.as('mutable');
  const settled = settledIn(pool);
  const tiled = root.createUniform(Tiles);
  const storing = root.createUniform(Stored);
  const handing = root.createUniform(Stored);
  const handGenerations = root.createUniform(d.arrayOf(d.vec4u, WINDOW_TILES / 4));
  const handBlock = tgpu.workgroupVar(d.vec2u);
  const handWet = tgpu.workgroupVar(d.atomic(d.u32));
  const handReady = tgpu.workgroupVar(d.u32);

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
  /** The activity as a packet copied it out, then the lake's bank, for the CPU to read back. */
  const packets = root.createBuffer(d.arrayOf(d.u32, ACTIVITY + 2));
  const BANK_AT = d.memoryLayoutOf(terrain.pools.dataType, (pools) => pools.banked).offset;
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
  const levelled = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), 3));
  /** Water a workgroup's columns sent to a lake's reservoir at a step, in `BANKED.faces` units, wrapping. */
  const banking = tgpu.workgroupVar(d.atomic(d.u32));
  /** The water `flux` sends to a lake's reservoir across the sides `lake` marks in a step, in `BANKED.faces` units as a u32 that wraps. */
  const bankedOf = (flux: d.v4f, lake: d.v4f) => {
    'use gpu';
    return d.u32(d.i32(std.round(std.dot(flux, lake) * paced.$.step * BANKED.faces)));
  };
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
  const writeDepth = (slot: number, water: number, lava: number, melt: number, churn: number, floor: number) => {
    'use gpu';
    depth.$[slot] = d.vec4u(std.bitcastF32toU32(d.vec2f(water, lava)), std.pack2x16float(d.vec2f(melt, churn)), std.bitcastF32toU32(floor));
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
  const landGroundAt = (local: d.v2i) => {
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

  /**
   * The water at rest over a column of the window, as the generator left it: its still water over
   * its land as generated and shaped, before any edit, and the lava, as the slot's bed writes it.
   */
  const restAt = (local: d.v2i, lava: number) => {
    'use gpu';
    const top = stills.$[mapped(local)];
    const base = d.f32(heightOf(stills.$[SPAN * SPAN + mapped(local)]));
    return std.select(d.f32(0), std.max(stillOf(top) - base - lava, 0), top > 0);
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
  function windowSpaces(cells: typeof cell | typeof held) {
    const gapOf = (slot: number, ground: number, k: number, now: boolean) => {
      'use gpu';
      if (k === 0) {
        const column = cells.$.columns[slot];
        if (!now) return d.vec3f(column.bottom, column.ceiling, column.top);
        const floor = ground + column.lava;
        return d.vec3f(floor, column.ceiling, floor + column.water);
      }
      const space = Space(cells.$.spaces[firstOf(cells.$.columns[slot].shelves) + d.u32(k) - 1]);
      return d.vec3f(space.floor, space.ceiling, std.select(space.top, space.floor + space.water, now));
    };
    const count = (slot: number) => {
      'use gpu';
      return countOf(cells.$.columns[slot].shelves);
    };
    const out = (slot: number, _ground: number, k: number) => {
      'use gpu';
      if (k === 0) return d.vec4f(cells.$.columns[slot].waterOut);
      return d.vec4f(cells.$.spaces[firstOf(cells.$.columns[slot].shelves) + d.u32(k) - 1].out);
    };
    const scale = (slot: number, _ground: number, k: number) => {
      'use gpu';
      if (k === 0) return cells.$.columns[slot].scale;
      return cells.$.spaces[firstOf(cells.$.columns[slot].shelves) + d.u32(k) - 1].scale;
    };
    const standing = (slot: number, ground: number, k: number) => {
      'use gpu';
      return gapOf(slot, ground, k, true);
    };
    return { count, gap: gapOf, out, scale, standing };
  }
  const window = windowSpaces(cell);
  const readonlyWindow = windowSpaces(held);
  const gapOf = window.gap;
  const windowCount = window.count;
  const openGap = (slot: number, ground: number, k: number, now: boolean) => {
    'use gpu';
    const gap = window.gap(slot, ground, k, now);
    // Source outlets name terrain cells. Lava can occupy the bottom of that same open space.
    if (k === 0) return d.vec3f(ground, gap.yz);
    return d.vec3f(gap);
  };
  const { intervalAt } = spaceFlows(window.count, openGap, window.out, window.scale, window.standing);
  const windowFlows = spaceFlows(window.count, window.gap, window.out, window.scale, window.standing);
  /** How far the water and lava of the column at `slot` rose at the last step. */
  const roseOf = (slot: number) => {
    'use gpu';
    return cell.$.columns[slot].water + cell.$.columns[slot].lava - cell.$.columns[slot].before.x - cell.$.columns[slot].before.y;
  };
  /**
   * An awake tile's column, by the tile's index and the column's place in it: the index, its
   * slot, the slot's block of records and the column's entry there.
   */
  const farColumnIn = (index: number, slot: number, at: number) => {
    'use gpu';
    const block = records.blockOf(slot);
    const entry = records.entryOf(block, at);
    return d.vec4u(index, slot, records.firstIn(block, entry.x), entry.y);
  };
  const farColumnOf = (index: number, at: number) => {
    'use gpu';
    return farColumnIn(index, far.$.tiles[index].slot, at);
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
    const record = records.atRecord(column.z, d.u32(k) - 1);
    const floor = records.floorOf(record);
    return d.vec3f(floor, records.ceilingOf(record), std.select(records.valueOf(record, 2), floor + records.valueOf(record, 1), now));
  };
  // Proposals need current depths only. The window proposal kernel has eight storage bindings.
  const farStanding = (column: d.v4u, at: number, k: number) => {
    'use gpu';
    if (k === 0) {
      const floor = bed.$[column.x * COLUMNS + at];
      return d.vec3f(floor, records.roofIn(column.w), floor + pool.$.depths[column.y * COLUMNS + at]);
    }
    const record = records.atRecord(column.z, d.u32(k) - 1);
    const floor = records.floorOf(record);
    return d.vec3f(floor, records.ceilingOf(record), floor + records.valueOf(record, 1));
  };
  /** The flows space `k` of an awake tile's column would send, and the share of what comes into it that it takes. */
  const farOutOf = (column: d.v4u, at: number, k: number) => {
    'use gpu';
    if (k === 0) return d.vec4f(flowed.$[column.x * COLUMNS + at]);
    return records.flowsOf(records.atRecord(column.z, d.u32(k) - 1), 4);
  };
  const farScaleOf = (column: d.v4u, at: number, k: number) => {
    'use gpu';
    if (k === 0) return flowed.$[SET + column.x * COLUMNS + at].y;
    return records.valueOf(records.atRecord(column.z, d.u32(k) - 1), 3);
  };
  const farCount = (column: d.v4u) => {
    'use gpu';
    return records.countIn(column.w);
  };
  // An interval address holds the column's storage address and its ground or lane.
  // AWAKE is outside the index range of every awake tile, so it tags a window column.
  const FlowColumn = d.struct({ address: d.vec4u, ground: d.f32, lane: d.u32 });
  const windowColumn = (slot: number, ground: number) => {
    'use gpu';
    return FlowColumn({ address: d.vec4u(AWAKE, slot, 0, 0), ground, lane: 0 });
  };
  const awakeColumn = (address: d.v4u, lane: number) => {
    'use gpu';
    return FlowColumn({ address, ground: 0, lane });
  };
  function flowOver(near: ReturnType<typeof windowSpaces>) {
    const count = (column: d.Infer<typeof FlowColumn>) => {
      'use gpu';
      if (column.address.x === AWAKE) return near.count(column.address.y);
      return farCount(column.address);
    };
    const gap = (column: d.Infer<typeof FlowColumn>, _at: number, k: number, now: boolean) => {
      'use gpu';
      if (column.address.x === AWAKE) return near.gap(column.address.y, column.ground, k, now);
      return farGapOf(column.address, column.lane, k, now);
    };
    const out = (column: d.Infer<typeof FlowColumn>, _at: number, k: number) => {
      'use gpu';
      if (column.address.x === AWAKE) return near.out(column.address.y, column.ground, k);
      return farOutOf(column.address, column.lane, k);
    };
    const scale = (column: d.Infer<typeof FlowColumn>, _at: number, k: number) => {
      'use gpu';
      if (column.address.x === AWAKE) return near.scale(column.address.y, column.ground, k);
      return farScaleOf(column.address, column.lane, k);
    };
    const standing = (column: d.Infer<typeof FlowColumn>, _at: number, k: number) => {
      'use gpu';
      if (column.address.x === AWAKE) return near.standing(column.address.y, column.ground, k);
      return farStanding(column.address, column.lane, k);
    };
    return spaceFlows(count, gap, out, scale, standing);
  }
  const { fallOf, sentOf, comingOf } = flowOver(window);
  const { fallOf: farFallOf, sentOf: farSentOf, comingOf: farComingOf } = flowOver(readonlyWindow);
  const liveFace = (face: number, generation: number) => {
    'use gpu';
    if (faceKind(face) === FACE.tile && pool.$.status[faceIndex(face)].x !== generation) return d.u32(FACE.held << FACE_SHIFT);
    return d.u32(face);
  };
  const hasBed = (index: number, me: d.Infer<typeof Awake>) => {
    'use gpu';
    return me.slot !== SHUT && pool.$.status[index].x === me.generation;
  };
  const bedReady = tgpu.workgroupVar(d.u32);
  const groupHasBed = (index: number, lid: number, me: d.Infer<typeof Awake>) => {
    'use gpu';
    if (lid === 0) bedReady.$ = d.u32(hasBed(index, me));
    return std.workgroupUniformLoad(bedReady.$) !== 0;
  };
  const unbacked = (local: d.v2i) => {
    'use gpu';
    if (ringed.$.capped === 0) return false;
    const tile = std.bitShiftRight(local, d.vec2u(SIDE_SHIFT));
    const index = d.u32(tile.y * TILES + tile.x);
    return ((ringed.$.slotted[index >>> 5] >>> (index & 31)) & 1) === 0;
  };
  const nearFace = (column: d.v2i, local: d.v2i) => {
    'use gpu';
    if (within(local)) {
      if (unbacked(local)) return d.vec3u(FACE.sealed, 0, 0);
      return d.vec3u(FACE.window, slotOf(column), 0);
    }
    const past = ringed.$.codes[ringAt(column)];
    const face = liveFace(past.x, past.w);
    return d.vec3u(faceKind(face), faceIndex(face), past.y);
  };
  const nearBeside = (column: d.v2i, face: d.v3u) => {
    'use gpu';
    if (face.x === FACE.window) return windowColumn(face.y, cell.$.columns[face.y].seen);
    const lane = inTile(column);
    return awakeColumn(farColumnIn(face.y, face.z, lane), lane);
  };
  const awakeFace = (me: d.Infer<typeof Awake>, index: number, next: d.v2i, side: number) => {
    'use gpu';
    const inside = next.x >= 0 && next.y >= 0 && next.x < SIDE && next.y < SIDE;
    if (inside) return tileFace(index);
    const face = me.sides[side];
    if (faceKind(face) === FACE.window) {
      const local = me.tile * SIDE + next - cornerOf();
      if (unbacked(local)) return d.u32(FACE.sealed << FACE_SHIFT);
    }
    if (faceKind(face) !== FACE.tile) return d.u32(face);
    return liveFace(face, far.$.tiles[faceIndex(face)].generation);
  };
  const awakeBeside = (column: d.v2i, face: number) => {
    'use gpu';
    if (faceKind(face) === FACE.window) return windowColumn(slotOf(column), held.$.columns[slotOf(column)].seen);
    const lane = inTile(column);
    return awakeColumn(farColumnOf(faceIndex(face), lane), lane);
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

  const Before = d.struct({
    ground: d.vec2f, first: d.u32, count: d.u32, memory: Flows,
    /** The arriving tile's first record in this column, and the live slice's floor. */
    records: d.u32, slice: d.f32,
  });
  const windowBefore = {
    read: (before: d.Infer<typeof Before>, k: number) => {
      'use gpu';
      if (k === 0) return d.vec2f(before.ground);
      if (k <= before.count) {
        const space = cell.$.spaces[before.first + k - 1];
        return d.vec2f(space.floor, space.water);
      }
      const record = records.atRecord(before.records, k - before.count - 1);
      const floor = records.floorOf(record);
      // The tile's other storeys keep their water in the slot.
      if (floor < before.slice || floor >= before.slice + STOREYS) return d.vec2f(-1, 0);
      const water = records.valueOf(record, 1);
      records.setValue(record, 1, 0);
      return d.vec2f(floor, water);
    },
    flows: (before: d.Infer<typeof Before>, k: number) => {
      'use gpu';
      if (k === 0) return Flows(before.memory);
      if (k <= before.count) {
        const space = cell.$.spaces[before.first + k - 1];
        return Flows({ out: space.out, kept: space.kept });
      }
      const record = records.atRecord(before.records, k - before.count - 1);
      return Flows({ out: records.flowsOf(record, 4), kept: records.flowsOf(record, 8) });
    },
  };
  const After = d.struct({ slot: d.u32, first: d.u32, floor: d.f32, ceiling: d.f32, lava: d.f32 });
  const windowAfter = {
    read: (after: d.Infer<typeof After>, k: number) => {
      'use gpu';
      if (k === 0) return d.vec4f(after.floor, after.ceiling, cell.$.columns[after.slot].water, after.lava);
      const space = cell.$.spaces[after.first + k - 1];
      return d.vec4f(space.floor, space.ceiling, space.water, 0);
    },
    setDepth: (after: d.Infer<typeof After>, k: number, water: number) => {
      'use gpu';
      if (k === 0) cell.$.columns[after.slot].water = water;
      else {
        const space = cell.$.spaces[after.first + k - 1];
        space.water = water;
        space.top = space.floor + water;
      }
    },
    setFlows: (after: d.Infer<typeof After>, k: number, memory: d.Infer<typeof Flows>) => {
      'use gpu';
      if (k === 0) {
        cell.$.columns[after.slot].waterOut = d.vec4f(memory.out);
        cell.$.columns[after.slot].kept = d.vec4f(memory.kept);
      } else {
        cell.$.spaces[after.first + k - 1].out = d.vec4f(memory.out);
        cell.$.spaces[after.first + k - 1].kept = d.vec4f(memory.kept);
      }
    },
  };
  const remapWindow = remapOver(windowBefore, windowAfter);
  const remapDeparture = remapOver(windowBefore, { read: records.read, setDepth: records.setDepth, setFlows: records.setMemory });

  const readySlice = (column: d.v2i, local: d.v2i) => {
    'use gpu';
    const tile = std.bitShiftRight(local, d.vec2u(SIDE_SHIFT));
    const index = d.u32(tile.y * TILES + tile.x);
    const expected = tiled.$.versions[index >>> 2][index & 3];
    if (expected === 0) return true;
    const slot = poolOf(column, tiled.$.after, 1);
    return slot !== SHUT && pool.$.geometry[slot] === expected;
  };

  /** Confirms rest against both the departing columns and the tile’s cold intervals. */
  const hand = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const job = handing.$[wid.x];
      const slot = d.u32(job.z);
      const local = d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const column = job.xy * SIDE + local;
      const source = held.$.columns[slotOf(column)];
      if (job.w === 0) {
        const first = job.xy * SIDE;
        if (lid === 0) {
          handReady.$ = d.u32((source.flags >>> SLICE_SHIFT) !== d.u32(terrain.where.$.floor) &&
            readySlice(first, first - cornerOf()));
        }
        if (std.workgroupUniformLoad(handReady.$) === 0) return;
      }
      if ((lid & 1) === 0 && pool.$.geometry[slot] === 0) {
        const beside = held.$.columns[slotOf(column + d.vec2i(1, 0))].seen;
        pool.$.floors[(slot * COLUMNS + lid) >>> 1] = packFloors(source.seen, beside);
      }
      if (std.abs(source.water - source.rest) > WET) std.atomicOr(handWet.$, 1);
      if (source.lava > 0 || source.rock > 0) std.atomicOr(handWet.$, 4);
      const first = records.blockOf(slot);
      if ((job.w & 2) !== 0) {
        const entry = records.entryOf(first, lid);
        const start = records.firstIn(first, entry.x);
        for (let k = d.u32(0); k < records.countIn(entry.y); k++) {
          const record = records.atRecord(start, k);
          if (!records.windowCopy(record) && records.valueOf(record, 1) > 0) std.atomicOr(handWet.$, 1);
        }
        for (let k = d.u32(0); k < countOf(source.shelves); k++) {
          if (held.$.spaces[firstOf(source.shelves) + k].water > 0) std.atomicOr(handWet.$, 1);
        }
      }
      std.workgroupBarrier();
      const wet = std.atomicLoad(handWet.$);
      if (lid === 0) {
        let block = first;
        const discarded = block !== 0 && (job.w & 2) !== 0 && (wet & 1) === 0;
        if (discarded) {
          records.store.give(block);
          records.publish(slot, d.u32(0));
          pool.$.geometry[slot] = 0;
          block = 0;
        }
        let lava = pool.$.lava[slot];
        if ((wet & 4) !== 0) {
          if (lava === 0) lava = records.store.take(d.u32(1));
        } else {
          records.store.give(lava);
          lava = 0;
        }
        pool.$.lava[slot] = lava;
        handBlock.$ = d.vec2u(block, lava);
        if ((job.w & 1) !== 0) {
          const pages = records.store.count(block);
          const flags = (wet & 5) | (d.u32(discarded) << 3);
          pool.$.confirmed[slot] = d.vec2u(handGenerations.$[wid.x >>> 2][wid.x & 3], flags | (pages << 4));
        }
      }
      const allocated = std.workgroupUniformLoad(handBlock.$);
      if (allocated.y !== 0) records.setLava(allocated.y, lid, Lava({
        depth: source.lava, melt: source.melt, melted: source.melted, embers: source.embers,
        rock: source.rock, built: source.built, heat: source.heat, glow: source.glow,
        out: source.lavaOut, before: source.before.y, flags: source.flags,
      }));
    }),
  });
  /**
   * Takes each slot whose column left the window for the one that came in: the column leaving
   * writes its water into its tile's slot in the pools, if it has one, and the column coming in
   * takes its tile's, or else the generator's still water over the land as it was.
   */
  const admit = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x === 0 && id.y === 0) depth.$[VOLUME * VOLUME] = d.vec4u(d.vec2u(cornerOf()), 0, 0);
      const thread = threadOf(id);
      const slot = id.y * VOLUME + id.x;
      const leaving = Cell(cell.$.columns[slot]);
      const tile = std.bitShiftRight(thread.xy, d.vec2u(SIDE_SHIFT)) - tiled.$.after;
      const n = d.u32(tile.y * TILES + tile.x);
      const same = std.all(std.eq(leaving.owner, thread.xy));
      const floor = d.u32(terrain.where.$.floor);
      const reproject = ((tiled.$.reproject[n >>> 5] >>> (n & 31)) & 1) !== 0 &&
        (leaving.flags >>> SLICE_SHIFT) !== floor && readySlice(thread.xy, thread.zw);
      const active = !unbacked(thread.zw);
      if (same && !reproject && active === ((leaving.flags & OWNED) !== 0)) return;
      if ((leaving.flags & OWNED) !== 0) {
        const out = poolOf(leaving.owner, tiled.$.before, 0);
        if (out !== SHUT) {
          const at = inTile(leaving.owner);
          const block = records.blockOf(out);
          const entry = records.entryOf(block, at);
          const first = records.firstIn(block, entry.x);
          const count = countOf(leaving.shelves);
          for (let k = d.u32(0); k < records.countIn(entry.y); k++) records.clearCopy(records.atRecord(first, k));
          const area = records.Column({
            depth: out * COLUMNS + at, first, floor: leaving.seen, roof: records.roofIn(entry.y),
          });
          if (at === 0) pool.$.written[out] = 1;
          records.setDepth(area, d.u32(0), d.f32(0));
          remapDeparture(Before({
            ground: d.vec2f(leaving.seen, leaving.water),
            first: firstOf(leaving.shelves),
            count,
            memory: Flows({ out: leaving.waterOut, kept: leaving.kept }),
            records: 0,
            slice: 0,
          }), count, area, records.countIn(entry.y));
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
      const ground = landGroundAt(thread.zw);
      const off = volcanoNear(d.vec2f(thread.xy) + 0.5);
      let flags = std.select(d.u32(0), d.u32(OWNED | ARRIVED), active);
      if (off < HOT) flags |= HEATED;
      if (off < LAKE.reach) flags |= LAKED;
      const into = poolOf(thread.xy, tiled.$.after, 1);
      let cooled = Lava();
      if (off < LAKE.reach) cooled = Lava({
        depth: LAKE.depth, melt: 1, melted: 1, embers: 0, rock: 0, built: 0,
        heat: 0, glow: 0, out: d.vec4f(), before: LAKE.depth, flags: 0,
      });
      if (into !== SHUT && pool.$.lava[into] !== 0) cooled = records.lavaOf(pool.$.lava[into], inTile(thread.xy));
      const lava = cooled.depth;
      const rest = restAt(thread.zw, lava);
      let water = rest;
      if (into !== SHUT && pool.$.written[into] !== 0) water = pool.$.depths[into * COLUMNS + inTile(thread.xy)];
      const woke = tiled.$.awake[n >>> 2][n & 3];
      let waterOut = d.vec4f();
      let moved = d.vec4f();
      if (woke !== SHUT) {
        waterOut = d.vec4f(flowed.$[woke * COLUMNS + inTile(thread.xy)]);
        moved = d.vec4f(flowed.$[MOVED + woke * COLUMNS + inTile(thread.xy)]);
      }
      if (same && reproject) {
        waterOut = d.vec4f(leaving.waterOut);
        moved = d.vec4f(leaving.kept);
      }
      writeDepth(slot, water, lava, cooled.melt, 0, ground);
      cell.$.columns[slot] = Cell({
        owner: thread.xy,
        water,
        lava,
        waterOut,
        lavaOut: cooled.out,
        rock: cooled.rock,
        built: cooled.built,
        seen: ground,
        flags: flags | (cooled.flags & BURNT) | (floor << SLICE_SHIFT),
        heat: cooled.heat,
        shelves: 0,
        drift: d.vec2f(),
        top: 0,
        churn: 0,
        glow: cooled.glow,
        melt: cooled.melt,
        melted: cooled.melted,
        embers: cooled.embers,
        ceiling: SKY,
        scale: 1,
        kept: moved,
        before: d.vec2f(water, cooled.before),
        bottom: ground + lava,
        rest,
      });
    }),
  });

  /** Whether a cell of the volume, by its place in the window and its storey, is open to water: air or a tree's. */
  const openAt = (local: d.v2i, storey: number) => {
    'use gpu';
    const kind = terrain.voxelAt(d.vec3i(local.x, storey, local.y));
    return openToWater(kind);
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
      if (unbacked(thread.zw)) return;
      const slot = id.y * VOLUME + id.x;
      if (readySlice(thread.xy, thread.zw)) {
        std.atomicAdd(shelfCount.$.wanted, d.u32(spacesIn(thread.zw, landGroundAt(thread.zw), terrain.where.$.floor).y));
      } else std.atomicAdd(shelfCount.$.wanted, countOf(cell.$.columns[slot].shelves));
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
        depth.$[VOLUME * VOLUME].z = std.select(d.u32(1), d.u32(0), fits);
        if (fits) {
          cell.$.base = shelfCount.$.toward;
          std.atomicStore(shelfCount.$.instanceCount, wanted);
        }
      }
      if (!fits) return;
      const thread = threadOf(id);
      if (unbacked(thread.zw)) return;
      const slot = id.y * VOLUME + id.x;
      const here = Cell(cell.$.columns[slot]);
      if (!readySlice(thread.xy, thread.zw)) {
        const count = countOf(here.shelves);
        const first = shelfCount.$.toward + std.atomicAdd(shelfCount.$.listed, count);
        for (let k = d.u32(0); k < count; k++) cell.$.spaces[first + k] = Space(cell.$.spaces[firstOf(here.shelves) + k]);
        cell.$.columns[slot].shelves = first | (count << 17);
        return;
      }
      const ground = landGroundAt(thread.zw);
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
      const was = countOf(here.shelves);
      let block = d.u32(0);
      if ((here.flags & ARRIVED) !== 0) {
        const pooled = poolOf(thread.xy, tiled.$.after, 1);
        if (pooled !== SHUT && pool.$.written[pooled] !== 0) block = records.blockOf(pooled);
      }
      const entry = records.entryOf(block, inTile(thread.xy));
      cell.$.columns[slot].water = 0;
      cell.$.columns[slot].waterOut = d.vec4f();
      cell.$.columns[slot].kept = d.vec4f();
      remapWindow(Before({
        ground: d.vec2f(here.seen, here.water),
        first: firstOf(here.shelves),
        count: was,
        memory: Flows({ out: here.waterOut, kept: here.kept }),
        records: records.firstIn(block, entry.x),
        slice: d.f32(floor),
      }), was + records.countIn(entry.y), After({ slot, first, floor: ground, ceiling, lava: here.lava }), count);
      const water = cell.$.columns[slot].water;
      cell.$.columns[slot].before = d.vec2f(water, here.lava);
      cell.$.columns[slot].ceiling = ceiling;
      cell.$.columns[slot].shelves = first | (count << 17);
      cell.$.columns[slot].built = std.max(here.built - std.max(ground - here.seen, 0), 0);
      cell.$.columns[slot].seen = ground;
      cell.$.columns[slot].flags = (here.flags & d.u32(ARRIVED - 1)) | (d.u32(floor) << SLICE_SHIFT);
      writeDepth(slot, water, here.lava, here.melt, here.churn, ground);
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
      if (unbacked(thread.zw)) return;
      const slot = id.y * VOLUME + id.x;
      const ground = cell.$.columns[slot].seen;
      const own = windowColumn(slot, ground);
      const count = windowCount(slot);
      for (let k = d.u32(0); k <= count; k++) {
        let coming = d.f32(0);
        for (let side = 0; side < 4; side++) {
          const next = thread.zw + SIDES.$[side];
          const column = thread.xy + SIDES.$[side];
          const face = nearFace(column, next);
          if (face.x === FACE.window) {
            coming += windowFlows.comingOf(slot, ground, k, side, face.y, cell.$.columns[face.y].seen, d.f32(1), false).x;
          } else if (face.x === FACE.tile) {
            coming += comingOf(own, 0, k, side, nearBeside(column, face), 0, d.f32(1), false).x;
          }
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
      const slot = d.u32(tile.z);
      const source = Cell(held.$.columns[slotOf(column)]);
      const block = records.blockOf(slot);
      if (lid === 0) pool.$.written[slot] = 1;
      pool.$.depths[slot * COLUMNS + lid] = source.water;
      pool.$.depths[RESTS + slot * COLUMNS + lid] = source.rest;
      const entry = records.entryOf(block, lid);
      const first = records.firstIn(block, entry.x);
      for (let k = d.u32(0); k < records.countIn(entry.y); k++) {
        const record = records.atRecord(first, k);
        records.clearCopy(record);
        const floor = records.floorOf(record);
        for (let j = d.u32(0); j < countOf(source.shelves); j++) {
          const shelf = held.$.spaces[firstOf(source.shelves) + j];
          if (floor !== shelf.floor) continue;
          records.setValue(record, 1, shelf.water);
          records.setValue(record, 2, shelf.top);
          records.setValue(record, 3, shelf.scale);
          records.setFlows(record, 4, shelf.out);
          records.setFlows(record, 8, shelf.kept);
          records.markCopy(record);
          break;
        }
      }
    }),
  });

  /**
   * Marks each tile of the window whose water is not at rest, by more than a film, and each that
   * holds water, a workgroup to a tile.
   */
  const differ = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const tile = d.vec2i(d.i32(wid.x % TILES), d.i32(std.intdiv(wid.x, TILES))) * SIDE;
      if (unbacked(tile)) return;
      const local = tile + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const here = held.$.columns[slotOf(cornerOf() + local)];
      if (std.abs(here.water - here.rest) > WET || here.lava > 0 || here.rock > 0) std.atomicOr(marking.$, 1);
      if (here.water > WET) std.atomicOr(marking.$, 2);
      if (fastestOf(here.kept) > FLUX) std.atomicOr(marking.$, 4);
      // Water in the column's other spaces is never the generator's
      for (let k = d.u32(0); k < countOf(here.shelves); k++) {
        const space = held.$.spaces[firstOf(here.shelves) + k];
        if (space.water > WET) std.atomicOr(marking.$, 3);
        if (fastestOf(space.kept) > FLUX) std.atomicOr(marking.$, 4);
      }
      std.workgroupBarrier();
      if (lid !== 0) return;
      const marked = std.atomicLoad(marking.$);
      const bit = d.u32(1) << (wid.x & 31);
      if ((marked & 1) !== 0) std.atomicOr(activity.$[WINDOWED + (wid.x >>> 5)], bit);
      if ((marked & 2) !== 0) std.atomicOr(activity.$[WINDOWED + 2 + (wid.x >>> 5)], bit);
      if ((marked & 4) !== 0) std.atomicOr(activity.$[WINDOWED + 4 + (wid.x >>> 5)], d.u32(1) << (wid.x & 31));
    }),
  });

  /** How fast water leaves a space along x and z, including the sides that become falls. */
  const currentOf = (slot: number, k: number) => {
    'use gpu';
    if (k < 0) return d.vec2f();
    if (k === 0) {
      const here = cell.$.columns[slot];
      return (here.kept.xz - here.kept.yw) / std.max(here.water, FILM);
    }
    const space = cell.$.spaces[firstOf(cell.$.columns[slot].shelves) + d.u32(k) - 1];
    return (space.kept.xz - space.kept.yw) / std.max(space.water, FILM);
  };
  const probeInterval = (slot: number, ground: number, k: number) => {
    'use gpu';
    if (k < 0) return d.vec4f();
    const gap = gapOf(slot, ground, d.u32(k), true);
    const floor = gap.x + std.select(d.f32(0), cell.$.columns[slot].lava, k === 0);
    return d.vec4f(floor, gap.y, std.min(gap.z, gap.y), d.f32(k));
  };
  const probe = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [PROBED, PROBED], in: { id: d.builtin.localInvocationId } })(({ id }) => {
      'use gpu';
      const corner = probeAt.$.column - d.i32(PROBED / 2);
      if (id.x === 0 && id.y === 0) {
        probed.$[0] = d.vec4f(d.vec2f(corner), 0, 0);
        // The ring and the records' heap give back what they refused this frame before the CPU reads them
        settle();
        records.store.settle();
      }
      const column = corner + d.vec2i(id.xy);
      const local = column - cornerOf();
      const at = 1 + id.y * PROBED + id.x;
      if (within(local)) {
        const sample = depth.$[slotOf(column)];
        probed.$[at] = d.vec4f(std.bitcastU32toF32(sample.xy), std.unpack2x16float(sample.z).x, std.bitcastU32toF32(sample.w));
      } else probed.$[at] = d.vec4f(-1, 0, 0, 0);

      if (id.x < d.u32(PROBED / 2)) {
        const pair = corner + d.vec2i(d.i32(id.x * 2), d.i32(id.y));
        const next = pair + d.vec2i(1, 0);
        const first = std.select(d.vec2f(), currentOf(slotOf(pair), 0), within(pair - cornerOf()));
        const second = std.select(d.vec2f(), currentOf(slotOf(next), 0), within(next - cornerOf()));
        probed.$[d.u32(DRIFT_OFFSET) + id.y * d.u32(PROBED / 2) + id.x] = d.vec4f(first, second);
      }

      if (id.x >= BODY_PROBED || id.y >= BODY_PROBED) return;
      const body = probeAt.$.column + d.vec2i(id.xy) - d.i32((BODY_PROBED - 1) / 2);
      const beside = body - cornerOf();
      const sample = d.u32(BODY_OFFSET) + (id.y * BODY_PROBED + id.x) * 3;
      if (!within(beside)) {
        probed.$[sample] = d.vec4f();
        probed.$[sample + 1] = d.vec4f();
        probed.$[sample + 2] = d.vec4f();
        return;
      }
      const slot = slotOf(body);
      const ground = cell.$.columns[slot].seen;
      const y = probeAt.$.height;
      const here = intervalAt(slot, ground, y);
      let above = d.i32(-1);
      let lowest = d.f32(SKY);
      const count = windowCount(slot);
      for (let k = d.u32(0); k <= count; k++) {
        const gap = gapOf(slot, ground, k, false);
        if (gap.x > y && gap.x < lowest && gap.x < gap.y) {
          lowest = gap.x;
          above = d.i32(k);
        }
      }
      probed.$[sample] = probeInterval(slot, ground, here);
      probed.$[sample + 1] = probeInterval(slot, ground, above);
      probed.$[sample + 2] = d.vec4f(currentOf(slot, here), currentOf(slot, above));
    }),
  });

  /** Sets each column's flows out from how far its surfaces stand over its neighbours'. */
  const flow = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const thread = threadOf(id);
      if (unbacked(thread.zw)) return;
      const slot = id.y * VOLUME + id.x;
      const here = Cell(cell.$.columns[slot]);
      const ground = cell.$.columns[slot].seen;
      // Lava stiffens as it cools, flowing less and holding a steeper slope
      const runny = std.smoothstep(SOLID, 0.8, here.melt);
      const holds = std.mix(STIFF.holds, RUNNY.holds, runny);
      const pull = std.mix(STIFF.pull, RUNNY.pull, runny);
      const film = std.mix(STIFF.film, RUNNY.film, runny);
      let falls = d.vec4f();
      let slides = d.vec4f();
      let lavaOpen = d.vec4f(1);
      let around = d.f32(0);
      // Past the window's edge an awake tile trades water with it as a column of the window would;
      // an untouched tile wholly the sea stands at its level, giving and taking water; anything
      // else holds still, a wall to the window's water and lava, which a head across it wakes
      let fed = d.vec4f();
      let open = d.vec4f();
      let waits = d.vec4f();
      let deep = d.vec4f(1);
      let parting = d.vec4f();
      let lake = d.vec4f();
      let wakes = d.u32(0);
      const top = ground + here.lava + here.water;
      const rose = roseOf(slot);
      const mine = d.vec3f(ground + here.lava, here.ceiling, top);
      const own = std.bitShiftRight(thread.zw, d.vec2u(SIDE_SHIFT));
      const ownAt = d.u32(own.y * TILES + own.x);
      const offHere = ((ringed.$.edited[ownAt >>> 5] >>> (ownAt & 31)) & 1) !== 0 || std.abs(here.water - restAt(thread.zw, here.lava)) > WET;
      for (let side = 0; side < 4; side++) {
        const next = thread.zw + SIDES.$[side];
        const mask = d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
        if (!within(next)) {
          const n = ringAt(thread.xy + SIDES.$[side]);
          const past = ringed.$.codes[n];
          const code = liveFace(past.x, past.w);
          const land = d.f32(heightOf(map.$[mapped(next)]));
          // Another body's column in a lake's tile stands at the generator's water, as the sea's does
          const beside = thread.xy + SIDES.$[side];
          const other = faceKind(code) === FACE.lake && settled.outsideOf(settled.at(std.bitShiftRight(beside, d.vec2u(SIDE_SHIFT))).lake, beside);
          const at = inTile(thread.xy + SIDES.$[side]);
          if (faceKind(code) === FACE.tile) {
            const index = faceIndex(code);
            const there = farColumnIn(index, past.y, at);
            const meets = fallOf(mine.x, mine.y, mine.z, awakeColumn(there, at), 0);
            if (meets.y > 0) {
              falls += mask * meets.x;
              open += mask;
              deep += mask * (deepOf(mine, farStanding(there, at, d.u32(0))) - 1);
            }
          } else if (faceKind(code) === FACE.held) {
            waits += mask;
          } else if ((faceKind(code) === FACE.sea && ringSea.$[n] !== 0) || other) {
            fed += mask;
            open += mask;
            falls += mask * (top - std.max(LEVEL, land));
            deep += mask * (deepOf(mine, d.vec3f(land, here.ceiling, std.max(LEVEL, land))) - 1);
          } else if (faceKind(code) === FACE.lake) {
            // The rest of a lake's tile stands at its level, giving where its edge is wet
            const head = std.max(paced.$.lake, land);
            fed += mask * d.f32(paced.$.lake > land + WET);
            open += mask;
            lake += mask;
            falls += mask * (top - head);
            deep += mask * (deepOf(mine, d.vec3f(land, here.ceiling, head)) - 1);
          } else {
            const still = stills.$[mapped(next)];
            let other = std.select(land, std.max(stillOf(still), land), still > 0);
            let offThere = past.z !== 0;
            if (past.y !== SHUT && pool.$.written[past.y] !== 0) {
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
        if (unbacked(next)) {
          lavaOpen -= mask;
          continue;
        }
        // A neighbour's members this phase does not write, while its own thread writes the rest
        const there = slotOf(thread.xy + SIDES.$[side]);
        const beside = cell.$.columns[slotOf(thread.xy + SIDES.$[side])].seen;
        around += cell.$.columns[there].heat;
        const slide = ground + here.lava - (beside + cell.$.columns[there].lava);
        slides += mask * ((std.abs(slide) - holds) * std.sign(slide));
        // The water stands against the spaces past the side it meets, most over the lowest top
        const meets = windowFlows.fallOf(mine.x, mine.y, mine.z, there, beside);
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
      const lavaOut = std.max(here.lavaOut * lasting(LAVA_KEEPS) + slides * (paced.$.step * PULL * pull), d.vec4f()) * lavaOpen;
      // No column gives more than it holds, nor lava its film; the sea gives as much as is drawn
      const sends = limitedFlow(waterOut, here.water) + std.min(flows, d.vec4f()) * fed + here.waterOut * waits;
      cell.$.columns[slot].waterOut = d.vec4f(sends);
      if (std.any(std.ne(lake, d.vec4f()))) std.atomicAdd(pool.$.banked[0], bankedOf(sends, lake));
      cell.$.columns[slot].lavaOut = lavaOut * std.min(1, std.max(here.lava - film, 0) / std.max(std.dot(lavaOut, d.vec4f(paced.$.step)), 1e-6));
      cell.$.columns[slot].melted = here.melt;
      cell.$.columns[slot].top = top;
      cell.$.columns[slot].bottom = mine.x;
      // Lava glows where it lies, as hot as it is, and the glow spreads, fading a share with each
      // column it crosses
      const source = std.max(std.min(here.lava, 1) * here.melt, here.embers * EMBERS.glow);
      cell.$.columns[slot].glow = std.mix(here.heat, std.max(source, around * (SPREADS / 4)), 1 - lasting(1 - GLOWS));
      // The column's other spaces flow through the same faces that its ground's space sees.
      const count = countOf(here.shelves);
      for (let k = d.u32(0); k < count; k++) {
        const index = firstOf(here.shelves) + k;
        const space = Space(cell.$.spaces[index]);
        const surface = space.floor + space.water;
        let rises = d.vec4f();
        let meets = d.vec4f();
        let waits = d.vec4f();
        for (let side = 0; side < 4; side++) {
          const next = thread.zw + SIDES.$[side];
          const column = thread.xy + SIDES.$[side];
          const face = nearFace(column, next);
          const mask = d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
          if (face.x === FACE.held) waits += mask;
          if (face.x !== FACE.window && face.x !== FACE.tile) continue;
          let fall = d.vec2f();
          if (face.x === FACE.window) fall = windowFlows.fallOf(space.floor, space.ceiling, surface, face.y, cell.$.columns[face.y].seen);
          else fall = fallOf(space.floor, space.ceiling, surface, nearBeside(column, face), 0);
          rises += mask * fall.x;
          meets += mask * fall.y;
        }
        const out = std.max((space.kept * lasting(KEEPS) + rises * (paced.$.step * PULL)) * meets, d.vec4f());
        cell.$.spaces[index].out = limitedFlow(out, space.water) + space.out * waits;
        cell.$.spaces[index].top = surface;
      }
    }),
  });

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
      if (unbacked(thread.zw)) return;
      const slot = id.y * VOLUME + id.x;
      const here = Cell(cell.$.columns[slot]);
      const ground = cell.$.columns[slot].seen;
      let sent = d.vec4f(here.waterOut);
      let leaves = d.vec4f();
      const own = d.vec2f(ground + here.lava, ground + here.lava + here.water);
      const from = windowColumn(slot, ground);
      for (let side = 0; side < 4; side++) {
        const next = thread.zw + SIDES.$[side];
        const column = thread.xy + SIDES.$[side];
        const face = nearFace(column, next);
        if (face.x === FACE.window) {
          const floor = cell.$.columns[face.y].seen;
          sent = std.select(sent, d.vec4f(windowFlows.sentOf(slot, ground, d.u32(0), side, face.y, floor)), sideOf(side));
          const beside = d.vec2f(floor, cell.$.columns[face.y].top);
          if (beside.y < own.y) leaves = std.select(leaves, d.vec4f(1 - edgeOf(own, beside).joined), sideOf(side));
        } else if (face.x === FACE.tile) {
          const there = nearBeside(column, face);
          sent = std.select(sent, d.vec4f(sentOf(from, 0, d.u32(0), side, there, 0)), sideOf(side));
        }
      }
      let water = here.water - paced.$.step * std.dot(sent, d.vec4f(1));
      let lava = here.lava - paced.$.step * std.dot(here.lavaOut, d.vec4f(1));
      // The lava's heat, as heat times depth, goes with it
      let heat = lava * here.melt;
      let falling = d.f32(0);
      for (let side = 0; side < 4; side++) {
        const column = thread.xy + SIDES.$[side];
        const next = thread.zw + SIDES.$[side];
        const face = nearFace(column, next);
        if (face.x === FACE.held) water += paced.$.step * along(here.waterOut, side);
        if (face.x === FACE.window) {
          const inflow = windowFlows.comingOf(slot, ground, d.u32(0), side, face.y, cell.$.columns[face.y].seen, here.scale, true);
          water += paced.$.step * inflow.x;
          falling += inflow.y;
          const coming = paced.$.step * along(cell.$.columns[face.y].lavaOut, side ^ 1);
          lava += coming;
          heat += coming * cell.$.columns[face.y].melted;
        } else if (face.x === FACE.tile) {
          const inflow = comingOf(from, 0, d.u32(0), side, nearBeside(column, face), 0, here.scale, false);
          water += paced.$.step * inflow.x;
        }
      }
      // Lava poured or welling in a lake comes molten
      let welled = d.f32(0);
      for (let n = d.u32(0); n < poured.$.count; n++) {
        const pour = poured.$.items[n];
        const off = d.vec2f(thread.xy - pour.at);
        if (std.dot(off, off) > pour.reach * pour.reach) continue;
        if (pour.water !== 0 && intervalAt(slot, ground, pour.y) === 0) water += pouredStep(pour.water, pour.top, ground, water);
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
      let built = here.built;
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
      writeDepth(slot, water, lava, melt, here.churn, ground);
      // The column's other spaces trade water as the ground's does, and take what is poured at their height
      const count = countOf(here.shelves);
      for (let k = d.u32(1); k <= count; k++) {
        const index = firstOf(here.shelves) + k - 1;
        const space = Space(cell.$.spaces[index]);
        let out = d.vec4f();
        let coming = d.f32(0);
        for (let side = 0; side < 4; side++) {
          const next = thread.zw + SIDES.$[side];
          const column = thread.xy + SIDES.$[side];
          const face = nearFace(column, next);
          if (face.x === FACE.held) {
            const flux = along(space.out, side);
            out = std.select(out, d.vec4f(flux), sideOf(side));
            coming += flux;
          }
          if (face.x === FACE.window) {
            const floor = cell.$.columns[face.y].seen;
            out = std.select(out, d.vec4f(windowFlows.sentOf(slot, ground, k, side, face.y, floor)), sideOf(side));
            coming += windowFlows.comingOf(slot, ground, k, side, face.y, floor, space.scale, false).x;
          } else if (face.x === FACE.tile) {
            const there = nearBeside(column, face);
            out = std.select(out, d.vec4f(sentOf(from, 0, k, side, there, 0)), sideOf(side));
            coming += comingOf(from, 0, k, side, there, 0, space.scale, false).x;
          }
        }
        let held = space.water - paced.$.step * std.dot(out, d.vec4f(1)) + paced.$.step * coming;
        for (let n = d.u32(0); n < poured.$.count; n++) {
          const pour = poured.$.items[n];
          const off = d.vec2f(thread.xy - pour.at);
          if (std.dot(off, off) <= pour.reach * pour.reach && pour.water !== 0 && intervalAt(slot, ground, pour.y) === d.i32(k)) {
            held = std.max(held + pouredStep(pour.water, pour.top, space.floor, held), 0);
          }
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
      const me = Awake(far.$.tiles[wid.x]);
      if (me.fresh === 0 || !hasBed(wid.x, me)) return;
      flowed.$[wid.x * COLUMNS + lid] = d.vec4f();
      flowed.$[SET + wid.x * COLUMNS + lid] = d.vec4f();
      flowed.$[MOVED + wid.x * COLUMNS + lid] = d.vec4f();
    }),
  });

  /** Finds which tiles about the window are wholly the generator's open water, a workgroup to a tile. */
  const seaRing = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const tile = d.vec2i(d.i32(wid.x % AROUND), d.i32(std.intdiv(wid.x, AROUND))) - 1;
      if (std.all(std.ge(tile, d.vec2i())) && std.all(std.lt(tile, d.vec2i(TILES)))) return;
      const local = tile * SIDE + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      // Its columns, then its ring of `OPEN` points: a lake, narrower than open water, holds only its own
      for (let n = 0; n < 2; n++) {
        if (n === 1 && lid >= OPEN.samples) break;
        const ring = n === 1;
        const place = std.select(cornerOf() + local, openCellOf(std.bitShiftRight(cornerOf(), d.vec2u(SIDE_SHIFT)) + tile, lid), ring);
        const made = generatedColumn(place, std.select(d.i32(1), d.i32(OPEN.spacing), ring), std.select(d.vec4f(), UNBLASTED, ring));
        if (!seaColumn(made.column, made.still)) std.atomicOr(marking.$, 1);
      }
      std.workgroupBarrier();
      if (lid === 0) ringSea.$[wid.x] = std.select(d.u32(1), d.u32(0), std.atomicLoad(marking.$) !== 0);
    }),
  });

  const tileFlows = spaceFlows(farCount, farGapOf, farOutOf, farScaleOf, farStanding);
  const { intervalAt: farIntervalAt } = tileFlows;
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
      if (!groupHasBed(wid.x, lid, me)) return;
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
      let lake = d.vec4f();
      const rose = flowed.$[SET + wid.x * COLUMNS + lid].z;
      let marks = d.u32(0);
      for (let side = 0; side < 4; side++) {
        const mask = d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
        const face = awakeFace(me, wid.x, local + SIDES.$[side], side);
        const kind = faceKind(face);
        const past = faceIndex(face);
        const at = acrossOf(local, side);
        // Another body's column in a lake's tile stands at the generator's water, as the sea's does
        const other = kind === FACE.lake && settled.outsideOf(settled.at(me.tile + SIDES.$[side]).lake, column + SIDES.$[side]);
        if (kind === FACE.tile) {
          const there = farColumnOf(past, at);
          const meets = tileFlows.fallOf(mine.x, mine.y, mine.z, there, at);
          if (meets.y > 0) {
            falls += mask * meets.x;
            open += mask;
            deep += mask * (deepOf(mine, farStanding(there, at, d.u32(0))) - 1);
            parting += mask * (rose - flowed.$[SET + past * COLUMNS + at].z);
          }
        } else if (kind === FACE.window) {
          const beside = column + SIDES.$[side];
          const there = slotOf(beside);
          const land = held.$.columns[there].seen;
          const meets = farFallOf(mine.x, mine.y, mine.z, windowColumn(there, land), 0);
          if (meets.y > 0) {
            falls += mask * meets.x;
            open += mask;
            deep += mask * (deepOf(mine, readonlyWindow.gap(there, land, d.u32(0), true)) - 1);
          }
        } else if (kind === FACE.held) {
          waits += mask;
        } else if (kind === FACE.lake && !other) {
          // The rest of a lake's tile stands at its level, giving where its edge is wet
          const edge = rim.$[wid.x * 4 * SIDE + d.u32(side) * SIDE + d.u32(std.select(local.x, local.y, side < 2))];
          const head = std.max(paced.$.lake, edge.x);
          fed += mask * d.f32(paced.$.lake > edge.x + WET);
          open += mask;
          lake += mask;
          falls += mask * (top - head);
          deep += mask * (deepOf(mine, d.vec3f(edge.x, mine.y, head)) - 1);
        } else {
          const edge = rim.$[wid.x * 4 * SIDE + d.u32(side) * SIDE + d.u32(std.select(local.x, local.y, side < 2))];
          if ((kind === FACE.sea && ((seas >>> d.u32(side)) & 1) !== 0) || other) {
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
            } else {
              // A tile that settled after this one was bedded holds its record's level, not its rim's
              const found = settled.at(me.tile + SIDES.$[side]);
              if (found.key !== 0) other = std.max(found.level, edge.x);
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
      if (std.any(std.ne(lake, d.vec4f()))) std.atomicAdd(banking.$, bankedOf(flux, lake));
      // Its neighbours read how far it rose at this step, so only the rest is written
      flowed.$[SET + wid.x * COLUMNS + lid].x = top;
      flowed.$[SET + wid.x * COLUMNS + lid].y = 1;
      // Water standing in a deck against a sleeping column can wake it.
      for (let k = d.u32(0); k < records.countIn(own.w); k++) {
        const record = records.atRecord(own.z, k);
        const bottom = records.floorOf(record);
        const ceiling = records.ceilingOf(record);
        const holds = records.valueOf(record, 1);
        const surface = bottom + holds;
        let rises = d.vec4f();
        let meets = d.vec4f();
        let waits = d.vec4f();
        for (let side = 0; side < 4; side++) {
          const face = awakeFace(me, wid.x, local + SIDES.$[side], side);
          const kind = faceKind(face);
          const mask = d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
          if (kind === FACE.tile || kind === FACE.window) {
            let fall = d.vec2f();
            if (kind === FACE.tile) {
              const at = acrossOf(local, side);
              fall = tileFlows.fallOf(bottom, ceiling, surface, farColumnOf(faceIndex(face), at), at);
            } else fall = farFallOf(bottom, ceiling, surface, awakeBeside(column + SIDES.$[side], face), 0);
            rises += mask * fall.x;
            meets += mask * fall.y;
          } else if (kind === FACE.held) {
            waits += mask;
          } else if (holds > WET) {
            const edge = rim.$[wid.x * 4 * SIDE + d.u32(side) * SIDE + d.u32(std.select(local.x, local.y, side < 2))];
            if (surface > edge.x + WAKE_HEAD) marks |= d.u32(1) << d.u32(side);
          }
        }
        const sends = std.max((records.flowsOf(record, 8) * lasting(KEEPS) + rises * (paced.$.step * PULL)) * meets, d.vec4f());
        const sent = limitedFlow(sends, holds) + records.flowsOf(record, 4) * waits;
        records.setFlows(record, 4, sent);
        records.setValue(record, 2, surface);
      }
      if (marks !== 0) std.atomicOr(marking.$, marks);
      std.workgroupBarrier();
      if (lid !== 0) return;
      const marked = std.atomicLoad(marking.$);
      if (marked !== 0) std.atomicOr(activity.$[wid.x * 2 + 1], marked);
      const banked = std.atomicLoad(banking.$);
      if (banked !== 0) std.atomicAdd(pool.$.banked[0], banked);
    }),
  });

  /** Sets the share of the water flowing into each space of the awake tiles' columns at this step that it takes, as `accept` sets the window's. */
  const farAccept = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const me = Awake(far.$.tiles[wid.x]);
      if (!groupHasBed(wid.x, lid, me)) return;
      const local = d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const column = me.tile * SIDE + local;
      const own = farColumnOf(wid.x, lid);
      const from = awakeColumn(own, lid);
      for (let k = d.u32(0); k <= farCount(own); k++) {
        let coming = d.f32(0);
        for (let side = 0; side < 4; side++) {
          const face = awakeFace(me, wid.x, local + SIDES.$[side], side);
          const kind = faceKind(face);
          if (kind === FACE.tile) {
            const at = acrossOf(local, side);
            coming += tileFlows.comingOf(own, lid, k, side, farColumnOf(faceIndex(face), at), at, d.f32(1), false).x;
          } else if (kind === FACE.window) {
            coming += farComingOf(from, 0, k, side, awakeBeside(column + SIDES.$[side], face), 0, d.f32(1), false).x;
          }
        }
        const gap = farGapOf(own, lid, k, false);
        const scale = std.min(1, std.max(gap.y - gap.z, 0) / std.max(coming * paced.$.step, 1e-9));
        if (k === 0) flowed.$[SET + wid.x * COLUMNS + lid].y = scale;
        else records.setValue(records.atRecord(own.z, d.u32(k) - 1), 3, scale);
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
      if (!groupHasBed(wid.x, lid, me)) return;
      const local = d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const column = me.tile * SIDE + local;
      const own = farColumnOf(wid.x, lid);
      const from = awakeColumn(own, lid);
      const was = pool.$.depths[me.slot * COLUMNS + lid];
      const scale = flowed.$[SET + wid.x * COLUMNS + lid].y;
      // What crosses each side as the spaces past it take it; past a side not awake, all of it
      let sent = d.vec4f(flowed.$[wid.x * COLUMNS + lid]);
      let water = was;
      let fastest = d.f32(0);
      for (let side = 0; side < 4; side++) {
        const face = awakeFace(me, wid.x, local + SIDES.$[side], side);
        const kind = faceKind(face);
        if (kind === FACE.held) water += paced.$.step * along(flowed.$[wid.x * COLUMNS + lid], side);
        if (kind === FACE.tile) {
          const at = acrossOf(local, side);
          const there = farColumnOf(faceIndex(face), at);
          sent = std.select(sent, d.vec4f(tileFlows.sentOf(own, lid, d.u32(0), side, there, at)), sideOf(side));
          const inflow = tileFlows.comingOf(own, lid, d.u32(0), side, there, at, scale, false).x;
          water += paced.$.step * inflow;
          fastest = std.max(fastest, inflow);
        } else if (kind === FACE.window) {
          const there = awakeBeside(column + SIDES.$[side], face);
          sent = std.select(sent, d.vec4f(farSentOf(from, 0, d.u32(0), side, there, 0)), sideOf(side));
          const inflow = farComingOf(from, 0, d.u32(0), side, there, 0, scale, false).x;
          water += paced.$.step * inflow;
          fastest = std.max(fastest, inflow);
        }
        if (kind !== FACE.held) fastest = std.max(fastest, std.abs(along(sent, side)));
      }
      water -= paced.$.step * std.dot(sent, d.vec4f(1));
      flowed.$[MOVED + wid.x * COLUMNS + lid] = d.vec4f(sent);
      // The water poured on its columns, as the window's take it
      for (let n = d.u32(0); n < poured.$.count; n++) {
        const pour = poured.$.items[n];
        const off = d.vec2f(column - pour.at);
        if (std.dot(off, off) <= pour.reach * pour.reach && pour.water !== 0 && farIntervalAt(own, lid, pour.y) === 0) water += pouredStep(pour.water, pour.top, bed.$[own.x * COLUMNS + lid], water);
      }
      if (water < WET) water -= paced.$.step * DRIES;
      water = std.max(water, 0);
      pool.$.depths[me.slot * COLUMNS + lid] = water;
      flowed.$[SET + wid.x * COLUMNS + lid].z = water - was;
      let moved = std.abs(water - was);
      let differs = pool.$.lava[me.slot] !== 0 || std.abs(water - pool.$.depths[RESTS + me.slot * COLUMNS + lid]) > WET;
      const ground = bed.$[own.x * COLUMNS + lid];
      if (water > WET) {
        std.atomicMax(levelled.$[0], d.u32((ground + water) * 1024));
        std.atomicMax(levelled.$[1], d.u32((LEVELLED_TOP - ground - water) * 1024));
      } else std.atomicMax(levelled.$[2], d.u32((LEVELLED_TOP - ground) * 1024));
      // The column's other spaces trade water with the awake columns beside as the ground's does
      for (let k = d.u32(1); k <= records.countIn(own.w); k++) {
        const record = records.atRecord(own.z, d.u32(k) - 1);
        const before = records.valueOf(record, 1);
        const share = records.valueOf(record, 3);
        let out = d.vec4f();
        let held = before;
        for (let side = 0; side < 4; side++) {
          const face = awakeFace(me, wid.x, local + SIDES.$[side], side);
          const kind = faceKind(face);
          if (kind === FACE.held) {
            const flux = along(records.flowsOf(record, 4), side);
            out = std.select(out, d.vec4f(flux), sideOf(side));
            held += paced.$.step * flux;
          }
          if (kind === FACE.tile) {
            const at = acrossOf(local, side);
            const there = farColumnOf(faceIndex(face), at);
            out = std.select(out, d.vec4f(tileFlows.sentOf(own, lid, k, side, there, at)), sideOf(side));
            const inflow = tileFlows.comingOf(own, lid, k, side, there, at, share, false).x;
            held += paced.$.step * inflow;
            fastest = std.max(fastest, inflow);
          } else if (kind === FACE.window) {
            const there = awakeBeside(column + SIDES.$[side], face);
            out = std.select(out, d.vec4f(farSentOf(from, 0, k, side, there, 0)), sideOf(side));
            const inflow = farComingOf(from, 0, k, side, there, 0, share, false).x;
            held += paced.$.step * inflow;
            fastest = std.max(fastest, inflow);
          }
          if (kind !== FACE.held) fastest = std.max(fastest, std.abs(along(out, side)));
        }
        held -= paced.$.step * std.dot(out, d.vec4f(1));
        for (let n = d.u32(0); n < poured.$.count; n++) {
          const pour = poured.$.items[n];
          const off = d.vec2f(column - pour.at);
          if (std.dot(off, off) <= pour.reach * pour.reach && pour.water !== 0 && farIntervalAt(own, lid, pour.y) === d.i32(k)) {
            held = std.max(held + pouredStep(pour.water, pour.top, records.floorOf(record), held), 0);
          }
        }
        if (held < WET) held -= paced.$.step * DRIES;
        held = std.max(held, 0);
        records.setValue(record, 1, held);
        records.setFlows(record, 8, out);
        moved = std.max(moved, std.abs(held - before));
        differs = differs || held > WET;
        if (held > WET) std.atomicOr(marking.$, SPACED);
      }
      std.atomicMax(stirring.$, std.bitcastF32toU32(moved));
      if (fastest > FLUX) std.atomicOr(marking.$, FLOWING);
      if (differs) std.atomicOr(marking.$, DIFFERS);
      std.workgroupBarrier();
      if (lid !== 0) return;
      const most = std.bitcastU32toF32(std.atomicLoad(stirring.$));
      std.atomicAdd(activity.$[wid.x * 2], d.u32(std.min(most, 10) * MILLIONTHS));
      const marked = std.atomicLoad(marking.$);
      if (marked !== 0) std.atomicOr(activity.$[wid.x * 2 + 1], marked);
      for (let k = d.u32(0); k < 3; k++) std.atomicMax(activity.$[LEVELLED + wid.x * 3 + k], std.atomicLoad(levelled.$[k]));
    }),
  });

  /** An awake tile's place in tiles, and 1 where it holds a slot, else 0, by its index. */
  const farTileOf = (index: number) => {
    'use gpu';
    const me = Awake(far.$.tiles[index]);
    return d.vec3i(me.tile, std.select(d.i32(0), d.i32(1), hasBed(index, me)));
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
  /** The space at height `y` over a world column of the awake tile at `index`, as `spaceAt` gives the window's; -2 where its water is not laid. */
  const farSpaceAt = (index: number, column: d.v2i, y: number) => {
    'use gpu';
    if (!hasBed(index, Awake(far.$.tiles[index]))) return d.vec3f(0, 0, -2);
    const at = inTile(column);
    const own = farColumnOf(index, at);
    const k = farIntervalAt(own, at, y);
    if (k < 0) return d.vec3f(0, 0, -1);
    const space = farStanding(own, at, d.u32(k));
    return d.vec3f(space.x, space.z - space.x, d.f32(k));
  };
  /** The face code and the adjoining column's place in its tile. */
  const farBesideOf = (index: number, at: number, side: number) => {
    'use gpu';
    const me = Awake(far.$.tiles[index]);
    const local = d.vec2i(d.i32(at & (SIDE - 1)), d.i32(at >>> SIDE_SHIFT));
    const next = local + SIDES.$[side];
    return d.vec2u(awakeFace(me, index, next, side), acrossOf(local, side));
  };
  /**
   * The fall across side `side` of an awake tile's column from its space `k` over its ground's,
   * as the window's `shelfCrossing` finds one, onto the space past the face that holds the floor's
   * height: its lip, foot, flux and way along the side's axis, or none, with flux 0.
   */
  const farFallOver = (index: number, at: number, k: number, side: number) => {
    'use gpu';
    const own = farColumnOf(index, at);
    if (!hasBed(index, Awake(far.$.tiles[index])) || k < 1 || k > records.countIn(own.w)) return d.vec4f();
    const beside = farBesideOf(index, at, side);
    if (faceKind(beside.x) !== FACE.tile) return d.vec4f();
    const record = records.atRecord(own.z, d.u32(k) - 1);
    const flux = along(records.flowsOf(record, 8), side);
    if (flux <= 0.05) return d.vec4f();
    const floor = d.f32(records.floorOf(record));
    const lip = floor + records.valueOf(record, 1);
    const there = farColumnOf(faceIndex(beside.x), beside.y);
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
    return d.vec3f(held.$.columns[slotOf(column)].seen, shownAt(slotOf(column)));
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
    const past = ringed.$.codes[ringAt(column)];
    const code = liveFace(past.x, past.w);
    return d.vec4i(column, std.select(d.i32(-2), d.i32(faceIndex(code)), faceKind(code) === FACE.tile), d.i32(inTile(column)));
  };
  /** The place across side `side` of a place, as `placeAt` gives them. */
  const placeBeside = (place: d.v4i, side: number) => {
    'use gpu';
    const column = place.xy + SIDES.$[side];
    if (place.z === -1) return placeAt(column);
    if (place.z < 0) return d.vec4i(column, -2, 0);
    const there = farBesideOf(d.u32(place.z), d.u32(place.w), side);
    if (faceKind(there.x) === FACE.tile) return d.vec4i(column, d.i32(faceIndex(there.x)), d.i32(there.y));
    return d.vec4i(column, std.select(d.i32(-2), d.i32(-1), faceKind(there.x) === FACE.window), 0);
  };
  /** A place's ground, the top of its fluids as they stand and the ceiling over them; a ground of -1 where the place is none. */
  const groundOf = (place: d.v4i) => {
    'use gpu';
    if (place.z === -1) {
      const here = columnAt(place.xy);
      return d.vec3f(here.x, here.x + here.y + here.z, held.$.columns[slotOf(place.xy)].ceiling);
    }
    if (place.z < 0 || !hasBed(d.u32(place.z), Awake(far.$.tiles[place.z]))) return d.vec3f(-1, 0, 0);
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
   * the fluid it joins there, and how much of it it joins, which weighs the corner in the normals
   * of the quads beside it. Water below an open side in the window counts, so a lip's surface
   * leans toward its fall across its last cell, as water draws down over a brink; the far water
   * past the window counts only as far as the side would join, so a far lip does not lean down
   * the whole fall. Lava's quads all meet at the highest lava. Water rises to each column's as the
   * side between them is, by `edgeOf`: wholly to a lower top or up a submerged side, partly over
   * the hand-over, not at all up an open side, where a fall carries the water down instead. It rises in turn to what those columns' water rises to, so
   * every quad of one body of water meets the corner at one height, also where the ground steps
   * under it. Past the window's edge the far water, as level 0 lays it, joins by the same rule,
   * so the window's edge meets the far water's tops.
   */
  const aroundCorner = (corner: d.v2i, lava: boolean, own: d.v2f) => {
    'use gpu';
    let top = d.f32(-1e9);
    let sums = d.vec4f();
    let melt = d.f32(0);
    let past = d.f32(0);
    let wet = d.f32(0);
    // Each column's ground and top, how high its fluid raises the corner and how much of it joins;
    // a column without the fluid joins none
    let grounds = d.vec4f();
    let surfaces = d.vec4f();
    let heights = d.vec4f(-1e9);
    let joined = d.vec4f();
    // Each window column's ground and water's top, dry or not, for the lips about the corner
    let floors = d.vec4f();
    let levels = d.vec4f(1e9);
    for (let n = 0; n < 4; n++) {
      const column = corner - d.vec2i(n & 1, n >> 1);
      const local = column - cornerOf();
      if (!within(local)) {
        const word = map.$[WATERS + mapped(local)];
        if (lava || !wetOf(word)) continue;
        const surface = surfaceOf(word);
        const far = d.vec2f(groundUnder(mapped(local), surface), surface);
        const rise = riseOf(far, own);
        if (rise.y > 0) top = std.max(top, rise.x);
        // It shares as a window column does, as far as the side between them would join
        past += std.select(rise.y, rise.y * edgeOf(own, far).joined, surface < own.y);
        continue;
      }
      const shown = shownAt(slotOf(column));
      floors[n] = held.$.columns[slotOf(column)].seen + shown.y;
      levels[n] = floors[n] + shown.x;
      if (std.select(shown.x, shown.y, lava) <= WET) continue;
      grounds[n] = held.$.columns[slotOf(column)].seen + shown.y;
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
    // The fluid's depth, churn, drift and heat come from the columns it joins, but water below this
    // one across an open side, as the pool under a fall, runs apart from it: it shares as far as
    // the side between them would join, so a lip's corners keep the lip's running water
    let shares = d.f32(0);
    for (let n = 0; n < 4; n++) {
      if (joined[n] <= 0) continue;
      const slot = slotOf(corner - d.vec2i(n & 1, n >> 1));
      const there = held.$.columns[slot];
      const shown = shownAt(slot);
      top = std.max(top, heights[n]);
      let share = joined[n];
      if (!lava && surfaces[n] < own.y) share *= edgeOf(own, d.vec2f(grounds[n], surfaces[n])).joined;
      sums += d.vec4f(std.select(shown.x, shown.y, lava), there.churn, there.drift) * share;
      melt += there.melt * share;
      shares += share;
      wet += joined[n];
    }
    // Where the corner's four columns are one body of water, the corner lies on the plane through
    // their tops, at its highest column. Where the tops lie on a plane, as over a lake or a steady
    // slope, that is the highest top. Down a stair the depth wobbles from row to row, and the
    // highest top alone would tilt every other triangle; the plane cancels the wobble and keeps
    // the stair's slope. It holds as far as the corner's least joined side does, and every quad
    // that meets the corner finds the same plane
    let body = std.select(d.f32(1), d.f32(0), lava);
    for (let n = 0; n < 4; n++) {
      if (levels[n] > 1e8 || levels[n] - floors[n] <= WET) body = 0;
    }
    for (let side = 0; side < 4 && body > 0; side++) {
      // The sides about the corner: across x between columns 0 and 1 and 2 and 3, across z between 0 and 2 and 1 and 3
      const n = std.select(side - 2, side * 2, side < 2);
      const m = n + std.select(2, 1, side < 2);
      body = std.min(body, edgeOf(d.vec2f(floors[n], levels[n]), d.vec2f(floors[m], levels[m])).joined);
    }
    if (body > 0) {
      const slope = d.vec2f(levels.x + levels.z - levels.y - levels.w, levels.x + levels.y - levels.z - levels.w) * 0.5;
      const plane = (levels.x + levels.y + levels.z + levels.w) * 0.25 + (std.abs(slope.x) + std.abs(slope.y)) * 0.5;
      top = std.mix(top, plane, body);
    }
    // Where water falls from a column over an open side at this corner, the surface meets the
    // corner no higher than that lip, as far as the side stands open, so it comes down to the
    // sheet even where the lip's column also joins deeper water, as down a diagonal stair. The
    // lips are the corner's own, whichever column's quad asks, so quads that met still meet.
    // Water running toward an open side churns before it goes over, as hard as it will churn the
    // water it lands in, as the steps count it: the flux it carries toward the side over the depth
    // across the side, times how far past `CHURNS.drop` it falls, as far as the side stands open.
    // A step's spill no higher than that stays clear, as its landing does. The water a quad joins
    // carries it, so it fades in across the lip's last cell
    let lip = d.f32(-1e9);
    let open = d.f32(0);
    let brink = d.f32(0);
    for (let n = 0; n < 4 && !lava; n++) {
      if (levels[n] - floors[n] <= WET || levels[n] > 1e8) continue;
      const column = corner - d.vec2i(n & 1, n >> 1);
      // The columns beside it about the corner, along x and along z
      for (let k = 1; k < 3; k++) {
        const m = n ^ k;
        if (levels[m] >= levels[n]) continue;
        const edge = edgeOf(d.vec2f(floors[n], levels[n]), d.vec2f(floors[m], levels[m]));
        if (edge.kind !== Edge.open) continue;
        lip = std.max(lip, levels[n]);
        open = std.max(open, 1 - edge.joined);
        // Its drift leaves out what goes over open sides, so the flux comes from its flows
        const lipped = held.$.columns[slotOf(column)];
        const runs = std.max(std.dot(lipped.kept.xz - lipped.kept.yw, d.vec2f(corner - d.vec2i(m & 1, m >> 1) - column)), 0);
        const deep = deepOf(d.vec3f(floors[n], 1e9, levels[n]), d.vec3f(floors[m], 1e9, levels[m]));
        brink = std.max(brink, joined[n] * (1 - edge.joined) * (runs / deep) * std.max(levels[n] - levels[m] - CHURNS.drop, 0));
      }
    }
    if (open > 0) top = std.mix(top, std.min(top, lip), open);
    const mean = 1 / std.max(shares, 1e-4);
    return Around({ top, deep: sums.x * mean, churn: sums.y * mean + brink, drift: sums.zw * mean, melt: melt * mean, wet: wet + past });
  };

  /**
   * Whether the water's quad over a column whose water stands on `own.x` up to `own.y` splits along
   * the diagonal from its own corner to its far corner rather than the other: where its tips weigh
   * more on it. A tip is a corner where both of the column's sides about it fall open, and weighs as
   * far as the less open of them stands open, as the lip cap reads them. Each triangle then rises
   * from its own lip to the water behind it, as over a straight lip, where along a staircase's lip
   * one would lie flat on the lip's film and the other carry the whole rise
   */
  const splitsAcross = (column: d.v2i, own: d.v2f) => {
    'use gpu';
    // How open the column's sides stand towards lower water: +x, -x, +z and -z
    let open = d.vec4f();
    for (let side = 0; side < 4; side++) {
      const there = columnAt(column + SIDES.$[side]);
      const level = there.x + there.y + there.z;
      if (there.x < 0 || level >= own.y) continue;
      const edge = edgeOf(own, d.vec2f(there.x + there.z, level));
      if (edge.kind === Edge.open) open[side] = 1 - edge.joined;
    }
    // Its own and far corners lie between -x and -z and between +x and +z, the others between +x and -z and between -x and +z
    return std.min(open.y, open.w) + std.min(open.x, open.z) > std.min(open.x, open.w) + std.min(open.y, open.z);
  };

  /** The corner of the quad over a column the fluid covers, whether it covers it, and which of `QUAD`'s corners it is. */
  const quadOf = (vertexIndex: number, lava: boolean) => {
    'use gpu';
    const quad = std.intdiv(vertexIndex, 6);
    const column = d.vec2i(d.i32(quad % VOLUME), d.i32(std.intdiv(quad, VOLUME))) + cornerOf();
    const there = columnAt(column);
    const covered = std.select(there.y, there.z, lava) > WET;
    let corner = d.i32(vertexIndex % 6);
    if (!lava && covered && splitsAcross(column, d.vec2f(there.x + there.z, there.x + there.y + there.z))) corner += 6;
    return d.vec4i(column + QUAD.$[corner], d.i32(covered), corner);
  };

  /**
   * Water a fall lands in whitens towards `WHITEST` as the power it spends, in flux times drop,
   * passes `SPENDS`: a one-cell step's landing about two fifths white, a ten-cell plunge nearly all.
   */
  const WHITEST = 0.9;
  const SPENDS = 24;
  /**
   * How hard water falling into each window column spends its power, as it whitens it:
   * the flux falling in over each open side times its drop, then blurred over the columns about it,
   * so the white water where falls land runs on across a stair's steps rather than a cell at a time.
   */
  const energies = root.createBuffer(d.arrayOf(d.f32, VOLUME * VOLUME)).$usage('storage');
  const foams = root.createBuffer(d.arrayOf(d.f32, VOLUME * VOLUME)).$usage('storage');
  const spent = energies.as('mutable');
  const spentRead = energies.as('readonly');
  const foamed = foams.as('mutable');
  const foamRead = foams.as('readonly');
  const gather = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8, 1], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      const column = d.vec2i(id.xy) + cornerOf();
      const here = columnAt(column);
      let power = d.f32(0);
      for (let side = 0; side < 4; side++) {
        const from = column + SIDES.$[side];
        if (!within(from - cornerOf())) continue;
        const there = columnAt(from);
        const edge = edgeOf(d.vec2f(there.x + there.z, there.x + there.y + there.z), d.vec2f(here.x + here.z, here.x + here.y + here.z));
        if (edge.kind !== Edge.open || there.x + there.y + there.z <= here.x + here.y + here.z) continue;
        power += held.$.columns[slotOf(from)].kept[side ^ 1] * (edge.lip - edge.foot);
      }
      spent.$[slotOf(column)] = power;
    }),
  });
  const blur = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8, 1], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      const column = d.vec2i(id.xy) + cornerOf();
      const own = columnAt(column);
      let sum = d.f32(0);
      for (let n = 0; n < 9; n++) {
        const at = column + d.vec2i(n % 3 - 1, std.intdiv(n, 3) - 1);
        if (!within(at - cornerOf())) continue;
        // The column's own weighs four, its sides two, its corners one, of sixteen; foam runs on
        // with the water, down and across, so a column takes none from water standing lower
        const there = columnAt(at);
        const lower = std.smoothstep(0.1, 0.5, own.x + own.y + own.z - (there.x + there.y + there.z));
        const weight = d.f32((2 - std.abs(n % 3 - 1)) * (2 - std.abs(std.intdiv(n, 3) - 1))) * (1 - lower);
        sum += spentRead.$[slotOf(at)] * weight;
      }
      foamed.$[slotOf(column)] = WHITEST * (1 - std.exp(-sum / 16 / SPENDS));
    }),
  });
  /** How white falling water landing about a window column makes it, from 0 to 1; 0 outside the window. */
  const foamAt = (column: d.v2i) => {
    'use gpu';
    if (!within(column - cornerOf())) return d.f32(0);
    return foamRead.$[slotOf(column)];
  };
  /** The white of falling water about a corner where four columns meet, the mean of theirs. */
  const foamAbout = (corner: d.v2i) => {
    'use gpu';
    return (foamAt(corner) + foamAt(corner - d.vec2i(1, 0)) + foamAt(corner - d.vec2i(0, 1)) + foamAt(corner - d.vec2i(1, 1))) * 0.25;
  };

  /** The water's surface: a quad over each column that holds water, a corner's normal across its neighbours. */
  const waveAt = (vertexIndex: number) => {
    'use gpu';
    const corner = quadOf(vertexIndex, false);
    if (corner.z === 0) return Wave({ position: NOWHERE, near: d.vec3f(), normal: d.vec3f(0, 1, 0), deep: 0, drift: d.vec2f(), churn: 0 });
    const column = columnAt(corner.xy - QUAD.$[corner.w]);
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
      churn: std.max(here.churn, foamChurn(foamAbout(corner.xy))),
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
    // The quad's two triangles meet along the diagonal its tips choose, as `splitsAcross` says
    const f = xz - d.vec2f(column);
    if (splitsAcross(column, water)) {
      if (f.x >= f.y) return low + (across - low) * f.x + (high - across) * f.y;
      return low + (along - low) * f.y + (high - along) * f.x;
    }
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
  /** The ceiling over a world column's ground in the window, `SKY` where none stands. */
  const ceilingOf = (column: d.v2i) => {
    'use gpu';
    if (!within(column - cornerOf())) return d.f32(SKY);
    return held.$.columns[slotOf(column)].ceiling;
  };
  /**
   * The space at height `y` over a world column in the window, as drawn: its floor, its water, and
   * its index as `intervalAt` counts them, 0 for the ground's and -1 where `y` is solid; -2 where
   * the column lies past the window.
   */
  const spaceAt = (column: d.v2i, y: number) => {
    'use gpu';
    if (!within(column - cornerOf())) return d.vec3f(0, 0, -2);
    const ground = columnAt(column);
    if (ground.x < 0) return d.vec3f(0, 0, -1);
    if (ground.x <= y && y < ceilingOf(column)) return d.vec3f(ground.x, ground.y, 0);
    const shelves = shelvesOf(column);
    for (let k = d.u32(0); k < shelves.y; k++) {
      const shelf = shelfAt(shelves.x + k);
      if (shelf.floor <= y && y < shelf.ceiling) return d.vec3f(shelf.floor, shelf.water, d.f32(k + 1));
    }
    return d.vec3f(0, 0, -1);
  };

  const leaseAt = terrain.water.leaseAt;
  /** The stored interval that feeds the far draw. -2 means the slot has no written image. */
  const storedSpaceAt = (column: d.v2i, y: number, stored: number) => {
    'use gpu';
    if (stored < 0 || pool.$.written[d.u32(stored)] === 0) return d.vec3f(0, 0, -2);
    const slot = d.u32(stored);
    const lane = inTile(column);
    const at = slot * COLUMNS + lane;
    const floor = d.f32((pool.$.floors[at >>> 1] >>> ((at & 1) * 16)) & 0xffff);
    const block = records.blockOf(slot);
    const entry = records.entryOf(block, lane);
    if (floor <= y && y < records.roofIn(entry.y)) {
      return d.vec3f(floor, pool.$.depths[at], 0);
    }
    const first = records.firstIn(block, entry.x);
    for (let k = d.u32(0); k < records.countIn(entry.y); k++) {
      const record = records.atRecord(first, k);
      const bottom = records.floorOf(record);
      if (bottom <= y && y < records.ceilingOf(record)) {
        return d.vec3f(bottom, records.valueOf(record, 1), d.f32(k + 1));
      }
    }
    return d.vec3f(0, 0, -1);
  };

  const mappedSpaceAt = (cell: d.v2i, y: number) => {
    'use gpu';
    const at = d.u32(cell.y * SPAN + cell.x);
    const word = map.$[WATERS + at];
    if (wetOf(word)) {
      const top = surfaceOf(word);
      const floor = groundUnder(at, top);
      if (floor <= y) {
        return d.vec3f(floor, top - floor, 0);
      }
    }
    return d.vec3f(0, 0, -2);
  };

  const previewSpaceAt = (column: d.v2i, y: number) => {
    'use gpu';
    const local = column - cornerOf();
    if (within(local) && !unbacked(local)) {
      return spaceAt(column, y);
    }
    const lease = leaseAt(std.bitShiftRight(column, d.vec2u(SIDE_SHIFT)));
    if (lease.y >= 0) {
      const index = d.u32(lease.y);
      if (hasBed(index, Awake(far.$.tiles[index]))) {
        // The ghost's workgroup already found the awake bed.
        return d.vec3f(0, 0, -2);
      }
    }
    const stored = storedSpaceAt(column, y, lease.x);
    if (stored.z > -2) return stored;
    const cell = column - where.$.levels[0].xy;
    if (std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(SPAN)))) {
      return mappedSpaceAt(cell, y);
    }
    // A tile outside the finest map still has the generator's column height and still water.
    const made = generatedColumn(column, 1, d.vec4f(2, 0, 0, 0));
    const floor = d.f32(heightOf(made.column));
    if (made.still !== 0 && floor <= y) {
      return d.vec3f(floor, std.max(stillOf(made.still) - floor, 0), 0);
    }
    return d.vec3f(0, 0, -2);
  };

  /** Fill's settlement only samples columns inside level 0. */
  const basinCold = (column: d.v2i, y: number) => {
    'use gpu';
    const lease = leaseAt(std.bitShiftRight(column, d.vec2u(SIDE_SHIFT)));
    // A requested awake bed still has to publish before Fill can consider it settled.
    if (lease.y >= 0) return d.vec3f(0, 0, -2);
    const stored = storedSpaceAt(column, y, lease.x);
    if (stored.z > -2) return stored;
    return mappedSpaceAt(column - where.$.levels[0].xy, y);
  };

  const basinNear = (column: d.v2i, y: number) => {
    'use gpu';
    const local = column - cornerOf();
    if (!within(local) || unbacked(local) || !readySlice(column, local)) return d.vec3f(0, 0, -2);
    const space = spaceAt(column, y);
    if (space.z < 0) return space;
    if (space.z === 0) return d.vec3f(space.x, held.$.columns[slotOf(column)].water, 0);
    const shelf = held.$.spaces[firstOf(held.$.columns[slotOf(column)].shelves) + d.u32(space.z) - 1];
    return d.vec3f(shelf.floor, shelf.water, space.z);
  };
  const basinTile = (index: number) => {
    'use gpu';
    const tile = Awake(far.$.tiles[index]);
    if (tile.slot === SHUT) return d.vec3i();
    return d.vec3i(tile.tile, std.select(d.i32(2), d.i32(1), hasBed(index, tile)));
  };
  const basinNearOutlet = (column: d.v2i, level: number) => {
    'use gpu';
    for (let side = d.u32(0); side < 4; side++) {
      const at = column + SIDES.$[side];
      const local = at - cornerOf();
      if (within(local)) continue;
      const n = ringAt(at);
      // The sea's water past the window's edge, or a lake's, which takes what spills as the sea does
      const kind = faceKind(ringed.$.codes[n].x);
      if (((kind === FACE.sea && ringSea.$[n] !== 0) || kind === FACE.lake) && heightOf(map.$[mapped(local)]) < level) return true;
    }
    return false;
  };
  const basinFarOutlet = (index: number, column: d.v2i, level: number) => {
    'use gpu';
    const tile = Awake(far.$.tiles[index]);
    const local = column - tile.tile * SIDE;
    for (let side = d.u32(0); side < 4; side++) {
      const kind = faceKind(awakeFace(tile, index, local + SIDES.$[side], side));
      if (kind !== FACE.lake && (kind !== FACE.sea || ((seaSides.$[index] >>> side) & 1) === 0)) continue;
      const along = std.select(local.x, local.y, side < 2);
      if (rim.$[index * 4 * SIDE + side * SIDE + d.u32(along)].x < d.f32(level)) return true;
    }
    return false;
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
      const ground = there.seen + shown.y;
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
  let near: Float32Array | undefined;
  const eventCopies = Array.from({ length: 2 }, () => new Int32Array(d.sizeOf(events.dataType) / 4));
  const depthCopies = Array.from({ length: 3 }, () => {
    const bytes = new ArrayBuffer(d.sizeOf(depths.dataType));
    return { words: new Uint32Array(bytes), values: new Float32Array(bytes) };
  });
  let read: (typeof depthCopies)[number] | undefined;
  const header = VOLUME * VOLUME * 4;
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
    decode(bytes): (typeof depthCopies)[number] {
      const latest = depthReader.latest;
      const copy = depthCopies.find((depths) => depths !== read && depths !== latest)!;
      copy.words.set(new Uint32Array(bytes));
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
  let churned: { x: number; z: number; churn: number; surface: number }[] = [];
  /** How many times the window's depths have been read back. */
  let readings = 0;

  function probeSlot(cx: number, cz: number) {
    if (!near) return undefined;
    const px = cx - near[0]!;
    const pz = cz - near[1]!;
    const at = 4 + (pz * PROBED + px) * 4;
    return px >= 0 && pz >= 0 && px < PROBED && pz < PROBED && near[at]! >= 0 ? at : undefined;
  }

  function bodySlot(cx: number, cz: number) {
    if (!near || probeSlot(cx, cz) === undefined) return undefined;
    const inset = (PROBED - BODY_PROBED + 1) / 2;
    const x = cx - near[0]! - inset;
    const z = cz - near[1]! - inset;
    if (x < 0 || z < 0 || x >= BODY_PROBED || z >= BODY_PROBED) return undefined;
    return (BODY_OFFSET + (z * BODY_PROBED + x) * 3) * 4;
  }

  function bodyInterval(at: number, y: number) {
    const probe = near!;
    if (probe[at]! <= y && y < probe[at + 1]!) return at;
    if (probe[at + 4]! <= y && y < probe[at + 5]!) return at + 4;
    return undefined;
  }

  function depthSlot(cx: number, cz: number) {
    if (!read) return undefined;
    const lx = cx - (read.words[header]! | 0);
    const lz = cz - (read.words[header + 1]! | 0);
    if (lx < 0 || lz < 0 || lx >= VOLUME || lz >= VOLUME) return undefined;
    const slot = (((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME);
    return slot * 4;
  }

  function depthsAt(x: number, z: number) {
    const cx = Math.floor(x);
    const cz = Math.floor(z);
    const probe = probeSlot(cx, cz);
    if (probe !== undefined) return { water: near![probe]!, lava: near![probe + 1]!, melt: near![probe + 2]!, ground: near![probe + 3]! };
    const at = depthSlot(cx, cz);
    if (at === undefined) return undefined;
    const { words, values } = read!;
    return { water: values[at]!, lava: values[at + 1]!, melt: std.unpack2x16float(words[at + 2]!).x, ground: values[at + 3]! };
  }

  /** The columns churned enough to spray in a read of the depths, the hardest first. */
  const churnedIn = ({ words, values }: (typeof depthCopies)[number]) => {
    const [cornerX, cornerZ] = [words[header]! | 0, words[header + 1]! | 0];
    const found: typeof churned = [];
    for (let slot = 0; slot < VOLUME * VOLUME; slot++) {
      const at = slot * 4;
      const packed = words[at + 2]!;
      const half = packed >>> 16;
      // Positive f16 encodings sort by value. Decode only the columns that can spray.
      if (half < SPRAY_HALF || half >= 0x8000 || values[at]! < WET) continue;
      const churn = std.unpack2x16float(packed).y;
      // A slot holds the column of the window that wraps to it
      const x = cornerX + (((((slot % VOLUME) - cornerX) % VOLUME) + VOLUME) % VOLUME);
      const z = cornerZ + ((((Math.floor(slot / VOLUME) - cornerZ) % VOLUME) + VOLUME) % VOLUME);
      found.push({ x: x + 0.5, z: z + 0.5, churn, surface: values[at + 3]! + values[at + 1]! + values[at]! });
    }
    return found.sort((a, b) => b.churn - a.churn).slice(0, SPRAYING);
  };
  const running: Running[] = [];
  const pouring: Running[] = [];
  const pourUpload = { count: 0, items: Array.from({ length: POURS }, () => ({ at: d.vec2i(), reach: 0, water: 0, lava: 0, hot: 0, y: 0, top: 0 })) };
  const probePoint = { column: d.vec2i(), height: 0 };

  /** The window's least tile when it last took its columns. */
  let corner: [number, number] | undefined;
  const windowCorner: [number, number] = [0, 0];
  const tileBytes = tiled.buffer.arrayBuffer;
  const tileBefore = new Int32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.before).offset, 2);
  const tileAfter = new Int32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.after).offset, 2);
  const tileVersions = new Uint32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.versions).offset, WINDOW_TILES);
  const tileReproject = new Uint32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.reproject).offset, 2);
  const tileSlots = new Uint32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.slots).offset, 2 * TILES * TILES);
  const tileAwake = new Uint32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.awake).offset, TILES * TILES);
  const tileLeaving = new Uint32Array(tileBytes, d.memoryLayoutOf(Tiles, (tiles) => tiles.leaving).offset, TILES * TILES);
  const stats = { claimed: 0, refused: 0, woken: 0, slept: 0, released: 0, settled: 0, awake: 0, stepping: 0, joined: 0, windowCapFrames: 0 };
  /** The lake whose reservoir owns tiles past the fine water, and whether its bank is cleared at the next record. */
  let lake: Lake | undefined;
  let clearing = false;
  /** The water's time in seconds, which a lake's fronts are timed by. */
  let seconds = 0;
  /**
   * The lakes found so far, by each of their tiles, the newest of each; whether a find is under
   * way; the tiles whose edits found no lake near, or the sea; and how the last find went.
   */
  const lakes = new Map<number, Lake>();
  let finding = false;
  let findsLakes = true;
  const unlaked = new Set<number>();
  let found = { ms: 0, tiles: 0 };
  /** Begins a lake's reservoir, as `startLake` says. */
  const startLake = (members: ReadonlyMap<number, Iterable<number>>, levels?: (key: number) => number | undefined) => {
    const free = (key: number) => {
      const [bx, bz] = placeOf(key);
      // A tile whose record this lake never drew holds water of its own, at a level of its own
      return !inWindow(bx, bz) && terrain.claimedOf(bx, bz) < 0 && !leases.awakeAt(key) && (levels?.(key) !== undefined || !terrain.recorded(bx, bz));
    };
    lake = createLake(members, free, recorded + 1, levels);
    for (const key of members.keys()) lakes.set(key, lake);
    terrain.lake = lake;
    clearing = true;
    farChanged = true;
    return lake;
  };
  /**
   * An edit at the tile `key`: a lake whose tiles lie about it takes the reservoir again, at the
   * levels it drew its tiles at; else, unless the tile found none before, the lake of water at the
   * sea's surface nearest it is found, over the frames its survey takes, and begins one.
   */
  const lakeAt = (key: number) => {
    if (finding || !findsLakes || unlaked.has(key)) return;
    const [bx, bz] = placeOf(key);
    // A lake known already goes on, never begun again: the records its tiles keep are its water
    const resume = (known: Lake) => {
      if (known !== lake) startLake(known.members, (tile) => (known.owns(tile) ? known.levelOf(tile) : undefined));
    };
    for (let n = 0; n < 9; n++) {
      const near = lakes.get(tileKey(bx + (n % 3) - 1, bz + Math.floor(n / 3) - 1));
      if (!near) continue;
      resume(near);
      return;
    }
    finding = true;
    const began = performance.now();
    findLake(terrain.survey, bx * SIDE + SIDE / 2, bz * SIDE + SIDE / 2).then(
      (result) => {
        finding = false;
        found = { ms: performance.now() - began, tiles: result && 'members' in result ? result.members.size : 0 };
        if (result && 'members' in result) {
          const known = [...result.members.keys()].map((tile) => lakes.get(tile)).find((near) => near !== undefined);
          if (known) resume(known);
          else startLake(result.members);
          return;
        }
        unlaked.add(key);
        if (result) for (const tile of result.sea) unlaked.add(tile);
      },
      () => {
        finding = false;
      },
    );
  };
  /** The tiles to write into their slots this frame, by key, and the list the GPU takes. */
  const writes = new Set<number>();
  const stored = Array.from({ length: WINDOW_TILES }, () => d.vec4i());
  const handedTiles = Array.from({ length: WINDOW_TILES }, () => d.vec4i());
  const handedGenerations = Array.from({ length: WINDOW_TILES / 4 }, () => d.vec4u());
  const footprint = new Set<number>();
  const preceding = new Set<number>();
  const moving = new Set<number>();
  let windowCap = false;
  let capacityDirty = true;
  let previousFree = -1;
  let previousRecords = -1;
  let previousLayout = -1;
  const delayedSlices = new Set<number>();
  let previousFloor = Number.NaN;

  const activityReader = readback.create(root, packets, { bytes: true, decode: (bytes) => new Uint32Array(bytes.slice(0)) });
  const { leases, live, pageLedger, admissions } = terrain.water;
  let attemptId = 0;
  let bedReports: Uint32Array | undefined;
  const askBed = (bx: number, bz: number, index: number) => {
    const row = leases.byIndex(index)!;
    leases.transition(row.key, { kind: 'bed', attempt: ++attemptId });
    terrain.bed(bx, bz, index, row.bedKey, row.attempt);
  };
  const farTiles = Array.from({ length: AWAKE }, () => ({ tile: d.vec2i(), slot: SHUT, fresh: 0, sides: d.vec4u(FACE.sealed << FACE_SHIFT), slots: d.vec4u(SHUT), edited: 0, generation: 0 }));
  /** The awake tiles' and the ring's words, and those the GPU holds, so that only what changed is sent. */
  const farWords = new Uint32Array(far.buffer.arrayBuffer);
  const ringWords = new Uint32Array(ringed.buffer.arrayBuffer);
  const farSent = farWords.slice();
  const ringSent = ringWords.slice();
  const wordOf = (pick: (awake: d.Infer<typeof Awake>) => unknown) => d.memoryLayoutOf(Awake, pick).offset / 4;
  const [TILE_AT, SLOT_AT, FRESH_AT] = [wordOf((a) => a.tile), wordOf((a) => a.slot), wordOf((a) => a.fresh)];
  const [SIDES_AT, SLOTS_AT, EDITED_AT] = [wordOf((a) => a.sides), wordOf((a) => a.slots), wordOf((a) => a.edited)];
  const GENERATION_AT = wordOf((awake) => awake.generation);
  const AWAKE_WORDS = d.sizeOf(Awake) / 4;
  const RING_SLOTTED = d.memoryLayoutOf(Ring, (ring) => ring.slotted).offset / 4;
  const RING_CAPPED = d.memoryLayoutOf(Ring, (ring) => ring.capped).offset / 4;
  const RING_EDITED = d.memoryLayoutOf(Ring, (ring) => ring.edited).offset / 4;
  const CODE_WORDS = RING_EDITED / (AROUND * AROUND);
  /** Sends the words of `buffer` that differ from those the GPU holds, from the first to the last. */
  const sendChanged = (buffer: { write(data: ArrayBuffer, options: { startOffset: number; endOffset: number }): void }, words: Uint32Array, sent: Uint32Array) => {
    let first = 0;
    while (first < words.length && words[first] === sent[first]) first++;
    if (first === words.length) return false;
    let last = words.length - 1;
    while (words[last] === sent[last]) last--;
    sent.set(words.subarray(first, last + 1), first);
    buffer.write(words.buffer as ArrayBuffer, { startOffset: first * 4, endOffset: (last + 1) * 4 });
    return true;
  };
  const past = { code: FACE.sealed << FACE_SHIFT, slot: SHUT, generation: 0 };
  /** Whether the awake tiles changed since the GPU last took them, the indices it steps and the window's moves. */
  let farChanged = false;
  let basinLayout = 0;
  /** The record a tile last settled in, whose slot its neighbours read until the next refreshes them. */
  let recorded = 0;
  let settledAt = -1;
  let high = 0;
  let moves = 0;
  /**
   * The packet the steps add to, and the one copied out and not yet read: the generations and
   * window moves as it began.
   */
  let filling = { generations: leases.packetGenerations(), moves, frame: 0 };
  let copied: typeof filling | undefined;
  let packetAt = 0;

  const queue = new Set<number>();
  let serving = false;
  /** Wakes the waiting tiles into the free entries, nearest the eye first. */
  const serve = () => {
    if (!corner || !queue.size) return;
    const [cx, cz] = [corner[0] + TILES / 2, corner[1] + TILES / 2];
    while (leases.freeIndex() >= 0) {
      let [nearest, near] = [-1, Infinity];
      for (const key of queue) {
        if (!leases.at(key) && leases.free <= WINDOW_TILES) continue;
        const [bx, bz] = placeOf(key);
        const away = Math.hypot(bx + 0.5 - cx, bz + 0.5 - cz);
        if (away < near) [nearest, near] = [key, away];
      }
      if (near === Infinity) return;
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
    const had = leases.awakeAt(key);
    if (had) {
      had.quiet = 0;
      return had.index;
    }
    if (!leases.at(key) && leases.free <= WINDOW_TILES) {
      if (!queue.has(key)) stats.refused++;
      queue.add(key);
      return -1;
    }
    // Past the budget a wake waits, its faces closed, until an entry sleeps; while any waits, a
    // free entry goes to the waiting tile nearest the eye
    const index = leases.freeIndex();
    if (index < 0 || (queue.size > 0 && !serving)) {
      queue.add(key);
      return -1;
    }
    queue.delete(key);
    if (!leases.transition(key, { kind: 'request', index })) {
      stats.refused++;
      return -1;
    }
    askBed(bx, bz, index);
    farChanged = true;
    stats.woken++;
    return index;
  };
  const sleep = (index: number, window = false) => {
    const row = leases.byIndex(index)!;
    const [bx, bz] = placeOf(row.key);
    terrain.unbed(bx, bz, index);
    leases.transition(row.key, { kind: window ? 'window' : 'sleep' });
    farChanged = true;
  };
  /** What lies past a tile's side, as `Awake.sides` gives it, and the slot of its water where it is not awake and has one. */
  const readPast = (bx: number, bz: number) => {
    past.slot = SHUT;
    past.generation = 0;
    if (inWindow(bx, bz)) {
      past.code = (live.has(tileKey(bx, bz)) ? FACE.window : FACE.sealed) << FACE_SHIFT;
      return;
    }
    const row = leases.awakeAt(tileKey(bx, bz));
    if (row) {
      past.code = row.encoded ? tileFace(row.index) : FACE.held << FACE_SHIFT;
      if (row.encoded) {
        past.slot = row.slot;
        past.generation = row.bedKey;
      }
      return;
    }
    if (lake?.owns(tileKey(bx, bz))) {
      past.code = FACE.lake << FACE_SHIFT;
      return;
    }
    const slot = terrain.poolOf(bx, bz);
    // The GPU's sea masks tell which of the generator's untouched tiles are wholly sea.
    past.code = (slot >= 0 || terrain.touched(bx, bz) ? FACE.sealed : FACE.sea) << FACE_SHIFT;
    if (slot >= 0) past.slot = slot;
  };
  /** The least and the most tile, by x then z, of the columns a pour reaches. */
  const spanOf = ({ at, reach }: Running) =>
    [Math.ceil(at[0] - reach), Math.ceil(at[1] - reach), Math.floor(at[0] + reach), Math.floor(at[1] + reach)].map((column) => Math.floor(column / SIDE));
  /** Calls `each` with every tile a pour of water reaches. */
  const sourcedTiles = (pour: Running, each: (bx: number, bz: number) => unknown) => {
    if (pour.water === 0 && pour.lava === 0) return;
    const [x0, z0, x1, z1] = spanOf(pour);
    for (let bz = z0!; bz <= z1!; bz++) for (let bx = x0!; bx <= x1!; bx++) each(bx, bz);
  };
  const grantOf = (pour: Running): Grant => {
    if (pour.left <= 0) return { kind: 'ended' };
    let grant: Grant = { kind: 'granted' };
    sourcedTiles(pour, (bx, bz) => {
      const key = tileKey(bx, bz);
      if (inWindow(bx, bz)) {
        if (!live.has(key)) grant = { kind: 'blocked', reason: 'window capacity' };
      } else if (pour.water !== 0) {
        const row = leases.awakeAt(key);
        if (row?.state !== 'active') grant = { kind: 'blocked', reason: row ? 'bed pending' : 'queued' };
      }
    });
    return grant;
  };

  /**
   * Takes a packet: lays the tiles that moved far enough, wakes what a head asks for, and puts to
   * sleep the tiles quiet for `SLEEPS` packets in a row. An entry that changed since the packet
   * began, and the ring when the window moved, are dropped: a head stands until it is answered,
   * so the next packet asks again.
   */
  /**
   * Whether an awake tile's water stood at one level through the packet: its wet surfaces within
   * `FLAT` of each other, no dry column's bed under them and no water in a space over a ground.
   */
  const levelOf = (act: Uint32Array, index: number, marks: number) => {
    if (marks & SPACED) return false;
    const [highest, lowest, dry] = [act[LEVELLED + index * 3]!, act[LEVELLED + index * 3 + 1]!, act[LEVELLED + index * 3 + 2]!];
    if (highest === 0) return true;
    const low = LEVELLED_TOP - lowest / 1024;
    return highest / 1024 - low <= FLAT && (dry === 0 || LEVELLED_TOP - dry / 1024 >= low - WET);
  };
  const keepAwake = (act: Uint32Array, packet: typeof filling) => {
    farChanged = true;
    // The tiles each pour of water reaches, once a packet rather than once an awake tile
    const spans = running.filter((pour) => pour.water !== 0).map(spanOf);
    const sourced = (bx: number, bz: number) => spans.some(([x0, z0, x1, z1]) => bx >= x0! && bx <= x1! && bz >= z0! && bz <= z1!);
    for (let index = 0; index < high; index++) {
      const row = leases.byIndex(index);
      if (row?.state !== 'active' || row.generation !== packet.generations[index]) continue;
      const [bx, bz] = placeOf(row.key);
      if (inWindow(bx, bz)) continue;
      const moved = act[index * 2]! / MILLIONTHS;
      const marks = act[index * 2 + 1]!;
      // A head at a tile waiting for an entry keeps nothing awake: the tile asked, and the entry
      // it waits for is freed by a sleep
      let heads = marks & 15;
      SIDE_OFFSETS.forEach(([dx, dz], side) => {
        if (queue.has(tileKey(bx + dx, bz + dz))) heads &= ~(1 << side);
      });
      const loud = (marks & FLOWING) !== 0 || heads !== 0 || row.attempt !== 0 || sourced(bx, bz);
      if (row.sinceLaid + moved >= LAYS_AT) {
        terrain.watered(bx, bz);
        row.sinceLaid = 0;
      } else row.sinceLaid += moved;
      SIDE_OFFSETS.forEach(([dx, dz], side) => {
        if (marks & (1 << side)) wake(bx + dx, bz + dz);
      });
      row.quiet = loud ? 0 : row.quiet + 1;
      // A lake's tile settled at one level joins its reservoir, or waits for a free settle
      if (row.quiet >= SLEEPS && lake?.member(row.key) && !terrain.touched(bx, bz) && levelOf(act, index, marks)) {
        if (terrain.settle(bx, bz, index, true)) {
          sleep(index);
          stats.slept++;
          stats.joined++;
          lake.joining(row.key);
          settledAt = recorded;
        } else row.quiet = SLEEPS - 1;
        continue;
      }
      if (row.quiet >= SLEEPS) {
        sleep(index);
        stats.slept++;
        // Back at rest, its slot goes back to the free list; settled at one level, the level
        // stands in for the generator's and the slot goes back too
        if ((marks & DIFFERS) === 0 && terrain.release(bx, bz)) stats.released++;
        else if (levelOf(act, index, marks) && terrain.settle(bx, bz, index)) {
          stats.settled++;
          settledAt = recorded;
        }
        else terrain.watered(bx, bz);
      }
    }
    if (!corner || packet.moves !== moves) return;
    moving.clear();
    // The window's tiles off their rest take slots, and those beside them that hold water; a
    // tile with a slot at rest, with none beside it off its rest, for `SLEEPS` packets gives it back
    const windowed = (from: number, n: number) => (act[from + (n >>> 5)]! >>> (n & 31)) & 1;
    const stirring = new Set<number>();
    for (let n = 0; n < TILES * TILES; n++) {
      const [tx, tz] = [corner[0] + (n % TILES), corner[1] + Math.floor(n / TILES)];
      const key = tileKey(tx, tz);
      if (windowed(WINDOWED + 4, n)) moving.add(key);
      if (!windowed(WINDOWED, n)) continue;
      stirring.add(key);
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
      const row = leases.at(key);
      if (!row) continue;
      if (stirring.has(key)) row.calm = 0;
      else {
        if (row.calm++ === 0) writes.add(key);
        if (row.calm >= SLEEPS && terrain.release(tx, tz)) {
          capacityDirty = true;
          stats.released++;
        }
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
    const key = tileKey(bx, bz);
    const had = terrain.claimedOf(bx, bz);
    if (!live.has(key)) return;
    if (terrain.claim(bx, bz) < 0) stats.refused++;
    else {
      if (had < 0) stats.claimed++;
      if (had < 0) capacityDirty = true;
      if (leases.at(key)?.state !== 'window') leases.transition(key, { kind: 'window' });
      writes.add(key);
    }
  };

  return {
    cells,
    columnAt,
    surfaceAt,
    ceilingOf,
    spaceAt,
    previewSpaceAt,
    basinNear, basinTile, basinCold, basinNearOutlet, basinFarOutlet,
    get basinLayout() { return basinLayout; },
    warmthAt,
    /** The window's corner, in world columns. */
    cornerOf,
    foamAt,
    /** The power falling water spends in each window column and the white it makes there, by slot, for tests to read. */
    energies,
    foams,
    /** Records how white falling water makes each window column it lands in, for `foamAt`, into a compute pass. */
    recordFoam(pass: TgpuComputePass) {
      gather.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
      blur.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
    },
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
    farSpaceAt,
    farSpacesOf,
    farFloorOf,
    farBesideOf,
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
      const ground = there.seen + shown.y;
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
    /** Whether the live window owns this column's shelves, rather than its stored tile. */
    ownsShelves: (column: d.v2i) => {
      'use gpu';
      const local = column - cornerOf();
      return within(local) && !unbacked(local);
    },

    /**
     * Pours water and lava, in cells a second, on each column within `reach` of a point for
     * `seconds` of the steps, the water into each column's open space at height `y`, its highest
     * without. With `hot`, lava wells only from hot rock, a volcano's. Lava pours
     * only in the window. At most 16 pours can be requested at once. Waiting for room leaves the
     * requested time intact. A pour that runs its time calls `ended`. With `top`, the water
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
      const { seconds, reach = 0.5, water = 0, lava = 0, hot = false, y = SKY / 2, top = 0, ended } = options;
      const pour: Running = { at: [Math.floor(x), Math.floor(z)], reach, water, lava, hot, top, left: seconds, share: 1, y, ended };
      // Whoever steps a column pours on it: the window's tiles take slots, the tiles past it wake
      const source = () =>
        sourcedTiles(pour, (bx, bz) => {
          claimFor(bx, bz);
          if (pour.water !== 0) wake(bx, bz);
        });
      running.push(pour);
      source();
      if (water > 0) lakeAt(tileKey(Math.floor(x / SIDE), Math.floor(z / SIDE)));
      return {
        get state() { return grantOf(pour); },
        move(x: number, z: number, changes: { seconds: number; reach?: number; water?: number; y?: number; top?: number }) {
          if (!running.includes(pour)) return false;
          pour.at = [Math.floor(x), Math.floor(z)];
          pour.left = changes.seconds;
          pour.reach = changes.reach ?? pour.reach;
          pour.water = changes.water ?? pour.water;
          pour.y = changes.y ?? pour.y;
          pour.top = changes.top ?? pour.top;
          source();
          if (pour.water > 0) lakeAt(tileKey(Math.floor(x / SIDE), Math.floor(z / SIDE)));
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
      return !read || read.words[header + 2] === 0;
    },

    /** Wakes the tile at `bx, bz` past the window: its water runs from the next frame on, until it is quiet for a second. */
    wake,

    /** The awake tiles stepping, using captured GPU bed status when supplied. */
    awakeSlots: (status?: readonly d.v2u[]) => farTiles.flatMap((tile, index) => {
      const row = leases.byIndex(index);
      if (tile.slot === SHUT || !row) return [];
      const published = status ? status[index]?.x === row.bedKey : row.state === 'active';
      return published ? [[tile.tile.x, tile.tile.y, tile.slot, index] as const] : [];
    }),

    /** Each awake tile's flows, as the window's columns keep theirs, 16 × 16 a tile by its awake index. */
    farFlows,

    /**
     * Begins a lake's reservoir over the tiles `members`, each by key with its columns' generated
     * heights, x fastest: it owns those past the window holding no water of their own, each at the
     * level `levels` gives or the generator's still level, and the fine water trades with it from
     * the next record. An edit beside a lake of water at the sea's surface finds and begins one.
     */
    startLake,

    /** Whether an edit beside a lake of water at the sea's surface finds and begins its reservoir. */
    get findsLakes() {
      return findsLakes;
    },
    set findsLakes(finds: boolean) {
      findsLakes = finds;
    },

    /** How long the last lake found took to find, in milliseconds, and its tiles, 0 where it found none. */
    get found() {
      return found;
    },

    /** The lake whose reservoir owns tiles, if one began. */
    get lake() {
      return lake;
    },

    /**
     * The tiles given their own water so far and those refused it with the pools full; those woken,
     * put to sleep and whose slots went back; those awake and stepping now, and waiting.
     */
    /** The events handed to the CPU so far, and the times a column waited a step for room to tell of its own, as last read. */
    get events() {
      return { heard: seen, waited };
    },
    get pooled() {
      return { ...stats, waiting: queue.size, windowCap };
    },

    /**
     * The largest pools of molten lava in the window as last read back, the largest first: the
     * middle of each tile of `TILE` columns' lava and how many columns of it hold lava, each
     * counted by its heat.
     */
    pools(count: number) {
      if (!read) return [];
      const { words, values } = read;
      const [cornerX, cornerZ] = [words[header]! | 0, words[header + 1]! | 0];
      const side = VOLUME / TILE;
      const tiles = Array.from({ length: side * side }, () => ({ x: 0, y: 0, z: 0, columns: 0 }));
      for (let z = 0; z < VOLUME; z++) {
        for (let x = 0; x < VOLUME; x++) {
          const slot = (((cornerZ + z) % VOLUME) + VOLUME) % VOLUME * VOLUME + ((((cornerX + x) % VOLUME) + VOLUME) % VOLUME);
          const at = slot * 4;
          const lava = values[at + 1]!;
          const glow = lava > WET ? std.unpack2x16float(words[at + 2]!).x : 0;
          if (glow <= 0) continue;
          const tile = tiles[Math.floor(z / TILE) * side + Math.floor(x / TILE)]!;
          tile.x += (cornerX + x + 0.5) * glow;
          tile.y += (values[at + 3]! + lava) * glow;
          tile.z += (cornerZ + z + 0.5) * glow;
          tile.columns += glow;
        }
      }
      return tiles
        .filter(({ columns }) => columns > 0)
        .sort((a, b) => b.columns - a.columns)
        .slice(0, count)
        .map(({ x, y, z, columns }) => ({ x: x / columns, y: y / columns, z: z / columns, columns }));
    },

    /**
     * The columns of the window whose water churns hardest as last read back, where falls land,
     * the hardest first, at most `SPRAYING`: each column's middle and its churn.
     */
    churning: () => churned,

    /** How many times the window's depths have been read back, which `waterAt` answers from. */
    readings: () => readings,

    /** Water depth as last read back, optionally on a specific floor. */
    waterAt(x: number, z: number, floor?: number) {
      const cx = Math.floor(x);
      const cz = Math.floor(z);
      if (floor !== undefined) {
        const body = bodySlot(cx, cz);
        if (body !== undefined) {
          const interval = bodyInterval(body, floor + 0.5);
          if (interval !== undefined && near![interval] === floor) return near![interval + 2]! - floor;
        }
        const depth = depthsAt(x, z);
        return depth?.ground === floor ? depth.water : undefined;
      }
      const probe = probeSlot(cx, cz);
      if (probe !== undefined) return near![probe];
      const at = depthSlot(cx, cz);
      return at === undefined ? undefined : read!.values[at];
    },

    /**
     * The water and lava over a world column as last read back, in cells deep, and the lava's
     * heat and the ground they lie on, or undefined outside the captured footprint.
     */
    depthsAt,

    /** Surface of the water containing a point, null for dry and undefined where unknown. */
    surfaceAtPoint(x: number, y: number, z: number) {
      const body = bodySlot(Math.floor(x), Math.floor(z));
      if (body !== undefined) {
        const at = bodyInterval(body, y);
        if (at === undefined) return null;
        const floor = near![at]!;
        const top = near![at + 2]!;
        return top - floor > WET && y < top ? top : null;
      }
      const depths = depthsAt(x, z);
      if (!depths) return undefined;
      const floor = depths.ground + depths.lava;
      const top = floor + depths.water;
      return depths.water > WET && floor <= y && y < top ? top : null;
    },

    /** Drift of the ground interval of a probed column, in cells a second along x and z. */
    driftAt(x: number, z: number): [number, number] | undefined {
      const probe = probeSlot(Math.floor(x), Math.floor(z));
      if (probe === undefined) return undefined;
      const at = DRIFT_OFFSET * 4 + (probe / 4 - 1) * 2;
      return [near![at]!, near![at + 1]!];
    },

    /** Drift of the probed interval holding a point, in cells a second along x and z. */
    currentAt(x: number, y: number, z: number) {
      const body = bodySlot(Math.floor(x), Math.floor(z));
      if (body === undefined) return undefined;
      const at = bodyInterval(body, y);
      if (at === undefined) return undefined;
      const drift = body + 8 + (at === body ? 0 : 2);
      return { x: near![drift]!, z: near![drift + 1]!, ground: near![at + 3] === 0 };
    },

    /**
     * Runs the steps due for the frame's time, after the terrain records, hands `told` the cells
     * of glass and rock and the burned columns the GPU told of since the last read, and reads back
     * the columns about `x`, `z`, including their spaces at the player's height `y`.
     */
    record(frame: Frame, told: (kind: number, x: number, y: number, z: number) => void, x: number, y: number, z: number) {
      recorded++;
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
        readings++;
      }
      near = probeReader.take() ?? near;
      probePoint.column.x = Math.floor(x);
      probePoint.column.y = Math.floor(z);
      probePoint.height = y;
      probeAt.write(probePoint);

      const due = sim.update(frame.dt);
      seconds += due * sim.step;
      pace.alpha = sim.alpha;
      pace.lake = lake?.head ?? LEVEL;
      paced.write(pace);
      if (lake) {
        lake.frame = recorded;
        lake.seconds = seconds;
      }
      // A lake begun since the last record banks from 0
      if (clearing) {
        root.unwrap(frame.encoder).clearBuffer(root.unwrap(terrain.pools), BANK_AT, 8);
        clearing = false;
      }
      // A tile a pour reaches stays awake past the window, which may have left it since it began
      if (due > 0) for (const pour of running) if (pour.water !== 0) sourcedTiles(pour, wake);
      for (const [index, key, generation, attempt] of terrain.bedded) {
        const row = leases.byIndex(index);
        if (!row || row.key !== key || row.bedKey !== generation || row.attempt !== attempt) continue;
        leases.transition(key, { kind: 'encoded', attempt });
        farTiles[index]!.fresh = row.state === 'active' || row.handed ? 0 : 1;
        farChanged = true;
      }
      bedReports = terrain.water.takeBeds() ?? bedReports;
      if (bedReports) {
        for (let index = 0; index < high; index++) {
          const row = leases.byIndex(index);
          if (!row?.encoded || !row.attempt) continue;
          const report = bedReports[index * 2 + 1]!;
          if ((report >>> 1) !== row.attempt) continue;
          const [bx, bz] = placeOf(row.key);
          if ((report & 1) !== 0 && bedReports[index * 2] === row.bedKey) {
            const fresh = row.state === 'requested';
            leases.transition(row.key, { kind: 'done', attempt: row.attempt });
            basinLayout++;
            if (fresh) terrain.watered(bx, bz);
          } else {
            stats.refused++;
            askBed(bx, bz, index);
          }
          farChanged = true;
        }
      }
      // As the window moves, the tiles leaving give their water and flows to their slots and wake,
      // and those coming in take theirs, and an awake tile's flows; bed work for a tile the window
      // takes is cancelled with its entry
      const origin = terrain.origins[0]!;
      const nowX = (origin.x + MARGIN) / SIDE;
      const nowZ = (origin.y + MARGIN) / SIDE;
      const moved = !corner || corner[0] !== nowX || corner[1] !== nowZ;
      const reslice = terrain.floor !== previousFloor && Number.isFinite(previousFloor);
      previousFloor = terrain.floor;
      terrain.water.receiveDepartures((key, wet) => {
        const [bx, bz] = placeOf(key);
        // Its water at rest stands at the still the window read, a record's where it has one; a
        // lake's tile left at rest goes back to its reservoir
        if (wet === 0 && terrain.release(bx, bz, true)) {
          stats.released++;
          if (lake?.member(key) && !terrain.touched(bx, bz)) lake.rejoin(key);
        } else terrain.watered(bx, bz);
        capacityDirty = true;
        farChanged = true;
      });
      const was = corner !== undefined;
      const fromX = corner?.[0] ?? nowX;
      const fromZ = corner?.[1] ?? nowZ;
      if (moved) {
        windowCorner[0] = nowX;
        windowCorner[1] = nowZ;
        corner = windowCorner;
        footprint.clear();
        for (let n = 0; n < WINDOW_TILES; n++) {
          const key = tileKey(nowX + n % TILES, nowZ + Math.floor(n / TILES));
          footprint.add(key);
          queue.delete(key);
        }
        moves++;
      }
      let handingOff = 0;
      let admitting = moved || reslice;
      let layoutsChanged = false;
      const layout = terrain.water.layoutEpoch;
      if (capacityDirty || admitting || terrain.edited.length || leases.free !== previousFree || pageLedger.epoch !== previousRecords || layout !== previousLayout) {
        preceding.clear();
        for (const key of live) preceding.add(key);
        admitting = terrain.water.coverWindow(footprint) || admitting;
        layoutsChanged = layout !== previousLayout || terrain.edited.length > 0;
        ringWords[RING_SLOTTED] = ringWords[RING_SLOTTED + 1] = 0;
        for (let n = 0; n < WINDOW_TILES; n++) {
          const key = tileKey(nowX + n % TILES, nowZ + Math.floor(n / TILES));
          if (live.has(key)) ringWords[RING_SLOTTED + (n >>> 5)]! |= 1 << (n & 31);
        }
        windowCap = live.size < WINDOW_TILES;
        ringWords[RING_CAPPED] = Number(windowCap);
        previousFree = leases.free;
        previousRecords = pageLedger.epoch;
        previousLayout = layout;
        capacityDirty = false;
        farChanged = true;
      }
      if (admitting || layoutsChanged) {
        tileBefore[0] = fromX;
        tileBefore[1] = fromZ;
        tileAfter[0] = nowX;
        tileAfter[1] = nowZ;
        tileReproject.fill(0);
        tileSlots.fill(SHUT, 0, WINDOW_TILES);
        tileAwake.fill(SHUT);
        tileLeaving.fill(SHUT);
        for (let n = 0; n < WINDOW_TILES; n++) {
          const tx = n % TILES;
          const tz = Math.floor(n / TILES);
          const lx = fromX + tx;
          const lz = fromZ + tz;
          const leaves = lx < nowX || lz < nowZ || lx >= nowX + TILES || lz >= nowZ + TILES;
          const oldKey = tileKey(lx, lz);
          const losing = !live.has(oldKey);
          if (losing) delayedSlices.delete(oldKey);
          else if (reslice && terrain.water.sliceVersion(oldKey) !== 0) delayedSlices.add(oldKey);
          const reproject = delayedSlices.has(oldKey);
          if (reproject) {
            admitting = true;
            if (terrain.water.publishedLayout(oldKey)) delayedSlices.delete(oldKey);
          }
          if (was && preceding.has(oldKey) && (losing || reproject)) {
            let old = leases.at(oldKey);
            if (!old) {
              if (terrain.claim(lx, lz) < 0) throw new Error('A departing window tile has no reserved slot');
              stats.claimed++;
              old = leases.at(oldKey)!;
            }
            tileSlots[n] = old.slot;
            if (losing) leases.transition(oldKey, { kind: 'hand' });
            if (reproject) {
              const into = (lz - nowZ) * TILES + lx - nowX;
              tileReproject[into >>> 5]! |= 1 << (into & 31);
            }
            if (leaves && moving.delete(oldKey)) {
              terrain.watered(lx, lz);
              const index = wake(lx, lz);
              if (index >= 0) {
                leases.byIndex(index)!.handed = true;
                tileLeaving[n] = index;
              }
            }
            const generation = leases.at(oldKey)!.generation;
            const job = handedTiles[handingOff]!;
            job.x = lx;
            job.y = lz;
            job.z = old.slot;
            job.w = losing ? (leases.awakeAt(oldKey) ? 1 : 3) : 0;
            if (losing) terrain.water.departed(oldKey, old.slot, generation);
            handedGenerations[handingOff >>> 2]![handingOff & 3] = generation;
            handingOff++;
          }
        }
        for (let n = 0; n < WINDOW_TILES; n++) {
          const bx = nowX + n % TILES;
          const bz = nowZ + Math.floor(n / TILES);
          const key = tileKey(bx, bz);
          tileVersions[n] = terrain.water.sliceVersion(key);
          if (live.has(key) && !preceding.has(key)) {
            // A lake's tile coming in takes its water from the reservoir
            lakes.get(key)?.leave(key);
            const woke = leases.awakeAt(key);
            if (woke) {
              if (woke.state === 'active') tileAwake[n] = woke.index;
              sleep(woke.index, true);
              if (!woke.filled && !woke.encoded) terrain.release(bx, bz);
            } else if (leases.at(key)?.state === 'sleeping') leases.transition(key, { kind: 'window' });
          }
          const slot = terrain.claimedOf(bx, bz);
          tileSlots[WINDOW_TILES + n] = slot >= 0 ? slot : SHUT;
        }
        tiled.buffer.write(tileBytes);
      }
      // An edit wakes its tiles past the window and the eight about each, or lays an awake one's bed
      // and rims again
      if (terrain.edited.length) farChanged = true;
      // A settled tile's slot goes back as the terrain records the frame after; its neighbours read its record from then
      if (settledAt >= 0 && recorded > settledAt) {
        farChanged = true;
        settledAt = -1;
      }
      for (const key of terrain.edited) {
        const [bx, bz] = placeOf(key);
        for (let dz = -1; dz <= 1; dz++) {
          for (let dx = -1; dx <= 1; dx++) {
            const row = leases.awakeAt(tileKey(bx + dx, bz + dz));
            if (row?.state === 'active' || (row?.encoded && row.key === key)) {
              askBed(bx + dx, bz + dz, row.index);
              row.quiet = 0;
            }
            wake(bx + dx, bz + dz);
          }
        }
        lakeAt(key);
      }
      const act = activityReader.take();
      if (act && copied) {
        lake?.banked(act[ACTIVITY]!, act[ACTIVITY + 1]!, copied.frame);
        keepAwake(act, copied);
        copied = undefined;
      }
      serve();
      if (windowCap) stats.windowCapFrames++;
      if (farChanged || moved) {
        terrain.water.uploadLeases();
        high = 0;
        let stepping = 0;
        for (let index = 0; index < AWAKE; index++) {
          const tile = farTiles[index]!;
          const row = leases.byIndex(index);
          if (!row?.encoded) {
            tile.slot = SHUT;
            continue;
          }
          const [bx, bz] = placeOf(row.key);
          if (inWindow(bx, bz)) {
            tile.slot = SHUT;
            continue;
          }
          high = index + 1;
          if (row.state === 'active') stepping++;
          tile.tile.x = bx;
          tile.tile.y = bz;
          tile.slot = row.slot;
          tile.generation = row.bedKey;
        }
        for (let index = 0; index < high; index++) {
          const tile = farTiles[index]!;
          if (tile.slot === SHUT) continue;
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
          farWords[at + GENERATION_AT] = tile.generation;
        });
        if (sendChanged(far.buffer, farWords, farSent)) basinLayout++;
        for (let n = 0; n < AROUND * AROUND; n++) {
          const bx = nowX + (n % AROUND) - 1;
          const bz = nowZ + Math.floor(n / AROUND) - 1;
          readPast(bx, bz);
          ringWords[n * CODE_WORDS] = faceKind(past.code) === FACE.window ? FACE.sealed << FACE_SHIFT : past.code;
          ringWords[n * CODE_WORDS + 1] = past.slot;
          ringWords[n * CODE_WORDS + 2] = terrain.touched(bx, bz) ? 1 : 0;
          ringWords[n * CODE_WORDS + 3] = past.generation;
        }
        ringWords[RING_EDITED] = ringWords[RING_EDITED + 1] = 0;
        for (let n = 0; n < TILES * TILES; n++) if (terrain.touched(nowX + (n % TILES), nowZ + Math.floor(n / TILES))) ringWords[RING_EDITED + (n >>> 5)]! |= 1 << (n & 31);
        if (sendChanged(ringed.buffer, ringWords, ringSent)) basinLayout++;
        stats.awake = leases.awake;
        stats.stepping = stepping;
        farChanged = false;
      }
      // A pour runs, and its clock with it, only while every column its water reaches is stepped: a
      // tile past the window waiting for an entry or a slot holds it back, so it owes nothing
      if (due > 0) {
        pouring.length = 0;
        const elapsed = due * sim.step;
        for (const pour of running) {
          if (grantOf(pour).kind !== 'granted') continue;
          const active = Math.min(pour.left, elapsed);
          pour.share = active / elapsed;
          pour.left -= active;
          pouring.push(pour);
        }
        for (let n = running.length - 1; n >= 0; n--) {
          const pour = running[n]!;
          if (pour.left > 0) continue;
          running.splice(n, 1);
          pour.ended?.();
        }
        pourUpload.count = pouring.length;
        for (let n = 0; n < POURS; n++) {
          const pour = pouring[n];
          const item = pourUpload.items[n]!;
          item.at.x = pour?.at[0] ?? 0;
          item.at.y = pour?.at[1] ?? 0;
          item.reach = pour?.reach ?? 0;
          item.water = pour ? pour.water * pour.share : 0;
          item.lava = pour ? pour.lava * pour.share : 0;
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
        if (slot < 0 || !live.has(key)) continue;
        const tile = stored[writing++]!;
        tile.x = tx;
        tile.y = tz;
        tile.z = slot;
        terrain.watered(tx, tz);
      }
      writes.clear();
      if (writing > 0) storing.write(stored);
      const priming = farTiles.some((tile) => tile.slot !== SHUT && tile.fresh !== 0);
      const packing = !copied && frame.time - packetAt >= PACKET;
      // The volume filled again or was edited: the spaces are listed anew into the other half
      const relisting = terrain.raised !== raised || admitting || layoutsChanged;
      raised = terrain.raised;
      if (relisting) root.unwrap(frame.encoder).clearBuffer(root.unwrap(shelfDraws), 16, 8);
      if (handingOff) {
        handing.write(handedTiles);
        handGenerations.write(handedGenerations);
      }
      const pass = frame.encoder.beginComputePass();
      if (handingOff) {
        hand.with(pass).dispatchWorkgroups(handingOff);
      }
      if (admitting) admit.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
      if (handingOff) records.store.recycle.with(pass).dispatchWorkgroups(1);
      if (relisting) {
        want.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
        remap.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
      }
      if (moved) seaRing.with(pass).dispatchWorkgroups(AROUND * AROUND);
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
      if (priming) for (const tile of farTiles) if (tile.slot !== SHUT) tile.fresh = 0;
      if (writing > 0) {
        store.with(pass).dispatchWorkgroups(writing);
      }
      if (packing) differ.with(pass).dispatchWorkgroups(TILES * TILES);
      probe.with(pass).dispatchWorkgroups(1);
      pass.end();
      // A packet copies the activity out and clears it, with the next read waiting for the last
      if (packing) {
        const raw = root.unwrap(frame.encoder);
        raw.copyBufferToBuffer(root.unwrap(activities), 0, root.unwrap(packets), 0, ACTIVITY * 4);
        raw.copyBufferToBuffer(root.unwrap(terrain.pools), BANK_AT, root.unwrap(packets), ACTIVITY * 4, 8);
        raw.clearBuffer(root.unwrap(activities));
        copied = { ...filling, frame: recorded };
        filling = { generations: leases.packetGenerations(), moves, frame: 0 };
        packetAt = frame.time;
        activityReader.request();
      }
      eventReader.capture(frame);
      depthReader.capture(frame);
      activityReader.capture(frame);
      terrain.water.captureRoom(frame);
      terrain.water.captureConfirmations(frame);
      probeReader.request();
      probeReader.capture(frame);
    },

    initAsync: () => Promise.all([hand, admit, want, remap, flow, accept, move, store, differ, probe, prime, seaRing, farFlow, farAccept, farMove, gather, blur].map((kernel) => kernel.initAsync())),

    destroy() {
      for (const made of [cells, shelfDraws, events, pours, depths, probes, middles, warmth, farFlows, activities, packets, ringSeas, eventReader, depthReader, probeReader, activityReader, energies, foams]) made.destroy();
    },
  };
}

export type Fluid = ReturnType<typeof create>;
