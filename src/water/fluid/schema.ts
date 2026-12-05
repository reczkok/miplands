import { bindings, passes } from '@typegpu/kit';
import { d, std, tgpu } from 'typegpu';
import { SIDE } from '../../world/bricks.ts';
import { STOREYS, VOLUME } from '../../world/cells.ts';
import { WET } from '../edges.ts';
import { AWAKE, WINDOW_SPACES } from '../pools.ts';

export { WET };

/**
 * The step the sim's constants are given for, how hard a difference of surfaces drives a flow, and
 * how much of a flow lasts such a step. The Water setting splits each into `steps` finer ones, each
 * keeping the share of a flow that makes a `STEP` keep `KEEPS`, so a second of water runs the same
 * at every setting and only moves in smaller strides.
 */
export const STEP = 1 / 60;
export const PULL = 30;
export const KEEPS = 0.985;
/**
 * Water deep across a face runs as deep water does, not as a film: it is drawn as many times as
 * hard as it is deep, up to this many, and keeps more of its flow, losing a share over the root of
 * its depth past the first cell. A hole blasted in the sea or a lake draws water in from afar in
 * seconds, while films, falls and streams a cell deep run as they did.
 */
const DEEPEST = 16;
/**
 * How far ahead, in seconds, a flow reads the head across its face from how fast the two surfaces
 * part. A ripple a few cells across settles in a fraction of a second, while waves, surges and the
 * rush into a hole, far slower, keep their way.
 */
export const TAU = 0.005;
/** Water thinner than `WET` dries away this fast. */
export const DRIES = 0.05;
/**
 * Water falling into a column from a surface this much higher churns it, by the flow times the
 * drop past this, the churn following it at this share a `STEP`. Only water that leaves a floor
 * over the column's surface falls through air: a surge's front in one pool runs, it does not churn.
 */
export const CHURNS = { drop: 1.5, follows: 0.04 };
/**
 * A wet side standing this much over the other side's surface, or its bed, across a closed face
 * asks for the tile past it.
 */
export const WAKE_HEAD = 0.05;
/** A face whose flux passes this, in cells a second, keeps its tile awake. */
export const FLUX = 0.05;

/** The share of its flow water `deep` across a face keeps over a `STEP`. */
export const keepsOf = (deep: number) => {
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
 * The depth of water across a face between two spaces, each its floor, ceiling and top: from the
 * higher floor to the higher top, under the lower ceiling, a film's 1 up to `DEEPEST`.
 */
export const deepOf = (here: d.v3f, there: d.v3f) => {
  'use gpu';
  return std.clamp(std.min(std.max(here.z, there.z), std.min(here.y, there.y)) - std.max(here.x, there.x), 1, DEEPEST);
};

/** Which component of a side's flows is the side's, by its index in `SIDES`. */
export const sideOf = (side: number) => {
  'use gpu';
  return d.vec4b(side === 0, side === 1, side === 2, side === 3);
};
/** The mask of a side's component, as `sideOf` picks it. */
export const maskOf = (side: number) => {
  'use gpu';
  return d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
};
/** The flow along a side of `flows`, by the side's index in `SIDES`. */
export const along = (flows: d.v4f, side: number) => {
  'use gpu';
  return flows[side];
};
export const fastestOf = (flows: d.v4f) => {
  'use gpu';
  const speed = std.abs(flows);
  return std.max(std.max(speed.x, speed.y), std.max(speed.z, speed.w));
};

/** The window's tiles a side, and a tile's columns. */
export const TILES = VOLUME / SIDE;
export const COLUMNS = SIDE * SIDE;
/** A tile that holds no water of its own. */
export const SHUT = 0xffffffff;
/** Pours running at once. */
export const POURS = 16;

/** Of `Cell.flags`: a slot that holds a column, not the empty one it starts with. */
export const OWNED = 1;
/** A column come into the window whose other spaces have not yet taken its tile's records' water. */
export const ARRIVED = 2;
/** The upper flag bits remember the volume floor this column's spaces were projected into. */
export const SLICE_SHIFT = 2;

/** A column's other spaces, packed into `Cell.shelves`: the first's index, then how many above it. */
const SHELF_SHIFT = 17;
const SHELF_FIRST = (1 << SHELF_SHIFT) - 1;
export const firstOf = (shelves: number) => {
  'use gpu';
  return shelves & SHELF_FIRST;
};
export const countOf = (shelves: number) => {
  'use gpu';
  return std.min(shelves >>> SHELF_SHIFT, STOREYS);
};
export const shelvesWord = (first: number, count: number) => {
  'use gpu';
  return first | (count << SHELF_SHIFT);
};

/**
 * The tiles of the window as it stood when it last took its columns, and as it stands now, by
 * their least tile: the slot of each one's water in the pools, the old window's first, or `SHUT`.
 */
export const Tiles = d.struct({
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
/** Tiles of the window to work on, a workgroup each: each one's least column over 16, its slot and a job word. */
export const Stored = d.arrayOf(d.vec4i, TILES * TILES);
/**
 * A handed tile's job word: whether the CPU hears what its slot kept, and whether its records go
 * back where they hold no water. A tile only reprojected in place has neither.
 */
export const HAND = { confirms: 1, discards: 2 } as const;

/** The kinds of face past a column, in the high byte above its awake index. */
export const FACE = { sealed: 0, tile: 1, window: 2, sea: 3, held: 4, lake: 5 } as const;
export const FACE_SHIFT = 24;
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
export const Awake = d.struct({ tile: d.vec2i, slot: d.u32, fresh: d.u32, sides: d.vec4u, slots: d.vec4u, edited: d.u32, generation: d.u32 });
/** Of `Awake.edited`: a bit for each side whose tile's land was edited, then one for the tile's own. */
export const EDITED = 16;
export const Far = d.struct({ tiles: d.arrayOf(Awake, AWAKE) });
/** Where the far flows keep each awake column's top as set, share taken and rise, then the flows that moved at the last step. */
export const SET = AWAKE * COLUMNS;
export const MOVED = 2 * AWAKE * COLUMNS;
/**
 * Storage buffers the far kernels bind at once: past a uniform's 64 KiB, as at the farthest Water
 * step, the awake tiles' entries go into storage too, one past the 8 a stage every GPU allows.
 */
export const STORAGE_BUFFERS = d.sizeOf(Far) <= 65536 ? 8 : 9;
/** The window's tiles with one more each way, by their place from its least tile less one. */
export const AROUND = TILES + 2;
/** What lies past each tile about the window, as `Awake.sides` gives it, and its water's slot where it has one. */
export const Ring = d.struct({
  codes: d.arrayOf(d.vec4u, AROUND * AROUND),
  /** A bit for each tile of the window whose land was edited. */
  edited: d.vec2u,
  slotted: d.vec2u,
  capped: d.u32,
});

/** Words of the window's ring of activity bits, a bit a tile about it. */
const RINGED = Math.ceil((AROUND * AROUND) / 32);
/** Where the window's ring of tiles water came moving up to begins in the activity, after two words for each awake tile. */
export const RING_WAKES = AWAKE * 2;
/**
 * Where the window's tiles' bits begin in the activity: those whose water is not at rest, those
 * that hold water, those whose water moves fast and those whose water strayed from their slot's.
 */
export const STIRRED = RING_WAKES + RINGED;
export const WATERED = STIRRED + 2;
export const RUSHING = STIRRED + 4;
export const CHANGED = STIRRED + 6;
/**
 * How far a tile's depths move from those last laid before its levels are laid again: an awake
 * tile's summed since it last was, a window tile's from what its slot holds.
 */
export const LAYS_AT = 0.02;
/**
 * Where each awake tile's levels begin in the activity, three words a tile in 1024ths of a cell:
 * its highest wet surface, then `LEVELLED_TOP` less its lowest wet surface and its lowest dry
 * bed, each the most the steps saw, 0 where none was.
 */
export const LEVELLED = STIRRED + 8;
export const LEVELLED_TOP = 4096;
/**
 * Words of activity, kept by the steps until a packet copies them out: two for each awake tile,
 * the depth its columns moved, summed step by step in millionths of a cell, and its marks, then
 * the window's ring and tiles and the awake tiles' levels.
 */
export const ACTIVITY = LEVELLED + AWAKE * 3;
export const MILLIONTHS = 1e6;
/** Marks: a bit for each side whose closed face has a head past it, then that water crosses a face fast. */
export const FLOWING = 16;
/** A mark of a tile whose water is not at rest, as the generator left it. */
export const DIFFERS = 32;
/** A mark of a tile with water in a space over a column's ground. */
export const SPACED = 64;

/** A column of the window: whose it is, its water and its flows to its four sides. */
export const Cell = d.struct({
  /** Flows out towards +x, -x, +z and -z, in cells a second, and as they crossed at the last step, once what lay past each side took them. */
  waterOut: d.vec4f,
  kept: d.vec4f,
  owner: d.vec2i,
  /**
   * How fast its surface runs, in cells a second along x and z: what it sends across its sides
   * over its depth, less what leaves over an open side, which its fall carries.
   */
  drift: d.vec2f,
  water: d.f32,
  /** The water before the last step, which the drawings blend towards the column's own. */
  before: d.f32,
  /** The ground of the live slice, updated with its shelves. */
  seen: d.f32,
  /**
   * The top of the column's water as the last flows were set, for its neighbours to know how far
   * their water falls from it, and how hard water falling into the column churns it.
   */
  top: d.f32,
  churn: d.f32,
  /** The bottom of the stretch over the ground, `SKY` under none, and the share of the water flowing in that the column takes this step. */
  ceiling: d.f32,
  scale: d.f32,
  /** The water at rest over it, as the generator left it. */
  rest: d.f32,
  flags: d.u32,
  /** The column's other spaces, as `firstOf` and `countOf` read them. */
  shelves: d.u32,
});
/**
 * A space of a column other than the ground's, the open cells between two stretches of rock or
 * over the highest: its water and flows as a column's, between its floor and its ceiling.
 */
export const Space = d.struct({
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
export const SPACES = WINDOW_SPACES;
/** The window's columns and their spaces, where the half the last listing filled begins first. */
export const Cells = d.struct({ base: d.u32, columns: d.arrayOf(Cell, VOLUME * VOLUME), spaces: d.arrayOf(Space, 2 * SPACES) });
/**
 * One quad for each space the last listing filled; then the spaces the next one asks for, those
 * it has listed so far and where its half begins.
 */
export const ShelfDraw = d.struct({
  vertexCount: d.u32,
  instanceCount: d.atomic(d.u32),
  firstVertex: d.u32,
  firstInstance: d.u32,
  wanted: d.atomic(d.u32),
  listed: d.atomic(d.u32),
  toward: d.u32,
});
/** The bytes of `ShelfDraw` a listing clears, its `wanted` and `listed`. */
export const LISTING = { offset: d.memoryLayoutOf(ShelfDraw, (draw) => draw.wanted).offset, size: 8 };
/**
 * Water poured on the columns within `reach` of a column, in cells a second each, into the open
 * space of each column at height `y`. With a `top` over 0 it tops the ground's space up to that
 * surface and no higher.
 */
export const Pour = d.struct({ at: d.vec2i, reach: d.f32, water: d.f32, y: d.f32, top: d.f32 });
export const Pours = d.struct({ count: d.u32, items: d.arrayOf(Pour, POURS) });
/**
 * Each column's water, then its ground and churn as two halves, by slot; then the window's corner
 * and whether its last listing failed to fit.
 */
export const Depths = d.arrayOf(d.vec2u, VOLUME * VOLUME + 2);
export const DEPTHS_HEADER = VOLUME * VOLUME;

const QUAD_CORNERS = [[0, 0], [0, 1], [1, 0], [1, 0], [0, 1], [1, 1]] as const;
/** A quad's two triangles: split along the diagonal from its +x corner to its +z corner, then along the one from its own corner to its far corner. */
export const QUAD = tgpu.const(
  d.arrayOf(d.vec2i, 12),
  [...QUAD_CORNERS, [0, 0], [0, 1], [1, 1], [0, 0], [1, 1], [1, 0]].map(([x, z]) => d.vec2i(x!, z!)),
);
export const boxCorners = tgpu.const(d.arrayOf(d.vec2f, 6), QUAD_CORNERS.map(([x, z]) => d.vec2f(x, z)));

/**
 * The land's depth, which the water drawn into the waterline stands in front of in a pass whose
 * depth is the water's own, so the nearest water holds each pixel; the land's colour, whose alpha
 * says what level it was drawn from; and the nearest depth its fades laid, which says it with the
 * depth where no level's land drew the pixel.
 */
export const beds = bindings.layout({ depth: { texture: d.textureDepth2d() }, land: { texture: d.texture2d(d.f32) }, nearest: { texture: d.textureDepth2d() } });
/** A corner of the water's surface, from the eye, with its normal and what the water does there. */
export const Wave = d.struct({
  position: d.vec4f,
  near: d.vec3f,
  normal: d.vec3f,
  /** How deep the water is, and how it runs and churns. */
  deep: d.f32,
  drift: d.vec2f,
  churn: d.f32,
});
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
const Line = d.struct({ bits: d.vec4u });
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
