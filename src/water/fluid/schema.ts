import { bindings, passes } from '@typegpu/kit';
import { d, std, tgpu } from 'typegpu';
import { SIDE } from '../../world/bricks.ts';
import { STOREYS, VOLUME } from '../../world/cells.ts';
import { WET } from '../edges.ts';
import { AWAKE, WINDOW_SPACES } from '../pools.ts';

export { WET };

/** PULL and KEEPS use a 1/60 s reference step */
export const STEP = 1 / 60;
export const PULL = 30;
export const KEEPS = 0.985;
/** Deep water accelerates in proportion to depth and loses less momentum to the bed. Cap the effective depth */
const DEEPEST = 16;
/** Predict the head across a face a few milliseconds ahead to damp short ripples */
export const TAU = 0.005;
/** Films shallower than WET evaporate at this rate */
export const DRIES = 0.05;
/** Only a flow leaving a bed above the receiving surface entrains air */
export const CHURNS = { drop: 1.5, follows: 0.04 };
/** Minimum excess head across a closed face that wakes the neighbouring tile */
export const WAKE_HEAD = 0.05;
/** A face whose flux passes this, in cells a second, keeps its tile awake */
export const FLUX = 0.05;

/** Fraction of momentum retained per reference step */
export const keepsOf = (deep: number) => {
  'use gpu';
  return 1 - std.inverseSqrt(std.max(std.clamp(deep, 1, DEEPEST) - 1, 1)) * (1 - KEEPS);
};
/** Head loss per cell at the given depth and drift speed */
export const frictionOf = (deep: number, drift: number) => {
  'use gpu';
  return (((1 - keepsOf(deep)) / STEP) * drift) / PULL;
};
/** Effective depth across the shared opening, bounded by the higher bed and lower ceiling */
export const deepOf = (here: d.v3f, there: d.v3f) => {
  'use gpu';
  return std.clamp(std.min(std.max(here.z, there.z), std.min(here.y, there.y)) - std.max(here.x, there.x), 1, DEEPEST);
};

export const sideOf = (side: number) => {
  'use gpu';
  return d.vec4b(side === 0, side === 1, side === 2, side === 3);
};
export const maskOf = (side: number) => {
  'use gpu';
  return d.vec4f(d.f32(side === 0), d.f32(side === 1), d.f32(side === 2), d.f32(side === 3));
};
export const along = (flows: d.v4f, side: number) => {
  'use gpu';
  return flows[side];
};
export const fastestOf = (flows: d.v4f) => {
  'use gpu';
  const speed = std.abs(flows);
  return std.max(std.max(speed.x, speed.y), std.max(speed.z, speed.w));
};

export const TILES = VOLUME / SIDE;
export const COLUMNS = SIDE * SIDE;
/** A tile that holds no water of its own */
export const SHUT = 0xffffffff;
export const POURS = 16;

/** An unclaimed slot has no column owner */
export const OWNED = 1;
/** The new window owner has yet to import its stored intervals */
export const ARRIVED = 2;
/** Upper bits encode the floor of the slice used to project the intervals */
export const SLICE_SHIFT = 2;

/** Cell.shelves packs the first interval index below its count */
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

/** Keep both window origins and slot tables during a handoff. Old slots precede new slots */
export const Tiles = d.struct({
  before: d.vec2i,
  after: d.vec2i,
  reproject: d.vec2u,
  versions: d.arrayOf(d.vec4u, (TILES * TILES) / 4),
  slots: d.arrayOf(d.vec4u, (2 * TILES * TILES) / 4),
  /** The awake index each tile of this window had as it came in, or `SHUT` */
  awake: d.arrayOf(d.vec4u, (TILES * TILES) / 4),
  /** The awake index each tile of the old window that left it woke to, for its columns' flows, or `SHUT` */
  leaving: d.arrayOf(d.vec4u, (TILES * TILES) / 4),
});
/** One entry per workgroup, holding tile coordinates, pool slot and job flags */
export const Stored = d.arrayOf(d.vec4i, TILES * TILES);
/**
 * A handed tile's job word: whether the CPU hears what its slot kept, and whether its records go
 * back where they hold no water. A tile only reprojected in place has neither.
 */
export const HAND = { confirms: 1, discards: 2 } as const;

/** The high byte identifies the boundary condition. The low bits hold the awake index */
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

/** SHUT marks a free awake slot. Neighbours without their own pool slot use generated water */
export const Awake = d.struct({
  tile: d.vec2i,
  slot: d.u32,
  fresh: d.u32,
  sides: d.vec4u,
  slots: d.vec4u,
  edited: d.u32,
  generation: d.u32,
});
/** Of `Awake.edited`: a bit for each side whose tile's land was edited, then one for the tile's own */
export const EDITED = 16;
export const Far = d.struct({ tiles: d.arrayOf(Awake, AWAKE) });
/** Where the far flows keep each awake column's top as set, share taken and rise, then the flows that moved at the last step */
export const SET = AWAKE * COLUMNS;
export const MOVED = 2 * AWAKE * COLUMNS;
/** Above the 64 KiB uniform limit the awake table needs a ninth storage binding */
export const STORAGE_BUFFERS = d.sizeOf(Far) <= 65536 ? 8 : 9;
export const AROUND = TILES + 2;
/** What lies past each tile about the window, as `Awake.sides` gives it, and its water's slot where it has one */
export const Ring = d.struct({
  codes: d.arrayOf(d.vec4u, AROUND * AROUND),
  /** A bit for each tile of the window whose land was edited */
  edited: d.vec2u,
  slotted: d.vec2u,
  capped: d.u32,
});

const RINGED = Math.ceil((AROUND * AROUND) / 32);
/** Where the window's ring of tiles water came moving up to begins in the activity, after two words for each awake tile */
export const RING_WAKES = AWAKE * 2;
/** Four pairs of words hold window-tile masks for activity, wetness, fast flow and changed depth */
export const STIRRED = RING_WAKES + RINGED;
export const WATERED = STIRRED + 2;
export const RUSHING = STIRRED + 4;
export const CHANGED = STIRRED + 6;
/**
 * How far a tile's depths move from those last laid before its levels are laid again: an awake
 * tile's summed since it last was, a window tile's from what its slot holds.
 */
export const LAYS_AT = 0.02;
/** Three maxima per tile in 1/1024 cells. Subtract low surfaces and dry beds from LEVELLED_TOP to track minima */
export const LEVELLED = STIRRED + 8;
export const LEVELLED_TOP = 4096;
/** Accumulate motion in millionths of a cell alongside the marks until the next activity readback */
export const ACTIVITY = LEVELLED + AWAKE * 3;
export const MILLIONTHS = 1e6;
/** Low four bits request a wake across each face. Bit 4 marks fast flux */
export const FLOWING = 16;
export const DIFFERS = 32;
export const SPACED = 64;

export const Cell = d.struct({
  /** Proposed and accepted flux in +x, -x, +z, -z order, in cells/s */
  waterOut: d.vec4f,
  kept: d.vec4f,
  owner: d.vec2i,
  /** Horizontal surface velocity excludes outgoing flux carried by a waterfall */
  drift: d.vec2f,
  water: d.f32,
  /** Previous depth for render interpolation */
  before: d.f32,
  /** The ground of the live slice, updated with its shelves */
  seen: d.f32,
  /** Surface height when flux was proposed, followed by churn from incoming falls */
  top: d.f32,
  churn: d.f32,
  /** SKY marks an open ceiling. Scale is the accepted fraction of incoming flux */
  ceiling: d.f32,
  scale: d.f32,
  /** The water at rest over it, as the generator left it */
  rest: d.f32,
  flags: d.u32,
  shelves: d.u32,
});
/** Non-ground intervals hold water and flux between their floor and ceiling */
export const Space = d.struct({
  out: d.vec4f,
  kept: d.vec4f,
  floor: d.f32,
  ceiling: d.f32,
  water: d.f32,
  top: d.f32,
  scale: d.f32,
  slot: d.u32,
});
/** The spaces the window holds at once, twice over: those of the last laying and those of the next */
export const SPACES = WINDOW_SPACES;
export const Cells = d.struct({ base: d.u32, columns: d.arrayOf(Cell, VOLUME * VOLUME), spaces: d.arrayOf(Space, 2 * SPACES) });
/**
 * One quad for each space the last listing filled; then the spaces the next one asks for, those
 * it has listed so far and where its half begins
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
 * and whether its last listing failed to fit
 */
export const Depths = d.arrayOf(d.vec2u, VOLUME * VOLUME + 2);
export const DEPTHS_HEADER = VOLUME * VOLUME;

const QUAD_CORNERS = [
  [0, 0],
  [0, 1],
  [1, 0],
  [1, 0],
  [0, 1],
  [1, 1],
] as const;
/** A quad's two triangles: split along the diagonal from its +x corner to its +z corner, then along the one from its own corner to its far corner */
export const QUAD = tgpu.const(
  d.arrayOf(d.vec2i, 12),
  [...QUAD_CORNERS, [0, 0], [0, 1], [1, 1], [0, 0], [1, 1], [1, 0]].map(([x, z]) => d.vec2i(x!, z!)),
);
export const boxCorners = tgpu.const(
  d.arrayOf(d.vec2f, 6),
  QUAD_CORNERS.map(([x, z]) => d.vec2f(x, z)),
);

/**
 * The land's depth, which the water drawn into the waterline stands in front of in a pass whose
 * depth is the water's own, so the nearest water holds each pixel; the land's colour, whose alpha
 * says what level it was drawn from; and the nearest depth its fades laid, which says it with the
 * depth where no level's land drew the pixel.
 */
export const beds = bindings.layout({
  depth: { texture: d.textureDepth2d() },
  land: { texture: d.texture2d(d.f32) },
  nearest: { texture: d.textureDepth2d() },
});
export const Wave = d.struct({
  position: d.vec4f,
  near: d.vec3f,
  normal: d.vec3f,
  deep: d.f32,
  drift: d.vec2f,
  churn: d.f32,
});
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
  return std.select(0, 0.3 + 2.2 * across, white > 0);
};
/** No water: the distance a pixel of the waterline holds where none was drawn, as bits */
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
