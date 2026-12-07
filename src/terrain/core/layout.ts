import { cameras } from '@typegpu/kit';
import { d, std } from 'typegpu';
import { VIEW } from '../../app/reach.ts';
import { HEIGHT_MASK, KIND_MASK, KIND_SHIFT, STOREYS, VOLUME } from '../../world/cells.ts';
import { GROVE } from '../../world/land.ts';

/** Columns in level k are 2 ** k world cells apart */
export const LEVELS = 8;
/** Levels coarser than the grove spacing store crown heights */
export const CROWNED = ((1 << LEVELS) - 1) & ~(GROVE * 2 - 1);
export const SPAN = 256 * VIEW;
/** One dirty bit covers STRIP rows of a level */
export const STRIP = 16 * VIEW;
export const LEVEL_CELLS = SPAN * SPAN;
export const MAP_CELLS = LEVELS * LEVEL_CELLS;

// Word offsets in the shared map buffer. Packed columns come first, followed by water words,
// wet-list handles and run-list handles. The run store occupies the remaining words
export const WATERS = MAP_CELLS;
/** Wet lists store (floor, surface bits) pairs from lowest to highest */
export const WETS = WATERS + MAP_CELLS;
export const HANDLES = WETS + MAP_CELLS;

/** Maximum drawable spaces in a far wet list */
export const SHELVES = 0x3f;
/** Marks a cave band in a wet-list floor word */
export const UNDER_BAND = 0x80000000;

/** Level 0's unedited, shaped columns follow the still-water tops in a separate buffer */
export const BASE = LEVEL_CELLS;

export const MARGIN = (SPAN - VOLUME) / 2;
/** Keep clipmap borders aligned to groves */
export const STEP = 16;
export const MAP_TILE = 8;
export const MAP_TILES = SPAN / MAP_TILE;
/**
 * A level serves up to 2 * SERVES columns from the eye. Leave room for the centre to drift
 * by 12 columns so moving the map never changes which level supplies a point
 */
const SERVES = 40 * VIEW;
/** Maximum horizontal crown reach in world cells */
export const TREE_REACH = 24;
/** Height allowance for a tree rooted uphill of the sampled column */
export const REACH_SLOPE = 48;
/** A crown replaces only the height and material fields */
export const KEPT_UNDER_CROWN = ~(HEIGHT_MASK | (KIND_MASK << KIND_SHIFT)) >>> 0;

export const Where = d.struct({
  /** World column of each map origin in xy */
  levels: d.arrayOf(d.vec4i, LEVELS),

  /**
   * Map rectangles use xy for the lower corner and zw for the exclusive upper corner.
   * kept is in post-scroll coordinates, redone covers edits and burned covers blasts
   */
  kept: d.arrayOf(d.vec4i, LEVELS),
  redone: d.arrayOf(d.vec4i, LEVELS),
  burned: d.arrayOf(d.vec4i, LEVELS),

  /** One refill bit per level */
  moved: d.u32,
  floor: d.i32,
  edits: d.u32,
});

/** Evicting the oldest footprint restores the terrain under it */
export const BLASTS = 64;
export const Blasts = d.struct({ count: d.u32, sites: d.arrayOf(d.vec4f, BLASTS) });

/** Four cells per word */
export const VOXEL_WORDS = (VOLUME * VOLUME * STOREYS) / 4;
/** Cells run along x, then z, then up from the volume floor */
export const Volume = d.struct({ origin: d.vec4i, voxels: d.arrayOf(d.u32, VOXEL_WORDS) });

/** The world cells between neighbouring columns of a level */
export const spacingOf = (level: number) => {
  'use gpu';
  return d.f32(d.i32(1) << d.u32(level));
};

/** Square rings follow the map edges. Vertical distance lets fine rings fade beneath a high camera */
export const levelReach = (off: d.v3f) => {
  'use gpu';
  return std.length(d.vec2f(std.max(off.x, off.z), off.y));
};
/** Floor and clamp to select a level. Height can only select a coarser map */
export const octaveOf = (point: d.v3f) => {
  'use gpu';
  return std.log2(std.max(levelReach(std.abs(point - cameras.current.$.position)), 1) / SERVES);
};
