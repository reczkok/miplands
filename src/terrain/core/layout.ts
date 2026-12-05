import { cameras } from '@typegpu/kit';
import { d, std } from 'typegpu';
import { VIEW } from '../../app/reach.ts';
import { HEIGHT_MASK, KIND_MASK, KIND_SHIFT, STOREYS, VOLUME } from '../../world/cells.ts';
import { GROVE } from '../../world/land.ts';

/** A column's far wet list can hold this many drawable spaces. */
export const SHELVES = 0x3f;
/** Clipmap levels: level `k` holds a column every `2 ** k` cells. */
export const LEVELS = 8;
/** The levels whose columns rise to the crowns of trees, a bit each: those wider than a grove's spacing, as level `k` is `2 ** k` cells wide. */
export const CROWNED = ((1 << LEVELS) - 1) & ~(GROVE * 2 - 1);
/** Cells along a level's side, wider with the reach the page loaded with. */
export const SPAN = 256 * VIEW;
/** Rows of a level's map whose changed words `record` reports together, a bit each. */
export const STRIP = 16 * VIEW;
/** A level's map cells. */
export const LEVEL_CELLS = SPAN * SPAN;
/** Every level's map cells, which each of the maps buffer's sections holds a word for. */
export const MAP_CELLS = LEVELS * LEVEL_CELLS;

/*
 * The maps buffer, in words: each level's packed columns, then from `WATERS` each map cell's water
 * word, then from `WETS` each map cell's wet list handle, then from `HANDLES` each map cell's run list
 * handle, then the run store's stacks and arena.
 */
/** Where the maps buffer holds each map cell's water word, as `land.waterWord` packs it, after the levels' words. */
export const WATERS = MAP_CELLS;
/**
 * Where the maps buffer holds each map cell's handle to the list of the water in its spaces other
 * than its ground's, after the water words: two words a space, its floor and its surface's bits,
 * from the lowest up.
 */
export const WETS = WATERS + MAP_CELLS;
/** The bit of a wet list's floor word that marks a band of caves, spaces under their columns' grounds. */
export const UNDER_BAND = 0x80000000;
/** Where the maps buffer holds each map cell's handle to its run list, after the wet lists' handles. */
export const HANDLES = WETS + MAP_CELLS;
/**
 * Where the stills buffer holds level 0's map as filled and shaped, before the edits patch it, after
 * level 0's still water tops.
 */
export const BASE = LEVEL_CELLS;

/** Cells of level 0 on each side of the volume. */
export const MARGIN = (SPAN - VOLUME) / 2;
/** A level follows the eye in steps of this many of its cells, so every border stays on a grove. */
export const STEP = 16;
/** Columns along a fill or shape workgroup, and workgroups along a map. */
export const MAP_TILE = 8;
export const MAP_TILES = SPAN / MAP_TILE;
/**
 * A level serves points up to twice this many of its columns from the eye. Its centre strays at
 * most 12 columns from the eye and its side reaches 128, so what it serves lies well inside it
 * wherever it stands, and a point is read from the same level before and after a level moves.
 */
const SERVES = 40 * VIEW;
/** How far from its trunk a tree reaches across, in cells. */
export const TREE_REACH = 24;
/** How much higher than a column the ground under a recipe tree reaching over it may stand. */
export const REACH_SLOPE = 48;
/** Preserve the edited fields when a crown supplies its height and kind. */
export const KEPT_UNDER_CROWN = ~(HEIGHT_MASK | (KIND_MASK << KIND_SHIFT)) >>> 0;

/**
 * How many big blasts' footprints the land keeps burnt. A scene that keeps more drops its oldest,
 * and the land round that crater grows back.
 */
export const BLASTS = 64;

export const Where = d.struct({
  /** For each level, the world column of its cell (0, 0) in x and y. */
  levels: d.arrayOf(d.vec4i, LEVELS),
  /**
   * For each level that moved, the columns it keeps, scrolled to their new places, from x and y to
   * z and w; it fills the rest.
   */
  kept: d.arrayOf(d.vec4i, LEVELS),
  /** For each level, the columns that fill again as the edits over them changed, from x and y to z and w. */
  redone: d.arrayOf(d.vec4i, LEVELS),
  /** For each level, the columns that fill again as a burn changed them, from x and y to z and w. */
  burned: d.arrayOf(d.vec4i, LEVELS),
  /** A bit per level whose map fills this frame. */
  moved: d.u32,
  /** The height of the volume's lowest layer. */
  floor: d.i32,
  edits: d.u32,
});
/** The footprints of big blasts, as `Burn` holds each in x, y, z and w. */
export const Blasts = d.struct({ count: d.u32, sites: d.arrayOf(d.vec4f, BLASTS) });
/** Words of the volume's cells, four cells to a word. */
export const VOXEL_WORDS = (VOLUME * VOLUME * STOREYS) / 4;
/** The volume's cells, x fastest, then z, then up from its floor; `origin` holds its corner column and its floor. */
export const Volume = d.struct({ origin: d.vec4i, voxels: d.arrayOf(d.u32, VOXEL_WORDS) });

/**
 * How far an offset from the eye reaches for the levels: square across the land, so each level's
 * band follows its map's square, and straight in height, so under a high eye the finer levels
 * fade before they reach the land. The faces fade by it and the sea and the horizon read by it.
 */
export const levelReach = (off: d.v3f) => {
  'use gpu';
  return std.length(d.vec2f(std.max(off.x, off.z), off.y));
};
/**
 * How many octaves out from level 0 a point lies from the eye: its level is the floor, clamped.
 * Height only takes it coarser, to a larger map, so the level still holds the point.
 */
export const octaveOf = (point: d.v3f) => {
  'use gpu';
  return std.log2(std.max(levelReach(std.abs(point - cameras.current.$.position)), 1) / SERVES);
};
