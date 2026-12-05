import { d } from 'typegpu';
import type { Recipes } from '../../world/recipes.ts';
import { LEVELS, SPAN, STEP, TREE_REACH } from './layout.ts';

/** A level's scroll: how far its cells move along x and z, in its own cells. */
export interface Shift {
  readonly level: number;
  readonly dx: number;
  readonly dz: number;
}

/**
 * Where each level's map lies in the world as it follows the eye, and which of its columns a move
 * keeps. The CPU's side alone: the maps scroll and fill by it.
 */
export function create(recipes: Recipes) {
  /** The centre of each level, in world columns: it moves when the eye strays from it. */
  const centres = Array.from({ length: LEVELS }, () => [Number.NaN, Number.NaN]);
  /** For each level, the world column of its cell (0, 0) in x and y, as `Where.levels` holds it. */
  const origins = Array.from({ length: LEVELS }, () => d.vec4i());
  /** Each level's origin when its map was last filled, and the columns it keeps as it moves. */
  const filled = Array.from({ length: LEVELS }, () => [Number.NaN, Number.NaN]);
  const kept = Array.from({ length: LEVELS }, () => d.vec4i());
  /** Each level's columns that fill again as the edits over them changed, which the editor sets. */
  const redone = Array.from({ length: LEVELS }, () => d.vec4i());

  return {
    centres,
    origins,
    kept,
    redone,

    /** Whether level `level` holds what grows within `TREE_REACH` of the column `x, z`. */
    holds(level: number, x: number, z: number) {
      const [cx, cz] = centres[level]!;
      return Math.max(Math.abs(x - cx!), Math.abs(z - cz!)) < ((SPAN / 2) << level) + TREE_REACH;
    },

    /** Moves the levels whose centre the eye has left, and returns a bit for each that moved. */
    follow(x: number, z: number) {
      let moved = 0;
      for (let level = 0; level < LEVELS; level++) {
        const step = STEP << level;
        const centre = centres[level]!;
        // Three quarters of a step before a level moves, so pacing a border refills nothing
        if (Math.abs(x - centre[0]!) <= step * 0.75 && Math.abs(z - centre[1]!) <= step * 0.75) continue;
        centre[0] = Math.round(x / step) * step;
        centre[1] = Math.round(z / step) * step;
        moved |= 1 << level;
      }
      for (let level = 0; level < LEVELS; level++) {
        const half = (SPAN / 2) << level;
        const origin = origins[level]!;
        origin.x = centres[level]![0]! - half;
        origin.y = centres[level]![1]! - half;
      }
      // The felled trees' bits reach as far as level 3, the farthest that grows them by word
      recipes.centre(centres[3]![0]!, centres[3]![1]!);
      return moved;
    },

    /**
     * Sets which columns each level in `moved` keeps as it scrolls, and returns the scrolls of
     * those that keep any; a level in `whole` keeps none. Shaping reads a column's neighbours,
     * clamped at the map's edge, so a level fills again the columns its move uncovered, the old
     * edge beside them, and the new edge across.
     */
    shift(moved: number, whole: number) {
      const shifts: Shift[] = [];
      for (let level = 0; level < LEVELS; level++) {
        if (((moved >> level) & 1) === 0) continue;
        const was = filled[level]!;
        const fresh = Number.isNaN(was[0]) || ((whole >> level) & 1) !== 0;
        const dx = fresh ? SPAN : (origins[level]!.x - was[0]!) >> level;
        const dz = fresh ? SPAN : (origins[level]!.y - was[1]!) >> level;
        was[0] = origins[level]!.x;
        was[1] = origins[level]!.y;
        const keep = kept[level]!;
        keep.x = dx > 0 ? 1 : dx < 0 ? 1 - dx : 0;
        keep.z = dx > 0 ? SPAN - 1 - dx : dx < 0 ? SPAN - 1 : SPAN;
        keep.y = dz > 0 ? 1 : dz < 0 ? 1 - dz : 0;
        keep.w = dz > 0 ? SPAN - 1 - dz : dz < 0 ? SPAN - 1 : SPAN;
        if (!(keep.x < keep.z && keep.y < keep.w)) {
          keep.x = keep.y = keep.z = keep.w = 0;
          continue;
        }
        shifts.push({ level, dx, dz });
      }
      return shifts;
    },

    /** Whether level `level` keeps any columns as it moves. */
    keeps(level: number) {
      const keep = kept[level]!;
      return keep.x < keep.z && keep.y < keep.w;
    },
  };
}

export type Levels = ReturnType<typeof create>;
