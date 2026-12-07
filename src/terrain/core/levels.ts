import { d } from 'typegpu';
import type { Recipes } from '../../world/recipes.ts';
import { LEVELS, SPAN, STEP, TREE_REACH } from './layout.ts';

/** Scroll offsets are in cells of this level */
export interface Shift {
  readonly level: number;
  readonly dx: number;
  readonly dz: number;
}

export function create(recipes: Recipes) {
  const centres = Array.from({ length: LEVELS }, () => [Number.NaN, Number.NaN]);
  const origins = Array.from({ length: LEVELS }, () => d.vec4i());
  /** Origin at the last fill, in world columns */
  const filled = Array.from({ length: LEVELS }, () => [Number.NaN, Number.NaN]);
  const kept = Array.from({ length: LEVELS }, () => d.vec4i());
  const redone = Array.from({ length: LEVELS }, () => d.vec4i());

  return {
    centres,
    origins,
    kept,
    redone,

    holds(level: number, x: number, z: number) {
      const [cx, cz] = centres[level]!;
      return Math.max(Math.abs(x - cx!), Math.abs(z - cz!)) < ((SPAN / 2) << level) + TREE_REACH;
    },

    follow(x: number, z: number) {
      let moved = 0;
      for (let level = 0; level < LEVELS; level++) {
        const step = STEP << level;
        const centre = centres[level]!;
        // Hysteresis keeps pacing across a border from triggering repeated refills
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

      // Level 3 is the coarsest level that reads the felled-tree bits
      recipes.centre(centres[3]![0]!, centres[3]![1]!);
      return moved;
    },

    /**
     * Shaping samples clamped neighbours. Refill both the old and new edge when a scroll
     * changes which neighbours those columns can see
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

    keeps(level: number) {
      const keep = kept[level]!;
      return keep.x < keep.z && keep.y < keep.w;
    },
  };
}

export type Levels = ReturnType<typeof create>;
