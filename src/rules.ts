import type { d } from 'typegpu';
import { LEAVE } from './bricks.ts';
import { BEDROCK, CEILING, Kind } from './cells.ts';

/**
 * Each ghosted brush's change, written once: a `'use gpu'` rule of a cell, the brush's plan and the
 * land's answers there. The GPU runs a rule over the plan's box every frame to draw the ghost; the
 * CPU runs the same rule to commit, so the two agree cell for cell. The rules are plain arithmetic
 * with `if` and `return`: their types come from the kernel's call, and on the CPU they run as plain
 * JS. Casts or `std.select` here would make the CPU fifty times slower.
 */

/** A rule's answer for a cell it leaves as it is: the bricks' own. */
export { LEAVE };

/** The widest brush's radius, in cells. */
export const WIDEST = 48;
/** How fast a held sphere sinks into its plane at full strength, in cells a second, and at least as fast as its radius. */
export const RISE = 10;

/** Whether a cell is one of the player's, inside the box from `x0, y0, z0` up to, not including, `x1, y1, z1`: 1 or 0. */
export const held = (x: number, y: number, z: number, x0: number, y0: number, z0: number, x1: number, y1: number, z1: number) => {
  'use gpu';
  if (x < x0 || y < y0 || z < z0 || x >= x1 || y >= y1 || z >= z1) return 0;
  return 1;
};

/**
 * What a sphere makes of the cell `dx, dy, dz` from its centre at height `y`, within `reach2`, the
 * radius squared rounded down: carving clears it, adding lays `kind` into it unless the player
 * stands there. Outside the ball, or the bedrock and the ceiling the stamps keep to, it leaves the
 * cell.
 */
export const sphere = (dx: number, dy: number, dz: number, y: number, reach2: number, inverse: number, kind: number, clear: number) => {
  'use gpu';
  if (y < BEDROCK || y >= CEILING) return LEAVE;
  if (dx * dx + dy * dy + dz * dz > reach2) return LEAVE;
  if (inverse === 1) return Kind.air;
  if (clear === 1) return LEAVE;
  return kind;
};

/**
 * The height of the sheet the water brush shows over a column `dx, dz` from the ring's centre
 * within `reach2`, the radius squared rounded down, over `space`, the space its stream pours into
 * there as `Ground.space` gives it: a pour's on the floor, a drain's on that space's water. -1 for none.
 */
export const sheet = (dx: number, dz: number, reach2: number, space: d.v3f, inverse: number) => {
  'use gpu';
  if (dx * dx + dz * dz > reach2 || space.z < 0) return -1;
  if (inverse === 0) return space.x;
  if (space.y > 0.02) return space.x + space.y;
  return -1;
};

/** What a ghost shows of a cell a rule makes `becomes` of, solid or not before: added, taken away, or nothing. */
export const toneOf = (becomes: number, solid: number) => {
  'use gpu';
  if (becomes === LEAVE) return 0;
  if (becomes === Kind.air) {
    if (solid === 1) return 2;
    return 0;
  }
  if (solid === 1) return 0;
  return 1;
};
