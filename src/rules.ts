import { d, std, tgpu } from 'typegpu';
import { LEAVE } from './bricks.ts';
import { BEDROCK, CEILING, Kind } from './cells.ts';

/** `std.intdiv`, bound here: called through `std` from the CPU's loops, its lookup costs a dozen times its division. */
const { intdiv } = std;

/**
 * Each brush's change, written once: a `'use gpu'` rule of a cell or a column, the brush's plan
 * and the land's answers there. The GPU runs a rule over the plan's box every frame to draw the
 * ghost; the CPU runs the same rule to commit, so the two agree cell for cell. The rules are plain
 * arithmetic with `if` and `return`: their types come from the kernel's call, and on the CPU they
 * run as plain JS. Casts or `std.select` here would make the CPU fifty times slower.
 *
 * The column rules count in integers, so that the f32 GPU and the f64 CPU agree to the bit: a
 * column's top in `UNIT`ths of a cell, a share of the ring in `WHOLE`ths and a tick's rate in
 * `RATE`ths of a second, each product within an `i32`, each quotient with `std.intdiv`.
 */

/** A rule's answer for a cell it leaves as it is: the bricks' own. */
export { LEAVE };

/** The widest brush's radius, in cells. */
export const WIDEST = 48;
/** How far a column brush's row is followed from the open cell to find the land's face, in cells: past the widest ring's reach. */
export const WALK = WIDEST + 2;

/** The parts of a cell a column's top is counted in, `2 ** BITS`. */
const BITS = 6;
export const UNIT = 1 << BITS;
const HALF = UNIT >> 1;
/** The parts a share of the ring, or smooth's pull, is counted in. */
export const WHOLE = 256;
const MIDWAY = WHOLE / 2;
/** The parts of a second a tick's rate is counted in. */
export const RATE = 4096;
/** The parts of `RATE` each of the 256 steps of smooth's pull's dither spans. */
const PULLED = RATE / WHOLE;
/** The parts of a part raise's step is counted in, so a weak tick's step is not rounded away. */
export const FINE = 64;
/** The parts of `WHOLE · FINE` each of the 256 steps of raise's dither spans. */
const RAISED = (WHOLE * FINE) / 256;
/** The parts of a cell squared a ring's radius squared is counted in. */
export const RING = 16;

/** How fast raise moves a column's top at the ring's centre at full strength, in cells a second, and at least as fast as its radius. */
export const RISE = 10;
/** The share of the way to its neighbours' mean smooth moves a column's top in a second at full strength. */
export const SETTLE = 6;
/** How far roughen pushes a column's top at random at full strength, in cells a second. */
export const ROUGH = 3;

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

/** The whole cells under a column's top at `height` parts: its top rounded half up. */
export const cellsOf = (height: number) => {
  'use gpu';
  return (height + HALF) >> BITS;
};

/**
 * How much of a column brush reaches a column `du, dv` from the ring's centre, in `WHOLE`ths: all
 * at the centre, softly to none at the ring of `ring`, its radius squared in `RING`ths.
 */
export const share = (du: number, dv: number, ring: number) => {
  'use gpu';
  const far = (du * du + dv * dv) * RING;
  if (far >= ring) return 0;
  // Both rounded to the nearest: down, the ring's rim would take a share too little
  const left = intdiv((ring - far) * WHOLE + (ring >> 1), ring);
  return intdiv(left * left + MIDWAY, WHOLE);
};

/** Whether a column met at `met` takes a column brush's tick whose centre column met it at `centre`: within a cell more than the radius. */
export const reaches = (met: number, centre: number, radius: number) => {
  'use gpu';
  if (Math.abs(met - centre) <= radius + 1) return 1;
  return 0;
};

/**
 * Where raise moves a column's top at `height` parts, `step` at the ring's centre in `FINE`ths of a
 * part, by its `part`: up, or down with `inverse`. `dither`, from `ditherAt`, rounds it, so a
 * column's ticks move it by the right amount together however weak each is.
 */
export const raised = (height: number, part: number, step: number, dither: number, inverse: number) => {
  'use gpu';
  const by = intdiv(step * part + (dither >> 8) * RAISED, WHOLE * FINE);
  if (inverse === 1) return height - by;
  return height + by;
};

/** How far across a column's top may move from where a stroke met it, in cells: as far as the land is tall. */
export const ACROSS = CEILING - BEDROCK;

/**
 * A column's top at `height` parts kept to the cells a brush can change along the axis `axis` of a
 * frame, out of the land along `sign`: up or down, between the bedrock and the ceiling; across,
 * within `ACROSS` cells either way of `met`, the whole cells the stroke met it at, so its moves
 * span no more than up or down and their products stay within an `i32`.
 */
export const spanned = (height: number, met: number, axis: number, sign: number) => {
  'use gpu';
  if (axis !== 1) {
    if (height < (met - ACROSS) * UNIT) return (met - ACROSS) * UNIT;
    if (height > (met + ACROSS) * UNIT) return (met + ACROSS) * UNIT;
    return height;
  }
  if (sign > 0) {
    if (height < BEDROCK * UNIT) return BEDROCK * UNIT;
    if (height > CEILING * UNIT) return CEILING * UNIT;
    return height;
  }
  if (height < -CEILING * UNIT) return -CEILING * UNIT;
  if (height > -BEDROCK * UNIT) return -BEDROCK * UNIT;
  return height;
};

/** `a` over `b`, over 0, rounded down: WGSL's division, and `intdiv`, round towards zero. */
const below = (a: number, b: number) => {
  'use gpu';
  if (a < 0) return intdiv(a - b + 1, b);
  return intdiv(a, b);
};

/** The mean of the tops of `count` columns that add up to `sum`, in parts, rounded to the nearest so smooth pulls neither way. */
export const meanOf = (sum: number, count: number) => {
  'use gpu';
  const mean = below(sum, count);
  if (2 * (sum - mean * count) >= count) return mean + 1;
  return mean;
};

/**
 * Where smooth moves a column's top at `height` towards its neighbours' `mean`, by its `part` and
 * the tick's `rate`; or roughen, with `inverse`, away from it and at random. `noise`, from
 * `noiseAt`, dithers both roundings, so a tick moves a column by the right amount on average
 * however small it is: rounded the same way each tick, a column within a twentieth of a cell of
 * its mean, or half a cell at the ring's edge, would never move. Its top byte is roughen's push.
 */
export const smoothed = (height: number, mean: number, part: number, rate: number, noise: number, inverse: number) => {
  'use gpu';
  const off = mean - height;
  const pull = intdiv(SETTLE * rate * part + (noise & 255) * PULLED, RATE);
  const moved = below(off * pull + ((noise >> 8) & 255), WHOLE);
  if (inverse === 1) {
    const rough = intdiv(ROUGH * UNIT * rate * part, RATE * WHOLE);
    return height - moved + intdiv(rough * (2 * (noise >> 16) - 255), 256);
  }
  if (pull > WHOLE) return height + off;
  return height + moved;
};

/**
 * What a column brush makes of the cell at height `k` of a column it moves from `was` whole cells
 * to `cells`, at world height `y`: air over its new top, its top's kind in its top cell and its
 * body's under it, from a cell under the lower of the two tops to the higher, unless the player
 * stands there. Other cells, and the bedrock and the ceiling, it leaves.
 */
export const columnCell = (k: number, y: number, was: number, cells: number, top: number, body: number, clear: number) => {
  'use gpu';
  if (y < BEDROCK || y >= CEILING || was === cells) return LEAVE;
  let low = was;
  let high = cells;
  if (cells < was) {
    low = cells;
    high = was;
  }
  if (k < low - 1 || k >= high) return LEAVE;
  if (k >= cells) return Kind.air;
  if (clear === 1) return LEAVE;
  if (k === cells - 1) return top;
  return body;
};

/**
 * The height of the sheet the water brush shows over a column `dx, dz` from the ring's centre
 * within `reach2`, the radius squared rounded down, over `space`, the space its stream pours into
 * there as `Ground.space` gives it: a pour's on the floor of any space, a drain's on the water of
 * the ground's, the only one a drain takes from. -1 for none.
 */
export const sheet = (dx: number, dz: number, reach2: number, space: d.v3f, inverse: number) => {
  'use gpu';
  if (dx * dx + dz * dz > reach2 || space.z < 0) return -1;
  if (inverse === 0) return space.x;
  if (space.z === 0 && space.y > 0.02) return space.x + space.y;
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

/** The words the cell noise mixes its inputs with, and roughen's seed, as `u32`s on the GPU. */
const MIX = [0x27d4eb2d, 0x165667b1, 0x9e3779b1, 0x85ebca6b, 0xc2b2ae35].map((word) => tgpu.const(d.u32, word));
const ROUGHEN = tgpu.const(d.u32, 0x5eed);

/** `a` times `b` modulo 2³², as WGSL's `u32`s multiply, and as exactly in JS's doubles: by `b`'s halves, each product under 2⁴⁹. */
const times32 = (a: number, b: number) => {
  'use gpu';
  return (a * (b & 0xffff) + ((a * (b >>> 16)) << 16)) >>> 0;
};

/** A number from 0 to 2²⁴ − 1 for a cell and a seed, the same on the CPU and the GPU: a hash of the four as 32-bit words, which the GPU passes as `u32`s. */
const hashOf = (x: number, y: number, z: number, seed: number) => {
  'use gpu';
  let h = times32(x, MIX[0]!.$) ^ times32(y, MIX[1]!.$) ^ times32(z, MIX[2]!.$) ^ seed;
  h = times32((h ^ (h >>> 15)) >>> 0, MIX[3]!.$);
  h = times32((h ^ (h >>> 13)) >>> 0, MIX[4]!.$);
  return ((h ^ (h >>> 16)) >>> 0) >>> 8;
};

/** 2¹⁶ over the golden ratio, odd, so `ditherAt` visits every value along a column's ticks. */
const GOLDEN = 40503;

/**
 * A dither from 0 to 65535 for the column `u, v` on a stroke's tick `ticks`: a golden-ratio
 * sequence along a column's ticks, so any run of them spreads its roundings evenly, at a phase that
 * differs from column to column. A few multiplies, where `noiseAt` hashes.
 */
export const ditherAt = (u: number, ticks: number, v: number) => {
  'use gpu';
  return (ticks * GOLDEN + u * 26573 + v * 11833) & 65535;
};

/** The noise `smoothed` rounds and roughens with at the column `u, v` of a stroke that applied `ticks` ticks. */
export const noiseAt = (u: number, ticks: number, v: number) => {
  'use gpu';
  return hashOf(u, ticks, v, ROUGHEN.$);
};
