import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { SEA } from '../cells.ts';
import * as perlin from '../perlin.ts';
import { aridOf, countryOf, lowlandOf } from './countries.ts';
import { rangeOf } from './ranges.ts';
import { SEED, warped } from './relief.ts';

/**
 * The landmarks that stand on cells of their own, each from its cell's seed so it stands the same
 * wherever it is asked: volcanoes, and raised ponds in the lake districts and on high valley floors.
 */

/** The side of a volcano's cell, which holds one at most. */
export const VOLCANO_CELL = 2048;

/** The volcano of a cell `VOLCANO_CELL` wide: its centre, radius and height, the height 0 where none stands. */
export const volcanoOf = (cell: d.v2f) => {
  'use gpu';
  randf.seed3(d.vec3f(cell, 11.3));
  const centre = (cell + 0.25 + d.vec2f(randf.sample(), randf.sample()) * 0.5) * VOLCANO_CELL;
  // Most stand together in volcanic fields, a few alone
  const active = randf.sample() < std.mix(0.06, 0.85, countryOf(warped(centre)).w);
  const radius = 300 + 160 * randf.sample();
  const tall = 220 + 130 * randf.sample();
  return d.vec4f(centre, radius, std.select(d.f32(0), tall, active));
};

/** How far a column lies from the nearest volcano's centre, in that volcano's radii: past 1 off its cone. */
export const volcanoNear = (xz: d.v2f) => {
  'use gpu';
  const p = xz + SEED;
  const home = std.floor(p / VOLCANO_CELL);
  let nearest = d.f32(2);
  for (let n = 0; n < 9; n++) {
    const volcano = volcanoOf(home + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1));
    if (volcano.w > 0) nearest = std.min(nearest, std.distance(p, volcano.xy) / volcano.z);
  }
  return nearest;
};

/**
 * The side of a raised pond's cell, which holds one at most, the share of cells that hold one in
 * a lake district, the districts' noise scale, and the radii a pond's bank reaches past its shore.
 */
const TARN_CELL = 512;
const TARNS = 0.85;
const DISTRICTS = 4200;
export const BANK = 1.6;
/**
 * A pond stands only where the broad land a radius from its centre, at `SHORE` points around it
 * in the warped field, lies at most this many cells under its surface, so no bank stands as a dam
 * over land falling away.
 */
const FALLS = 10;
const SHORE = 4;

/**
 * The raised pond of the cell `TARN_CELL` wide over `p`, where `p` lies within its bank and it
 * stands: its centre, radius and surface, the surface 0 where none does. Ponds lie above the sea
 * in the lowland, off the mountains and plateaus, or high on a range's valley floor, away from
 * volcanoes, at the land's height at their centre, and stand where the broad land about their
 * shore lies at most `FALLS` under their surface all around. The land at the centre and round the
 * shore comes from one call of the range: phone compilers inline each call of it.
 */
export const tarnAt = (p: d.v2f) => {
  'use gpu';
  const cell = std.floor(p / TARN_CELL);
  randf.seed3(d.vec3f(cell, 91.3));
  const centre = (cell + 0.3 + d.vec2f(randf.sample(), randf.sample()) * 0.4) * TARN_CELL;
  // Most ponds are small and a few wide, and they gather in districts with little water between
  const size = randf.sample();
  const radius = 10 + 80 * size * size * size;
  const q = warped(centre);
  const country = countryOf(q);
  const district = std.max(std.smoothstep(0, 0.3, perlin.sample(centre / DISTRICTS + 8.1)) * 0.3 * (1 - country.y), country.z);
  if (randf.sample() > TARNS * district) return d.vec4f(centre, radius, 0);
  // Off its bank a pond shapes nothing, so neither its land nor its shore is measured
  if (std.distance(p, centre) / radius >= BANK) return d.vec4f(centre, radius, 0);
  let surface = d.f32(0);
  for (let n = 0; n <= SHORE; n++) {
    // The centre first, then the shore all around
    const angle = (d.f32(n - 1) / SHORE) * Math.PI * 2;
    const at = std.select(q + d.vec2f(std.cos(angle), std.sin(angle)) * radius, q, n === 0);
    let there = std.copy(country);
    if (n > 0) there = countryOf(at);
    const low = lowlandOf(at, there);
    const range = rangeOf(at, low, d.f32(1));
    if (n === 0) {
      const arid = aridOf(at, low.y, range.foot, there);
      surface = std.floor(low.x + range.rise) + 1;
      const lowland = range.foot < 0.02 && arid.y < 0.02;
      const high = range.floor > 0.999 && range.rise > 300;
      if (!(lowland || high) || surface < SEA + 3) return d.vec4f(centre, radius, 0);
    } else if (low.x + range.rise < surface - FALLS) return d.vec4f(centre, radius, 0);
  }
  // Away from volcanoes, asked once past the loop so compilers do not unroll its nine cells into each step
  if (volcanoNear(centre - SEED) <= 1.3) return d.vec4f(centre, radius, 0);
  return d.vec4f(centre, radius, surface);
};
