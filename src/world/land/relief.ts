import { d, std } from 'typegpu';
import { SEA } from '../cells.ts';
import * as perlin from '../perlin.ts';

/**
 * The relief every part of the land shares: the world's seed and the warp every large field bends
 * with, the filter that fades octaves finer than a level's cells, the profiles valleys and strata
 * carve, the heights where woods give way to bare rock and snow, the rock's strata, and the fine
 * relief over everything.
 */

/** Where the world's one seed places the origin in the noise. */
export const SEED = d.vec2f(1830, -2440);

/** How much of an octave `wavelength` columns long survives sampling every `spacing` columns. */
export const kept = (wavelength: number, spacing: number) => {
  'use gpu';
  return std.saturate(wavelength / (2 * spacing) - 0.5);
};

/** A point of the noise warped as every large field bends. */
export const warped = (p: d.v2f) => {
  'use gpu';
  return p + d.vec2f(perlin.sample(p / 900 + 3.7), perlin.sample(p / 900 + 41.9)) * 90;
};

/** How much of a U-shaped valley's depth a point takes, `apart` from its line: all on its floor, then less up walls that steepen off the floor and ease into the shoulder above. */
export const carved = (apart: number, floor: number, wall: number) => {
  'use gpu';
  return 1 - std.smoothstep(floor, wall, apart);
};

/** Steps of `rise` cells with short slopes between them, as rock that weathers in strata. */
export const strata = (height: number, rise: number) => {
  'use gpu';
  const tread = height / rise;
  return (std.floor(tread) + std.smoothstep(0.42, 0.58, std.fract(tread))) * rise;
};

/**
 * On the ranges, woods thin out to this treeline, over meadows that give way to bare rock and
 * scree from this high; under the treeline, roots hold slopes `clings` steeper again.
 */
export const ALPINE = { treeline: SEA + 620, bare: SEA + 880, clings: 0.6 };
/** A drop to a neighbour steeper than this, in cells per cell, bares the land to rock over the treeline. */
export const STEEP = 2.2;

/** The slope, in cells per cell, that bares the land to rock `height` cells high. */
export const bareSlopeAt = (height: number) => {
  'use gpu';
  return STEEP * (1 + ALPINE.clings * (1 - std.smoothstep(ALPINE.treeline - 200, ALPINE.treeline, height)));
};
/**
 * Snow lies over this height, raised by up to `aspect` on slopes that face the noon sun and
 * lowered as much on those that face away, ragged by `ragged`, and slides off slopes steeper than
 * `holds` of `STEEP`; under the bare heights' line, a slope steeper than `scree` of it lies in
 * loose rock.
 */
export const SNOW = { line: SEA + 840, aspect: 120, ragged: 50, holds: 0.7, scree: 0.45 };

/** The snow line at `xz` on a slope facing the noon sun by `sunward`, from -1 away to 1 towards. */
export const snowLineAt = (xz: d.v2f, sunward: number) => {
  'use gpu';
  return SNOW.line + SNOW.aspect * sunward + SNOW.ragged * perlin.sample(xz / 170 + 4.7);
};

/**
 * Rock lies in strata of this mean thickness in cells, unevenly thick, tilted across the land by
 * up to `tilt` cells and broken by faults that shift them by up to `faults` of a band.
 */
export const STRATA = { band: 30, uneven: 0.4, tilt: 40, faults: 0.5 };

/** How far up through the strata a point of rock lies, in bands: the whole part its stratum, the fraction how far up through it. */
export const stratumOf = (height: number, xz: d.v2f) => {
  'use gpu';
  const p = xz + SEED;
  const t = (height + perlin.sample(p / 900 + 5.5) * STRATA.tilt) / STRATA.band + perlin.sample(p / 260 + 3.3) * STRATA.faults;
  return t + STRATA.uneven * perlin.sample(d.vec2f(t * 0.37, 5.1));
};

/**
 * Fine relief in four octaves that settle on slopes: each octave weighs less where the ones before
 * it already slope, so hollows stay smooth and crests stay rough. Octaves finer than `spacing`
 * fade out.
 */
export const damped = (q: d.v2f, spacing: number) => {
  'use gpu';
  let sum = d.f32(0);
  let slope = d.vec2f();
  let wavelength = d.f32(160);
  let weight = d.f32(1);
  for (let octave = 0; octave < 4; octave++) {
    const sample = perlin.sampleWithGradient(q / wavelength + d.vec2f(17.3, 41.7) * d.f32(octave));
    slope += sample.yz;
    const keep = std.smoothstep(2 * spacing, 4 * spacing, wavelength);
    sum += (keep * weight * sample.x) / (1 + 0.8 * std.dot(slope, slope));
    wavelength /= 1.95;
    weight *= 0.5;
  }
  return sum;
};
