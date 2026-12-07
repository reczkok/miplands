import { d, std } from 'typegpu';
import { SEA } from '../cells.ts';
import * as perlin from '../perlin.ts';
import { carved } from './relief.ts';

/**
 * The lowland and its countries: canyon country, deep forest, lake districts and volcanic fields
 * from a wet and a warm field, the high plateau and the inland sea, the basins, swells and hill
 * country between them, and how dry each lies.
 */

/**
 * The countries of the lowland, each some kilometres across, from a wet and a warm field: red
 * canyon country where it is dry and warm, deep forest where it is wet and cool, a lake district
 * where it is wet and warm, and apart from those a volcanic field, a high plateau on cliffs and an
 * inland sea, each where its own field rises. Returns the canyon country, forest, lake district
 * and volcanic field, from 0 to 1.
 */
const COUNTRIES = 9000;
export const countryOf = (q: d.v2f) => {
  'use gpu';
  const wet = perlin.sample(q / COUNTRIES + 5.7);
  const warm = perlin.sample(q / COUNTRIES + 61.2);
  const canyons = std.smoothstep(0.06, 0.16, warm) * std.smoothstep(0.04, -0.06, wet);
  const forest = std.smoothstep(0.06, 0.16, wet) * std.smoothstep(0.08, -0.02, warm);
  const lakes = std.smoothstep(0.02, 0.12, wet) * std.smoothstep(0.0, 0.1, warm);
  const fire = std.smoothstep(0.24, 0.31, perlin.sample(q / 7000 + 33.3));
  return d.vec4f(canyons, forest, lakes, fire);
};
/** How far a warped point lies on the high plateau, and in the inland sea. */
export const plateauAndSeaOf = (q: d.v2f) => {
  'use gpu';
  return d.vec2f(std.smoothstep(0.27, 0.31, perlin.sample(q / 6000 + 47.1)), std.smoothstep(-0.27, -0.37, perlin.sample(q / 11000 + 91.7)));
};

/**
 * Hill country in the lowland: how high its hills roll, how high an escarpment stands, and the
 * floor and wall of its river valleys in their field's value.
 */
const HILLS = { tall: 90, scarp: 40, river: [0.015, 0.12] as const };

/**
 * The lowland at a warped point in a `country`: basins that fill into lakes, swells between them
 * and hill country inland, as its
 * height, how far inland it lies, and how far inland its country lies at the scale of the ranges,
 * which rise from the land and sink towards the great lakes and the inland sea, never from one
 * shore to the next, and leave the volcanic fields open.
 */
export const lowlandOf = (q: d.v2f, country: d.v4f) => {
  'use gpu';
  const broad = perlin.sample(q / 2600);
  const sea = plateauAndSeaOf(q).y;
  // Canyon country holds no lakes, forest and volcanic fields few; a lake district holds more
  const basin =
    perlin.sample(q / 560 + 37.1) + broad * 0.6 - sea * 0.9 + country.x * 0.7 + country.y * 0.45 + country.w * 0.3 - country.z * 0.12;
  const inland = std.smoothstep(-0.36, -0.14, basin);
  const upland = std.smoothstep(-0.2, 0.3, basin);
  const swell = perlin.sample(q / 150 + 5.3) * 0.5 + 0.5;
  // Away from the water, hill country a kilometre or two across, escarpments where a bed of rock
  // breaks off, and broad river valleys that carry the hills down to the lakes
  const rolling = std.saturate(perlin.sample(q / 1600 + 12.7) + 0.5 * perlin.sample(q / 700 + 44.1) + 0.3) * HILLS.tall;
  const scarp = std.smoothstep(-0.01, 0.02, perlin.sample(q / 2600 + 71.9)) * HILLS.scarp;
  const river = carved(std.abs(perlin.sample(q / 2200 + 29.3)), d.f32(HILLS.river[0]), d.f32(HILLS.river[1]));
  const hilly = upland * inland * (1 - sea) * (1 - 0.6 * country.z) * (1 - country.x);
  const hills = (rolling + scarp) * (1 - 0.9 * river) * hilly;
  return d.vec3f(
    SEA - 10 + inland * (12 + swell * swell * (6 + upland * 16)) + hills,
    inland,
    std.smoothstep(-0.5, 0.05, broad) * (1 - sea) * (1 - 0.85 * country.w),
  );
};

/**
 * How dry a warped point's country is, and how far it lies on a plateau, given how far into a
 * range's foothills it lies and its `country`: dry all over canyon country, in patches elsewhere
 * but forest and lake districts, and red rock country stays off the ranges.
 */
export const aridOf = (q: d.v2f, inland: number, foot: number, country: d.v4f) => {
  'use gpu';
  const patch = std.smoothstep(-0.02, 0.28, perlin.sample(q / 1300 + 73.4));
  const dry = std.max(patch * 0.3 * (1 - country.y - country.z), country.x * (0.7 + 0.3 * patch)) * inland * (1 - foot * 0.6);
  const lift = std.smoothstep(0.16, 0.22, perlin.sample(q / 700 + 8.9) + dry * 0.25);
  return d.vec2f(dry, dry * lift * (1 - foot));
};
