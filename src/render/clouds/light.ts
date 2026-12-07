import { environment, shading, tone } from '@typegpu/kit';
import { d, std } from 'typegpu';
import { PHONE } from '../../app/reach.ts';
import { floorAt } from './columns.ts';
import { BASE_Y, BOTTOM, CEILING, CUBE } from './field.ts';

/** The sun's warmth on what it reaches through little cloud when low, and the zenith's blue the sky lends the shade */
const WARM = d.vec3f(1.35, 0.9, 0.52);
const BLUE = 0.7;
/**
 * A high sun's light scattered on into the cloud, as a share of the direct light, and how fast it
 * fades with depth: it carries a noon cloud's flanks, so its sky fill drops away there, while the
 * belly, deep under the whole column, stays grey. It grows in as the sun climbs between the
 * heights `HIGH_SUN`, so a low sun's look keeps none of it.
 */
const SCATTERED = 1.6;
const NOON_LIT = 1.5;
const SCATTER_THINS = 0.12;
const HIGH_SUN = [0.35, 0.75] as const;
const POWDER = 0.72;
/** Optical thickness of one full cloud cube */
export const SIGMA = 1.3;
const SEEN = 0.8;
const STEPS = 20;
const FIRST = 0.15;
const GROWS = 0.1;
/**
 * The steps of the march towards the eye, reaching as far as `STEPS` would: near the eye, and
 * past the fine level's window, 2 km and more out, where a cloud spans few pixels. A phone takes fewer.
 */
export const EYE_STEPS = PHONE ? 5 : 10;
export const FAR_EYE_STEPS = PHONE ? 4 : 6;
/** How deep, in cells of full cloud, the march towards the eye goes before the thin edges' light it finds is too faint to see */
const OPAQUE = 8 * CUBE;
/** March the nearest sun samples per pixel to resolve fine shadows. Bake the remaining distance */
const NEAR_STEPS = 6;
export const NEAR_REACH = CUBE * (NEAR_STEPS * FIRST + (GROWS * NEAR_STEPS * (NEAR_STEPS - 1)) / 2);
export const MARCH_REACH = CUBE * (STEPS * FIRST + (GROWS * STEPS * (STEPS - 1)) / 2);
const ALBEDO = 0.3;
/** The sky's light a cloud sends back where the sun lights it and where the sun is hidden: the shade fills with the sky's blue */
const SKY_LIT = 0.45;
const SKY_SHADE = 1.5;
/** The sky's light at a heap's floor, as a share of its light `TOP_Y` cells over it */
const FLOOR = 0.42;
const TOP_Y = 8 * CUBE;

const lobe = (cosine: number, g: number) => {
  'use gpu';
  return (1 - g * g) / std.pow(1 + g * g - 2 * g * cosine, 1.5);
};

/**
 * The optical depth of cloud of a density from a point along a direction, over `steps` growing
 * steps that reach as far as the full march's `STEPS` do, up to its `ceiling` and down to its
 * `bottom`.
 */
export const marchOf = (steps: number, densityOf: (at: d.v3f) => number, ceiling: number = CEILING, bottom: number = BOTTOM) => {
  const grows = (GROWS * STEPS * (STEPS - 1) + FIRST * (STEPS - steps) * 2) / (steps * (steps - 1));
  return (from: d.v3f, direction: d.v3f, enough: number) => {
    'use gpu';
    let depth = d.f32(0);
    let along = d.f32(CUBE * FIRST * 0.5);
    let step = d.f32(CUBE * FIRST);
    for (let i = 0; i < steps; i++) {
      const point = from + direction * (along + step * 0.5);
      // Past the field's top or under its floor the march meets no more cloud, and past
      // `enough` no more that shows
      if ((direction.y > 0 && point.y > ceiling) || (direction.y < 0 && point.y < bottom) || depth > enough) break;
      depth += densityOf(point) * step;
      along += step;
      step += CUBE * grows;
    }
    return (depth / CUBE) * SIGMA;
  };
};

/**
 * The march's first `NEAR_REACH` towards the sun through a density in `steps` even steps, in cells
 * of full cloud: for cloud too far for a step's shadow to fall crisp, a few steps standing in for
 * `nearSunOf`'s.
 */
export const roughNearSunOf = (densityOf: (at: d.v3f) => number, steps: number) => (from: d.v3f, sun: d.v3f) => {
  'use gpu';
  const step = d.f32(NEAR_REACH / steps);
  let depth = d.f32(0);
  for (let i = 0; i < steps; i++) {
    const point = from + sun * (step * (d.f32(i) + 0.5));
    if (point.y > CEILING) break;
    depth += densityOf(point) * step;
  }
  return depth;
};

/** The march's first `NEAR_STEPS` towards the sun through a density, as the full march takes them, in cells of full cloud */
export const nearSunOf = (densityOf: (at: d.v3f) => number) => (from: d.v3f, sun: d.v3f) => {
  'use gpu';
  let depth = d.f32(0);
  let along = d.f32(CUBE * FIRST * 0.5);
  let step = d.f32(CUBE * FIRST);
  for (let i = 0; i < NEAR_STEPS; i++) {
    const point = from + sun * (along + step * 0.5);
    if (point.y > CEILING) break;
    depth += densityOf(point) * step;
    along += step;
    step += CUBE * GROWS;
  }
  return depth;
};

export const heapFloorAt = (column: d.v2f) => {
  'use gpu';
  return BASE_Y + floorAt(column) * CUBE;
};

/** How high in its heap a point of the field stands, from 0 at its floor, at a height in cells, to 1 at its top */
export const highOver = (at: d.v3f, floor: number) => {
  'use gpu';
  return std.saturate((at.y - floor) / TOP_Y);
};

export const skyOverCloud = () => {
  'use gpu';
  const skyUp = environment.irradiance(d.vec3f(0, 1, 0));
  const zenith = environment.backdrop(d.vec3f(0, 1, 0));
  return std.mix(skyUp, zenith * (tone.luminance(skyUp) / std.max(tone.luminance(zenith), 1e-4)), BLUE);
};

export const groundUnderCloud = () => {
  'use gpu';
  return environment.irradiance(d.vec3f(0, -1, 0));
};

export const aroundOf = (densityOf: (at: d.v3f) => number) => (at: d.v3f, _normal: d.v3f) => {
  'use gpu';
  const reach = CUBE * 0.8;
  return (
    densityOf(at + d.vec3f(reach, 0, 0)) +
    densityOf(at - d.vec3f(reach, 0, 0)) +
    densityOf(at + d.vec3f(0, reach, 0)) +
    densityOf(at - d.vec3f(0, reach, 0)) +
    densityOf(at + d.vec3f(0, 0, reach)) +
    densityOf(at - d.vec3f(0, 0, reach))
  );
};

export const overOf = (densityOf: (at: d.v3f) => number) => (at: d.v3f, _normal: d.v3f) => {
  'use gpu';
  return densityOf(at + d.vec3f(0, CUBE * 1.2, 0)) + densityOf(at + d.vec3f(0, CUBE * 2.6, 0)) + densityOf(at + d.vec3f(0, CUBE * 4.5, 0));
};

export interface Surroundings {
  readonly skyOf?: () => d.v3f;
  readonly groundOf?: () => d.v3f;
  /** About six samples' worth of the density round a point on a face of `normal`, as `aroundOf` takes them */
  readonly aroundOf?: (at: d.v3f, normal: d.v3f) => number;
  /** About three samples' worth of the density over a point on a face of `normal`, as `overOf` takes them */
  readonly overOf?: (at: d.v3f, normal: d.v3f) => number;
}

export const lightWith = (
  densityOf: (at: d.v3f) => number,
  sunDepthOf: (from: d.v3f, sun: d.v3f) => number,
  thinOf: (from: d.v3f, direction: d.v3f, enough: number) => number,
  highOf: (at: d.v3f) => number,
  sunColorOf: () => d.v3f,
  surroundings: Surroundings = {},
) => {
  const skyOf = surroundings.skyOf ?? skyOverCloud;
  const groundOf = surroundings.groundOf ?? groundUnderCloud;
  const around = surroundings.aroundOf ?? aroundOf(densityOf);
  const over = surroundings.overOf ?? overOf(densityOf);
  return (at: d.v3f, normal: d.v3f, view: d.v3f) => {
    'use gpu';
    const air = shading.settings();
    const sunColor = sunColorOf();
    const sun = shading.towardsSun();

    // Multiple scattering transmits light deeper into a sunlit cloud
    const toSun = sunDepthOf(at, sun);
    const direct = std.exp(-toSun);
    // Never onto the belly's undersides, which a noon cloud keeps grey
    // From under the cloud a noon cloud keeps its dark belly and its rims as they are, so the lift
    // fades out as the eye drops below the point it sees
    const rising =
      std.smoothstep(HIGH_SUN[0], HIGH_SUN[1], sun.y) * std.saturate(1 + normal.y * 1.5) * (1 - std.smoothstep(0.25, 0.55, -view.y));
    const lifted = SCATTERED * rising;
    const carried = std.exp(-toSun * SCATTER_THINS);
    const through = (direct + 0.2 * std.exp(-toSun * 0.25) + lifted * carried) / (1.2 + lifted);
    const cosine = std.dot(std.neg(view), sun);
    const phase = std.mix(1, lobe(cosine, 0.55), 0.35);
    const low = std.saturate(1 - sun.y * 1.6);
    const warmth = std.mix(d.vec3f(1), WARM, low * std.exp(-toSun * 0.6));

    // Exposed corners scatter less light than the interior of a broad bank
    const powder = std.mix(POWDER, 1, std.smoothstep(1.2, 3.2, around(at, normal)));
    const sunlit = sunColor * warmth * (air.sunIntensity * through * phase * powder * ALBEDO * std.mix(1, NOON_LIT, rising));

    // Overhead cloud reduces the sky contribution at the base
    const high = highOf(at);
    const skyLit = skyOf() * (std.mix(FLOOR, 1, std.sqrt(high)) * std.exp(-over(at, normal) * 0.35));
    const groundLit = groundOf() * ((1 - high) * 0.35);

    // Thin edges transmit sunlight when viewed against the sun
    const forward = std.smoothstep(0, 0.2, cosine);
    let glow = d.vec3f();
    if (forward > 0) {
      const thin = std.exp(-thinOf(at, std.neg(view), d.f32(OPAQUE)) * (SEEN / SIGMA));
      glow = sunColor * (air.sunIntensity * thin * lobe(cosine, 0.7) * 0.12 * std.exp(-toSun * 0.3) * forward);
    }
    // The shade fills with the sky's blue where the sun is hidden, less where a high sun's
    // scattered light carries a flank
    const filled = std.mix(std.mix(SKY_SHADE, SKY_LIT, through), SKY_LIT, (lifted / SCATTERED) * carried);
    return sunlit + glow + (skyLit + groundLit) * filled;
  };
};
