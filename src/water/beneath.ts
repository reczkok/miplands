import { cameras, environment, shading } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuBuffer, type TgpuUniform, type UniformFlag } from 'typegpu';
import type { Shown } from '../render/faces.ts';
import type { Weather } from '../render/sheet.ts';
import type { Caustics } from './caustics.ts';
import { WET, type Fluid } from './fluid.ts';
import type { Levels } from './held.ts';

/**
 * Under the water: what a cell of it takes from the light, red, green and blue, and the colour
 * it scatters back; the light dims with depth `DIMS` times faster than along a ray, as the sun's
 * way down is longer. The bed's caustics fade by e every `CAUSTICS.fades` cells deeper and are
 * gone past `CAUSTICS.deepest`. Water bends light by `IOR`; the picture darkens towards its
 * corners by `CORNERS`.
 */
const ABSORBS = d.vec3f(0.22, 0.045, 0.05);
const SCATTERS = d.vec3f(0.09, 0.55, 0.58);
const DIMS = 1.6;
const CAUSTICS = { light: 1, fades: 12, deepest: 30, reach: 60 } as const;
const IOR = 1.333;
/** How far past the near plane a falling ray may meet the surface and count as entering it there, in cells. */
const HAND = 0.5;
/**
 * The surface seen from under it: the water's own colour, and over it the light from above, the
 * sky's at the zenith `UNDERSIDE.sky` of it and the light's `UNDERSIDE.light`, by the ray's
 * steepness to the power `UNDERSIDE.opens` against the surface tilted `UNDERSIDE.tilt` a texel at
 * a time; the caustics' lines brighten it all `UNDERSIDE.lines` more within `UNDERSIDE.fades` cells,
 * cut to the texels looking up more steeply than `UNDERSIDE.crisp[1]` and smooth under `UNDERSIDE.crisp[0]`,
 * where the texels would stretch into streaks.
 * Towards the sun, as the water bends it, a glare `UNDERSIDE.glare` sharp as `UNDERSIDE.sharp`
 * and a halo `UNDERSIDE.halo` as wide as `UNDERSIDE.spread`.
 */
const UNDERSIDE = { sky: 3, light: 0.35, opens: 1.5, tilt: 0.06, lines: 0.7, fades: 25, crisp: [0.25, 0.6], glare: 4, sharp: 800, halo: 0.15, spread: 40 } as const;
const CORNERS = 0.1;
/**
 * Shafts of sun under the surface: the caustics' lines spread `SHAFTS.spread` times wider, cast
 * down the sun's ray, read at `SHAFTS.taps` points over the nearest `SHAFTS.reach` cells of a ray,
 * brightest looking towards the sun as the water bends its light.
 */
const SHAFTS = { spread: 5, taps: 4, reach: 14, light: 0.12, fades: 0.12 } as const;
/**
 * The meniscus where the surface crosses the near plane: a dark line `MENISCUS.dark` pixels wide
 * under it, dimming by `MENISCUS.dims`, and a bright one `MENISCUS.bright` wide over it.
 */
const MENISCUS = { dark: 2.5, dims: 0.6, bright: 1.5, brightens: 0.8 } as const;
/** How high the surface's fine ripples stand at the waterline, in cells. */
const RIPPLES = 0.03;

/**
 * Where a pixel's point on the near plane lies against the water: the surface over the eye's
 * column, the surface there with its ripples, how far over it the point lies, in pixels, and
 * whether the pixel looks out from under it.
 */
export const Lens = d.struct({ over: d.f32, surface: d.f32, meniscus: d.f32, sunken: d.bool });

/** How much the meniscus brightens or darkens a pixel `meniscus` pixels over the surface at the near plane. */
export const meniscusAt = (meniscus: number) => {
  'use gpu';
  if (std.abs(meniscus) >= MENISCUS.dark + 1) return d.f32(1);
  const dark = std.select(d.f32(0), 1 - std.smoothstep(MENISCUS.dark * 0.4, MENISCUS.dark, -meniscus), meniscus < 0);
  const bright = std.select(d.f32(0), 1 - std.smoothstep(MENISCUS.bright * 0.4, MENISCUS.bright, meniscus), meniscus >= 0);
  return (1 - MENISCUS.dims * dark) * (1 + MENISCUS.brightens * bright);
};

/** What an eye under the water sees: the water's colour and light over the land, its surface's underside, and shafts of sun. */
export function create(
  fluid: Fluid,
  maps: Levels,
  caustics: Caustics,
  time: TgpuUniform<d.F32>,
  weather: TgpuBuffer<typeof Weather> & UniformFlag,
  shown: TgpuUniform<typeof Shown>,
  shafts: boolean,
) {
  const { cellIn, wetAt } = maps;
  const skies = weather.as('uniform');

  /**
   * The surface over the eye's column: the water the window's column holds, else level 0's word's,
   * or that of the space other than its ground's the eye stands in, a cave's under the column's
   * ground.
   */
  const surfaceOver = (eye: d.v3f) => {
    'use gpu';
    const column = d.vec2i(std.floor(eye.xz));
    if (!fluid.inside(column)) {
      const held = wetAt(cellIn(0, eye.xz), eye.y);
      return std.select(d.f32(-1e9), held.surface, held.wet && eye.y >= held.ground);
    }
    const held = fluid.columnAt(column);
    return std.select(d.f32(-1e9), held.x + held.y, held.y > WET && eye.y >= held.x);
  };
  /** The surface of the water in the other space of the eye's column the eye stands in, as a tunnel flooded under a lake; -1e9 where it stands in none that holds water. */
  const shelfOver = (eye: d.v3f) => {
    'use gpu';
    const shelves = fluid.shelvesOf(d.vec2i(std.floor(eye.xz)));
    for (let k = d.u32(0); k < shelves.y; k++) {
      const space = fluid.shelfAt(shelves.x + k);
      if (space.water > WET && space.floor <= eye.y && eye.y < space.ceiling) return space.floor + space.water;
    }
    return d.f32(-1e9);
  };

  /**
   * The water over the eye, the same for every pixel, so the sea's vertices find it once: the
   * surface over the eye's column, from the space other than its ground's it stands in where that
   * holds water, and that space's surface, -1e9 where it stands in none.
   */
  const eyeOver = () => {
    'use gpu';
    const eye = cameras.current.$.position;
    const shelf = shelfOver(eye);
    return d.vec2f(std.select(surfaceOver(eye), shelf, shelf > -1e8), shelf);
  };

  /**
   * Under the water or not, a pixel at a time: where its point on the near plane lies, against the
   * surface the water's quads draw there, so the line follows the waves as the eye passes through,
   * and the ripples' fine layer, where the sea draws it. The ray meets land `reach` along it at
   * depth `depth`, and the window's water or a box `waved` along it; `eye` is the water over the
   * eye, as `eyeOver` finds it.
   */
  const lensAt = (ray: ReturnType<typeof cameras.rayOf>, depth: number, reach: number, waved: number, eye: d.v2f) => {
    'use gpu';
    const view = cameras.current.$;
    const over = eye.x;
    const shelf = eye.y;
    const nearest = cameras.distanceOf(view, d.f32(1 - cameras.farDepth())) / std.dot(ray.direction, cameras.forwardOf(view));
    let line = view.position.y - over;
    let surface = over;
    let sunken = line < 0;
    let meniscus = d.f32(1e9);
    if (std.abs(line) < 1) {
      const lens = ray.origin + ray.direction * nearest;
      surface = fluid.surfaceAt(lens.xz);
      if (surface < -1e8 || shelf > -1e8) surface = over;
      surface += perlin2d.sample(lens.xz * 1.7 + d.vec2f(time.$ * -0.52, time.$ * 0.38)) * RIPPLES;
      line = lens.y - surface;
      sunken = line < 0;
      meniscus = (line * shown.$.focal) / nearest;
      // Over the water at the near plane, a ray falling steeply enough to meet the surface within
      // `HAND` past it may find the quads there behind the near plane: if it finds no water in front
      // of land under the surface, it entered it there. Any shallower ray meets the water where the
      // quads or the sea's plane draw it
      if (!sunken && line < -ray.direction.y * HAND && depth !== cameras.farDepth() && ray.origin.y + ray.direction.y * reach < surface) {
        sunken = waved >= reach;
      }
    }
    return Lens({ over, surface, meniscus, sunken });
  };

  /**
   * What an eye under the water sees along a ray from `eye`, the surface at `over`: the land, dimmed
   * by the water over it on the sun's way down and on the way to the eye, with caustics on a bed in
   * the sun, and the light the water scatters on the way. Looking up, the surface's underside, lit
   * from over it. `sky` says the ray met no land.
   */
  const beneath = (eye: d.v3f, direction: d.v3f, land: d.v3f, sky: boolean, reach: number, over: number, ndc: d.v2f) => {
    'use gpu';
    const sun = shading.towardsSun();
    // The light at the surface over the eye, and the share the sun gives it, which falls at night
    const light = shading.incoming(d.vec3f(eye.x, over, eye.z));
    const sunny = std.saturate(sun.y * 4) * (1 - skies.$.night * 0.85);
    // Clamped so a ray from just over a rippled surface never runs backwards through the water
    const toSurface = std.select(d.f32(1e9), std.max(over - eye.y, 0) / direction.y, direction.y > 1e-4);
    const through = std.clamp(std.min(reach, toSurface), 0, 400);
    let seen = d.vec3f(land);
    if (toSurface < reach) {
      // The water's own colour, and the light from over it, brightest looking straight up and
      // rippling a texel at a time, with the caustics' lines and the sun's glare as the water bends it
      const hit = eye + direction * toSurface;
      const tilt = caustics.tilt(hit.xz, time.$) * UNDERSIDE.tilt;
      const up = std.saturate(std.dot(direction, std.normalize(d.vec3f(tilt.x, 1, tilt.y))));
      const crisp = std.smoothstep(UNDERSIDE.crisp[0], UNDERSIDE.crisp[1], up);
      let pattern = caustics.soft(hit.xz + time.$ * 0.15, 1);
      if (crisp > 0) pattern = std.mix(pattern, caustics.at(hit.xz, time.$), crisp);
      const lines = std.smoothstep(0.55, 0.95, pattern) * std.exp(-toSurface / UNDERSIDE.fades);
      const zenith = environment.reflection(d.vec3f(0, 1, 0), d.f32(1));
      const lit = (zenith * UNDERSIDE.sky + light * UNDERSIDE.light) * std.pow(up, UNDERSIDE.opens);
      const toward = std.saturate(-std.dot(direction, std.refract(std.neg(sun), d.vec3f(0, 1, 0), 1 / IOR)));
      const air = shading.settings();
      const glare = air.sunColor * (air.sunIntensity * sunny * (std.pow(toward, UNDERSIDE.sharp) * UNDERSIDE.glare + std.pow(toward, UNDERSIDE.spread) * UNDERSIDE.halo) * (0.5 + lines));
      seen = (SCATTERS * light * (std.exp(-ABSORBS * DIMS * std.max(over - eye.y, 0)) * 0.6) + lit) * (1 + lines * UNDERSIDE.lines) + glare;
    } else {
      const bed = eye + direction * reach;
      const depth = std.max(over - bed.y, 0);
      seen = land * std.exp(-ABSORBS * DIMS * depth);
      const fade = std.exp(-depth / CAUSTICS.fades) * (1 - std.smoothstep(CAUSTICS.deepest * 0.6, CAUSTICS.deepest, depth)) * (1 - std.smoothstep(CAUSTICS.reach * 0.6, CAUSTICS.reach, reach));
      if (fade * sunny > 0.01 && !sky) {
        // Cast down the sun's ray from the surface, in the blocks' texels
        const cast = bed.xz + (sun.xz / std.max(sun.y, 0.2)) * depth;
        const lines = std.smoothstep(0.72, 0.92, caustics.at(cast, time.$));
        const lit = shading.sunShadowed(shading.pointAt(bed, d.vec3f(0, 1, 0)));
        seen *= 1 + lines * CAUSTICS.light * sunny * lit * fade;
      }
    }
    // Absorbed on the way to the eye, and lit by the scattered light of the way's middle depth
    const passed = std.exp(-ABSORBS * through);
    const middle = eye.y + direction.y * through * 0.5;
    let color = seen * passed + SCATTERS * light * std.exp(-ABSORBS * DIMS * std.max(over - middle, 0)) * (1 - passed) * 0.6;
    if (shafts && sunny > 0.01) {
      const below = std.refract(std.neg(sun), d.vec3f(0, 1, 0), 1 / IOR);
      const towards = std.saturate(-std.dot(direction, below));
      const far = std.min(through, SHAFTS.reach);
      let gathered = d.f32(0);
      for (let n = 0; n < SHAFTS.taps; n++) {
        const t = ((d.f32(n) + 0.5) / SHAFTS.taps) * far;
        const p = eye + direction * t;
        const cast = p.xz + (sun.xz / std.max(sun.y, 0.2)) * std.max(over - p.y, 0);
        gathered += std.smoothstep(0.35, 0.8, caustics.soft(cast, SHAFTS.spread)) * std.exp(-SHAFTS.fades * t);
      }
      color += SCATTERS * light * sunny * (gathered / SHAFTS.taps) * far * SHAFTS.light * (0.3 + 1.5 * towards * towards * towards);
    }
    return color * (1 - CORNERS * std.dot(ndc, ndc) * 0.5);
  };

  return { eyeOver, lensAt, beneath };
}
