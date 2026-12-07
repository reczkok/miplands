import { baker, cameras, environment, shading, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';

/** Sheet altitude far above the peaks, and the curvature radius that bends it down to the horizon */
export const HIGH = 6500;
const BENDS = 400000;
/**
 * Lengths and drift are tuned for a layer `K` times nearer (about 720 cells up) and scaled by `K`,
 * so the sheet subtends the same angles and moves as fast as low cumulus. The bake is snapped to
 * whole texels so rebakes keep the pattern in place, and reruns when the eye strays `HEAPS.stray`.
 * Shading compares thickness `HEAPS.sunward` towards the sun. Opacity falls by e every `HEAPS.thins`
 */
const K = 9;
const DRIFT = d.vec2f(7, 3).mul(K);
const HEAPS = {
  texels: 1024,
  span: 24000 * K,
  stray: 3000 * K,
  sunward: 140 * K,
  billows: 3200 * K,
  cover: [9000 * K, 21000 * K],
  thins: 12000 * K,
} as const;
/** Extra brightness under a high sun so noon rims still read against sunlit snow */
const NOON_LIT = 1.12;
const HIGH_SUN = [0.35, 0.7] as const;
/** Darkest shadow on the ground, faded out across the low-sun band */
const SHADE = 0.72;
const LOW_SUN = [0.08, 0.25] as const;

/**
 * One shared uniform because the land pipelines already bind as many uniform buffers as WebGPU
 * guarantees. The CPU only patches fields, since the sky bake writes `skyLight`, `heapSky` and
 * `heapGround` on the GPU and a whole-struct `write` would zero them
 */
export const Weather = d.struct({
  /** 0 by day, 1 at night */
  night: d.f32,
  /** 0..1, thickest at dawn */
  mist: d.f32,
  /** Bake centre in drifting air space */
  heaped: d.vec2f,
  /** Ambient sky light on the sheet, written by the sky bake */
  skyLight: d.vec3f,
  /** Upward sky irradiance from the sky bake, read by the GI solver */
  skyUp: d.vec3f,
  /** Sky light from above and ground bounce from below on the low banks, written by the sky bake */
  heapSky: d.vec3f,
  heapGround: d.vec3f,
  /** Sun colour on the banks and the sheet, which stay lit after sunset on the land */
  heapSun: d.vec3f,
  sheetSun: d.vec3f,
  /** Light shaft strength, dipping to 0 during the sun-to-moon handover */
  beams: d.f32,
  /** Seeds the air jitter */
  frame: d.u32,
  /** Fireball position and intensity, `w = 0` when idle */
  blast: d.vec4f,
  /** Shock front `(origin.xz, radius, strength)`, `w = 0` when idle */
  front: d.vec4f,
  /** Bank shadow map: the sun it was baked for, and its corner and size in bank cells */
  bankSun: d.vec4f,
  bankShadow: d.vec4f,
});

type Weathered = d.InferInput<typeof Weather>;
export type Atmosphere = Pick<Weathered, 'night' | 'mist' | 'heapSun' | 'sheetSun' | 'beams' | 'frame'>;
export type Blast = Pick<Weathered, 'blast' | 'front'>;
export type Banks = Pick<Weathered, 'bankSun' | 'bankShadow'>;

/** Burst colour, and the distance where it falls to half */
const FLASHED = d.vec3f(1, 0.9, 0.75);
const BLAST_REACH = 3000;

/** Unshadowed second sun with slow distance falloff */
export const blastLight = (blast: d.v4f, at: d.v3f, normal: d.v3f) => {
  'use gpu';
  if (blast.w <= 0) return d.vec3f();
  const off = blast.xyz - at;
  const far = std.length(off);
  const facing = std.saturate(std.dot(normal, off / std.max(far, 1)) * 0.9 + 0.1);
  return FLASHED * ((blast.w * facing) / (1 + (far / BLAST_REACH) * (far / BLAST_REACH)));
};

/** Dust raised by a shock front: a bright edge with fainter haze behind */
export const frontAt = (front: d.v4f, at: d.v3f) => {
  'use gpu';
  if (front.w <= 0) return d.f32(0);
  const wide = 18 + front.z * 0.012;
  const off = (std.distance(at.xz, front.xy) - front.z) / wide;
  return front.w * (std.exp(-off * off) + 0.35 * std.exp(-((off + 3) * (off + 3)) / 4));
};

/** Unreachable cloud layer far above the peaks, drifting with the air */
export function create(root: TgpuRoot, time: TgpuUniform<d.F32>) {
  const weather = root.createBuffer(Weather).$usage('uniform', 'storage');
  const held = weather.as('uniform');
  const heaps = root.createTexture({ size: [HEAPS.texels, HEAPS.texels], format: 'rgba8unorm' }).$usage('storage', 'sampled');
  const heapsView = heaps.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const placed: [number, number] = [Number.NaN, Number.NaN];
  const baking = baker.create(root, heaps, {
    texel: (uv) => {
      'use gpu';
      const air = held.$.heaped + (uv - 0.5) * HEAPS.span;
      // Large-scale cover splits heaps from open sky
      const cover = perlin2d.sample(air / HEAPS.cover[0] + 3.3) * 0.45 + perlin2d.sample(air / HEAPS.cover[1] + 8.1) * 0.25;
      let at = air / HEAPS.billows;
      let billows = d.f32(0);
      let weight = 0.6;
      for (let octave = 0; octave < 5; octave++) {
        // Folded noise rounds the heap tops
        billows += (std.abs(perlin2d.sample(at)) * 2 - 0.55) * weight;
        at = at * 2.1 + 13.7;
        weight *= 0.5;
      }
      return d.vec4f(0.58 + cover + billows, 0, 0, 1);
    },
  });

  /** 0..1 thickness, fading to nothing past the bake */
  const sheetAt = (xz: d.v2f) => {
    'use gpu';
    const uv = (xz + DRIFT * time.$ - held.$.heaped) / HEAPS.span + 0.5;
    const heap = std.textureSampleLevel(heapsView.$, smooth.$, uv, 0).x;
    return std.smoothstep(0.42, 0.78, heap) * std.saturate(5 - std.length(uv - 0.5) * 10);
  };

  /** The sheet bends down away from the eye, so every ray meets it */
  const reachOf = (from: d.v3f, direction: d.v3f) => {
    'use gpu';
    const above = HIGH - from.y;
    const bend = std.dot(direction.xz, direction.xz) / (2 * BENDS);
    return (2 * above) / (direction.y + std.sqrt(direction.y * direction.y + 4 * bend * above));
  };

  /** `(light, cover)` before atmospheric haze */
  const seenAlong = (from: d.v3f, direction: d.v3f, reach: number) => {
    'use gpu';
    const at = from.xz + direction.xz * reach;
    const thick = sheetAt(at);
    if (thick <= 0) return d.vec4f();
    // Thicker cloud sunward shades this point, giving lit rims, dark bellies and bright thin edges
    const sun = shading.towardsSun();
    const shaded = std.saturate((sheetAt(at + std.normalize(sun.xz + 1e-4) * HEAPS.sunward) - thick) * 2.2 + thick * 0.6);
    const air = shading.settings();
    const forward = std.pow(std.max(std.dot(direction, sun), 0), 6);
    const high = std.mix(1, NOON_LIT, std.smoothstep(HIGH_SUN[0], HIGH_SUN[1], sun.y));
    const sunlit = held.$.sheetSun * (air.sunIntensity * high * (0.2 - 0.17 * shaded) * (1 + forward * 5 * (1 - thick)));
    const skylit = held.$.skyLight;
    // Bursts light the bellies from below
    const burst = blastLight(held.$.blast, d.vec3f(at.x, HIGH, at.y), d.vec3f(0, -1, 0)) * 0.12;
    return d.vec4f(sunlit + skylit * (1 - thick * 0.45) + burst, std.sqrt(thick) * std.exp(-reach / HEAPS.thins));
  };

  const shadowAt = (position: d.v3f) => {
    'use gpu';
    const sun = shading.towardsSun();
    const low = std.smoothstep(LOW_SUN[0], LOW_SUN[1], sun.y);
    if (low <= 0) return d.f32(1);
    return 1 - SHADE * sheetAt(position.xz + sun.xz * ((HIGH - position.y) / sun.y)) * low;
  };

  /** `(light, cover)` along a reflected ray, for the sea */
  const mirrored = (from: d.v3f, direction: d.v3f) => {
    'use gpu';
    if (direction.y < 0.01) return d.vec4f();
    const reach = reachOf(from, direction);
    const seen = seenAlong(from, direction, reach);
    return d.vec4f(seen.xyz, seen.w * std.exp(-reach / 40000));
  };

  const over = (uv: d.v2f, depth: number) => {
    'use gpu';
    if (depth !== cameras.farDepth()) return d.vec4f(0, 0, 0, 1);
    const view = cameras.current.$;
    const ray = cameras.rayOf(view, d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2));
    const reach = reachOf(ray.origin, ray.direction);
    // Distance where the bent sheet meets a level ray. The sheet fades out before it
    const horizon = std.sqrt((2 * BENDS * std.max(HIGH - ray.origin.y, 1)) / std.max(std.dot(ray.direction.xz, ray.direction.xz), 1e-4));
    const seen = seenAlong(ray.origin, ray.direction, reach);
    const far = reach / horizon;
    const covers = seen.w * (1 - std.smoothstep(0.65, 0.95, far));
    if (covers <= 0) return d.vec4f(0, 0, 0, 1);
    // The sky already holds the air in front, so only fade into the backdrop near the horizon
    const hazed = std.mix(seen.xyz, environment.backdrop(ray.direction), std.smoothstep(0.4, 0.9, far));
    return d.vec4f(hazed * covers, 1 - covers);
  };

  return {
    /** Patch through the setters below, never write whole */
    weather,
    setAtmosphere: (values: Atmosphere) => weather.patch(values),
    setBlast: (values: Blast) => weather.patch(values),
    setBanks: (values: Banks) => weather.patch(values),
    over,
    shadowAt,
    mirrored,

    record(frame: Frame, eye: readonly number[], seconds: number) {
      const x = eye[0]! + DRIFT.x * seconds;
      const z = eye[2]! + DRIFT.y * seconds;
      if (Math.hypot(x - placed[0]!, z - placed[1]!) < HEAPS.stray) return;
      const texel = HEAPS.span / HEAPS.texels;
      placed[0] = Math.round(x / texel) * texel;
      placed[1] = Math.round(z / texel) * texel;
      weather.patch({ heaped: placed });
      baking.record(frame.encoder);
    },

    initAsync: () => baking.initAsync(),

    destroy() {
      weather.destroy();
      heaps.destroy();
    },
  };
}
