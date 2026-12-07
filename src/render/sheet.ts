import { baker, cameras, environment, shading, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';

/** The high sheet's level, far over the peaks, and the radius that bends it down to meet the horizon. */
export const HIGH = 6500;
const BENDS = 400000;
/**
 * The sheet's heaps. Their lengths and drift are set as for a layer `K` times nearer, some 720
 * cells up, and scaled by `K`, so from the ground they span the angles low heaped cloud does and
 * cross the sky as fast. They are baked around a point of the drifting air on `HEAPS.texels` a
 * side, centred on whole texels so a new bake keeps the pattern where it was, and baked again
 * when the eye strays `HEAPS.stray` from that point. A cloud is shaded by how much thicker it
 * grows `HEAPS.sunward` towards the sun, and thins away by e every `HEAPS.thins`.
 */
const K = 9;
const DRIFT = d.vec2f(7, 3).mul(K);
const HEAPS = { texels: 1024, span: 24000 * K, stray: 3000 * K, sunward: 140 * K, billows: 3200 * K, cover: [9000 * K, 21000 * K], thins: 12000 * K } as const;
/** How much brighter a high sun, between the heights `HIGH_SUN`, lights the sheet, so its rims at noon stand beside sunlit snow as they do at a lower sun. */
const NOON_LIT = 1.12;
const HIGH_SUN = [0.35, 0.7] as const;
/** The sheet's shadow on what lies under it at its darkest, and where the sun is too low to cast it. */
const SHADE = 0.72;
const LOW_SUN = [0.08, 0.25] as const;

/**
 * Where the sheet's bake is centred in its drifting air, and the sky's state beside it: one
 * uniform, written by both, since the land's pipelines bind as many uniform buffers as WebGPU
 * guarantees. The CPU patches its fields one at a time and the sky's bake writes `skyLight`,
 * `heapSky` and `heapGround` on the GPU, so a whole-struct `write` from the CPU would zero them.
 */
export const Weather = d.struct({
  /** How far the night has come, from 0 by day to 1. */
  night: d.f32,
  /** How thick the low mist lies, from 0 to 1: most at dawn, least at noon. */
  mist: d.f32,
  /** Where the bake is centred in its drifting air. */
  heaped: d.vec2f,
  /** The sky's light on the sheet from under it and over it, the same along every ray: set where the sky is baked. */
  skyLight: d.vec3f,
  /** Upward-facing sky irradiance baked alongside the sky cubemap, read by the voxel GI compute solver. */
  skyUp: d.vec3f,
  /** The sky's light on the low banks from over them, the zenith's blue lent it, and the ground's from under them: set where the sky is baked. */
  heapSky: d.vec3f,
  heapGround: d.vec3f,
  /** The sun's colour on the low banks and on the sheet, which see it set after the land: the land's by day and at night. */
  heapSun: d.vec3f,
  sheetSun: d.vec3f,
  /** How strongly the light's shafts and shadows show in the air, 1 but where the sun hands over to the moon, from 0 there. */
  beams: d.f32,
  /** The frame's number, which seeds the air's jitter. */
  frame: d.u32,
  /** A big charge's burst: where its fireball stands, and how hard it lights all around, 0 while none shines. */
  blast: d.vec4f,
  /** Its shock front: the burst's place on the land, how far out the front has run, and how strongly it shows, 0 while none runs. */
  front: d.vec4f,
  /** The low banks' land shadow map: the sun it was baked for, and where it lies in a bank's own cells, its corner and size. */
  bankSun: d.vec4f,
  bankShadow: d.vec4f,
});

type Weathered = d.Infer<typeof Weather>;
/** The sky's state the day sets each frame. */
export type Atmosphere = Pick<Weathered, 'night' | 'mist' | 'heapSun' | 'sheetSun' | 'beams' | 'frame'>;
/** A big charge's burst and its shock front, each 0 in `w` while none shows. */
export type Blast = Pick<Weathered, 'blast' | 'front'>;
/** The low banks' land shadow map, which the banks set each frame. */
export type Banks = Pick<Weathered, 'bankSun' | 'bankShadow'>;

/** The burst's light: its colour, and how far off it has fallen to half. */
const FLASHED = d.vec3f(1, 0.9, 0.75);
const BLAST_REACH = 3000;

/**
 * The light a big charge's burst casts on a point facing `normal`, as a second sun low over the
 * land: no shadow, and fading only slowly with distance.
 */
export const blastLight = (blast: d.v4f, at: d.v3f, normal: d.v3f) => {
  'use gpu';
  if (blast.w <= 0) return d.vec3f();
  const off = blast.xyz - at;
  const far = std.length(off);
  const facing = std.saturate(std.dot(normal, off / std.max(far, 1)) * 0.9 + 0.1);
  return FLASHED * (blast.w * facing / (1 + (far / BLAST_REACH) * (far / BLAST_REACH)));
};

/**
 * The dust a shock front kicks up from the land as it passes a point, from 0 to 1: a thin bright
 * edge and a fainter haze behind it.
 */
export const frontAt = (front: d.v4f, at: d.v3f) => {
  'use gpu';
  if (front.w <= 0) return d.f32(0);
  const wide = 18 + front.z * 0.012;
  const off = (std.distance(at.xz, front.xy) - front.z) / wide;
  return front.w * (std.exp(-off * off) + 0.35 * std.exp(-((off + 3) * (off + 3)) / 4));
};

/**
 * Creates the high sheet: a field of cloud on one level far over the peaks that nobody reaches,
 * drifting with the air.
 */
export function create(root: TgpuRoot, time: TgpuUniform<d.F32>) {
  const weather = root.createBuffer(Weather).$usage('uniform', 'storage');
  const held = weather.as('uniform');
  const heaps = root.createTexture({ size: [HEAPS.texels, HEAPS.texels], format: 'rgba8unorm' }).$usage('storage', 'sampled');
  const heapsView = heaps.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const placed = [Number.NaN, Number.NaN];
  const baking = baker.create(root, heaps, {
    texel: (uv) => {
      'use gpu';
      const air = held.$.heaped + (uv - 0.5) * HEAPS.span;
      // Fields of heaped cloud and open sky between them, wider than any one heap
      const cover = perlin2d.sample(air / HEAPS.cover[0] + 3.3) * 0.45 + perlin2d.sample(air / HEAPS.cover[1] + 8.1) * 0.25;
      let at = air / HEAPS.billows;
      let billows = d.f32(0);
      let weight = d.f32(0.6);
      for (let octave = 0; octave < 5; octave++) {
        // Billows: folded noise rounds the heaps' tops
        billows += (std.abs(perlin2d.sample(at)) * 2 - 0.55) * weight;
        at = at * 2.1 + 13.7;
        weight *= 0.5;
      }
      return d.vec4f(0.58 + cover + billows, 0, 0, 1);
    },
  });

  /** How thick the sheet is over a place of the land, from 0 to 1: drifting heaps, with gaps of sky, gone past its bake. */
  const sheetAt = (xz: d.v2f) => {
    'use gpu';
    const uv = (xz + DRIFT * time.$ - held.$.heaped) / HEAPS.span + 0.5;
    const heap = std.textureSampleLevel(heapsView.$, smooth.$, uv, 0).x;
    return std.smoothstep(0.42, 0.78, heap) * std.saturate(5 - std.length(uv - 0.5) * 10);
  };

  /** How far a ray from a point meets the sheet, which bends down away from it, so it meets every ray. */
  const reachOf = (from: d.v3f, direction: d.v3f) => {
    'use gpu';
    const above = HIGH - from.y;
    const bend = std.dot(direction.xz, direction.xz) / (2 * BENDS);
    return (2 * above) / (direction.y + std.sqrt(direction.y * direction.y + 4 * bend * above));
  };

  /** The sheet as seen along a ray: its light and how much of the sky it hides, before the air in between. */
  const seenAlong = (from: d.v3f, direction: d.v3f, reach: number) => {
    'use gpu';
    const at = from.xz + direction.xz * reach;
    const thick = sheetAt(at);
    if (thick <= 0) return d.vec4f();
    // Thicker cloud between this point and the sun shades it: lit rims, dark bellies, and thin
    // edges towards the sun shine through
    const sun = shading.towardsSun();
    const shaded = std.saturate((sheetAt(at + std.normalize(sun.xz + 1e-4) * HEAPS.sunward) - thick) * 2.2 + thick * 0.6);
    const air = shading.settings();
    const forward = std.pow(std.max(std.dot(direction, sun), 0), 6);
    const high = std.mix(1, NOON_LIT, std.smoothstep(HIGH_SUN[0], HIGH_SUN[1], sun.y));
    const sunlit = held.$.sheetSun * (air.sunIntensity * high * (0.2 - 0.17 * shaded) * (1 + forward * 5 * (1 - thick)));
    const skylit = held.$.skyLight;
    // A burst lights the sheet's bellies from below
    const burst = blastLight(held.$.blast, d.vec3f(at.x, HIGH, at.y), d.vec3f(0, -1, 0)) * 0.12;
    return d.vec4f(sunlit + skylit * (1 - thick * 0.45) + burst, std.sqrt(thick) * std.exp(-reach / HEAPS.thins));
  };

  /** The share of the sun the sheet lets through to a point under it, along the sun, faded out as the sun gets low. */
  const shadowAt = (position: d.v3f) => {
    'use gpu';
    const sun = shading.towardsSun();
    const low = std.smoothstep(LOW_SUN[0], LOW_SUN[1], sun.y);
    if (low <= 0) return d.f32(1);
    return 1 - SHADE * sheetAt(position.xz + sun.xz * ((HIGH - position.y) / sun.y)) * low;
  };

  /** The sheet a reflected ray from a point meets, as light and cover, for the sea to mirror. */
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
    // The horizon's reach, where the bent level meets a level ray: the sheet fades out before it
    const horizon = std.sqrt((2 * BENDS * std.max(HIGH - ray.origin.y, 1)) / std.max(std.dot(ray.direction.xz, ray.direction.xz), 1e-4));
    const seen = seenAlong(ray.origin, ray.direction, reach);
    const far = reach / horizon;
    const covers = seen.w * (1 - std.smoothstep(0.65, 0.95, far));
    if (covers <= 0) return d.vec4f(0, 0, 0, 1);
    // It lies in the sky as the sky's own light does, through the air the sky already holds, and
    // far off it sinks into the sky's colour at the horizon
    const hazed = std.mix(seen.xyz, environment.backdrop(ray.direction), std.smoothstep(0.4, 0.9, far));
    return d.vec4f(hazed * covers, 1 - covers);
  };

  return {
    /** The shared uniform; the CPU sets its fields through the setters below, never whole. */
    weather,
    setAtmosphere: (values: Atmosphere) => weather.patch(values),
    setBlast: (values: Blast) => weather.patch(values),
    setBanks: (values: Banks) => weather.patch(values),
    over,
    shadowAt,
    mirrored,

    /** Bakes the sheet again when the eye, `seconds` into the drift, strays far from where it was baked. */
    record(frame: Frame, eye: readonly number[], seconds: number) {
      const x = eye[0]! + DRIFT.x * seconds;
      const z = eye[2]! + DRIFT.y * seconds;
      if (Math.hypot(x - placed[0]!, z - placed[1]!) < HEAPS.stray) return;
      const texel = HEAPS.span / HEAPS.texels;
      placed.splice(0, 2, Math.round(x / texel) * texel, Math.round(z / texel) * texel);
      weather.patch({ heaped: d.vec2f(placed[0]!, placed[1]!) });
      baking.record(frame.encoder);
    },

    initAsync: () => baking.initAsync(),

    destroy() {
      weather.destroy();
      heaps.destroy();
    },
  };
}
