import { baker, cameras, clock, environment, lighting, shading, tone, type Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { SEA } from './cells.ts';

/** Seconds a whole day takes. */
export const DAY = 720;
const LATITUDE = 0.75;
const DECLINATION = 0.25;
/** The sun's light above the air, and the full moon's. */
const SUN = 6;
const MOON = 0.045;
/** The sine of the sun's height under the horizon where the moon takes over as the light. */
const DUSK = -0.14;

/** The height of the cloud deck, and how far its clouds drift a second. */
const DECK = 760;
const DRIFT = d.vec2f(7, 3);
/** The baked deck's side, in texels and in cells, and how far from its centre the eye may stray. */
const DECK_TEXELS = 1024;
const DECK_SPAN = 24000;
const DECK_STRAY = 3000;
/**
 * The air's haze: how thick it is at the sea, by colour, per cell, and the height over which it
 * thins by e. Far ranges sink into it layer by layer, bluer and paler with each.
 */
const HAZE = d.vec3f(0.5, 0.7, 1).mul(5.5e-4);
const THINS = 300;
/** Where the farthest level's land is hidden whatever the haze, before its edge, by reach across. */
const EDGE = [6400, 7900] as const;

/** The hours `skip` goes through: dawn, noon, golden hour and night. */
export const HOURS = [5.8, 12, 17.6, 23.4] as const;

const sunAt = (hour: number) => environment.sunAt(hour, LATITUDE, DECLINATION);
const moonAt = (hour: number) => environment.sunAt((hour + 12) % 24, LATITUDE, -DECLINATION);

/** The direction towards the light at an hour: the sun, or the moon once the sun is well down. */
export const towards = (hour: number) => (sunAt(hour).y > DUSK ? sunAt(hour) : moonAt(hour));

/**
 * Creates the day: a sun that crosses the sky and a moon after it, the lighting they drive, shaded
 * by `sunlit` and the clouds, and the sky they light, baked as the light's surroundings while it
 * moves.
 */
export function create(
  root: TgpuRoot,
  lamps: lighting.LightTable,
  time: TgpuUniform<d.F32>,
  sunlit: shading.SunShadowHook,
) {
  const sky = environment.create(root, { size: 64, samples: 16 });
  /** How far the night has come, from 0 by day to 1. */
  const night = root.createUniform(d.f32);

  /**
   * The cloud deck, baked around a point of the drifting air: noise is too dear for every pixel
   * that reads it, and the clouds only drift, so one bake serves until the eye nears its edge.
   */
  const heaps = root.createTexture({ size: [DECK_TEXELS, DECK_TEXELS], format: 'rgba8unorm' }).$usage('storage', 'sampled');
  const heapsView = heaps.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  /** The deck's centre in the drifting air, and the same on the CPU. */
  const centre = root.createUniform(d.vec2f);
  const placed = [Number.NaN, Number.NaN];
  const baking = baker.create(root, heaps, {
    texel: (uv) => {
      'use gpu';
      const air = centre.$ + (uv - 0.5) * DECK_SPAN;
      let at = air / 2600;
      let sum = perlin2d.sample(air / 12000 + 3.3) * 0.2 + 0.5;
      let weight = d.f32(0.55);
      for (let octave = 0; octave < 5; octave++) {
        // Billows: folded noise rounds the heaps' tops
        sum += (std.abs(perlin2d.sample(at)) * 2 - 0.55) * weight;
        at = at * 2.1 + 13.7;
        weight *= 0.48;
      }
      return d.vec4f(sum, 0, 0, 1);
    },
  });

  /** How thick the cloud deck is over a column, from 0 to 1: drifting heaps, with gaps of sky. */
  const deck = (xz: d.v2f) => {
    'use gpu';
    const uv = (xz + DRIFT * time.$ - centre.$) / DECK_SPAN + 0.5;
    const heap = std.textureSampleLevel(heapsView.$, smooth.$, uv, 0).x;
    return std.smoothstep(0.4, 0.62, heap) * std.saturate(5 - std.length(uv - 0.5) * 10);
  };

  /** The sun's share at a point, under the clouds' shadows as they drift over the land. */
  const clouded = (point: shading.Point) => {
    'use gpu';
    const sun = shading.towardsSun();
    const rise = (DECK - point.position.y) / std.max(sun.y, 0.06);
    return sunlit(point) * (1 - deck(point.position.xz + sun.xz * rise) * 0.72);
  };

  /** The clouds along a ray from the eye: their light, and how much of the sky they hide. */
  const cloudsAlong = (direction: d.v3f) => {
    'use gpu';
    if (direction.y < 0.012) return d.vec4f();
    const from = cameras.current.$.position;
    const reach = (DECK - from.y) / direction.y;
    const at = from.xz + direction.xz * reach;
    const thick = deck(at);
    if (thick <= 0) return d.vec4f();
    // Thicker cloud between this point and the sun shades it: lit rims, dark bellies
    const sun = shading.towardsSun();
    const shaded = std.saturate((deck(at + std.normalize(sun.xz + 1e-4) * 140) - thick) * 2.2 + thick * 0.45);
    const air = shading.settings();
    const forward = std.pow(std.max(std.dot(direction, sun), 0), 6);
    const sunlit = air.sunColor * (air.sunIntensity * (0.16 - 0.13 * shaded) * (1 + forward * 3));
    const skylit = environment.irradiance(d.vec3f(0, -1, 0)) * 0.5 + environment.irradiance(d.vec3f(0, 1, 0)) * 0.22;
    const fade = std.exp(-reach / 7000);
    return d.vec4f(sunlit + skylit * (1 - thick * 0.35), thick * fade);
  };

  /**
   * The haze at the horizon behind a direction: the sky's own colour there, greyed towards blue so
   * a low sun does not dye the far land.
   */
  const hazeAlong = (direction: d.v3f) => {
    'use gpu';
    const sky = environment.reflection(std.normalize(d.vec3f(direction.x, 0.04, direction.z)), 0.4);
    return std.mix(sky, d.vec3f(0.8, 0.92, 1.1) * tone.luminance(sky), 0.4);
  };

  // Aerial perspective: the haze along the ray, thinning with height, dims the land and lays the
  // horizon's colour over it, so each range further off stands paler than the one before. Near
  // the farthest level's edge the land is gone into it, from any height
  const air = (point: shading.Point) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const reach = std.distance(point.position, eye);
    const low = std.exp(-(eye.y - SEA) / THINS);
    const high = std.exp(-(point.position.y - SEA) / THINS);
    const rise = point.position.y - eye.y;
    const thickness = std.select((THINS * (low - high)) / rise, low, std.abs(rise) < 0.5);
    const edge = std.smoothstep(EDGE[0], EDGE[1], std.max(std.abs(point.position.x - eye.x), std.abs(point.position.z - eye.z)));
    const through = std.exp(HAZE * (-reach * thickness)) * (1 - edge);
    return shading.Air({ added: hazeAlong(std.neg(point.view)) * (1 - through), through });
  };

  const light = lighting.create(root, {
    settings: {
      skyTop: [0.0035, 0.006, 0.016],
      skyBottom: [0.002, 0.003, 0.007],
      fogDensity: 0.0011,
      fogFalloff: 0.011,
    },
    shading: { ambient: sky.ambient, fog: tgpu.fn(air).pipe(sky.inject()), sunShadow: clouded },
    points: { table: lamps },
  });
  const daylight = sky.add(tgpu.fn(environment.daylight).pipe(light.inject()));

  const starAt = environment.stars({ cells: 120, chance: 0.3 });
  const behind = (direction: d.v3f) => {
    'use gpu';
    const star = starAt(direction);
    const tint = std.mix(d.vec3f(1, 0.8, 0.6), d.vec3f(0.65, 0.8, 1), star.seed.y);
    const stars = tint * (std.pow(star.seed.x, 5) * star.disc * night.$ * 0.6);
    const clouds = cloudsAlong(direction);
    // Under the horizon the sky is the haze the far land fades into
    const backdrop = std.mix(environment.backdrop(direction), hazeAlong(direction), std.smoothstep(0.1, -0.03, direction.y));
    const clear = backdrop + environment.sunDisc(direction, 30) + stars;
    return std.mix(clear, clouds.xyz, clouds.w);
  };

  let hour: number = HOURS[2];
  let baked = Number.NaN;
  const rebake = clock.cadence({ hz: 5 });

  return {
    light,
    sky,
    cloudsAlong,
    /** How far the night has come, from 0 by day to 1. */
    get night() {
      return std.saturate((-0.03 - sunAt(hour).y) * 8);
    },
    /** The sky with its sun or moon and its stars, for the pixels nothing else covers. */
    background: environment.background(tgpu.fn(behind).pipe(sky.inject()).pipe(light.inject()), {
      label: 'sky',
    }),

    get hour() {
      return hour;
    },
    /** Whether the sun is down, when the Cinderknolls wake and the fireflies come out. */
    get dark() {
      return sunAt(hour).y < -0.02;
    },
    set hour(value: number) {
      hour = ((value % 24) + 24) % 24;
      baked = Number.NaN;
    },

    /** Jumps to the next of dawn, noon, golden hour and night. */
    skip() {
      this.hour = HOURS.find((next) => next > hour + 0.01) ?? HOURS[0];
    },

    /** Moves the day on by the frame's time, and bakes the sky again when its light has moved. */
    update(frame: Frame, eye: readonly number[]) {
      // The deck bakes again once the eye, in the drifting air, strays far from its centre
      const x = eye[0]! + DRIFT.x * frame.time;
      const z = eye[2]! + DRIFT.y * frame.time;
      if (!(Math.hypot(x - placed[0]!, z - placed[1]!) < DECK_STRAY)) {
        placed.splice(0, 2, x, z);
        centre.write(d.vec2f(x, z));
        baking.record(frame.encoder);
      }

      hour = (hour + (frame.dt * 24) / DAY) % 24;
      const sun = sunAt(hour);
      const moon = moonAt(hour);
      if (sun.y > DUSK) {
        light.settings.patch({
          sunDirection: sun,
          sunColor: environment.sunColor(sun),
          sunIntensity: SUN,
        });
      } else {
        const risen = std.saturate((DUSK - sun.y) * 12) * std.saturate(moon.y * 10);
        light.settings.patch({
          sunDirection: moon,
          sunColor: [0.5, 0.68, 1],
          sunIntensity: MOON * risen,
        });
      }
      night.write(this.night);

      const due = rebake.due(frame.dt);
      if (hour !== baked && (due || Number.isNaN(baked))) {
        sky.bake(frame, daylight);
        baked = hour;
      }
    },

    initAsync: () => Promise.all([sky.initAsync(), light.initAsync(), baking.initAsync()]),

    destroy() {
      light.destroy();
      sky.destroy();
      heaps.destroy();
    },
  };
}

export type Sky = ReturnType<typeof create>;
