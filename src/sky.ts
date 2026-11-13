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
export const DECK = 760;
const DRIFT = d.vec2f(7, 3);
/** The baked deck's side, in texels and in cells, and how far from its centre the eye may stray. */
const DECK_TEXELS = 1024;
const DECK_SPAN = 24000;
const DECK_STRAY = 3000;
/**
 * The air's haze: how thick it is at the sea, by colour, per cell, and the height over which it
 * thins by e. Far ranges sink into it layer by layer, bluer and paler with each.
 */
const HAZE = d.vec3f(0.5, 0.7, 1).mul(7e-4);
const THINS = 300;
/** The mist pooled over the lakes and low valleys at its thickest, per cell at the sea, and the height over which it thins by e. */
const MIST = 4e-3;
const POOLS = 14;
/** Mist is lighter than the clear air's haze: its droplets scatter more of the sky's light. */
const MIST_LIGHT = 1.3;
/**
 * The ground the sky's bake lights below the horizon, and how much of the sun on the land comes
 * back up off it onto what faces down or aside.
 */
const BAKED_GROUND = d.vec3f(0.1, 0.09, 0.08);
const BOUNCE = 0.6;
const Overhead = d.struct({
  /** The baked deck's centre in the drifting air. */
  centre: d.vec2f,
  /** How far the night has come, from 0 by day to 1. */
  night: d.f32,
  /** How thick the low mist lies, from 0 to 1: most at dawn, least at noon. */
  mist: d.f32,
});
/** The haze's colour away from the sun, towards a low one, and at night. */
const SAGE = d.vec3f(0.445, 0.527, 0.485);
const PEARL = d.vec3f(0.687, 0.546, 0.402);
const NIGHT_AIR = d.vec3f(0.007, 0.02, 0.036);
/** Where the farthest level's land is hidden whatever the haze, before its edge, by reach across. */
const EDGE = [12800, 15800] as const;

/** The hours `skip` goes through: dawn, noon, golden hour and night. */
export const HOURS = [5.8, 12, 17.6, 23.4] as const;

/** How thick the low mist lies at an hour: thickest at dawn, burnt off by late morning, back a little at dusk. */
const mistAt = (hour: number) => {
  const fromDawn = ((hour - 6.2 + 36) % 24) - 12;
  const dawn = Math.exp(-(fromDawn ** 2) / 4);
  const dusk = Math.exp(-((hour - 19.5) ** 2) / 8);
  return Math.max(0.12, dawn, dusk * 0.45);
};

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
  /** The warm light hot ground casts on a point near it, as a white matte surface takes it. */
  warmthAt: (point: d.v3f) => d.v3f,
) {
  const sky = environment.create(root, { size: 64, samples: 16 });

  /**
   * The cloud deck, baked around a point of the drifting air: noise is too dear for every pixel
   * that reads it, and the clouds only drift, so one bake serves until the eye nears its edge.
   */
  const heaps = root.createTexture({ size: [DECK_TEXELS, DECK_TEXELS], format: 'rgba8unorm' }).$usage('storage', 'sampled');
  const heapsView = heaps.createView(d.texture2d(d.f32));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  /** The deck's centre in the drifting air and how far the night has come, and the centre on the CPU. */
  const overhead = root.createUniform(Overhead);
  const placed = [Number.NaN, Number.NaN];
  const baking = baker.create(root, heaps, {
    texel: (uv) => {
      'use gpu';
      const air = overhead.$.centre + (uv - 0.5) * DECK_SPAN;
      // Fields of heaped cloud and open sky between them, wider than any one heap
      const cover = perlin2d.sample(air / 9000 + 3.3) * 0.45 + perlin2d.sample(air / 21000 + 8.1) * 0.25;
      let at = air / 3200;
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

  /** How thick the cloud deck is over a column, from 0 to 1: drifting heaps, with gaps of sky. */
  const deck = (xz: d.v2f) => {
    'use gpu';
    const uv = (xz + DRIFT * time.$ - overhead.$.centre) / DECK_SPAN + 0.5;
    const heap = std.textureSampleLevel(heapsView.$, smooth.$, uv, 0).x;
    return std.smoothstep(0.42, 0.78, heap) * std.saturate(5 - std.length(uv - 0.5) * 10);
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
    // Thicker cloud between this point and the sun shades it: lit rims, dark bellies, and thin
    // edges towards the sun shine through
    const sun = shading.towardsSun();
    const shaded = std.saturate((deck(at + std.normalize(sun.xz + 1e-4) * 140) - thick) * 2.2 + thick * 0.6);
    const air = shading.settings();
    const forward = std.pow(std.max(std.dot(direction, sun), 0), 6);
    const sunlit = air.sunColor * (air.sunIntensity * (0.2 - 0.17 * shaded) * (1 + forward * 5 * (1 - thick)));
    const skylit = environment.irradiance(d.vec3f(0, -1, 0)) * 0.5 + environment.irradiance(d.vec3f(0, 1, 0)) * 0.22;
    const fade = std.exp(-reach / 12000);
    return d.vec4f(sunlit + skylit * (1 - thick * 0.45), std.sqrt(thick) * fade);
  };

  /**
   * The haze at the horizon behind a direction, as bright as the sky there: cool sage away from
   * the sun, warm pearl towards it as it sinks, and the slate of the night air after dark.
   */
  const hazeAlong = (direction: d.v3f) => {
    'use gpu';
    const sky = environment.reflection(std.normalize(d.vec3f(direction.x, 0.04, direction.z)), 0.4);
    const sun = shading.towardsSun();
    const toward = std.saturate(std.dot(std.normalize(direction.xz + 1e-4), std.normalize(sun.xz + 1e-4)) * 0.5 + 0.5);
    const low = std.saturate(1 - sun.y * 2.5);
    let tint = std.mix(SAGE, PEARL, toward * toward * toward * low);
    tint = std.mix(tint, NIGHT_AIR, overhead.$.night);
    return std.mix(sky, (tint / tone.luminance(tint)) * tone.luminance(sky), 0.4);
  };

  /**
   * The air under the horizon in a direction: the sharp sky just over the horizon line, where the
   * sky hands over to it, darkening into the haze some degrees down, so the two meet at every hour.
   */
  const airUnder = (direction: d.v3f) => {
    'use gpu';
    const line = environment.backdrop(std.normalize(d.vec3f(direction.x, 0.02, direction.z)));
    return std.mix(hazeAlong(direction), line, std.smoothstep(-0.25, 0, direction.y));
  };

  /** The mean thickness, from 1 at the sea, between two heights of air that thins by e over `thins`. */
  const thicknessBetween = (from: number, to: number, thins: number) => {
    'use gpu';
    const low = std.exp(-(from - SEA) / thins);
    const high = std.exp(-(to - SEA) / thins);
    return std.select((thins * (low - high)) / (to - from), low, std.abs(to - from) < 0.5);
  };

  // Aerial perspective: the haze along the ray, thinning with height, dims the land and lays the
  // horizon's colour over it, so each range further off stands paler than the one before, and
  // mist lies low over the lakes and valleys. Near the farthest level's edge the land is gone
  // into the air under the horizon, from any height
  const air = (point: shading.Point) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const reach = std.distance(point.position, eye);
    const haze = HAZE * (reach * thicknessBetween(eye.y, point.position.y, d.f32(THINS)));
    const mist = MIST * overhead.$.mist * reach * thicknessBetween(eye.y, point.position.y, d.f32(POOLS));
    const edge = std.smoothstep(EDGE[0], EDGE[1], std.max(std.abs(point.position.x - eye.x), std.abs(point.position.z - eye.z)));
    const clear = std.exp(std.neg(haze + d.vec3f(mist)));
    const behind = hazeAlong(std.neg(point.view));
    const misted = behind * (mist * MIST_LIGHT);
    const share = (behind * haze + misted) / (haze + d.vec3f(mist + 1e-6));
    // At the edge the land gives way to the air under the horizon that lies beyond it
    return shading.Air({ added: std.mix(share * (1 - clear), airUnder(std.neg(point.view)), edge), through: clear * (1 - edge) });
  };

  // The sky's light, and the sun's off the land around: the bake lights its plain ground under
  // the horizon, so the land adds its own colour over that, a surface's own standing in for the
  // ground's. Sheltered air gets less of it, as it gets less of the sky. Lava warms what stands
  // near it
  const ambient = (material: shading.Material, point: shading.Point) => {
    'use gpu';
    const air = shading.settings();
    const sunlit = air.sunColor * (air.sunIntensity * std.max(shading.towardsSun().y, 0));
    const below = 0.5 - 0.5 * point.normal.y;
    const bounce = sunlit * (material.color - BAKED_GROUND) * (BOUNCE * below * material.occlusion);
    const warmth = warmthAt(point.position + point.normal * 0.5) * material.occlusion;
    return environment.ambient(material, point) + material.color * (bounce + warmth);
  };

  const light = lighting.create(root, {
    settings: {
      skyTop: [0.0035, 0.006, 0.016],
      skyBottom: [0.002, 0.003, 0.007],
      fogDensity: 0.0011,
      fogFalloff: 0.011,
    },
    shading: { ambient: tgpu.fn(ambient).pipe(sky.inject()), fog: tgpu.fn(air).pipe(sky.inject()), sunShadow: clouded },
    points: { table: lamps },
  });
  const daylight = sky.add(tgpu.fn(environment.daylight).pipe(light.inject()));

  const starAt = environment.stars({ cells: 120, chance: 0.3 });
  const behind = (direction: d.v3f) => {
    'use gpu';
    const star = starAt(direction);
    const tint = std.mix(d.vec3f(1, 0.8, 0.6), d.vec3f(0.65, 0.8, 1), star.seed.y);
    const stars = tint * (std.pow(star.seed.x, 5) * star.disc * overhead.$.night * 0.6);
    const clouds = cloudsAlong(direction);
    // Under the horizon the sky is the air the far land fades into
    const backdrop = std.select(environment.backdrop(direction), airUnder(direction), direction.y < 0.02);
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
        overhead.patch({ centre: d.vec2f(x, z) });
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
      overhead.patch({ night: this.night, mist: mistAt(hour) });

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
