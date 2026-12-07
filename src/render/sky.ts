import { cameras, clock, environment, history, lighting, shading, tone, type Frame, type Injectable } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type StorageFlag, type TgpuBuffer, type TgpuRoot, type UniformFlag } from 'typegpu';
import { PHONE } from '../app/reach.ts';
import { Kind, SEA } from '../world/cells.ts';
import { BASE_Y, groundUnderCloud, skyOverCloud } from './clouds.ts';
import { COLORS, SNOW } from '../world/land.ts';
import { blastLight, frontAt, HIGH, type Atmosphere, type Weather } from './sheet.ts';
import { bounceShare, surfaceSun } from './surface.ts';

/** Seconds per in-game day */
export const DAY = 720;
const LATITUDE = 0.75;
const DECLINATION = 0.25;
type Rgb = [number, number, number];

/** Sun intensity above the atmosphere, and the full moon's */
const SUN = 6;
/** Dust colour raised by a shock front */
const DUSTED = d.vec3f(0.62, 0.55, 0.45);
const MOON = 0.08;
const MOON_COLOR: Rgb = [0.5, 0.68, 1];
/** Deep-blue night fill, weighted by sky visibility and upward facing, so land edges stay just readable */
const NIGHT_FILL = d.vec3f(0.01, 0.021, 0.06);
/** Moon disc size relative to the sun's at full night */
const MOON_DISC = 2.5;
/** Hours between exact sunlight colour samples, and the sun height below which every frame samples its own */
const TINT = 1 / 60;
const SHARP = 0.02;
/**
 * Sun height where land sunlight finishes fading from `SHARP`, so sunset takes seconds rather than
 * one frame. Below `GRAZING` the colour is held while it fades
 */
const SUNDOWN = -0.02;
const GRAZING = -0.005;
/**
 * Sunset height for a cloud layer `cells` up, later than the land's by the extra horizon dip
 * relative to the kit's 0.1 km eye, at one metre per cell
 */
const setFor = (cells: number) => SUNDOWN - (Math.sqrt((2 * cells) / 6.36e6) - Math.sqrt(0.2 / 6360));
const HEAPS_SET = setFor(BASE_Y);
const SHEET_SET = setFor(HIGH);
/**
 * Sun height below the horizon where the moon takes over, and the band above it where the sun
 * fades out first so the afterglow and air shadows hand over gradually
 */
const DUSK = -0.14;
const AFTERGLOW = 0.04;

/** Haze density per cell at sea level by colour, and its e-folding height */
const HAZE = d.vec3f(0.5, 0.7, 1).mul(7e-4);
const THINS = 300;
/** Peak low mist density per cell at sea level, and its e-folding height */
const MIST = 4e-3;
const POOLS = 14;
/** Mist droplets scatter more sky light than clear haze */
const MIST_LIGHT = 1.3;
/** Minimum mist contribution worth drawing */
const MIST_SEEN = 0.004;
/** Above this height, mist along any ray out to 30,000 cells stays under a quarter of `MIST_SEEN`, so rays can skip it */
const MIST_TOP = 170;
/** Ground colour baked below the horizon, snowfield colour, and the sun share bounced onto downward and side faces */
const BAKED_GROUND = d.vec3f(0.1, 0.09, 0.08);
const SNOWFIELD = COLORS[Kind.snow]!;
const BOUNCE = 0.6;
/** Haze tint away from the sun, towards a low sun, and at night */
const SAGE = d.vec3f(0.445, 0.527, 0.485);
const PEARL = d.vec3f(0.687, 0.546, 0.402);
const NIGHT_AIR = d.vec3f(0.007, 0.02, 0.036);
/**
 * Distance band that hides the farthest level regardless of haze, before its map can end however
 * far its centre lags: 256 × 128 / 2 - 0.75 × 2048 = 14,848 cells
 */
const EDGE = [11800, 14800] as const;
/**
 * Froxel volume over the view. Slice far ends grow geometrically from `SLICES[0]` to `SLICES[1]`
 * (about 6% each on desktop) so near shafts under trees get their own slices. Beyond the last
 * slice haze continues analytically, and before the first it scales by distance. Per-frame slice
 * jitter and per-pixel read jitter turn slice steps into grain. Phones use a coarser volume whose
 * columns stay multiples of the 8×8 workgroup
 */
const FROXELS = PHONE ? ([112, 64, 80] as const) : ([160, 90, 152] as const);
const SLICES = [2, 16000] as const;
const RATIO = Math.log(SLICES[1] / SLICES[0]);
/** Ratio between consecutive slice far ends */
const SLICE_STEP = Math.exp(RATIO / (FROXELS[2] - 1));
/**
 * Froxel history weight. Froxels span tens of pixels, too wide for TAA's clamp to filter, so the
 * volume averages its own jitter. Moving `FRESH` cells or more in a frame discards history
 */
const KEPT = 0.9;
const FRESH = 4;
/** Golden-ratio step for an even per-frame spread of the froxel sample position */
const GOLDEN_STEP = 0.618034;
/**
 * Canopy haze from the shelter field's foliage channel and cave dust from its enclosure channel,
 * so sun shafts read without hazing open daytime air
 */
const WOODS = 0.012;
const WOOD_SKY = 0.5;
const CAVE_AIR = 0.011;
/** Sky share of haze light in shadow. Forward scatter towards the sun is `GLOW`, with `NARROW` as its exponent */
const SHADED = 0.4;
const GLOW = 0.12;
const NARROW = 8;
/** Share of the volume's sun glow shown over the open sky */
const SKY_GLOW = 0.6;

const fillLayout = tgpu.bindGroupLayout({
  gathering: { storageTexture: d.textureStorage3d('rgba16float', 'write-only') },
  last: { texture: d.texture3d(d.f32) },
});

/** Stops for `skip`: dawn, noon, golden hour and night */
export const HOURS = [5.8, 12, 17.6, 23.4] as const;
const TIMES = ['Dawn', 'Noon', 'Evening', 'Night'] as const;

/** Clear by day, thicker through dusk, night and dawn */
const mistAt = (hour: number) => {
  const fromDawn = ((hour - 6.2 + 36) % 24) - 12;
  const dawn = Math.exp(-(fromDawn ** 2) / 4);
  const dusk = Math.exp(-((hour - 19.8) ** 2) / 9);
  const fromMidnight = ((hour + 12) % 24) - 12;
  const night = Math.exp(-(fromMidnight ** 2) / 14) * 0.72;
  return Math.max(0.12, dawn, dusk * 0.5, night);
};

const sunAt = (hour: number) => environment.sunAt(hour, LATITUDE, DECLINATION);
export const sunHeightAt = (hour: number) => sunAt(hour).y;
const moonAt = (hour: number) => environment.sunAt((hour + 12) % 24, LATITUDE, -DECLINATION);

/** 0 by day, 1 at full night */
const nightOf = (sun: d.v3f) => std.saturate((-0.03 - sun.y) * 8);

/** The sun, or the moon once the sun is well down */
export function towards(hour: number) {
  const sun = sunAt(hour);
  return sun.y > DUSK ? sun : moonAt(hour);
}

/** Day cycle: sun and moon, the lighting they drive, the baked sky and the froxel air */
export function create(
  root: TgpuRoot,
  lamps: lighting.PointLights,
  eye: Injectable,
  weather: TgpuBuffer<typeof Weather> & UniformFlag & StorageFlag,
  shade: {
    /** Sun share after terrain shadowing */
    readonly sunlit: shading.SunShadowHook;
    /** Cheaper `sunlit` for points in the air */
    readonly sunAt: (position: d.v3f) => number;
    /** Sun share through the clouds overhead */
    readonly cloudAt: (position: d.v3f) => number;
    /** `cloudAt` for froxels. Defaults to `cloudAt` */
    readonly airCloudAt?: (position: d.v3f) => number;
    /** Sky visibility near the eye, 1 further out */
    readonly skyAt: (position: d.v3f) => number;
    /** Shelter info `(open, canopy, bounce, enclosed)` in the air */
    readonly airInfoAt?: (position: d.v3f) => d.v4f;
  },
) {
  const { sunlit, sunAt: reaches, cloudAt, skyAt } = shade;
  const airInfoAt =
    shade.airInfoAt ??
    ((position: d.v3f) => {
      'use gpu';
      const open = skyAt(position);
      return d.vec4f(open, 1 - std.smoothstep(0.3, 0.75, open), 0, 0);
    });
  const airCloudAt = shade.airCloudAt ?? cloudAt;
  const sky = environment.create(root, { size: 64, samples: 16 });
  const held = weather.as('uniform');

  /** Forward sun scatter towards the eye, on top of the haze light */
  const scatterOf = (direction: d.v3f) => {
    'use gpu';
    return GLOW * std.pow(std.saturate(std.dot(direction, shading.towardsSun())), NARROW);
  };

  const glowOf = (scattered: number) => {
    'use gpu';
    const settings = shading.settings();
    return settings.sunColor * (settings.sunIntensity * scattered);
  };

  /** Also stores the share in `surfaceSun` for near mist and GI */
  const clouded = (point: shading.Point) => {
    'use gpu';
    const share = sunlit(point) * cloudAt(point.position);
    surfaceSun.$ = share;
    return share;
  };

  /** Horizon haze matched to the sky's brightness: sage away from the sun, pearl towards a low sun, slate at night */
  const hazeAlong = (direction: d.v3f) => {
    'use gpu';
    const sky = environment.reflection(std.normalize(d.vec3f(direction.x, 0.04, direction.z)), 0.4);
    const sun = shading.towardsSun();
    const toward = std.saturate(std.dot(std.normalize(direction.xz + 1e-4), std.normalize(sun.xz + 1e-4)) * 0.5 + 0.5);
    const low = std.saturate(1 - sun.y * 2.5);
    let tint = std.mix(SAGE, PEARL, toward * toward * toward * low);
    tint = std.mix(tint, NIGHT_AIR, held.$.night);
    return std.mix(sky, (tint / tone.luminance(tint)) * tone.luminance(sky), 0.4);
  };

  /** Below the horizon, fade from the horizon-line sky into haze so the two meet at every hour */
  const airUnder = (direction: d.v3f) => {
    'use gpu';
    const line = environment.backdrop(std.normalize(d.vec3f(direction.x, 0.02, direction.z)));
    return std.mix(hazeAlong(direction), line, std.smoothstep(-0.25, 0, direction.y));
  };

  /** Mean relative density of exponential air between two heights. Uses a series where they nearly meet */
  const thicknessBetween = (from: number, to: number, thins: number) => {
    'use gpu';
    // Air below sea level is no denser than at the sea, since water takes over there
    const low = std.exp(-(std.max(from, SEA) - SEA) / thins);
    const high = std.exp(-(std.max(to, SEA) - SEA) / thins);
    const x = (std.max(to, SEA) - std.max(from, SEA)) / thins;
    return std.select((low - high) / x, low * (1 - x / 2 + (x * x) / 6), std.abs(x) < 1e-3);
  };

  // Ping-pong froxel volumes hold in-scattered light per slice plus sun glow. Each frame fills one from the other
  const volumeOf = () => root.createTexture({ size: [...FROXELS], dimension: '3d', format: 'rgba16float' }).$usage('storage', 'sampled');
  const volumes = [volumeOf(), volumeOf()] as const;
  const even = volumes[0].createView(d.texture3d(d.f32));
  const odd = volumes[1].createView(d.texture3d(d.f32));
  const fills = [
    root.createBindGroup(fillLayout, { gathering: volumes[0], last: volumes[1] }),
    root.createBindGroup(fillLayout, { gathering: volumes[1], last: volumes[0] }),
  ] as const;
  let filled: 0 | 1 = 0;
  const clamped = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** Samples the volume this frame filled, in 0..1 coordinates */
  const airAt = (at: d.v3f) => {
    'use gpu';
    if ((held.$.frame & 1) === 0) return std.textureSampleLevel(even.$, clamped.$, at, 0);
    return std.textureSampleLevel(odd.$, clamped.$, at, 0);
  };

  /** Per-cell density: haze by colour in `xyz`, mist in `w` */
  const thickness = (height: number) => {
    'use gpu';
    const haze = HAZE * std.exp(-(std.max(height, SEA) - SEA) / THINS);
    const mist = MIST * held.$.mist * std.exp(-(std.max(height, SEA) - SEA) / POOLS);
    return d.vec4f(haze, mist);
  };

  const tintOf = (behind: d.v3f, depth: d.v4f) => {
    'use gpu';
    return behind * ((depth.xyz + depth.w * MIST_LIGHT) / (depth.xyz + (depth.w + 1e-12)));
  };

  const opticalDepth = (depth: d.v4f) => {
    'use gpu';
    return depth.xyz + depth.w;
  };

  /** 0..1 screen position from the top-left corner of a clip-space point */
  const screenFrom = (clip: d.v4f) => {
    'use gpu';
    return (clip.xy / clip.w) * d.vec2f(0.5, -0.5) + 0.5;
  };
  const screenOf = (position: d.v3f) => {
    'use gpu';
    return screenFrom(cameras.current.$.viewProjection * d.vec4f(position, 1));
  };

  /** Haze and mist optical depth along a ray rising `rise` per cell */
  const depthAlong = (height: number, rise: number, distance: number) => {
    'use gpu';
    const to = height + rise * distance;
    const haze = HAZE * (distance * thicknessBetween(height, to, d.f32(THINS)));
    return d.vec4f(haze, MIST * held.$.mist * distance * thicknessBetween(height, to, d.f32(POOLS)));
  };

  const hazeBeyond = (direction: d.v3f, distance: number) => {
    'use gpu';
    const start = d.f32(SLICES[1]);
    const height = cameras.current.$.position.y;
    // Compute transmittance to `start` directly, since a ratio of far transmittances becomes 0/0
    const reached = std.exp(std.neg(opticalDepth(depthAlong(height, direction.y, start))));
    const depth = depthAlong(height + direction.y * start, direction.y, distance - start);
    return reached * tintOf(hazeAlong(direction), depth) * (1 - std.exp(std.neg(opticalDepth(depth))));
  };

  /**
   * In-scattering comes from the froxels, then analytically past the last slice. Transmittance is
   * integrated exactly over the haze and mist height profiles
   */
  const airAlong = (uv: d.v2f, length: number, direction: d.v3f) => {
    'use gpu';
    const distance = std.max(length, 0);
    const view = cameras.current.$;
    const height = view.position.y;
    const to = height + direction.y * distance;
    let depth = d.vec4f(HAZE * (distance * thicknessBetween(height, to, d.f32(THINS))), 0);
    // Rays that stay above the mist skip it
    if (std.min(height, to) < SEA + MIST_TOP) depth.w = MIST * held.$.mist * distance * thicknessBetween(height, to, d.f32(POOLS));
    const through = std.exp(std.neg(opticalDepth(depth)));
    // Jitter the read by up to half a slice per pixel and frame. The last slice holds the glow, so
    // woods transmittance stops one slice short
    randf.seed3(d.vec3f(uv, held.$.frame % 4096));
    const index = (std.log(std.max(distance, SLICES[0]) / SLICES[0]) / RATIO) * (FROXELS[2] - 1) + randf.sample() - 0.5;
    const sampled = airAt(d.vec3f(uv, (std.clamp(index, 0, FROXELS[2] - 1) + 0.5) / FROXELS[2]));
    const near = std.min(distance / SLICES[0], 1);
    let added = sampled.xyz * near;
    const passed = through * std.mix(1, std.select(sampled.w, 1, index > FROXELS[2] - 2), near);
    // Mist hugs the ground in a layer too thin for the slices, so add it here from the exact mist
    // depth, lit by the sun at the ray's end. Faint mist is skipped and fades in just above that
    const misted = 1 - std.exp(-depth.w);
    if (misted > MIST_SEEN) {
      const mid = airInfoAt(view.position + direction * (distance * 0.5));
      const openMist = 1 - mid.w * (1 - mid.x);
      if (openMist > 0.01) {
        let lit = surfaceSun.$;
        if (lit < 0) {
          const end = view.position + direction * distance;
          lit = reaches(end) * cloudAt(end);
        }
        lit *= held.$.beams;
        added +=
          std.exp(std.neg(depth.xyz)) *
          (hazeAlong(direction) * (MIST_LIGHT * (SHADED + (1 - SHADED) * lit)) + glowOf(scatterOf(direction)) * lit) *
          (misted * std.saturate(misted / MIST_SEEN - 1) * openMist);
      }
    }
    if (distance > SLICES[1]) added += hazeBeyond(direction, distance);
    return shading.Air({ added, through: passed });
  };

  /** Sun glow stored in the last slice, as a share of sunlight */
  const glowAlong = (direction: d.v3f) => {
    'use gpu';
    const uv = screenOf(cameras.current.$.position + direction * 1000);
    return airAt(d.vec3f(uv, (FROXELS[2] - 0.5) / FROXELS[2])).w;
  };

  // Near the farthest level's edge, blend into the below-horizon air
  const air = (point: shading.Point) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const edge = std.smoothstep(EDGE[0], EDGE[1], std.max(std.abs(point.position.x - eye.x), std.abs(point.position.z - eye.z)));
    // Outside the edge band only one of the two airs is needed
    if (edge >= 1) return shading.Air({ added: airUnder(std.neg(point.view)), through: d.vec3f() });
    const off = point.position - eye;
    const distance = std.length(off);
    const along = airAlong(screenOf(point.position), distance, off / std.max(distance, 1e-6));
    if (edge <= 0) return shading.Air(along);
    return shading.Air({ added: std.mix(along.added, airUnder(std.neg(point.view)), edge), through: along.through * (1 - edge) });
  };

  // The sky bake lights a plain ground below the horizon, so add the difference from the surface's
  // own colour, or snow above the snow line. Multi-bounce GI fades this analytic bounce out
  const ambient = (material: shading.Material, point: shading.Point) => {
    'use gpu';
    const air = shading.settings();
    const sunlit = air.sunColor * (air.sunIntensity * std.max(shading.towardsSun().y, 0));
    const below = 0.5 - 0.5 * point.normal.y;
    const snowfield = std.smoothstep(SNOW.line - 80, SNOW.line + 40, point.position.y);
    const ground = std.mix(material.color, SNOWFIELD, snowfield);
    const bounce = sunlit * (ground - BAKED_GROUND) * (std.mix(BOUNCE, 1, snowfield) * below * material.occlusion * (1 - bounceShare.$));
    const burst = blastLight(held.$.blast, point.position, point.normal);
    const dust = DUSTED * (frontAt(held.$.front, point.position) * (std.max(shading.towardsSun().y, 0) * air.sunIntensity * 0.6 + 0.1));
    const moonlit = NIGHT_FILL * (held.$.night * material.occlusion * (0.35 + 0.65 * std.max(point.normal.y, 0)));
    return environment.ambient(material, point) + material.color * (bounce + burst + moonlit) + dust;
  };

  const light = lighting.create(root, {
    settings: {
      skyTop: [0.0035, 0.006, 0.016],
      skyBottom: [0.002, 0.003, 0.007],
    },
    shading: { ambient: tgpu.fn(ambient).pipe(sky.inject()), fog: tgpu.fn(air).pipe(sky.inject()), sunShadow: clouded },
    points: { table: lamps },
  });
  const daylight = sky.add(tgpu.fn(environment.daylight).pipe(light.inject()));
  // Sky light on the sheet and banks is direction-independent, so compute it once per sky bake
  const written = weather.as('mutable');
  const lightSheet = root.pipe(sky.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const ground = groundUnderCloud();
      const skyUp = environment.irradiance(d.vec3f(0, 1, 0));
      written.$.skyLight = ground * 0.5 + skyUp * 0.22;
      written.$.skyUp = d.vec3f(skyUp);
      written.$.heapSky = skyOverCloud();
      written.$.heapGround = d.vec3f(ground);
    }),
  });

  /** Last frame's clip position, clip direction and eye, for reprojecting froxel history */
  const clipBefore = history.previously((point: d.v3f) => {
    'use gpu';
    return cameras.current.$.viewProjection * d.vec4f(point, 1);
  });
  const clipAlongBefore = history.previously((direction: d.v3f) => {
    'use gpu';
    return cameras.current.$.viewProjection * d.vec4f(direction, 0);
  });
  const eyeBefore = history.previously(() => {
    'use gpu';
    return d.vec3f(cameras.current.$.position);
  });

  /**
   * Marches each froxel column outwards, lighting each slice at a jittered point with sky haze plus
   * sun where land and clouds allow, then blends with reprojected history unless the eye moved too far
   */
  const fillAir = root
    .pipe(eye.inject())
    .pipe(sky.inject())
    .pipe(light.inject())
    .createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
        'use gpu';
        if (id.y >= FROXELS[1]) return;
        const uv = (d.vec2f(id.xy) + 0.5) / d.vec2f(FROXELS[0], FROXELS[1]);
        const ray = cameras.rayOf(cameras.current.$, d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2));
        const behind = hazeAlong(ray.direction);
        const forward = scatterOf(ray.direction);
        const glowing = glowOf(forward);
        let added = d.vec3f();
        let through = d.vec3f(1);
        let hazed = d.vec3f(1);
        let glow = d.f32(0);
        let from = d.f32(0);
        let wooded = d.f32(1);
        const before = eyeBefore();
        const moved = std.distance(ray.origin, before);
        const fresh = std.max(std.mix(1 - KEPT, 1, std.saturate(moved / FRESH)), whole.$);
        // A stationary eye keeps slice distances, even while turning
        const stayed = moved <= 1e-4;
        const step = std.fract(d.f32(held.$.frame % 4096) * GOLDEN_STEP);
        randf.seed2(d.vec2f(id.xy));
        const clipFrom = clipBefore(ray.origin);
        const clipAlong = clipAlongBefore(ray.direction);
        let to = d.f32(SLICES[0]);
        const lightCount = lamps.gpu.span();
        for (let slice = 0; slice < FROXELS[2]; slice++) {
          const span = to - from;
          const point = ray.origin + ray.direction * std.mix(from, to, std.fract(randf.sample() + step));
          const thick = thickness(point.y);
          const seen = reaches(point) * airCloudAt(point) * held.$.beams;
          const hazy = std.exp(std.neg(thick.xyz) * span);
          let veiled = d.f32(1);
          let enclosed = d.f32(0);

          // Past 67 cells (`38 * sqrt(3) ≈ 65.8`) `fieldIn` is 0, so shelter is always `(1, 0, 0, 0)`
          if (from < 67) {
            const info = airInfoAt(point);
            const open = info.x;
            enclosed = info.w;
            const skyShade = SHADED * std.mix(1, open, enclosed);
            const lightIn = behind * (skyShade + (1 - SHADED) * seen) + glowing * seen;
            const woods = WOODS * std.smoothstep(0.25, 0.75, info.y);
            const caveAir = CAVE_AIR * std.smoothstep(0.3, 0.85, enclosed);
            veiled = std.exp(-(woods + caveAir) * span);
            const woodLight = behind * (SHADED * WOOD_SKY * open) + (behind * (1 - SHADED) + glowing) * seen;
            const caveLight = behind * (0.03 * open) + (behind * 0.45 + glowing * 1.25) * seen;
            const localAir = std.mix(woodLight, caveLight, enclosed);
            added += hazed * (lightIn * (1 - hazy) + localAir * (1 - veiled));
          } else {
            const lightIn = behind * (SHADED + (1 - SHADED) * seen) + glowing * seen;
            added += hazed * (lightIn * (1 - hazy));
          }

          if (lightCount > 0 && to < 72) {
            let halo = d.vec3f();
            for (let i = d.u32(0); i < lightCount; i++) {
              if (!lamps.gpu.alive(i)) continue;
              const lp = lamps.gpu.host.$[i];
              if (lp.range <= 0 || lp.intensity <= 0) continue;
              const toLamp = lp.position - point;
              const distSq = std.dot(toLamp, toLamp);
              if (distSq >= lp.range * lp.range) continue;
              const dist = std.sqrt(distSq);
              const edge = 1 - dist / lp.range;
              const fall = shading.falloff(dist, lp.range) * edge * edge;
              const forwardLamp = std.dot(ray.direction, toLamp / std.max(dist, 1e-4));
              const phase = 0.55 + 0.45 * std.pow(std.saturate(forwardLamp * 0.5 + 0.5), 3);
              halo += lp.color * (std.min(lp.intensity * fall, 2.2) * phase);
            }
            added += hazed * halo * (0.00055 * (1 + held.$.mist * 1.1 + enclosed * 1.4) * span);
          }

          const kept = std.exp(std.neg(opticalDepth(thick)) * span) * veiled;
          hazed *= hazy * veiled;
          wooded *= veiled;
          glow += tone.luminance(through * (1 - kept)) * seen * forward;
          through *= kept;
          const final = slice === FROXELS[2] - 1;
          const now = d.vec4f(added, std.select(wooded, glow, final));
          let stored = d.vec4f(now);
          if (fresh < 1) {
            // Reproject the slice's far end. The glow slice maps only to itself
            const clip = clipFrom + clipAlong * to;
            const screen = screenFrom(clip);
            let index = d.f32(slice);
            if (!stayed)
              index =
                (std.log(std.max(std.distance(ray.origin + ray.direction * to, before), SLICES[0]) / SLICES[0]) / RATIO) * (FROXELS[2] - 1);
            if (clip.w > 0 && std.max(std.abs(screen.x - 0.5), std.abs(screen.y - 0.5)) <= 0.5 && index <= FROXELS[2] - 1) {
              const layer = std.select(std.min(index, FROXELS[2] - 2), d.f32(FROXELS[2] - 1), final);
              const then = std.textureSampleLevel(fillLayout.$.last, clamped.$, d.vec3f(screen, (layer + 0.5) / FROXELS[2]), 0);
              stored = std.mix(then, now, fresh);
            }
          }
          std.textureStore(fillLayout.$.gathering, d.vec3u(id.xy, slice), stored);
          from = to;
          to *= SLICE_STEP;
        }
      }),
    });

  const starAt = environment.stars({ cells: 120, chance: 0.3 });
  const behind = (direction: d.v3f) => {
    'use gpu';
    const star = starAt(direction);
    const tint = std.mix(d.vec3f(1, 0.8, 0.6), d.vec3f(0.65, 0.8, 1), star.seed.y);
    const stars = tint * (std.pow(star.seed.x, 5) * star.disc * held.$.night * 0.6);
    // Below the horizon the sky matches the air far land fades into
    const backdrop = std.select(environment.backdrop(direction), airUnder(direction), direction.y < 0.02);
    const settings = shading.settings();
    const glow = settings.sunColor * (settings.sunIntensity * SKY_GLOW * glowAlong(direction));
    return backdrop + environment.sunDisc(direction, 30 * (1 + (MOON_DISC - 1) * held.$.night)) + stars + glow;
  };

  let hour: number = HOURS[2];
  let baked = Number.NaN;
  /** Counts hour sets and sun-moon handovers */
  let jumps = 0;
  let sunUp: boolean | undefined;
  /** 1 discards froxel history, as after a jump */
  const whole = root.createUniform(d.f32);
  let wholeNow = 0;
  let warmAt = -1;
  const rebake = clock.cadence({ hz: 5 });

  /**
   * Sunlight colour costs tens of microseconds on the CPU, so blend samples `TINT` hours apart and
   * prefetch the next one halfway through a step. Below `SHARP` it is sampled every frame
   */
  const tints = { step: Number.NaN, from: d.vec3f(), to: d.vec3f(), next: undefined as d.v3f | undefined, tint: [0, 0, 0] as Rgb };
  const sunlight = { sunDirection: d.vec3f(), sunColor: [0, 0, 0] as Rgb, sunIntensity: SUN };
  const moonlight = { sunDirection: d.vec3f(), sunColor: MOON_COLOR, sunIntensity: 0 };
  const weathered: Atmosphere = { night: 0, mist: 0, frame: 0, heapSun: [0, 0, 0], sheetSun: [0, 0, 0], beams: 1 };
  let lightTowards = d.vec3f(0, 1, 0);

  /** The grazing sun `settingOf` samples, and the colour it keeps for each light that sets */
  const grazed = d.vec3f();
  const setting: Record<'sun' | 'heaps' | 'sheet', Rgb> = { sun: [0, 0, 0], heaps: [0, 0, 0], sheet: [0, 0, 0] };

  /** Stretches the land's `SHARP` to `SUNDOWN` fade so it ends at `set` instead, into `out` */
  function settingOf(height: number, set: number, out: Rgb) {
    const y = SHARP + ((height - SHARP) * (SHARP - SUNDOWN)) / (SHARP - set);
    if (y <= SUNDOWN) return out.fill(0);
    const grazing = Math.max(y, GRAZING);
    grazed.x = Math.sqrt(1 - grazing * grazing);
    grazed.y = grazing;
    const color = environment.sunColor(grazed);
    const fade = std.smoothstep(SUNDOWN, SHARP, y);
    out[0] = color.x * fade;
    out[1] = color.y * fade;
    out[2] = color.z * fade;
    return out;
  }

  function sunlightOf() {
    const along = hour / TINT;
    const step = Math.floor(along);
    if (step !== tints.step) {
      if (step === tints.step + 1 && tints.next) [tints.from, tints.to] = [tints.to, tints.next];
      else [tints.from, tints.to] = [environment.sunColor(sunAt(step * TINT)), environment.sunColor(sunAt((step + 1) * TINT))];
      tints.step = step;
      tints.next = undefined;
    } else if (!tints.next && along - step > 0.5) tints.next = environment.sunColor(sunAt((step + 2) * TINT));
    const t = along - step;
    const { from, to, tint } = tints;
    tint[0] = from.x + (to.x - from.x) * t;
    tint[1] = from.y + (to.y - from.y) * t;
    tint[2] = from.z + (to.z - from.z) * t;
    return tint;
  }

  return {
    light,
    sky,
    /** 0 by day, 1 at full night */
    get night() {
      return nightOf(sunAt(hour));
    },
    get towards() {
      return lightTowards;
    },
    /** Sky, sun or moon disc and stars for uncovered pixels */
    background: environment.background(tgpu.fn(behind).pipe(sky.inject()).pipe(light.inject()), {
      label: 'sky',
    }),

    get hour() {
      return hour;
    },
    /** Stilts fold and fireflies come out after dark */
    get dark() {
      return sunAt(hour).y < -0.02;
    },
    set hour(value: number) {
      hour = ((value % 24) + 24) % 24;
      baked = Number.NaN;
      // Count the jump here, whichever light the new hour has
      jumps++;
      sunUp = undefined;
    },
    /** Feeds the scene's generation counter */
    get jumps() {
      return jumps;
    },

    /** Jumps to the next `HOURS` stop and returns its name */
    skip() {
      const next = Math.max(
        0,
        HOURS.findIndex((at) => at > hour + 0.01),
      );
      this.hour = HOURS[next]!;
      return TIMES[next]!;
    },

    /** Advances the clock and rebakes the sky when the light has moved */
    update(frame: Frame) {
      hour = (hour + (frame.dt * 24) / DAY) % 24;
      const sun = sunAt(hour);
      if (sunUp !== undefined && sun.y > DUSK !== sunUp) jumps++;
      sunUp = sun.y > DUSK;
      if (sun.y > DUSK) {
        // Clouds share the land's sunlight until each layer sets at its own height
        const day = sun.y >= SHARP;
        sunlight.sunColor = day ? sunlightOf() : settingOf(sun.y, SUNDOWN, setting.sun);
        weathered.heapSun = day ? sunlight.sunColor : settingOf(sun.y, HEAPS_SET, setting.heaps);
        weathered.sheetSun = day ? sunlight.sunColor : settingOf(sun.y, SHEET_SET, setting.sheet);
        sunlight.sunDirection = sun;
        sunlight.sunIntensity = SUN * std.smoothstep(DUSK, DUSK + AFTERGLOW, sun.y);
        light.settings.patch(sunlight);
        weathered.beams = sunlight.sunIntensity / SUN;
        lightTowards = sun;
      } else {
        const moon = moonAt(hour);
        moonlight.sunDirection = moon;
        moonlight.sunIntensity = MOON * (std.saturate((DUSK - sun.y) * 12) * std.saturate(moon.y * 10));
        light.settings.patch(moonlight);
        lightTowards = moon;
        weathered.heapSun = weathered.sheetSun = MOON_COLOR;
        weathered.beams = moonlight.sunIntensity / MOON;
      }
      weathered.night = nightOf(sun);
      weathered.mist = mistAt(hour);
      weathered.frame = frame.index;
      weather.patch(weathered);

      const due = rebake.due(frame.dt);
      if (hour !== baked && (due || Number.isNaN(baked))) {
        sky.bake(frame, daylight);
        const pass = frame.encoder.beginComputePass();
        lightSheet.with(pass).dispatchWorkgroups(1);
        pass.end();
        baked = hour;
      }
    },

    /** Record after the shadow layers and before anything that reads the air. A new `generation` discards history */
    record(frame: Frame, generation: number) {
      const fresh = warmAt < generation ? 1 : 0;
      warmAt = generation;
      if (fresh !== wholeNow) whole.write((wholeNow = fresh));
      // Must match the parity `airAt` reads
      filled = (weathered.frame & 1) as 0 | 1;
      const pass = frame.encoder.beginComputePass();
      fillAir
        .with(fills[filled])
        .with(pass)
        .dispatchWorkgroups(FROXELS[0] / 8, Math.ceil(FROXELS[1] / 8));
      pass.end();
    },

    initAsync: () => Promise.all([sky.initAsync(), light.initAsync(), fillAir.initAsync(), lightSheet.initAsync()]),

    /** Last filled froxel volume, for tests */
    get air() {
      return volumes[filled];
    },

    destroy() {
      light.destroy();
      sky.destroy();
      for (const volume of volumes) volume.destroy();
    },
  };
}
