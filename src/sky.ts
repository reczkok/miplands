import { cameras, clock, environment, history, lighting, shading, tone, type Frame, type Injectable } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type StorageFlag, type TgpuBuffer, type TgpuRoot, type UniformFlag } from 'typegpu';
import { Kind, SEA } from './cells.ts';
import { COLORS, SNOW } from './land.ts';
import { blastLight, frontAt, type Weather } from './sheet.ts';

/** Seconds a whole day takes. */
export const DAY = 720;
const LATITUDE = 0.75;
const DECLINATION = 0.25;
/** The sun's light above the air, and the full moon's. */
const SUN = 6;
/** The colour of the dust a big charge's shock front raises. */
const DUSTED = d.vec3f(0.62, 0.55, 0.45);
const MOON = 0.08;
/**
 * The moonlit sky's fill at full night, deep blue, on every surface by how much sky it sees, most on
 * what faces up: enough that the land's edges can just be made out at night.
 */
const NIGHT_FILL = [0.01, 0.021, 0.06] as const;
/** How much brighter than the sun's the moon's disc shows, for its light, at full night. */
const MOON_DISC = 2.5;
/** Hours between the sunlight's colours found exactly, and the sine of the sun's height under which each frame finds its own. */
const TINT = 1 / 60;
const SHARP = 0.02;
/** The sine of the sun's height under the horizon where the moon takes over as the light. */
const DUSK = -0.14;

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
/** The least share of a pixel's light the low mist adds before it is drawn. */
const MIST_SEEN = 0.004;
/** The share of sunlight the surface a pixel shades has, for its mist to reuse; below 0 until the surface's sun shadow sets it. */
const surfaceSun = tgpu.privateVar(d.f32, -1);
/**
 * The ground the sky's bake lights below the horizon, a snowfield's, and how much of the sun on
 * the land comes back up off the ground onto what faces down or aside.
 */
const BAKED_GROUND = d.vec3f(0.1, 0.09, 0.08);
const SNOWFIELD = COLORS[Kind.snow]!;
const BOUNCE = 0.6;
/** The haze's colour away from the sun, towards a low one, and at night. */
const SAGE = d.vec3f(0.445, 0.527, 0.485);
const PEARL = d.vec3f(0.687, 0.546, 0.402);
const NIGHT_AIR = d.vec3f(0.007, 0.02, 0.036);
/**
 * Where the farthest level's land is hidden whatever the haze, by reach across: gone before its
 * map can end however far its centre lags, at half its 256 columns of 128 cells less three
 * quarters of its 2,048-cell step, 14,848 cells.
 */
const EDGE = [11800, 14800] as const;
/**
 * The air before the eye as a volume over the view: columns across and down the screen, and
 * slices along each ray whose far ends lie from `SLICES[0]` to `SLICES[1]` cells out, each a fixed
 * share farther than the one before, 6% here, so the sun's shafts under the trees near the eye
 * fall through slices of their own. Past the last slice the same haze goes on analytically.
 * Nearer than the first slice the air takes that slice's light by its share of the distance.
 * Each frame a slice is lit at a place of its own along it, and each pixel reads the volume a
 * little nearer or farther, so the steps between slices turn to grain.
 */
const FROXELS = [160, 90, 152] as const;
const SLICES = [2, 16000] as const;
const RATIO = Math.log(SLICES[1] / SLICES[0]);
/**
 * The share of a froxel's light each frame finds anew, the rest the last frame's at the same
 * place, so the places it is lit at average out in the volume itself: a froxel spans tens of
 * pixels, too wide for TAA, whose clamp lets a change that broad through. With the eye moving
 * `FRESH` cells a frame or more, the volume is all new.
 */
const KEPT = 0.9;
const FRESH = 4;
/** The golden ratio's fraction, by which the place a froxel is lit at moves on each frame, evenly over its slice. */
const GOLDEN_STEP = 0.618034;
/**
 * The haze under a canopy per cell, where the air sees `WOODED[0]` of the sky or less, thinning
 * to none at `WOODED[1]`; its share of the sky's light, which the leaves over it filter.
 */
const WOODS = 0.012;
const WOODED = [0.3, 0.75] as const;
const WOOD_SKY = 0.5;
/**
 * Air in shadow keeps this share of the haze's light, the sky's; the rest is the sun's. Looking
 * towards the sun, sunlit air glows by `GLOW` of the sunlight, narrowing by `NARROW`.
 */
const SHADED = 0.4;
const GLOW = 0.12;
const NARROW = 8;
/** How much of the air's glow the open sky shows, where the air the volume holds lies before it. */
const SKY_GLOW = 0.6;

/**
 * One look of the air: its haze, thickened by `haze` and thinning by e over `thins`, and by
 * `nightHaze` more at full night; a low fog in the volume per cell at the sea, thinning by e over
 * `fogThins`, as thick as the dawn's mist and at night `fogNight` of its most; how the sunlit air
 * scatters the light towards the eye, a narrow glow or, with `phase`, two Henyey–Greenstein lobes,
 * `share` of the light the forward one's, by `strength`; the haze under a canopy per cell, and how
 * many times more than the haze's its air and the fog scatter of the sun, for shafts that show
 * near the eye without whitening the far sky; and the moon's light, its colour, the
 * sky's fill at night and how much brighter its disc shows than its light.
 */
interface Look {
  readonly haze: number;
  readonly thins: number;
  readonly nightHaze: number;
  readonly fog: number;
  readonly fogThins: number;
  readonly fogNight: number;
  readonly phase?: { readonly forward: number; readonly back: number; readonly share: number; readonly strength: number };
  readonly woods: number;
  readonly woodsGlow: number;
  readonly fogGlow: number;
  readonly moon: number;
  readonly moonColor: readonly [number, number, number];
  readonly nightFill: readonly [number, number, number];
  readonly moonDisc: number;
}

/**
 * The air's looks, `?air=` picking one: today's thin haze and dim moon; shafts, the sunlit air
 * scattering forward so its shafts show towards the sun and the moon, under a brighter, bluer moon
 * in thicker night air; and fog, shafts with a low fog lit in the volume, lying in the valleys at
 * dawn and at night.
 */
export const AIRS: readonly Look[] = [
  { haze: 1, thins: THINS, nightHaze: 0, fog: 0, fogThins: 1, fogNight: 0, moon: MOON, moonColor: [0.5, 0.68, 1], nightFill: NIGHT_FILL, moonDisc: MOON_DISC, woods: WOODS, woodsGlow: 1, fogGlow: 1 },
  {
    haze: 1.5,
    thins: 260,
    nightHaze: 2,
    fog: 0,
    fogThins: 1,
    fogNight: 0,
    phase: { forward: 0.85, back: 0.4, share: 0.35, strength: 0.06 },
    moon: 0.3,
    moonColor: [0.42, 0.62, 1],
    nightFill: [0.012, 0.026, 0.075],
    moonDisc: 0.8,
    woods: 0.02,
    woodsGlow: 7,
    fogGlow: 1,
  },
  {
    haze: 1.8,
    thins: 240,
    nightHaze: 2,
    fog: 0.003,
    fogThins: 25,
    fogNight: 0.6,
    phase: { forward: 0.85, back: 0.4, share: 0.35, strength: 0.06 },
    moon: 0.3,
    moonColor: [0.42, 0.62, 1],
    nightFill: [0.012, 0.026, 0.075],
    moonDisc: 0.8,
    woods: 0.02,
    woodsGlow: 7,
    fogGlow: 5,
  },
];

/** The air's look the page draws unless `?air=` picks another of `AIRS`. */
export const AIR = 0;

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
/** How high the sun stands at an hour, as the up part of the direction towards it. */
export const sunHeightAt = (hour: number) => sunAt(hour).y;
const moonAt = (hour: number) => environment.sunAt((hour + 12) % 24, LATITUDE, -DECLINATION);

/** How far the night has come with the sun at `sun`, from 0 by day to 1. */
const nightOf = (sun: d.v3f) => std.saturate((-0.03 - sun.y) * 8);

/** The direction towards the light at an hour: the sun, or the moon once the sun is well down. */
export function towards(hour: number) {
  const sun = sunAt(hour);
  return sun.y > DUSK ? sun : moonAt(hour);
}

/**
 * Creates the day: a sun that crosses the sky and a moon after it, the lighting they drive, shaded
 * by `sunlit` and the clouds, and the sky they light, baked as the light's surroundings while it
 * moves.
 */
export function create(
  root: TgpuRoot,
  lamps: lighting.LightTable,
  eye: Injectable,
  weather: TgpuBuffer<typeof Weather> & UniformFlag & StorageFlag,
  shade: {
    /** The share of sunlight that reaches a point of the land past the land itself. */
    readonly sunlit: shading.SunShadowHook;
    /** The same for a point of the air, more cheaply. */
    readonly sunAt: (position: d.v3f) => number;
    /** The warm light hot ground casts on a point near it, as a white matte surface takes it. */
    readonly warmthAt: (point: d.v3f) => d.v3f;
    /** The share of the sun the clouds overhead let through to a point. */
    readonly cloudAt: (position: d.v3f) => number;
    /** The same for a point of the air the volume fills. Default `cloudAt`. */
    readonly airCloudAt?: (position: d.v3f) => number;
    /** How much of the sky a point of the air near the eye sees, 1 further out. */
    readonly skyAt: (position: d.v3f) => number;
  },
  look = AIR,
) {
  const { sunlit, sunAt: reaches, warmthAt, cloudAt, skyAt } = shade;
  const airCloudAt = shade.airCloudAt ?? cloudAt;
  const sky = environment.create(root, { size: 64, samples: 16 });
  const held = weather.as('uniform');

  const chosen = AIRS[look] ?? AIRS[AIR]!;
  const HAZED = HAZE.mul(chosen.haze);
  const HAZE_THINS = chosen.thins;
  const NIGHT_HAZE = chosen.nightHaze;
  const FOG = chosen.fog;
  const FOG_THINS = chosen.fogThins;
  const FOG_NIGHT = chosen.fogNight;
  const FOGGED = FOG > 0;
  const WOODS_HAZE = chosen.woods;
  const WOODS_GLOW = chosen.woodsGlow;
  const FOG_GLOW = chosen.fogGlow;
  const MOONLIT = d.vec3f(...chosen.nightFill);
  const MOON_SHOWS = chosen.moonDisc;
  const { forward: FORWARD, back: BACK, share: FORWARD_SHARE, strength: SCATTER } = chosen.phase ?? { forward: 0, back: 0, share: 0, strength: 0 };

  /** A Henyey–Greenstein lobe at a cosine to the light, 1 for light scattered evenly. */
  const lobe = (cosine: number, g: number) => {
    'use gpu';
    return (1 - g * g) / std.pow(1 + g * g - 2 * g * cosine, 1.5);
  };

  /** The share of the sunlight the sunlit air scatters towards the eye along a direction, over its haze's light. */
  const scatterOf = chosen.phase
    ? (direction: d.v3f) => {
        'use gpu';
        const cosine = std.dot(direction, shading.towardsSun());
        return SCATTER * std.mix(lobe(cosine, BACK), lobe(cosine, FORWARD), FORWARD_SHARE);
      }
    : (direction: d.v3f) => {
        'use gpu';
        return GLOW * std.pow(std.saturate(std.dot(direction, shading.towardsSun())), NARROW);
      };

  const glowOf = (scattered: number) => {
    'use gpu';
    const settings = shading.settings();
    return settings.sunColor * (settings.sunIntensity * scattered);
  };

  /** How much thicker than by day the haze lies at night, and the low fog per cell at the sea now. */
  const nightThick = () => {
    'use gpu';
    return 1 + NIGHT_HAZE * held.$.night;
  };
  const fogNow = () => {
    'use gpu';
    return FOG * std.max(held.$.mist, held.$.night * FOG_NIGHT);
  };

  /** The sun's share at a point, under the clouds' shadows as they drift over the land. */
  const clouded = (point: shading.Point) => {
    'use gpu';
    const share = sunlit(point) * cloudAt(point.position);
    surfaceSun.$ = share;
    return share;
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
    tint = std.mix(tint, NIGHT_AIR, held.$.night);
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

  /**
   * The mean thickness, from 1 at the sea, between two heights of air that thins by e over
   * `thins`: the exact mean of the exponential, or its series where the two heights nearly meet.
   */
  const thicknessBetween = (from: number, to: number, thins: number) => {
    'use gpu';
    // Under the sea's surface the water takes over: the air is no thicker than at the sea
    const low = std.exp(-(std.max(from, SEA) - SEA) / thins);
    const high = std.exp(-(std.max(to, SEA) - SEA) / thins);
    const x = (std.max(to, SEA) - std.max(from, SEA)) / thins;
    return std.select((low - high) / x, low * (1 - x / 2 + (x * x) / 6), std.abs(x) < 1e-3);
  };

  // The air's volume: for each slice of a column, the light the air the eye has looked through so
  // far adds under the land's and the clouds' shadows, and the sun's glow from it
  const volumeTexture = root.createTexture({ size: [...FROXELS], dimension: '3d', format: 'rgba16float' }).$usage('storage', 'sampled');
  const gathered = volumeTexture.createView(d.texture3d(d.f32));
  const gathering = volumeTexture.createView(d.textureStorage3d('rgba16float', 'write-only'));
  /** The volume as the last frame left it, copied after each fill. */
  const lastTexture = root.createTexture({ size: [...FROXELS], dimension: '3d', format: 'rgba16float' }).$usage('sampled');
  const last = lastTexture.createView(d.texture3d(d.f32));
  const clamped = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** How thick the air is at a height, per cell: the haze by colour, and the mist. */
  const thickness = (height: number) => {
    'use gpu';
    let haze = HAZED * (nightThick() * std.exp(-(std.max(height, SEA) - SEA) / HAZE_THINS));
    if (FOGGED) haze += d.vec3f(fogNow() * std.exp(-(std.max(height, SEA) - SEA) / FOG_THINS));
    const mist = MIST * held.$.mist * std.exp(-(std.max(height, SEA) - SEA) / POOLS);
    return d.vec4f(haze, mist);
  };

  /** The light haze and mist of an optical depth scatter, by the haze's light behind the ray. */
  const tintOf = (behind: d.v3f, depth: d.v4f) => {
    'use gpu';
    return behind * ((depth.xyz + d.vec3f(depth.w * MIST_LIGHT)) / (depth.xyz + d.vec3f(depth.w + 1e-12)));
  };

  /** The optical depth by colour of the haze and the mist together. */
  const opticalDepth = (depth: d.v4f) => {
    'use gpu';
    return depth.xyz + d.vec3f(depth.w);
  };

  /** The place a point takes on the screen, from 0 to 1 from its top-left corner. */
  const screenOf = (position: d.v3f) => {
    'use gpu';
    const clip = cameras.current.$.viewProjection * d.vec4f(position, 1);
    return d.vec2f(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
  };

  /** The haze's and the mist's optical depth along a ray from a height, rising by `rise` a cell, over a distance. */
  const depthAlong = (height: number, rise: number, distance: number) => {
    'use gpu';
    const to = height + rise * distance;
    let haze = HAZED * (nightThick() * distance * thicknessBetween(height, to, d.f32(HAZE_THINS)));
    if (FOGGED) haze += d.vec3f(fogNow() * distance * thicknessBetween(height, to, d.f32(FOG_THINS)));
    return d.vec4f(haze, MIST * held.$.mist * distance * thicknessBetween(height, to, d.f32(POOLS)));
  };

  const hazeBeyond = (direction: d.v3f, distance: number) => {
    'use gpu';
    const start = d.f32(SLICES[1]);
    const height = cameras.current.$.position.y;
    // The light let through as far as `start`, from its own depth: a ratio of the two far
    // transmittances is 0/0 once both run out
    const reached = std.exp(std.neg(opticalDepth(depthAlong(height, direction.y, start))));
    const depth = depthAlong(height + direction.y * start, direction.y, distance - start);
    return reached * tintOf(hazeAlong(direction), depth) * (1 - std.exp(std.neg(opticalDepth(depth))));
  };

  /**
   * The air between the eye and a distance along the ray through a place on the screen: the light
   * it adds from the volume, and past its last slice from the same haze analytically, and the
   * light it lets through integrated exactly over the haze's and the mist's heights.
   */
  const airAlong = (uv: d.v2f, length: number) => {
    'use gpu';
    const distance = std.max(length, 0);
    const view = cameras.current.$;
    const direction = cameras.rayOf(view, d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2)).direction;
    const depth = depthAlong(view.position.y, direction.y, distance);
    const through = std.exp(std.neg(opticalDepth(depth)));
    // Read between the slices, up to half a slice nearer or farther a pixel and a frame; the last
    // slice holds the glow, so the woods' air stops at the one before it
    randf.seed3(d.vec3f(std.floor(uv * d.vec2f(4096, 2304)), d.f32(held.$.frame % 4096)));
    const index = (std.log(std.max(distance, SLICES[0]) / SLICES[0]) / RATIO) * (FROXELS[2] - 1) + randf.sample() - 0.5;
    const sampled = std.textureSampleLevel(gathered.$, clamped.$, d.vec3f(uv, (std.clamp(index, 0, FROXELS[2] - 1) + 0.5) / FROXELS[2]), 0);
    const near = std.min(distance / SLICES[0], 1);
    let added = sampled.xyz * near;
    const passed = through * std.mix(1, std.select(sampled.w, 1, index > FROXELS[2] - 2), near);
    // The mist pools within a few cells of the low ground, too thin for the volume's slices, so
    // its light adds here over the ray's exact mist, lit as the sun reaches where the ray ends;
    // a ray through less than a pixel can show of it skips it, and a little more fades it in
    const misted = 1 - std.exp(-depth.w);
    if (misted > MIST_SEEN) {
      // As the sun reaches the surface the ray ends on, which shaded it just before
      let lit = surfaceSun.$;
      if (lit < 0) {
        const end = view.position + direction * distance;
        lit = reaches(end) * cloudAt(end);
      }
      added +=
        std.exp(std.neg(depth.xyz)) *
        (hazeAlong(direction) * (MIST_LIGHT * (SHADED + (1 - SHADED) * lit)) + glowOf(scatterOf(direction)) * lit) *
        (misted * std.saturate(misted / MIST_SEEN - 1));
    }
    if (distance > SLICES[1]) added += hazeBeyond(direction, distance);
    return shading.Air({ added, through: passed });
  };

  /** The sun's glow in the air the volume holds along a direction, as a share of the sunlight. */
  const glowAlong = (direction: d.v3f) => {
    'use gpu';
    const uv = screenOf(cameras.current.$.position + direction * 1000);
    return std.textureSampleLevel(gathered.$, clamped.$, d.vec3f(uv, (FROXELS[2] - 0.5) / FROXELS[2]), 0).w;
  };

  // The air in front of a point, and near the farthest level's edge the air under the horizon
  // that lies beyond it, from any height
  const air = (point: shading.Point) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const edge = std.smoothstep(EDGE[0], EDGE[1], std.max(std.abs(point.position.x - eye.x), std.abs(point.position.z - eye.z)));
    // Each side of the edge's band needs only one of the two airs
    if (edge >= 1) return shading.Air({ added: airUnder(std.neg(point.view)), through: d.vec3f() });
    const along = airAlong(screenOf(point.position), std.distance(point.position, eye));
    if (edge <= 0) return shading.Air(along);
    return shading.Air({ added: std.mix(along.added, airUnder(std.neg(point.view)), edge), through: along.through * (1 - edge) });
  };

  // The sky's light, and the sun's off the land around: the bake lights its plain ground under
  // the horizon, so the land adds its own colour over that, a surface's own standing in for the
  // ground's, or snow's over the snow line, where snowfields light the rock between them.
  // Sheltered air gets less of it, as it gets less of the sky. Lava warms what stands near it
  const ambient = (material: shading.Material, point: shading.Point) => {
    'use gpu';
    const air = shading.settings();
    const sunlit = air.sunColor * (air.sunIntensity * std.max(shading.towardsSun().y, 0));
    const below = 0.5 - 0.5 * point.normal.y;
    const snowfield = std.smoothstep(SNOW.line - 80, SNOW.line + 40, point.position.y);
    const ground = std.mix(material.color, SNOWFIELD, snowfield);
    const bounce = sunlit * (ground - BAKED_GROUND) * (std.mix(BOUNCE, 1, snowfield) * below * material.occlusion);
    const warmth = warmthAt(point.position + point.normal * 0.5) * material.occlusion;
    // A big charge's burst lights everything round it for a moment, and its shock front raises a
    // band of dust off the land as it runs out, lit by the sun and the sky
    const burst = blastLight(held.$.blast, point.position, point.normal);
    const dust = DUSTED * (frontAt(held.$.front, point.position) * (std.max(shading.towardsSun().y, 0) * air.sunIntensity * 0.6 + 0.1));
    const moonlit = MOONLIT * (held.$.night * material.occlusion * (0.35 + 0.65 * std.max(point.normal.y, 0)));
    return environment.ambient(material, point) + material.color * (bounce + warmth + burst + moonlit) + dust;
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
  // The sky's light on the high sheet is the same along every ray, so it is worked out once
  // each time the sky is baked rather than at every pixel that shows the sheet
  const written = weather.as('mutable');
  const lightSheet = root.pipe(sky.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      written.$.skyLight = environment.irradiance(d.vec3f(0, -1, 0)) * 0.5 + environment.irradiance(d.vec3f(0, 1, 0)) * 0.22;
    }),
  });

  /** Where a point lay on the last frame's screen, and the eye then. */
  const clipBefore = history.previously((point: d.v3f) => {
    'use gpu';
    return cameras.current.$.viewProjection * d.vec4f(point, 1);
  });
  const eyeBefore = history.previously(() => {
    'use gpu';
    return d.vec3f(cameras.current.$.position);
  });

  /**
   * Fills the air's volume, a column of slices for each place on the screen, from the eye
   * outwards: each slice's haze, lit by the haze's light where the sun is hidden from it
   * by the land or the clouds and more where it reaches, glowing towards the sun, from a place
   * along the slice that moves each frame, blended into the last frame's volume where it held
   * the same place.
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
        const fresh = std.mix(1 - KEPT, 1, std.saturate(std.distance(ray.origin, before) / FRESH));
        const step = std.fract(d.f32(held.$.frame % 4096) * GOLDEN_STEP);
        randf.seed2(d.vec2f(id.xy));
        for (let slice = 0; slice < FROXELS[2]; slice++) {
          const to = SLICES[0] * std.exp((RATIO * d.f32(slice)) / (FROXELS[2] - 1));
          const point = ray.origin + ray.direction * std.mix(from, to, std.fract(randf.sample() + step));
          const thick = thickness(point.y);
          const seen = reaches(point) * airCloudAt(point);
          // The fog's share of the air scatters the sun more strongly than the haze's
          let boost = d.f32(1);
          if (FOGGED) boost = std.mix(1, FOG_GLOW, (fogNow() * std.exp(-(std.max(point.y, SEA) - SEA) / FOG_THINS)) / std.max(thick.y, 1e-12));
          // The haze's light only: the mist's adds per pixel, but it still dims the sun's glow
          const lightIn = behind * (SHADED + (1 - SHADED) * seen) + glowing * (boost * seen);
          const hazy = std.exp(std.neg(thick.xyz) * (to - from));
          // Under the trees the air holds more: lit by the sky its air sees through the leaves,
          // and by the sun in the shafts the leaves let through
          const open = skyAt(point);
          const woods = WOODS_HAZE * (1 - std.smoothstep(WOODED[0], WOODED[1], open));
          const veiled = std.exp(-woods * (to - from));
          const kept = std.exp(std.neg(opticalDepth(thick)) * (to - from)) * veiled;
          added += hazed * (lightIn * (1 - hazy) + (behind * (SHADED * WOOD_SKY * open) + (behind * (1 - SHADED) + glowing * WOODS_GLOW) * seen) * (1 - veiled));
          hazed *= hazy * veiled;
          wooded *= veiled;
          glow += tone.luminance(through * (1 - kept)) * seen * forward;
          through *= kept;
          // The far end of the slice where the last frame's volume held it, the glow's slice
          // apart from the woods' air before it
          const end = ray.origin + ray.direction * to;
          const clip = clipBefore(end);
          const screen = d.vec2f(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
          const index = (std.log(std.max(std.distance(end, before), SLICES[0]) / SLICES[0]) / RATIO) * (FROXELS[2] - 1);
          const final = slice === FROXELS[2] - 1;
          const inside = clip.w > 0 && std.max(std.abs(screen.x - 0.5), std.abs(screen.y - 0.5)) <= 0.5 && index <= FROXELS[2] - 1;
          const layer = std.select(std.min(index, FROXELS[2] - 2), d.f32(FROXELS[2] - 1), final);
          const then = std.textureSampleLevel(last.$, clamped.$, d.vec3f(screen, (layer + 0.5) / FROXELS[2]), 0);
          const now = d.vec4f(added, std.select(wooded, glow, final));
          std.textureStore(gathering.$, d.vec3u(id.xy, d.u32(slice)), std.mix(then, now, std.select(d.f32(1), fresh, inside)));
          from = to;
        }
      }),
    });


  const starAt = environment.stars({ cells: 120, chance: 0.3 });
  const behind = (direction: d.v3f) => {
    'use gpu';
    const star = starAt(direction);
    const tint = std.mix(d.vec3f(1, 0.8, 0.6), d.vec3f(0.65, 0.8, 1), star.seed.y);
    const stars = tint * (std.pow(star.seed.x, 5) * star.disc * held.$.night * 0.6);
    // Under the horizon the sky is the air the far land fades into
    const backdrop = std.select(environment.backdrop(direction), airUnder(direction), direction.y < 0.02);
    const settings = shading.settings();
    const glow = settings.sunColor * (settings.sunIntensity * SKY_GLOW * glowAlong(direction));
    return backdrop + environment.sunDisc(direction, 30 * (1 + (MOON_SHOWS - 1) * held.$.night)) + stars + glow;
  };

  let hour: number = HOURS[2];
  let baked = Number.NaN;
  const rebake = clock.cadence({ hz: 5 });

  /**
   * The sunlight's colour costs tens of microseconds on the CPU, so the light blends between its
   * colours a `TINT` of an hour apart: the colour at the start of the hour's step, at its end, and
   * at the next step's end, found on a frame half way through. Under `SHARP`, where it turns fast
   * to black at the horizon, it is found every frame.
   */
  const tints = { step: Number.NaN, from: d.vec3f(), to: d.vec3f(), next: undefined as d.v3f | undefined, tint: d.vec3f() };
  const sunlight = { sunDirection: d.vec3f(), sunColor: d.vec3f(), sunIntensity: SUN };
  const moonlight = { sunDirection: d.vec3f(), sunColor: d.vec3f(...chosen.moonColor), sunIntensity: 0 };
  const weathered = { night: 0, mist: 0, frame: 0 };
  /** The direction towards the light as the last update placed it. */
  let lightTowards = d.vec3f(0, 1, 0);

  function sunlightOf(sun: d.v3f) {
    if (sun.y < SHARP) return environment.sunColor(sun);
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
    tint.x = from.x + (to.x - from.x) * t;
    tint.y = from.y + (to.y - from.y) * t;
    tint.z = from.z + (to.z - from.z) * t;
    return tint;
  }

  return {
    light,
    sky,
    /** How far the night has come, from 0 by day to 1. */
    get night() {
      return nightOf(sunAt(hour));
    },
    /** The direction towards the light at the hour of the last update, as `towards` gives it. */
    get towards() {
      return lightTowards;
    },
    /** The sky with its sun or moon and its stars, for the pixels nothing else covers. */
    background: environment.background(tgpu.fn(behind).pipe(sky.inject()).pipe(light.inject()), {
      label: 'sky',
    }),

    get hour() {
      return hour;
    },
    /** Whether the sun is down, when the stilts fold down and the fireflies come out. */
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
    update(frame: Frame) {
      hour = (hour + (frame.dt * 24) / DAY) % 24;
      const sun = sunAt(hour);
      if (sun.y > DUSK) {
        sunlight.sunDirection = sun;
        sunlight.sunColor = sunlightOf(sun);
        light.settings.patch(sunlight);
        lightTowards = sun;
      } else {
        const moon = moonAt(hour);
        moonlight.sunDirection = moon;
        moonlight.sunIntensity = chosen.moon * (std.saturate((DUSK - sun.y) * 12) * std.saturate(moon.y * 10));
        light.settings.patch(moonlight);
        lightTowards = moon;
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

    /** Fills the air's volume for the frame, after the shadow's layers and before what the air lies over. */
    record(frame: Frame) {
      const pass = frame.encoder.beginComputePass();
      fillAir.with(pass).dispatchWorkgroups(FROXELS[0] / 8, Math.ceil(FROXELS[1] / 8));
      pass.end();
      root.unwrap(frame.encoder).copyTextureToTexture({ texture: root.unwrap(volumeTexture) }, { texture: root.unwrap(lastTexture) }, [...FROXELS]);
    },

    initAsync: () => Promise.all([sky.initAsync(), light.initAsync(), fillAir.initAsync(), lightSheet.initAsync()]),

    destroy() {
      light.destroy();
      sky.destroy();
      volumeTexture.destroy();
      lastTexture.destroy();
    },
  };
}
