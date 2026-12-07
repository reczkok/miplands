import { cameras, clock, environment, history, lighting, shading, tone, type Frame, type Injectable } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type StorageFlag, type TgpuBuffer, type TgpuRoot, type UniformFlag } from 'typegpu';
import { PHONE } from '../app/reach.ts';
import { Kind, SEA } from '../world/cells.ts';
import { BASE_Y, groundUnderCloud, skyOverCloud } from './clouds.ts';
import { COLORS, SNOW } from '../world/land.ts';
import { blastLight, frontAt, HIGH, type Atmosphere, type Weather } from './sheet.ts';
import { bounceShare, surfaceSun } from './surface.ts';

/** Seconds a whole day takes. */
export const DAY = 720;
const LATITUDE = 0.75;
const DECLINATION = 0.25;
/** The sun's light above the air, and the full moon's. */
const SUN = 6;
/** The colour of the dust a big charge's shock front raises. */
const DUSTED = d.vec3f(0.62, 0.55, 0.45);
const MOON = 0.08;
const MOON_COLOR = d.vec3f(0.5, 0.68, 1);
/**
 * The moonlit sky's fill at full night, deep blue, on every surface by how much sky it sees, most on
 * what faces up: enough that the land's edges can just be made out at night.
 */
const NIGHT_FILL = d.vec3f(0.01, 0.021, 0.06);
/** How much brighter than the sun's the moon's disc shows, for its light, at full night. */
const MOON_DISC = 2.5;
/** Hours between the sunlight's colours found exactly, and the sine of the sun's height under which each frame finds its own. */
const TINT = 1 / 60;
const SHARP = 0.02;
/**
 * The sine of the sun's height where its light on the land has faded out from `SHARP`, so the sun
 * leaves the land over some seconds rather than in the frame its ray first meets the kit's ground,
 * at `GRAZING`, under which the colour it has there holds as it fades.
 */
const SUNDOWN = -0.02;
const GRAZING = -0.005;
/**
 * Where the sun's light on a layer of cloud some cells up has faded out: as much later than the
 * land as the horizon dips further there than at the kit's eye, 0.1 km up, a cell a metre.
 */
const setFor = (cells: number) => SUNDOWN - (Math.sqrt((2 * cells) / 6.36e6) - Math.sqrt(0.2 / 6360));
const HEAPS_SET = setFor(BASE_Y);
const SHEET_SET = setFor(HIGH);
/**
 * The sine of the sun's height under the horizon where the moon takes over as the light, and how
 * far over it the sun fades out first: the sky's last glow at the horizon and the shadows in the
 * air go over some seconds, and the moon's come in as its light does.
 */
const DUSK = -0.14;
const AFTERGLOW = 0.04;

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
/**
 * Over this height above the sea the mist along any ray the air shades, out past the land's edge
 * at 30,000 cells, thins under a quarter of `MIST_SEEN`, so a ray that stays over it skips the mist.
 */
const MIST_TOP = 170;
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
 * little nearer or farther, so the steps between slices turn to grain. A phone's volume is coarser,
 * its columns a multiple of a workgroup's 8 each way and its slices fewer, each farther past the last.
 */
const FROXELS = PHONE ? ([112, 64, 80] as const) : ([160, 90, 152] as const);
const SLICES = [2, 16000] as const;
const RATIO = Math.log(SLICES[1] / SLICES[0]);
/** How much farther each slice's far end lies than the one before. */
const SLICE_STEP = Math.exp(RATIO / (FROXELS[2] - 1));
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
 * Forest canopy haze (from the shelter field's foliage channel) and subtle cavern dust (from its
 * rock-enclosure channel), so sun shafts stay crisp without making open daytime air hazy.
 */
const WOODS = 0.012;
const WOOD_SKY = 0.5;
const CAVE_AIR = 0.011;
/**
 * Air in shadow keeps this share of the haze's light, the sky's; the rest is the sun's. Looking
 * towards the sun, sunlit air glows by `GLOW` of the sunlight, narrowing by `NARROW`.
 */
const SHADED = 0.4;
const GLOW = 0.12;
const NARROW = 8;
/** How much of the air's glow the open sky shows, where the air the volume holds lies before it. */
const SKY_GLOW = 0.6;

/** The air's volume a frame fills, and the last frame's it keeps a share of. */
const fillLayout = tgpu.bindGroupLayout({
  gathering: { storageTexture: d.textureStorage3d('rgba16float', 'write-only') },
  last: { texture: d.texture3d(d.f32) },
});

/** The hours `skip` goes through: dawn, noon, golden hour and night, and their names. */
export const HOURS = [5.8, 12, 17.6, 23.4] as const;
const TIMES = ['Dawn', 'Noon', 'Evening', 'Night'] as const;

/** How thick the low mist lies at an hour: crisp and clear by day, rising through dusk, night, and dawn. */
const mistAt = (hour: number) => {
  const fromDawn = ((hour - 6.2 + 36) % 24) - 12;
  const dawn = Math.exp(-(fromDawn ** 2) / 4);
  const dusk = Math.exp(-((hour - 19.8) ** 2) / 9);
  const fromMidnight = ((hour + 12) % 24) - 12;
  const night = Math.exp(-(fromMidnight ** 2) / 14) * 0.72;
  return Math.max(0.12, dawn, dusk * 0.5, night);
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
  lamps: lighting.PointLights,
  eye: Injectable,
  weather: TgpuBuffer<typeof Weather> & UniformFlag & StorageFlag,
  shade: {
    /** The share of sunlight that reaches a point of the land past the land itself. */
    readonly sunlit: shading.SunShadowHook;
    /** The same for a point of the air, more cheaply. */
    readonly sunAt: (position: d.v3f) => number;
    /** The share of the sun the clouds overhead let through to a point. */
    readonly cloudAt: (position: d.v3f) => number;
    /** The same for a point of the air the volume fills. Default `cloudAt`. */
    readonly airCloudAt?: (position: d.v3f) => number;
    /** How much of the sky a point of the air near the eye sees, 1 further out. */
    readonly skyAt: (position: d.v3f) => number;
    /** Optional 4-channel shelter info `(open, canopy, bounce, enclosed)` at a point of the air. */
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

  /** The share of the sunlight the sunlit air scatters towards the eye along a direction, over its haze's light. */
  const scatterOf = (direction: d.v3f) => {
    'use gpu';
    return GLOW * std.pow(std.saturate(std.dot(direction, shading.towardsSun())), NARROW);
  };

  const glowOf = (scattered: number) => {
    'use gpu';
    const settings = shading.settings();
    return settings.sunColor * (settings.sunIntensity * scattered);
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
  // far adds under the land's and the clouds' shadows, and the sun's glow from it. Two take turns
  // by the frame's number, each frame's filled from the other's, the last frame's
  const volumeOf = () => root.createTexture({ size: [...FROXELS], dimension: '3d', format: 'rgba16float' }).$usage('storage', 'sampled');
  const volumes = [volumeOf(), volumeOf()] as const;
  const even = volumes[0].createView(d.texture3d(d.f32));
  const odd = volumes[1].createView(d.texture3d(d.f32));
  const fills = [root.createBindGroup(fillLayout, { gathering: volumes[0], last: volumes[1] }), root.createBindGroup(fillLayout, { gathering: volumes[1], last: volumes[0] })] as const;
  /** The volume this frame's number fills. */
  let filled: 0 | 1 = 0;
  const clamped = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** The volume at a place, from 0 to 1 each way, as this frame filled it. */
  const airAt = (at: d.v3f) => {
    'use gpu';
    if ((held.$.frame & 1) === 0) return std.textureSampleLevel(even.$, clamped.$, at, 0);
    return std.textureSampleLevel(odd.$, clamped.$, at, 0);
  };

  /** How thick the air is at a height, per cell: the haze by colour, and the mist. */
  const thickness = (height: number) => {
    'use gpu';
    const haze = HAZE * std.exp(-(std.max(height, SEA) - SEA) / THINS);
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
    const haze = HAZE * (distance * thicknessBetween(height, to, d.f32(THINS)));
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
   * The air between the eye and a distance along the ray in `direction` through a place on the
   * screen: the light it adds from the volume, and past its last slice from the same haze
   * analytically, and the light it lets through integrated exactly over the haze's and the mist's
   * heights.
   */
  const airAlong = (uv: d.v2f, length: number, direction: d.v3f) => {
    'use gpu';
    const distance = std.max(length, 0);
    const view = cameras.current.$;
    const height = view.position.y;
    const to = height + direction.y * distance;
    let depth = d.vec4f(HAZE * (distance * thicknessBetween(height, to, d.f32(THINS))), 0);
    // The mist pools low: a ray that stays high over it meets too little to show
    if (std.min(height, to) < SEA + MIST_TOP) depth.w = MIST * held.$.mist * distance * thicknessBetween(height, to, d.f32(POOLS));
    const through = std.exp(std.neg(opticalDepth(depth)));
    // Read between the slices, up to half a slice nearer or farther a pixel and a frame; the last
    // slice holds the glow, so the woods' air stops at the one before it
    randf.seed3(d.vec3f(uv, d.f32(held.$.frame % 4096)));
    const index = (std.log(std.max(distance, SLICES[0]) / SLICES[0]) / RATIO) * (FROXELS[2] - 1) + randf.sample() - 0.5;
    const sampled = airAt(d.vec3f(uv, (std.clamp(index, 0, FROXELS[2] - 1) + 0.5) / FROXELS[2]));
    const near = std.min(distance / SLICES[0], 1);
    let added = sampled.xyz * near;
    const passed = through * std.mix(1, std.select(sampled.w, 1, index > FROXELS[2] - 2), near);
    // The mist pools within a few cells of the low ground, too thin for the volume's slices, so
    // its light adds here over the ray's exact mist, lit as the sun reaches where the ray ends;
    // a ray through less than a pixel can show of it skips it, and a little more fades it in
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

  /** The sun's glow in the air the volume holds along a direction, as a share of the sunlight. */
  const glowAlong = (direction: d.v3f) => {
    'use gpu';
    const uv = screenOf(cameras.current.$.position + direction * 1000);
    return airAt(d.vec3f(uv, (FROXELS[2] - 0.5) / FROXELS[2])).w;
  };

  // The air in front of a point, and near the farthest level's edge the air under the horizon
  // that lies beyond it, from any height
  const air = (point: shading.Point) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const edge = std.smoothstep(EDGE[0], EDGE[1], std.max(std.abs(point.position.x - eye.x), std.abs(point.position.z - eye.z)));
    // Each side of the edge's band needs only one of the two airs
    if (edge >= 1) return shading.Air({ added: airUnder(std.neg(point.view)), through: d.vec3f() });
    const off = point.position - eye;
    const distance = std.length(off);
    const along = airAlong(screenOf(point.position), distance, off / std.max(distance, 1e-6));
    if (edge <= 0) return shading.Air(along);
    return shading.Air({ added: std.mix(along.added, airUnder(std.neg(point.view)), edge), through: along.through * (1 - edge) });
  };

  // The sky's light, and the sun's off the land around: the bake lights its plain ground under
  // the horizon, so the land adds its own colour over that, a surface's own standing in for the
  // ground's, or snow's over the snow line, where snowfields light the rock between them.
  // Sheltered air gets less of it, as it gets less of the sky
  const ambient = (material: shading.Material, point: shading.Point) => {
    'use gpu';
    const air = shading.settings();
    const sunlit = air.sunColor * (air.sunIntensity * std.max(shading.towardsSun().y, 0));
    const below = 0.5 - 0.5 * point.normal.y;
    const snowfield = std.smoothstep(SNOW.line - 80, SNOW.line + 40, point.position.y);
    const ground = std.mix(material.color, SNOWFIELD, snowfield);
    const bounce = sunlit * (ground - BAKED_GROUND) * (std.mix(BOUNCE, 1, snowfield) * below * material.occlusion * (1 - bounceShare.$));
    // A big charge's burst lights everything round it for a moment, and its shock front raises a
    // band of dust off the land as it runs out, lit by the sun and the sky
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
  // The sky's light on the high sheet and on the low banks is the same along every ray, so it is
  // worked out once each time the sky is baked rather than at every pixel that shows them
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

  /** Where a point lay on the last frame's screen, and how far a step along a direction moved it there, and the eye then. */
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
   * Fills the air's volume, a column of slices for each place on the screen, from the eye
   * outwards: each slice's haze, lit by the haze's light where the sun is hidden from it
   * by the land or the clouds and more where it reaches, glowing towards the sun, from a place
   * along the slice that moves each frame, blended into the last frame's volume where it held
   * the same place, unless the eye moved so far that it keeps none of it.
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
        // From an eye that stayed put, turned or not, a slice's far end lies as far as it did
        const stayed = moved <= 1e-4;
        const step = std.fract(d.f32(held.$.frame % 4096) * GOLDEN_STEP);
        randf.seed2(d.vec2f(id.xy));
        // The ray on the last frame's screen, along which each slice's end lies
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

          // Beyond 67 cells (`38 * sqrt(3) ≈ 65.8`), `fieldIn` is strictly 0 so shelter channels are `(1, 0, 0, 0)`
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
            // The far end of the slice where the last frame's volume held it, the glow's slice
            // apart from the woods' air before it
            const clip = clipFrom + clipAlong * to;
            const screen = d.vec2f(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            let index = d.f32(slice);
            if (!stayed) index = (std.log(std.max(std.distance(ray.origin + ray.direction * to, before), SLICES[0]) / SLICES[0]) / RATIO) * (FROXELS[2] - 1);
            if (clip.w > 0 && std.max(std.abs(screen.x - 0.5), std.abs(screen.y - 0.5)) <= 0.5 && index <= FROXELS[2] - 1) {
              const layer = std.select(std.min(index, FROXELS[2] - 2), d.f32(FROXELS[2] - 1), final);
              const then = std.textureSampleLevel(fillLayout.$.last, clamped.$, d.vec3f(screen, (layer + 0.5) / FROXELS[2]), 0);
              stored = std.mix(then, now, fresh);
            }
          }
          std.textureStore(fillLayout.$.gathering, d.vec3u(id.xy, d.u32(slice)), stored);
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
    // Under the horizon the sky is the air the far land fades into
    const backdrop = std.select(environment.backdrop(direction), airUnder(direction), direction.y < 0.02);
    const settings = shading.settings();
    const glow = settings.sunColor * (settings.sunIntensity * SKY_GLOW * glowAlong(direction));
    return backdrop + environment.sunDisc(direction, 30 * (1 + (MOON_DISC - 1) * held.$.night)) + stars + glow;
  };

  let hour: number = HOURS[2];
  let baked = Number.NaN;
  /** How many times the light has jumped: the hour set, or the sun handing the light to the moon or back. */
  let jumps = 0;
  let sunUp: boolean | undefined;
  /** Whether the air's volume this frame takes none of the last frame's, as after a jump; the generation it last did so for. */
  const whole = root.createUniform(d.f32, 0);
  let wholeNow = 0;
  let warmAt = -1;
  const rebake = clock.cadence({ hz: 5 });

  /**
   * The sunlight's colour costs tens of microseconds on the CPU, so the light blends between its
   * colours a `TINT` of an hour apart: the colour at the start of the hour's step, at its end, and
   * at the next step's end, found on a frame half way through. Under `SHARP`, where it turns fast
   * to black at the horizon, it is found every frame.
   */
  const tints = { step: Number.NaN, from: d.vec3f(), to: d.vec3f(), next: undefined as d.v3f | undefined, tint: d.vec3f() };
  const sunlight = { sunDirection: d.vec3f(), sunColor: d.vec3f(), sunIntensity: SUN };
  const moonlight = { sunDirection: d.vec3f(), sunColor: MOON_COLOR, sunIntensity: 0 };
  const weathered: Atmosphere = { night: 0, mist: 0, frame: 0, heapSun: d.vec3f(), sheetSun: d.vec3f(), beams: 1 };
  /** The direction towards the light as the last update placed it. */
  let lightTowards = d.vec3f(0, 1, 0);

  /**
   * The sunlight on what sees the sun go at `set`, with the sun at `height` under `SHARP`: the
   * land's fade from `SHARP` to `SUNDOWN`, drawn out to end at `set`.
   */
  function settingOf(height: number, set: number) {
    const y = SHARP + ((height - SHARP) * (SHARP - SUNDOWN)) / (SHARP - set);
    if (y <= SUNDOWN) return d.vec3f();
    const grazing = Math.max(y, GRAZING);
    return environment.sunColor(d.vec3f(Math.sqrt(1 - grazing * grazing), grazing, 0)).mul(std.smoothstep(SUNDOWN, SHARP, y));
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
      // The jump is this one, whichever light the new hour has
      jumps++;
      sunUp = undefined;
    },
    /** How many times the light has jumped, which the scene's generation counts. */
    get jumps() {
      return jumps;
    },

    /** Jumps to the next of dawn, noon, golden hour and night, and names it. */
    skip() {
      const next = Math.max(0, HOURS.findIndex((at) => at > hour + 0.01));
      this.hour = HOURS[next]!;
      return TIMES[next]!;
    },

    /** Moves the day on by the frame's time, and bakes the sky again when its light has moved. */
    update(frame: Frame) {
      hour = (hour + (frame.dt * 24) / DAY) % 24;
      const sun = sunAt(hour);
      if (sunUp !== undefined && sun.y > DUSK !== sunUp) jumps++;
      sunUp = sun.y > DUSK;
      if (sun.y > DUSK) {
        // The clouds take the land's sunlight, until around sunset each loses it in its own time
        const day = sun.y >= SHARP;
        sunlight.sunColor = day ? sunlightOf() : settingOf(sun.y, SUNDOWN);
        weathered.heapSun = day ? sunlight.sunColor : settingOf(sun.y, HEAPS_SET);
        weathered.sheetSun = day ? sunlight.sunColor : settingOf(sun.y, SHEET_SET);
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

    /**
     * Fills the air's volume for the frame, after the shadow's layers and before what the air lies
     * over: whole, keeping none of the last frame's, on the first frame of a `generation`.
     */
    record(frame: Frame, generation: number) {
      const fresh = warmAt < generation ? 1 : 0;
      warmAt = generation;
      if (fresh !== wholeNow) whole.write((wholeNow = fresh));
      // The volume the frame's number fills, as the passes that read it pick it
      filled = (weathered.frame & 1) as 0 | 1;
      const pass = frame.encoder.beginComputePass();
      fillAir.with(fills[filled]).with(pass).dispatchWorkgroups(FROXELS[0] / 8, Math.ceil(FROXELS[1] / 8));
      pass.end();
    },

    initAsync: () => Promise.all([sky.initAsync(), light.initAsync(), fillAir.initAsync(), lightSheet.initAsync()]),

    /** The air's volume as the last frame filled it, for tests. */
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
