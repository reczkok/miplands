import { baker, bindings, cameras, environment, history, shading, type Frame } from '@typegpu/kit';
import { perlin2d, perlin3d, randf } from '@typegpu/noise';
import { d, std, tgpu, type Configurable, type TgpuBindGroup, type TgpuRoot, type TgpuTexture, type TgpuUniform } from 'typegpu';

/**
 * The cloud slab: its base, over the treeline, and its top, under the tall summits, so cloud
 * wraps the ranges' flanks and their horns stand clear.
 */
export const BASE = 900;
export const TOP = 1300;
/** How far the clouds drift a second. */
const DRIFT = d.vec2f(7, 3);
/** The baked cover's side, in texels and in cells, and how far from its centre the eye may stray. */
const COVER_TEXELS = 2048;
const COVER_SPAN = 40000;
const COVER_STRAY = 4000;
/**
 * The detail that frays the heaps: a tileable 3D noise baked once, its side in texels, the cells
 * one tile spans, and the noise's cells across a tile.
 */
const DETAIL = { texels: 64, cells: 700, period: 8 } as const;
/** How thick full cloud is: light fades by e over this many cells' worth of `EXTINCTION`. */
export const EXTINCTION = 0.035;
/** The march: steps along a pixel's ray through the slab, and how far it looks at most. */
const STEPS = 40;
const REACH = 30000;
/** The step towards the sun from each sample through the frayed cloud, which shades its folds. */
const FOLD = 12;
/**
 * The sunlight's cache: its side in texels over the cover's span, the heights through the slab
 * whose optical depth to the sun each texel holds, one a channel from the base up, the steps
 * between two heights, and the frames over which a rebuild spreads its rows.
 */
const SUNWARD = { texels: 1536, levels: 4, steps: 12, phases: 16 } as const;
/** The share of sunlight that leaves the cloud after many scatterings, as a white matte surface gives it back. */
const MANY = 0.95 / Math.PI;
/** The heap under which the sky is open. */
const CLEAR = 0.3;
/** How quickly cloud thickens in from its edge: full at this share of the shape's depth. */
const EDGE = 4;

/** The cosine of the turn of the light that throws away what was built or kept along it. */
const TURNED = Math.cos((2 * Math.PI) / 180);

/** The cover a heap gives, from 0 to 1. */
const coverOf = (heap: number) => {
  'use gpu';
  return std.smoothstep(CLEAR, CLEAR + 0.3, heap);
};
/** The distance a pixel with no land behind it records, past any cloud. */
const OPEN = 1e7;
/**
 * The cover's centre in the drifting air, and the sky's state beside it: one uniform, written by
 * both, since the land's pipelines bind as many uniform buffers as WebGPU guarantees.
 */
export const Weather = d.struct({
  centre: d.vec2f,
  /** How far the night has come, from 0 by day to 1. */
  night: d.f32,
  /** How thick the low mist lies, from 0 to 1: most at dawn, least at noon. */
  mist: d.f32,
  /** Towards the light, the sun's or the moon's, which the sunlight's cache was built along. */
  sun: d.vec3f,
});

/**
 * Creates the cloud field: the cover over the land, baked around a point of the drifting air
 * since noise is too dear for every sample that reads it, a vertical profile that heaps the
 * thicker cover higher, and a small baked detail that frays it. The sky, the land's shadows and
 * the air all read this one field.
 */
export function create(root: TgpuRoot, time: TgpuUniform<d.F32>) {
  const heaps = root.createTexture({ size: [COVER_TEXELS, COVER_TEXELS], format: 'rgba8unorm' }).$usage('storage', 'sampled');
  const heapsView = heaps.createView(d.texture2d(d.f32));
  const detail = root
    .createTexture({ size: [DETAIL.texels, DETAIL.texels, DETAIL.texels], dimension: '3d', format: 'rgba8unorm' })
    .$usage('storage', 'sampled');
  const detailView = detail.createView(d.texture3d(d.f32));
  const detailWrite = detail.createView(d.textureStorage3d('rgba8unorm', 'write-only'));
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat' });
  const weather = root.createUniform(Weather);
  const placed = [Number.NaN, Number.NaN];
  const sunward = root.createTexture({ size: [SUNWARD.texels, SUNWARD.texels], format: 'rgba16float' }).$usage('storage', 'sampled');
  const sunwardView = sunward.createView(d.texture2d(d.f32));
  const sunwardWrite = sunward.createView(d.textureStorage2d('rgba16float', 'write-only'));
  /** The rows this frame rebuilds of the sunlight's cache: every `x`th, from row `y`. */
  const rows = root.createUniform(d.vec2u);
  const built = { sun: [0, 0, 0], phase: 0 };
  const gradients = perlin3d.staticCache({ root, size: d.vec3u(DETAIL.period, DETAIL.period, DETAIL.period) });

  const baking = baker.create(root, heaps, {
    texel: (uv) => {
      'use gpu';
      const air = weather.$.centre + (uv - 0.5) * COVER_SPAN;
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

  // Folded noise in three octaves, each repeating within the tile
  const bakeDetail = root.pipe(gradients.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [4, 4, 4], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= DETAIL.texels || id.y >= DETAIL.texels || id.z >= DETAIL.texels) return;
      const at = ((d.vec3f(id) + 0.5) / DETAIL.texels) * DETAIL.period;
      let folded = d.f32(0);
      let weight = d.f32(0.55);
      let scale = d.f32(1);
      for (let octave = 0; octave < 3; octave++) {
        folded += std.abs(perlin3d.sample(at * scale)) * weight;
        scale *= 2;
        weight *= 0.5;
      }
      std.textureStore(detailWrite.$, id, d.vec4f(std.saturate(folded * 1.6), 0, 0, 1));
    }),
  });
  let detailed = false;

  /** The heaps over a column of the drifting air: under `CLEAR` open sky, over it cloud, heaping higher the further over. */
  const heapOver = (air: d.v2f) => {
    'use gpu';
    const uv = (air - weather.$.centre) / COVER_SPAN + 0.5;
    const heap = std.textureSampleLevel(heapsView.$, smooth.$, uv, 0).x;
    return heap * std.saturate(5 - std.length(uv - 0.5) * 10);
  };

  /** The heaps over a column of the land, where the drift has carried them. */
  const heapAt = (xz: d.v2f) => {
    'use gpu';
    return heapOver(xz + DRIFT * time.$);
  };

  /** How much of the sky is cloud over a column, from 0 to 1: drifting heaps, with gaps of sky. */
  const coverAt = (xz: d.v2f) => {
    'use gpu';
    return coverOf(heapAt(xz));
  };

  /** The share of the slab's height, from its base, that a heap fills: a dome over its middle. */
  const filledBy = (heap: number) => {
    'use gpu';
    return std.saturate((heap - CLEAR) / 0.55);
  };

  /** Cloud's thickness at a height under a heap, with a flat base and a rounded top. */
  const shapeOf = (heap: number, y: number) => {
    'use gpu';
    const height = (y - BASE) / (TOP - BASE);
    const top = filledBy(heap);
    const dome = std.saturate(1 - (height * height) / std.max(top * top, 1e-4));
    return coverOf(heap) * std.smoothstep(0, 0.2, height) * std.sqrt(dome);
  };

  /** Cloud's thickness at a point from the heaps alone. */
  const shapeAt = (position: d.v3f) => {
    'use gpu';
    return shapeOf(heapAt(position.xz), position.y);
  };

  /** Cloud's thickness at a point, its shape frayed by the detail where it thins. */
  const densityAt = (position: d.v3f) => {
    'use gpu';
    const shape = shapeAt(position);
    if (shape <= 0.001) return d.f32(0);
    const drifted = position + d.vec3f(DRIFT.x, 0, DRIFT.y) * time.$;
    const coarse = std.textureSampleLevel(detailView.$, smooth.$, drifted / DETAIL.cells, 0).x;
    const fine = std.textureSampleLevel(detailView.$, smooth.$, drifted / (DETAIL.cells / 5), 0).x;
    const fray = std.mix(coarse, fine, 0.3);
    // Cloud thickens over a short way in from its frayed edge, which keeps the edge crisp
    return std.saturate(((shape - fray * 0.42) / (1 - fray * 0.42)) * EDGE);
  };

  /** How far sideways the light's ray runs for each cell it climbs. */
  const slantOf = (sun: d.v3f) => {
    'use gpu';
    return sun.xz / std.max(sun.y, 0.05);
  };

  /**
   * Cloud's thickness under a heap summed between two heights, exactly over its dome, whose edge
   * at the top a few samples would miss: the area under `√(1 - h²/t²)` is `t/2 · (u√(1 - u²) + asin u)`.
   */
  const riseThrough = (heap: number, from: number, to: number) => {
    'use gpu';
    const top = std.max(filledBy(heap), 1e-3);
    const low = std.saturate((from - BASE) / (TOP - BASE) / top);
    const high = std.saturate((to - BASE) / (TOP - BASE) / top);
    const area = high * std.sqrt(1 - high * high) + std.asin(high) - low * std.sqrt(1 - low * low) - std.asin(low);
    const ramp = std.smoothstep(0, 0.2, ((from + to) * 0.5 - BASE) / (TOP - BASE));
    return coverOf(heap) * ramp * area * 0.5 * top * (TOP - BASE);
  };

  /** The height of one of the sunlight cache's levels. */
  const levelHeight = (level: number) => {
    'use gpu';
    return BASE + ((TOP - BASE) * level) / SUNWARD.levels;
  };

  /**
   * The sunlight's cache where the light's ray through a point crosses the slab's base, in the
   * drifting air: the optical depth from each level up, and the point's place between the levels.
   */
  const sunwardAt = (position: d.v3f) => {
    'use gpu';
    const air = position.xz + DRIFT * time.$ - slantOf(weather.$.sun) * (position.y - BASE);
    return std.textureSampleLevel(sunwardView.$, smooth.$, (air - weather.$.centre) / COVER_SPAN + 0.5, 0);
  };

  /** The level of the sunlight's cache a point lies at, from 0 at the base to `SUNWARD.levels` at the top. */
  const levelOf = (position: d.v3f) => {
    'use gpu';
    return std.saturate((position.y - BASE) / (TOP - BASE)) * SUNWARD.levels;
  };

  /** One level's share of a depth read at a level, as a blend between the two around it. */
  const sharesAt = (level: number) => {
    'use gpu';
    return std.saturate(1 - std.abs(d.vec4f(level) - d.vec4f(0, 1, 2, 3)));
  };

  /**
   * The clouds' optical depth along the light from a point, exactly enough to light cloud: a point
   * below the slab reads the whole column its ray crosses. The depth bends too much between levels
   * at the flat bases and the domed tops to blend, so one inside counts from both levels around
   * it, up to the one above and down from the one below, and blends those, which meet the cache
   * at each level without a seam.
   */
  const sunDepthAt = (position: d.v3f) => {
    'use gpu';
    const level = levelOf(position);
    const depths = sunwardAt(position);
    const below = std.min(std.floor(level), SUNWARD.levels - 1);
    const fromBelow = std.dot(depths, sharesAt(below));
    if (position.y <= BASE || position.y >= TOP) return fromBelow;
    const fromAbove = std.dot(depths, sharesAt(below + 1));
    const slant = slantOf(weather.$.sun);
    const low = levelHeight(below);
    const high = levelHeight(below + 1);
    const heap = heapAt(position.xz + slant * ((low + high) * 0.5 - position.y));
    const along = std.length(d.vec3f(slant.x, 1, slant.y)) * EXTINCTION;
    const up = fromAbove + riseThrough(heap, position.y, high) * along;
    const down = std.max(fromBelow - riseThrough(heap, low, position.y) * along, fromAbove);
    return std.mix(down, up, level - below);
  };

  /**
   * The share of sunlight the clouds let through to the land and the air, from the cache's levels
   * blended, with the light scattered on through thick cloud, which keeps the shade under a bank
   * from going black.
   */
  const shadowAt = (position: d.v3f) => {
    'use gpu';
    const depth = std.dot(sunwardAt(position), sharesAt(levelOf(position)));
    return std.max(std.exp(-depth), std.exp(-depth * 0.25) * 0.25);
  };

  /** The optical depth the light gathers through one band of the slab, between two levels, along a ray crossing the base at `air`. */
  const bandDepth = (air: d.v2f, slant: d.v2f, band: number) => {
    'use gpu';
    const from = levelHeight(band);
    // A low light's ray runs far through each band, and needs more steps to cross its heaps
    const steps = std.min(std.ceil(2 + std.length(slant) * 2), SUNWARD.steps);
    const climb = (levelHeight(band + 1) - from) / steps;
    const length = climb * std.length(d.vec3f(slant.x, 1, slant.y)) * EXTINCTION;
    let depth = d.f32(0);
    for (let step = d.f32(0); step < steps; step += 1) {
      const y = from + climb * (step + 0.5);
      depth += shapeOf(heapOver(air + slant * (y - BASE)), y) * length;
    }
    return depth;
  };

  // Each texel integrates its ray down through the slab and keeps the depth at each height
  const buildSunward = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const texel = d.vec2u(id.x, id.y * rows.$.x + rows.$.y);
      if (texel.x >= SUNWARD.texels || texel.y >= SUNWARD.texels) return;
      const air = weather.$.centre + ((d.vec2f(texel) + 0.5) / SUNWARD.texels - 0.5) * COVER_SPAN;
      const slant = slantOf(weather.$.sun);
      const w = bandDepth(air, slant, 3);
      const z = w + bandDepth(air, slant, 2);
      const y = z + bandDepth(air, slant, 1);
      const x = y + bandDepth(air, slant, 0);
      std.textureStore(sunwardWrite.$, texel, d.vec4f(x, y, z, w));
    }),
  });

  /**
   * The clouds a ray from a point meets, flattened onto the slab's base, as light and cover: what
   * the sea mirrors, softened since a reflection rarely needs more.
   */
  const mirrored = (from: d.v3f, direction: d.v3f) => {
    'use gpu';
    if (direction.y < 0.012 || from.y > BASE) return d.vec4f();
    const reach = (BASE - from.y) / direction.y;
    const cover = coverAt(from.xz + direction.xz * reach);
    if (cover <= 0) return d.vec4f();
    const air = shading.settings();
    const sun = shading.towardsSun();
    const sunlit = air.sunColor * (air.sunIntensity * 0.12 * (1 - cover * 0.6) * std.max(sun.y, 0));
    const skylit = environment.irradiance(d.vec3f(0, -1, 0)) * 0.5 + environment.irradiance(d.vec3f(0, 1, 0)) * 0.2;
    return d.vec4f(sunlit + skylit, std.sqrt(cover) * std.exp(-reach / 14000));
  };

  return {
    coverAt,
    densityAt,
    shapeAt,
    sunDepthAt,
    shadowAt,
    mirrored,
    weather,

    /**
     * Bakes the detail once, and the cover again once the eye, in the drifting air, strays far
     * from its centre; and rebuilds a share of the sunlight's cache along the light, all of it
     * after a new cover or a turn of the light the shares would show.
     */
    update(frame: Frame, eye: readonly number[], sun: readonly number[]) {
      if (!detailed) {
        const pass = frame.encoder.beginComputePass();
        bakeDetail.with(pass).dispatchWorkgroups(DETAIL.texels / 4, DETAIL.texels / 4, DETAIL.texels / 4);
        pass.end();
        detailed = true;
      }
      const x = eye[0]! + DRIFT.x * frame.time;
      const z = eye[2]! + DRIFT.y * frame.time;
      let whole = sun[0]! * built.sun[0]! + sun[1]! * built.sun[1]! + sun[2]! * built.sun[2]! < TURNED;
      if (!(Math.hypot(x - placed[0]!, z - placed[1]!) < COVER_STRAY)) {
        placed.splice(0, 2, x, z);
        weather.patch({ centre: d.vec2f(x, z) });
        baking.record(frame.encoder);
        whole = true;
      }
      if (whole) built.sun.splice(0, 3, ...sun);
      weather.patch({ sun: d.vec3f(sun[0]!, sun[1]!, sun[2]!) });
      const every = whole ? 1 : SUNWARD.phases;
      built.phase = (built.phase + 1) % SUNWARD.phases;
      rows.write(d.vec2u(every, whole ? 0 : built.phase));
      const pass = frame.encoder.beginComputePass();
      buildSunward.with(pass).dispatchWorkgroups(SUNWARD.texels / 8, SUNWARD.texels / 8 / every);
      pass.end();
    },

    initAsync: () => Promise.all([baking.initAsync(), bakeDetail.initAsync(), buildSunward.initAsync()]),

    destroy() {
      heaps.destroy();
      detail.destroy();
      sunward.destroy();
      gradients.destroy();
    },
  };
}

export type Clouds = ReturnType<typeof create>;

/** The land's depth the march reads, and the cloud's light and the distance each low pixel marched to. */
const marching = tgpu.bindGroupLayout({
  depth: { texture: d.textureDepth2d() },
  light: { storageTexture: d.textureStorage2d('rgba16float', 'write-only') },
  far: { storageTexture: d.textureStorage2d('r32float', 'write-only') },
  /**
   * The clouds as last frame kept them, and where this frame keeps them for the next: their
   * light and cover, and how far off the cloud and the land behind it lay.
   */
  kept: { texture: d.texture2d(d.f32) },
  keep: { storageTexture: d.textureStorage2d('rgba16float', 'write-only') },
  keptDepth: { texture: d.texture2d(d.f32), sampleType: 'unfilterable-float' },
  keepDepth: { storageTexture: d.textureStorage2d('rg32float', 'write-only') },
});
/** The march's results as the composite reads them. */
const marched = bindings.layout({
  light: { texture: d.texture2d(d.f32) },
  far: { texture: d.texture2d(d.f32), sampleType: 'unfilterable-float' },
});
const Sizes = d.struct({
  low: d.vec2u,
  drawn: d.vec2f,
  frame: d.u32,
  /** The seconds since last frame, which the clouds drifted over. */
  dt: d.f32,
  /** Whether last frame's clouds no longer stand for this frame's: after a resize, a jump or a change of light. */
  reset: d.u32,
});
/** The side of the march's workgroups. */
const TILE = 8;
/** How many full pixels a low one spans along each side, as the cloud targets' `scale` gives it. */
export const SHRINK = 4;
/** The share of each frame's march in what the layer keeps, where last frame's clouds are on the screen. */
const FRESH = 0.2;
/** How far the eye moves in a frame, in cells, that throws away last frame's clouds. */
const JUMP = 40;

/**
 * A texture read through a Catmull–Rom filter in five bilinear taps, which keeps the detail a
 * history resampled every frame would lose to bilinear blur.
 */
const sharplyAt = (texture: d.texture2d<d.F32>, filter: d.sampler, uv: d.v2f) => {
  'use gpu';
  const size = d.vec2f(std.textureDimensions(texture));
  const at = uv * size;
  const centre = std.floor(at - 0.5) + 0.5;
  const f = at - centre;
  const w0 = f * (-0.5 + f * (1 - 0.5 * f));
  const w1 = 1 + f * f * (-2.5 + 1.5 * f);
  const w2 = f * (0.5 + f * (2 - 1.5 * f));
  const w3 = f * f * (-0.5 + 0.5 * f);
  const w12 = w1 + w2;
  const middle = (centre + w2 / w12) / size;
  const before = (centre - 1) / size;
  const after = (centre + 2) / size;
  const sum =
    std.textureSampleLevel(texture, filter, d.vec2f(middle.x, before.y), 0) * (w12.x * w0.y) +
    std.textureSampleLevel(texture, filter, d.vec2f(before.x, middle.y), 0) * (w0.x * w12.y) +
    std.textureSampleLevel(texture, filter, middle, 0) * (w12.x * w12.y) +
    std.textureSampleLevel(texture, filter, d.vec2f(after.x, middle.y), 0) * (w3.x * w12.y) +
    std.textureSampleLevel(texture, filter, d.vec2f(middle.x, after.y), 0) * (w12.x * w3.y);
  const weight = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return std.max(sum / weight, d.vec4f());
};

/** Where a point was in clip space last frame, by the camera as it was then. */
const previousClip = history.previously((point: d.v3f) => {
  'use gpu';
  return cameras.current.$.viewProjection * d.vec4f(point, 1);
});

/** How far a point lay from the eye last frame. */
const previousDistance = history.previously((point: d.v3f) => {
  'use gpu';
  return std.length(point - cameras.current.$.position);
});

/** Whether two distances are the same surface's within a share of the nearer. */
const agree = (a: number, b: number, share: number) => {
  'use gpu';
  return std.abs(a - b) <= share * std.max(std.min(a, b), 1);
};

/** How far the land a depth holds lies along the ray through a place on the screen, or `OPEN` for the sky. */
const landAlong = (uv: d.v2f, depth: number) => {
  'use gpu';
  const view = cameras.current.$;
  const ray = cameras.rayOf(view, d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2));
  return std.select(cameras.distanceOf(view, depth) / std.dot(ray.direction, cameras.forwardOf(view)), d.f32(OPEN), depth >= 1);
};

/** Two lobes of Henyey–Greenstein: a strong forward glow and a little back light. */
const phaseOf = (cosine: number) => {
  'use gpu';
  const forward = (1 - 0.36) / std.pow(1 + 0.36 - 1.2 * cosine, 1.5);
  const back = (1 - 0.0625) / std.pow(1 + 0.0625 + 0.5 * cosine, 1.5);
  return (forward * 0.75 + back * 0.25) / (4 * Math.PI);
};

/** What `layer` reads of the scene: its targets, the fills its march needs, and the air in front of a cloud. */
export interface Scene {
  readonly targets: () => {
    depth: TgpuTexture;
    light: TgpuTexture;
    far: TgpuTexture;
    kept: readonly [TgpuTexture, TgpuTexture];
    keptDepth: readonly [TgpuTexture, TgpuTexture];
  };
  readonly regions: { low: { width: number; height: number }; drawn: { width: number; height: number } };
  readonly fills: (cfg: Configurable) => Configurable;
  /** The air between the eye and a distance along a pixel's ray, by its place on the screen. */
  readonly airAlong: (uv: d.v2f, distance: number) => shading.Air;
}

/**
 * Creates the cloud layer: a march through the slab at a quarter of the picture's width and height,
 * from a start that moves each frame, with a few steps towards the sun from each sample, to the
 * land each low pixel finds; and the composite that lays it over the full picture by picking the
 * low pixels whose land lies at the depth of each full one.
 */
export function layer(root: TgpuRoot, clouds: Clouds, scene: Scene) {
  const sizes = root.createUniform(Sizes);
  const edges = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const results = () => scene.targets();
  const part = marched.bind(
    { light: results().light as never, far: results().far as never },
    { unshared: 'The composite reads the march: give the layer\'s `part` to the pass as `shared`.' },
  );
  let groups: { textures: object; pair: readonly [TgpuBindGroup, TgpuBindGroup] } | undefined;
  /** The eye and the light last frame, to tell a jump from a move. */
  const seen = { eye: [Number.NaN, 0, 0], sun: [0, 1, 0] };

  const march = root.pipe(scene.fills).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [TILE, TILE], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      // One column and row past the drawn region, which the composite's taps reach at its far edges
      const size = std.min(sizes.$.low + 1, std.textureDimensions(marching.$.far));
      if (id.x >= size.x || id.y >= size.y) return;
      const view = cameras.current.$;
      const full = std.min((d.vec2f(id.xy) + 0.5) * SHRINK, sizes.$.drawn - 0.5);
      const uv = full / sizes.$.drawn;
      const ray = cameras.rayOf(view, d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2));
      const pixel = d.vec2i(std.min(full, d.vec2f(std.textureDimensions(marching.$.depth)) - 1));
      const land = landAlong(uv, std.textureLoad(marching.$.depth, pixel, 0));

      // Where the ray runs through the slab, short of the land
      const rise = ray.direction.y;
      const flat = std.abs(rise) < 1e-5;
      const toBase = (BASE - ray.origin.y) / std.select(rise, d.f32(1e-5), flat);
      const toTop = (TOP - ray.origin.y) / std.select(rise, d.f32(1e-5), flat);
      let near = std.max(std.min(toBase, toTop), 0);
      let far = std.min(std.min(std.max(toBase, toTop), REACH), land);
      if (flat) {
        const within = ray.origin.y > BASE && ray.origin.y < TOP;
        near = 0;
        far = std.select(d.f32(0), std.min(REACH, land), within);
      }

      let light = d.vec3f();
      let through = d.f32(1);
      let weighted = d.f32(0);
      let weights = d.f32(0);
      if (far > near) {
        const sun = shading.towardsSun();
        const air = shading.settings();
        const sunlight = air.sunColor * air.sunIntensity;
        const phase = phaseOf(std.dot(ray.direction, sun));
        const above = environment.irradiance(d.vec3f(0, 1, 0));
        const below = environment.irradiance(d.vec3f(0, -1, 0));
        // Each pixel's start steps by the golden ratio a frame, so the few frames the history keeps
        // cover the step evenly
        randf.seed2(d.vec2f(id.xy));
        const start = std.fract(randf.sample() + d.f32(sizes.$.frame % 4096) * 0.618034);
        // Steps lengthen with distance, so near cloud, around an eye inside it, keeps its shape
        let was = near;
        for (let step = 0; step < STEPS; step++) {
          const u = (d.f32(step) + start) / STEPS;
          const at = near + (far - near) * u * u;
          const length = at - was;
          was = at;
          const point = ray.origin + ray.direction * at;
          const density = clouds.densityAt(point);
          if (density <= 0) continue;
          const folded = point + sun * FOLD;
          const depth = clouds.densityAt(folded) * FOLD * EXTINCTION + clouds.sunDepthAt(folded);
          // The direct beam scatters by the phase; light scattered many times reaches deeper and
          // leaves evenly, as off snow
          const lit = phase * std.exp(-depth) + MANY * std.exp(-depth * 0.4);
          const height = std.saturate((point.y - BASE) / (TOP - BASE));
          const ambient = std.mix(below * 0.35, above, height) * (1 / Math.PI);
          const source = sunlight * lit + ambient;
          const kept = std.exp(-density * EXTINCTION * length);
          const scattered = through * (1 - kept);
          light += source * scattered;
          weighted += at * scattered;
          weights += scattered;
          through *= kept;
          if (through < 0.01) break;
        }
      }
      const cloudy = weights > 1e-4;
      // The air between the eye and the cloud dims it and lays its own light over it
      const distance = std.select(std.max((near + far) * 0.5, 0), weighted / weights, cloudy);
      const between = scene.airAlong(uv, distance);
      const fresh = d.vec4f(light * between.through + between.added * (1 - through), through);

      // Last frame's clouds where this frame's were then: a cloud drifts against `DRIFT`, so the
      // cloud now at a point was a step of drift beyond it; the land holds still
      const landPoint = ray.origin + ray.direction * std.min(land, REACH);
      const cloudPoint = ray.origin + ray.direction * distance + d.vec3f(DRIFT.x, 0, DRIFT.y) * sizes.$.dt;
      const before = previousClip(std.select(landPoint, cloudPoint, cloudy));
      const then = d.vec2f((before.x / before.w) * 0.5 + 0.5, 0.5 - (before.y / before.w) * 0.5);
      const seen = before.w > 0 && then.x >= 0 && then.x <= 1 && then.y >= 0 && then.y <= 1;
      const texel = d.vec2i(std.clamp(then * d.vec2f(sizes.$.low), d.vec2f(), d.vec2f(sizes.$.low) - 1));
      const depths = std.textureLoad(marching.$.keptDepth, texel, 0).xy;
      // The same land lay there, and the same cloud where there was cloud then and now
      const landThen = std.select(previousDistance(landPoint), d.f32(OPEN), land >= OPEN);
      const sameLand = agree(depths.y, landThen, 0.05);
      const sameCloud = !cloudy || depths.x >= OPEN || agree(depths.x, previousDistance(cloudPoint), 0.5);
      const valid = sizes.$.reset === 0 && seen && sameLand && sameCloud;

      const scale = d.vec2f(sizes.$.low) / d.vec2f(std.textureDimensions(marching.$.kept));
      const kept = sharplyAt(marching.$.kept, edges.$, then * scale);
      // Each resampling of a moving history softens it, so a moving pixel trusts this frame more
      const moved = std.length((then - uv) * d.vec2f(sizes.$.low));
      const now = std.select(fresh, std.mix(kept, fresh, std.mix(FRESH, 0.5, std.saturate(moved * 0.5))), valid);
      std.textureStore(marching.$.light, id.xy, now);
      std.textureStore(marching.$.keep, id.xy, now);
      std.textureStore(marching.$.far, id.xy, d.vec4f(land, 0, 0, 0));
      std.textureStore(marching.$.keepDepth, id.xy, d.vec4f(std.select(d.f32(OPEN), distance, cloudy), land, 0, 0));
    }),
  });

  /**
   * The cloud over a pixel of the full picture whose land the depth `depth` holds: the low pixels
   * around it, weighted by how near their land lies to its own, so a silhouette keeps the cloud on
   * its own side.
   */
  const over = (pixel: d.v2f, uv: d.v2f, depth: number) => {
    'use gpu';
    const distance = landAlong(uv, depth);
    const low = pixel / SHRINK - 0.5;
    const corner = d.vec2i(std.floor(low));
    const blend = low - d.vec2f(corner);
    let sum = d.vec4f();
    let weights = d.f32(0);
    for (const y of tgpu.unroll([0, 1])) {
      for (const x of tgpu.unroll([0, 1])) {
        const at = std.clamp(corner + d.vec2i(x, y), d.vec2i(0), d.vec2i(std.textureDimensions(marched.$.far)) - 1);
        const there = std.textureLoad(marched.$.far, at, 0).x;
        const apart = std.abs(there - distance) / std.max(std.min(there, distance), 1);
        const bilinear = std.select(1 - blend.x, blend.x, x === 1) * std.select(1 - blend.y, blend.y, y === 1);
        const weight = (bilinear + 1e-3) / (1e-3 + apart * apart * 40);
        sum += std.textureLoad(marched.$.light, at, 0) * weight;
        weights += weight;
      }
    }
    return sum / weights;
  };

  return {
    part,
    over,

    /**
     * Marches the clouds over the land the scene drew, after the scene and before the composite.
     * Last frame's clouds stand for this frame's unless the eye or the light has jumped.
     */
    record(frame: Frame, eye: readonly number[], sun: readonly number[]) {
      const textures = results();
      let reset = Math.hypot(eye[0]! - seen.eye[0]!, eye[1]! - seen.eye[1]!, eye[2]! - seen.eye[2]!) > JUMP;
      reset ||= sun[0]! * seen.sun[0]! + sun[1]! * seen.sun[1]! + sun[2]! * seen.sun[2]! < TURNED;
      if (!groups || groups.textures !== textures.light) {
        const [a, b] = textures.kept;
        const [depthA, depthB] = textures.keptDepth;
        const bound = (kept: TgpuTexture, keep: TgpuTexture, keptDepth: TgpuTexture, keepDepth: TgpuTexture) =>
          root.createBindGroup(marching, {
            depth: textures.depth as never,
            light: textures.light as never,
            far: textures.far as never,
            kept: kept as never,
            keep: keep as never,
            keptDepth: keptDepth as never,
            keepDepth: keepDepth as never,
          });
        groups = { textures: textures.light, pair: [bound(a, b, depthA, depthB), bound(b, a, depthB, depthA)] };
        part.replace({ light: textures.light as never, far: textures.far as never });
        reset = true;
      }
      seen.eye.splice(0, 3, ...eye);
      seen.sun.splice(0, 3, ...sun);
      const { low, drawn } = scene.regions;
      sizes.write({
        low: d.vec2u(low.width, low.height),
        drawn: d.vec2f(drawn.width, drawn.height),
        frame: frame.index,
        dt: frame.dt,
        reset: reset ? 1 : 0,
      });
      const pass = frame.encoder.beginComputePass();
      march.with(pass).with(groups.pair[frame.index % 2]!).dispatchWorkgroups(Math.ceil(low.width / TILE), Math.ceil(low.height / TILE));
      pass.end();
    },

    initAsync: () => march.initAsync(),
  };
}

export type CloudLayer = ReturnType<typeof layer>;
