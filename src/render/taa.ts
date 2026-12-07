/*
 * Adapted from @typegpu/kit's `post/taa.ts` with Miplands-specific `rg11b10ufloat` history
 * and 5-tap mobile cross filtering.
 *
 * MIT License
 *
 * Copyright (c) 2026 Software Mansion <swmansion.com>
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of
 * this software and associated documentation files (the "Software"), to deal in
 * the Software without restriction, including without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
 * the Software, and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 * CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */
import { cameras, frames, history, passes, targets, type Frame } from '@typegpu/kit';
import { memo, passInto } from '@typegpu/kit/memo';
import { within, type FloatTexture, type Rendered, type Source } from '@typegpu/kit/post';
import { type CameraBase } from '@typegpu/kit/cameras';
import { type Depth, type SizeSource } from '@typegpu/kit/targets';
import { common, d, std, tgpu, type TgpuBindGroup, type TgpuCommandEncoder, type TgpuRoot, type TgpuUniform } from 'typegpu';

type Timed = { timestampWrites?: GPURenderPassTimestampWrites };

export const Settings = d.struct({
  /** Current-frame colour weight, from 0 to 1. Smaller weights smooth more frames */
  blend: d.f32,
  /** History clamp radius in standard deviations of neighbouring colour */
  spread: d.f32,
  /** Scale the maximum source alpha in the neighbourhood to suppress history on translucent draws */
  reactive: d.f32,
});

export const defaults: d.Infer<typeof Settings> = {
  blend: 0.1,
  spread: 1,
  reactive: 0,
};

export interface Options {
  /**
   * Linear colour drawn with jitter. The resolve reads the current texture on each record
   * @cpu
   */
  readonly source: Source;
  /**
   * Previous UV minus current UV. Unwritten pixels use camera motion when depth is available
   * @cpu
   */
  readonly motion?: () => FloatTexture;
  /**
   * Sampleable scene depth for selecting motion from the nearest surface. Use null to read motion at the pixel
   * @cpu
   */
  readonly depth: (() => Depth) | null;
  /** Together with depth, supplies motion for pixels without a motion vector */
  readonly camera?: CameraBase;
  /** Defaults to the camera's depth convention, or forward depth without a camera */
  readonly reversed?: boolean;
  /** Top-left source region. Defaults to the rendered source region or the whole texture */
  readonly region?: SizeSource;
  /** Output and history dimensions for upscaling up to 1.5× per axis. Use a scene mip bias of log2(render / output) − 1 */
  readonly size?: SizeSource;
  /**
   * Source-sized red-channel mask for translucent draws without motion. Suppression is capped at 0.9
   * @cpu
   */
  readonly reactive?: () => FloatTexture;
  readonly sharpen?: number;
  /** Reads a 5-tap cross instead of a 9-tap box around each pixel. Default false */
  readonly cross?: boolean;
  readonly settings?: Partial<d.InferInput<typeof Settings>>;
}

export interface Taa extends Rendered, Disposable {
  /** Patch individual settings through this uniform */
  readonly settings: TgpuUniform<typeof Settings>;
  /** Pass to the scene drawing. The sequence uses eight phases at native size and scales with output area */
  readonly jitter: (position: d.v4f) => d.v4f;
  /** Current clip-space offset for custom vertex shaders */
  readonly offset: TgpuUniform<d.Vec2f>;
  /**
   * Output uses the latest history or the sharpened target. History uses rg11b10ufloat when renderable, else rgba16float.
   * Resizing replaces the targets. While disabled, output follows the source
   */
  readonly output: FloatTexture;
  /** Active output rectangle. With upscaling it covers the full target */
  readonly region: SizeSource;
  readonly enabled: boolean;
  /** Disabling clears jitter and exposes the source. Enabling starts a fresh history */
  enable(on: boolean): void;
  /** Restart accumulation on the next frame, for example after a camera cut */
  reset(): void;
  /** Positive sharpening adds an output pass and allocates its target on first use. History stays unsharpened */
  setSharpen(amount: number): void;
  /** Precompile the resolve and bind both histories */
  initAsync(): Promise<void>;
  /** Record after colour and motion. The next frame reuses history and jitter if this frame never submits */
  record(target: Frame | TgpuCommandEncoder, options?: Timed): void;
  destroy(): void;
}

const Clips = d.struct({ current: d.vec4f, previous: d.vec4f });

/** This sentinel must exceed on-screen motion and be exactly representable in rg16float */
const UNWRITTEN = 16384;

export const written = (motion: d.v2f) => {
  'use gpu';
  return motion.x <= UNWRITTEN / 2;
};

/** UV y increases downwards. The constant UV offset cancels in the difference */
const uvOf = (clip: d.v4f) => {
  'use gpu';
  return (clip.xy / clip.w) * d.vec2f(0.5, -0.5);
};

/** Motion is previous UV minus current UV. The previous vertex uses the preceding camera and temporal fills */
export const motion = /* @__PURE__ */ passes.output(d.vec2f, {
  clear: d.vec2f(UNWRITTEN),
  varyings: Clips,
  previous: true,
  vary: (current: { position: d.v4f }, previous: { position: d.v4f }) => {
    'use gpu';
    return Clips({ current: current.position, previous: previous.position });
  },
  write: (_pixel: unknown, clips) => {
    'use gpu';
    return uvOf(clips.previous) - uvOf(clips.current);
  },
});

const clipBefore = /* @__PURE__ */ history.previously(cameras.toClip);
const eyeBefore = /* @__PURE__ */ history.previously(() => {
  'use gpu';
  return d.vec3f(cameras.current.$.position);
});

/** Centre the Halton sequence on zero so jitter spans one source pixel */
const halton = (index: number, base: number) => {
  let fraction = 1;
  let value = 0;
  for (let i = index; i > 0; i = Math.floor(i / base)) {
    fraction /= base;
    value += fraction * (i % base);
  }
  return value - 0.5;
};
/** Eight phases per output pixel covered by one source pixel */
const COUNT = 8;
/** Cap jitter at the sequence length for 2× upscaling */
const MOST = 32;
const offsetsOf = (count: number) => Array.from({ length: count }, (_, i): [number, number] => [halton(i + 1, 2), halton(i + 1, 3)]);

/** The largest value an `rgba16float` picture holds */
const LARGEST = 65504;

/** The most `reactive` takes away from history, so some always remains */
const RESPONSIVE = 0.9;

const layout = tgpu.bindGroupLayout({
  source: { texture: d.texture2d(d.f32) },
  history: { texture: d.texture2d(d.f32) },
});
const movingLayout = tgpu.bindGroupLayout({
  source: { texture: d.texture2d(d.f32) },
  motion: { texture: d.texture2d(d.f32) },
  history: { texture: d.texture2d(d.f32) },
});
const depthLayout = tgpu.bindGroupLayout({ depth: { texture: d.textureDepth2d() } });
const reactiveLayout = tgpu.bindGroupLayout({ reactive: { texture: d.texture2d(d.f32) } });

const State = d.struct({
  /** Source region in texels */
  region: d.vec2f,
  valid: d.u32,
});

const Gathered = d.struct({
  /** Output pixels per source pixel */
  ratio: d.vec2f,
  /** The output pixel's centre, in source pixels */
  here: d.vec2f,
  /** How far this frame's jitter moved the picture, in source pixels */
  shift: d.vec2f,
  /** Separable Lanczos-2 weights in source column and row order */
  across: d.vec3f,
  down: d.vec3f,
  color: d.vec3f,
  weight: d.f32,
  /** Neighbourhood bounds limit reconstruction ringing */
  low: d.vec3f,
  high: d.vec3f,
});

const toYCoCg = (color: d.v3f) => {
  'use gpu';
  return d.vec3f(
    std.dot(color, d.vec3f(0.25, 0.5, 0.25)),
    std.dot(color, d.vec3f(0.5, 0, -0.5)),
    std.dot(color, d.vec3f(-0.25, 0.5, -0.25)),
  );
};

/** YCoCg clamping can produce negative RGB channels */
const fromYCoCg = (color: d.v3f) => {
  'use gpu';
  const rgb = d.vec3f(color.x + color.y - color.z, color.x + color.z, color.x - color.y - color.z);
  return std.max(rgb, d.vec3f());
};

const NEAR = [-1, 0, 1];

/** The pixel before, at and after one along a row or column */
const NEIGHBOURS = d.vec3i(-1, 0, 1);

/** Lanczos-2 at `x` output pixels, from -2 to 2, as a polynomial, for each of three */
const lanczos = (x: d.v3f) => {
  'use gpu';
  const v = x * x;
  return (-((v - 4) * (v - 4)) * (v - 1) * (1 - v * 0.354377)) / 16;
};

const fitRegion = (size: number[], texture: FloatTexture, region: SizeSource | undefined) => {
  const [width, height = 1] = texture.props.size;
  size[0] = Math.min(width, region?.width ?? width);
  size[1] = Math.min(height, region?.height ?? height);
};

function sourceOf(options: { source: Source; region?: SizeSource | undefined }): Rendered {
  const { source, region } = options;
  if (typeof source === 'function')
    return {
      get output() {
        return source();
      },
      region,
    };
  if (region === undefined) return source;
  return {
    get output() {
      return source.output;
    },
    region,
  };
}

/**
 * Reproject history using surface motion or camera motion, clamp it to the local colour spread,
 * then blend in the current sample. Upscaling reconstructs each output pixel from jittered source samples.
 * @allocates History targets on resize and bindings when input textures change
 * @records After scene colour and motion, before consumers read output
 */
export function create(root: TgpuRoot, options: Options): Taa {
  const { motion: moved, depth, camera: view } = options;
  const source = sourceOf(options);
  const moving = moved !== undefined;
  const reprojected = depth !== null && view !== undefined;
  const dilated = depth !== null && (moving || reprojected);
  const pictures = moving ? movingLayout : layout;
  const upscaled = options.size !== undefined;
  const responsive = options.reactive !== undefined;
  const cross = options.cross === true;
  const readsAt = tgpu.comptime((x: number, y: number) => !cross || x === 0 || y === 0);
  const READ = cross ? 5 : 9;

  const full: SizeSource = {
    get width() {
      return source.output.props.size[0];
    },
    get height() {
      return source.output.props.size[1] ?? 1;
    },
  };
  // The source texture at the last `record`, which history follows without `size`
  let latest = source.output;
  const taken: SizeSource = {
    get width() {
      return latest.props.size[0];
    },
    get height() {
      return latest.props.size[1] ?? 1;
    },
  };

  // History holds nonnegative RGB. The packed format halves its bandwidth
  const format = root.device.features.has('rg11b10ufloat-renderable') ? 'rg11b10ufloat' : 'rgba16float';
  const screen = targets.create(root, options.size ?? taken, {
    even: { format, sampled: true },
    odd: { format, sampled: true },
  });

  let sharpening = options.sharpen ?? 0;
  const sharpenedOf = () => targets.create(root, options.size ?? taken, { sharp: { format, sampled: true } });
  let sharpened = sharpening > 0 ? sharpenedOf() : undefined;
  const sharpness = root.createUniform(d.f32, sharpening);

  const settings = root.createUniform(Settings, { ...defaults, ...options.settings });
  const state = root.createUniform(State);

  const offset = root.createUniform(d.vec2f);
  const offsets = offsetsOf(upscaled ? MOST : COUNT);
  const sequence = root.createBuffer(d.arrayOf(d.vec2f, offsets.length));
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const jitter = (position: d.v4f) => {
    'use gpu';
    return position + d.vec4f(offset.$ * position.w, 0, 0);
  };

  const tap = (x: number, y: number) => {
    'use gpu';
    return std.textureSampleLevel(pictures.$.history, sampler.$, d.vec2f(x, y), 0).xyz;
  };

  const historyAt = (at: d.v2f) => {
    'use gpu';
    const size = d.vec2f(std.textureDimensions(pictures.$.history));
    const part = state.$.region;
    const middle = std.floor(at - 0.5) + 0.5;
    const f = at - middle;
    const w0 = f * (-0.5 + f * (1 - f * 0.5));
    const w1 = 1 + f * f * (-2.5 + f * 1.5);
    const w2 = f * (0.5 + f * (2 - f * 1.5));
    const w3 = f * f * (f * 0.5 - 0.5);
    const w12 = w1 + w2;
    const low = within((middle - 1) / size, upscaled ? size : part, size);
    const mid = within((middle + w2 / w12) / size, upscaled ? size : part, size);
    const high = within((middle + 2) / size, upscaled ? size : part, size);

    // Omit low-weight corner taps and renormalize the remaining weights
    const sum =
      tap(mid.x, low.y) * (w12.x * w0.y) +
      tap(low.x, mid.y) * (w0.x * w12.y) +
      tap(mid.x, mid.y) * (w12.x * w12.y) +
      tap(high.x, mid.y) * (w3.x * w12.y) +
      tap(mid.x, high.y) * (w12.x * w3.y);
    const weight = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return std.max(sum / weight, d.vec3f());
  };

  const ndcOf = (pixel: d.v2f) => {
    'use gpu';
    const uv = pixel / state.$.region;
    return d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2) - offset.$;
  };

  const surfaceAt = (pixel: d.v2f, z: number) => {
    'use gpu';
    const ray = cameras.rayOf(cameras.current.$, ndcOf(pixel));
    // Use clip z and w, linear along the ray, to reconstruct the surface distance from depth
    const start = cameras.current.$.viewProjection * d.vec4f(ray.origin, 1);
    const along = cameras.current.$.viewProjection * d.vec4f(ray.direction, 0);
    const t = (start.z - z * start.w) / (z * along.w - along.z);
    return ray.origin + ray.direction * t;
  };

  const cameraMotion = (pixel: d.v2f, surface: d.v3f) => {
    'use gpu';
    return uvOf(clipBefore(surface)) - ndcOf(pixel) * d.vec2f(0.5, -0.5);
  };

  // Private, so a resolve without `size` declares none of it
  const gathered = tgpu.privateVar(Gathered);

  /**
   * Starts gathering for the output pixel at `position` and returns the source pixel under it.
   * Each source pixel's weight is its column's times its row's, so the nine take six evaluations.
   */
  const gatherAt = (position: d.v2f) => {
    'use gpu';
    const part = state.$.region;
    const last = d.vec2i(part) - 1;
    const ratio = d.vec2f(std.textureDimensions(pictures.$.history)) / part;
    const here = position / ratio;
    const pixel = d.vec2i(here);
    const shift = offset.$ * d.vec2f(0.5, -0.5) * part;
    const columns = d.vec3f(std.clamp(pixel.x + NEIGHBOURS, d.vec3i(), d.vec3i(last.x)));
    const rows = d.vec3f(std.clamp(pixel.y + NEIGHBOURS, d.vec3i(), d.vec3i(last.y)));
    const across = std.clamp((columns + 0.5 - shift.x - here.x) * ratio.x, d.vec3f(-2), d.vec3f(2));
    const down = std.clamp((rows + 0.5 - shift.y - here.y) * ratio.y, d.vec3f(-2), d.vec3f(2));
    gathered.$ = Gathered({
      ratio,
      here,
      shift,
      across: lanczos(across),
      down: lanczos(down),
      color: d.vec3f(),
      weight: 0,
      low: d.vec3f(LARGEST),
      high: d.vec3f(-LARGEST),
    });
    return pixel;
  };

  const gather = (color: d.v3f, w: number) => {
    'use gpu';
    gathered.$.color += color * w;
    gathered.$.weight += w;
    gathered.$.low = std.min(gathered.$.low, color);
    gathered.$.high = std.max(gathered.$.high, color);
  };

  const fragment = tgpu.fragmentFn({
    in: { position: d.builtin.position },
    out: d.vec4f,
  })(({ position }) => {
    'use gpu';
    const part = state.$.region;
    let pixel = d.vec2i(position.xy);
    if (upscaled) pixel = gatherAt(position.xy);
    const last = d.vec2i(part) - 1;

    let current = d.vec3f();
    let sum = d.vec3f();
    let squares = d.vec3f();
    let nearest = d.f32(cameras.farDepth());
    let nearestAt = d.vec2i(pixel);
    let quick = d.f32(0);
    for (const y of tgpu.unroll(NEAR)) {
      for (const x of tgpu.unroll(NEAR)) {
        if (readsAt(x, y)) {
          const at = std.clamp(pixel + d.vec2i(x, y), d.vec2i(), last);
          const loaded = std.textureLoad(pictures.$.source, at, 0);
          const color = toYCoCg(loaded.xyz);
          quick = std.max(quick, loaded.w);
          if (x === 0 && y === 0) current = d.vec3f(color);
          sum += color;
          squares += color * color;
          if (upscaled) gather(color, gathered.$.across[x + 1] * gathered.$.down[y + 1]);
          if (dilated) {
            const z = std.textureLoad(depthLayout.$.depth, at, 0);
            if (cameras.reversed.$ ? z > nearest : z < nearest) {
              nearest = z;
              nearestAt = d.vec2i(at);
            }
          }
        }
      }
    }

    if (upscaled) {
      const filtered = gathered.$.color / std.max(gathered.$.weight, 0.0001);
      current = std.clamp(filtered, gathered.$.low, gathered.$.high);
    }
    if (state.$.valid === 0) return d.vec4f(fromYCoCg(current), 1);

    // Motion reconstruction and the parallax estimate share one depth reconstruction
    const nearestPixel = d.vec2f(nearestAt) + 0.5;
    let surface = d.vec3f();
    let placed = false;
    let travelled = d.vec2f();
    if (moving) {
      travelled = std.textureLoad(movingLayout.$.motion, nearestAt, 0).xy;
      if (!written(travelled)) {
        travelled = d.vec2f();
        if (reprojected) {
          surface = surfaceAt(nearestPixel, nearest);
          placed = true;
          travelled = cameraMotion(nearestPixel, surface);
        }
      }
    } else if (reprojected) {
      surface = surfaceAt(nearestPixel, nearest);
      placed = true;
      travelled = cameraMotion(nearestPixel, surface);
    }

    let before = position.xy + travelled * part;
    let outside = std.any(std.lt(before, d.vec2f())) || std.any(std.gt(before, part));
    if (upscaled) {
      const size = part * gathered.$.ratio;
      before = position.xy + travelled * size;
      outside = std.any(std.lt(before, d.vec2f())) || std.any(std.gt(before, size));
    }
    if (outside) return d.vec4f(fromYCoCg(current), 1);

    const mean = sum / READ;
    let extent = std.max(std.sqrt(std.max(squares / READ - mean * mean, d.vec3f())) * settings.$.spread, d.vec3f(0.0001));

    // Jitter recovers subpixel detail over several frames. Loosen the history clamp while that detail
    // stays aligned. Parallax separates nearby surfaces and needs a faster response
    let held = d.f32(1);
    if (upscaled) {
      const ratio = std.max(gathered.$.ratio.x, gathered.$.ratio.y);
      if (reprojected) {
        // Under an orthographic camera the eye's move shifts everything alike
        const m = cameras.current.$.viewProjection;
        const w = d.vec3f(m.columns[0].w, m.columns[1].w, m.columns[2].w);
        const eye = cameras.current.$.position;
        const moved = std.length(eye - eyeBefore());
        if (std.dot(w, w) > 0 && moved > 0) {
          if (!placed) surface = surfaceAt(nearestPixel, nearest);
          const distance = std.length(surface - eye);
          // The eye's move as seen from the nearest surface around, in source pixels
          const focal = cameras.lensOf(cameras.current.$).y * part.y * 0.5;
          held = 1 - std.saturate((moved / distance) * focal);
        }
      }
      extent *= std.mix(1, ratio, held);
    }

    const away = toYCoCg(historyAt(before)) - mean;
    const reach = std.abs(away) / extent;
    const furthest = std.max(reach.x, std.max(reach.y, reach.z));
    const previous = mean + away / std.max(furthest, 1);

    // Weight by brightness to suppress bright-pixel flicker. Lower filter coverage favours history
    let now = settings.$.blend / (1 + std.max(current.x, 0));
    let then = (1 - settings.$.blend) / (1 + std.max(previous.x, 0));
    if (upscaled) now *= std.mix(1, std.saturate(gathered.$.weight), held);
    if (responsive) {
      then *= 1 - std.clamp(std.textureLoad(reactiveLayout.$.reactive, pixel, 0).x, 0, RESPONSIVE);
    }
    then *= 1 - std.clamp(quick * settings.$.reactive, 0, RESPONSIVE);
    return d.vec4f(fromYCoCg((current * now + previous * then) / (now + then)), 1);
  });

  const viewed = view ? root.pipe(view.inject()) : root;
  const pipeline = (options.reversed === undefined ? viewed : viewed.with(cameras.reversed, options.reversed))
    .createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment,
      targets: { format },
    })
    .$name('taa');

  // Tone each colour as c / (1 + c) to sharpen, so a bright pixel weighs as a white one
  const toned = (color: d.v3f) => {
    'use gpu';
    return color / (1 + std.max(color.x, std.max(color.y, color.z)));
  };
  const untoned = (color: d.v3f) => {
    'use gpu';
    return color / std.max(1 - std.max(color.x, std.max(color.y, color.z)), 1 / 65504);
  };
  const sharpLayout = tgpu.bindGroupLayout({ resolved: { texture: d.texture2d(d.f32) } });
  const sharpPipeline = root
    .createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment: tgpu.fragmentFn({ in: { position: d.builtin.position }, out: d.vec4f })(({ position }) => {
        'use gpu';
        const at = d.vec2i(position.xy);
        const last = d.vec2i(std.textureDimensions(sharpLayout.$.resolved)) - 1;
        const c = toned(std.textureLoad(sharpLayout.$.resolved, at, 0).xyz);
        const n = toned(std.textureLoad(sharpLayout.$.resolved, std.clamp(at - d.vec2i(0, 1), d.vec2i(), last), 0).xyz);
        const s = toned(std.textureLoad(sharpLayout.$.resolved, std.clamp(at + d.vec2i(0, 1), d.vec2i(), last), 0).xyz);
        const w = toned(std.textureLoad(sharpLayout.$.resolved, std.clamp(at - d.vec2i(1, 0), d.vec2i(), last), 0).xyz);
        const e = toned(std.textureLoad(sharpLayout.$.resolved, std.clamp(at + d.vec2i(1, 0), d.vec2i(), last), 0).xyz);
        const low = std.min(c, std.min(std.min(n, s), std.min(w, e)));
        const high = std.max(c, std.max(std.max(n, s), std.max(w, e)));
        const lifted = c + (c * 4 - n - s - w - e) * (sharpness.$ * 0.25);
        return d.vec4f(untoned(std.clamp(lifted, low, high)), 1);
      }),
      targets: { format },
    })
    .$name('taa sharpen');
  const sharpGroup = memo((resolved: FloatTexture) => {
    const group = root.createBindGroup(sharpLayout, { resolved });
    root.unwrap(group);
    return sharpPipeline.with(group);
  });
  const sharpInto = passInto();

  // Keep one memo entry per history texture and share the depth group. Store groups on the
  // pipeline so recording only sets the pipeline on the pass
  const depthGroup = memo((deep: Depth) => root.createBindGroup(depthLayout, { depth: deep.createView(d.textureDepth2d()) }));
  const reactiveGroup = memo((quick: FloatTexture) => root.createBindGroup(reactiveLayout, { reactive: quick }));
  const pictured = memo((picture: FloatTexture, motions: FloatTexture | undefined, read: FloatTexture) => {
    const group = motions
      ? root.createBindGroup(movingLayout, { source: picture, motion: motions, history: read })
      : root.createBindGroup(layout, { source: picture, history: read });
    // Create the groups on the device now, so `initAsync` can bind both histories ahead
    root.unwrap(group);
    return group;
  });
  const bound = memo((group: TgpuBindGroup, deep?: Depth, quick?: FloatTexture) => {
    let held = pipeline.with(group);
    if (deep) {
      const deepGroup = depthGroup(deep);
      root.unwrap(deepGroup);
      held = held.with(deepGroup);
    }
    if (quick) {
      const quickGroup = reactiveGroup(quick);
      root.unwrap(quickGroup);
      held = held.with(quickGroup);
    }
    return held;
  });
  const boundTo = (read: FloatTexture) => bound(pictured(latest, moved?.(), read), dilated ? depth?.() : undefined, options.reactive?.());
  const into = passInto();

  let enabled = true;
  let fresh = true;
  let parity = 0;
  let index = 0;
  // Restore the last submitted history and jitter phase if a frame is abandoned
  const start = { parity: 0, index: 0, fresh: true };
  let unsent = false;
  const sent = () => {
    unsent = false;
  };
  const measured = { width: 0, height: 0, valid: -1, phases: COUNT };
  const fitted = [0, 0];

  const measure = () => {
    fitRegion(fitted, latest, source.region);
    const [width, height] = fitted;
    if (width !== measured.width || height !== measured.height) {
      sequence.write(offsets.map(([x, y]): [number, number] => [(x * 2) / width, (y * 2) / height]));
      // History at `size` stays put while the source region changes
      if (!upscaled) fresh = true;
    }
    if (upscaled) {
      const area = (screen.width / width) * (screen.height / height);
      measured.phases = Math.min(MOST, Math.ceil(COUNT * area - 1e-6));
    }

    const valid = enabled && !fresh ? 1 : 0;
    if (width !== measured.width || height !== measured.height || valid !== measured.valid) {
      state.write({ region: [width, height], valid });
      measured.width = width;
      measured.height = height;
      measured.valid = valid;
    }
    fresh = false;
  };

  const destroy = () => {
    screen.destroy();
    sharpened?.destroy();
    sequence.destroy();
  };

  return {
    settings,
    jitter,
    offset,

    get output() {
      if (!enabled) return source.output;
      if (sharpened && sharpening > 0) return sharpened.textures.sharp;
      return parity === 1 ? screen.textures.even : screen.textures.odd;
    },

    get region() {
      return upscaled && enabled ? screen : (source.region ?? full);
    },

    get enabled() {
      return enabled;
    },

    enable(on) {
      if (on === enabled) return;
      enabled = on;
      fresh = true;
      if (!on) offset.write([0, 0]);
    },

    reset() {
      fresh = true;
    },

    setSharpen(amount) {
      if (amount === sharpening) return;
      sharpening = amount;
      sharpness.write(amount);
      if (amount > 0) sharpened ??= sharpenedOf();
    },

    initAsync() {
      // Bound before the wait: a destroy during compilation frees the histories
      boundTo(screen.textures.odd);
      boundTo(screen.textures.even);
      return pipeline.initAsync();
    },

    record(target, timing) {
      if (!enabled) return;
      if (unsent) {
        parity = start.parity;
        index = start.index;
        fresh ||= start.fresh;
      }
      start.parity = parity;
      start.index = index;
      start.fresh = fresh;
      unsent = 'encoder' in target;
      if ('encoder' in target) target.afterSubmit(sent);

      latest = source.output;
      const encoder = frames.encoderOf(target);
      const timestampWrites = timing?.timestampWrites;
      if (screen.fit()) fresh = true;
      measure();

      const reading = parity === 0 ? screen.textures.odd : screen.textures.even;
      const writing = parity === 0 ? screen.views.even : screen.views.odd;
      const pass = encoder.beginRenderPass(into(writing, timestampWrites));
      if (!upscaled && (measured.width < taken.width || measured.height < taken.height)) {
        pass.setViewport(0, 0, measured.width, measured.height, 0, 1);
      }
      pass.setPipeline(boundTo(reading));
      pass.draw(3);
      pass.end();
      parity = 1 - parity;

      if (sharpened && sharpening > 0) {
        sharpened.fit();
        const sharp = encoder.beginRenderPass(sharpInto(sharpened.views.sharp));
        sharp.setPipeline(sharpGroup(parity === 1 ? screen.textures.even : screen.textures.odd));
        sharp.draw(3);
        sharp.end();
      }

      // Copy the next jitter offset through the encoder to avoid a CPU write each frame
      index = (index + 1) % measured.phases;
      root
        .unwrap(encoder)
        .copyBufferToBuffer(root.unwrap(sequence), index * d.sizeOf(d.vec2f), root.unwrap(offset.buffer), 0, d.sizeOf(d.vec2f));
    },

    destroy,
    [Symbol.dispose]: destroy,
  };
}
