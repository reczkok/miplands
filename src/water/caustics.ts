import type { Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';

/** The pattern's tile: `SIZE` texels a side over `TILE` cells, the blocks' 16 texels a cell. */
const SIZE = 128;
const TILE = 8;
/** Noise cells across the tile, which the noise's gradients wrap at, so the pattern tiles. */
const PERIOD = 6;
/**
 * The noise's gradient at a lattice junction, wrapped at `PERIOD`: the bake reads each one a few
 * times, once, so it hashes them as it goes, with no cache to fill, and no kernel to compile before
 * the first frame, as a cache's fill would.
 */
const wrappedGradient = tgpu.fn([d.vec2i], d.vec2f)((junction) => {
  'use gpu';
  return perlin2d.computeJunctionGradient(((junction % PERIOD) + PERIOD) % PERIOD);
});
/** How fast each of the two layers the bed reads drifts, in cells a second, a texel at a time. */
const DRIFTS = [d.vec2f(0.21, 0.08), d.vec2f(-0.07, 0.17)] as const;

/**
 * Creates the water's caustics: a tile of light lines, baked once from noise whose gradients wrap
 * at the tile's edge, so it repeats without a seam. The bed reads it twice, drifting two ways and
 * turned a quarter apart, and keeps the brighter, so the two nets of lines cross and part as they
 * slide. Its red holds the lines and its green and blue a gentle tilt of the surface over them.
 */
export function create(root: TgpuRoot) {
  const texture = root.createTexture({ size: [SIZE, SIZE], format: 'rgba8unorm' }).$usage('storage', 'sampled');
  const written = texture.createView(d.textureStorage2d('rgba8unorm', 'write-only'));
  const read = texture.createView(d.texture2d(d.f32));
  const nearest = root.createSampler({ magFilter: 'nearest', minFilter: 'nearest', addressModeU: 'repeat', addressModeV: 'repeat' });
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  const bake = root.with(perlin2d.getJunctionGradientSlot, wrappedGradient).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= SIZE || id.y >= SIZE) return;
      const at = ((d.vec2f(id.xy) + 0.5) / SIZE) * PERIOD;
      const lines = std.saturate(1 - std.abs(perlin2d.sample(at)) * 3);
      const tilt = d.vec2f(perlin2d.sample(at * 0.5 + 0.37), perlin2d.sample(at * 0.5 + d.vec2f(2.71, 1.13)));
      std.textureStore(written.$, id.xy, d.vec4f(lines, tilt * 0.5 + 0.5, 1));
    }),
  });
  let baked = false;

  return {
    initAsync: () => bake.initAsync(),

    /** Bakes the tile on the first frame it is recorded in. */
    record(frame: Frame) {
      if (baked) return;
      baked = true;
      const pass = frame.encoder.beginComputePass();
      bake.with(pass).dispatchWorkgroups(SIZE / 8, SIZE / 8);
      pass.end();
    },

    /** The light lines at a point, in cells, at a time, in steps of the blocks' texels, from 0 to 1. */
    at: (xz: d.v2f, time: number) => {
      'use gpu';
      const texel = (std.floor(xz * (SIZE / TILE)) + 0.5) / SIZE;
      const a = std.textureSampleLevel(read.$, nearest.$, texel + std.floor(DRIFTS[0] * time * (SIZE / TILE)) / SIZE, 0).x;
      const b = std.textureSampleLevel(read.$, nearest.$, d.vec2f(-texel.y, texel.x) + std.floor(DRIFTS[1] * time * (SIZE / TILE)) / SIZE, 0).x;
      return std.max(a, b);
    },

    /** The lines spread wide and soft, at `scale` times the tile, for shafts that hang under the surface. */
    soft: (xz: d.v2f, scale: number) => {
      'use gpu';
      return std.textureSampleLevel(read.$, linear.$, xz / (TILE * scale), 0).x;
    },

    /** The surface's tilt over a point, in steps of the blocks' texels, each way from -1 to 1. */
    tilt: (xz: d.v2f, time: number) => {
      'use gpu';
      const texel = (std.floor(xz * (SIZE / TILE)) + 0.5) / SIZE;
      return std.textureSampleLevel(read.$, nearest.$, texel * 0.5 + std.floor(DRIFTS[0] * time * (SIZE / TILE)) / SIZE, 0).yz * 2 - 1;
    },

    destroy() {
      texture.destroy();
    },
  };
}

export type Caustics = ReturnType<typeof create>;
