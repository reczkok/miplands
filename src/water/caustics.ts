import type { Frame } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';

/** Match the terrain's 16 texels per cell */
const SIZE = 128;
const TILE = 8;
/** Wrap gradients on the noise lattice to keep the baked tile seamless */
const PERIOD = 6;
/**
 * The noise's gradient at a lattice junction, wrapped at `PERIOD`: the bake reads each one a few
 * times, once, so it hashes them as it goes, with no cache to fill, and no kernel to compile before
 * the first frame, as a cache's fill would.
 */
const wrappedGradient = tgpu.fn(
  [d.vec2i],
  d.vec2f,
)((junction) => {
  'use gpu';
  return perlin2d.computeJunctionGradient(((junction % PERIOD) + PERIOD) % PERIOD);
});
const DRIFTS = [d.vec2f(0.21, 0.08), d.vec2f(-0.07, 0.17)] as const;

/** Bake once, then drift two copies over the bed in whole texel steps */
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

    record(frame: Frame) {
      if (baked) return;
      baked = true;
      const pass = frame.encoder.beginComputePass();
      bake.with(pass).dispatchWorkgroups(SIZE / 8, SIZE / 8);
      pass.end();
    },

    at: (xz: d.v2f, time: number) => {
      'use gpu';
      const texel = (std.floor(xz * (SIZE / TILE)) + 0.5) / SIZE;
      const a = std.textureSampleLevel(read.$, nearest.$, texel + std.floor(DRIFTS[0] * time * (SIZE / TILE)) / SIZE, 0).x;
      const b = std.textureSampleLevel(
        read.$,
        nearest.$,
        d.vec2f(-texel.y, texel.x) + std.floor(DRIFTS[1] * time * (SIZE / TILE)) / SIZE,
        0,
      ).x;
      return std.max(a, b);
    },

    /** The lines spread wide and soft, at `scale` times the tile, for shafts that hang under the surface */
    soft: (xz: d.v2f, scale: number) => {
      'use gpu';
      return std.textureSampleLevel(read.$, linear.$, xz / (TILE * scale), 0).x;
    },

    /** The surface's tilt over a point, in steps of the blocks' texels, each way from -1 to 1 */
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
