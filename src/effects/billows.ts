import type { clock } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

/** Seamless noise and gradient tile, `BILLOWS` texels across `TILE` noise cells, baked once so puffs sample instead of evaluating noise */
const BILLOWS = 512;
const TILE = 16;
const BUMPY = 0.22;

/** Sim time by which a burst made now has fully aged out, one extra step covering fixed-step rounding */
export const outlived = (sim: clock.FixedStep, life: number, variance = 0.25) => sim.time + life * (1 + variance) + sim.step;

const Lumps = d.struct({ density: d.f32, slope: d.vec2f, lump: d.f32, billow: d.f32 });

export function create(root: TgpuRoot) {
  const billows = root.createTexture({ size: [BILLOWS, BILLOWS], format: 'rgba16float' }).$usage('storage', 'sampled');
  const baking = billows.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const billowed = billows.createView(d.texture2d(d.f32));
  const tiled = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  let baked = false;

  // Blend each sample with its copies one tile away so the edges wrap without a seam
  const baker = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const at = ((d.vec2f(id.xy) + 0.5) / BILLOWS) * TILE;
      const t = at / TILE;
      // The blend weights vary across the tile, so they contribute to the gradient too
      const a = perlin2d.sampleWithGradient(at);
      const b = perlin2d.sampleWithGradient(at - d.vec2f(TILE, 0));
      const c = perlin2d.sampleWithGradient(at - d.vec2f(0, TILE));
      const e = perlin2d.sampleWithGradient(at - TILE);
      const near = std.mix(a, b, t.x);
      const far = std.mix(c, e, t.x);
      const blend = std.mix(near, far, t.y);
      const across = std.mix(b.x - a.x, e.x - c.x, t.y) / TILE;
      const down = (far.x - near.x) / TILE;
      std.textureStore(baking.$, id.xy, d.vec4f((blend + d.vec3f(0, across, down)) * 1.4, 1));
    }),
  });
  /** Noise value and gradient, with `at` in noise cells */
  const billowAt = (at: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(billowed.$, tiled.$, at / TILE, 0).xyz;
  };

  return {
    billowAt,
    /** `local` spans the card from -1 to 1; `fine` scales billow frequency and `thinned` (0 to 1) frays the density */
    lumps: (local: d.v2f, seed: number, thinned: number, fine: number) => {
      'use gpu';
      const across = std.length(local);
      const large = billowAt(local * (1.4 * fine) + seed);
      const small = billowAt(local * (3.4 * fine) + seed * 1.7);
      const billow = large.x * 0.6 + small.x * 0.4;
      const slope = (large.yz * (0.6 * 1.4) + small.yz * (0.4 * 3.4)) * fine;
      // Thinning puffs go ragged and holed rather than faint and round
      const density = std.smoothstep(1, 0.72 - 0.3 * thinned, across + (0.2 + 0.9 * thinned) * large.x + 0.35 * thinned);
      return Lumps({ density, slope: std.clamp(slope, d.vec2f(-3), d.vec2f(3)) * BUMPY, lump: large.x, billow });
    },
    bake(pass: TgpuComputePass) {
      if (baked) return;
      baker.with(pass).dispatchWorkgroups(BILLOWS / 8, BILLOWS / 8);
      baked = true;
    },
    initAsync: () => baker.initAsync(),
    destroy() {
      billows.destroy();
    },
  };
}
