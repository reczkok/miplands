import type { clock } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

/**
 * The billows' noise and its gradient, baked once into a tile `BILLOWS` texels a side that holds
 * `TILE` of the noise's cells and repeats without a seam, so a puff's pixel samples it instead of
 * working the noise out.
 */
const BILLOWS = 512;
const TILE = 16;
/** How strongly the billows bend a puff's surface. */
export const BUMPY = 0.22;

/**
 * The simulated time a burst of particles `life` seconds long, `variance` of it either way, made
 * by now, has aged out by: a step on, for the steps' rounding.
 */
export const outlived = (sim: clock.FixedStep, life: number, variance = 0.25) => sim.time + life * (1 + variance) + sim.step;

/** A puff's lumps at a point of its card: its density, how its surface rises, and the large billows' and both billows' values. */
const Lumps = d.struct({ density: d.f32, slope: d.vec2f, lump: d.f32, billow: d.f32 });

/**
 * Creates the billows a puff of smoke is shaded with: its lumps, larger and smaller, which round
 * its edge and its surface. The tile bakes at the first `bake`.
 */
export function create(root: TgpuRoot) {
  const billows = root.createTexture({ size: [BILLOWS, BILLOWS], format: 'rgba16float' }).$usage('storage', 'sampled');
  const baking = billows.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const billowed = billows.createView(d.texture2d(d.f32));
  const tiled = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  let baked = false;
  /** Bakes the billows: the noise at a point blended with its copies a tile away, so the tile's edges meet, and the blend's gradient. */
  const baker = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const at = ((d.vec2f(id.xy) + 0.5) / BILLOWS) * TILE;
      const t = at / TILE;
      // Each copy's value and gradient in x, y; the blend's weights change across the tile too
      const a = perlin2d.sampleWithGradient(at);
      const b = perlin2d.sampleWithGradient(at - d.vec2f(TILE, 0));
      const c = perlin2d.sampleWithGradient(at - d.vec2f(0, TILE));
      const e = perlin2d.sampleWithGradient(at - TILE);
      const near = std.mix(a, b, t.x);
      const far = std.mix(c, e, t.x);
      const blend = std.mix(near, far, t.y);
      const across = std.mix(b.x - a.x, e.x - c.x, t.y) / TILE;
      const down = (far.x - near.x) / TILE;
      std.textureStore(baking.$, id.xy, d.vec4f(blend.x, blend.y + across, blend.z + down, 0) * 1.4 + d.vec4f(0, 0, 0, 1));
    }),
  });
  /** The billows' noise at a point, in the noise's cells, and its gradient there. */
  const billowAt = (at: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(billowed.$, tiled.$, at / TILE, 0).xyz;
  };

  return {
    billowAt,
    /**
     * A puff's lumps at `local`, its card's place from -1 to 1, `fine` times as many across as the
     * plume's, as its seed turns them: its
     * density, ragged and holed the more it has `thinned`, from 0 to 1; how its surface rises
     * across the card, bent by `BUMPY`; and the large billows' and both billows' values.
     */
    lumps: (local: d.v2f, seed: number, thinned: number, fine: number) => {
      'use gpu';
      const across = std.length(local);
      const large = billowAt(local * (1.4 * fine) + seed);
      const small = billowAt(local * (3.4 * fine) + seed * 1.7);
      const billow = large.x * 0.6 + small.x * 0.4;
      const slope = (large.yz * (0.6 * 1.4) + small.yz * (0.4 * 3.4)) * fine;
      // A thinning puff frays: its billows eat into it, so it goes ragged and holed, not faint and round
      const density = std.smoothstep(1, 0.72 - 0.3 * thinned, across + (0.2 + 0.9 * thinned) * large.x + 0.35 * thinned);
      return Lumps({ density, slope: std.clamp(slope, d.vec2f(-3), d.vec2f(3)) * BUMPY, lump: large.x, billow });
    },
    /** Bakes the tile into a compute pass, the first time only. */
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

export type Billows = ReturnType<typeof create>;
