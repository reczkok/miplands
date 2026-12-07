import type { Frame } from '@typegpu/kit';
import type { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { CROWNS_REACH } from './lod.ts';
import { GROVE, standsAt } from '../world/land.ts';

/** How many groves the eye goes before the window follows it */
const STEP = 32;
const SIZE = 2 * (Math.ceil(CROWNS_REACH / GROVE) + STEP + 2);

/** Bake stand colours at grove centres in a window that follows the eye */
export function create(root: TgpuRoot, gradients: ReturnType<typeof perlin2d.staticCache>) {
  const texture = root.createTexture({ size: [SIZE, SIZE], format: 'rgba8unorm' }).$usage('storage', 'sampled');
  const written = texture.createView(d.textureStorage2d('rgba8unorm', 'write-only'));
  const read = texture.createView(d.texture2d(d.f32));
  /** The two runs of groves that came into the window, each its first grove and its size in x and z */
  const runs = root.createUniform(d.arrayOf(d.vec4i, 2));
  const bake = root.pipe(gradients.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const run = runs.$[id.z];
      if (d.i32(id.x) >= run.z || d.i32(id.y) >= run.w) return;
      const square = d.vec2f(run.xy + d.vec2i(id.xy));
      std.textureStore(written.$, d.vec2u(square - std.floor(square / SIZE) * SIZE), standsAt(square * GROVE + GROVE / 2, d.f32(0)));
    }),
  });
  let low: [number, number] | undefined;

  return {
    initAsync: () => bake.initAsync(),

    record(frame: Frame, x: number, z: number) {
      const grove = [Math.floor(x / GROVE), Math.floor(z / GROVE)] as const;
      if (low && Math.abs(grove[0] - SIZE / 2 - low[0]) < STEP && Math.abs(grove[1] - SIZE / 2 - low[1]) < STEP) return;
      const next = [grove[0] - SIZE / 2, grove[1] - SIZE / 2] as const;
      const [dx, dz] = low ? [next[0] - low[0], next[1] - low[1]] : [SIZE, SIZE];
      const all = Math.abs(dx) >= SIZE || Math.abs(dz) >= SIZE;
      // Update full columns first, then the new rows beside them to avoid writing the overlap twice
      const across = all ? SIZE : Math.abs(dx);
      const along = all ? 0 : Math.abs(dz);
      const runsNow: [number, number, number, number][] = [
        [dx > 0 && !all ? next[0] + SIZE - across : next[0], next[1], across, SIZE],
        [dx > 0 ? next[0] : next[0] + across, dz > 0 ? next[1] + SIZE - along : next[1], SIZE - across, along],
      ];
      low = [next[0], next[1]];
      runs.write(runsNow);
      const largest = runsNow.reduce((most, run) => [Math.max(most[0]!, run[2]), Math.max(most[1]!, run[3])], [0, 0]);
      const pass = frame.encoder.beginComputePass();
      bake.with(pass).dispatchWorkgroups(Math.ceil(largest[0]! / 8), Math.ceil(largest[1]! / 8), 2);
      pass.end();
    },

    /** The stands of grove `square`, as `standsAt` gives them at its middle, within `CROWNS_REACH` of the eye */
    at: (square: d.v2f) => {
      'use gpu';
      return std.textureLoad(read.$, d.vec2i(square - std.floor(square / SIZE) * SIZE), 0);
    },

    destroy() {
      texture.destroy();
    },
  };
}

export type Stands = ReturnType<typeof create>;
