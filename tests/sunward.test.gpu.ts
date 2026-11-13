import { frames } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import * as cloudsOf from '../src/clouds.ts';

/** Columns along each side of a 16 km square, the heights tried in each, and the steps of the march the cache must match. */
const SIDE = 64;
const HEIGHTS = [200, 900, 1000, 1100, 1250] as const;
const FINE = 256;

it.each([
  ['a high sun', [0.3, 0.87, 0.39]],
  ['a low sun', [0.95, 0.17, 0.26]],
])('caches the light through the clouds as a fine march finds it, under %s', async (_, towards) => {
  const root = await gpuRoot();
  const clouds = cloudsOf.create(root, root.createUniform(d.f32, 0));
  await clouds.initAsync();
  const length = Math.hypot(...towards);
  const sun = towards.map((v) => v / length);
  frames.create(root, (frame) => clouds.update(frame, [0, 0, 0], sun)).run(0);

  const heights = root.createReadonly(d.arrayOf(d.f32, HEIGHTS.length), [...HEIGHTS]);
  const results = root.createMutable(d.arrayOf(d.vec2f, SIDE * SIDE * HEIGHTS.length));
  const compare = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= SIDE * SIDE * HEIGHTS.length) return;
      const column = id.x % (SIDE * SIDE);
      const y = heights.$[id.x / (SIDE * SIDE)]!;
      const position = d.vec3f(d.f32(column % SIDE) * 250 - 8000, y, d.f32(column / SIDE) * 250 - 8000);
      const light = clouds.weather.$.sun;
      const from = (std.max(position.y, cloudsOf.BASE) - position.y) / light.y;
      const to = (cloudsOf.TOP - position.y) / light.y;
      const step = (to - from) / FINE;
      let depth = d.f32(0);
      for (let n = 0; n < FINE; n++) depth += clouds.shapeAt(position + light * (from + step * (d.f32(n) + 0.5))) * step;
      results.$[id.x] = d.vec2f(std.exp(-clouds.sunDepthAt(position)), std.exp(-depth * cloudsOf.EXTINCTION));
    }),
  });
  compare.dispatchWorkgroups(SIDE * SIDE * HEIGHTS.length / 64);
  // Where the clouds take some of the light, below, at and inside the slab
  const pairs = (await results.read()).filter((pair) => pair.y < 0.98);
  const errors = pairs.map((pair) => Math.abs(pair.x - pair.y)).sort((a, b) => a - b);
  expect(pairs.length).toBeGreaterThan(1000);
  expect(errors[Math.floor(errors.length * 0.95)]).toBeLessThan(0.03);
  clouds.destroy();
  root.destroy();
});
