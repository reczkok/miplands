import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, tgpu } from 'typegpu';
import { expect, it, onTestFinished } from 'vitest';
import { create } from '../src/water/pools.ts';

async function fixture() {
  const root = await gpuRoot();
  const terrain = create(root);
  onTestFinished(() => {
    terrain.destroy();
    root.destroy();
  });
  const { store } = terrain.records;
  const results = root.createMutable(d.arrayOf(d.u32, 4));
  const take = (count: number) => {
    'use gpu';
    return store.take(count);
  };
  return { root, results, store, take };
}

it('takes the 2,048 intervals of an eight-deck tile in an empty store', async () => {
  const { root, results, take } = await fixture();
  root
    .createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        results.$[0] = take(d.u32(2048));
      }),
    })
    .dispatchWorkgroups(1);
  expect((await results.read())[0]).not.toBe(0);
});

it('uses the free room left by mixed takes and gives for a large record set', async () => {
  const { root, results, store, take } = await fixture();
  const reserve = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      for (let n = 0; n < 64; n++) take(d.u32(1250));
      for (let n = 0; n < 80; n++) {
        const medium = take(d.u32(580));
        if (n % 2 === 0) store.give(medium);
      }
      for (let n = 0; n < 72; n++) {
        const small = take(d.u32(120));
        if (n % 3 === 0) store.give(small);
      }
    }),
  });
  const settle = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      results.$[0] = take(d.u32(1250));
      results.$[1] = take(d.u32(260000));
      store.give(results.$[0]);
    }),
  });
  const encoder = root.createCommandEncoder();
  reserve.with(encoder).dispatchWorkgroups(1);
  store.recycle.with(encoder).dispatchWorkgroups(1);
  settle.with(encoder).dispatchWorkgroups(1);
  encoder.submit();
  const [large, full] = await results.read();
  expect(large, 'free room covers a large take after recycle').not.toBe(0);
  expect(full, 'the free room is too small for this tile').toBe(0);
});
