import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import { create, wordsFor } from '../src/runs.ts';

it('refuses a list longer than its largest block holds, and still takes those that fit', async () => {
  const root = await gpuRoot();
  // Blocks of 4, 8 and 16 words: a list of 15 runs and its header fill the largest
  const shape = { blocks: [4, 2, 1], freeable: 4 };
  const words = root.createBuffer(d.arrayOf(d.u32, wordsFor(0, 1, shape))).$usage('storage');
  const store = create(root, words, words.as('mutable'), 0, 1, shape);
  const taken = root.createBuffer(d.arrayOf(d.u32, 4)).$usage('storage');
  const out = taken.as('mutable');
  const COUNTS = tgpu.const(d.arrayOf(d.u32, 4), [16, 100, 15, 3]);
  root
    .createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        for (let n = 0; n < 4; n++) out.$[n] = store.take(COUNTS.$[n]);
      }),
    })
    .dispatchWorkgroups(1);
  const [blocks, all, heap] = await Promise.all([taken.read(), words.read(), store.heap.read()]);
  expect(blocks.slice(0, 2)).toEqual([0, 0]);
  expect(heap.failed).toBe(2);
  expect(blocks.slice(2).map((block) => all[block])).toEqual([15 | (2 << 16), 3]);
  root.destroy();
});
