import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import * as poolsOf from '../src/water/pools.ts';

/** The pages the test's heap holds, and the takers, each asking one to five pages: far past the heap. */
const PAGES = 300;
const TAKERS = 512;

it('hands each page of the record heap to one take, and loses none, under contention past its room', async () => {
  const root = await gpuRoot();
  const water = poolsOf.create(root);
  const { store } = water.records;
  const raw = root.unwrap(water.pools);
  const layout = water.pools.dataType;
  const heapAt = d.memoryLayoutOf(layout, (data) => data.heap.free).offset;
  const freeAt = d.memoryLayoutOf(layout, (data) => data.words).offset + poolsOf.POOLS * 4;
  const words = async (offset: number, count: number) => {
    const staged = root.device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = root.device.createCommandEncoder();
    encoder.copyBufferToBuffer(raw, offset, staged, 0, count * 4);
    root.device.queue.submit([encoder.finish()]);
    await staged.mapAsync(GPUMapMode.READ);
    const read = new Int32Array(staged.getMappedRange().slice(0));
    staged.destroy();
    return read;
  };
  root.device.queue.writeBuffer(raw, heapAt, new Int32Array([PAGES]));

  const anchors = root.createMutable(d.arrayOf(d.u32, TAKERS));
  const owners = root.createMutable(d.arrayOf(d.atomic(d.u32), poolsOf.RECORD_PAGES + 1));
  const take = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const anchor = store.take(((id.x % 5) + 1) * poolsOf.PAGE_RECORDS);
      anchors.$[id.x] = anchor;
      if (anchor === 0) return;
      for (let k = d.u32(0); k < store.count(anchor); k++) std.atomicAdd(owners.$[store.pageOf(anchor, k)], 1);
    }),
  });
  const give = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      store.give(anchors.$[id.x]);
    }),
  });
  const settle = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      store.settle();
    }),
  });

  /** Takes under contention, settled by `settle` or by the recycle after; the pages taken once, the free ones, and the takes refused. */
  const round = async (settled: boolean) => {
    owners.write(Array.from({ length: poolsOf.RECORD_PAGES + 1 }, () => 0));
    take.dispatchWorkgroups(TAKERS / 64);
    if (settled) settle.dispatchWorkgroups(1);
    const counts = await owners.read();
    const taken = counts.flatMap((times, page) => (times > 0 ? [page] : []));
    expect(counts.filter((times) => times > 1)).toEqual([]);
    const [free, , refused, cut] = await words(heapAt, 4);
    if (settled) expect([cut, free! + taken.length]).toEqual([-1, PAGES]);
    // Every page the heap holds is taken once or free once
    give.dispatchWorkgroups(TAKERS / 64);
    store.recycle.dispatchWorkgroups(1);
    const [after, retired, , left] = await words(heapAt, 4);
    expect([after, retired, left]).toEqual([PAGES, 0, -1]);
    expect([...(await words(freeAt, PAGES))].sort((a, b) => a - b)).toEqual(Array.from({ length: PAGES }, (_, n) => n + 1));
    return { taken: taken.length, refused: refused! };
  };

  const first = await round(true);
  expect(first.taken).toBeGreaterThan(PAGES - 5);
  expect(first.refused).toBeGreaterThan(0);
  // Left unsettled, the recycle settles before it puts pages back
  expect((await round(false)).taken).toBeGreaterThan(PAGES - 5);
  root.destroy();
});
