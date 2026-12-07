import { frames } from '@typegpu/kit';
import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it, onTestFinished } from 'vitest';
import * as editorOf from '../src/terrain/editor.ts';
import * as terrainOf from '../src/terrain/terrain.ts';
import {
  LAKE_MASKS,
  MASKS_AT,
  MEMBERS_AT,
  SETTLED_ENTRIES,
  SETTLED_PROBES,
  SETTLED_SIDE,
  settledEntryOf,
  settledKeyOf,
} from '../src/water/pools/schema.ts';
import * as lakesOf from '../src/water/lakes.ts';
import { tileKey } from '../src/world/bricks.ts';
import * as blocksOf from '../src/world/blocks.ts';

it('caps settled-water CPU probe window at SETTLED_PROBES (32) and preserves lease on overflow', () => {
  const { root } = recordingRoot();
  let terrain!: terrainOf.Terrain;
  const blocks = blocksOf.create(
    (x, z) => terrain.landAt(x, z),
    (draft) => terrain.water.reserveEdit(draft),
  );
  terrain = terrainOf.create(root, (editing) => editorOf.create(root, blocks, editing));
  onTestFinished(() => {
    terrain.destroy();
    root.destroy();
  });

  // Claim and mark a tile as holding written water so `terrain.settle` can settle it
  const prepare = (bx: number, bz: number) => {
    const slot = terrain.claim(bx, bz);
    expect(slot).toBeGreaterThanOrEqual(0);
    terrain.watered(bx, bz);
    expect(terrain.poolOf(bx, bz)).toBe(slot);
    return slot;
  };

  // Every `(n * SETTLED_SIDE, 0)` hashes to settledEntryOf === 0
  for (let n = 0; n < SETTLED_PROBES; n++) {
    const bx = n * SETTLED_SIDE;
    expect(settledEntryOf(bx, 0)).toBe(0);
    prepare(bx, 0);
    expect(terrain.settle(bx, 0, n)).toBe(true);
    expect(terrain.recorded(bx, 0)).toBe(true);
  }

  // The 33rd colliding tile exceeds the WGSL 32-probe window: must fail and keep its live lease
  const overflowBx = SETTLED_PROBES * SETTLED_SIDE;
  expect(settledEntryOf(overflowBx, 0)).toBe(0);
  const overflowSlot = prepare(overflowBx, 0);
  expect(terrain.settle(overflowBx, 0, SETTLED_PROBES)).toBe(false);
  expect(terrain.recorded(overflowBx, 0)).toBe(false);
  expect(terrain.poolOf(overflowBx, 0)).toBe(overflowSlot);

  // Slot 32 (the 33rd slot) must still be untouched, so a tile hashing directly to it succeeds
  expect(settledEntryOf(0, SETTLED_PROBES)).toBe(SETTLED_PROBES);
  prepare(0, SETTLED_PROBES);
  expect(terrain.settle(0, SETTLED_PROBES, SETTLED_PROBES + 1)).toBe(true);
  expect(terrain.recorded(0, SETTLED_PROBES)).toBe(true);
});

it('leaves no orphan CPU slot reservation when a queued settle is cancelled before dispatch', async () => {
  const runCancelScenario = async (queueSecondBeforeCancel: boolean) => {
    const { root } = recordingRoot();
    const device = root.device as GPUDevice;
    const origWriteBuffer = device.queue.writeBuffer.bind(device.queue);
    // SettleJob has 8 u32 words (32 bytes): tile(2), slot, index, entry, key, level, lake
    const SETTLE_JOB_WORDS = 8;
    const SETTLE_BUFFER_BYTES = 64 * SETTLE_JOB_WORDS * 4;
    const capturedEntries: { bx: number; bz: number; entry: number }[] = [];
    Object.assign(device.queue, {
      writeBuffer(buffer: GPUBuffer, bufferOffset: number, data: BufferSource, dataOffset?: number, size?: number) {
        if (buffer.size === SETTLE_BUFFER_BYTES && data instanceof Uint32Array) {
          const start = dataOffset ?? 0;
          const words = size ?? data.length - start;
          const view = new Int32Array(data.buffer, data.byteOffset + start * 4, words);
          for (let at = 0; at < words; at += SETTLE_JOB_WORDS) {
            capturedEntries.push({ bx: view[at]!, bz: view[at + 1]!, entry: data[start + at + 4]! });
          }
        }
        return origWriteBuffer(buffer, bufferOffset, data, dataOffset, size);
      },
    });

    let terrain!: terrainOf.Terrain;
    const blocks = blocksOf.create(
      (x, z) => terrain.landAt(x, z),
      (draft) => terrain.water.reserveEdit(draft),
    );
    terrain = terrainOf.create(root, (editing) => editorOf.create(root, blocks, editing));
    await terrain.later();
    const loop = frames.create(root, (frame) => terrain.record(frame, 3850.5, 60, -2735.5));
    onTestFinished(() => {
      loop.destroy();
      terrain.destroy();
      root.destroy();
    });

    const prepare = (bx: number, bz: number) => {
      const slot = terrain.claim(bx, bz);
      expect(slot).toBeGreaterThanOrEqual(0);
      terrain.watered(bx, bz);
      return slot;
    };

    // Both (0, 0) and (-SETTLED_SIDE, 0) hash to settledEntryOf === 0
    expect(settledEntryOf(0, 0)).toBe(0);
    expect(settledEntryOf(-SETTLED_SIDE, 0)).toBe(0);

    prepare(0, 0);
    prepare(-SETTLED_SIDE, 0);

    expect(terrain.settle(0, 0, 0)).toBe(true);
    if (queueSecondBeforeCancel) {
      expect(terrain.settle(-SETTLED_SIDE, 0, 1)).toBe(true);
      // Waking (0, 0) via bed() cancels its queued settle before GPU dispatch
      terrain.bed(0, 0, 0, 1, 0);
    } else {
      terrain.bed(0, 0, 0, 1, 0);
      expect(terrain.recorded(0, 0)).toBe(false);
      expect(terrain.settle(-SETTLED_SIDE, 0, 1)).toBe(true);
    }

    loop.run(1 / 60);

    expect(capturedEntries).toEqual([{ bx: -SETTLED_SIDE, bz: 0, entry: 0 }]);
    expect(terrain.recorded(0, 0)).toBe(false);
    expect(terrain.recorded(-SETTLED_SIDE, 0)).toBe(true);
  };

  await runCancelScenario(false);
  await runCancelScenario(true);
});

it('does not alias lake membership across SETTLED_SIDE (128-tile) wraps', () => {
  const { root } = recordingRoot();
  const device = root.device as GPUDevice;
  const origWriteBuffer = device.queue.writeBuffer.bind(device.queue);
  let members: Uint32Array | undefined;
  Object.assign(device.queue, {
    writeBuffer(buffer: GPUBuffer, bufferOffset: number, data: BufferSource, dataOffset?: number, size?: number) {
      if (bufferOffset === MEMBERS_AT && data instanceof Uint32Array) members = data.slice();
      return origWriteBuffer(buffer, bufferOffset, data, dataOffset, size);
    },
  });
  let terrain!: terrainOf.Terrain;
  const blocks = blocksOf.create(
    (x, z) => terrain.landAt(x, z),
    (draft) => terrain.water.reserveEdit(draft),
  );
  terrain = terrainOf.create(root, (editing) => editorOf.create(root, blocks, editing));
  onTestFinished(() => {
    terrain.destroy();
    root.destroy();
  });

  const membership = new Map<number, number[]>([[tileKey(0, 0), []]]);
  terrain.lake = lakesOf.create(membership, () => true, 0);
  expect(members).toBeDefined();
  const has = (bx: number, bz: number) => {
    const tag = settledKeyOf(bx, bz) >>> 0 || 1;
    let at = settledEntryOf(bx, bz);
    for (let n = 0; n < SETTLED_PROBES; n++) {
      if (members![at] === 0) return false;
      if (members![at] === tag) return true;
      at = (at + 1) & (SETTLED_ENTRIES - 1);
    }
    return false;
  };
  expect(has(0, 0)).toBe(true);
  expect(has(SETTLED_SIDE, 0)).toBe(false);
});

it('preserves earlier lakes mask slots when switching reservoirs', async () => {
  const { root } = recordingRoot();
  const device = root.device as GPUDevice;
  const origWriteBuffer = device.queue.writeBuffer.bind(device.queue);
  const masks = new Uint32Array(LAKE_MASKS * 8);
  const lakeWords: number[] = [];
  const LAKE_JOB_WORDS = 8;
  const LAKE_BUFFER_BYTES = lakesOf.MOST * LAKE_JOB_WORDS * 4;
  Object.assign(device.queue, {
    writeBuffer(buffer: GPUBuffer, bufferOffset: number, data: BufferSource, dataOffset?: number, size?: number) {
      if (data instanceof Uint32Array && bufferOffset >= MASKS_AT && bufferOffset < MEMBERS_AT) {
        const start = dataOffset ?? 0;
        const words = size ?? data.length - start;
        masks.set(data.subarray(start, start + words), (bufferOffset - MASKS_AT) / 4);
      }
      if (buffer.size === LAKE_BUFFER_BYTES && data instanceof Int32Array) {
        const start = dataOffset ?? 0;
        const words = size ?? data.length - start;
        for (let at = 0; at < words; at += LAKE_JOB_WORDS) lakeWords.push(data[start + at + 6]!);
      }
      return origWriteBuffer(buffer, bufferOffset, data, dataOffset, size);
    },
  });
  let terrain!: terrainOf.Terrain;
  const blocks = blocksOf.create(
    (x, z) => terrain.landAt(x, z),
    (draft) => terrain.water.reserveEdit(draft),
  );
  terrain = terrainOf.create(root, (editing) => editorOf.create(root, blocks, editing));
  await terrain.later();
  const loop = frames.create(root, (frame) => terrain.record(frame, 3850.5, 60, -2735.5));
  onTestFinished(() => {
    loop.destroy();
    terrain.destroy();
    root.destroy();
  });

  const makeTile = (otherCol: number) => {
    const heights = new Int16Array(256).fill(32);
    heights[otherCol] = lakesOf.OTHER;
    return heights;
  };
  terrain.lake = lakesOf.create(new Map([[tileKey(0, 0), makeTile(0)]]), () => true, 0);
  loop.run(1 / 60);
  terrain.lake = lakesOf.create(new Map([[tileKey(1, 0), makeTile(1)]]), () => true, 0);
  loop.run(1 / 60);

  expect(lakeWords).toEqual([2, 3]);
  expect(masks[0]).toBe(0b01);
  expect(masks[8]).toBe(0b10);
});
