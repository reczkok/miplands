import { frames } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import type { TgpuBuffer, TgpuRoot } from 'typegpu';
import { expect, it } from 'vitest';
import * as terrainOf from '../src/terrain.ts';

const { LEVELS, SPAN, STEP } = terrainOf;

/** A buffer's words, copied to the CPU. */
async function wordsOf(root: TgpuRoot, buffer: TgpuBuffer<never>) {
  const gpu = root.unwrap(buffer);
  const staged = root.device.createBuffer({ size: gpu.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = root.device.createCommandEncoder();
  encoder.copyBufferToBuffer(gpu, 0, staged, 0, gpu.size);
  root.device.queue.submit([encoder.finish()]);
  await staged.mapAsync(GPUMapMode.READ);
  const words = new Uint32Array(staged.getMappedRange().slice(0));
  staged.destroy();
  return words;
}

/** The terrain's maps, looks and volume after it follows the eye through `path`, a frame at each point. */
async function filledAlong(root: TgpuRoot, path: readonly (readonly [number, number])[]) {
  const terrain = terrainOf.create(root);
  await terrain.initAsync();
  const moves: number[] = [];
  const loop = frames.create(root, (frame) => {
    const [x, z] = path[moves.length]!;
    moves.push(terrain.record(frame, x, 220, z).moved);
  });
  for (let i = 0; i < path.length; i++) loop.run(i / 60);
  const filled = {
    origins: terrain.origins.map((origin) => [origin.x, origin.y]),
    maps: await wordsOf(root, terrain.maps as TgpuBuffer<never>),
    looks: await wordsOf(root, terrain.looks as TgpuBuffer<never>),
    volume: await wordsOf(root, terrain.volume as TgpuBuffer<never>),
    moves,
  };
  loop.destroy();
  terrain.destroy();
  return filled;
}

it('scrolls a map that follows the eye to the columns a whole fill gives, from each direction', async () => {
  const root = await gpuRoot();
  const to = [4096 + 8, -2048 + 8] as const;
  const whole = await filledAlong(root, [to]);
  const reach = STEP * 8;
  for (const [dx, dz] of [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]] as const) {
    const from = [to[0] - dx * reach, to[1] - dz * reach] as const;
    const scrolled = await filledAlong(root, [from, to]);
    expect(scrolled.moves[1]! & 0b1111, `levels 0 to 3 move from ${dx}, ${dz}`).toBe(0b1111);
    let compared = 0;
    for (let level = 0; level < LEVELS; level++) {
      if (scrolled.origins[level]!.join() !== whole.origins[level]!.join()) continue;
      const at = level * SPAN * SPAN;
      expect(scrolled.maps.subarray(at, at + SPAN * SPAN), `level ${level}'s map from ${dx}, ${dz}`).toEqual(whole.maps.subarray(at, at + SPAN * SPAN));
      expect(scrolled.looks.subarray(at * 2, (at + SPAN * SPAN) * 2), `level ${level}'s looks from ${dx}, ${dz}`).toEqual(whole.looks.subarray(at * 2, (at + SPAN * SPAN) * 2));
      compared++;
    }
    expect(compared, `levels compared from ${dx}, ${dz}`).toBeGreaterThanOrEqual(4);
    // The volume, standing over the land, fills from level 0's base, which scrolls with its map
    expect(scrolled.volume.filter((word) => word !== 0).length).toBeGreaterThan(scrolled.volume.length / 8);
    expect(scrolled.volume, `the volume from ${dx}, ${dz}`).toEqual(whole.volume);
  }
  root.destroy();
}, 120_000);
