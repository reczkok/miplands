import { frames } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it, onTestFinished, vi } from 'vitest';
import { settled, watch } from '../src/rows.ts';
import { createScene } from '../src/scene.ts';

/** A scene whose compiles of pipelines labelled `failing` reject, with what it tells the player and what its rows stop. */
async function failingScene(failing: string) {
  const { root } = recordingRoot();
  const device = root.device as GPUDevice;
  for (const name of ['createComputePipelineAsync', 'createRenderPipelineAsync'] as const) {
    const create = (device[name] as (descriptor: GPUPipelineDescriptorBase) => Promise<unknown>).bind(device);
    Object.assign(device, { [name]: (descriptor: GPUPipelineDescriptorBase) => (descriptor.label === failing ? Promise.reject(new Error(`${failing} failed`)) : create(descriptor)) });
  }
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  const tell = vi.fn();
  const loam = await createScene(root, surface, { tell });
  const stop = vi.fn();
  const lose = vi.fn();
  watch(loam.rows, { stop, lose });
  await settled(loam.rows);
  const loop = frames.create(root, (frame) => loam.frame(frame));
  onTestFinished(() => {
    loop.destroy();
    loam.destroy();
    surface.destroy();
    root.destroy();
  });
  let seconds = 0;
  const run = (count: number) => {
    for (let n = 0; n < count; n++) loop.run((seconds += 1 / 60));
  };
  return { loam, run, tell, stop, lose };
}

it('plays on without heavy effects that failed to compile, and digs', async () => {
  const { loam, run, tell, stop, lose } = await failingScene('Mushroom');
  expect([loam.rows.heavy.now.state, loam.rows.edits.now.state]).toEqual(['failed', 'ready']);
  run(4);
  loam.use('dig');
  loam.use('big');
  run(4);
  expect(tell).not.toHaveBeenCalledWith('The land is still getting ready');
  expect([stop.mock.calls.length, lose.mock.calls.length]).toEqual([0, 0]);
});

it('stops the session when laying edits fails to compile', async () => {
  const { loam, run, stop, lose } = await failingScene('derive');
  expect(loam.rows.edits.now.state).toBe('failed');
  expect(stop).toHaveBeenCalledExactlyOnceWith(new Error('derive failed'), loam.rows.edits);
  expect(lose).not.toHaveBeenCalled();
  run(2);
});
