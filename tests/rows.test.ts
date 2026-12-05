import { frames } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it, onTestFinished, vi } from 'vitest';
import { settled, watch } from '../src/app/rows.ts';
import { createScene } from '../src/app/scene.ts';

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
  const scene = await createScene(root, surface, { tell });
  const stop = vi.fn();
  const lose = vi.fn();
  watch(scene.rows, { stop, lose });
  await settled(scene.rows);
  const loop = frames.create(root, (frame) => scene.frame(frame));
  onTestFinished(() => {
    loop.destroy();
    scene.destroy();
    surface.destroy();
    root.destroy();
  });
  let seconds = 0;
  const run = (count: number) => {
    for (let n = 0; n < count; n++) loop.run((seconds += 1 / 60));
  };
  return { scene, run, tell, stop, lose };
}

it('plays on without heavy effects that failed to compile, and digs', async () => {
  const { scene, run, tell, stop, lose } = await failingScene('Mushroom');
  expect([scene.rows.heavy.now.state, scene.rows.edits.now.state]).toEqual(['failed', 'ready']);
  run(4);
  scene.use('dig');
  scene.use('big');
  run(4);
  expect(tell).not.toHaveBeenCalledWith('The land is still getting ready');
  expect([stop.mock.calls.length, lose.mock.calls.length]).toEqual([0, 0]);
});

it('stops the session when laying edits fails to compile', async () => {
  const { scene, run, stop, lose } = await failingScene('derive');
  expect(scene.rows.edits.now.state).toBe('failed');
  expect(stop).toHaveBeenCalledExactlyOnceWith(new Error('derive failed'), scene.rows.edits);
  expect(lose).not.toHaveBeenCalled();
  run(2);
});
