import { frames } from '@typegpu/kit';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { expect, it } from 'vitest';
import { STORAGE_BUFFERS } from '../src/water/fluid.ts';
import { createScene, QUALITY } from '../src/app/scene.ts';
import { tally } from '../src/app/tally.ts';
import { settled } from '../src/app/rows.ts';

it('frees every buffer and texture a scene made, twice on one root, leaves still compiling the second time', async () => {
  const root = await gpuRoot(STORAGE_BUFFERS > 8 ? { limits: { maxStorageBuffersPerShaderStage: STORAGE_BUFFERS } } : {});
  const held = tally(root.device);
  const surface = offscreenSurface(root, { width: 160, height: 90, format: 'rgba8unorm' });
  const baseline = { buffers: held.buffers - held.uniforms, textures: held.textures };
  const before = new Map(held.by);
  for (let cycle = 0; cycle < 2; cycle++) {
    const scene = await createScene(root, surface, QUALITY.medium);
    await settled(scene.rows);
    // A preset that asks for the leaves the load left out compiles them behind the frames: the
    // second scene is destroyed while they still compile
    const grown = scene.setQuality(QUALITY.high);
    if (cycle === 0) await grown;
    const loop = frames.create(root, (frame) => scene.frame(frame));
    for (let n = 0; n < 8; n++) {
      loop.run(n / 60);
      await root.device.queue.onSubmittedWorkDone();
    }
    loop.destroy();
    scene.destroy();
    await grown;
    const left = [...held.by].filter(([label, bytes]) => bytes !== (before.get(label) ?? 0));
    expect({ buffers: held.buffers - held.uniforms, textures: held.textures, left }).toEqual({ ...baseline, left: [] });
  }
  surface.destroy();
  root.destroy();
}, 120_000);
