import { frames } from '@typegpu/kit';
import { expect, it, onTestFinished, vi } from 'vitest';
import { VIEWS } from '../src/app/reach.ts';
import { settled } from '../src/app/rows.ts';

/** WebGPU's default buffer limits, which a View distance past today's asks past. */
const DEFAULT = { maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 };

// A View distance sizes the land's lists as the modules load, so each loads them again under its
// own address, on the least device the page accepts at it: WebGPU's defaults, and past today's
// View the largest binding the page checks the adapter for
it.each(VIEWS)(
  'loads at View %s× on the least device the page takes for it',
  async (view) => {
    vi.resetModules();
    Object.assign(globalThis, { location: { search: `?dev&view=${view}&water=1` } });
    const { LARGEST_BINDING } = await import('../src/render/faces.ts');
    const { createScene } = await import('../src/app/scene.ts');
    const { gpuRoot } = await import('@typegpu/kit/testing/dawn');
    const { offscreenSurface } = await import('@typegpu/kit/testing');
    const raised = view > 1 && {
      maxStorageBufferBindingSize: Math.max(DEFAULT.maxStorageBufferBindingSize, LARGEST_BINDING),
      maxBufferSize: Math.max(DEFAULT.maxBufferSize, LARGEST_BINDING),
    };
    const root = await gpuRoot({ optionalFeatures: ['indirect-first-instance'], ...(raised && { limits: raised }) });
    const surface = offscreenSurface(root, { width: 64, height: 36, format: 'rgba8unorm' });
    const scene = await createScene(root, surface);
    await settled(scene.rows);
    const loop = frames.create(root, (frame) => scene.frame(frame));
    onTestFinished(() => {
      loop.destroy();
      scene.destroy();
      surface.destroy();
      root.destroy();
    });
    for (let n = 0; n < 30; n++) {
      loop.run(n / 60);
      await root.device.queue.onSubmittedWorkDone();
    }
    expect(
      scene.stats().faces.some((count) => count > 0),
      'the land listed its faces',
    ).toBe(true);
    expect(scene.stats().lost, 'faces lost past their regions’ parts').toEqual(scene.stats().lost.map(() => 0));
  },
  120_000,
);
