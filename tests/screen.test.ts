import { frames } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it, onTestFinished } from 'vitest';
import { settled } from '../src/app/rows.ts';
import { createScene } from '../src/app/scene.ts';

it('samples in each screen pass only what a pass before it wrote, and binds the new targets after a resize', async () => {
  const { root } = recordingRoot();
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  const scene = await createScene(root, surface, { coverage: true });
  await settled(scene.rows);
  const loop = frames.create(root, (frame) => scene.frame(frame));
  onTestFinished(() => {
    loop.destroy();
    scene.destroy();
    surface.destroy();
    root.destroy();
  });
  const { screenPasses, screen } = scene;

  const written = new Set<string>();
  for (const { name, writes, reads } of screenPasses) {
    const sampled = reads.flatMap(({ from }) => Object.values(from));
    expect({ name, unwritten: sampled.filter((target) => !written.has(target)) }).toEqual({ name, unwritten: [] });
    for (const target of writes) written.add(target);
  }

  /** Per sampled target, whether the part binds the screen's texture of that name now. */
  const bound = () =>
    screenPasses.flatMap(({ name, reads }) =>
      reads.flatMap(({ part, from }) =>
        Object.entries(from).map(([key, target]) => `${name} ${key}: ${part.resources[key] === screen.textures[target]}`),
      ),
    );
  loop.run(0);
  const current = bound();
  expect(current.every((line) => line.endsWith('true'))).toBe(true);
  const depth = screen.textures.depth;
  // A smaller world rebuilds every target
  scene.setWorld(0.5);
  loop.run(1 / 60);
  expect(screen.textures.depth).not.toBe(depth);
  expect(bound()).toEqual(current);
});
