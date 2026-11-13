import { frames } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import { Kind } from '../src/cells.ts';
import { createScene } from '../src/scene.ts';

it('creates no GPU objects in a steady frame, nor in one that rebuilds the land', async () => {
  const { root, log } = recordingRoot();
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  const loam = await createScene(root, surface);
  const loop = frames.create(root, (frame) => loam.frame(frame));
  let frame = 0;
  /** Runs frames, and returns how many dispatches they recorded. */
  const run = (count: number) => {
    const from = log.events.length;
    for (let n = 0; n < count; n++) loop.run(frame++ / 60);
    return log.events.slice(from).filter((event) => event === 'dispatch').length;
  };

  /** Moves far enough that every level follows, and changes a cell there. */
  const leave = () => {
    loam.player.position[0] += 600;
    const [x, , z] = loam.player.position.map(Math.floor) as [number, number, number];
    loam.put(x, 60, z, Kind.lamp);
  };

  // A mesh pool compiles its own kernel as each shape goes in, while loading: the Cinderknolls'
  // box, the wisps' core and ring, and the birds' box; and noise's 2D and 3D gradients fill their caches
  expect(log.blocking).toBe(6);
  run(4);
  // A readback makes each of its staging buffers at its first copy into it, so three rebuilds
  // go by before the mirror's and the face counts' rings are whole. The first night makes one
  // bind group more.
  for (let n = 0; n < 3; n++) {
    leave();
    run(4);
  }
  loam.day.hour = 23;
  run(30);
  const before = log.counts();
  const submitted = log.submissions;
  const steady = run(30); // long enough to bake the sky again
  expect(log.counts()).toEqual(before);
  expect(log.submissions).toBe(submitted + 30);

  leave();
  loam.day.skip();
  expect(run(30)).toBeGreaterThan(steady);
  expect(log.counts()).toEqual(before);
  expect(log.blocking).toBe(6);
  loam.destroy();
});
