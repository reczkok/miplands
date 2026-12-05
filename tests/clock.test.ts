import { frames } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it, onTestFinished } from 'vitest';
import { CATCHUP, createScene } from '../src/app/scene.ts';
import { settled } from '../src/app/rows.ts';

/**
 * A recorded scene whose player flies forward over a burst spreading beside it, with one more
 * frame `dt` seconds long to come. A recording root never reads the land back, so flight is what
 * moves the player.
 */
async function flyingOver(dt: number) {
  const { root } = recordingRoot();
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  const scene = await createScene(root, surface);
  await settled(scene.rows);
  const loop = frames.create(root, (frame) => scene.frame(frame));
  onTestFinished(() => {
    loop.destroy();
    scene.destroy();
    surface.destroy();
    root.destroy();
  });
  let seconds = 0;
  for (let n = 0; n < 4; n++) loop.run((seconds += 1 / 60));
  const { player } = scene;
  scene.setOffBig([player.position[0]! + 40.5, 60, player.position[2]! + 40.5]);
  player.toggleFlying();
  player.face(0, 0);
  player.keys.add('KeyW');
  loop.run((seconds += 1 / 60));
  const burst = scene.bursts[0]!;
  const [age, time, at] = [burst.age, scene.clock.time, [...player.position]];
  loop.run((seconds += dt));
  return { dt: scene.clock.dt, time: scene.clock.time - time, age: burst.age - age, at, now: [...player.position] };
}

/**
 * One gameplay clock: a frame two seconds long, as after a stall, advances the clock, a burst's
 * age and the player by `CATCHUP` each, and the rest of it is dropped.
 */
it('advances what simulates by at most CATCHUP in one long frame', async () => {
  const stalled = await flyingOver(2);
  const caught = await flyingOver(CATCHUP);
  expect(stalled.dt).toBeCloseTo(CATCHUP, 6);
  expect(stalled.time).toBeCloseTo(CATCHUP, 6);
  expect(stalled.age).toBeCloseTo(CATCHUP, 6);
  expect(stalled.at).toEqual(caught.at);
  expect(stalled.now[2]).not.toBeCloseTo(stalled.at[2]!, 2);
  for (let axis = 0; axis < 3; axis++) expect(stalled.now[axis]).toBeCloseTo(caught.now[axis]!, 6);
});
