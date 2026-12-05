import { expect, it } from 'vitest';
import { CATCHUP } from '../src/app/scene.ts';
import { landed } from './shoot.ts';

/**
 * One gameplay clock: a frame two seconds long, as after a stall, advances the player, a charge's
 * fuse and a burst's age by `CATCHUP` each, and the rest of it is dropped.
 */
it('advances what simulates by at most CATCHUP in one long frame', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const { player, blocks } = scene;
  const [x, z] = [Math.floor(player.position[0]!), Math.floor(player.position[2]!)];
  scene.apply({ command: 'set', cell: [x + 6, blocks.ground(x + 6, z) - 1, z] });
  scene.setOffBig([x + 40.5, blocks.ground(x + 40, z + 40), z + 40.5]);
  player.face(0, 0);
  player.keys.add('KeyW');
  // The next frame comes two seconds after this one
  await shot.run(1, 2);
  const charge = scene.charges[0]!;
  const burst = scene.bursts[0]!;
  const [fuse, age, time, along] = [charge.fuse, burst.age, scene.clock.time, player.position[2]!];
  await shot.run(1);
  expect(scene.clock.dt).toBeCloseTo(CATCHUP, 6);
  expect(scene.clock.time - time).toBeCloseTo(CATCHUP, 6);
  expect(fuse - charge.fuse).toBeCloseTo(CATCHUP, 6);
  expect(burst.age - age).toBeCloseTo(CATCHUP, 6);
  // A walk, 4.5 cells a second, goes 0.45 cells
  expect(along - player.position[2]!).toBeCloseTo(4.5 * CATCHUP, 2);
  shot.destroy();
}, 120_000);
