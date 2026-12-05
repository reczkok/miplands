import { expect, it } from 'vitest';
import { landed } from './shoot.ts';

it('reads each copy of the maps at the corners it was copied with, though the levels moved before it came back', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const { player, terrain } = scene;
  player.toggleFlying();
  const [x0, z] = [Math.floor(player.position[0]!), Math.floor(player.position[2]!)];
  // The land along a flight east, read standing at stops whose columns level 0 holds wherever the flight puts it
  const STEP = 24;
  const stops = [48, 72, 96].map((dx) => x0 + dx);
  const probes = (at: number) => Array.from({ length: 9 }, (_, n) => [at - 20 + n * 5, z + ((n * 7) % 21) - 10] as const);
  const reference = new Map<string, number | undefined>();
  for (const at of stops) {
    player.position[0] = at;
    await shot.run(30);
    for (const [x, pz] of probes(at)) reference.set(`${x},${pz}`, terrain.landAt(x, pz));
  }
  player.position[0] = x0;
  await shot.run(30);

  // Frames back to back, each a step on: the copies the first frames make come back after the
  // levels have moved on, while later reads wait for room
  const frame = scene.frame;
  scene.frame = (each) => {
    player.position[0]! += STEP;
    frame(each);
  };
  await shot.busy(6);
  scene.frame = frame;
  let checked = 0;
  for (let n = 0; n < 6; n++) {
    await shot.run(1);
    for (const at of stops) {
      for (const [x, pz] of probes(at)) {
        const read = terrain.landAt(x, pz);
        if (read === undefined) continue;
        expect(read, `${x},${pz} after ${n + 1} frames`).toBe(reference.get(`${x},${pz}`));
        checked++;
      }
    }
  }
  expect(checked).toBeGreaterThan(100);
  shot.destroy();
});
