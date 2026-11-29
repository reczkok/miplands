import { expect, it } from 'vitest';
import { Kind, SEA, VOLUME } from '../src/cells.ts';
import type { Loam } from '../src/scene.ts';
import { landed } from './shoot.ts';

/** The water over the columns of a box, summed, read from the GPU. */
async function waterIn(loam: Loam, x0: number, z0: number, x1: number, z1: number) {
  const cells = (await loam.fluid.cells.read()).columns;
  let sum = 0;
  for (let z = z0; z < z1; z++) for (let x = x0; x < x1; x++) sum += cells[(((z % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((x % VOLUME) + VOLUME) % VOLUME)]!.water;
  return sum;
}

it('keeps a spring pouring while the player is far, and a drain empties the pit', async () => {
  const shot = await landed(160, 90);
  const { loam } = shot;
  const home = [loam.player.position[0]!, loam.player.position[1]!, loam.player.position[2]!] as const;
  const [x, z] = [Math.floor(home[0]) + 4, Math.floor(home[2]) + 18];
  const ground = loam.blocks.ground(x, z);
  expect(ground).toBeGreaterThan(SEA + 2);
  const floor = ground - 6;
  for (let y = floor; y < ground + 4; y++) for (let dz = 0; dz < 8; dz++) for (let dx = 0; dx < 8; dx++) loam.put(x + dx, y, z + dz, Kind.air);
  loam.put(x + 4, floor, z + 4, Kind.spring);
  await shot.run(60 * 10);
  expect(loam.wells).toEqual({ standing: 1, pouring: 1 });
  const near = await waterIn(loam, x, z, x + 8, z + 8);
  // Twenty seconds far past the window, then back
  if (!loam.player.flying) loam.player.toggleFlying();
  loam.player.position.splice(0, 3, home[0] + 600, home[1] + 40, home[2]);
  await shot.run(60 * 20);
  expect(loam.wells).toEqual({ standing: 1, pouring: 1 });
  loam.player.position.splice(0, 3, ...home);
  await shot.run(60 * 4);
  const back = await waterIn(loam, x, z, x + 8, z + 8);
  console.log('spring near', near.toFixed(1), 'after 20 s away', back.toFixed(1));
  expect(back - near).toBeGreaterThan(40);
  // Swapped for a drain, the pit drains
  loam.put(x + 4, floor, z + 4, Kind.drain);
  await shot.run(60 * 40);
  const drained = await waterIn(loam, x, z, x + 8, z + 8);
  console.log('drained to', drained.toFixed(2));
  expect(drained).toBeLessThan(1);
  // Dug up, it is forgotten
  loam.put(x + 4, floor, z + 4, Kind.air);
  await shot.run(60);
  expect(loam.wells).toEqual({ standing: 0, pouring: 0 });
  shot.destroy();
}, 300_000);
