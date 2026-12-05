import { expect, it } from 'vitest';
import type { Tick } from '../src/tools/brushes.ts';
import { Kind } from '../src/world/cells.ts';
import { landed } from './shoot.ts';

/** A pit dug by a stroke, the body standing in it, the stroke undone: the body comes out onto the ground the undo puts back, on foot. */
it('lifts a body out of a pit whose dig is undone, onto the ground put back', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const { blocks, brushes, player } = scene;
  const x = Math.floor(player.position[0]!) + 6;
  const z = Math.floor(player.position[2]!);
  const ground = blocks.ground(x, z);
  const settle = async () => {
    for (let n = 0; n < 60 && blocks.working; n++) await shot.run(1);
    await shot.run(3);
  };

  const dig: Tick = { brush: 'sphere', target: { x, y: ground - 1, z, nx: 0, ny: 1, nz: 0 }, radius: 4, strength: 1, inverse: true, kind: Kind.soil };
  brushes.apply(dig);
  brushes.lift();
  await settle();
  const pit = blocks.ground(x, z);
  expect(pit).toBeLessThan(ground - 1);

  player.position.splice(0, 3, x + 0.5, pit, z + 0.5);
  await shot.run(4);
  // The pit fills from the water under the land, so the body stands in it swimming
  expect(player.position[1]).toBe(pit);

  expect(brushes.undo()).toBe(true);
  await settle();
  expect(blocks.ground(x, z)).toBe(ground);
  expect(player.position[1]).toBe(ground);
  expect(player.grounded).toBe(true);
  shot.destroy();
}, 120_000);
