import { expect, it } from 'vitest';
import { Kind, VOLUME } from '../src/world/cells.ts';
import { landed } from './shoot.ts';

const wrap = (column: number) => ((column % VOLUME) + VOLUME) % VOLUME;

/**
 * A column walled round, its ground's water a cell deep under a dry cell, a deck a cell thick
 * over that, and the deck's own water two deep: the body on the ground reads the water holding
 * its feet, exactly a cell deep, not the deck's over it.
 */
it('reads the water a cell deep under a deck with a dry gap', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const [x, z] = [Math.floor(scene.player.position[0]!) + 7, Math.floor(scene.player.position[2]!) + 8];
  const ground = Math.max(...Array.from({ length: 9 }, (_, n) => scene.blocks.ground(x + (n % 3) - 1, z + Math.floor(n / 3) - 1)));
  for (let y = ground - 3; y < ground + 9; y++) {
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx || dz || y < ground || y === ground + 2) scene.put(x + dx, y, z + dz, Kind.stone);
      }
    }
  }
  await shot.run(6);
  const all = await scene.fluid.cells.read();
  const column = all.columns[wrap(z) * VOLUME + wrap(x)]!;
  const first = column.shelves & 0x1ffff;
  const spaces = all.spaces.slice(first, first + (column.shelves >>> 17));
  expect(spaces.map((space) => space.floor)).toEqual([ground + 3]);
  column.water = 1;
  spaces[0]!.water = 2;
  scene.freezeWater();
  scene.fluid.cells.write(all);

  const { player } = scene;
  player.position.splice(0, 3, x + 0.5, ground, z + 0.5);
  await shot.run(8);
  expect(player.position[1]).toBe(ground);
  expect(player.swimming).toBe(true);
  expect(player.depth).toBe(1);
  shot.destroy();
}, 90_000);

/** The same shaft with its ground's water three deep and the deck higher: a body dropped into it splashes at that pool's top. */
it('splashes a body falling into water under a deck at that water, not the deck’s', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const [x, z] = [Math.floor(scene.player.position[0]!) + 7, Math.floor(scene.player.position[2]!) + 8];
  const ground = Math.max(...Array.from({ length: 9 }, (_, n) => scene.blocks.ground(x + (n % 3) - 1, z + Math.floor(n / 3) - 1)));
  for (let y = ground - 3; y < ground + 12; y++) {
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx || dz || y < ground || y === ground + 5) scene.put(x + dx, y, z + dz, Kind.stone);
      }
    }
  }
  await shot.run(6);
  const all = await scene.fluid.cells.read();
  const column = all.columns[wrap(z) * VOLUME + wrap(x)]!;
  const first = column.shelves & 0x1ffff;
  const spaces = all.spaces.slice(first, first + (column.shelves >>> 17));
  expect(spaces.map((space) => space.floor)).toEqual([ground + 6]);
  column.water = 3;
  spaces[0]!.water = 2;
  scene.freezeWater();
  scene.fluid.cells.write(all);

  const { player } = scene;
  player.position.splice(0, 3, x + 0.5, ground + 3.2, z + 0.5);
  const entered: number[] = [];
  for (let n = 0; n < 30; n++) {
    await shot.run(1);
    for (const event of player.events) if (event.told === 'enteredWater') entered.push(event.at[1]);
  }
  expect(entered).toEqual([ground + 3]);
  expect(player.swimming).toBe(true);
  shot.destroy();
}, 90_000);
