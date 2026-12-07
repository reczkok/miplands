import { expect, it, onTestFinished } from 'vitest';
import { Kind, VOLUME } from '../src/world/cells.ts';
import { landed } from './shoot.ts';

const wrap = (column: number) => ((column % VOLUME) + VOLUME) % VOLUME;

async function stackedRooms() {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const [x, z] = [Math.floor(scene.player.position[0]!) + 7, Math.floor(scene.player.position[2]!) + 8];
  const floors = Array.from({ length: 9 }, (_, n) => scene.blocks.ground(x + (n % 3) - 1, z + Math.floor(n / 3) - 1));
  const base = Math.max(...floors) + 3;
  const decks = Array.from({ length: 5 }, (_, n) => base + n * 5);
  for (let y = base - 1; y < base + 24; y++) {
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx || dz || (y - base + 1) % 5 === 0) scene.put(x + dx, y, z + dz, Kind.stone);
      }
    }
  }
  await shot.run(6);

  async function read() {
    const all = await scene.fluid.cells.read();
    const column = all.columns[wrap(z) * VOLUME + wrap(x)]!;
    const first = column.shelves & 0x1ffff;
    const spaces = all.spaces.slice(first, first + (column.shelves >>> 17));
    return { all, column, spaces };
  }

  return { shot, scene, x, z, base, decks, read };
}

it('lets the player swim in the fifth flooded deck of a column', async () => {
  const { shot, scene, x, z, decks, read } = await stackedRooms();
  const { all, spaces } = await read();
  expect(spaces.map((space) => space.floor)).toEqual(decks);
  for (const space of spaces) space.water = 2;
  spaces[4]!.kept.x = 1;
  scene.freezeWater();
  scene.fluid.cells.write(all);

  const player = scene.player;
  player.toggleFlying();
  player.position.splice(0, 3, x + 0.5, decks[4]! + 0.1, z + 0.5);
  await shot.run(4);
  player.toggleFlying();
  await shot.run(2);
  expect(player.swimming).toBe(true);
  expect(scene.fluid.currentAt(...player.position)).toEqual({ x: 0.5, z: 0, ground: false });
  expect(player.position[0]).toBeGreaterThan(x + 0.5);
}, 90_000);

it('attaches a spring to its named open cell under stacked decks', async () => {
  const { shot, scene, x, z, base, read } = await stackedRooms();
  scene.put(x, base + 1, z, Kind.stone);
  scene.put(x, base, z, Kind.spring);
  await shot.run(12);

  const capped = await read();
  expect(
    capped.spaces.map((space) => space.water),
    'a spring with a solid outlet has no interval',
  ).toEqual([0, 0, 0, 0, 0]);

  scene.put(x, base + 1, z, Kind.air);
  await shot.run(12);
  const open = await read();
  expect(open.spaces[0]!.floor).toBe(base + 1);
  expect(open.spaces[0]!.water).toBeGreaterThan(0.5);
  expect(open.spaces.slice(1).map((space) => space.water)).toEqual([0, 0, 0, 0]);
}, 90_000);
