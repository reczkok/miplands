import { expect, it } from 'vitest';
import { Kind, VOLUME } from '../src/world/cells.ts';
import { landed } from './shoot.ts';

/** A generator pond in the lake district, by a cell of it and its surface. */
const POND = { x: -3077, z: -4981, surface: 42.85 };

const wrap = (n: number) => ((n % VOLUME) + VOLUME) % VOLUME;

it('admits a carved pond column again with the rest over its land as generated', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const { fluid, terrain } = scene;
  fluid.findsLakes = false;
  const holdAt = async (x: number) => {
    scene.holdAt([x, 60, POND.z]);
    for (let n = 0; n < 300 && terrain.landAt(POND.x, POND.z) === undefined; n++) await shot.run(1);
    await shot.run(60);
  };
  const columnAt = async () => {
    const cell = (await fluid.cells.read()).columns[wrap(POND.z) * VOLUME + wrap(POND.x)]!;
    expect([cell.owner.x, cell.owner.y]).toEqual([POND.x, POND.z]);
    return [cell.water, cell.rest];
  };
  await holdAt(POND.x);
  const bed = scene.blocks.ground(POND.x, POND.z);
  expect(bed).toBeLessThan(POND.surface);
  scene.freezeWater();
  const before = await columnAt();
  // One cell carved under the pond, then the window away and back: the rest stays the generator's
  // water over the land before the edit, as the slot's bed wrote it, not the carved depth
  scene.put(POND.x, bed - 1, POND.z, Kind.air);
  await shot.run(8);
  expect(scene.blocks.ground(POND.x, POND.z)).toBe(bed - 1);
  await holdAt(POND.x + 400);
  await holdAt(POND.x);
  expect(await columnAt()).toEqual(before);
  shot.destroy();
}, 300_000);
