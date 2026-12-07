import { expect, it } from 'vitest';
import { placeOf } from '../src/world/bricks.ts';
import { lakeNear } from './lake.ts';
import { landed } from './shoot.ts';

/** The lake of 87,000 columns east of the start, far past the window. */
const LAKE = [5670, -2593] as const;

it('gives a woken tile of a lake its water from the reservoir, so the water is held once', async () => {
  const shot = await landed(160, 90);
  const { fluid, terrain } = shot.scene;
  const lake = fluid.startLake((await lakeNear(LAKE, 1024)).members);
  await shot.run(30);
  const key = [...lake.owned].find(
    (tile) => lake.levelOf(tile)! > 0 && [...lake.members.get(tile)!].some((h) => h < lake.levelOf(tile)! - 1),
  )!;
  const [bx, bz] = placeOf(key);
  const before = lake.water;
  shot.scene.freezeWater();
  fluid.wake(bx, bz);
  for (let n = 0; n < 120 && terrain.water.leases.at(key)?.filled !== true; n++) await shot.run(1);
  expect(lake.owns(key)).toBe(false);
  const slot = terrain.claimedOf(bx, bz);
  const depths = (await terrain.pools.read()).depths;
  let held = 0;
  for (let n = 0; n < 256; n++) held += depths[slot * 256 + n]!;
  expect(held).toBeGreaterThan(16);
  expect(before - lake.water).toBeCloseTo(held, -1);
  shot.destroy();
}, 300_000);
