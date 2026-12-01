import { expect, it, onTestFinished } from 'vitest';
import { SEA, VOLUME } from '../src/cells.ts';
import { SIDE } from '../src/bricks.ts';
import { MARGIN } from '../src/terrain.ts';
import { landed } from './shoot.ts';

it('keeps full-depth queries and lava pools at their captured columns through a window scroll', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { blocks, fluid, player, terrain } = shot.loam;
  player.toggleFlying();
  player.position.splice(0, 3, 4104, 260, -2040);
  await shot.run(24);

  // Use dry land in the middle of the departing strip, well outside the player's small probe.
  const west = terrain.origins[0]!.x + MARGIN;
  const north = terrain.origins[0]!.y + MARGIN;
  const x = west + SIDE / 2;
  const z = Array.from({ length: VOLUME - 2 * SIDE }, (_, n) => north + SIDE + n)
    .find((z) => blocks.ground(x, z) > SEA + 6 && (fluid.waterAt(x, z) ?? 1) === 0);
  expect(z, 'a dry column in the departing strip').toBeDefined();
  fluid.pour(x, z!, { lava: 10, seconds: 1 });
  await shot.run(24);
  await shot.run(3, 0);
  const depth = fluid.depthsAt(x, z!)!;
  expect(depth.lava).toBeGreaterThan(0.1);
  expect(depth.ground).toBe((await terrain.grounds.read())[(z! - north) * VOLUME + x - west]);
  const before = fluid.pools(64).find((pool) => Math.floor(pool.x / SIDE) === Math.floor(x / SIDE)
    && Math.floor(pool.z / SIDE) === Math.floor(z! / SIDE));
  expect(before, 'a lava pool in the departing strip').toBeDefined();
  expect(fluid.depthsAt(x + VOLUME, z!)).toBeUndefined();

  shot.loam.holdAt([west + VOLUME / 2 + SIDE, 260, north + VOLUME / 2]);
  await shot.run(1, 0);
  expect(terrain.origins[0]!.x + MARGIN).toBe(west + SIDE);
  expect.soft(fluid.depthsAt(x + VOLUME, z!), 'new strip has no captured depth yet').toBeUndefined();
  const captured = fluid.pools(64).find((pool) => Math.floor(pool.x / SIDE) === Math.floor(x / SIDE)
    && Math.floor(pool.z / SIDE) === Math.floor(z! / SIDE));
  expect(captured, 'lava pool stays at its captured world position and height').toEqual(before);

  await shot.run(9);
  expect(fluid.depthsAt(x + VOLUME, z!)).toBeDefined();
  expect(fluid.depthsAt(x, z!)).toBeUndefined();
}, 90_000);
