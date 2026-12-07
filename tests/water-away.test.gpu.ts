import { expect, it, onTestFinished } from 'vitest';
import { tileKey } from '../src/world/bricks.ts';
import { VOLUME } from '../src/world/cells.ts';
import { WINDOW_TILES } from '../src/water/pools.ts';
import { MARGIN } from '../src/terrain/terrain.ts';
import { landed } from './shoot.ts';

it('keeps a blocked spring after 30 seconds, without spending its requested duration', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  scene.holdAt([4104, 246, -2040]);
  await shot.run(25);
  const { fluid, terrain } = scene;
  const origin = terrain.origins[0]!;
  const x = origin.x + MARGIN + VOLUME + 8;
  const z = origin.y + MARGIN + VOLUME / 2 + 8;
  const key = (n: number) => tileKey(-6000 + (n % 100), -5000 + Math.floor(n / 100));
  for (let n = 0; terrain.water.leases.free > WINDOW_TILES; n++) {
    terrain.water.leases.transition(key(n), { kind: 'claim', window: false });
  }
  let ended = 0;
  const source = fluid.stream(x, z, { water: 2, seconds: 1, ended: () => ended++ })!;
  await shot.run(630, 1 / 20);
  expect(ended).toBe(0);
  expect(terrain.claimedOf(Math.floor(x / 16), Math.floor(z / 16))).toBe(-1);

  terrain.release(-6000, -5000);
  await shot.run(100);
  expect(ended, 'the original spring runs once its tile acquires a slot').toBe(1);
  source.stop();
}, 120_000);
