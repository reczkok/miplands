import { expect, it, onTestFinished } from 'vitest';
import { SIDE } from '../src/world/bricks.ts';
import { Kind } from '../src/world/cells.ts';
import { landed } from './shoot.ts';

it('settles an admitted edit through a stand-alone bed', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const { terrain, blocks } = scene;
  scene.holdAt([4104, 246, -2040]);
  await shot.run(22);
  const x = 4100;
  const z = -2042;
  const y = blocks.ground(x, z) + 4;
  const [bx, bz] = [Math.floor(x / SIDE), Math.floor(z / SIDE)];
  const status = terrain.water.bedReceipts;
  const before = status.published;
  scene.put(x, y, z, Kind.stone);
  for (let n = 0; n < 300 && (blocks.working || blocks.get(x, y, z) !== Kind.stone); n++) await shot.run(1);
  expect(blocks.get(x, y, z)).toBe(Kind.stone);
  await shot.run(16);
  expect(status.published).toBeGreaterThan(before);
  expect(status.pending).toBe(0);
  expect(status.deferred).toBe(0);
  expect(terrain.claimedOf(bx, bz)).toBeGreaterThanOrEqual(0);
});
