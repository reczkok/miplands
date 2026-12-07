import { d } from 'typegpu';
import { expect, it, onTestFinished } from 'vitest';
import { Kind, VOLUME } from '../src/world/cells.ts';
import { RECORD_PAGES } from '../src/water/pools.ts';
import { MARGIN } from '../src/terrain/terrain.ts';
import { landed } from './shoot.ts';

it('holds a requested tile when its bed cannot publish all of its records', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const { fluid, terrain } = scene;
  scene.holdAt([4104, 246, -2040]);
  await shot.run(25);
  const { x: ox, y: oz } = terrain.origins[0]!;
  const x = ox + MARGIN + VOLUME + 2;
  const z = oz + MARGIN + VOLUME / 2 + 8;
  const bx = Math.floor(x / 16);
  const bz = Math.floor(z / 16);
  const ground = terrain.landAt(x, z)!;
  expect(ground).toBeGreaterThan(0);

  const offset = d.memoryLayoutOf(terrain.pools.dataType, (data) => data.heap.free).offset;
  shot.root.device.queue.writeBuffer(shot.root.unwrap(terrain.pools), offset, new Uint32Array([0]));
  scene.put(x, ground + 2, z, Kind.stone);
  for (let n = 0; n < 60 && scene.blocks.get(x, ground + 2, z) !== Kind.stone; n++) await shot.run(1);
  fluid.wake(bx, bz);
  await shot.run(16);

  expect(terrain.claimedOf(bx, bz), 'the tile has a requested slot').toBeGreaterThanOrEqual(0);
  expect(
    fluid.awakeSlots().some(([tx, tz]) => tx === bx && tz === bz),
    'a refused bed cannot step',
  ).toBe(false);

  shot.root.device.queue.writeBuffer(shot.root.unwrap(terrain.pools), offset, new Uint32Array([RECORD_PAGES]));
  await shot.run(12);
  const awakened = fluid.awakeSlots().find(([tx, tz]) => tx === bx && tz === bz);
  expect(awakened, 'the same request succeeds once there is room').toBeDefined();
  const [, , , index] = awakened!;
  const rims = (await terrain.rims.read()).slice(index * 64, (index + 1) * 64);
  expect(Math.min(...rims.map((rim) => rim.x)), 'the successful attempt publishes its generated rims').toBeGreaterThan(100);
});
