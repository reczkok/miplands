import { expect, it, onTestFinished } from 'vitest';
import { Mode, SIDE, tileKey } from '../src/world/bricks.ts';
import { Kind } from '../src/world/cells.ts';
import { MARGIN } from '../src/terrain/terrain.ts';
import { landed } from './shoot.ts';

it('moves onto passive tiles and opens them after a credit return', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const { water, origins } = scene.terrain;
  scene.holdAt([4104, 246, -2040]);
  await shot.run(22);
  const old = origins[0]!.x;
  const full = water.pageLedger.reserve(water.pageLedger.room('window'), 'window')!;
  expect(full.pages).toBeGreaterThan(0);

  scene.holdAt([4104 + 128, 246, -2040]);
  await shot.run(1);
  expect(origins[0]!.x).not.toBe(old);
  expect(scene.fluid.pooled.windowCap).toBe(true);
  const x = origins[0]!.x + MARGIN + 8;
  const z = origins[0]!.y + MARGIN + 8;
  const key = tileKey(Math.floor(x / SIDE), Math.floor(z / SIDE));
  expect(water.live.has(key)).toBe(false);
  const pour = scene.fluid.stream(x, z, { water: 10, seconds: 1 })!;
  expect(pour.state).toMatchObject({ kind: 'blocked' });
  full.release();
  await shot.run(4);
  expect(water.live.has(key)).toBe(true);
  expect(pour.state).toMatchObject({ kind: 'granted' });
});

it('returns the page credits of dry edited tiles on departure', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const { blocks, terrain } = scene;
  const { water } = terrain;
  scene.freezeWater();
  const [x, z] = [4104, -2040];
  scene.holdAt([x, 246, z]);
  await shot.run(22);
  const ground = blocks.ground(x, z);
  const before = water.pageLedger.assigned;
  for (let n = 0; n < 4; n++) {
    const px = x + n * 128;
    blocks.stamp([{ min: [px, ground + 3, z], size: [1, 1, 1], bits: new Uint32Array([1]), kind: Kind.stone, mode: Mode.all }]);
    await shot.run(14);
    scene.holdAt([px + 128, 246, z]);
    await shot.run(14);
  }
  expect(water.pageLedger.assigned).toBe(before);
  const { words } = await terrain.pools.read();
  for (let n = 0; n < 4; n++) {
    const slot = terrain.claimedOf(Math.floor((x + n * 128) / SIDE), Math.floor(z / SIDE));
    expect(slot).toBeGreaterThanOrEqual(0);
    expect(words[slot]).toBe(0);
  }
}, 40_000);

it('keeps an awake lease when an arrival is passive and when it departs', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const { fluid, terrain } = scene;
  const { water } = terrain;
  const [x, z] = [4104, -2040];
  const farX = x + 128;
  const key = tileKey(Math.floor(farX / SIDE), Math.floor(z / SIDE));
  scene.holdAt([x, 246, z]);
  await shot.run(22);
  const source = fluid.stream(farX, z, { water: 10, seconds: 2 })!;
  await shot.run(12);
  const awake = water.leases.awakeAt(key);
  expect(awake?.state).toBe('active');
  const full = water.pageLedger.reserve(water.pageLedger.room('window'), 'window')!;
  expect(full.pages).toBeGreaterThan(0);
  scene.holdAt([farX, 246, z]);
  await shot.run(1);
  expect(source.state.kind).toBe('blocked');
  expect(water.live.has(key)).toBe(false);
  expect(water.leases.awakeAt(key)).toBe(awake);
  scene.holdAt([x, 246, z]);
  await shot.run(1);
  expect(water.leases.awakeAt(key)).toBe(awake);
  full.release();
}, 40_000);

it('keeps an open tile live while an edit over it waits for page credit, and lays its bed once credit returns', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const { blocks, terrain } = scene;
  const { water } = terrain;
  const [x, z] = [4104, -2040];
  const key = tileKey(Math.floor(x / SIDE), Math.floor(z / SIDE));
  scene.holdAt([x, 246, z]);
  await shot.run(22);
  expect(water.live.has(key)).toBe(true);
  const y = blocks.ground(x, z) + 4;
  const full = water.pageLedger.reserve(water.pageLedger.room('window'), 'window')!;
  scene.put(x, y, z, Kind.stone);
  await shot.run(4);
  expect([blocks.get(x, y, z), blocks.working, water.live.has(key)]).toEqual([Kind.air, true, true]);
  expect((await terrain.pools.read()).heap.refused).toBe(0);
  full.release();
  for (let n = 0; n < 60 && blocks.working; n++) await shot.run(1);
  await shot.run(8);
  expect([blocks.get(x, y, z), water.live.has(key), water.bedReceipts.deferred]).toEqual([Kind.stone, true, 0]);
}, 40_000);
