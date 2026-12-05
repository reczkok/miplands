import { expect, it, onTestFinished } from 'vitest';
import { Mode, SIDE, tileKey } from '../src/world/bricks.ts';
import { Kind } from '../src/world/cells.ts';
import { landed } from './shoot.ts';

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
  const { blocks, fluid, terrain } = scene;
  const { water } = terrain;
  const [x, z] = [4104, -2040];
  const farX = x + 128;
  const key = tileKey(Math.floor(farX / SIDE), Math.floor(z / SIDE));
  // A dry overhang keeps the tile sliced, and leaving it discards the bed pages it was laid with
  scene.freezeWater();
  scene.holdAt([farX, 246, z]);
  await shot.run(22);
  const before = water.pageLedger.assigned;
  const y = blocks.ground(farX, z) + 3;
  blocks.stamp([{ min: [farX, y, z], size: [1, 1, 1], bits: new Uint32Array([1]), kind: Kind.stone, mode: Mode.all }]);
  await shot.run(14);
  scene.holdAt([x, 246, z]);
  await shot.run(14);
  scene.freezeWater();
  expect(water.pageLedger.assigned).toBe(before);
  expect(water.sliceVersion(key)).not.toBe(0);
  expect(water.currentLayout(key)).toBe(false);

  // With no page credit left, the woken tile waits for its bed and arrives passive
  const full = water.pageLedger.reserve(water.pageLedger.room('window'), 'window')!;
  onTestFinished(() => full.release());
  expect(water.pageLedger.room('far')).toBe(0);
  const held = water.heldBeds;
  const source = fluid.stream(farX, z, { water: 10, seconds: 60 })!;
  for (let n = 0; n < 60 && !water.leases.awakeAt(key); n++) await shot.run(1);
  await shot.run(2);
  const awake = water.leases.awakeAt(key);
  expect(awake?.state).toBe('requested');
  expect(water.heldBeds).toBeGreaterThan(held);
  expect(source.state).toMatchObject({ kind: 'blocked', reason: 'bed pending' });

  scene.holdAt([farX, 246, z]);
  await shot.run(1);
  expect(source.state.kind).toBe('blocked');
  expect(water.live.has(key)).toBe(false);
  expect(water.leases.awakeAt(key)).toBe(awake);
  scene.holdAt([x, 246, z]);
  await shot.run(1);
  expect(source.state.kind).toBe('blocked');
  expect(water.live.has(key)).toBe(false);
  expect(water.leases.awakeAt(key)).toBe(awake);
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
