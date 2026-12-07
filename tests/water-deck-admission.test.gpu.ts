import { expect, it, onTestFinished } from 'vitest';
import { Mode, SIDE, tileKey } from '../src/world/bricks.ts';
import { Kind, VOLUME } from '../src/world/cells.ts';
import { recordIn } from '../src/water/pools.ts';
import { landed } from './shoot.ts';

async function deckScene(cleanup: (f: () => void) => void) {
  const shot = await landed(160, 90);
  cleanup(() => shot.destroy());
  const { scene } = shot;
  const { blocks, fluid, terrain } = scene;
  const [x, z] = [4104, -2040];
  scene.holdAt([x, 246, z]);
  await shot.run(22);
  const ground = Math.max(...Array.from({ length: 64 }, (_, n) => blocks.ground(x - 4 + (n % 8), z - 4 + Math.floor(n / 8))));
  const deck = (y: number) =>
    blocks.stamp([
      { min: [x - 4, y, z - 4], size: [8, 1, 8], bits: new Uint32Array(2).fill(0xffffffff), kind: Kind.stone, mode: Mode.all },
    ]);
  const column = async () => {
    const cells = await fluid.cells.read();
    const cell = cells.columns[(z & (VOLUME - 1)) * VOLUME + (x & (VOLUME - 1))]!;
    const start = cell.shelves & 0x1ffff;
    return cells.spaces.slice(start, start + (cell.shelves >>> 17));
  };
  const stored = async () => {
    const data = await terrain.pools.read();
    const words = new Float32Array(Uint32Array.from(data.words).buffer);
    const slot = terrain.claimedOf(Math.floor(x / SIDE), Math.floor(z / SIDE));
    const lane = (z & (SIDE - 1)) * SIDE + (x & (SIDE - 1));
    const shelves = [];
    for (let k = 0; ; k++) {
      const at = recordIn(data.words, slot, lane, k);
      if (at === undefined) break;
      shelves.push({ floor: data.words[at]! & 0x7fff, water: words[at + 1]! });
    }
    return shelves;
  };
  return { shot, scene, fluid, terrain, x, z, ground, deck, column, stored };
}

it('bounds a positive deck source at the sampled Fill level', async () => {
  const { shot, fluid, x, z, ground, deck, column } = await deckScene(onTestFinished);
  const y = ground + 5;
  deck(y);
  await shot.run(8);
  fluid.pour(x, z, { reach: 3, y: y + 1.5, water: 30, seconds: 0.4, top: y + 1.25 });
  await shot.run(8);
  const shelf = (await column()).find(({ floor }) => floor === y + 1)!;
  expect(shelf.water).toBeGreaterThan(0.01);
  expect(shelf.water).toBeLessThanOrEqual(0.25001);
}, 40_000);

it('keeps new deck space and existing water across an immediate reslice and departure', async () => {
  const { shot, scene, fluid, terrain, x, z, ground, deck, column, stored } = await deckScene(onTestFinished);
  const y = ground + 4;
  deck(y);
  await shot.run(8);
  fluid.pour(x, z, { reach: 2, y: y + 1.5, water: 14, seconds: 0.4 });
  await shot.run(8);
  scene.freezeWater();
  const was = (await column()).find(({ floor }) => floor === y + 1)!.water;
  expect(was).toBeGreaterThan(0.01);
  const before = terrain.floor;
  // Hold the previous bed's receipt back while complete revisions continue to install.
  const capture = terrain.water.captureBeds;
  terrain.water.captureBeds = () => {};
  deck(y + 8);
  await shot.run(1);
  deck(y + 16);
  scene.holdAt([x, 278, z]);
  await shot.run(1);
  expect(terrain.floor).not.toBe(before);
  scene.holdAt([x - 128, 278, z]);
  await shot.run(1);
  const out = await stored();
  expect(out.map(({ floor }) => floor)).toContain(y + 17);
  expect(out.find(({ floor }) => floor === y + 1)?.water).toBeCloseTo(was, 5);
  terrain.water.captureBeds = capture;
  scene.holdAt([x, 246, z]);
  await shot.run(4);
  const back = await column();
  expect(back.map(({ floor }) => floor)).toContain(y + 17);
  expect(back.find(({ floor }) => floor === y + 1)?.water).toBeCloseTo(was, 5);
}, 40_000);

it('keeps a paid edit live while its replacement bed waits to be encoded', async () => {
  const { shot, scene, fluid, terrain, x, z, ground, deck, column } = await deckScene(onTestFinished);
  const { water } = terrain;
  const y = ground + 4;
  deck(y);
  await shot.run(8);
  fluid.pour(x, z, { reach: 2, y: y + 1.5, water: 14, seconds: 0.4 });
  await shot.run(8);
  scene.freezeWater();
  const depth = (await column()).find(({ floor }) => floor === y + 1)!.water;
  expect(depth).toBeGreaterThan(0.01);

  const bx = Math.floor(x / SIDE);
  const bz = Math.floor(z / SIDE);
  const key = tileKey(bx, bz);
  const prepare = water.prepareBed;
  let held = false;
  water.prepareBed = (tile, ...args) => {
    if (tile !== key) return prepare(tile, ...args);
    held = true;
    return undefined;
  };
  onTestFinished(() => {
    water.prepareBed = prepare;
  });

  deck(y + 8);
  for (let n = 0; n < 30; n++) {
    if (held) break;
    await shot.run(1);
  }
  expect(held).toBe(true);
  expect(scene.blocks.get(x, y + 8, z)).toBe(Kind.stone);
  expect(water.live.has(key), 'a paid revision keeps its tile open during bed scheduling').toBe(true);
  const outlet = fluid.stream(x, z, { water: 1, seconds: 1 })!;
  expect(outlet.state.kind).toBe('granted');
  outlet.stop();
  const previousFloor = terrain.floor;
  scene.holdAt([x, 278, z]);
  await shot.run(1);
  expect(terrain.floor).not.toBe(previousFloor);
  expect(water.live.has(key)).toBe(true);
  const before = await column();
  expect(before.find(({ floor }) => floor === y + 1)?.water).toBeCloseTo(depth, 5);
  expect(before.some(({ floor }) => floor === y + 9)).toBe(false);

  water.prepareBed = prepare;
  await shot.run(8);
  const after = await column();
  expect(after.some(({ floor }) => floor === y + 9)).toBe(true);
  expect(after.find(({ floor }) => floor === y + 1)?.water).toBeCloseTo(depth, 5);
  expect(water.live.has(key)).toBe(true);
}, 40_000);
