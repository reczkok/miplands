import { expect, it, onTestFinished } from 'vitest';
import { Kind, STOREYS, VOLUME } from '../src/world/cells.ts';
import { landed } from './shoot.ts';

const wrap = (n: number) => ((n % VOLUME) + VOLUME) % VOLUME;

it('carries water upward and keeps the floor’s flow when a roof is lowered over a running channel', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const { fluid } = scene;
  const x = Math.floor(scene.player.position[0]!) + 7;
  const z = Math.floor(scene.player.position[2]!) + 7;
  const floor = Math.max(scene.blocks.ground(x, z), scene.blocks.ground(x + 1, z)) + 5;
  for (let cx = x; cx <= x + 1; cx++) {
    scene.put(cx, floor - 1, z, Kind.stone);
    scene.put(cx, floor + 5, z, Kind.stone);
  }
  await shot.run(8);
  const deckAt = (all: Awaited<ReturnType<typeof fluid.cells.read>>, cx: number, bottom: number) => {
    const shelves = all.columns[wrap(z) * VOLUME + wrap(cx)]!.shelves;
    const first = shelves & 0x1ffff;
    const deck = all.spaces.slice(first, first + (shelves >>> 17)).find((space) => space.floor === bottom);
    expect(deck, `deck at x=${cx}, floor=${bottom}`).toBeDefined();
    return deck!;
  };

  const initial = await fluid.cells.read();
  deckAt(initial, x, floor).water = 3;
  fluid.cells.write(initial);
  await shot.run(2, 0);
  const before = await fluid.cells.read();
  const upstream = deckAt(before, x, floor);
  const downstream = deckAt(before, x + 1, floor);
  expect(upstream.kept.x).toBeGreaterThan(0);
  const total = upstream.water + downstream.water + deckAt(before, x, floor + 6).water;

  // Stop fixed steps while the edit is applied so only the remap can change water or flow.
  scene.put(x, floor + 1, z, Kind.stone);
  scene.put(x, floor + 2, z, Kind.stone);
  scene.put(x, floor + 3, z, Kind.stone);
  scene.put(x, floor + 4, z, Kind.stone);
  await shot.run(8, 0);
  const result = await fluid.cells.read();
  const lower = deckAt(result, x, floor);
  const upper = deckAt(result, x, floor + 6);
  expect(lower.ceiling).toBe(floor + 1);
  expect(lower.water).toBeCloseTo(1, 5);
  expect(upper.water).toBeGreaterThan(1);
  expect(lower.water + upper.water + deckAt(result, x + 1, floor).water).toBeCloseTo(total, 5);
  expect(lower.out.x).toBe(upstream.out.x);
  expect(lower.kept.x).toBe(upstream.kept.x);
});

it('keeps overhanging dry columns dry and non-negative across vertical reslices above ground', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const { fluid, terrain } = scene;

  const initial = await fluid.cells.read();
  const baseX = Math.floor(scene.player.position[0]! / 4) * 4;
  const baseZ = Math.floor(scene.player.position[2]! / 4) * 4;
  let origin: readonly [number, number] | undefined;
  outer: for (const oz of [0, 4, -4, 8, -8, 12, -12]) {
    for (const ox of [0, 4, -4, 8, -8, 12, -12]) {
      let dry = true;
      for (let dz = 0; dz < 4 && dry; dz++) {
        for (let dx = 0; dx < 4 && dry; dx++) {
          const cx = baseX + ox + dx;
          const cz = baseZ + oz + dz;
          const col = initial.columns[wrap(cz) * VOLUME + wrap(cx)]!;
          if (col.owner.x !== cx || col.owner.y !== cz || col.water !== 0 || col.rest !== 0) dry = false;
        }
      }
      if (dry) {
        origin = [baseX + ox, baseZ + oz];
        break outer;
      }
    }
  }
  expect(origin, 'a dry 4×4 level-2 cell near spawn').toBeDefined();
  const [x0, z0] = origin!;
  const bases = Array.from({ length: 16 }, (_, n) => initial.columns[wrap(z0 + (n >> 2)) * VOLUME + wrap(x0 + (n & 3))]!.seen);
  const maxBase = Math.max(...bases);
  const lowFloor = terrain.floor;
  const highFloor = Math.ceil((maxBase + 6) / 16) * 16;
  const overhangBottom = highFloor - 4;
  const overhangTop = highFloor + 20;

  // A 4×4 overhanging slab lifts level 2 so the volume floor can rise above the ground beneath it.
  for (let y = overhangBottom; y < overhangTop; y++) {
    for (let dz = 0; dz < 4; dz++) {
      for (let dx = 0; dx < 4; dx++) scene.put(x0 + dx, y, z0 + dz, Kind.stone);
    }
  }
  await shot.run(12);

  const riseTo = async (y: number, expected: number) => {
    scene.holdAt([x0 + 2, y, z0 + 2]);
    for (let n = 0; n < 80 && terrain.floor !== expected; n++) await shot.run(1);
    expect(terrain.floor).toBe(expected);
    await shot.run(8);
  };

  const readSquare = async () => {
    const all = await fluid.cells.read();
    return Array.from({ length: 16 }, (_, n) => {
      const col = all.columns[wrap(z0 + (n >> 2)) * VOLUME + wrap(x0 + (n & 3))]!;
      const first = col.shelves & 0x1ffff;
      const spaces = all.spaces.slice(first, first + (col.shelves >>> 17));
      return { col, spaces };
    });
  };

  scene.freezeWater();
  await riseTo(highFloor + STOREYS / 2, highFloor);
  const raised = await readSquare();
  expect(
    raised.map(({ col }) => col.seen),
    'ground height stays at the bed under the overhang when floor rises above it',
  ).toEqual(bases);

  await riseTo(lowFloor + STOREYS / 2, lowFloor);
  const dropped = await readSquare();
  expect(Math.min(...dropped.map(({ col }) => col.water)), 'ground depth never goes negative on reslice').toBeGreaterThanOrEqual(0);
  expect(dropped.reduce((sum, { col, spaces }) => sum + col.water + spaces.reduce((s, sp) => s + sp.water, 0), 0)).toBe(0);

  scene.freezeWater();
  for (let round = 0; round < 2; round++) {
    await riseTo(highFloor + STOREYS / 2, highFloor);
    await riseTo(lowFloor + STOREYS / 2, lowFloor);
  }
  await shot.run(16);
  const settled = await readSquare();
  const totalWater = settled.reduce((sum, { col, spaces }) => sum + Math.max(col.water, 0) + spaces.reduce((s, sp) => s + sp.water, 0), 0);
  expect(totalWater, 'repeated vertical reslices synthesize no water').toBe(0);
}, 120_000);
