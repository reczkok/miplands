import { expect, it, onTestFinished } from 'vitest';
import { Kind, VOLUME } from '../src/world/cells.ts';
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
