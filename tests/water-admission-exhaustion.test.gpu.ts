import { expect, it, onTestFinished } from 'vitest';
import { stampIndex, type Shape } from '../src/blocks.ts';
import { Mode, SIDE } from '../src/bricks.ts';
import { Kind, VOLUME } from '../src/cells.ts';
import { RECORD_PAGES, WINDOW_PAGES } from '../src/pools.ts';
import { MARGIN } from '../src/terrain.ts';
import { landed } from './shoot.ts';

function decks(x: number, y: number, z: number, width: number, depth: number, layers: number): Shape {
  const size = [width, 2 * layers - 1, depth] as const;
  const bits = new Uint32Array(Math.ceil(size[0] * size[1] * size[2] / 32));
  for (let layer = 0; layer < layers; layer++) {
    for (let dz = 0; dz < depth; dz++) for (let dx = 0; dx < width; dx++) {
      const bit = stampIndex(dx, layer * 2, dz, width, depth);
      bits[bit >>> 5]! |= 1 << (bit & 31);
    }
  }
  return { min: [x, y, z], size, bits, kind: Kind.stone, mode: Mode.all };
}

it('keeps deck water and lava while moving after far beds spend their available credit', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { loam } = shot;
  const { terrain, blocks, fluid } = loam;
  loam.holdAt([4104, 246, -2040]);
  await shot.run(22);
  const x = terrain.origins[0]!.x + MARGIN + VOLUME;
  const z = terrain.origins[0]!.y + MARGIN;
  blocks.stamp([
    decks(x, 400, z, 7 * SIDE, 4 * SIDE, 21),
    decks(x, 400, z + 4 * SIDE, 3 * SIDE, SIDE, 1),
  ]);
  await shot.run(45);
  expect(terrain.water.pageLedger.room('far')).toBe(0);
  expect(terrain.water.bedReceipts.published).toBeGreaterThanOrEqual(31);
  expect(terrain.water.bedReceipts.deferred).toBe(0);
  expect((await terrain.pools.read()).heap.free).toBe(WINDOW_PAGES);

  const wetX = 4100;
  const wetZ = -2042;
  const lavaX = 4114;
  const lavaZ = -2028;
  const y = Math.max(...Array.from({ length: 64 }, (_, n) =>
    blocks.ground(wetX - 4 + (n % 8), wetZ - 4 + Math.floor(n / 8)))) + 4;
  const revision = blocks.bricks.revision;
  blocks.stamp([decks(wetX - 4, y, wetZ - 4, 8, 8, 1)]);
  for (let n = 0; n < 300 && blocks.working; n++) await shot.run(1);
  expect([blocks.bricks.revision - revision, blocks.get(wetX, y, wetZ)], 'the slab goes in at full far credit').toEqual([1, Kind.stone]);
  await shot.run(8);
  fluid.pour(wetX, wetZ, { y: y + 1.5, water: 30, seconds: 0.4 });
  fluid.pour(lavaX, lavaZ, { lava: 20, seconds: 0.4 });
  await shot.run(10);
  loam.freezeWater();

  const read = async () => {
    const cells = await fluid.cells.read();
    const at = (cx: number, cz: number) => cells.columns[(cz & (VOLUME - 1)) * VOLUME + (cx & (VOLUME - 1))]!;
    const water = at(wetX, wetZ);
    const first = water.shelves & 0x1ffff;
    const shelf = cells.spaces.slice(first, first + (water.shelves >>> 17)).find((gap) => gap.floor === y + 1);
    expect(shelf).toBeDefined();
    return [shelf!.water, at(lavaX, lavaZ).lava] as const;
  };
  const was = await read();
  expect(was[0], 'wet deck').toBeGreaterThan(0.01);
  expect(was[1], 'live lava').toBeGreaterThan(0.01);
  for (const dx of [-128, -256, -384, -512, -384, -256, -128, 0]) {
    const previous = terrain.origins[0]!.x;
    loam.holdAt([4104 + dx, 246, -2040]);
    await shot.run(1);
    expect(terrain.origins[0]!.x).not.toBe(previous);
  }
  const back = await read();
  expect(back[0]).toBeCloseTo(was[0], 5);
  expect(back[1]).toBeCloseTo(was[1], 5);
  const heap = (await terrain.pools.read()).heap;
  expect(heap.free).toBeLessThan(RECORD_PAGES);
  expect(heap.refused).toBe(0);
}, 45_000);
