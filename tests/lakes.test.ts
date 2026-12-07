import { expect, it } from 'vitest';
import { tileKey } from '../src/world/bricks.ts';
import { create, find, OTHER, outsideOf, SEA_STILL, SURVEYED } from '../src/water/lakes.ts';

it('blends a tile only toward the tiles beside it the reservoir owns and has drawn', () => {
  // Three tiles in a row along x, their beds wholly under the water
  const [west, middle, east] = [tileKey(0, 0), tileKey(1, 0), tileKey(2, 0)];
  const lake = create(new Map([west, middle, east].map((key) => [key, Array.from({ length: 256 }, () => 30)])), () => true, 0);
  lake.redrawn(new Map());
  expect(lake.sides(middle)).toBe(0b11);

  // East wakes: its record keeps the level its water left, so the middle blends toward it no more and is drawn again
  lake.leave(east);
  expect(lake.sides(middle)).toBe(0b10);
  expect(lake.wanted?.has(middle)).toBe(true);
  lake.redrawn(lake.wanted!);

  // Taken back, it waits for its record: the middle blends toward it only once it is dispatched
  lake.joining(east);
  expect(lake.sides(middle)).toBe(0b10);
  lake.dispatched(east, lake.head);
  expect(lake.sides(middle)).toBe(0b11);
  expect(lake.wanted?.has(middle)).toBe(true);
});

it('keeps another body of water in one of its tiles out of the lake', async () => {
  // In tile 0, 0: the lake's rows under a dry ridge at z 8, and the sea's past it
  const at = (x: number, z: number) => (x >= 0 && z >= 0 && x < 16 && z < 16 && z !== 8 ? SEA_STILL | 30 : 50);
  const survey = async (blocks: readonly (readonly [number, number])[]) => {
    const columns = new Uint32Array(blocks.length * SURVEYED * SURVEYED);
    blocks.forEach(([x0, z0], n) => {
      for (let i = 0; i < SURVEYED * SURVEYED; i++)
        columns[n * SURVEYED * SURVEYED + i] = at(x0 + (i % SURVEYED), z0 + Math.floor(i / SURVEYED));
    });
    return columns;
  };
  const found = await find(survey, 2, 2);
  const heights = found && 'members' in found ? found.members.get(tileKey(0, 0))! : undefined;
  expect(heights?.[2 * 16 + 2]).toBe(30);
  expect(heights?.[9 * 16 + 2]).toBe(OTHER);
  // Rows 9 to 15: columns 144 to 255
  expect([...outsideOf(heights!)!]).toEqual([0, 0, 0, 0, 0xffff0000, 0xffffffff, 0xffffffff, 0xffffffff]);
  // Only the lake's columns hold its water
  const lake = create(found && 'members' in found ? found.members : new Map(), () => true, 0);
  expect(lake.water).toBeCloseTo(128 * (lake.head - 30), 3);
});
