import { d } from 'typegpu';
import { expect, it, onTestFinished } from 'vitest';
import { Mode, SIDE, tileKey } from '../src/bricks.ts';
import { Kind, VOLUME } from '../src/cells.ts';
import { POOLS, RECORD_PAGES, recordIn, SKY } from '../src/pools.ts';
import { MARGIN } from '../src/terrain.ts';
import { landed } from './shoot.ts';

const W = (VOLUME / 16) ** 2;
const wrap = (n: number) => ((n % VOLUME) + VOLUME) % VOLUME;

async function windowAtPlain() {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { loam } = shot;
  loam.holdAt([4104, 246, -2040]);
  await shot.run(25);
  const { terrain, fluid } = loam;
  const corner = () => [(terrain.origins[0]!.x + MARGIN) / 16, (terrain.origins[0]!.y + MARGIN) / 16] as const;
  const [bx, bz] = corner();
  const keys: [number, number][] = [];
  const occupy = (left: number) => {
    for (let n = keys.length; terrain.water.leases.free > left; n++) {
      const x = -6000 + n % 100;
      const z = -5000 + Math.floor(n / 100);
      terrain.water.leases.transition(tileKey(x, z), { kind: 'claim', window: false });
      keys.push([x, z]);
      expect(keys.length).toBeLessThanOrEqual(POOLS);
    }
  };
  return { shot, loam, terrain, fluid, corner, bx, bz, keys, occupy };
}

it('queues a far wake at the window’s share and serves it when a slot is returned', async () => {
  const { shot, terrain, fluid, bx, bz, keys, occupy } = await windowAtPlain();
  occupy(W);
  const x = bx + VOLUME / 16;
  fluid.wake(x, bz);
  expect(terrain.claimedOf(x, bz)).toBe(-1);
  expect(fluid.pooled.waiting).toBe(1);
  expect(terrain.release(...keys[0]!)).toBe(true);
  await shot.run(12);
  expect(fluid.awakeSlots().some(([tx, tz]) => tx === x && tz === bz)).toBe(true);
});

it('hands off an unclaimed tile that received water since its last packet', async () => {
  const { shot, loam, terrain, fluid, bx, bz, occupy, corner } = await windowAtPlain();
  occupy(W);
  const x = bx * 16 + 8;
  const z = (bz + 3) * 16 + 8;
  expect(terrain.claimedOf(bx, bz + 3)).toBe(-1);
  const cells = await fluid.cells.read();
  const column = cells.columns[wrap(z) * VOLUME + wrap(x)]!;
  column.water += 2;
  const shelf = cells.spaces[cells.spaces.length - 1]!;
  column.shelves = 0x20000 | (cells.spaces.length - 1);
  shelf.floor = column.seen + 8;
  column.ceiling = shelf.floor - 1;
  shelf.ceiling = SKY;
  shelf.water = 0.75;
  shelf.top = shelf.floor + shelf.water;
  fluid.cells.write(cells);
  loam.freezeWater();
  loam.holdAt([4104 + 32, 246, -2040]);
  await shot.run(1);
  expect(corner()).not.toEqual([bx, bz]);
  const slot = terrain.claimedOf(bx, bz + 3);
  expect(slot, 'the departure is backed on the move frame').toBeGreaterThanOrEqual(0);
  const stored = await terrain.pools.read();
  const lane = (z & 15) * 16 + (x & 15);
  expect(stored.depths[slot * 256 + lane]).toBeCloseTo(column.water, 5);
  const record = recordIn(stored.words, slot, lane, 0);
  expect(record).toBeDefined();
  expect(stored.words[record!]! & 0x7fff).toBe(shelf.floor);
  const water = new Float32Array(new Uint32Array([stored.words[record! + 1]!]).buffer)[0];
  expect(water).toBeCloseTo(shelf.water, 5);
});

it('refuses the entire edit if there is no records room left for its bed', async () => {
  const { shot, loam, terrain, bx, bz } = await windowAtPlain();
  const x = (bx + 4) * 16 + 4;
  const z = (bz + 4) * 16 + 4;
  const y = loam.blocks.ground(x, z) + 2;
  const was = loam.blocks.get(x, y, z);
  expect(was).toBe(Kind.air);
  const offset = d.memoryLayoutOf(terrain.pools.dataType, (data) => data.heap.free).offset;
  shot.root.device.queue.writeBuffer(shot.root.unwrap(terrain.pools), offset, new Uint32Array([0]));
  await shot.run(12);
  loam.put(x, y, z, Kind.stone);
  expect(loam.blocks.get(x, y, z)).toBe(was);
});

it('holds queued stamp and restore work while reported records room is full', async () => {
  const { shot, loam, terrain, bx, bz } = await windowAtPlain();
  const x = (bx + 4) * SIDE + 4;
  const z = (bz + 4) * SIDE + 4;
  const y = loam.blocks.ground(x, z) + 2;
  const [tx, ty, tz] = [Math.floor(x / SIDE), Math.floor(y / SIDE), Math.floor(z / SIDE)];
  const before = loam.blocks.brickAt(tx, ty, tz);
  const offset = d.memoryLayoutOf(terrain.pools.dataType, (data) => data.heap.free).offset;
  const pages = (count: number) => shot.root.device.queue.writeBuffer(shot.root.unwrap(terrain.pools), offset, new Uint32Array([count]));
  const completed: number[] = [];
  pages(0);
  await shot.run(12);
  loam.blocks.stamp([{ min: [x, y, z], size: [1, 1, 1], bits: new Uint32Array([1]), kind: Kind.stone, mode: Mode.all }], () => {
    completed.push(loam.blocks.get(x, y, z));
  });
  loam.blocks.stamp((function* () {
    loam.blocks.restore([[tx, ty, tz, before]]);
    return [];
  })(), () => {
    terrain.refill(1);
    completed.push(Kind.air);
  });
  await shot.run(3);
  expect(completed).toEqual([]);
  expect(loam.blocks.working).toBe(true);
  expect(loam.blocks.get(x, y, z)).toBe(Kind.air);

  pages(RECORD_PAGES);
  await shot.run(12);
  expect(completed).toEqual([Kind.stone, Kind.air]);
  expect(loam.blocks.working).toBe(false);
  expect(loam.blocks.get(x, y, z)).toBe(Kind.air);
});

it('seals newly exposed unslotted tiles until the window has its share again', async () => {
  const { shot, loam, terrain, fluid, bx, bz, corner, keys, occupy } = await windowAtPlain();
  // Every current tile has a slot. One tile’s excess water must follow that departing slot.
  for (let z = 0; z < VOLUME / 16; z++) for (let x = 0; x < VOLUME / 16; x++) terrain.claim(bx + x, bz + z);
  occupy(0);
  const x = bx * 16 + 8;
  const z = (bz + 3) * 16 + 8;
  const cells = await fluid.cells.read();
  const column = cells.columns[wrap(z) * VOLUME + wrap(x)]!;
  column.water += 2;
  fluid.cells.write(cells);
  loam.freezeWater();
  for (const offset of [32, 64, 96]) {
    const before = corner();
    loam.holdAt([4104 + offset, 246, -2040]);
    await shot.run(1);
    expect(corner()).not.toEqual(before);
    expect(fluid.pooled.windowCap).toBe(true);
  }
  const old = terrain.claimedOf(bx, bz + 3);
  expect(old).toBeGreaterThanOrEqual(0);
  const stored = (await terrain.pools.read()).depths;
  expect(stored[old * 256 + (z & 15) * 16 + (x & 15)]).toBeCloseTo(column.water, 5);
  const [cx, cz] = corner();
  const target = [(cx + 7) * 16 + 8, (cz + 3) * 16 + 8] as const;
  const boundary = (bx + VOLUME / 16) * 16;
  const donor = await fluid.cells.read();
  const wet = donor.columns[wrap(z) * VOLUME + wrap(boundary - 1)]!;
  const dry = donor.columns[wrap(z) * VOLUME + wrap(boundary)]!;
  expect(terrain.claimedOf(Math.floor((boundary - 1) / 16), Math.floor(z / 16))).toBeGreaterThanOrEqual(0);
  expect(terrain.claimedOf(Math.floor(boundary / 16), Math.floor(z / 16))).toBe(-1);
  wet.water += 8;
  fluid.cells.write(donor);
  const source = fluid.stream(...target, { water: 50, seconds: 1 })!;
  loam.freezeWater();
  await shot.run(4);
  expect(terrain.claimedOf(cx + 7, cz + 3)).toBe(-1);
  expect(source.state).toEqual({ kind: 'blocked', reason: 'window capacity' });
  const blocked = await fluid.cells.read();
  expect(blocked.columns[wrap(z) * VOLUME + wrap(boundary)]!.water).toBe(dry.water);
  expect(blocked.columns[wrap(target[1]) * VOLUME + wrap(target[0])]!.water).toBe(0);
  for (const key of keys.slice(0, W)) terrain.release(...key);
  await shot.run(18);
  expect(fluid.pooled.windowCap).toBe(false);
  const opened = await fluid.cells.read();
  expect(opened.columns[wrap(target[1]) * VOLUME + wrap(target[0])]!.water).toBeGreaterThan(0);
  source.stop();
});
