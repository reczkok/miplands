import { expect, it } from 'vitest';
import { Mode, type Unadmitted } from '../src/world/blocks.ts';
import { Kind, VOLUME } from '../src/world/cells.ts';
import { recordIn } from '../src/water/pools.ts';
import { MARGIN } from '../src/terrain/terrain.ts';
import { landed } from './shoot.ts';

const mod = (n: number) => ((n % VOLUME) + VOLUME) % VOLUME;

it('keeps the water a shaft shares with three rooms off it, step by step', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const [x, z] = [Math.floor(scene.player.position[0]!) + 6, Math.floor(scene.player.position[2]!) + 12];
  // A block of stone seven across and five deep on the land, its top 22 over its highest ground
  let [low, high] = [Infinity, -Infinity];
  for (let i = 0; i < 7; i++) {
    for (let k = 0; k < 5; k++) {
      low = Math.min(low, scene.blocks.ground(x + i, z + k));
      high = Math.max(high, scene.blocks.ground(x + i, z + k));
    }
  }
  const floor = high;
  for (let y = low; y < floor + 22; y++) for (let i = 0; i < 7; i++) for (let k = 0; k < 5; k++) scene.put(x + i, y, z + k, Kind.stone);
  // A shaft down its second column to its floor, and three rooms off it, each three tall
  for (let y = floor; y < floor + 22; y++) scene.put(x + 1, y, z + 2, Kind.air);
  const rooms = [3, 9, 15];
  for (const over of rooms) {
    for (let y = floor + over; y < floor + over + 3; y++)
      for (let i = 2; i < 6; i++) for (let k = 1; k < 4; k++) scene.put(x + i, y, z + k, Kind.air);
  }
  await shot.run(30);

  const columns = Array.from({ length: 35 }, (_, n) => [x + (n % 7), z + Math.floor(n / 7)] as const);
  const read = () => scene.fluid.cells.read();
  /** The water the block's columns hold in all their spaces, and the top of the shaft's. */
  const held = async () => {
    const { columns: cells, spaces } = await read();
    let total = 0;
    for (const [cx, cz] of columns) {
      const cell = cells[mod(cz) * VOLUME + mod(cx)]!;
      expect([cell.owner.x, cell.owner.y]).toEqual([cx, cz]);
      total += cell.water;
      for (let k = 0; k < cell.shelves >>> 17; k++) total += spaces[(cell.shelves & 0x1ffff) + k]!.water;
    }
    return { total, shaft: floor + cells[mod(z + 2) * VOLUME + mod(x + 1)]!.water };
  };

  // The shaft stands nearly full, and each room a little: the rooms off a room column are its spaces
  const all = await read();
  const shaft = all.columns[mod(z + 2) * VOLUME + mod(x + 1)]!;
  shaft.water = 21;
  shaft.before = 21;
  let wetted = 0;
  for (let i = 2; i < 6; i++) {
    for (let k = 1; k < 4; k++) {
      const cell = all.columns[mod(z + k) * VOLUME + mod(x + i)]!;
      const spaces = Array.from({ length: cell.shelves >>> 17 }, (_, n) => all.spaces[(cell.shelves & 0x1ffff) + n]!);
      for (const [n, over] of rooms.entries()) {
        const water = [1, 0.5, 0.3][n]!;
        const space = spaces.find((space) => space.floor === floor + over);
        if (space) space.water = water;
        else if (cell.water === 0) cell.water = cell.before = water;
        else continue;
        wetted++;
      }
    }
  }
  expect(wetted).toBe(36);
  scene.fluid.cells.write(all);

  // While the shaft stands over the highest room's floor, no space empties to a film that dries
  const start = await held();
  let [worst, frames, end] = [0, 0, start];
  while (frames < 60 && end.shaft > floor + rooms[2]! + 0.3) {
    await shot.run(1);
    end = await held();
    worst = Math.max(worst, Math.abs(end.total - start.total));
    frames++;
  }
  // Through the rooms' doors three cells tall the shaft drains in some seven frames
  expect(frames).toBeGreaterThan(5);
  expect(start.shaft - end.shaft).toBeGreaterThan(1);
  expect(worst / start.total).toBeLessThan(1e-5);
  shot.destroy();
}, 300_000);

it('refuses an edit past the window’s spaces and keeps the existing water', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const [px, pz] = [Math.floor(scene.player.position[0]!), Math.floor(scene.player.position[2]!)];
  // A basin five across off to the side: a deck with a rim one cell high
  const [bx, bz] = [px - 52, pz - 2];
  const deck = scene.blocks.ground(bx + 2, bz + 2) + 8;
  for (let i = 0; i < 5; i++) {
    for (let k = 0; k < 5; k++) {
      scene.put(bx + i, deck, bz + k, Kind.stone);
      if (i === 0 || k === 0 || i === 4 || k === 4) scene.put(bx + i, deck + 1, bz + k, Kind.stone);
    }
  }
  await shot.run(30);
  const inner = Array.from({ length: 9 }, (_, n) => [bx + 1 + (n % 3), bz + 1 + Math.floor(n / 3)] as const);
  /** Each inner column's water in the ground's space and in the basin's. */
  const basin = async () => {
    const { columns, spaces } = await scene.fluid.cells.read();
    return inner.map(([cx, cz]) => {
      const cell = columns[mod(cz) * VOLUME + mod(cx)]!;
      const shelf = Array.from({ length: cell.shelves >>> 17 }, (_, n) => spaces[(cell.shelves & 0x1ffff) + n]!).find(
        (space) => space.floor === deck + 1,
      );
      return [cell.water, shelf?.water ?? -1] as const;
    });
  };
  const all = await scene.fluid.cells.read();
  for (const [cx, cz] of inner) {
    const cell = all.columns[mod(cz) * VOLUME + mod(cx)]!;
    const shelf = Array.from({ length: cell.shelves >>> 17 }, (_, n) => all.spaces[(cell.shelves & 0x1ffff) + n]!).find(
      (space) => space.floor === deck + 1,
    )!;
    shelf.water = 0.5;
  }
  scene.fluid.cells.write(all);
  await shot.run(20);
  const before = await basin();
  for (const [ground, held] of before) {
    expect(ground).toBe(0);
    expect(held).toBeCloseTo(0.5, 3);
  }
  expect(scene.fluid.roomy).toBe(true);

  // Sixteen sheets of stone over 88 by 96 columns ask for more spaces than a half holds.
  const [x0, z0, y0] = [px - 40, pz - 48, scene.blocks.ground(px, pz) + 6];
  const size = [88, 31, 96] as const;
  const bits = new Uint32Array(Math.ceil((size[0] * size[1] * size[2]) / 32));
  for (let y = 0; y < size[1]; y += 2)
    for (let k = 0; k < size[2]; k++)
      for (let i = 0; i < size[0]; i++) {
        const bit = i + size[0] * (k + size[2] * y);
        bits[bit >> 5]! |= 1 << (bit & 31);
      }
  const [was, revision] = [scene.blocks.get(px, y0, pz), scene.blocks.bricks.revision];
  const heard: Unadmitted[] = [];
  scene.blocks.stamp([{ min: [x0, y0, z0], size, kind: Kind.stone, mode: Mode.all, bits }], undefined, {
    source: { cause: 'place', edit: 0, stroke: 0 },
    told: (answer) => heard.push(answer),
  });
  for (let n = 0; n < 900 && scene.blocks.working; n++) await shot.run(1);
  expect(heard).toEqual([{ kind: 'refused', reason: 'window-spaces' }]);
  expect(scene.blocks.bricks.revision).toBe(revision);
  await shot.run(30);
  expect(scene.fluid.roomy).toBe(true);
  expect(scene.blocks.get(px, y0, pz)).toBe(was);
  const { columns } = await scene.fluid.cells.read();
  expect(columns[mod(pz) * VOLUME + mod(px)]!.shelves >>> 17).toBe(0);
  for (const [[ground, held], [, beforeDepth]] of (await basin()).map((now, n) => [now, before[n]!] as const)) {
    expect(ground).toBe(0);
    expect(held).toBeCloseTo(beforeDepth, 3);
  }
  shot.destroy();
}, 300_000);

it('keeps the water standing on a deck as the window leaves it and comes back', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  scene.player.toggleFlying();
  await shot.run(2);
  const [px, py, pz] = scene.player.position.map(Math.floor) as [number, number, number];
  // A deck seven across eight over the land beside the eye, with a rim a cell high
  const [bx, bz] = [px + 6, pz + 6];
  let high = -Infinity;
  for (let i = 0; i < 7; i++) for (let k = 0; k < 7; k++) high = Math.max(high, scene.blocks.ground(bx + i, bz + k));
  const deck = high + 8;
  for (let i = 0; i < 7; i++) {
    for (let k = 0; k < 7; k++) {
      scene.put(bx + i, deck, bz + k, Kind.stone);
      if (i === 0 || k === 0 || i === 6 || k === 6) scene.put(bx + i, deck + 1, bz + k, Kind.stone);
    }
  }
  await shot.run(30);
  const inner = Array.from({ length: 25 }, (_, n) => [bx + 1 + (n % 5), bz + 1 + Math.floor(n / 5)] as const);
  const all = await scene.fluid.cells.read();
  for (const [cx, cz] of inner) {
    const cell = all.columns[mod(cz) * VOLUME + mod(cx)]!;
    Array.from({ length: cell.shelves >>> 17 }, (_, n) => all.spaces[(cell.shelves & 0x1ffff) + n]!).find(
      (space) => space.floor === deck + 1,
    )!.water = 0.5;
  }
  scene.fluid.cells.write(all);
  await shot.run(20);

  /** The deck's water: in the window's spaces over it, or in its tiles' records past the window. */
  const onDeck = async () => {
    const { columns, spaces } = await scene.fluid.cells.read();
    const { words } = await scene.terrain.pools.read();
    const bits = new Uint32Array(1);
    const float = new Float32Array(bits.buffer);
    let [near, far] = [0, 0];
    for (const [cx, cz] of inner) {
      const cell = columns[mod(cz) * VOLUME + mod(cx)]!;
      if (cell.owner.x === cx && cell.owner.y === cz) {
        for (let n = 0; n < cell.shelves >>> 17; n++) {
          const space = spaces[(cell.shelves & 0x1ffff) + n]!;
          if (space.floor === deck + 1) near += space.water;
        }
        continue;
      }
      const slot = scene.terrain.claimedOf(Math.floor(cx / 16), Math.floor(cz / 16));
      const column = (cz & 15) * 16 + (cx & 15);
      for (let k = 0; ; k++) {
        const record = recordIn(words, slot, column, k);
        if (record === undefined) break;
        if ((words[record]! & 0xffff) !== deck + 1) continue;
        bits[0] = words[record + 1]!;
        far += float[0]!;
      }
    }
    return { near, far };
  };
  const before = await onDeck();
  expect(before.near).toBeCloseTo(12.5, 3);

  // Out of the window the deck's tiles hold its water in their records, and back in, its columns
  scene.player.position.splice(0, 3, px + 200, py, pz);
  await shot.run(90);
  const away = await onDeck();
  scene.player.position.splice(0, 3, px, py, pz);
  await shot.run(90);
  const back = await onDeck();
  expect(away.near).toBe(0);
  expect(away.far).toBeCloseTo(12.5, 2);
  expect(back.far).toBe(0);
  expect(back.near).toBeCloseTo(12.5, 2);
  shot.destroy();
}, 300_000);

it('keeps a roofed column past the window at its roof, so no space overfills as it comes back', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  scene.player.toggleFlying();
  // A high plain, flat at 207–208
  const [ex, ez] = [4080, -2037];
  scene.player.position.splice(0, 3, ex, 240, ez);
  await shot.run(30);
  const origin = () => scene.terrain.origins[0]!.x;
  const settled = origin();
  // A basin seven across on a one-cell roof over a cavern four high, a shaft between them; its
  // fourth column is the first of the tile that leaves the window as it moves back a tile
  const [x0, z0] = [settled + MARGIN + VOLUME - 20, ez];
  let ground = -Infinity;
  for (let i = 0; i < 7; i++) for (let k = 0; k < 7; k++) ground = Math.max(ground, scene.blocks.ground(x0 + i, z0 + k));
  scene.player.position[1] = ground + 30;
  for (let i = 0; i < 7; i++) {
    for (let k = 0; k < 7; k++) {
      for (let y = scene.blocks.ground(x0 + i, z0 + k); y < ground + 9; y++) scene.put(x0 + i, y, z0 + k, Kind.stone);
      if (i === 0 || k === 0 || i === 6 || k === 6) continue;
      for (let y = ground; y < ground + 9; y++) if (y !== ground + 4) scene.put(x0 + i, y, z0 + k, Kind.air);
    }
  }
  scene.put(x0 + 3, ground + 4, z0 + 3, Kind.air);
  await shot.run(30);
  // The cavern full to its roof, the shaft and basin to four over it
  const all = await scene.fluid.cells.read();
  for (let i = 1; i < 6; i++) {
    for (let k = 1; k < 6; k++) {
      const cell = all.columns[mod(z0 + k) * VOLUME + mod(x0 + i)]!;
      const shaft = i === 3 && k === 3;
      cell.water = shaft ? 8 : 4;
      if (!shaft) all.spaces[cell.shelves & 0x1ffff]!.water = 3;
    }
  }
  scene.fluid.cells.write(all);
  scene.fluid.pour(x0 + 1, z0 + 1, { water: 1, reach: 0.5, seconds: 60, y: ground + 7.5 });
  /** The highest water over the block's columns in the window, over the land. */
  const peak = async () => {
    const { columns, spaces } = await scene.fluid.cells.read();
    let top = -Infinity;
    for (let i = 1; i < 6; i++) {
      for (let k = 1; k < 6; k++) {
        const cell = columns[mod(z0 + k) * VOLUME + mod(x0 + i)]!;
        if (cell.owner.x !== x0 + i || cell.owner.y !== z0 + k) continue;
        if (cell.water > 0.02) top = Math.max(top, cell.seen + cell.water);
        for (let n = 0; n < cell.shelves >>> 17; n++) {
          const space = spaces[(cell.shelves & 0x1ffff) + n]!;
          if (space.water > 0.02) top = Math.max(top, space.floor + space.water);
        }
      }
    }
    return top - ground;
  };
  await shot.run(60);
  const steady = await peak();
  expect(steady).toBeGreaterThan(7.5);

  // Back a tile: the shaft stays in the window and the cavern's columns beside it go past it
  scene.player.position[0] = ex - 24;
  for (let n = 0; n < 60 && origin() !== settled - 16; n++) await shot.run(1);
  expect(origin()).toBe(settled - 16);
  await shot.run(120);
  scene.player.position[0] = ex;
  for (let n = 0; n < 60 && origin() !== settled; n++) await shot.run(1);
  expect(origin()).toBe(settled);
  let worst = -Infinity;
  for (let n = 0; n < 20; n++) {
    await shot.run(1);
    worst = Math.max(worst, await peak());
  }
  expect(worst - steady).toBeLessThan(1);
  shot.destroy();
}, 300_000);
