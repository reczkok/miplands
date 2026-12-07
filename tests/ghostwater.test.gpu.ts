import { expect, it, onTestFinished } from 'vitest';
import type { Shape } from '../src/world/blocks.ts';
import { Mode, tileKey } from '../src/world/bricks.ts';
import { planOf, type Tick } from '../src/tools/brushes.ts';
import { Kind, SEA, VOLUME } from '../src/world/cells.ts';
import * as ghostOf from '../src/tools/ghost.ts';
import { SPAN } from '../src/terrain/terrain.ts';
import { landed } from './shoot.ts';

const wrap = (column: number) => ((column % VOLUME) + VOLUME) % VOLUME;
const SIDE = 13;
/**
 * The water a stream at full strength pours or drains in a step of a 60th of a second: the water
 * brush's 8 cells a second. Water standing still moves by f32 rounding, far less.
 */
const STREAM = 8 / 60;

/**
 * Over pads of `SIDE` columns of the game's land, one for each case: hills with a tunnel along x
 * whose floor steps a cell up halfway, and walled rooms with a deck across them 3 cells over their
 * floor, dry, then standing a cell deep in each space. The water ghost
 * is built on the game's own `Ground`, its sheets read back, and the same tick's stream run for
 * one water step, so the columns whose spaces it changed by its step are those it pours into or
 * drains.
 */
it('shows the water ghost on the spaces the stream pours into, under a deck and in a tunnel', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene, root } = shot;
  const { blocks, brushes, fluid, player } = scene;
  player.update = () => {};
  const [px, pz] = [Math.floor(player.position[0]!), Math.floor(player.position[2]!)];
  // A hill and two rooms dry, then the same three standing in water
  const pads = Array.from({ length: 6 }, (_, n) => [px - 24 + (n % 3) * (SIDE + 3), pz + 14 + Math.floor(n / 3) * (SIDE + 3)] as const);
  for (const [x0, z0] of pads) expect([blocks.holds(x0, z0), blocks.holds(x0 + SIDE - 1, z0 + SIDE - 1)]).toEqual([true, true]);
  const hilly = (n: number) => n % 3 === 0;
  let floor = 0;
  for (const [x0, z0] of pads)
    for (let dz = 0; dz < SIDE; dz++) for (let dx = 0; dx < SIDE; dx++) floor = Math.max(floor, blocks.ground(x0 + dx, z0 + dz) + 2);
  const solid = (x: number, z: number, from: number, to: number) => {
    for (let y = from; y < to; y++) scene.put(x, y, z, Kind.stone);
  };
  for (const [n, [x0, z0]] of pads.entries()) {
    for (let dz = 0; dz < SIDE; dz++) {
      for (let dx = 0; dx < SIDE; dx++) {
        const [x, z] = [x0 + dx, z0 + dz];
        solid(x, z, floor - 6, floor);
        for (let y = floor; y < floor + 16; y++) scene.put(x, y, z, Kind.air);
        const wall = dx === 0 || dz === 0 || dx === SIDE - 1 || dz === SIDE - 1;
        if (!hilly(n)) {
          if (wall) solid(x, z, floor, floor + 9);
          else scene.put(x, floor + 3, z, Kind.stone);
        } else {
          const tunnel = !wall && dz >= 5 && dz <= 7;
          solid(x, z, floor, floor + 10);
          if (tunnel) for (let y = floor + (dx >= 7 ? 1 : 0); y < floor + 3; y++) scene.put(x, y, z, Kind.air);
        }
      }
    }
  }
  // The pads go in as one edit once the water admits it; then the last three a cell deep in each of their spaces, the others dry
  await shot.run(1);
  for (let n = 0; n < 900 && blocks.working; n++) await shot.run(1);
  await shot.run(20);
  const all = await fluid.cells.read();
  for (const [n, [x0, z0]] of pads.entries()) {
    const water = n >= 3 ? 1 : 0;
    for (let dz = 0; dz < SIDE; dz++) {
      for (let dx = 0; dx < SIDE; dx++) {
        const column = all.columns[wrap(z0 + dz) * VOLUME + wrap(x0 + dx)]!;
        const inside = dx > 0 && dz > 0 && dx < SIDE - 1 && dz < SIDE - 1;
        column.water = inside ? water : 0;
        const first = column.shelves & 0x1ffff;
        for (let k = 0; k < column.shelves >>> 17; k++) all.spaces[first + k]!.water = inside ? water : 0;
      }
    }
  }
  fluid.cells.write(all);
  await shot.run(600);
  // One step a frame, so a frame's pour lies where it went before any of it flows on
  fluid.steps = 1;

  const ghost = ghostOf.create(root, brushes.land.ground);
  onTestFinished(() => ghost.destroy());
  const tickAt = (x: number, top: number, z: number, inverse: boolean): Tick => ({
    brush: 'water',
    target: { x, y: top - 1, z, nx: 0, ny: 1, nz: 0 },
    radius: 3,
    strength: 1,
    inverse,
    kind: Kind.stone,
  });

  /** The ghost's sheets, as `x,z` keys to the height of each sheet's top. */
  async function sheetsOf(tick: Tick) {
    ghost.plan(planOf([tick], brushes.land.player()));
    const encoder = root.createCommandEncoder();
    ghost.record(encoder);
    encoder.submit();
    const sheets: Record<string, number> = {};
    for (const [x, y, z, w] of await ghost.read()) if ((w! & 7) === 3) sheets[`${x},${z}`] = Math.round(y! * 100) / 100;
    return sheets;
  }
  /** Each space of the pad's columns: its floor and water. */
  async function spacesIn([x0, z0]: readonly [number, number]) {
    const all = await fluid.cells.read();
    const spaces = new Map<string, { floor: number; water: number }[]>();
    for (let dz = 0; dz < SIDE; dz++) {
      for (let dx = 0; dx < SIDE; dx++) {
        const column = all.columns[wrap(z0 + dz) * VOLUME + wrap(x0 + dx)]!;
        const first = column.shelves & 0x1ffff;
        const shelves = all.spaces.slice(first, first + (column.shelves >>> 17));
        spaces.set(`${x0 + dx},${z0 + dz}`, [
          { floor: column.seen, water: column.water },
          ...shelves.map(({ floor, water }) => ({ floor, water })),
        ]);
      }
    }
    return spaces;
  }
  /** The sheets the stream's one step shows: over each column whose space it changed, a pour's on that space's floor, a drain's on its water. */
  async function streamed(tick: Tick, pad: readonly [number, number]) {
    const before = await spacesIn(pad);
    brushes.apply(tick);
    await shot.run(1);
    brushes.lift();
    const after = await spacesIn(pad);
    const sheets: Record<string, number> = {};
    for (const [key, spaces] of before) {
      spaces.forEach(({ floor, water }, k) => {
        if (Math.abs(after.get(key)![k]!.water - water) > STREAM / 2)
          sheets[key] = Math.round((tick.inverse ? floor + water : floor) * 100) / 100;
      });
    }
    return sheets;
  }

  const check = async (name: string, inverse: boolean, pad: readonly [number, number], top: number, at: number) => {
    const tick = tickAt(pad[0] + at, top, pad[1] + 6, inverse);
    const shown = await sheetsOf(tick);
    const poured = await streamed(tick, pad);
    expect.soft(shown, name).toEqual(poured);
    return Object.keys(poured).length;
  };
  await check('pour into the tunnel, up to its step', false, pads[0]!, floor, 5);
  await check('pour under the deck', false, pads[1]!, floor, 6);
  await check('pour on the deck', false, pads[2]!, floor + 4, 6);
  await check('drain in the tunnel, up to its step', true, pads[3]!, floor, 5);
  await check('drain under the deck', true, pads[4]!, floor, 6);
  const drained = await check('drain on the deck', true, pads[5]!, floor + 4, 6);
  expect.soft(drained, 'a wet deck produces a nonempty drain footprint').toBeGreaterThan(0);
  const pad = pads[5]!;
  const [x, z] = [pad[0] + 6, pad[1] + 6];
  const key = `${x},${z}`;
  const before = (await spacesIn(pad)).get(key)!;
  fluid.pour(x, z, { y: floor + 4.5, water: -1000, seconds: 1 / 60 });
  await shot.run(1);
  const after = (await spacesIn(pad)).get(key)!;
  expect(after.find((gap) => gap.floor === floor + 4)?.water).toBe(0);
  expect(after[0]!.water).toBeCloseTo(before[0]!.water, 3);
}, 300_000);

/**
 * Past the window and the ring of tiles about it, inside the brush's reach: a pour over dry land
 * whose tiles sleep lands on the maps' top, and a drain over a lake reads the awake tiles' spaces,
 * on their beds with their depths.
 */
it('shows the water ghost on tiles past the window, asleep and awake', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene, root } = shot;
  const { blocks, brushes, fluid, player, terrain } = scene;
  player.update = () => {};
  const [px, pz] = [Math.floor(player.position[0]!), Math.floor(player.position[2]!)];
  const ghost = ghostOf.create(root, brushes.land.ground);
  onTestFinished(() => ghost.destroy());
  const tickAt = (x: number, z: number, inverse: boolean): Tick => ({
    brush: 'water',
    target: { x, y: blocks.top(x, z)! - 1, z, nx: 0, ny: 1, nz: 0 },
    radius: 3,
    strength: 1,
    inverse,
    kind: Kind.stone,
  });
  async function sheetsOf(tick: Tick) {
    ghost.plan(planOf([tick], brushes.land.player()));
    const encoder = root.createCommandEncoder();
    ghost.record(encoder);
    encoder.submit();
    const sheets: Record<string, number> = {};
    for (const [sx, y, sz, w] of await ghost.read()) if ((w! & 7) === 3) sheets[`${sx},${sz}`] = Math.round(y! * 100) / 100;
    return sheets;
  }
  const columnsOf = (sheets: Record<string, number>) => Object.keys(sheets).map((key) => key.split(',').map(Number) as [number, number]);
  /** A column 100 to 250 cells east or west of the player, on a tile's edge so the ring spans two tiles, whose ring `wet` says all of. */
  const find = (wet: (x: number, z: number) => boolean) => {
    for (let away = 100; away <= 250; away++) {
      for (const sign of [1, -1]) {
        for (let dz = -48; dz <= 48; dz += 8) {
          const [x, z] = [(((px + sign * away) >> 4) << 4) + 1, pz + dz];
          let all = true;
          for (let oz = -3; oz <= 3 && all; oz++)
            for (let ox = -3; ox <= 3 && all; ox++) all = blocks.top(x + ox, z + oz) !== undefined && wet(x + ox, z + oz);
          if (all) return [x, z] as const;
        }
      }
    }
    throw new Error('no such column');
  };

  const [dx, dz] = find((x, z) => blocks.top(x, z)! > SEA + 1);
  const asleep = await sheetsOf(tickAt(dx, dz, false));
  expect(columnsOf(asleep).length, 'a sheet over the columns the pour reaches').toBeGreaterThan(8);
  expect(asleep, 'on the maps’ top').toEqual(Object.fromEntries(columnsOf(asleep).map(([x, z]) => [`${x},${z}`, blocks.top(x, z)!])));

  const [lx, lz] = find((x, z) => blocks.top(x, z)! < SEA - 1);
  const sleepingRest = await sheetsOf(tickAt(lx, lz, true));
  for (let bz = (lz - 3) >> 4; bz <= (lz + 3) >> 4; bz++) for (let bx = (lx - 3) >> 4; bx <= (lx + 3) >> 4; bx++) fluid.wake(bx, bz);
  for (let n = 0; n < 60 && [(lx - 3) >> 4, (lx + 3) >> 4].some((bx) => terrain.poolOf(bx, lz >> 4) < 0); n++) await shot.run(1);
  await shot.run(4);
  const drained = await sheetsOf(tickAt(lx, lz, true));
  const [beds, { depths }] = await Promise.all([terrain.beds.read(), terrain.pools.read()]);
  const standing = Object.fromEntries(
    columnsOf(drained).map(([x, z]) => {
      const at = (z & 15) * 16 + (x & 15);
      return [
        `${x},${z}`,
        Math.round((beds[fluid.wake(x >> 4, z >> 4) * 256 + at]! + depths[terrain.poolOf(x >> 4, z >> 4) * 256 + at]!) * 100) / 100,
      ];
    }),
  );
  expect(columnsOf(drained).length, 'a sheet over the columns the drain reaches').toBeGreaterThan(20);
  expect(drained, 'on the lake’s surface in the awake tiles').toEqual(standing);
  expect(sleepingRest, 'the generated lake has the same drain sheet before waking').toEqual(drained);
}, 300_000);

it('keeps the drain ghost on stored water beyond the finest map across wake', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene, root } = shot;
  const { blocks, brushes, fluid, player, terrain } = scene;
  player.update = () => {};
  const x = 4104;
  const z = -2040;
  scene.holdAt([x, 246, z]);
  await shot.run(22);
  let lowest = Infinity;
  let highest = 0;
  for (let dz = -6; dz <= 6; dz++)
    for (let dx = -6; dx <= 6; dx++) {
      const ground = blocks.ground(x + dx, z + dz);
      lowest = Math.min(lowest, ground);
      highest = Math.max(highest, ground);
    }
  const floor = highest + 2;
  const slab = (min: Shape['min'], size: Shape['size']): Shape => ({
    min,
    size,
    kind: Kind.stone,
    mode: Mode.all,
    bits: new Uint32Array(Math.ceil((size[0] * size[1] * size[2]) / 32)).fill(0xffffffff),
  });
  const deck = floor + 9;
  const walls = (y: number) => [
    slab([x - 6, y, z - 6], [13, 4, 1]),
    slab([x - 6, y, z + 6], [13, 4, 1]),
    slab([x - 6, y, z - 5], [1, 4, 11]),
    slab([x + 6, y, z - 5], [1, 4, 11]),
  ];
  blocks.stamp([
    slab([x - 6, lowest - 2, z - 6], [13, floor - lowest + 2, 13]),
    ...walls(floor),
    slab([x - 6, deck - 1, z - 6], [13, 1, 13]),
    ...walls(deck),
  ]);
  for (let n = 0; n < 180 && blocks.working; n++) await shot.run(1);
  expect(blocks.working).toBe(false);
  await shot.run(8);
  fluid.pour(x, z, { y: floor + 0.5, water: 55, seconds: 0.35, reach: 5, top: floor + 1.6 });
  fluid.pour(x, z, { y: deck + 0.5, water: 55, seconds: 0.35, reach: 5, top: deck + 1.6 });
  await shot.run(30);
  scene.holdAt([x - 192, 246, z]);
  await shot.run(15);
  const bx = x >> 4;
  const bz = z >> 4;
  const key = tileKey(bx, bz);
  for (let n = 0; n < 1000 && terrain.water.leases.awakeAt(key); n++) await shot.run(1);
  expect(x).toBeGreaterThanOrEqual(terrain.origins[0]!.x + SPAN);
  expect(terrain.water.live.has(key)).toBe(false);
  expect(terrain.water.leases.at(key)?.state).toBe('sleeping');
  const slot = terrain.poolOf(bx, bz);
  expect(slot).toBeGreaterThanOrEqual(0);
  scene.freezeWater();

  const ghost = ghostOf.create(root, brushes.land.ground);
  onTestFinished(() => ghost.destroy());
  const sheets = async (on: number) => {
    const tick: Tick = {
      brush: 'water',
      target: { x, y: on - 1, z, nx: 0, ny: 1, nz: 0 },
      radius: 3,
      strength: 1,
      inverse: true,
      kind: Kind.stone,
    };
    ghost.plan(planOf([tick], brushes.land.player()));
    const encoder = root.createCommandEncoder();
    ghost.record(encoder);
    encoder.submit();
    return (await ghost.read()).filter((row) => (row[3]! & 7) === 3).sort((a, b) => a[0]! - b[0]! || a[2]! - b[2]!);
  };
  const sleeping = [await sheets(floor), await sheets(deck)];
  expect(terrain.water.leases.at(key)?.state, 'the preview leaves the tile asleep').toBe('sleeping');
  fluid.wake(bx, bz);
  for (let n = 0; n < 20 && terrain.water.leases.awakeAt(key)?.state !== 'active'; n++) await shot.run(1);
  expect(terrain.water.leases.awakeAt(key)?.state).toBe('active');
  const awake = [await sheets(floor), await sheets(deck)];
  expect(awake.map((surface) => surface.length > 20)).toEqual([true, true]);
  expect(sleeping).toEqual(awake);
}, 60_000);
