import { expect, it } from 'vitest';
import * as blastsOf from '../src/effects/blasts.ts';
import { Mode } from '../src/world/bricks.ts';
import type { Shape } from '../src/world/blocks.ts';
import { Kind, LEVEL, VOLUME } from '../src/world/cells.ts';
import { facing } from '../src/sim/player.ts';
import { SPAWN } from '../src/app/scene.ts';
import { recordIn } from '../src/water/pools.ts';
import { AWAKE, MARGIN, RESTS, SPAN, WATERS } from '../src/terrain/terrain.ts';
import { landed, OPEN_SEA } from './shoot.ts';

// The awake tiles' protocol: tiles past the window wake for the water reaching them, wait their
// turn while the awake list is full, and give their slots back as they sleep

type Shot = Awaited<ReturnType<typeof landed>>;
const AHEAD = facing(SPAWN.yaw, 0);
/** A generator pond in the lake district, by a cell of it and its surface. */
const POND = { x: -3077, z: -4981, surface: 42.85 };
/** A high plain, flat at 207–208. */
const PLAIN = [4104, -2040] as const;

async function flying() {
  const shot = await landed(160, 90);
  shot.scene.player.toggleFlying();
  return shot;
}

async function groundAt(shot: Shot, [x, z]: readonly [number, number]) {
  for (let n = 0; n < 300 && shot.scene.terrain.landAt(x, z) === undefined; n++) await shot.run(1);
  return shot.scene.terrain.landAt(x, z)!;
}

/** Puts the eye `lift` over the ground at a point and waits for the land there. */
async function standAt(shot: Shot, [x, z]: readonly [number, number], lift: number) {
  const { scene } = shot;
  scene.player.position.splice(0, 3, x, 120, z);
  for (let n = 0; n < 300 && !scene.blocks.ready; n++) await shot.run(1);
  await shot.run(2);
  scene.player.position[1] = (await groundAt(shot, [x, z])) + lift;
  await shot.run(60);
}

/** Runs until `seconds` after the last time it was given, from `clock.at`. */
const clockOf = (shot: Shot) => {
  const clock = {
    at: 0,
    async to(seconds: number, each?: () => void) {
      for (; clock.at < seconds * 60; clock.at++) {
        each?.();
        await shot.run(1);
      }
    },
  };
  return clock;
};

/** Over the slots of the tiles within `reach` of a point: their water less their rest. */
async function ledger(shot: Shot, [x, z]: readonly [number, number], reach: number) {
  const { terrain } = shot.scene;
  const pools = (await terrain.pools.read()).depths;
  let sum = 0;
  for (let tz = Math.floor((z - reach) / 16); tz <= Math.floor((z + reach) / 16); tz++) {
    for (let tx = Math.floor((x - reach) / 16); tx <= Math.floor((x + reach) / 16); tx++) {
      const slot = terrain.claimedOf(tx, tz);
      if (slot >= 0) for (let n = 0; n < 256; n++) sum += pools[slot * 256 + n]! - pools[RESTS + slot * 256 + n]!;
    }
  }
  return sum;
}

/** The mean surface of the wet cells of level 2 within 44 cells of a point. */
async function surfaceNear(shot: Shot, [x, z]: readonly [number, number]) {
  const { terrain } = shot.scene;
  const waters = (await terrain.maps.read()).slice(WATERS);
  const origin = terrain.origins[2]!;
  let [wet, sum] = [0, 0];
  for (let cz = 0; cz < SPAN; cz++) {
    for (let cx = 0; cx < SPAN; cx++) {
      if (Math.hypot(origin.x + (cx + 0.5) * 4 - x, origin.y + (cz + 0.5) * 4 - z) > 44) continue;
      const word = waters[(2 * SPAN + cz) * SPAN + cx]!;
      if ((word & 3) === 0) continue;
      wet++;
      sum += (word >>> 10) / 1024;
    }
  }
  return sum / Math.max(wet, 1);
}

/** The tiles `count` nearest the eye's past the window, ring by ring from six tiles out. */
function tilesAbout(shot: Shot, count: number) {
  const [cx, cz] = [Math.floor(shot.scene.player.position[0]! / 16), Math.floor(shot.scene.player.position[2]! / 16)];
  const tiles: [number, number][] = [];
  for (let r = 6; tiles.length < count; r++) {
    for (let tz = cz - r; tz <= cz + r; tz++) {
      for (let tx = cx - r; tx <= cx + r; tx++)
        if (Math.max(Math.abs(tx - cx), Math.abs(tz - cz)) === r && tiles.length < count) tiles.push([tx, tz]);
    }
  }
  return tiles;
}

it('gives back the slots of tiles woken over still water, and wakes nothing in a flight over it', async () => {
  const shot = await flying();
  const { scene } = shot;
  await standAt(shot, [POND.x - 400, POND.z], 60);
  const was = scene.fluid.pooled;
  const [px, pz] = [Math.floor(POND.x / 16), Math.floor(POND.z / 16)];
  for (let tz = pz - 5; tz <= pz + 5; tz++) for (let tx = px - 5; tx <= px + 5; tx++) scene.fluid.wake(tx, tz);
  await shot.run(120);
  const woken = scene.fluid.pooled;
  expect(
    [woken.woken - was.woken, woken.slept - was.slept, woken.released - was.released, woken.awake],
    'tiles woken at rest sleep in two seconds and give every slot back',
  ).toEqual([121, 121, 121, 0]);
  const spot = [...scene.player.position];
  for (const [dx, dz] of [
    [0, 0],
    [400, 0],
    [400, 400],
    [0, 400],
    [0, 0],
  ] as const) {
    scene.player.position.splice(0, 3, spot[0]! + dx, spot[1]!, spot[2]! + dz);
    await shot.run(180);
  }
  const flown = scene.fluid.pooled;
  expect(flown.claimed).toBeGreaterThan(woken.claimed);
  expect(
    [scene.terrain.water.leases.size, flown.woken - woken.woken, flown.awake],
    'every still-water hand-off returns its slot and wakes nothing',
  ).toEqual([0, 0, 0]);
  shot.destroy();
}, 300_000);

/** The level-2 surface over a crater at the shore 15 and 30 seconds after it is blasted, with the eye `back` cells from it. */
async function craterFill(back: number) {
  const shot = await flying();
  const { scene } = shot;
  const crater = OPEN_SEA;
  // The water about it is the sea's here, not a lake's reservoir
  scene.fluid.findsLakes = false;
  await standAt(shot, [crater[0] - back, crater[1]], 60);
  scene.blocks.stamp(blastsOf.crater([crater[0], await groundAt(shot, crater), crater[1]], 48, 1, blastsOf.HEAVY));
  for (let n = 0; n < 900 && scene.blocks.working; n++) await shot.run(1);
  const clock = clockOf(shot);
  await clock.to(15);
  const fifteen = await surfaceNear(shot, crater);
  await clock.to(30);
  const thirty = await surfaceNear(shot, crater);
  shot.destroy();
  return [fifteen, thirty];
}

it('fills a crater past the window as the window fills it', async () => {
  const beside = await craterFill(46);
  const away = await craterFill(300);
  // The sea runs back in within seconds, from the window as from the tiles past it: within a cell
  // of its level by 15 s and level with it by 30 s, the window's crater 0.07 over the far one at
  // 15 s, measured
  for (const fill of [beside, away])
    expect([Math.abs(fill[0]! - LEVEL) < 1, Math.abs(fill[1]! - LEVEL) < 0.05], `${fill} against the sea's ${LEVEL}`).toEqual([true, true]);
  for (const [n, most] of [0.15, 0.05].entries())
    expect(Math.abs(away[n]! - beside[n]!), `at ${[15, 30][n]} s, ${away[n]} away against ${beside[n]} beside`).toBeLessThan(most);
}, 600_000);

/** A box of cells along a row: `from` to `to` steps along `d` from `origin`, three wide across it, `y0` up to `y1`. */
function row(
  origin: readonly [number, number],
  d: readonly [number, number],
  from: number,
  to: number,
  y0: number,
  y1: number,
  kind: number,
  mode: number,
): Shape {
  const [ax, az] = [origin[0] + d[0] * from, origin[1] + d[1] * from];
  const [bx, bz] = [origin[0] + d[0] * (to - 1), origin[1] + d[1] * (to - 1)];
  const min = [Math.min(ax, bx) - Math.abs(d[1]), y0, Math.min(az, bz) - Math.abs(d[0])] as [number, number, number];
  const size = [Math.abs(bx - ax) + 1 + 2 * Math.abs(d[1]), y1 - y0, Math.abs(bz - az) + 1 + 2 * Math.abs(d[0])] as [
    number,
    number,
    number,
  ];
  const bits = new Uint32Array(Math.ceil((size[0] * size[1] * size[2]) / 32)).fill(0xffffffff);
  return { min, size, kind, mode, bits };
}

/**
 * Digs a trench west from the pond through four far tiles, leaves it to sleep, breaches the pond
 * into it and returns each trench tile's water over its rest 30 seconds later. `wall` builds a
 * wall across it at the second tile's near edge first.
 */
async function trench(wall: boolean) {
  const shot = await flying();
  const { scene } = shot;
  // Its bank is 44 cells west, and the land past it falls from 78 to 49
  const P = [Math.floor(POND.x), Math.floor(POND.z)] as [number, number];
  const d = [-1, 0] as const;
  const [bank, start] = [44, 60];
  const [floor, roof] = [Math.floor(POND.surface) - 3, 82];
  await standAt(shot, [P[0] + 400, P[1]], 60);
  // The jump wakes the tiles the window leaves unsettled: the trench is dug in a quiet world, and only its own tiles count
  for (let n = 0; n < 1800 && scene.fluid.pooled.awake > 0; n++) await shot.run(1);
  const quiet = scene.fluid.pooled;
  const tileAt = (n: number) => [Math.floor((P[0] + d[0] * n) / 16), Math.floor((P[1] + d[1] * n) / 16)] as const;
  scene.blocks.stamp([
    row(P, d, start, start + 64, floor, roof, Kind.air, Mode.all),
    ...(wall ? [row(P, d, start + 16, start + 19, floor, Math.ceil(POND.surface) + 3, Kind.stone, Mode.fill)] : []),
  ]);
  for (let n = 0; n < 900 && scene.blocks.working; n++) await shot.run(1);
  await shot.run(360);
  const dug = scene.fluid.pooled;
  scene.blocks.stamp([row(P, d, bank - 3, start, floor, roof, Kind.air, Mode.all)]);
  for (let n = 0; n < 900 && scene.blocks.working; n++) await shot.run(1);
  await shot.run(1800);
  const pools = (await scene.terrain.pools.read()).depths;
  const over = [0, 1, 2, 3].map((t) => {
    const [tx, tz] = tileAt(start + 16 * t + 8);
    const slot = scene.terrain.claimedOf(tx, tz);
    let sum = 0;
    for (let n = start + 16 * t; n < start + 16 * t + 16; n++) {
      for (let w = -1; w <= 1; w++) {
        const column = (P[1] + w - tz * 16) * 16 + (P[0] + d[0] * n - tx * 16);
        if (slot >= 0) sum += pools[slot * 256 + column]! - pools[RESTS + slot * 256 + column]!;
      }
    }
    return sum;
  });
  shot.destroy();
  const asleep = dug.awake === 0 && dug.woken - quiet.woken === dug.slept - quiet.slept;
  return { asleep, sleep: `awake ${quiet.awake} → ${dug.awake}, woken ${dug.woken - quiet.woken}, slept ${dug.slept - quiet.slept}`, over };
}

it('carries a breach along a trench through sleeping far tiles, and a wall across it stops it', async () => {
  const open = await trench(false);
  expect(open.asleep, `the dug trench sleeps: ${open.sleep}`).toBe(true);
  expect(Math.min(...open.over), `each trench tile fills: ${open.over.map((w) => w.toFixed(2))}`).toBeGreaterThan(5);
  const walled = await trench(true);
  expect(walled.over[0], 'the tile before the wall fills').toBeGreaterThan(open.over[0]!);
  expect(Math.max(...walled.over.slice(1).map(Math.abs)), `nothing crosses the wall: ${walled.over.map((w) => w.toFixed(3))}`).toBeLessThan(
    0.01,
  );
}, 600_000);

it('serves the waiting tiles nearest first, and a spring left behind while the list is full waits, owing nothing, then delivers its volume even after 30 seconds unserved', async () => {
  const shot = await flying();
  const { scene } = shot;
  // A crater on the plain holds the spring's water
  await standAt(shot, [PLAIN[0] - 60, PLAIN[1]], 40);
  scene.blocks.stamp(blastsOf.crater([PLAIN[0], await groundAt(shot, PLAIN), PLAIN[1]], 24, 1, blastsOf.HEAVY));
  for (let n = 0; n < 900 && scene.blocks.working; n++) await shot.run(1);
  await shot.run(240);
  // Nine columns at 20 cells a second for 30 seconds
  expect(scene.fluid.pour(PLAIN[0], PLAIN[1], { water: 20, reach: 1.5, seconds: 30 })).toBe(true);
  await shot.run(60);
  scene.player.position.splice(0, 3, PLAIN[0] - AHEAD[0]! * 500, 90, PLAIN[1] - AHEAD[2]! * 500);
  const held = tilesAbout(shot, AWAKE);
  const hold = () => held.forEach(([tx, tz]) => scene.fluid.wake(tx, tz));
  for (let n = 0; n < 600 && scene.fluid.pooled.stepping < AWAKE; n++) {
    hold();
    await shot.run(1);
  }
  // Eight more, farther out, wake in no order while the list is full
  const [cx, cz] = [Math.floor(scene.player.position[0]! / 16), Math.floor(scene.player.position[2]! / 16)];
  const waiting = [5, 2, 7, 0, 3, 6, 1, 4].map((n) => [cx + 40 + n, cz - 40] as const);
  waiting.forEach(([tx, tz]) => scene.fluid.wake(tx, tz));
  const owed = await ledger(shot, PLAIN, 200);
  for (let n = 0; n < 600; n++) {
    hold();
    await shot.run(1);
  }
  expect(await ledger(shot, PLAIN, 200), 'the waiting spring adds nothing and the water past it holds still').toBe(owed);
  // Let the list go: the waiting tiles enter as entries free, nearest the eye first
  const keys = new Set(waiting.map(([tx, tz]) => `${tx},${tz}`));
  let order: string[] = [];
  for (let n = 0; n < 600 && order.length < waiting.length; n++) {
    await shot.run(1);
    order = scene.fluid
      .awakeSlots()
      .map(([tx, tz]) => `${tx},${tz}`)
      .filter((key) => keys.has(key));
  }
  expect(order, 'the queue serves nearest first').toEqual(
    waiting.map(([tx, tz]) => `${tx},${tz}`).sort((a, b) => Number(a.split(',')[0]) - Number(b.split(',')[0])),
  );
  await shot.run(60 * 60);
  expect(scene.fluid.pooled.awake, 'all sleep once the spring is done').toBe(0);
  const delivered = await ledger(shot, PLAIN, 200);
  expect(delivered, 'the spring delivers its 5,400 cells, less the films that dry').toBeGreaterThan(5400 * 0.99);
  expect(delivered).toBeLessThanOrEqual(5400.01);
  // Keep the second spring queued longer than its former 30-second deadline.
  for (let n = 0; n < 600 && scene.fluid.pooled.stepping < AWAKE; n++) {
    hold();
    await shot.run(1);
  }
  const queued: [number, number] = [(cx + 60) * 16 + 8, (cz - 40) * 16 + 8];
  const spring = scene.fluid.stream(...queued, { water: 20, reach: 1.5, seconds: 1 })!;
  for (let n = 0; n < 31 * 60; n++) {
    hold();
    await shot.run(1);
  }
  expect(spring.state.kind).toBe('blocked');
  expect(await ledger(shot, queued, 20)).toBe(0);
  for (let n = 0; n < 600 && spring.state.kind !== 'ended'; n++) await shot.run(1);
  expect(spring.state.kind).toBe('ended');
  shot.destroy();
}, 900_000);

/**
 * Fills a crater across the window's +x edge from a pour `from` cells past it, moves the window a
 * tile back and holds the beds of the tiles it leaves for `WAIT` frames, then lets them in. Each
 * frame from the one before the move: the crater's water wherever it is held, the water of the
 * tiles left, and the flows towards them across their faces from the tiles past them and from the
 * window, each summed.
 */
async function release(from: number) {
  const WAIT = 5;
  const shot = await flying();
  const { scene } = shot;
  const { terrain, fluid } = scene;
  await standAt(shot, PLAIN, 40);
  const tiles = VOLUME / 16;
  const cornerOf = () => [(terrain.origins[0]!.x + MARGIN) / 16, (terrain.origins[0]!.y + MARGIN) / 16] as const;
  const [cx, cz] = cornerOf();
  const edge = (cx + tiles) * 16;
  const mid = (cz + tiles / 2) * 16 + 8;
  scene.blocks.stamp(blastsOf.crater([edge, await groundAt(shot, [edge, mid]), mid], 24, 1, blastsOf.HEAVY));
  for (let n = 0; n < 900 && scene.blocks.working; n++) await shot.run(1);
  await shot.run(240);
  expect(fluid.pour(edge + from, mid, { water: 200, reach: 1.5, seconds: 4 })).toBe(true);
  await shot.run(4 * 60 + 10);
  // The beds of the tiles woken from here on come in only when let, and wait until then
  const bedded = Object.getOwnPropertyDescriptor(terrain, 'bedded')!.get!;
  const bedding = terrain.bedding;
  const late = new Map<number, (typeof terrain.bedded)[number]>();
  let holding = true;
  terrain.bedding = (index) => bedding(index) || late.has(index);
  Object.defineProperty(terrain, 'bedded', {
    configurable: true,
    get: () => {
      for (const report of bedded.call(terrain) as typeof terrain.bedded) late.set(report[0], report);
      if (holding) return [];
      const all = [...late.values()];
      late.clear();
      return all;
    },
  });
  const rows = [-3, -2, -1, 0, 1, 2, 3].map((dz) => cz + tiles / 2 + dz);
  const mod = (a: number) => ((a % VOLUME) + VOLUME) % VOLUME;
  const measure = async () => {
    const [held, all, flows] = await Promise.all([terrain.pools.read(), fluid.cells.read(), fluid.farFlows.read()]);
    const [pools, cells] = [held.depths, all.columns];
    const f32 = new Float32Array(1);
    const u32 = new Uint32Array(f32.buffer);
    // The water of a tile's column in its other spaces: its slot's records'
    const recorded = (slot: number, lid: number) => {
      let sum = 0;
      for (let n = 0; ; n++) {
        const record = recordIn(held.words, slot, lid, n);
        if (record === undefined) break;
        u32[0] = held.words[record + 1]!;
        sum += f32[0]!;
      }
      return sum;
    };
    const shelved = (cell: (typeof cells)[number]) => {
      let sum = 0;
      for (let k = 0; k < cell.shelves >>> 17; k++) sum += all.spaces[(cell.shelves & 0x1ffff) + k]!.water;
      return sum;
    };
    const [wx, wz] = cornerOf();
    const awake = new Map(fluid.awakeSlots(held.status).map(([tx, tz, , index]) => [`${tx},${tz}`, index]));
    const cellAt = (x: number, z: number) => {
      const cell = cells[mod(z) * VOLUME + mod(x)]!;
      return cell.owner.x === x && cell.owner.y === z ? cell : undefined;
    };
    let [water, left, past, window] = [0, 0, 0, 0];
    for (const tz of rows) {
      for (let tx = cx + tiles - 3; tx <= cx + tiles + 2; tx++) {
        const inside = tx >= wx && tz >= wz && tx < wx + tiles && tz < wz + tiles;
        const slot = terrain.claimedOf(tx, tz);
        for (let lid = 0; lid < 256; lid++) {
          const cell = inside ? cellAt(tx * 16 + (lid % 16), tz * 16 + Math.floor(lid / 16))! : undefined;
          const depth = cell ? cell.water + shelved(cell) : slot >= 0 ? pools[slot * 256 + lid]! + recorded(slot, lid) : 0;
          water += depth;
          if (tx === cx + tiles - 1) left += depth;
        }
      }
      const index = awake.get(`${cx + tiles},${tz}`);
      for (let z = 0; z < 16; z++) {
        if (index !== undefined) past += flows[index * 256 + z * 16]!.y;
        window += cellAt(edge - 17, tz * 16 + z)?.waterOut.x ?? 0;
      }
    }
    return { corner: [wx, wz], water, left, past, window, stepping: rows.map((tz) => awake.has(`${cx + tiles - 1},${tz}`)) };
  };
  // The water its shore's films lose a frame, drying, before the window moves
  const still = [await measure()];
  for (let n = 0; n < 4; n++) {
    await shot.run(1);
    still.push(await measure());
  }
  const dries = (still.at(-1)!.water - still[0]!.water) / 4;
  let [before, after] = [still.at(-1)!, still.at(-1)!];
  for (let n = 0; n < 64 && after.corner[0] === cx; n++) {
    scene.player.position[0]! -= 1;
    await shot.run(1);
    [before, after] = [after, await measure()];
  }
  expect(after.corner, 'the window moved a tile back from the crater').toEqual([cx - 1, cz]);
  const waits = [after];
  for (let n = 1; n < WAIT; n++) {
    await shot.run(1);
    waits.push(await measure());
  }
  holding = false;
  const stepped = [];
  for (let n = 0; n < 4; n++) {
    await shot.run(1);
    stepped.push(await measure());
  }
  shot.destroy();
  return { dries, before, waits, stepped };
}

it('holds the flows across the tiles the window leaves while they wait for their beds, and moves no water across them', async () => {
  // Poured past the edge the water runs into the window across the tiles past them; poured in the
  // window, out of it across the window's columns
  for (const [from, flow] of [
    [12, 'past'],
    [-20, 'window'],
  ] as const) {
    const { dries, before, waits, stepped } = await release(from);
    expect(before[flow], `${flow}: the water runs towards the tiles left`).toBeGreaterThan(1);
    waits.forEach((wait, n) => {
      expect(wait.stepping, `${flow}: the tiles left wait for their beds ${n} frames on`).toEqual(wait.stepping.map(() => false));
      expect([wait.past, wait.window], `${flow}: the flows towards them held ${n} frames on`).toEqual([before.past, before.window]);
      expect(wait.left, `${flow}: their water held ${n} frames on`).toBe(waits[0]!.left);
    });
    // Across the move, the wait and the first steps the crater loses only what its films dry, a
    // frame's flow across the faces being some 8 cells
    [before, ...waits, ...stepped].slice(1).forEach((frame, n, frames) => {
      const lost = (n ? frames[n - 1]! : before).water - frame.water;
      expect(
        Math.abs(lost + dries),
        `${flow}: the crater's water ${n} frames after the move, ${lost} lost against ${-dries} drying`,
      ).toBeLessThan(0.05);
    });
    expect(stepped[0]!.stepping.some(Boolean), `${flow}: they step once their beds are in`).toBe(true);
    // Deep water answers the head built while they waited as hard as it is deep: 0.23, measured
    expect(
      Math.abs(stepped[0]![flow] / before[flow] - 1),
      `${flow}: the flow towards them as they step, ${stepped[0]![flow]} against ${before[flow]}`,
    ).toBeLessThan(0.3);
  }
}, 600_000);
