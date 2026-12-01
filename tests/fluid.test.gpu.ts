import { d, std, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import { Kind, LEVEL, SEA, VOLUME } from '../src/cells.ts';
import * as blastsOf from '../src/blasts.ts';
import { facing } from '../src/player.ts';
import type { Loam } from '../src/scene.ts';
import { MARGIN, SPAN } from '../src/terrain.ts';
import { farFaults, wordsOf } from './far.ts';
import { landed, moveTo, OPEN_SEA } from './shoot.ts';

/** The water and lava of each world column in a box, read from the GPU. */
async function fluidIn(loam: Loam, x0: number, z0: number, x1: number, z1: number) {
  const cells = (await loam.fluid.cells.read()).columns;
  const columns: { x: number; z: number; water: number; lava: number }[] = [];
  for (let z = z0; z < z1; z++) {
    for (let x = x0; x < x1; x++) {
      const cell = cells[(((z % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((x % VOLUME) + VOLUME) % VOLUME)]!;
      expect([cell.owner.x, cell.owner.y]).toEqual([x, z]);
      columns.push({ x, z, water: cell.water, lava: cell.lava });
    }
  }
  return columns;
}

/** Digs out the cells from `x0, z0` to `x1, z1` down to `floor`, from as high as `top`. */
function dig(loam: Loam, x0: number, z0: number, x1: number, z1: number, floor: number, top: number) {
  for (let y = floor; y < top; y++) for (let z = z0; z < z1; z++) for (let x = x0; x < x1; x++) loam.put(x, y, z, Kind.air);
}

const sum = (columns: { water: number }[]) => columns.reduce((total, { water }) => total + water, 0);

it('keeps the water poured into a pit, level, lets none out, wells no lava there and keeps it while the player is away', async () => {
  const shot = await landed(160, 90);
  const { loam } = shot;
  const [x, z] = [Math.floor(loam.player.position[0]) + 4, Math.floor(loam.player.position[2]) + 18];
  const ground = loam.blocks.ground(x, z);
  expect(ground).toBeGreaterThan(SEA + 2);
  dig(loam, x, z, x + 4, z + 4, ground - 2, ground + 4);
  await shot.run(4);
  // Lava wells from hot rock only, a volcano's, which a lawn by the sea is not
  loam.fluid.pour(x + 1, z + 2, { water: 20, lava: 20, hot: true, seconds: 1 });
  await shot.run(300);

  const pit = await fluidIn(loam, x, z, x + 4, z + 4);
  const around = await fluidIn(loam, x - 6, z - 6, x + 10, z + 10);
  expect(sum(pit)).toBeCloseTo(20, 0);
  expect(around.reduce((total, { lava }) => total + lava, 0)).toBe(0);
  expect(sum(around) - sum(pit)).toBeLessThan(0.1);
  const depths = pit.map(({ water }) => water);
  expect(Math.max(...depths) - Math.min(...depths)).toBeLessThan(0.05);

  // Far enough that the window lets the pit go, and back
  const home = loam.player.position[0]!;
  for (const to of [home + 300, home]) {
    loam.player.position[0] = to;
    await shot.run(60);
  }
  expect(sum(await fluidIn(loam, x, z, x + 4, z + 4))).toBeCloseTo(20, 0);
  shot.destroy();
}, 300_000);

/** The first column along the view from the player whose ground lies under the sea, and the view's way. */
function shoreAhead(loam: Loam) {
  const [dx, , dz] = facing(loam.player.yaw, 0);
  const [x, , z] = loam.player.position;
  for (let ahead = 4; ahead < 60; ahead++) {
    const [cx, cz] = [Math.floor(x! + dx * ahead), Math.floor(z! + dz * ahead)];
    if (loam.blocks.ground(cx, cz) < SEA - 1) return { ahead, dx, dz };
  }
  throw new Error('no water ahead');
}

it('keeps a cave dug under the lake dry: the player falls through its air, as on land', async () => {
  const shot = await landed(160, 90);
  const { loam } = shot;
  const { ahead, dx, dz } = shoreAhead(loam);
  const [x0, , z0] = loam.player.position;
  let [x, z] = [0, 0];
  for (let past = ahead; past < ahead + 40; past++) {
    [x, z] = [Math.floor(x0! + dx * past), Math.floor(z0! + dz * past)];
    if (loam.blocks.ground(x, z) <= SEA - 4) break;
  }
  const bed = loam.blocks.ground(x, z);
  expect(bed).toBeLessThanOrEqual(SEA - 4);
  // Six cells of air under a roof three thick, with the lake over it
  dig(loam, x - 2, z - 2, x + 3, z + 3, bed - 9, bed - 3);
  await shot.run(4);
  expect(loam.blocks.ground(x, z)).toBe(bed);
  loam.player.position.splice(0, 3, x + 0.5, bed - 6, z + 0.5);
  // Three cells fall in 0.55 s; a swimmer sinks at most 1.2 cells a second
  await shot.run(48);
  expect(loam.player.position[1]).toBeCloseTo(bed - 9, 1);
  shot.destroy();
}, 120_000);

/**
 * A roof seven wide whose top stands four over the sea, on a post at each corner, over lake water
 * at least four deep ahead of the player: its middle column, the columns under it with their
 * floors, and those a cell past it too.
 */
function roofOverLake(loam: Loam) {
  const { ahead, dx, dz } = shoreAhead(loam);
  const [x0, , z0] = loam.player.position;
  let [x, z] = [0, 0];
  for (let past = ahead; past < ahead + 40; past++) {
    [x, z] = [Math.floor(x0! + dx * past), Math.floor(z0! + dz * past)];
    if (loam.blocks.ground(x, z) <= SEA - 4) break;
  }
  const post = (i: number, j: number) => Math.abs(i) === 3 && Math.abs(j) === 3;
  const around: [number, number][] = [];
  for (let j = -4; j <= 4; j++) for (let i = -4; i <= 4; i++) if (!post(i, j)) around.push([x + i, z + j]);
  const under = around.filter(([cx, cz]) => Math.abs(cx - x) <= 3 && Math.abs(cz - z) <= 3);
  const floors = under.map(([cx, cz]) => loam.blocks.ground(cx, cz));
  for (let j = -3; j <= 3; j++) for (let i = -3; i <= 3; i++) loam.put(x + i, SEA + 3, z + j, Kind.stone);
  for (const [i, j] of [[-3, -3], [3, -3], [-3, 3], [3, 3]] as const) {
    for (let y = loam.blocks.ground(x + i, z + j); y < SEA + 3; y++) loam.put(x + i, y, z + j, Kind.stone);
  }
  return { x, z, around, under, floors };
}

it('keeps water and swimming beneath a roof over a lake, with the same bed near, far and awake', async () => {
  const shot = await landed(160, 90);
  const { loam } = shot;
  const { x, z, around, under, floors } = roofOverLake(loam);
  await shot.run(120);

  const origin = loam.terrain.origins[0]!;
  const grounds = await loam.terrain.grounds.read();
  const groundOf = (cx: number, cz: number) => grounds[(cz - origin.y - MARGIN) * VOLUME + cx - origin.x - MARGIN]!;
  expect(under.map(([cx, cz]) => groundOf(cx, cz)), 'the bed under the roof is the lake floor').toEqual(floors);
  const surfaces = around.map(([cx, cz]) => groundOf(cx, cz) + (loam.fluid.depthsAt(cx, cz)?.water ?? 0));
  expect(Math.max(...surfaces) - Math.min(...surfaces), 'one surface under the roof and past its edges, so no fall crosses them').toBeLessThan(0.05);

  const { player } = loam;
  const landedAt = [...player.position];
  const floor = floors[under.findIndex(([cx, cz]) => cx === x && cz === z)]!;
  const surface = floor + (loam.fluid.depthsAt(x, z)?.water ?? 0);
  expect(surface - floor, 'water under the roof').toBeGreaterThan(3);

  player.position.splice(0, 3, x + 0.5, SEA + 4, z + 0.5);
  await shot.run(30);
  expect(player.swimming, 'dry on the roof').toBe(false);
  expect(player.position[1], 'standing on the roof').toBeCloseTo(SEA + 4, 3);

  player.position.splice(0, 3, x + 0.5, surface - 1, z + 0.5);
  await shot.run(30);
  expect(player.swimming, 'swimming in the water under the roof').toBe(true);
  player.position.splice(0, 3, ...landedAt);

  // Past the window, in level 0's map: its water lies on the floor too, not on the roof
  player.position[0] = x - 96;
  await shot.run(60);
  const { root } = shot;
  const far = loam.terrain.origins[0]!;
  const cells = root.createReadonly(d.arrayOf(d.u32, under.length), under.map(([cx, cz]) => (cz - far.y) * SPAN + cx - far.x));
  const held = root.createMutable(d.arrayOf(d.f32, under.length));
  const read = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= under.length) return;
      const cell = loam.sea.heldIn(cells.$[id.x]!);
      held.$[id.x] = std.select(d.f32(-1), cell.ground, cell.wet);
    }),
  });
  read.dispatchWorkgroups(1);
  expect(Array.from(await held.read()), 'the far bed under the roof is the lake floor').toEqual(floors);

  // Far enough that the window lets the roof's tile go, then woken: its awake bed is the floor too
  const [bx, bz] = [x >> 4, z >> 4];
  player.position[0] = x - 300;
  await shot.run(60);
  const index = loam.fluid.wake(bx, bz);
  expect(index).toBeGreaterThanOrEqual(0);
  await shot.run(4);
  const beds = await loam.terrain.beds.read();
  const tiled = under.flatMap(([cx, cz], k) => (cx >> 4 === bx && cz >> 4 === bz ? [[beds[index * 256 + (cz & 15) * 16 + (cx & 15)], floors[k]]] : []));
  expect(tiled.length).toBeGreaterThan(9);
  expect(tiled.map(([bed]) => bed), 'the awake bed under the roof is the lake floor').toEqual(tiled.map(([, floor]) => floor));
  shot.destroy();
}, 300_000);

it('floods a trench dug from the shore and sets lava poured into it to glass', async () => {
  const shot = await landed(160, 90);
  const { loam } = shot;
  const { ahead, dx, dz } = shoreAhead(loam);
  const [x, , z] = loam.player.position;
  // A trench three wide from the water back towards the player, under the sea's level
  const trench: [number, number][] = [];
  for (let along = ahead - 9; along < ahead + 1; along++) {
    for (let side = -1; side <= 1; side++) {
      const [cx, cz] = [Math.floor(x! + dx * along - dz * side), Math.floor(z! + dz * along + dx * side)];
      trench.push([cx, cz]);
      dig(loam, cx, cz, cx + 1, cz + 1, SEA - 3, SEA + 12);
    }
  }
  const [endX, endZ] = trench[1]!;
  await shot.run(600);
  const [end] = await fluidIn(loam, endX, endZ, endX + 1, endZ + 1);
  expect(loam.blocks.ground(endX, endZ)).toBe(SEA - 3);
  expect(end!.water).toBeCloseTo(LEVEL - (SEA - 3), 1);

  loam.fluid.pour(endX, endZ, { lava: 12, seconds: 2 });
  await shot.run(300);
  let glass = 0;
  for (const [cx, cz] of trench) for (let y = SEA - 3; y < SEA + 2; y++) if (loam.blocks.get(cx, y, cz) === Kind.glass) glass++;
  expect(glass).toBeGreaterThan(3);
  shot.destroy();
}, 300_000);

/**
 * Pours lava on a lawn at `steps` steps a 60th of a second, checks it spreads into a sheet thinner
 * than a cell, then that it cools and sets into basalt, each after as many seconds at any setting.
 */
async function lavaSheet(steps: number) {
  const shot = await landed(160, 90);
  const { loam } = shot;
  loam.fluid.steps = steps;
  const [x, z] = [Math.floor(loam.player.position[0]) + 4, Math.floor(loam.player.position[2]) + 18];
  loam.fluid.pour(x, z, { lava: 5, reach: 1, seconds: 1 });
  await shot.run(300, 1 / 30);
  const spread = (await fluidIn(loam, x - 12, z - 12, x + 13, z + 13)).filter(({ lava }) => lava > 0.02);
  expect(spread.length).toBeGreaterThan(20);
  expect(Math.max(...spread.map(({ lava }) => lava))).toBeLessThan(1);

  await shot.run(2700, 1 / 30);
  const left = (await fluidIn(loam, x - 12, z - 12, x + 13, z + 13)).reduce((sum, { lava }) => sum + lava, 0);
  let basalt = 0;
  for (let cz = z - 12; cz <= z + 12; cz++) {
    for (let cx = x - 12; cx <= x + 12; cx++) if (loam.blocks.get(cx, loam.blocks.ground(cx, cz) - 1, cz) === Kind.basalt) basalt++;
  }
  expect(left).toBeLessThan(0.5);
  expect(basalt).toBeGreaterThan(20);
  shot.destroy();
}

it('spreads lava poured on a lawn into a sheet that cools and sets into basalt', () => lavaSheet(1), 240_000);

it('runs the lava at its own pace at Water 4×, in finer steps: the same sheet sets in the same seconds', () => lavaSheet(4), 240_000);

it('draws the lake about a crater at its shore from afar as the window holds it, as the window swings', async () => {
  const shot = await landed(160, 90);
  const { loam } = shot;
  loam.player.toggleFlying();
  const { ahead, dx, dz } = shoreAhead(loam);
  const [x, z] = [loam.player.position[0]! + dx * ahead, loam.player.position[2]! + dz * ahead];
  loam.blast([x, loam.blocks.ground(Math.floor(x), Math.floor(z)), z], 6);
  for (let n = 0; n < 600 && loam.blocks.working; n++) await shot.run(1);
  await shot.run(600);
  let far = await farFaults(shot);
  expect(far.faults, far.text).toBe(0);
  // Back and forth five tiles a frame, so the crater's tiles and those about it leave the window and come back
  const home = loam.player.position[0]!;
  for (let n = 0; n < 300; n++) {
    loam.player.position[0] = home + (n % 2) * 80;
    await shot.run(1);
  }
  loam.player.position[0] = home;
  await shot.run(30);
  far = await farFaults(shot);
  expect(far.faults, far.text).toBe(0);
  shot.destroy();
}, 300_000);

it("§6: fills a crater blasted in the sea past the window to the sea's surface", async () => {
  const shot = await landed(160, 90);
  const { loam } = shot;
  const [x0, z0] = [OPEN_SEA[0] - 110, OPEN_SEA[1]];
  await moveTo(shot, [x0, z0], 20);
  const [dx, dz] = [1, 0];
  let at: [number, number] | undefined;
  for (let ahead = 100; !at && ahead < 128; ahead++) {
    const [x, z] = [Math.floor(x0 + dx * ahead), Math.floor(z0 + dz * ahead)];
    for (let n = 0; n < 300 && loam.terrain.landAt(x, z) === undefined; n++) await shot.run(1);
    if (loam.terrain.landAt(x, z)! < SEA - 4) at = [x, z];
  }
  expect(at).toBeDefined();
  const was = await wordsOf(shot);
  loam.blocks.stamp(blastsOf.crater([at![0] + 0.5, loam.terrain.landAt(...at!)!, at![1] + 0.5], 24, 1, blastsOf.HEAVY));
  for (let n = 0; n < 600 && loam.blocks.working; n++) await shot.run(1);
  // The sea refills it through the tiles about it, which take slots as it draws them down
  await shot.run(80 * 60);
  const far = await farFaults(shot, was);
  expect(far.faults, far.text).toBe(0);
  shot.destroy();
}, 300_000);

it('churns water that falls off a ledge, not a surge running through one pool', async () => {
  const shot = await landed(160, 90);
  const { loam } = shot;
  const [x, z] = [Math.floor(loam.player.position[0]!) + 4, Math.floor(loam.player.position[2]!) + 18];
  const ground = loam.blocks.ground(x, z);
  expect(ground).toBeGreaterThan(SEA + 2);
  // A pool 3 wide and 20 long, 8 deep, filled 3 deep; away from it a pit as deep past a ledge 4 long
  dig(loam, x, z, x + 20, z + 3, ground - 8, ground + 4);
  dig(loam, x + 4, z + 16, x + 20, z + 19, ground - 8, ground + 4);
  await shot.run(4);
  loam.fluid.pour(x + 10, z + 1, { water: 180, seconds: 1, y: ground - 8 });
  await shot.run(600);
  /** The most churn in the box from `x0, z0` to `x1, z1` over the next three seconds. */
  const churnIn = async (x0: number, z0: number, x1: number, z1: number) => {
    let most = 0;
    for (let n = 0; n < 12; n++) {
      await shot.run(15);
      const cells = (await loam.fluid.cells.read()).columns;
      for (let cz = z0; cz < z1; cz++) {
        for (let cx = x0; cx < x1; cx++) most = Math.max(most, cells[(((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME)]!.churn);
      }
    }
    return most;
  };
  // A surge poured into the pool's end runs its length several cells high, falling nowhere
  loam.fluid.pour(x + 1, z + 1, { water: 120, seconds: 0.25, y: ground - 5, reach: 0 });
  expect(await churnIn(x, z, x + 20, z + 3)).toBeLessThan(0.3);
  loam.fluid.pour(x + 1, z + 17, { water: 60, seconds: 1, y: ground, reach: 0 });
  expect(await churnIn(x + 4, z + 16, x + 20, z + 19)).toBeGreaterThan(0.3);
  shot.destroy();
}, 300_000);

it('hands the CPU every cell of lava that sets in the lake at once, past what the event ring holds', async () => {
  const shot = await landed(160, 90);
  const { loam } = shot;
  const [dx, , dz] = facing(loam.player.yaw, 0);
  const [x0, , z0] = loam.player.position;
  let ahead = 4;
  while (ahead < 80 && loam.blocks.ground(Math.floor(x0! + dx * ahead), Math.floor(z0! + dz * ahead)) > SEA - 4) ahead++;
  const [x, z] = [Math.floor(x0! + dx * (ahead + 60)), Math.floor(z0! + dz * (ahead + 60))];
  const [reach, apart] = [24, 32];
  const wide = apart + reach;
  const hold = async (frames: number, dt?: number) => {
    for (let n = 0; n < frames; n++) {
      loam.player.velocity.fill(0);
      loam.player.position.splice(0, 3, x + 0.5, SEA + 30, z + 0.5);
      await shot.run(1, dt);
    }
  };
  if (!loam.player.flying) loam.player.toggleFlying();
  await hold(240);
  // Each lake column's surface, its ground on the CPU and its water over the GPU's floor
  const surfaces: [number, number, number][] = [];
  const surfaceAt = (cx: number, cz: number) => loam.blocks.ground(cx, cz) + loam.fluid.depthsAt(cx, cz)!.water;
  for (let cz = z - wide; cz <= z + wide; cz++) {
    for (let cx = x - wide; cx <= x + wide; cx++) {
      if ((loam.fluid.depthsAt(cx, cz)?.water ?? 0) > 3) surfaces.push([cx, cz, surfaceAt(cx, cz)]);
    }
  }
  // Nine pours at once over the lake, so far more lava sets in a step than the ring holds
  for (const ox of [-apart, 0, apart]) for (const oz of [-apart, 0, apart]) expect(loam.fluid.pour(x + ox, z + oz, { lava: 3, reach, seconds: 1 })).toBe(true);
  await hold(3600, 1 / 30);
  // The lava sets on the lake's bed at once, more of it than the ring holds, so columns waited for room
  const { heard, waited } = loam.fluid.events;
  expect(heard).toBeGreaterThan(4096);
  expect(waited).toBeGreaterThan(0);
  // And the CPU laid every cell of rock the GPU built: a cell it missed leaves the GPU's floor over
  // the CPU's ground, and the column's surface under where it stood
  let sunk = 0;
  for (const [cx, cz, was] of surfaces) {
    if (loam.fluid.depthsAt(cx, cz)!.water > 0.5 && surfaceAt(cx, cz) < was - 0.5) sunk++;
  }
  expect(surfaces.length).toBeGreaterThan(1000);
  expect(sunk).toBe(0);
  shot.destroy();
}, 300_000);
