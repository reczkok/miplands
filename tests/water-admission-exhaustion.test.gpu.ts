import { d, tgpu } from 'typegpu';
import { expect, it, onTestFinished } from 'vitest';
import { stampIndex, type Shape } from '../src/world/blocks.ts';
import { Mode, SIDE, tileKey } from '../src/world/bricks.ts';
import { FACE, faceKind } from '../src/water/fluid.ts';
import { Kind, VOLUME } from '../src/world/cells.ts';
import { RECORD_PAGES, WINDOW_PAGES, WINDOW_TILES } from '../src/water/pools.ts';
import { MARGIN } from '../src/terrain/terrain.ts';
import { landed } from './shoot.ts';

function decks(x: number, y: number, z: number, width: number, depth: number, layers: number): Shape {
  const size = [width, 2 * layers - 1, depth] as const;
  const bits = new Uint32Array(Math.ceil((size[0] * size[1] * size[2]) / 32));
  for (let layer = 0; layer < layers; layer++) {
    for (let dz = 0; dz < depth; dz++)
      for (let dx = 0; dx < width; dx++) {
        const bit = stampIndex(dx, layer * 2, dz, width, depth);
        bits[bit >>> 5]! |= 1 << (bit & 31);
      }
  }
  return { min: [x, y, z], size, bits, kind: Kind.stone, mode: Mode.all };
}

/** Shapes stamped into `7×5` tiles at `(x, z)` that spend the entire far page credit (`RECORD_PAGES - WINDOW_PAGES`). */
function farCreditDecks(x: number, z: number): Shape[] {
  const tallPages = 11; // 21 layers -> ceil(21 * 256 / 512) = 11 pages per tile
  const farCap = RECORD_PAGES - WINDOW_PAGES;
  const tall = Math.floor(farCap / tallPages);
  const single = farCap % tallPages;
  const cols = 7;
  const fullRows = Math.floor(tall / cols);
  const remTall = tall % cols;
  const shapes: Shape[] = [];
  if (fullRows > 0) shapes.push(decks(x, 400, z, cols * SIDE, fullRows * SIDE, 21));
  if (remTall > 0) shapes.push(decks(x, 400, z + fullRows * SIDE, remTall * SIDE, SIDE, 21));
  if (single > 0) shapes.push(decks(x + remTall * SIDE, 400, z + fullRows * SIDE, single * SIDE, SIDE, 1));
  return shapes;
}

it('keeps deck water while moving after far beds spend their available credit', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const { terrain, blocks, fluid } = scene;
  scene.holdAt([4104, 246, -2040]);
  await shot.run(22);
  const x = terrain.origins[0]!.x + MARGIN + VOLUME;
  const z = terrain.origins[0]!.y + MARGIN;
  blocks.stamp(farCreditDecks(x, z));
  await shot.run(45);
  expect(terrain.water.pageLedger.room('far')).toBe(0);
  expect(terrain.water.bedReceipts.published).toBeGreaterThanOrEqual(31);
  expect(terrain.water.bedReceipts.deferred).toBe(0);
  expect((await terrain.pools.read()).heap.free).toBe(WINDOW_PAGES);

  const wetX = 4100;
  const wetZ = -2042;
  const y = Math.max(...Array.from({ length: 64 }, (_, n) => blocks.ground(wetX - 4 + (n % 8), wetZ - 4 + Math.floor(n / 8)))) + 4;
  const revision = blocks.bricks.revision;
  blocks.stamp([decks(wetX - 4, y, wetZ - 4, 8, 8, 1)]);
  for (let n = 0; n < 300 && blocks.working; n++) await shot.run(1);
  expect([blocks.bricks.revision - revision, blocks.get(wetX, y, wetZ)], 'the slab goes in at full far credit').toEqual([1, Kind.stone]);
  await shot.run(8);
  fluid.pour(wetX, wetZ, { y: y + 1.5, water: 30, seconds: 0.4 });
  await shot.run(10);
  scene.freezeWater();

  const read = async () => {
    const cells = await fluid.cells.read();
    const at = (cx: number, cz: number) => cells.columns[(cz & (VOLUME - 1)) * VOLUME + (cx & (VOLUME - 1))]!;
    const water = at(wetX, wetZ);
    const first = water.shelves & 0x1ffff;
    const shelf = cells.spaces.slice(first, first + (water.shelves >>> 17)).find((gap) => gap.floor === y + 1);
    expect(shelf).toBeDefined();
    return shelf!.water;
  };
  const was = await read();
  expect(was, 'wet deck').toBeGreaterThan(0.01);
  for (const dx of [-128, -256, -384, -512, -384, -256, -128, 0]) {
    const previous = terrain.origins[0]!.x;
    scene.holdAt([4104 + dx, 246, -2040]);
    await shot.run(1);
    expect(terrain.origins[0]!.x).not.toBe(previous);
  }
  const back = await read();
  expect(back).toBeCloseTo(was, 5);
  const heap = (await terrain.pools.read()).heap;
  expect(heap.free).toBeLessThan(RECORD_PAGES);
  expect(heap.refused).toBe(0);
}, 45_000);

const laneOf = (x: number, z: number) => (z & (SIDE - 1)) * SIDE + (x & (SIDE - 1));
const columnOf = (x: number, z: number) => (z & (VOLUME - 1)) * VOLUME + (x & (VOLUME - 1));
const keyOf = (x: number, z: number) => tileKey(Math.floor(x / SIDE), Math.floor(z / SIDE));

async function atPlain() {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const eye = [4104, 246, -2040] as const;
  const hold = (dx: number) => scene.holdAt([eye[0] + dx, eye[1], eye[2]]);
  hold(0);
  await shot.run(22);
  const x = scene.terrain.origins[0]!.x + MARGIN;
  const z = scene.terrain.origins[0]!.y + MARGIN;
  return { shot, scene, hold, x, z };
}

async function settleEdit(shot: Awaited<ReturnType<typeof landed>>) {
  for (let n = 0; n < 180 && shot.scene.blocks.working; n++) await shot.run(1);
  expect(shot.scene.blocks.working).toBe(false);
  await shot.run(12);
}

async function faceFromSouth(shot: Awaited<ReturnType<typeof landed>>, x: number, z: number) {
  const {
    root,
    scene: { fluid, terrain },
  } = shot;
  const south = (Math.floor(z / SIDE) + 1) * SIDE;
  const bx = Math.floor(x / SIDE);
  const bz = south / SIDE;
  const source = fluid.stream(x, south + 8, { water: 1, seconds: 1 })!;
  for (let n = 0; n < 20 && source.state.kind !== 'granted'; n++) await shot.run(1);
  expect(source.state.kind, 'the tile across the test face is awake').toBe('granted');
  const index = terrain.water.leases.awakeAt(tileKey(bx, bz))!.index;
  const lane = laneOf(x, south);
  source.stop();
  const result = root.createMutable(d.u32);
  onTestFinished(() => result.buffer.destroy());
  const beside = fluid.farBesideOf;
  const read = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      result.$ = faceKind(beside(d.u32(index), d.u32(lane), 3).x);
    }),
  });
  return () => {
    const encoder = root.createCommandEncoder();
    read.with(encoder).dispatchWorkgroups(1);
    encoder.submit();
    return result.buffer.read();
  };
}

it('seals wet arrivals when a move combines independently admitted deck fields', async () => {
  const { shot, scene, hold, x, z } = await atPlain();
  const { blocks, fluid, terrain } = scene;
  const y = 260;
  hold(VOLUME);
  await shot.run(22);
  blocks.stamp([decks(x + VOLUME, y, z, 4 * SIDE, VOLUME, 5)]);
  await settleEdit(shot);
  const tx = x + VOLUME + 8;
  const tz = z + 7 * SIDE + 8;
  const key = keyOf(tx, tz);
  const top = y + 9;
  const depth = async () => {
    const cells = await fluid.cells.read();
    const part = cells.columns[columnOf(tx, tz)]!;
    const start = part.shelves & 0x1ffff;
    return cells.spaces.slice(start, start + (part.shelves >>> 17)).find((gap) => gap.floor === top)?.water;
  };
  fluid.pour(tx, tz, { y: top + 0.5, water: 30, seconds: 0.4 });
  await shot.run(8);
  scene.freezeWater();
  const was = (await depth())!;
  expect(was).toBeGreaterThan(0.01);

  hold(0);
  await shot.run(18);
  blocks.stamp([decks(x + 4 * SIDE, y, z, 4 * SIDE, VOLUME, 5)]);
  await settleEdit(shot);
  expect(terrain.water.live.size).toBe(WINDOW_TILES);

  const face = await faceFromSouth(shot, tx, tz);
  hold(VOLUME / 2);
  await shot.run(12);
  expect(terrain.water.live.has(key)).toBe(false);
  expect(terrain.water.leases.free).toBeGreaterThan(WINDOW_TILES);
  expect(terrain.water.pageLedger.room('window')).toBeGreaterThan(WINDOW_TILES);
  expect(await face()).toBe(FACE.sealed);
  const blocked = fluid.stream(tx, tz, { y: top + 0.5, water: 30, seconds: 0.3 })!;
  expect(blocked.state).toMatchObject({ kind: 'blocked', reason: 'window capacity' });
  blocked.stop();

  hold(VOLUME);
  await shot.run(12);
  expect(terrain.water.live.has(key)).toBe(true);
  expect(await depth()).toBeCloseTo(was, 5);
  expect(await face()).toBe(FACE.window);
}, 60_000);

it('seals arrivals until slot credit returns from dry game-path departures', async () => {
  const { shot, scene, hold, x, z } = await atPlain();
  const { terrain, blocks, fluid } = scene;
  const { water } = terrain;
  const wx = x + 8;
  const wz = z + 8;
  fluid.pour(wx, wz, { water: 30, seconds: 0.4 });
  await shot.run(8);
  scene.freezeWater();
  const was = (await fluid.cells.read()).columns[columnOf(wx, wz)]!.water;
  expect(was).toBeGreaterThan(0.01);

  const tx = x + 2 * VOLUME - 8;
  const tz = z + VOLUME - 8;
  const face = await faceFromSouth(shot, tx, tz);

  // An opening to bedrock needs a lease but leaves one ground interval and no record pages.
  const available = water.leases.free - WINDOW_TILES;
  const opening = (x0: number, z0: number, tilesX: number, tilesZ: number): Shape => {
    const width = tilesX * SIDE;
    const depth = tilesZ * SIDE;
    const bits = new Uint32Array((width * depth) / 32);
    for (let tz = 0; tz < depth; tz += SIDE)
      for (let tx = 0; tx < width; tx += SIDE) {
        const at = tz * width + tx;
        bits[at >>> 5]! |= 1 << (at & 31);
      }
    return { min: [x0, 0, z0], size: [width, 1, depth], bits, kind: Kind.air, mode: Mode.open };
  };
  const rows = Math.floor(available / VOLUME);
  const rest = available % VOLUME;
  const shapes = [opening(65536, 65536, VOLUME, rows)];
  if (rest) shapes.push(opening(65536, 65536 + rows * SIDE, rest, 1));
  const refusals: string[] = [];
  blocks.stamp(shapes, undefined, { told: (answer) => refusals.push(answer.reason) });
  for (let n = 0; n < 600 && blocks.working && !refusals.length; n++) await shot.run(1);
  expect(refusals, `slots: ${water.leases.free}; pages: ${water.pageLedger.assigned}; tiles: ${blocks.bricks.tiles.size}`).toEqual([]);
  expect(blocks.working).toBe(false);
  expect(water.leases.free).toBe(WINDOW_TILES);

  hold(VOLUME);
  await shot.run(1);
  expect(fluid.pooled.windowCap).toBe(true);
  expect(water.live.has(keyOf(tx, tz))).toBe(false);
  expect(await face()).toBe(FACE.sealed);
  const source = fluid.stream(tx, tz, { water: 1, seconds: 1 })!;
  expect(source.state).toMatchObject({ kind: 'blocked', reason: 'window capacity' });
  const slot = terrain.claimedOf(Math.floor(wx / SIDE), Math.floor(wz / SIDE));
  expect(slot).toBeGreaterThanOrEqual(0);
  expect((await terrain.pools.read()).depths[slot * SIDE * SIDE + laneOf(wx, wz)]).toBeCloseTo(was, 5);

  for (let n = 0; n < 60 && fluid.pooled.windowCap; n++) await shot.run(1);
  expect(fluid.pooled.windowCap).toBe(false);
  expect(source.state.kind).toBe('granted');
  expect(await face()).toBe(FACE.window);
  source.stop();
  hold(0);
  await shot.run(8);
  expect((await fluid.cells.read()).columns[columnOf(wx, wz)]!.water).toBeCloseTo(was, 5);
}, 60_000);

it('seals arrivals when wet game-path departures still charge the heap', async () => {
  const { shot, scene, hold, x, z } = await atPlain();
  const { terrain, blocks, fluid } = scene;
  const { water } = terrain;
  const farX = x - 10 * SIDE;
  const y = 260;
  // Dry edited decks at the destination window discard their bed pages on departure, so returning
  // there later needs fresh heap pages before those tiles can open.
  hold(VOLUME);
  await shot.run(22);
  blocks.stamp([decks(x + VOLUME, y, z + 5 * SIDE, VOLUME, 3 * SIDE, 5)]);
  await settleEdit(shot);
  hold(0);
  await shot.run(18);
  blocks.stamp(farCreditDecks(farX, z));
  await settleEdit(shot);
  expect(water.pageLedger.room('far')).toBe(0);
  blocks.stamp([decks(x, y, z, VOLUME, 6 * SIDE, 5), decks(x, y, z + 6 * SIDE, 2 * SIDE, SIDE, 5)]);
  await settleEdit(shot);
  const top = y + 9;
  const wx = x + 8;
  const wz = z + 8;
  const wetDepth = async () => {
    const data = await fluid.cells.read();
    const cell = data.columns[columnOf(wx, wz)]!;
    const at = cell.shelves & 0x1ffff;
    return data.spaces.slice(at, at + (cell.shelves >>> 17)).find((gap) => gap.floor === top)?.water;
  };
  fluid.pour(wx, wz, { y: top + 0.5, water: 30, seconds: 0.4 });
  await shot.run(8);
  scene.freezeWater();
  const wet = (await wetDepth())!;
  expect(wet).toBeGreaterThan(0.01);
  expect(water.pageLedger.room('window')).toBeLessThan(WINDOW_TILES);
  const tx = x + 2 * VOLUME - 8;
  const tz = z + VOLUME - 8;
  const face = await faceFromSouth(shot, tx, tz);
  hold(VOLUME);
  await shot.run(1);
  expect(fluid.pooled.windowCap).toBe(true);
  expect(water.leases.free).toBeGreaterThan(WINDOW_TILES);
  expect(await face()).toBe(FACE.sealed);
  const source = fluid.stream(tx, tz, { y: top + 0.5, water: 1, seconds: 1 })!;
  expect(source.state).toMatchObject({ kind: 'blocked', reason: 'window capacity' });
  for (let n = 0; n < 60 && fluid.pooled.windowCap; n++) await shot.run(1);
  expect(fluid.pooled.windowCap).toBe(false);
  expect(source.state.kind).toBe('granted');
  expect(await face()).toBe(FACE.window);
  source.stop();
  hold(0);
  await shot.run(12);
  expect(await wetDepth()).toBeCloseTo(wet, 5);
}, 60_000);
