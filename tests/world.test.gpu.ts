import { expect, it } from 'vitest';
import type { Tick } from '../src/tools/brushes.ts';
import { BEDROCK, HEIGHT_MASK, Kind, KIND_SHIFT, SEA, STOREYS, VOLUME } from '../src/world/cells.ts';
import { heightOf } from '../src/world/land.ts';
import { facing } from '../src/sim/player.ts';
import { SPAWN, type Scene } from '../src/app/scene.ts';
import {
  DIRECTION_SHIFT,
  faceKindOf,
  FLAT,
  GROUND,
  HEIGHT_AT,
  HUNG,
  PAGE,
  POOL_PAGES,
  REGION_AT,
  REGIONS,
  ROOF,
  STARTS,
} from '../src/render/faces.ts';
import { HANDLES, LEVELS, SPAN, STEP, WATERS } from '../src/terrain/terrain.ts';
import { stoneBall } from './fixtures/edits.ts';
import { landed, stage } from './shoot.ts';
import { hover } from '../src/app/views.ts';
import { settled } from '../src/app/rows.ts';

/** The levels' map words, and each listed cell's index with its run list in place of where it lies. */
async function mapsOf(terrain: Scene['terrain']) {
  const all = new Uint32Array(await terrain.maps.read());
  const lists: number[] = [];
  for (let i = 0; i < WATERS; i++) {
    const block = all[HANDLES + i]!;
    if (block !== 0) lists.push(i, ...all.subarray(block, block + 1 + (all[block]! & 0xffff)));
  }
  return { words: all.slice(0, WATERS), lists };
}

/** The middle of a cell of level 5, some kilometres around the player, high on a range's slope: over 300 cells up, falling 60 to 250 across 128, under land 80 higher. */
async function tallSlope(terrain: Scene['terrain']) {
  const level = 5;
  const maps = await terrain.maps.read();
  const origin = terrain.origins[level]!;
  const heightAt = (i: number, j: number) => maps[(level * SPAN + j) * SPAN + i]! & HEIGHT_MASK;
  // The same stretch of the world at any View distance: the middle 256 columns of the map
  const off = (SPAN - 256) / 2;
  for (let j = off + 8; j < off + 248; j++) {
    for (let i = off + 8; i < off + 248; i++) {
      const drop = Math.max(Math.abs(heightAt(i, j - 2) - heightAt(i, j + 2)), Math.abs(heightAt(i - 2, j) - heightAt(i + 2, j)));
      // Land under the volume stands well over the spot, so its floor climbs past it
      let over = 0;
      for (let n = 0; n < 25; n++) over = Math.max(over, heightAt(i + (n % 5) - 2, j + Math.floor(n / 5) - 2) - heightAt(i, j));
      if (heightAt(i, j) > SEA + 300 && drop > 60 && drop < 250 && over > 80)
        return [origin.x + i * 32 + 16, origin.y + j * 32 + 16] as const;
    }
  }
  throw new Error('no tall slope around the player');
}

/** The kind of a cell of the volume as read back, from its corner and floor. */
function voxelOf(volume: { origin: { x: number; y: number; z: number }; voxels: ArrayLike<number> }, x: number, y: number, z: number) {
  const { origin, voxels } = volume;
  const cell = x - origin.x + VOLUME * (z - origin.y + VOLUME * (y - origin.z));
  return (voxels[cell >> 2]! >>> ((cell & 3) * 8)) & 0xff;
}

it('draws a day and a night, a walk over a level border and edits without a WebGPU error', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { player } = scene;
  const lit = async () => {
    const pixels = await shot.pixels();
    let sum = 0;
    for (let at = 0; at < pixels.length; at += 4) sum += pixels[at]! + pixels[at + 1]! + pixels[at + 2]!;
    return sum / (pixels.length * 0.75 * 255);
  };

  await shot.run(30);
  const counts = scene.stats().faces;
  expect(counts).toHaveLength(REGIONS);
  expect(Math.min(...counts)).toBeGreaterThan(5_000);
  expect(scene.stats().lost).toEqual(counts.map(() => 0));
  expect(await lit()).toBeGreaterThan(0.08);

  // Dusk: the hour that follows golden hour in `skip` is night
  scene.day.skip();
  scene.settle();
  await shot.run(30);
  expect(scene.day.dark).toBe(true);
  expect(await lit()).toBeGreaterThan(0.01);

  const [x, y, z] = player.position.map(Math.floor) as [number, number, number];
  scene.put(x + 2, y, z, Kind.lamp);
  scene.put(x, y - 1, z + 2, Kind.air);
  player.toggleFlying();
  player.position[0] += 40;
  await shot.run(4);
  player.position[0] += 900;
  await shot.run(4);
  shot.destroy();
});

it('generates the same levels from the same seed', async () => {
  const maps = [];
  for (let n = 0; n < 2; n++) {
    const shot = await stage(64, 36);
    await shot.run(2);
    maps.push((await mapsOf(shot.scene.terrain)).words);
    shot.destroy();
  }
  const [first, second] = maps as [Uint32Array, Uint32Array];
  expect(first).toHaveLength(LEVELS * SPAN * SPAN);
  const heights = Array.from(first.subarray(0, SPAN * SPAN), (column) => column & HEIGHT_MASK);
  expect(heights.reduce((a, b) => Math.max(a, b)) - heights.reduce((a, b) => Math.min(a, b))).toBeGreaterThan(10);
  expect(Buffer.compare(Buffer.from(first.buffer), Buffer.from(second.buffer))).toBe(0);
});

it('mirrors on the CPU the land the level map describes', async () => {
  const shot = await landed(320, 180);
  const { blocks, terrain } = shot.scene;
  const map = await terrain.maps.read();
  const origin = terrain.origins[0]!;
  let differing = 0;
  const margin = (SPAN - VOLUME) / 2;
  for (let z = margin; z < margin + VOLUME; z++) {
    for (let x = margin; x < margin + VOLUME; x++) {
      if (blocks.ground(origin.x + x, origin.y + z) !== heightOf(map[z * SPAN + x]!)) differing++;
    }
  }
  expect(differing).toBe(0);
  shot.destroy();
});

function buildTower(scene: Scene, x: number, z: number, height: number) {
  const base = scene.blocks.ground(x, z);
  for (let up = 0; up < height; up++) scene.put(x, base + up, z, Kind.stone);
  return { x, z, base, top: base + height };
}

function expectTowerBoundary(volume: Parameters<typeof voxelOf>[0], { x, z, top }: ReturnType<typeof buildTower>) {
  expect(voxelOf(volume, x, top - 1, z), 'tower top').toBe(Kind.stone);
  expect(voxelOf(volume, x, top, z), 'air above the tower').toBe(Kind.air);
}

it('keeps a tower on the GPU, near and in the far levels, when the player leaves and returns', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { blocks, player, terrain } = scene;
  const x = Math.floor(player.position[0]) + 3;
  const z = Math.floor(player.position[2]);
  const tower = buildTower(scene, x, z, 6);
  const { top } = tower;
  expect(tower.base).toBeGreaterThan(SEA);

  const columnAt = async (level: number) => {
    const map = await terrain.maps.read();
    const origin = terrain.origins[level]!;
    return map[(level * SPAN + ((z - origin.y) >> level)) * SPAN + ((x - origin.x) >> level)]!;
  };

  await shot.run(2);
  expect(await columnAt(0)).toBe(top | (Kind.stone << KIND_SHIFT));
  expect((await columnAt(3)) & HEIGHT_MASK).toBeGreaterThanOrEqual(top);
  expectTowerBoundary(await terrain.volume.read(), tower);

  player.toggleFlying();
  player.position[0] += 700;
  await shot.run(3);
  expect((await columnAt(4)) & HEIGHT_MASK).toBeGreaterThanOrEqual(top);
  player.position[0] -= 700;
  await shot.run(3);
  expect(await columnAt(0)).toBe(top | (Kind.stone << KIND_SHIFT));
  expect((await columnAt(3)) & HEIGHT_MASK).toBeGreaterThanOrEqual(top);
  expectTowerBoundary(await terrain.volume.read(), tower);
  expect(blocks.ground(x, z)).toBe(top);
  shot.destroy();
});

it('takes a tower and a blast at spawn into the volume before the laying compiles, and lays them once it has', async () => {
  let open!: () => void;
  const after = new Promise<void>((resolve) => (open = resolve));
  const shot = await stage(320, 180, { early: true, after });
  const { scene } = shot;
  const { blocks, player, terrain } = scene;
  for (let n = 0; n < 40 && !blocks.ready; n++) await shot.run(1);
  const x = Math.floor(player.position[0]) + 3;
  const z = Math.floor(player.position[2]);
  const columnAt = async () => {
    const map = await terrain.maps.read();
    const origin = terrain.origins[0]!;
    return map[(z - origin.y) * SPAN + (x - origin.x)]!;
  };
  const generated = await columnAt();
  const tower = buildTower(scene, x, z, 6);
  scene.blast([x - 5.5, blocks.ground(x - 6, z), z + 0.5], 3);
  await shot.run(3);
  expectTowerBoundary(await terrain.volume.read(), tower);
  expect(await columnAt()).toBe(generated);

  open();
  await settled(scene.rows);
  await shot.run(3);
  expect(await columnAt()).toBe(tower.top | (Kind.stone << KIND_SHIFT));
  expectTowerBoundary(await terrain.volume.read(), tower);
  shot.destroy();
});

it('refuses a stroke before the laying compiles, changing nothing, and lays it into the maps once it has', async () => {
  let open!: () => void;
  const after = new Promise<void>((resolve) => (open = resolve));
  const shot = await stage(320, 180, { early: true, after });
  const { scene } = shot;
  const { blocks, brushes, player, terrain } = scene;
  for (let n = 0; n < 40 && !blocks.ready; n++) await shot.run(1);
  const x = Math.floor(player.position[0]) + 6;
  const z = Math.floor(player.position[2]);
  const columnAt = async () => {
    const map = await terrain.maps.read();
    const origin = terrain.origins[0]!;
    return map[(z - origin.y) * SPAN + (x - origin.x)]!;
  };
  const ground = blocks.ground(x, z);
  const generated = await columnAt();
  const tick: Tick = {
    brush: 'sphere',
    target: { x, y: ground - 1, z, nx: 0, ny: 1, nz: 0 },
    radius: 4,
    strength: 1,
    inverse: true,
    kind: Kind.soil,
  };
  brushes.apply(tick);
  await shot.run(3);
  expect([blocks.working, blocks.ground(x, z), await columnAt()]).toEqual([false, ground, generated]);

  open();
  await settled(scene.rows);
  brushes.apply(tick);
  for (let n = 0; n < 40 && blocks.working; n++) await shot.run(1);
  await shot.run(3);
  expect(blocks.ground(x, z)).toBeLessThan(ground);
  expect((await columnAt()) & HEIGHT_MASK).toBe(blocks.ground(x, z));
  shot.destroy();
});

/** The faces ring level `level` listed when its count was last read back: each one's corner, height, direction, flags and size. */
async function ringFaces(shot: Awaited<ReturnType<typeof landed>>, level: number) {
  const { root, scene } = shot;
  const region = level + 1;
  const read = async (buffer: GPUBuffer, offset: number, size: number) => {
    const staged = root.device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = root.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, offset, staged, 0, size);
    root.device.queue.submit([encoder.finish()]);
    await staged.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(staged.getMappedRange().slice(0));
    staged.destroy();
    return words;
  };
  // The pool's pages hold every ring's faces, a face's region in its shade
  const fills = await read(root.unwrap(scene.faces.pages), (1 + POOL_PAGES) * 4, POOL_PAGES * 4);
  const words = await read(root.unwrap(scene.faces.list), STARTS[1]! * 16, POOL_PAGES * PAGE * 16);
  const rows = Array.from(fills)
    .flatMap((fill, page) => Array.from({ length: fill }, (_, k) => page * PAGE + k))
    .filter((n) => ((words[n * 4 + 3]! >>> REGION_AT) & 0xf) === region);
  return rows.map((n) => {
    const [x, z, shape, shade] = [words[n * 4]! | 0, words[n * 4 + 1]! | 0, words[n * 4 + 2]!, words[n * 4 + 3]!];
    return {
      x,
      z,
      y: shade >>> HEIGHT_AT,
      direction: (shape >>> DIRECTION_SHIFT) & 7,
      flags: (shape >>> DIRECTION_SHIFT) & ~7 & 0xff,
      size: [(shape & 0xfff) + 1, ((shape >>> 12) & 0xfff) + 1],
      kind: faceKindOf(shade),
    };
  });
}

/** The world trees felled round the player stand nowhere in the rings, never as a tree with leaves of air. */
it('lists no faces of air where world trees were felled', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const [px, pz] = [Math.floor(scene.player.position[0]), Math.floor(scene.player.position[2])];
  const before = (await ringFaces(shot, 0)).length;
  for (let dz = -192; dz <= 192; dz += 8) for (let dx = -192; dx <= 192; dx += 8) scene.terrain.fell(px + dx, pz + dz);
  await shot.run(30);
  const after = await ringFaces(shot, 0);
  expect(after.length).toBeLessThan(before);
  expect(after.filter((face) => face.kind === Kind.air).length).toBe(0);
  shot.destroy();
});

it('lists the walls a cave meets under plain columns in the rings, and its own top and underside', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { blocks, player } = scene;
  // A column whose four neighbours stand as high as it does
  let x = Math.floor(player.position[0]) + 20;
  const z = Math.floor(player.position[2]);
  const ground = (i: number, j: number) => blocks.ground(i, j);
  while (
    [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ].some(([i, j]) => ground(x + i!, z + j!) !== ground(x, z))
  )
    x++;
  const top = ground(x, z);
  for (let y = top - 6; y < top - 3; y++) scene.put(x, y, z, Kind.air);
  await shot.run(30);
  const near = (await ringFaces(shot, 0)).filter((face) => face.flags !== 0 && Math.abs(face.x - x) <= 1 && Math.abs(face.z - z) <= 1);
  const walls = near.filter((face) => face.direction !== 2 && face.direction !== 3);
  expect(walls.map((wall) => wall.direction).sort()).toEqual([0, 1, 4, 5]);
  expect(walls.every((wall) => wall.flags === FLAT && wall.y === top - 6 && Math.max(...wall.size) === 3)).toBe(true);
  const own = near.filter((face) => face.direction === 2 || face.direction === 3).map(({ direction, flags, y }) => [direction, flags, y]);
  expect(own.sort()).toEqual(
    [
      [2, FLAT | ROOF, top - 6],
      [3, FLAT | ROOF, top - 3],
      [2, HUNG, top],
    ].sort(),
  );
  shot.destroy();
});

const morphWalls: {
  name: string;
  depth: number;
  faces: [direction: number, flags: number][];
  sculpt(scene: Scene, x: number, z: number, ground: number): void;
}[] = [
  {
    name: 'plain to plain',
    depth: 1,
    faces: [[0, 0]],
    sculpt(scene, x, z, ground) {
      // A stretch floats over the back row of both; under it the first cell's land stands two higher
      for (let i = x; i < x + 4; i++) {
        for (let y = ground + 10; y < ground + 12; y++) scene.put(i, y, z + 1, Kind.stone);
        if (i < x + 2) for (let y = ground; y < ground + 2; y++) scene.put(i, y, z + 1, Kind.stone);
      }
    },
  },
  {
    name: 'stretch to plain',
    depth: 1,
    faces: [[1, FLAT]],
    sculpt(scene, x, z, ground) {
      // The first cell sinks two but for one column; a stretch floats over the column beside it
      for (const [i, j] of [
        [x, z],
        [x, z + 1],
        [x + 1, z + 1],
      ] as const) {
        for (let y = ground - 2; y < ground; y++) scene.put(i, y, j, Kind.air);
      }
      for (let y = ground + 10; y < ground + 12; y++) scene.put(x + 2, y, z, Kind.stone);
    },
  },
  {
    name: 'plain to stretch',
    depth: 2,
    faces: [[0, 0]],
    sculpt(scene, x, z, ground) {
      // One column sinks one while the rest of its cell rises two; a stretch floats over the column
      // beside it, whose cell rises three around it
      scene.put(x + 1, ground - 1, z, Kind.air);
      for (const [i, j, rise] of [
        [x, z, 2],
        [x, z + 1, 2],
        [x + 1, z + 1, 2],
        [x + 3, z, 3],
        [x + 2, z + 1, 3],
        [x + 3, z + 1, 3],
      ] as const) {
        for (let y = ground; y < ground + rise; y++) scene.put(i, y, j, Kind.stone);
      }
      for (let y = ground + 10; y < ground + 12; y++) scene.put(x + 2, y, z, Kind.stone);
    },
  },
];

it.each(morphWalls)('lists the morph wall from $name', async ({ depth, faces, sculpt }) => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { blocks, player, terrain } = scene;
  // Two cells of level 1 side by side on flat land, four columns by two
  const origin = terrain.origins[1]!;
  let x = Math.floor(player.position[0]) + 20;
  x += (origin.x - x) & 1;
  const z = Math.floor(player.position[2]) + ((origin.y - Math.floor(player.position[2])) & 1);
  const flat = (i: number) =>
    Array.from({ length: 8 }, (_, n) => blocks.ground(i + (n & 3), z + (n >> 2))).every((height) => height === blocks.ground(i, z));
  while (!flat(x)) x += 2;
  const ground = blocks.ground(x, z);
  sculpt(scene, x, z, ground);
  await shot.run(30);
  const between = (await ringFaces(shot, 0)).filter(
    (face) => face.x === x + 2 && face.z === z && face.y === ground - depth && face.direction < 2,
  );
  expect(between.map(({ direction, flags }) => [direction, flags])).toEqual(faces);
  shot.destroy();
});

/** The volume's faces when its count was last read back: each one's corner, height, direction and kind. */
async function volumeFaces(shot: Awaited<ReturnType<typeof landed>>) {
  const { root, scene } = shot;
  const count = scene.faces.counts[0]!;
  const staged = root.device.createBuffer({ size: count * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = root.device.createCommandEncoder();
  encoder.copyBufferToBuffer(root.unwrap(scene.faces.list), STARTS[0]! * 16, staged, 0, count * 16);
  root.device.queue.submit([encoder.finish()]);
  await staged.mapAsync(GPUMapMode.READ);
  const words = new Uint32Array(staged.getMappedRange().slice(0));
  staged.destroy();
  return Array.from({ length: count }, (_, n) => {
    const [x, z, shape, shade] = [words[n * 4]! | 0, words[n * 4 + 1]! | 0, words[n * 4 + 2]!, words[n * 4 + 3]!];
    return {
      x,
      z,
      y: shade >>> HEIGHT_AT,
      direction: (shape >>> DIRECTION_SHIFT) & 7,
      kind: (shade >>> 11) & 0x1f,
      ground: (shade & GROUND) !== 0,
    };
  });
}

/** A column by the player whose four neighbours stand as high as it does, and its ground. */
function flatColumn(blocks: Scene['blocks'], player: Scene['player']) {
  let x = Math.floor(player.position[0]) + 20;
  const z = Math.floor(player.position[2]);
  const ground = (i: number, j: number) => blocks.ground(i, j);
  while (
    [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ].some(([i, j]) => ground(x + i!, z + j!) !== ground(x, z))
  )
    x++;
  return [x, z, ground(x, z)] as const;
}

it('lists the walls round a leaf set into the ground, which its holes show', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const [x, z, top] = flatColumn(scene.blocks, scene.player);
  scene.put(x, top - 1, z, Kind.leaf);
  await shot.run(30);
  // Each face of the four cells beside it and the one under it that looks into the leaf's cell
  const into = (await volumeFaces(shot))
    .filter(
      ({ direction, y, ...at }) =>
        y === top - 1 && Math.abs(at.x - x) + Math.abs(at.z - z) <= 1 && (direction === 2 ? at.x === x && at.z === z : direction !== 3),
    )
    .map(({ direction, ...at }) => `${at.x - x},${at.z - z},${direction}`);
  expect(into.sort()).toEqual(['0,0,0', '0,0,2', '0,0,4', '0,1,5', '1,0,1'].sort());
  shot.destroy();
});

it('shades a top as the look of the land only where it is of the kind the land made there', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const [x, z, top] = flatColumn(scene.blocks, scene.player);
  const lawn = scene.blocks.get(x, top - 1, z);
  expect(lawn).toBe(Kind.grass);
  // Stone and soil on the lawn, grass on it, and a dug top
  scene.put(x, top, z, Kind.stone);
  scene.put(x, top, z + 2, Kind.soil);
  scene.put(x, top, z + 4, Kind.grass);
  scene.put(x, top - 1, z + 6, Kind.air);
  await shot.run(30);
  const tops = (await volumeFaces(shot)).filter(
    (face) => face.x === x && face.direction === 2 && face.z >= z && face.z <= z + 6 && face.z % 2 === z % 2,
  );
  const shaded = tops.map((face) => `${face.z - z}:${face.kind}:${face.ground}`).sort();
  expect(shaded).toEqual([`0:${Kind.stone}:false`, `2:${Kind.soil}:false`, `4:${Kind.grass}:true`, `6:${Kind.soil}:false`]);
  shot.destroy();
});

it('generates the bedrock at the bottom of the volume and draws a pit dug down to it', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { blocks, player, terrain } = scene;
  const [x, z, top] = flatColumn(blocks, player);
  expect(terrain.floor).toBe(0);
  expect(blocks.get(x, 0, z)).toBe(Kind.bedrock);
  for (let y = top - 1; y >= 0; y--) scene.put(x, y, z, Kind.air);
  await shot.run(30);
  expect(blocks.ground(x, z)).toBe(BEDROCK);
  const floor = (await volumeFaces(shot)).filter((face) => face.x === x && face.z === z && face.direction === 2 && face.y === BEDROCK);
  expect(floor.map((face) => face.kind)).toEqual([Kind.bedrock]);
  shot.destroy();
});

it('keeps the air under a placed block when the volume climbs away and back', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { blocks, player, terrain } = scene;
  const x = Math.floor(player.position[0]) + 3;
  const z = Math.floor(player.position[2]);
  const ground = blocks.ground(x, z);
  scene.put(x, ground + 4, z, Kind.stone);
  await shot.run(4);
  const gap = async () => {
    const volume = await terrain.volume.read();
    return [1, 2, 3].map((up) => voxelOf(volume, x, ground + up, z));
  };
  expect(await gap()).toEqual([Kind.air, Kind.air, Kind.air]);
  player.toggleFlying();
  const floor = terrain.floor;
  for (let n = 0; n < 12 && terrain.floor === floor; n++) {
    player.position[1] += 40;
    await shot.run(3);
  }
  expect(terrain.floor).toBeGreaterThan(floor);
  // The volume fills again from level 0's map before the edits patch it, not from the block's top
  player.position[1] = ground + 2;
  for (let n = 0; n < 20 && terrain.floor !== floor; n++) await shot.run(3);
  await shot.run(4);
  expect(terrain.floor).toBe(floor);
  expect(await gap()).toEqual([Kind.air, Kind.air, Kind.air]);

  // Again after level 0 scrolls under the block: its base scrolls with the map, unpatched
  const origin = terrain.origins[0]!.x;
  for (let n = 0; n < 10 && terrain.origins[0]!.x === origin; n++) {
    player.position[0] += 4;
    await shot.run(2);
  }
  expect(terrain.origins[0]!.x).not.toBe(origin);
  for (let n = 0; n < 12 && terrain.floor === floor; n++) {
    player.position[1] += 40;
    await shot.run(3);
  }
  expect(terrain.floor).toBeGreaterThan(floor);
  player.position[1] = ground + 2;
  for (let n = 0; n < 20 && terrain.floor !== floor; n++) await shot.run(3);
  await shot.run(4);
  expect(await gap()).toEqual([Kind.air, Kind.air, Kind.air]);
  shot.destroy();
});

/**
 * The looks two states of the levels hold differently, a line each: the level, the cell's corner,
 * and in each state the column's height and kind, then its look's colour in square roots and
 * canopy, and its slope across, openness and rock, each as bytes.
 */
function looksApart(
  origins: readonly { x: number; y: number }[],
  a: { maps: { words: ArrayLike<number> }; looks: readonly { x: number; y: number }[] },
  b: typeof a,
) {
  const bytes = (word: number) => [0, 8, 16, 24].map((shift) => (word >>> shift) & 0xff).join(' ');
  const shown = (state: typeof a, at: number) =>
    `${state.maps.words[at]! & HEIGHT_MASK}/${(state.maps.words[at]! >>> KIND_SHIFT) & 31} [${bytes(state.looks[at]!.x)} | ${bytes(state.looks[at]!.y)}]`;
  const lines: string[] = [];
  for (let at = 0; at < a.looks.length; at++) {
    if (a.looks[at]!.x === b.looks[at]!.x && a.looks[at]!.y === b.looks[at]!.y) continue;
    const level = Math.floor(at / (SPAN * SPAN));
    const cell = at % (SPAN * SPAN);
    lines.push(
      `L${level} ${origins[level]!.x + ((cell % SPAN) << level)},${origins[level]!.y + (Math.floor(cell / SPAN) << level)}: ${shown(a, at)} vs ${shown(b, at)}`,
    );
  }
  return lines;
}

async function settleEdits(shot: Awaited<ReturnType<typeof landed>>, frames: number, limit = 60) {
  for (let n = 0; n < limit && shot.scene.blocks.working; n++) await shot.run(1);
  await shot.run(frames);
}

it('scrolls the maps over a crater, digs and a pour to what a whole fill and the edits give', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { blocks, player, terrain } = scene;
  const [x, , z] = player.position.map(Math.floor) as [number, number, number];
  scene.blast([x + 6.5, blocks.ground(x + 6, z - 4), z - 3.5], 5);
  for (let n = 0; n < 12; n++) scene.put(x - 3 + (n % 4), blocks.ground(x - 3 + (n % 4), z + 5) - 1, z + 5 + Math.floor(n / 4), Kind.air);
  scene.fluid.pour(x + 6, z - 4, { water: 4, reach: 1, seconds: 2 });
  await settleEdits(shot, 4);
  expect(scene.fluid.depthsAt(x + 6, z - 4)?.water ?? 0).toBeGreaterThan(0);
  const state = async () => ({
    maps: await mapsOf(terrain),
    looks: await terrain.looks.read(),
    volume: (await terrain.volume.read()).voxels,
    faces: [...scene.stats().faces],
  });
  player.toggleFlying();
  // Away along x, so the edits cross level 0's edge at 128 cells and level 1's map scrolls over them
  let compared = 0;
  for (let leg = 0; leg < 6; leg++) {
    for (let n = 0; n < 8; n++) {
      player.position[0] += 4;
      await shot.run(1);
    }
    await shot.run(2);
    const scrolled = await state();
    terrain.refill((1 << LEVELS) - 1);
    await shot.run(3);
    const whole = await state();
    expect(scrolled.maps, `the maps after leg ${leg}`).toEqual(whole.maps);
    expect(looksApart(terrain.origins, scrolled, whole), `the looks after leg ${leg}, scrolled vs whole`).toEqual([]);
    expect(scrolled.volume, `the volume after leg ${leg}`).toEqual(whole.volume);
    // What the faces list from them, the edits' columns among it
    expect(scrolled.faces, `the faces after leg ${leg}`).toEqual(whole.faces);
    compared++;
  }
  expect(compared).toBe(6);
  shot.destroy();
}, 60_000);

it('keeps the volume slid by a diagonal flight equal to a full refill', async () => {
  const shot = await stage(320, 180, { smooth: false });
  const { scene } = shot;
  const { blocks, player, terrain } = scene;
  scene.day.hour = 11;
  player.toggleFlying();
  const [x, z] = [Math.floor(SPAWN.position[0] - 140), Math.floor(SPAWN.position[2] + 60)];
  const [fx, , fz] = facing(SPAWN.yaw, 0);
  const [ox, oz] = [x - fx * 30, z - fz * 30];
  const height = STOREYS / 2;
  player.position.splice(0, 3, ox, 200, oz);
  player.face(SPAWN.yaw, -0.3);
  for (let n = 0; n < 300 && !(blocks.ready && blocks.holds(x, z)); n++) await shot.run(1);
  await shot.run(4);
  const ground = blocks.ground(x, z);
  player.position[1] = height;
  await shot.run(30);

  for (const tick of [
    stoneBall(x, ground + 4, z, 10),
    stoneBall(x + 16, ground, z - 12, 7, true),
    ...Array.from({ length: 6 }, (_, k) => stoneBall(x - 10 + k * 4, ground + 4, z, 3, true)),
  ])
    scene.brushes.apply(tick);
  scene.brushes.lift();
  await settleEdits(shot, 30, 900);

  const floor = terrain.floor;
  const origin = { ...terrain.origins[0]! };
  // Cross many steps in both axes without changing the floor, then return with the edits off-centre
  for (let n = 0; n <= 120; n++) {
    const t = n <= 60 ? n / 60 : (120 - n) / 60;
    player.position.splice(0, 3, ox + 300 * t, height, oz + 300 * t);
    await shot.run(1);
    expect(terrain.floor).toBe(floor);
  }
  player.position.splice(0, 3, ox + 24, height, oz - 40);
  await settleEdits(shot, 30, 900);
  expect(terrain.origins[0]!.x).not.toBe(origin.x);
  expect(terrain.origins[0]!.y).not.toBe(origin.y);

  const slid = await terrain.volume.read();
  expect(voxelOf(slid, x, ground + 8, z), 'stone above the tunnel').toBe(Kind.stone);
  expect(voxelOf(slid, x, ground + 4, z), 'air inside the tunnel').toBe(Kind.air);
  terrain.refill(1);
  await settleEdits(shot, 30, 900);
  expect(terrain.floor).toBe(floor);
  const filled = await terrain.volume.read();
  expect(filled.origin).toEqual(slid.origin);
  let differing = 0;
  for (let i = 0; i < slid.voxels.length; i++) if (slid.voxels[i] !== filled.voxels[i]) differing++;
  expect(differing, 'packed voxel words changed by a full refill').toBe(0);
  shot.destroy();
}, 60_000);

it('shapes the land beside an edit a walk comes back to as a whole fill does', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { blocks, player, terrain } = scene;
  const [px, , z] = player.position.map(Math.floor) as [number, number, number];
  // A pillar a step's first column past level 0's, which a scroll keeps while it fills its neighbour again
  const x = px + 3 + ((((1 - px - 3) % STEP) + STEP) % STEP);
  const ground = blocks.ground(x, z);
  expect(ground).toBeGreaterThan(SEA);
  for (let y = ground; y < ground + 12; y++) scene.put(x, y, z, Kind.stone);
  const around = async () => {
    const map = await terrain.maps.read();
    const origin = terrain.origins[0]!;
    return Array.from({ length: 15 }, (_, n) => map[(z - 1 + Math.floor(n / 5) - origin.y) * SPAN + x - 3 + (n % 5) - origin.x]!);
  };
  await settleEdits(shot, 6);
  player.toggleFlying();
  for (const dx of [5, -5]) {
    for (let n = 0; n < 40; n++) {
      player.position[0] += dx;
      await shot.run(1);
    }
  }
  await settleEdits(shot, 6);
  const walked = await around();
  terrain.refill((1 << LEVELS) - 1);
  await settleEdits(shot, 6);
  expect(walked).toEqual(await around());
  shot.destroy();
});

/** The levels' map words and run lists, with where each level's map starts. */
async function placedMapsOf(terrain: Scene['terrain']) {
  return { ...(await mapsOf(terrain)), origins: terrain.origins.map((origin) => [origin.x, origin.y] as const) };
}

/** Of two states of the maps, the cells of each level that both hold whose run list differs, or whose word does where one has a list. */
function differing(a: Awaited<ReturnType<typeof placedMapsOf>>, b: Awaited<ReturnType<typeof placedMapsOf>>) {
  const listsOf = (lists: number[]) => {
    const each = new Map<number, string>();
    for (let i = 0; i < lists.length; i += 2 + (lists[i + 1]! & 0xffff))
      each.set(lists[i]!, lists.slice(i + 1, i + 2 + (lists[i + 1]! & 0xffff)).join());
    return each;
  };
  const [p, q] = [listsOf(a.lists), listsOf(b.lists)];
  return Array.from({ length: LEVELS }, (_, level) => {
    const [ax, az] = a.origins[level]!;
    const [bx, bz] = b.origins[level]!;
    const [sx, sz] = [(bx - ax) >> level, (bz - az) >> level];
    let count = 0;
    for (let j = Math.max(0, sz); j < Math.min(SPAN, SPAN + sz); j++) {
      for (let i = Math.max(0, sx); i < Math.min(SPAN, SPAN + sx); i++) {
        const [at, there] = [(level * SPAN + j) * SPAN + i, (level * SPAN + j - sz) * SPAN + i - sx];
        const listed = p.has(at) || q.has(there);
        if (p.get(at) !== q.get(there) || (listed && a.words[at] !== b.words[there])) count++;
      }
    }
    return count;
  });
}

it('keeps the run lists as a whole fill lays them through walks, edits, climbs and a small pool', async () => {
  type Shot = Awaited<ReturnType<typeof landed>>;
  type Place = readonly [x: number, y: number, z: number];
  const lump = (x: number, y: number, z: number, radius: number, inverse = false): Tick => ({
    brush: 'sphere',
    target: { x, y, z, nx: 0, ny: 0, nz: 0 },
    radius,
    strength: 0.5,
    inverse,
    kind: Kind.soil,
  });
  const settle = async (shot: Shot) => {
    for (let n = 0; n < 200 && shot.scene.blocks.working; n++) await shot.run(1);
    await shot.run(6);
  };
  /** Moves the eye to `to` five cells a frame, then waits for the land there. */
  const go = async (shot: Shot, to: Place) => {
    const { position } = shot.scene.player;
    const steps = Math.max(1, Math.ceil(Math.hypot(to[0] - position[0]!, to[1] - position[1]!, to[2] - position[2]!) / 5));
    const from = [...position];
    for (let n = 1; n <= steps; n++) {
      for (let k = 0; k < 3; k++) position[k] = from[k]! + ((to[k]! - from[k]!) * n) / steps;
      await shot.run(1);
    }
    for (let n = 0; n < 300 && !(shot.scene.blocks.ready && shot.scene.blocks.holds(Math.floor(to[0]), Math.floor(to[2]))); n++)
      await shot.run(1);
    await settle(shot);
  };
  const stroke = async (shot: Shot, ticks: Tick[]) => {
    for (const tick of ticks) shot.scene.brushes.apply(tick);
    shot.scene.brushes.lift();
    await settle(shot);
  };

  // A trail of lumps rising off the ground by the start, and later a second trail far off; the
  // walked world's pool holds fewer tiles than both, so walking between them evicts the other's
  const walked = await landed(320, 180, { pooled: 16 });
  const [x, , z] = walked.scene.player.position.map(Math.floor) as [number, number, number];
  const ground = walked.scene.blocks.ground(x + 40, z);
  const trail = (x: number, z: number, ground: number) =>
    Array.from({ length: 14 }, (_, k) => lump(x + 30 + k * 3, ground + 2 + k * 3, z + k * 2, 4));
  const home: Place = [x, ground + 40, z];
  const far: Place = [x + 600, ground + 40, z];
  walked.scene.player.toggleFlying();
  const strokes: Tick[][] = [trail(x, z, ground)];
  await go(walked, home);
  await stroke(walked, strokes[0]!);

  /** The cells of each level whose run list, or listed word, differs from a fresh stage's laid whole with the same strokes where the eye now is. */
  const compared = async () => {
    const fresh = await landed(320, 180);
    fresh.scene.player.toggleFlying();
    for (const ticks of strokes) {
      const [tx, , tz] = [ticks[0]!.target.x, 0, ticks[0]!.target.z];
      await go(fresh, [tx, home[1], tz]);
      await stroke(fresh, ticks);
    }
    fresh.scene.player.position.splice(0, 3, ...walked.scene.player.position);
    fresh.scene.terrain.refill((1 << LEVELS) - 1);
    await settle(fresh);
    const counts = differing(await placedMapsOf(walked.scene.terrain), await placedMapsOf(fresh.scene.terrain));
    fresh.destroy();
    return counts;
  };
  const counts: Record<string, number[]> = {};
  // Away and back along x, along z and across, over level 0's and the tiles' borders
  for (const [dx, dz] of [
    [200, 0],
    [0, 200],
    [-150, -150],
  ] as const) {
    await go(walked, [home[0] + dx, home[1], home[2] + dz]);
    counts[`away ${dx},${dz}`] = await compared();
    await go(walked, home);
    counts[`back from ${dx},${dz}`] = await compared();
  }
  // A second trail far off takes the pool from the first, which comes back derived again
  await go(walked, far);
  strokes.push(trail(far[0], far[2], walked.scene.blocks.ground(far[0] + 40, far[2])));
  await stroke(walked, strokes[1]!);
  counts['far trail'] = await compared();
  const derived = walked.scene.stats().cache!.derived;
  await go(walked, home);
  counts['back to the first'] = await compared();
  expect(walked.scene.stats().cache!.derived).toBeGreaterThan(derived);
  // Edits over the listed trail: a lump on it, a dig through it, the dig undone and done again
  const [mx, my, mz] = [x + 50, ground + 22, z + 13];
  strokes.push([lump(mx, my + 4, mz, 5)]);
  await stroke(walked, strokes[2]!);
  counts['lump on it'] = await compared();
  strokes.push([lump(mx, my, mz, 4, true)]);
  await stroke(walked, strokes[3]!);
  counts['dug through'] = await compared();
  walked.scene.brushes.undo();
  const dig = strokes.pop()!;
  await settle(walked);
  counts.undone = await compared();
  walked.scene.brushes.redo();
  strokes.push(dig);
  await settle(walked);
  counts.redone = await compared();
  // The eye climbs 150 cells over the trail and drops back, the volume's storeys stepping past it
  await go(walked, [mx, home[1] + 150, mz]);
  counts.climbed = await compared();
  await go(walked, [mx, home[1], mz]);
  counts.dropped = await compared();

  const none = Array.from({ length: LEVELS }, () => 0);
  expect(counts).toEqual(Object.fromEntries(Object.keys(counts).map((step) => [step, none])));
  walked.destroy();
}, 600_000);

// Sparks over the lake fly in front of the sea, which once covered them as if they were under it
it('shows sparks over the water', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { player } = scene;
  scene.day.hour = 12;
  const [dx, , dz] = facing(player.yaw, 0);
  const [x, , z] = player.position;
  const lake = [x! + dx * 30, z! + dz * 30] as const;
  expect(scene.blocks.ground(Math.floor(lake[0]), Math.floor(lake[1]))).toBeLessThan(SEA);
  player.face(player.yaw, -0.25);
  scene.settle();
  await shot.run(20);
  const sparked = async (on: boolean) => {
    for (let n = 0; n < 6; n++) {
      if (on) scene.effects.blast([lake[0], SEA + 2, lake[1]], 1, []);
      await shot.run(1);
    }
    return shot.pixels();
  };
  const before = await sparked(false);
  const after = await sparked(true);
  let orange = 0;
  for (let at = 0; at < after.length; at += 4) {
    if (after[at]! - after[at + 2]! > before[at]! - before[at + 2]! + 60) orange++;
  }
  expect(orange).toBeGreaterThan(8);
  shot.destroy();
});

// A crater is one stamp the GPU puts into its volume as the CPU does into its own, and the far
// levels sink under it where it blasted most of a cell, while no wider cell rises over its rim
it('blasts the same crater on the GPU as on the CPU, near and in the far levels', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { blocks, player, terrain } = scene;
  const [x, z] = [Math.floor(player.position[0]) + 4, Math.floor(player.position[2]) + 18];
  const ground = blocks.ground(x, z);
  expect(ground).toBeGreaterThan(SEA + 2);
  const levels = async () => {
    const maps = await terrain.maps.read();
    return [2, 6].map((level) => {
      const origin = terrain.origins[level]!;
      return maps[(level * SPAN + ((z - origin.y) >> level)) * SPAN + ((x - origin.x) >> level)]! & HEIGHT_MASK;
    });
  };
  const before = await levels();
  scene.blast([x + 0.5, ground, z + 0.5], 8);
  // The crater goes in over a few frames, a layer at a time
  for (let n = 0; n < 60 && scene.blocks.working; n++) await shot.run(1);
  await shot.run(3);

  const volume = await terrain.volume.read();
  let differ = 0;
  let carved = 0;
  for (let y = ground - 12; y < ground + 8; y++) {
    for (let cz = z - 14; cz <= z + 14; cz++) {
      for (let cx = x - 14; cx <= x + 14; cx++) {
        const gpu = voxelOf(volume, cx, y, cz);
        if (gpu !== blocks.get(cx, y, cz)) differ++;
        if (y < ground && gpu === Kind.air) carved++;
      }
    }
  }
  expect(differ).toBe(0);
  expect(carved).toBeGreaterThan(400);
  const after = await levels();
  expect(after[0]).toBeLessThan(before[0]!);
  expect(after[1]).toBeLessThanOrEqual(before[1]!);
  shot.destroy();
});

it('keeps a tower and a crater on a tall slope, laid once, as the volume climbs past them and back', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { blocks, player, terrain } = scene;
  const [x, z] = await tallSlope(terrain);
  player.toggleFlying();
  player.position.splice(0, 3, x + 0.5, 100, z + 0.5);
  for (let n = 0; n < 150 && !(blocks.ground(x, z) > SEA); n++) await shot.run(1);
  hover(player, blocks.ground(x, z), 2);
  const settle = async () => {
    for (let n = 0; n < 60 && (blocks.working || !blocks.ready); n++) await shot.run(1);
    await shot.run(4);
  };
  await settle();
  const ground = blocks.ground(x, z);
  const start = terrain.floor;
  expect(ground).toBeGreaterThan(SEA + 300);
  expect(
    Math.max(Math.abs(blocks.ground(x, z - 24) - blocks.ground(x, z + 24)), Math.abs(blocks.ground(x - 24, z) - blocks.ground(x + 24, z))),
  ).toBeGreaterThan(20);
  expect(ground - start).toBeGreaterThan(0);
  expect(ground - start).toBeLessThan(STOREYS);

  const tower = buildTower(scene, x + 3, z, 4);
  const crater = [x - 6, z - 6] as const;
  scene.blast([crater[0] + 0.5, blocks.ground(...crater), crater[1] + 0.5], 5);
  await settle();
  const profile = () => {
    const heights: number[] = [];
    for (let dz = -7; dz <= 7; dz++) for (let dx = -7; dx <= 7; dx++) heights.push(blocks.ground(crater[0] + dx, crater[1] + dz));
    return heights;
  };
  const dug = profile();
  expect(blocks.ground(tower.x, tower.z)).toBe(tower.top);

  // Count the volumes the CPU takes in, and the floors and corners that call for one
  let adopted = 0;
  const adopt = blocks.adopt;
  blocks.adopt = (...args) => {
    adopted++;
    adopt(...args);
  };
  const floors = new Set<number>([start]);
  let moves = 0;
  const travel = async (rise: number) => {
    for (let step = 0; step < 12; step++) {
      const [floor, corner] = [terrain.floor, terrain.origins[0]!.x];
      player.position[1] += rise;
      await shot.run(3);
      if (terrain.floor !== floor || terrain.origins[0]!.x !== corner) moves++;
      floors.add(terrain.floor);
    }
  };
  await travel(40);
  // Up here the tower and the crater lie under the volume, read from level 0's patched map
  expect(terrain.floor).toBeGreaterThan(tower.top);
  expect(blocks.ground(tower.x, tower.z)).toBe(tower.top);
  expect(profile()).toEqual(dug);
  await travel(-40);
  hover(player, ground, 2);
  await settle();

  expect(floors.size).toBeGreaterThan(2);
  expect(terrain.floor).toBe(start);
  expect(adopted).toBeGreaterThan(0);
  expect(adopted).toBeLessThanOrEqual(moves + 1);
  expect(blocks.ground(tower.x, tower.z)).toBe(tower.top);
  expect(profile()).toEqual(dug);
  const volume = await terrain.volume.read();
  expectTowerBoundary(volume, tower);
  let differ = 0;
  for (let y = ground - 20; y < ground + 20; y++) {
    for (let cz = crater[1] - 8; cz <= crater[1] + 8; cz++) {
      for (let cx = crater[0] - 8; cx <= crater[0] + 8; cx++) if (voxelOf(volume, cx, y, cz) !== blocks.get(cx, y, cz)) differ++;
    }
  }
  expect(differ).toBe(0);
  shot.destroy();
});

it('lays the brush on the stretch it aims at: the floor under a deck or the deck, from above or below', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const { blocks } = scene;
  const settle = async () => {
    for (let n = 0; n < 200 && blocks.working; n++) await shot.run(1);
    await shot.run(6);
  };
  // Dry land a few cells from the player, with a deck nine wide floating three over its highest column
  const [px, , pz] = scene.player.position.map(Math.floor) as [number, number, number];
  let [x, z] = [px, pz];
  const square = (cx: number, cz: number, reach: number) =>
    Array.from(
      { length: (2 * reach + 1) ** 2 },
      (_, n) => [cx + (n % (2 * reach + 1)) - reach, cz + Math.floor(n / (2 * reach + 1)) - reach] as const,
    );
  for (const [ox, oz] of square(0, 0, 3)) {
    [x, z] = [px + ox * 12, pz + oz * 12];
    if (square(x, z, 9).every(([cx, cz]) => blocks.ground(cx, cz) > SEA + 1)) break;
  }
  const floors = new Map(square(x, z, 9).map(([cx, cz]) => [`${cx},${cz}`, blocks.ground(cx, cz)]));
  const floor = (cx: number, cz: number) => floors.get(`${cx},${cz}`)!;
  const deck = Math.max(...square(x, z, 4).map(([cx, cz]) => floor(cx, cz))) + 3;
  for (const [cx, cz] of square(x, z, 4)) scene.put(cx, deck, cz, Kind.stone);
  await settle();

  // A ring at the deck's edge: aimed at its top, the deck's columns give its top and those past
  // the edge their own ground, so the ring drapes down the edge; aimed at the floor under it, every
  // column gives its floor
  const ring = square(x + 4, z, 4).filter(([cx, cz]) => Math.hypot(cx - x - 4, cz - z) <= 4);
  const onDeck = ([cx, cz]: readonly [number, number]) => Math.abs(cx - x) <= 4 && Math.abs(cz - z) <= 4;
  expect(
    ring.map(([cx, cz]) => blocks.groundNear(cx, cz, deck)),
    'aimed at the deck',
  ).toEqual(ring.map((at) => (onDeck(at) ? deck + 1 : floor(...at))));
  expect(
    ring.map(([cx, cz]) => blocks.groundNear(cx, cz, floor(x + 2, z) - 1)),
    'aimed at the floor under it',
  ).toEqual(ring.map((at) => floor(...at)));

  // Levelled from the floor under the deck to a cell short of it, the floor rises and the deck
  // stays; levelled on the deck a cell up, the deck's top rises and the floor under it stays
  const level = (tx: number, ty: number, tz: number, to: number): Tick => ({
    brush: 'level',
    target: { x: tx, y: ty, z: tz, nx: 0, ny: 1, nz: 0 },
    radius: 3,
    strength: 1,
    inverse: false,
    kind: Kind.stone,
    level: to,
  });
  scene.brushes.apply(level(x - 2, floor(x - 2, z) - 1, z, deck - 1));
  await settle();
  expect(blocks.groundNear(x - 2, z, floor(x - 2, z) - 1), 'the floor under the deck rose').toBe(deck - 1);
  expect(
    square(x, z, 4).map(([cx, cz]) => blocks.groundNear(cx, cz, deck)),
    'the deck stayed',
  ).toEqual(square(x, z, 4).map(() => deck + 1));
  scene.brushes.apply(level(x + 2, deck, z, deck + 2));
  await settle();
  expect(blocks.groundNear(x + 2, z, deck), 'the deck rose a cell').toBe(deck + 2);
  expect(blocks.groundNear(x + 2, z, floor(x + 2, z) - 1), 'the floor under it stayed').toBe(floor(x + 2, z));
  shot.destroy();
}, 300_000);
