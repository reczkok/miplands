import { expect, it } from 'vitest';
import { Kind } from '../src/world/cells.ts';
import { HEIGHT_AT, PAGE, POOL_PAGES, REGION_AT, STARTS } from '../src/render/faces.ts';
import { landed } from './shoot.ts';

type Shot = Awaited<ReturnType<typeof landed>>;

async function read(shot: Shot, buffer: GPUBuffer, offset: number, size: number) {
  const { device } = shot.root;
  const staged = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, offset, staged, 0, size);
  device.queue.submit([encoder.finish()]);
  await staged.mapAsync(GPUMapMode.READ);
  const words = new Uint32Array(staged.getMappedRange().slice(0));
  staged.destroy();
  return words;
}

/** Level 0's faces in the pool over the cells from `x, z` to `x + 8, z + 8`, as `x y z shape` keys. */
async function tileFaces(shot: Shot, x: number, z: number) {
  const { scene, root } = shot;
  const fills = await read(shot, root.unwrap(scene.faces.pages), (1 + POOL_PAGES) * 4, POOL_PAGES * 4);
  const words = await read(shot, root.unwrap(scene.faces.list), STARTS[1]! * 16, POOL_PAGES * PAGE * 16);
  const keys: string[] = [];
  for (const [page, fill] of fills.entries()) {
    for (let k = 0; k < fill; k++) {
      const n = (page * PAGE + k) * 4;
      const [fx, fz, shape, shade] = [words[n]! | 0, words[n + 1]! | 0, words[n + 2]!, words[n + 3]!];
      if (((shade >>> REGION_AT) & 0xf) === 1 && fx >= x && fx < x + 8 && fz >= z && fz < z + 8)
        keys.push(`${fx} ${shade >>> HEIGHT_AT} ${fz} ${shape}`);
    }
  }
  return keys.sort();
}

/** The cells of a whole tile of level 0's map some way east of the player, where its faces list. */
function tileNear(shot: Shot) {
  const { scene } = shot;
  const origin = scene.terrain.origins[0]!;
  const x = origin.x + Math.ceil((scene.player.position[0]! + 32 - origin.x) / 8) * 8;
  const z = origin.y + Math.floor((scene.player.position[2]! - origin.y) / 8) * 8;
  return [x, z] as const;
}

it('lists a tile of more faces than a tile could take before whole, in one pool every ring takes from', async () => {
  const shot = await landed(320, 180);
  const { scene } = shot;
  const [x, z] = tileNear(shot);
  let top = 0;
  for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) top = Math.max(top, scene.blocks.ground(x + i, z + j));
  // Stone in a three-dimensional checkerboard over the tile: every block alone, six faces each
  for (let i = 0; i < 8; i++)
    for (let j = 0; j < 8; j++) for (let y = top + 2; y < top + 18; y++) if ((i + j + y) % 2 === 0) scene.put(x + i, y, z + j, Kind.stone);
  await shot.run(30);
  const faces = await tileFaces(shot, x, z);
  const { regions, pool, casters } = scene.faces.capacity;
  shot.destroy();
  expect(faces.length).toBeGreaterThan(32 * PAGE);
  expect(regions.map(({ lost, kept }) => lost + kept)).toEqual(regions.map(() => 0));
  expect(pool.used).toBeGreaterThan(0);
  expect(pool.used).toBeLessThanOrEqual(pool.pages);
  // The sun's layers list the near rings' casters from the pool's pages, all of them
  expect(casters.listed).toBeGreaterThan(0);
  expect(casters.lost).toBe(0);
}, 120_000);

it("keeps a tile's last list when the pool cannot hold its new one, reports the loss, and lists it once there is room", async () => {
  const shot = await landed(320, 180);
  const { scene, root } = shot;
  const pages = root.unwrap(scene.faces.pages);
  const [x, z] = tileNear(shot);
  const [bx, bz] = [x + 3, z + 3];
  const ground = scene.blocks.ground(bx, bz);
  const before = await tileFaces(shot, x, z);
  // The pool left with no free page; no tile gives one back, as nothing scrolls and every tile listing again holds land
  const [free] = await read(shot, pages, 0, 4);
  root.device.queue.writeBuffer(pages, 0, new Int32Array([0]));
  scene.put(bx, ground + 1, bz, Kind.stone);
  await shot.run(10);
  const kept = await tileFaces(shot, x, z);
  const short = scene.faces.capacity.regions[1]!;
  const [left] = await read(shot, pages, 0, 4);
  root.device.queue.writeBuffer(pages, 0, new Int32Array([free!]));
  await shot.run(10);
  const after = await tileFaces(shot, x, z);
  const listed = scene.faces.capacity.regions[1]!;
  shot.destroy();

  expect(left).toBe(0);
  expect(kept).toEqual(before);
  expect(short.kept).toBeGreaterThan(0);
  expect(short.lost).toBeGreaterThan(0);
  // The tile wanted its new list again with each frame, and took it once the pool had room
  expect(after).not.toEqual(before);
  const highest = (keys: string[]) =>
    Math.max(
      ...keys
        .map((key) => key.split(' ').map(Number))
        .filter(([fx, , fz]) => fx === bx && fz === bz)
        .map(([, fy]) => fy!),
    );
  expect(highest(after)).toBeGreaterThan(highest(before));
  expect([listed.kept, listed.lost]).toEqual([0, 0]);
}, 120_000);

it("opens every page of the rings' tiles in view, though one tile's chain holds the whole pool", async () => {
  const shot = await landed(320, 180);
  const { scene, root } = shot;
  const [chunks, clusters, pages] = [scene.faces.viewChunks, scene.faces.clusters, scene.faces.pages].map((buffer) => root.unwrap(buffer));
  const NONE = 0xffffffff;
  /** The runs the next frame opens, a tile and a page each. */
  const opened = async () => {
    root.device.queue.writeBuffer(chunks!, 0, new Uint32Array(chunks!.size / 4).fill(NONE));
    await shot.run(1, 0);
    const words = await read(shot, chunks!, 0, chunks!.size);
    const runs: string[] = [];
    for (let n = 0; n < words.length && words[n] !== NONE; n += 2) runs.push(`${words[n]} ${words[n + 1]}`);
    return runs;
  };
  // A tile in view, and the chain of its pages
  const tile = Number((await opened())[0]!.split(' ')[0]);
  const tiles = await read(shot, clusters!, 0, clusters!.size);
  const [fills, next] = [
    await read(shot, pages!, (1 + POOL_PAGES) * 4, POOL_PAGES * 4),
    await read(shot, pages!, (1 + 2 * POOL_PAGES) * 4, POOL_PAGES * 4),
  ];
  const WORDS = 16;
  const own: number[] = [];
  for (let page = tiles[tile * WORDS + 11]!, k = 0; k < tiles[tile * WORDS + 3]!; k++, page = next[page]!) own.push(page);
  // The tile takes every page of the pool, the others' emptied ahead of its own, and no other tile holds any
  const ahead = Array.from({ length: POOL_PAGES }, (_, page) => page).filter((page) => !own.includes(page));
  const chain = [...ahead, ...own];
  for (const page of ahead) fills[page] = 0;
  chain.forEach((page, k) => (next[page] = chain[k + 1] ?? 0));
  for (let other = 0; other < tiles.length / WORDS; other++)
    if (other !== tile) [tiles[other * WORDS + 3], tiles[other * WORDS + 7]] = [0, 0];
  [tiles[tile * WORDS + 3], tiles[tile * WORDS + 11]] = [POOL_PAGES, chain[0]!];
  root.device.queue.writeBuffer(clusters!, 0, tiles);
  root.device.queue.writeBuffer(pages!, 0, new Int32Array([0]));
  root.device.queue.writeBuffer(pages!, (1 + POOL_PAGES) * 4, fills);
  root.device.queue.writeBuffer(pages!, (1 + 2 * POOL_PAGES) * 4, next);
  const runs = await opened();
  shot.destroy();

  expect(own.length).toBeGreaterThan(0);
  expect(runs).toHaveLength(POOL_PAGES);
  expect(own.filter((page) => !runs.includes(`${tile} ${page}`))).toEqual([]);
}, 120_000);
