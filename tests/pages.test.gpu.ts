import { expect, it } from 'vitest';
import { POOL_PAGES } from '../src/render/faces.ts';
import { landed } from './shoot.ts';

it('hands each page of the pool to one tile, and loses none, when every ring lists at once past its room', async () => {
  const shot = await landed(320, 180);
  const { scene, root } = shot;
  const raw = root.unwrap(scene.faces.pages);
  type Pool = { free: number; cut: number; stack: number[]; next: number[] };
  type Tile = { paged: number; first: number; retiredPaged: number; wanting: number };
  /** The pages held more or less than once among the tiles' chains, the free stack and `parked`, and how many tiles wait for room. */
  const misplaced = async (parked: number[]) => {
    const pool = (await scene.faces.pages.read()) as Pool;
    const tiles = (await scene.faces.clusters.read()) as Tile[];
    const held = Array.from({ length: POOL_PAGES }, () => 0);
    for (const page of [...pool.stack.slice(0, pool.free), ...parked]) held[page]!++;
    for (const { paged, first, retiredPaged } of tiles) {
      expect(retiredPaged).toBe(0);
      for (let k = 0, page = first; k < paged; k++, page = pool.next[page]!) held[page]!++;
    }
    expect(pool.cut).toBe(-1);
    return {
      wrong: held.flatMap((times, page) => (times === 1 ? [] : [`${page}×${times}`])),
      wanting: tiles.filter(({ wanting }) => wanting).length,
    };
  };
  expect((await misplaced([])).wrong).toEqual([]);

  // Park all but a quarter of the pages a full relist takes: they leave the stack for the test
  const pool = (await scene.faces.pages.read()) as Pool;
  const room = Math.floor((POOL_PAGES - pool.free) / 4);
  const parked = pool.stack.slice(room, pool.free);
  root.device.queue.writeBuffer(raw, 0, new Int32Array([room]));
  scene.relist();
  let starved = 0;
  for (let frame = 0; frame < 6; frame++) {
    await shot.run(1);
    const { wrong, wanting } = await misplaced(parked);
    expect(wrong).toEqual([]);
    starved = Math.max(starved, wanting);
  }
  expect(starved).toBeGreaterThan(0);

  // The parked pages back on the stack: every tile lists again, all its faces
  const { free } = (await scene.faces.pages.read()) as Pool;
  root.device.queue.writeBuffer(raw, 4 + free * 4, new Uint32Array(parked));
  root.device.queue.writeBuffer(raw, 0, new Int32Array([free + parked.length]));
  await shot.run(10);
  expect(await misplaced([])).toEqual({ wrong: [], wanting: 0 });
  const { regions } = scene.faces.capacity;
  shot.destroy();
  expect(regions.map(({ lost, kept }) => lost + kept)).toEqual(regions.map(() => 0));
}, 180_000);
