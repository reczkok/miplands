import { expect, it, onTestFinished } from 'vitest';
import type { Cell, Unadmitted } from '../src/blocks.ts';
import { SIDE } from '../src/bricks.ts';
import { Kind } from '../src/cells.ts';
import { MARGIN } from '../src/terrain.ts';
import { landed } from './shoot.ts';

/**
 * A scene on the plain whose page credit a test can hold, and a spot inside its window with the
 * ground's height. Only an edit that leaves water a space over the ground asks for pages.
 */
async function plain() {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { loam } = shot;
  loam.holdAt([4104, 246, -2040]);
  await shot.run(25);
  const { terrain, blocks } = loam;
  const { pageLedger } = terrain.water;
  const [bx, bz] = [(terrain.origins[0]!.x + MARGIN) / SIDE, (terrain.origins[0]!.y + MARGIN) / SIDE];
  let held: { release(): void } | undefined;
  /** Holds every page the ledger has left, or with `false` gives them back. */
  const full = (holding: boolean) => {
    held?.release();
    held = holding ? pageLedger.reserve(pageLedger.room('window'), 'window') : undefined;
  };
  const [x, z] = [(bx + 4) * SIDE + 4, (bz + 4) * SIDE + 4];
  return { shot, loam, blocks, full, x, z, y: blocks.ground(x, z) };
}

/** A slab of stone four by four, a cell thick, whose least corner is at `x, y, z`. */
const slab = (x: number, y: number, z: number): Cell[] => Array.from({ length: 16 }, (_, n) => [x + (n % 4), y, z + Math.floor(n / 4), Kind.stone]);

it('drops an edit waiting for room once the player asks for another, which goes in as room frees', async () => {
  const { shot, blocks, full, x, y, z } = await plain();
  full(true);
  const revision = blocks.bricks.revision;
  const heard: string[] = [];
  const told = (answer: Unadmitted) => void heard.push(answer.kind === 'waiting' ? answer.kind : answer.reason);
  blocks.place(slab(x + 8, y + 4, z), { source: { cause: 'place', edit: 0, stroke: 0 }, told });
  await shot.run(4);
  expect(heard).toEqual(['waiting']);
  // Another slab beside it, which waits in its place
  blocks.place(slab(x, y + 4, z), { source: { cause: 'place', edit: 0, stroke: 0 }, told });
  await shot.run(4);
  expect(heard).toEqual(['waiting', 'superseded', 'waiting']);
  expect(blocks.bricks.revision).toBe(revision);

  full(false);
  await shot.run(12);
  expect([blocks.get(x, y + 4, z), blocks.get(x + 8, y + 4, z), blocks.bricks.revision - revision, blocks.working]).toEqual([Kind.stone, Kind.air, 1, false]);
  expect(heard).toEqual(['waiting', 'superseded', 'waiting']);
});

it('takes back with an undo a stroke whose ticks wait for room, before they go in, and only that stroke', async () => {
  const { shot, loam, blocks, full, x, y, z } = await plain();
  const { brushes } = loam;
  /** A ball of stone in the air over the plain, which leaves water a space under it. */
  const ball = (at: number) => ({ brush: 'sphere', target: { x: at, y: y + 8, z, nx: 0, ny: 1, nz: 0 }, radius: 3, strength: 1, inverse: false, kind: Kind.stone });
  const [east, west] = [x + 20, x - 20];
  const stone = (at: number) => [-1, 0, 1, 2].some((dy) => blocks.get(at, y + 8 + dy, z) === Kind.stone);
  brushes.apply(ball(east));
  brushes.lift();
  for (let n = 0; n < 60 && blocks.working; n++) await shot.run(1);
  expect(stone(east)).toBe(true);

  full(true);
  brushes.apply(ball(west));
  brushes.lift();
  await shot.run(4);
  expect(blocks.working).toBe(true);
  expect(brushes.undo()).toBe(true);
  await shot.run(4);
  full(false);
  await shot.run(12);
  // The waiting stroke never went in, nor into the history; the one before it stands
  expect([stone(east), stone(west), blocks.working]).toEqual([true, false, false]);
  expect([brushes.undoable, brushes.redoable]).toEqual([true, false]);
});

it('drops a refused edit whole', async () => {
  const { shot, loam, blocks, x, y, z } = await plain();
  const { water } = loam.terrain;
  const reserve = water.reserveEdit;
  water.reserveEdit = async () => ({ kind: 'refused', reason: 'window-spaces' });
  const revision = blocks.bricks.revision;
  loam.put(x, y, z, Kind.stone);
  loam.blast([x + 0.5, y, z + 12.5], 4);
  await shot.run(4);
  water.reserveEdit = reserve;
  await shot.run(4);
  expect([blocks.bricks.revision, blocks.get(x, y, z), blocks.working]).toEqual([revision, Kind.air, false]);
});

it('lets the world change the land only by edits the water admits: the ash and basalt lava leaves', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { loam } = shot;
  const { water } = loam.terrain;
  const reserve = water.reserveEdit;
  let committed = 0;
  water.reserveEdit = async (draft) => {
    const answer = await reserve(draft);
    if (answer.kind !== 'granted') return answer;
    return { ...answer, commit: () => (committed++, answer.commit()) };
  };
  const { bricks } = loam.blocks;
  const reader = bricks.reader();
  const causes = new Set<string>();
  const start = bricks.revision;
  loam.fluid.pour(Math.floor(loam.player.position[0]) + 4, Math.floor(loam.player.position[2]) + 18, { lava: 5, reach: 1, seconds: 1 });
  for (let n = 0; n < 20 && !causes.has('reaction'); n++) {
    await shot.run(150, 1 / 30);
    reader.take((deltas) => void causes.add(deltas[0]!.cause));
  }
  expect(causes).toContain('reaction');
  expect(bricks.revision - start).toBe(committed);
});
