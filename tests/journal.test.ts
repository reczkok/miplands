import { expect, it } from 'vitest';
import * as blastsOf from '../src/effects/blasts.ts';
import * as blocksOf from '../src/world/blocks.ts';
import * as bricksOf from '../src/world/bricks.ts';
import { CELLS, CLOSED, type Delta, SIDE } from '../src/world/bricks.ts';
import { Kind, STOREYS, VOLUME } from '../src/world/cells.ts';
import { mound } from './mound.ts';

/** The revision a reader was handed, which each of its deltas carries. */
function revisionOf(deltas: readonly Delta[]) {
  expect(new Set(deltas.map(({ revision }) => revision)).size).toBe(1);
  return deltas[0]!.revision;
}

/** Every rule and opening a store holds, by brick and tile. */
function contents(store: Pick<ReturnType<typeof bricksOf.create>, 'tiles' | 'ruleAt'>) {
  const held = new Map<string, string>();
  for (const [key, tile] of store.tiles) {
    const [bx, bz] = bricksOf.placeOf(key);
    if (tile.open && tile.open.some((height) => height !== CLOSED)) held.set(`${bx},${bz} open`, tile.open.join());
    tile.bricks.forEach((brick, by) => {
      if (!brick) return;
      const rules: number[] = [];
      for (let i = 0; i < CELLS; i++) rules.push(store.ruleAt(bx * SIDE + (i % SIDE), by * SIDE + (i >> 8), bz * SIDE + ((i >> 4) % SIDE)));
      held.set(`${bx},${by},${bz}`, rules.join());
    });
  }
  return held;
}

it('replays its journal onto an empty store as the same bricks, and hands two readers every revision once, whole', () => {
  let seed = 7;
  const random = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31;
  const blocks = blocksOf.create();
  blocks.adopt(new Uint8Array(VOLUME * VOLUME * STOREYS).fill(Kind.soil, 0, VOLUME * VOLUME * 40), 0, 0, 0);
  const [first, second] = [blocks.bricks.reader(), blocks.bricks.reader()];
  const seen: [number[], number[]] = [[], []];
  const deltas: Delta[] = [];
  const kept: blocksOf.Rewrite[] = [];
  const every = Uint16Array.from({ length: CELLS }, (_, cell) => cell);
  for (let n = 0; n < 120; n++) {
    const [x, y, z] = [Math.floor(random() * 120), 20 + Math.floor(random() * 30), Math.floor(random() * 120)];
    const pick = random();
    if (pick < 0.4) blocks.place([[x, y, z, [Kind.air, Kind.stone, Kind.lamp, Kind.wood][Math.floor(random() * 4)]!]]);
    else if (pick < 0.6)
      blocks.stamp(blastsOf.crater([x + 0.5, y, z + 0.5], 2 + random() * 6, n, random() < 0.5 ? blastsOf.HEAVY : undefined));
    else if (pick < 0.8) blocks.stamp([mound([x + 0.5, y, z + 0.5], 2 + random() * 4, Kind.sand)]);
    else if (pick < 0.9) {
      const [bx, by, bz] = [Math.floor(x / SIDE), Math.floor(y / SIDE), Math.floor(z / SIDE)];
      kept.push([
        bx,
        by,
        bz,
        every,
        every.map((cell) => blocks.bricks.ruleAt(bx * SIDE + (cell % SIDE), by * SIDE + (cell >> 8), bz * SIDE + ((cell >> 4) % SIDE))),
      ]);
    } else if (kept.length) {
      const back = kept[Math.floor(random() * kept.length)]!;
      blocks.rewrite(() => [back]);
    }
    // Readers take what waits at their own pace
    if (random() < 0.5) blocks.work(0.01);
    if (random() < 0.3) first.take((taken) => void seen[0].push(revisionOf(taken)));
    if (random() < 0.6) second.take((taken) => (deltas.push(...taken), void seen[1].push(revisionOf(taken))));
  }
  blocks.work();
  first.take((taken) => void seen[0].push(revisionOf(taken)));
  second.take((taken) => (deltas.push(...taken), void seen[1].push(revisionOf(taken))));
  const everyRevision = Array.from({ length: blocks.bricks.revision }, (_, n) => n + 1);
  expect(seen).toEqual([everyRevision, everyRevision]);
  expect(everyRevision.length).toBeGreaterThan(80);

  const replayed = bricksOf.create();
  for (const delta of deltas) {
    if (delta.opened) replayed.reopen(delta.bx, delta.bz, delta.opened.after);
    else replayed.assign(delta.bx, delta.by, delta.bz, delta.cells, delta.after, delta.cells.length);
  }
  expect(contents(replayed)).toEqual(contents(blocks.bricks));
});

it('publishes only the cells a change changes, with their rules before and after', () => {
  const blocks = blocksOf.create();
  const reader = blocks.bricks.reader();
  blocks.place([[3, 20, 5, Kind.lamp]], { source: { cause: 'place', edit: 4, stroke: 0 } });
  blocks.place([[3, 20, 5, Kind.lamp]]);
  blocks.place([[3, 20, 5, Kind.air]], { source: { cause: 'dig', edit: 5, stroke: 0 } });
  blocks.work();
  const taken: Delta[] = [];
  reader.take((revision) => void taken.push(...revision));
  const lamp = bricksOf.ruleOf(Kind.lamp, bricksOf.Mode.all);
  const air = bricksOf.ruleOf(Kind.air, bricksOf.Mode.all);
  expect(
    taken.map(({ revision, cause, edit, laid, cells, before, after }) => [
      revision,
      cause,
      edit,
      laid,
      [...cells],
      [...before],
      [...after],
    ]),
  ).toEqual([
    [1, 'place', 4, 'cell', [3 + SIDE * (5 + SIDE * 4)], [bricksOf.IDENTITY], [lamp]],
    [2, 'dig', 5, 'cell', [3 + SIDE * (5 + SIDE * 4)], [lamp], [air]],
  ]);
  expect(reader.pending).toBe(false);
});

it('puts a large stamp laid over several frames in whole, as one revision the readers never see half of', async () => {
  const granted = () => Promise.resolve({ kind: 'granted', pages: 0, commit() {}, cancel() {} } as const);
  const land = () => {
    const blocks = blocksOf.create(undefined, granted);
    blocks.adopt(new Uint8Array(VOLUME * VOLUME * STOREYS).fill(Kind.soil, 0, VOLUME * VOLUME * 40), 0, 0, 0);
    return blocks;
  };
  const blast = () => blastsOf.crater([60.5, 40, 60.5], 24, 3, blastsOf.HEAVY);
  const [blocks, whole] = [land(), land()];
  whole.stamp(blast());
  whole.work();
  await Promise.resolve();
  const [before, after] = [contents(blocks.bricks), contents(whole.bricks)];
  const volume = () => Array.from({ length: VOLUME }, (_, x) => blocks.get(x, 39, 60)).join();
  const volumeBefore = volume();
  const reader = blocks.bricks.reader();
  const taken: (readonly Delta[])[] = [];
  const revision = blocks.bricks.revision;
  blocks.stamp(blast());
  let frames = 0;
  while (blocks.working) {
    blocks.work(0.2);
    await Promise.resolve();
    frames++;
    // Every frame holds the bricks as they were or as the whole stamp leaves them; the volume follows them a brick a step
    const now = contents(blocks.bricks);
    expect(now).toEqual(taken.length > 0 || blocks.bricks.revision > revision ? after : before);
    reader.take((revision) => void taken.push(revision));
  }
  expect(frames).toBeGreaterThan(3);
  expect(volume()).not.toBe(volumeBefore);
  expect(volume()).toBe(Array.from({ length: VOLUME }, (_, x) => whole.get(x, 39, 60)).join());
  expect(taken.length).toBe(1);
  expect(new Set(taken[0]!.map(({ revision }) => revision))).toEqual(new Set([blocks.bricks.revision]));
});
