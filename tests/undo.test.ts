import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import * as blastsOf from '../src/effects/blasts.ts';
import type { Blocks } from '../src/world/blocks.ts';
import * as brushesOf from '../src/tools/brushes.ts';
import { CELLS, placeOf, SIDE, type Source } from '../src/world/bricks.ts';
import { Kind } from '../src/world/cells.ts';
import { faceNear, landOf, worldBlocks } from './brushworld.ts';
import { mound } from './mound.ts';

const CHARGE: Source = { cause: 'charge', edit: 1, stroke: 0 };
const HEAP: Source = { cause: 'place', edit: 2, stroke: 0 };
const DIG: Source = { cause: 'dig', edit: 3, stroke: 0 };

/** Every rule and opening the blocks' bricks hold, by brick and tile, an empty brick left out. */
function contents(blocks: Blocks) {
  const held = new Map<string, string>();
  for (const [key, tile] of blocks.bricks.tiles) {
    const [bx, bz] = placeOf(key);
    if (tile.open) held.set(`${bx},${bz} open`, tile.open.join());
    tile.bricks.forEach((_, by) => {
      const rules = Array.from({ length: CELLS }, (_, i) =>
        blocks.bricks.ruleAt(bx * SIDE + (i % SIDE), by * SIDE + (i >> 8), bz * SIDE + ((i >> 4) % SIDE)),
      );
      held.set(`${bx},${by},${bz}`, rules.join());
    });
  }
  return held;
}

/**
 * Brushes over the brushes' world, with a stroke's ticks laid by `stroke`, between which `between`
 * lays the edits of others; and the same world with only those edits, which undo must leave.
 */
function scene() {
  const { root } = recordingRoot();
  const blocks = worldBlocks();
  const brushes = brushesOf.create(root, landOf(blocks));
  // A top well inside its brick, so a stroke over it and the ground under it share bricks
  const target = Array.from({ length: 40 }, (_, n) => faceNear(landOf(blocks), 2, 50 + n, 30)).find(
    ({ y }) => y % SIDE > 3 && y % SIDE < 12,
  )!;
  // Level fills a pad two cells over the target's top
  const tick = (brush: string, inverse: boolean): brushesOf.Tick => ({
    brush,
    target,
    radius: 5,
    strength: 1,
    inverse,
    kind: Kind.stone,
    ...(brush === 'level' ? { level: target.y + 3 } : {}),
  });
  const apply = (each: brushesOf.Tick) => {
    brushes.apply(each);
    blocks.work();
  };
  return { root, blocks, brushes, target, tick, apply, without: worldBlocks() };
}

it('leaves a dig in a brick a stroke wrote when the stroke is undone, and the cells it never wrote as they are', () => {
  const { root, blocks, brushes, target, tick, apply, without } = scene();
  apply(tick('level', false));
  brushes.lift();
  // Ground the pad lay over, in the brick it wrote
  const [x, z] = [target.x, target.z];
  const y = target.y - 1;
  for (const dug of [blocks, without]) dug.place([[x, y, z, Kind.air]], { source: DIG });
  blocks.work();
  without.work();
  expect(contents(blocks)).not.toEqual(contents(without));
  expect(brushes.undo()).toBe(true);
  blocks.work();
  expect(contents(blocks)).toEqual(contents(without));
  root.destroy();
});

it('lands a heap laid over a carve on the land the carve’s undo puts back', () => {
  const { root, blocks, brushes, target, tick, apply, without } = scene();
  apply(tick('sphere', true));
  brushes.lift();
  const heap = mound([target.x + 0.5, target.y + 0.5, target.z + 0.5], 4, Kind.sand);
  for (const heaped of [blocks, without]) heaped.stamp([heap], undefined, { source: HEAP });
  blocks.work();
  without.work();
  expect(contents(blocks)).not.toEqual(contents(without));
  brushes.undo();
  blocks.work();
  expect(contents(blocks)).toEqual(contents(without));
  root.destroy();
});

it('lands a heap the cells a pad wrote took in on the land the pad’s undo puts back', () => {
  const { root, blocks, brushes, target, tick, apply, without } = scene();
  apply(tick('level', false));
  brushes.lift();
  // A heap filling only the air, over the pad: the filled cells it covers take in its sand and stay as they are
  const heap = mound([target.x + 0.5, target.y + 0.5, target.z + 0.5], 7, Kind.sand);
  for (const heaped of [blocks, without]) heaped.stamp([heap], undefined, { source: HEAP });
  blocks.work();
  without.work();
  brushes.undo();
  blocks.work();
  expect(contents(blocks)).toEqual(contents(without));
  root.destroy();
});

it('keeps a charge laid between two ticks of a stroke through its undo, and redo leaves the land as before the undo', () => {
  const { root, blocks, brushes, target, tick, apply, without } = scene();
  apply(tick('sphere', false));
  for (const charged of [blocks, without])
    charged.stamp(blastsOf.crater([target.x + 2.5, target.y + 1, target.z + 0.5], 4, 9), undefined, { source: CHARGE });
  blocks.work();
  without.work();
  apply(tick('sphere', false));
  brushes.lift();
  const done = contents(blocks);
  expect(done).not.toEqual(contents(without));
  brushes.undo();
  blocks.work();
  expect(contents(blocks)).toEqual(contents(without));
  brushes.redo();
  blocks.work();
  expect(contents(blocks)).toEqual(done);
  root.destroy();
});
