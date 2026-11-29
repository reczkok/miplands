import { expect, it } from 'vitest';
import * as blocksOf from '../src/blocks.ts';
import { BRUSHES, columnsOf, finish, historyOf, type Land, type Stroke, type Tick } from '../src/brushes.ts';
import { Kind } from '../src/cells.ts';
import { aimAlong } from '../src/player.ts';

it.each([
  ['up from a top', { x: 0, y: 9, z: 0, nx: 0, ny: 1, nz: 0 }, 1],
  ['out of a wall', { x: 9, y: 5, z: 0, nx: 1, ny: 0, nz: 0 }, 0],
] as const)('raises a column %s a cell only as its fractional top crosses the cell’s middle', (_, target, axis) => {
  let met = 0;
  const columns = columnsOf(() => (met++, { height: 10, cells: 10, top: Kind.grass, body: Kind.soil }));
  const stroke: Stroke = { land: { clear: () => false } as unknown as Land, columns, before: new Map(), after: undefined, ticks: 0 };
  const raise = BRUSHES.find((brush) => brush.name === 'raise')!;
  // A quarter of a cell a tick at the ring's centre
  const tick: Tick = { brush: 'raise', target, radius: 0.5, strength: 0.5, inverse: false, kind: Kind.stone };
  const marked = Array.from({ length: 4 }, () => {
    const cells: number[][] = [];
    for (const shape of finish(raise.shapes(tick, stroke))) blocksOf.eachMarked(shape, (...at) => cells.push([at[axis]!, shape.kind, at[2]]));
    return cells.sort((a, b) => a[0]! - b[0]!);
  });
  expect(marked).toEqual([[], [[9, Kind.soil, 0], [10, Kind.grass, 0]], [], []]);
  expect(met).toBe(1);
});

it('keeps the newest strokes, undoes them newest first and forgets redo on a new one', () => {
  const history = historyOf<number>(20);
  for (let n = 1; n <= 22; n++) history.push(n);
  const undone = Array.from({ length: 21 }, () => history.undo());
  expect(undone).toEqual([...Array.from({ length: 20 }, (_, n) => 22 - n), undefined]);
  expect([history.redo(), history.redo()]).toEqual([3, 4]);
  history.push(99);
  expect(history.redo()).toBeUndefined();
  expect([history.undo(), history.undo()]).toEqual([99, 4]);
});

it('keeps the player and brush priorities when a ray enters at a corner', () => {
  const hit = { x: 0, y: 0, z: 0, nx: 0, ny: 0, nz: 0, found: false };
  const world = { solid: (x: number, y: number, z: number) => x === 1 || y === 1 || z === 1 };
  aimAlong([0.5, 0.5, 0.5], [1, 1, 1], 1, world, hit);
  expect(hit).toEqual({ x: 1, y: 0, z: 0, nx: -1, ny: 0, nz: 0, found: true });
  aimAlong([0.5, 0.5, 0.5], [1, 1, 1], 1, world, hit, 'last');
  expect(hit).toEqual({ x: 0, y: 0, z: 1, nx: 0, ny: 0, nz: -1, found: true });
  aimAlong([1, 0.5, 0.5], [1, 0, 0], 1, world, hit);
  expect(hit).toEqual({ x: 1, y: 0, z: 0, nx: 0, ny: 0, nz: 0, found: true });
});
