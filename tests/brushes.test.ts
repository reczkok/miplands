import { expect, it } from 'vitest';
import * as blocksOf from '../src/blocks.ts';
import { BRUSHES, columnsOf, historyOf, type Land, type Stroke, type Tick } from '../src/brushes.ts';
import { Kind } from '../src/cells.ts';

it('raises a column a cell only as its fractional top crosses the cell’s middle', () => {
  let met = 0;
  const columns = columnsOf(() => (met++, { height: 10, cells: 10, top: Kind.grass, body: Kind.soil }));
  const stroke: Stroke = { land: { clear: () => false } as unknown as Land, columns, before: new Map(), after: undefined, ticks: 0 };
  const raise = BRUSHES.find((brush) => brush.name === 'raise')!;
  // A quarter of a cell a tick at the ring's centre
  const tick: Tick = { brush: 'raise', target: { x: 0, y: 9, z: 0, nx: 0, ny: 1, nz: 0 }, radius: 0.5, strength: 0.5, inverse: false, kind: Kind.stone };
  const marked = Array.from({ length: 4 }, () => {
    const cells: [number, number, number][] = [];
    for (const shape of raise.shapes(tick, stroke)) blocksOf.eachMarked(shape, (x, y, z) => cells.push([y, shape.kind, x + z]));
    return cells.sort((a, b) => a[0] - b[0]);
  });
  expect(marked).toEqual([[], [[9, Kind.soil, 0], [10, Kind.grass, 0]], [], []]);
  expect(columns.at(0, 0, 9)).toMatchObject({ height: 11, cells: 11 });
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
