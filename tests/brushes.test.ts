import type { Frame } from '@typegpu/kit';
import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import * as blocksOf from '../src/blocks.ts';
import * as brushesOf from '../src/brushes.ts';
import { BRUSHES, columnsOf, cross, finish, frameOf, historyOf, type Land, planeOf, type Edit, sunk, type Tick } from '../src/brushes.ts';
import { BEDROCK, CEILING, Kind } from '../src/cells.ts';
import { aimAlong } from '../src/player.ts';
import { ACROSS, columnCell, LEAVE, sphere, UNIT } from '../src/rules.ts';
import { faceNear, landOf, worldBlocks } from './brushworld.ts';

it.each([
  ['up from a top', { x: 0, y: 9, z: 0, nx: 0, ny: 1, nz: 0 }, 1],
  ['out of a wall', { x: 9, y: 5, z: 0, nx: 1, ny: 0, nz: 0 }, 0],
] as const)('raises a column %s a cell only as its fractional top crosses the cell’s middle', (_, target, axis) => {
  let met = 0;
  const columns = columnsOf(() => (met++, { cells: 10, top: Kind.grass, body: Kind.soil }));
  const stroke: Edit = { land: { player: () => [0, 0, 0, 0, 0, 0] } as unknown as Land, columns, ticks: 1 };
  const raise = BRUSHES.find((brush) => brush.name === 'raise')!;
  // A quarter of a cell a tick at the ring's centre, past a stroke's first tick
  const tick: Tick = { brush: 'raise', target, radius: 0.5, strength: 0.5, inverse: false, kind: Kind.stone };
  const marked = Array.from({ length: 4 }, () => {
    const cells: number[][] = [];
    for (const shape of finish(raise.shapes(tick, stroke))) blocksOf.eachMarked(shape, (...at) => cells.push([at[axis]!, shape.kind, at[2]]));
    return cells.sort((a, b) => a[0]! - b[0]!);
  });
  expect(marked).toEqual([[], [[9, Kind.soil, 0], [10, Kind.grass, 0]], [], []]);
  expect(met).toBe(1);
});

it('lifts a column a whole cell on a stroke’s first tick, however weak, so a tap shows', () => {
  const columns = columnsOf(() => ({ cells: 10, top: Kind.grass, body: Kind.soil }));
  const stroke: Edit = { land: { player: () => [0, 0, 0, 0, 0, 0] } as unknown as Land, columns, ticks: 0 };
  const raise = BRUSHES.find((brush) => brush.name === 'raise')!;
  const tick: Tick = { brush: 'raise', target: { x: 0, y: 9, z: 0, nx: 0, ny: 1, nz: 0 }, radius: 0.5, strength: 0.1, inverse: false, kind: Kind.stone };
  const cells: number[] = [];
  for (const shape of finish(raise.shapes(tick, stroke))) blocksOf.eachMarked(shape, (_x, y) => cells.push(y));
  expect(cells.sort((a, b) => a - b)).toEqual([9, 10]);
});

it.each([
  ['smooth', 0.25, (height: number, mean: number, share: number) => height + (mean - height) * Math.min(1, (6 * 0.25 * share) / 20)],
  ['raise', 0.1, (height: number, _mean: number, share: number) => height + ((0.1 * 16) / 20) * share],
] as const)('%s moves the land as far as its exact rule, however little a tick moves a column', (brush, strength, exactly) => {
  const land = (u: number, v: number) => 20 + Math.round(3 * Math.sin(u / 3) * Math.cos(v / 4));
  const columns = columnsOf((u, v) => ({ cells: land(u, v), top: Kind.grass, body: Kind.soil }));
  const stroke: Edit = { land: { player: () => [0, 0, 0, 0, 0, 0] } as unknown as Land, columns, ticks: 1 };
  const shaping = BRUSHES.find((each) => each.name === brush)!;
  const [radius, near] = [16, 4];
  const tick: Tick = { brush, target: { x: 0, y: land(0, 0) - 1, z: 0, nx: 0, ny: 1, nz: 0 }, radius, strength, inverse: false, kind: Kind.stone };
  // The rule in exact arithmetic, smooth's means over the square about each column
  const reach = radius + near;
  const exact = new Map<string, number>();
  for (let v = -reach; v <= reach; v++) for (let u = -reach; u <= reach; u++) exact.set(`${u},${v}`, land(u, v));
  // Ten seconds held
  for (let n = 0; n < 200; n++) {
    finish(shaping.shapes(tick, stroke));
    stroke.ticks++;
    const next = new Map(exact);
    for (let v = -radius; v <= radius; v++) {
      for (let u = -radius; u <= radius; u++) {
        const share = Math.max(0, 1 - (u * u + v * v) / radius ** 2) ** 2;
        let sum = 0;
        for (let j = -near; j <= near; j++) for (let i = -near; i <= near; i++) sum += exact.get(`${u + i},${v + j}`)!;
        next.set(`${u},${v}`, exactly(exact.get(`${u},${v}`)!, sum / (2 * near + 1) ** 2, share));
      }
    }
    for (const [key, height] of next) exact.set(key, height);
  }
  // How far the fixed point moved the ring's tops, against how far the exact rule did, in parts
  let [moved, wanted, off] = [0, 0, 0];
  for (let v = -radius; v <= radius; v++) {
    for (let u = -radius; u <= radius; u++) {
      // A column the ring's rim never reached stands where it was
      const [height, want] = [columns.peek(u, v)?.height ?? land(u, v) * UNIT, exact.get(`${u},${v}`)! * UNIT];
      moved += Math.abs(height - land(u, v) * UNIT);
      wanted += Math.abs(want - land(u, v) * UNIT);
      off = Math.max(off, Math.abs(height - want));
    }
  }
  // Rounded down each tick, smooth went a third of the way and raise three quarters; dithered, each
  // column wanders from the exact top only by its ticks' roundings, under a part each
  expect(moved / wanted).toBeCloseTo(1, 2);
  expect(off).toBeLessThan(UNIT / 2);
});

it('leaves the bedrock to the rules, as the stamps do', () => {
  for (const inverse of [0, 1]) expect([BEDROCK - 1, BEDROCK].map((y) => sphere(0, 0, 0, y, 4, inverse, Kind.stone, 0))).toEqual([LEAVE, inverse ? Kind.air : Kind.stone]);
  expect([BEDROCK - 1, BEDROCK].map((y) => columnCell(y, y, 0, 4, Kind.grass, Kind.soil, 0))).toEqual([LEAVE, Kind.soil]);
});

it.each([
  ['up, between the bedrock and the ceiling', { x: 0, y: 23, z: 0, nx: 0, ny: 1, nz: 0 }, [0, 0], () => [BEDROCK, CEILING]],
  ['out of a wall, within the land’s height of where it met each column', { x: 23, y: 100, z: 0, nx: 1, ny: 0, nz: 0 }, [100, 0], (met: number) => [met - ACROSS, met + ACROSS]],
] as const)('keeps a held roughen over a peak %s, where its ticks settle', (_, target, [u0, v0], end) => {
  const columns = columnsOf((u, v) => {
    const height = Math.round(20 + Math.max(0, 4 - Math.hypot(u - u0, v - v0)));
    return { height, cells: height, top: Kind.grass, body: Kind.soil };
  });
  const stroke: Edit = { land: { player: () => [0, 0, 0, 0, 0, 0] } as unknown as Land, columns, ticks: 1 };
  const smooth = BRUSHES.find((brush) => brush.name === 'smooth')!;
  const tick: Tick = { brush: 'smooth', target, radius: 6, strength: 1, inverse: true, kind: Kind.stone };
  // Five minutes held: the peak runs away from its foot until every column stands at an end of its span, the ring's rim last
  const changed = Array.from({ length: 6000 }, () => {
    let cells = 0;
    for (const shape of finish(smooth.shapes(tick, stroke))) blocksOf.eachMarked(shape, () => cells++);
    stroke.ticks++;
    return cells;
  });
  const [centre, beside] = [columns.peek(u0, v0, frameOf(target))!, columns.peek(u0 + 3, v0, frameOf(target))!];
  for (const column of [centre, beside]) expect(end(column.met).map((cells) => cells * UNIT)).toContain(column.height);
  expect(changed.slice(-100).every((cells) => cells === 0)).toBe(true);
});

it('keeps a stroke on the plane it started on, and sinks a held sphere into it as far as its radius', () => {
  // A wall facing +x at x = 9: a view from further off crosses its face, not the land carved behind it
  const plane = planeOf({ x: 9, y: 5, z: 0, nx: 1, ny: 0, nz: 0 });
  const out = { x: 0, y: 0, z: 0, nx: 0, ny: 0, nz: 0 };
  expect(cross(plane, [30, 5.5, 0.5], [-1, 0.25, 0.5], 320, out)).toBe(true);
  expect(out).toEqual({ x: 9, y: 10, z: 10, nx: 1, ny: 0, nz: 0 });
  expect(cross(plane, [30, 5.5, 0.5], [1, 0, 0], 320, out)).toBe(false);
  // Carving at one spot: a ball at the face, then a cell deeper each two ticks, then nothing past the radius
  const spots = new Map<string, number>();
  const tick: Tick = { brush: 'sphere', target: { x: 9, y: 5, z: 0, nx: 1, ny: 0, nz: 0 }, radius: 3, strength: 1, inverse: true, kind: Kind.stone };
  const xs = Array.from({ length: 10 }, () => sunk(spots, plane, tick, 0.5)?.target.x);
  expect(xs).toEqual([9, undefined, 8, undefined, 7, undefined, 6, undefined, undefined, undefined]);
  // A spot a few cells along starts at the face again; adding rises off it
  expect(sunk(spots, plane, { ...tick, target: { ...tick.target, z: 4 } }, 0.5)?.target.x).toBe(9);
  const adds = new Map<string, number>();
  expect(Array.from({ length: 3 }, () => sunk(adds, plane, { ...tick, inverse: false }, 0.5)?.target.x)).toEqual([9, undefined, 10]);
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

/** A room on the deck: a wall two cells high about five columns by five. */
function room(blocks: blocksOf.Blocks) {
  const cells: blocksOf.Cell[] = [];
  for (let z = 24; z <= 30; z++) for (let x = 94; x <= 100; x++) if (x === 94 || x === 100 || z === 24 || z === 30) for (const y of [62, 63]) cells.push([x, y, z, Kind.stone]);
  blocks.place(cells);
  blocks.work();
}

it('lets a basin’s answer go when a dig opens the basin, so the fill there finds the land past it', () => {
  const { root } = recordingRoot();
  const blocks = worldBlocks();
  room(blocks);
  const brushes = brushesOf.create(root, landOf(blocks));
  brushes.toggle();
  brushes.choose('fill');
  const frame = { dt: 1 / 60 } as Frame;
  const aimed = () => {
    brushes.show([96.5, 63.5, 27.5], [-1, 0, 0], 64, 36);
    do brushes.record(frame);
    while (brushes.laying);
    return brushes.describe();
  };
  expect(aimed()).toMatch(/25 columns/);
  // A gap dug through the far wall, which the search read, opens the room onto the deck, past the columns a fill takes
  blocks.place([[100, 62, 27, Kind.air], [100, 63, 27, Kind.air]], { source: { cause: 'dig', edit: 1, stroke: 0 } });
  blocks.work();
  expect(aimed()).toMatch(/too big/);
  brushes.destroy();
  root.destroy();
});

it('fills a basin pressed while its search runs once it ends, and finds one past the budget too big', () => {
  const { root } = recordingRoot();
  const blocks = worldBlocks();
  room(blocks);
  let streams = 0;
  const land: Land = { ...landOf(blocks), stream: () => void streams++ };
  const brushes = brushesOf.create(root, land);
  brushes.toggle();
  brushes.choose('fill');
  const frame = { dt: 1 / 60 } as Frame;
  // Aimed at the room's wall from inside it, the press starts the search and fills only as it ends
  brushes.show([96.5, 63.5, 27.5], [-1, 0, 0], 64, 36);
  brushes.press(false);
  for (const tick of brushes.ticks(1 / 20, Kind.stone)) brushes.apply(tick);
  expect([brushes.laying, streams]).toEqual([true, 0]);
  for (let n = 0; n < 100 && brushes.laying; n++) brushes.settle(1 / 60);
  expect(streams).toBe(2);
  brushes.lift();
  // The low land beside the terrace, under its top, runs on past the columns a fill takes
  const wall = faceNear(land, 0, 59, 30);
  brushes.show([wall.x + 3.5, wall.y + 0.5, wall.z + 0.5], [-1, 0, 0], 64, 36);
  do brushes.record(frame);
  while (brushes.laying);
  expect(brushes.describe()).toMatch(/too big/);
  brushes.destroy();
  root.destroy();
});
