import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import * as brushesOf from '../src/tools/brushes.ts';
import { Kind } from '../src/world/cells.ts';
import * as padOf from '../src/tools/level.ts';
import * as wheelOf from '../src/app/wheel.ts';
import { landOf, POOL, waterAt, worldBlocks } from './brushworld.ts';

/**
 * The acceptance route RESEARCH.md proposes for Level and Grade, on the brushes' test world: each
 * step through the brush as the page drives it, aimed from an eye, with what the HUD says checked
 * against the land the stamp leaves. Fill's open basin and the real shore are in route.shot.ts.
 */

/** Brush mode on the test world, with the pool's water, and what a stamp changes. */
function routeOf() {
  const { root } = recordingRoot();
  const blocks = worldBlocks();
  const land = { ...landOf(blocks), waterAt: (x: number, z: number) => waterAt(x, z) };
  const brushes = brushesOf.create(root, land);
  brushes.toggle();
  /** Aims from `eye` towards the middle of the cell `at`. */
  const look = (eye: readonly number[], at: readonly number[]) => {
    const along = at.map((value, n) => value + 0.5 - eye[n]!);
    brushes.show(eye, along, 640, 360);
  };
  const down = (x: number, z: number, y = 100) => look([x + 0.5, y, z + 0.5], [x, 0, z]);
  /** Applies the frame's ticks and lets the land take them, returning how many there were. */
  const laid = () => {
    const ticks = brushes.ticks(1 / 60, Kind.stone);
    for (const tick of ticks) brushes.apply(tick);
    blocks.work();
    return ticks.length;
  };
  /** The cells a stamp turned from open to solid and back, over a box: what the HUD's fill and cut should count. */
  const changes = (box: readonly [number, number, number, number, number, number], stamp: () => void) => {
    const [x0, y0, z0, x1, y1, z1] = box;
    const read = () => {
      const cells: number[] = [];
      for (let y = y0; y < y1; y++) for (let z = z0; z < z1; z++) for (let x = x0; x < x1; x++) cells.push(blocks.get(x, y, z));
      return cells;
    };
    const before = read();
    stamp();
    const after = read();
    let [cut, fill] = [0, 0];
    const columns = new Set<string>();
    before.forEach((was, n) => {
      const now = after[n]!;
      if ((was === Kind.air) === (now === Kind.air)) return;
      if (now === Kind.air) cut++;
      else fill++;
      const i = n % ((x1 - x0) * (z1 - z0));
      columns.add(`${x0 + (i % (x1 - x0))},${z0 + Math.floor(i / (x1 - x0))}`);
    });
    return { cut, fill, columns };
  };
  /** The columns a plan shows cut or filled. */
  const shown = (plan: { x0: number; z0: number; width: number; classes: Uint8Array }) => {
    const columns = new Set<string>();
    plan.classes.forEach((kind, n) => {
      if (kind === padOf.Class.cut || kind === padOf.Class.fill)
        columns.add(`${plan.x0 + (n % plan.width)},${plan.z0 + Math.floor(n / plan.width)}`);
    });
    return columns;
  };
  return { blocks, land, brushes, reads: brushesOf.padReadsOf(land), look, down, laid, changes, shown };
}

it('levels across a ledge and matches a second pad to the same sampled height, as the HUD counts', () => {
  const { blocks, brushes, reads, down, laid, changes, shown } = routeOf();
  brushes.choose('level');
  const z = 10;
  down(39, z);
  brushes.press(false);
  const level = blocks.groundNear(39, z, 80);
  // Across the terrace's edge at x 40, then on the far side of the hill at x 70
  for (const x of [44, 70]) {
    down(x, z);
    const pad = brushes.pad;
    expect(pad).toMatchObject({ is: 'ready', level });
    const plan = padOf.planOf(reads, x, z, blocks.groundNear(x, z, 80) - 1, brushes.radius, level);
    const done = changes([x - 4, 10, z - 4, x + 5, 60, z + 5], () => {
      brushes.press(false);
      expect(laid()).toBe(1);
      brushes.lift();
    });
    expect({ cut: done.cut, fill: done.fill }).toEqual({ cut: pad.cut, fill: pad.fill });
    expect(done.columns).toEqual(shown(plan));
    for (let dz = -4; dz <= 4; dz++) for (let dx = -4; dx <= 4; dx++) expect(blocks.groundNear(x + dx, z + dz, 80)).toBe(level);
  }
  // Round a grown tree: the fill builds round its trunk, which the count leaves out as the stamp does
  const foot = blocks.groundNear(20, 20, 80);
  const grove = padOf.planOf(reads, 20, 20, foot - 1, 5, foot + 3);
  let [cut, fill] = [0, 0];
  padOf.eachCell(grove, reads, (x, y, cz, kind) => {
    const open = blocks.get(x, y, cz) === Kind.air;
    if (open && kind !== Kind.air) fill++;
    if (!open && kind === Kind.air) cut++;
  });
  expect({ cut: grove.cut, fill: grove.fill }).toEqual({ cut, fill });
});

it('grades oblique routes whose treads join face to face, each a jump at most from the next', () => {
  const { blocks, brushes, down, laid, changes, shown, reads } = routeOf();
  brushes.choose('grade');
  // Up onto the terrace shallow, at 45°, and wide; then down a long gentle run
  const routes = [
    [[30, 10], [50, 25], 1],
    [[22, 100], [47, 125], 1],
    [[62, 30], [82, 52], 3],
    [[70, 70], [110, 105], 5],
  ] as const;
  for (const [[ax, az], [bx, bz], width] of routes) {
    brushes.setRadius(width);
    const a = [ax, blocks.groundNear(ax, az, 80), az] as const;
    const b = [bx, blocks.groundNear(bx, bz, 80), bz] as const;
    down(ax, az);
    brushes.press(false);
    down(bx, bz);
    brushes.press(false);
    const grade = brushes.grade;
    expect(grade).toMatchObject({ is: 'ready', rise: b[1] - a[1], steep: 0 });
    const plan = padOf.gradeOf(reads, a, b, width);
    const done = changes([plan.x0, 10, plan.z0, plan.x0 + plan.width, 70, plan.z0 + plan.depth], () => {
      brushes.press(false);
      expect(laid()).toBe(1);
    });
    expect({ cut: done.cut, fill: done.fill }, `${a} to ${b}`).toEqual({ cut: grade.cut, fill: grade.fill });
    expect(done.columns).toEqual(shown(plan));
    // Walk the committed strip from A's tread over face neighbours a jump apart at most: B's must be reached
    const inside = (x: number, z: number) => {
      const n = (z - plan.z0) * plan.width + x - plan.x0;
      return x >= plan.x0 && z >= plan.z0 && x < plan.x0 + plan.width && z < plan.z0 + plan.depth && plan.classes[n] !== padOf.Class.out;
    };
    const topOf = (x: number, z: number) => blocks.groundNear(x, z, 80);
    const seen = new Set([`${ax},${az}`]);
    const queue: (readonly [number, number])[] = [[ax, az]];
    for (const [x, z] of queue) {
      for (const [dx, dz] of [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
      ] as const) {
        const [nx, nz] = [x + dx, z + dz];
        if (!inside(nx, nz) || seen.has(`${nx},${nz}`) || Math.abs(topOf(nx, nz) - topOf(x, z)) > padOf.LEAP) continue;
        seen.add(`${nx},${nz}`);
        queue.push([nx, nz]);
      }
    }
    expect(seen.has(`${bx},${bz}`), `${a} to ${b} walks`).toBe(true);
    expect([topOf(ax, az), topOf(bx, bz)]).toEqual([a[1], b[1]]);
  }
  // A route steeper than a jump a step says how many risers it leaves before it grades
  brushes.setRadius(1);
  // Off the terrace's foot at x 38 to its top at x 41: ten up over three
  down(38, 70);
  brushes.press(false);
  down(41, 70);
  expect(brushes.grade).toMatchObject({ is: 'end', rise: 10, run: 3 });
  expect(brushes.grade.steep).toBeGreaterThan(0);
});

it('levels the bed from the shore and from under the water, resized, as the pad shows it', () => {
  const { blocks, brushes, look, laid, changes, reads } = routeOf();
  brushes.choose('level');
  const z = 66;
  const bed = (x: number) => blocks.groundNear(x, z, 80);
  const surface = (x: number) => bed(x) + POOL.depth;
  // From the shore west of the pool, a little over the water, aimed down at the bed past its edge
  const shore = [POOL.x0 - 2.5, surface(POOL.x0) + 6, z + 0.5];
  look(shore, [POOL.x0 + 3, bed(POOL.x0 + 3) - 1, z]);
  expect(brushes.target).toMatchObject({ found: true, x: POOL.x0 + 3, y: bed(POOL.x0 + 3) - 1, ny: 1 });
  brushes.press(false);
  const level = bed(POOL.x0 + 3);
  brushes.turn(-1, 'radius');
  expect(brushes.radius).toBe(7);
  look(shore, [POOL.x0 + 4, bed(POOL.x0 + 4) - 1, z]);
  const pad = brushes.pad;
  expect(pad).toMatchObject({ is: 'ready', level, lake: true });
  const done = changes([POOL.x0, 10, z - 3, POOL.x0 + 8, 60, z + 4], () => {
    brushes.press(false);
    expect(laid()).toBe(1);
    brushes.lift();
  });
  expect({ cut: done.cut, fill: done.fill }).toEqual({ cut: pad.cut, fill: pad.fill });
  for (let dx = -3; dx <= 3; dx++) expect(bed(POOL.x0 + 4 + dx)).toBe(level);
  // From under the water at the pool's east end, sampling the bed again and levelling to it
  const under = [POOL.x1 - 2.5, bed(POOL.x1 - 3) + 1.8, z - 0.5];
  look(under, [POOL.x1 - 3, bed(POOL.x1 - 3) - 1, z]);
  expect(brushes.target).toMatchObject({ found: true, x: POOL.x1 - 3, ny: 1 });
  brushes.press(true);
  const deeper = bed(POOL.x1 - 3);
  expect(brushes.pad).toMatchObject({ is: 'ready', level: deeper, lake: true });
  const plan = padOf.planOf(reads, POOL.x1 - 3, z, deeper - 1, 7, deeper);
  const again = changes([POOL.x1 - 6, 10, z - 3, POOL.x1 + 1, 60, z + 4], () => {
    brushes.press(false);
    expect(laid()).toBe(1);
  });
  expect({ cut: again.cut, fill: again.fill }).toEqual({ cut: plan.cut, fill: plan.fill });
});

it('levels the floor under a deck and leaves the deck, and asks for ground at its underside', () => {
  const { blocks, brushes, look, down, laid } = routeOf();
  brushes.choose('level');
  const deck = () =>
    Array.from({ length: 9 * 9 * 2 }, (_, n) => blocks.get(96 + (n % 9), 60 + Math.floor(n / 81), 26 + (Math.floor(n / 9) % 9)));
  const before = deck();
  // Looking up at the deck's underside from its floor: no level to take
  look([100.5, 40, 30.5], [100, 60, 30]);
  expect(brushes.pad).toMatchObject({ is: 'blocked', reason: 'Aim at ground' });
  expect(brushes.press(false)).toBe('Aim at ground');
  expect(laid()).toBe(0);
  // From between the floor and the deck, down at the floor: the pad shows on the floor
  down(100, 30, 50);
  expect(brushes.target).toMatchObject({ x: 100, z: 30, ny: 1 });
  expect(brushes.target.y).toBeLessThan(40);
  brushes.press(false);
  const floor = blocks.groundNear(100, 30, 40);
  down(101, 31, 50);
  expect(brushes.pad).toMatchObject({ is: 'ready', level: floor });
  brushes.press(false);
  expect(laid()).toBe(1);
  brushes.lift();
  expect(deck()).toEqual(before);
  for (let dz = -4; dz <= 4; dz++) for (let dx = -4; dx <= 4; dx++) expect(blocks.groundNear(101 + dx, 31 + dz, 40)).toBe(floor);
  // From over the deck, on the deck: already level there
  down(100, 30);
  brushes.press(true);
  expect(brushes.pad).toMatchObject({ is: 'blocked', level: 62, reason: 'Already level' });
});

it('says why at the volume’s edge before a pad or a grade can fire', () => {
  const { blocks, brushes, down, laid } = routeOf();
  brushes.choose('level');
  down(118, 60);
  brushes.press(false);
  // A pad whose footprint reaches past the volume
  down(125, 60);
  expect(brushes.pad).toMatchObject({ is: 'blocked', reason: 'Move closer' });
  expect(brushes.press(false)).toBe('Move closer');
  expect(laid()).toBe(0);
  brushes.lift();
  // A grade whose end lies past it
  brushes.choose('grade');
  down(110, 60);
  brushes.press(false);
  down(130, 60);
  expect(brushes.grade).toMatchObject({ is: 'end', reason: 'Move closer' });
  expect(brushes.press(false)).toBe('Move closer');
  expect(brushes.grade.end).toBeUndefined();
  expect(laid()).toBe(0);
  expect(blocks.groundNear(115, 60, 80)).toBe(blocks.groundNear(115, 60, 80));
});

it('sizes Level and Grade a stop at a time by wheel, trackpad and keys alike', () => {
  for (const brush of ['level', 'grade', 'sphere'] as const) {
    const { brushes } = routeOf();
    brushes.choose(brush);
    const sizes = brushes.sizes;
    const start = brushes.radius;
    /** The radii a stream of wheel events leaves the brush at, as index.ts turns it. */
    const wheeled = (events: readonly (readonly [time: number, delta: number, notches?: number])[]) => {
      brushes.setRadius(start);
      const sizing = wheelOf.sizing();
      const seen: number[] = [];
      for (const [time, delta, notches = 0] of events) {
        const step = sizing.scroll(delta, notches, time);
        if (!step) continue;
        brushes.turn(-step, 'radius');
        seen.push(brushes.radius);
      }
      return seen;
    };
    /** The radii `,` or `.`, and touch's − or +, which send the same codes, step through. */
    const keyed = (way: number, count: number) => {
      brushes.setRadius(start);
      return Array.from({ length: count }, () => (brushes.turn(way, 'radius'), brushes.radius));
    };
    const up = keyed(1, 4);
    const at = sizes.indexOf(start);
    expect(up, brush).toEqual(sizes.slice(at + 1, at + 5));
    // A detented wheel: a stop a notch, up
    expect(wheeled([0, 30, 60, 90].map((time) => [time, -100, -1] as const))).toEqual(up);
    // A slow trackpad drag up: 180 px over a second, four stops
    expect(wheeled(Array.from({ length: 60 }, (_, n) => [n * 16, -3] as const))).toEqual(up);
    // A fling down stops four stops down however far its momentum runs
    const fling = wheeled(Array.from({ length: 90 }, (_, n) => [n * 16, 80 * 0.96 ** n] as const));
    expect(fling.at(-1)).toBe(keyed(-1, 4).at(-1));
    // A reversal turns back a stop as soon as it moves a quarter step
    const turned = wheeled([
      ...Array.from({ length: 30 }, (_, n) => [n * 16, -4] as const),
      ...Array.from({ length: 10 }, (_, n) => [(30 + n) * 16, 4] as const),
    ]);
    expect(turned).toEqual([...up.slice(0, 3), up[1]]);
  }
});
