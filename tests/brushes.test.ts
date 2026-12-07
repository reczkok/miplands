import { frames } from '@typegpu/kit';
import { recordingRoot } from '@typegpu/kit/testing';
import { d } from 'typegpu';
import { expect, it } from 'vitest';
import * as brushesOf from '../src/tools/brushes.ts';
import { cross, historyOf, planeOf, sunk, type Tick } from '../src/tools/brushes.ts';
import { BEDROCK, Kind } from '../src/world/cells.ts';
import * as padOf from '../src/tools/level.ts';
import { aimAlong } from '../src/sim/player.ts';
import { LEAVE, sphere } from '../src/world/rules.ts';
import { landOf, PLAYER, worldBlocks } from './brushworld.ts';

it('leaves the bedrock to the rules, as the stamps do', () => {
  for (const inverse of [0, 1])
    expect([BEDROCK - 1, BEDROCK].map((y) => sphere(0, 0, 0, y, 4, inverse, Kind.stone, 0))).toEqual([
      LEAVE,
      inverse ? Kind.air : Kind.stone,
    ]);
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
  const tick: Tick = {
    brush: 'sphere',
    target: { x: 9, y: 5, z: 0, nx: 1, ny: 0, nz: 0 },
    radius: 3,
    strength: 1,
    inverse: true,
    kind: Kind.stone,
  };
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

it('keeps a fill request in flight while a sculpt ghost repaints the shared faces', async () => {
  const { root, log } = recordingRoot();
  const blocks = worldBlocks();
  const land = landOf(blocks);
  const corner = () => {
    'use gpu';
    return d.vec2i();
  };
  const tile = () => {
    'use gpu';
    return d.vec3i();
  };
  const space = () => {
    'use gpu';
    return d.vec3f();
  };
  const no = () => {
    'use gpu';
    return false;
  };
  const brushes = brushesOf.create(root, {
    ...land,
    ground: {
      ...land.ground,
      basin: {
        side: 32,
        tiles: 0,
        corner,
        window: corner,
        tile,
        near: space,
        far: space,
        cold: space,
        floor: () => {
          'use gpu';
          return d.i32(0);
        },
        missing: no,
        nearOutlet: no,
        farOutlet: no,
        origin: () => [0, 0],
        revision: () => '',
      },
    },
  });
  await brushes.initFill();
  brushes.toggle();
  brushes.choose('fill');
  brushes.show([64.5, 120, 64.5], [0, -1, 0], 64, 36);
  const tick: Tick = { brush: 'fill', target: brushes.target, radius: 6, strength: 1, inverse: false, kind: Kind.stone };
  expect(brushes.apply(tick)).toBe(true);
  brushes.choose('sphere');
  const loop = frames.create(root, (frame) => brushes.record(frame));
  try {
    function run(time: number) {
      const from = log.events.length;
      loop.run(time);
      return log.events.slice(from).filter((event) => event === 'dispatch').length;
    }
    const first = run(0);
    expect(brushes.plan).toBeDefined();
    expect(brushes.laying).toBe(true);
    expect(run(1 / 60)).toBeLessThan(first);
    expect(run(2 / 60)).toBe(run(3 / 60));
  } finally {
    loop.destroy();
    brushes.destroy();
    root.destroy();
  }
});

it('paints pads at the sampled height while Level is held, one at a time, one stroke for undo', () => {
  const { root } = recordingRoot();
  const blocks = worldBlocks();
  const brushes = brushesOf.create(root, landOf(blocks));
  brushes.toggle();
  brushes.choose('level');
  brushes.setRadius(3);
  const z = 10;
  const look = (x: number) => brushes.show([x + 0.5, 100, z + 0.5], [0, -1, 0], 640, 360);
  const tops = () => Array.from({ length: 12 }, (_, i) => blocks.groundNear(38 + i, z, 80));
  const before = tops();
  look(39);
  brushes.press(false);
  const level = blocks.groundNear(39, z, 80);
  // Held, a pad goes in where the footprint reaches fresh columns, and the next waits for it
  expect(brushes.press(false)).toBeUndefined();
  const laid = () => brushes.ticks(1 / 60, Kind.stone).map((tick) => brushes.apply(tick)).length;
  expect(laid()).toBe(1);
  look(41);
  expect(laid()).toBe(0);
  blocks.work();
  look(41);
  expect(laid()).toBe(1);
  blocks.work();
  look(41);
  expect(laid()).toBe(0);
  for (let x = 42; x <= 48; x++) {
    look(x);
    laid();
    blocks.work();
  }
  expect(tops()).toEqual(before.map(() => level));
  // The hold is one stroke
  brushes.lift();
  expect(brushes.undo()).toBe(true);
  blocks.work();
  expect(brushes.undoable).toBe(false);
});

it('grades a strip of whole steps between a start and an end, joined face to face, which undo takes back', () => {
  const { root } = recordingRoot();
  const blocks = worldBlocks();
  const reads = brushesOf.padReadsOf(landOf(blocks));
  const brushes = brushesOf.create(root, landOf(blocks));
  brushes.toggle();
  brushes.choose('grade');
  expect(brushes.radius).toBe(3);
  brushes.setRadius(1);
  const look = (x: number, z: number) => brushes.show([x + 0.5, 100, z + 0.5], [0, -1, 0], 640, 360);
  const endOf = (x: number, z: number) => [x, blocks.groundNear(x, z, 80), z] as const;
  // An oblique strip one wide up onto the terrace keeps both ends' heights and joins face to face
  const [a, b] = [endOf(30, 10), endOf(50, 25)];
  const plan = padOf.gradeOf(reads, a, b, 1);
  const at = (x: number, z: number) => (z - plan.z0) * plan.width + x - plan.x0;
  expect([plan.levels[at(a[0], a[2])], plan.levels[at(b[0], b[2])]]).toEqual([a[1], b[1]]);
  const seen = new Set([at(a[0], a[2])]);
  for (const n of seen) {
    for (const next of [n - 1, n + 1, n - plan.width, n + plan.width])
      if (plan.classes[next] !== undefined && plan.classes[next] !== padOf.Class.out && !seen.has(next)) seen.add(next);
  }
  expect(seen.has(at(b[0], b[2]))).toBe(true);
  // A click sets the start, a second the end, a third grades; the strip goes in as one stroke
  look(30, 10);
  expect(brushes.grade.is).toBe('start');
  expect(brushes.press(false)).toBeUndefined();
  look(30, 10);
  expect(brushes.grade).toMatchObject({ is: 'end', reason: 'Same column' });
  expect(brushes.press(false)).toBe('Same column');
  look(50, 25);
  expect(brushes.grade).toMatchObject({ is: 'end', rise: b[1] - a[1], run: 25 });
  brushes.press(false);
  expect(brushes.grade.is).toBe('ready');
  // Second steps back to the end, then to the start, and the end again
  brushes.press(true);
  expect(brushes.grade.is).toBe('end');
  brushes.press(false);
  brushes.press(false);
  const ticks = brushes.ticks(1 / 60, Kind.stone);
  expect(ticks).toMatchObject([{ brush: 'grade', radius: 1, ends: [...a, ...b] }]);
  for (const tick of ticks) brushes.apply(tick);
  blocks.work();
  expect(brushes.grade.is).toBe('start');
  for (let n = 0; n < plan.levels.length; n++) {
    const level = plan.levels[n]!;
    if (plan.classes[n] === padOf.Class.out) continue;
    expect(blocks.groundNear(plan.x0 + (n % plan.width), plan.z0 + Math.floor(n / plan.width), level - 1)).toBe(level);
  }
  expect(brushes.undo()).toBe(true);
  blocks.work();
  expect(brushes.undoable).toBe(false);
});

it('levels a pad across a ledge to the height a first click samples, a stroke undo takes back whole', () => {
  const { root } = recordingRoot();
  const blocks = worldBlocks();
  const land = landOf(blocks);
  const brushes = brushesOf.create(root, land);
  const reads = brushesOf.padReadsOf(land);
  brushes.toggle();
  brushes.choose('level');
  expect(brushes.radius).toBe(9);
  // Aimed straight down at the terrace's foot at x 39, then at its top across the edge at x 44
  const look = (x: number, z: number) => brushes.show([x + 0.5, 100, z + 0.5], [0, -1, 0], 640, 360);
  const z = 10;
  const tops = () => Array.from({ length: 9 }, (_, i) => blocks.groundNear(40 + i, z, 80));
  const before = tops();
  look(39, z);
  expect(brushes.pad.is).toBe('aiming');
  expect(brushes.press(false)).toBeUndefined();
  const level = blocks.groundNear(39, z, 80);
  expect(brushes.pad).toMatchObject({ is: 'ready', level });
  look(44, z);
  const { cut, fill } = brushes.pad;
  expect([cut > 0, fill]).toEqual([true, 0]);
  // The next click applies the plan shown, as the frame's tick
  brushes.press(false);
  const ticks = brushes.ticks(1 / 60, Kind.stone);
  expect(ticks).toMatchObject([{ brush: 'level', radius: 9, level }]);
  for (const tick of ticks) brushes.apply(tick);
  blocks.work();
  expect(tops()).toEqual(before.map(() => level));
  expect(blocks.get(44, level - 1, z)).toBe(Kind.grass);
  look(44, z);
  expect(brushes.pad).toMatchObject({ is: 'blocked', reason: 'Already level' });
  // Undo puts the bricks back as they were; the volume follows them from the GPU
  const rules = (of: typeof blocks) => Array.from({ length: 9 * 30 }, (_, n) => of.bricks.ruleAt(40 + (n % 9), 20 + Math.floor(n / 9), z));
  expect(brushes.undo()).toBe(true);
  blocks.work();
  expect(rules(blocks)).toEqual(rules(worldBlocks()));

  // At the deck's edge the columns under it keep their floors and the deck, the rest fill up to it
  const fresh = brushesOf.padReadsOf(landOf(worldBlocks()));
  const plan = padOf.planOf(fresh, 90, 30, blocks.groundNear(90, 30, 59) - 1, 9, 61);
  expect([...new Set(plan.classes.filter((_, n) => n % 9 >= 4))]).toEqual([padOf.Class.roofed]);
  expect([...new Set(plan.classes.filter((_, n) => n % 9 < 4))]).toEqual([padOf.Class.fill]);
  // Past the volume's edge it cannot know the columns
  expect(padOf.planOf(fresh, 126, 60, 40, 9, 40).blocked).toBe('Move closer');
  // Until the volume takes the bricks the undo put back, the plan waits
  expect(padOf.planOf(reads, 44, z, 40, 9, level).waiting).toBe(true);

  // A grown tree is no roof: the fill builds round its trunk and leaves it standing
  const ground = blocks.groundNear(20, 20, 80);
  const grove = padOf.planOf(fresh, 20, 20, ground - 1, 5, ground + 3);
  expect(grove.classes.includes(padOf.Class.roofed)).toBe(false);
  const marked = new Map<string, number>();
  padOf.eachCell(grove, fresh, (x, y, cz, kind) => marked.set(`${x},${y},${cz}`, kind));
  expect([0, 1, 2].map((dy) => marked.has(`20,${ground + dy},20`))).toEqual([false, false, false]);
  expect(marked.get(`21,${ground + 2},20`)).toBe(Kind.grass);
  // Where the player holds every column that would change, the plan says so
  const [px, py, pz] = PLAYER;
  expect(padOf.planOf(fresh, px, pz, py - 1, 1, py + 1).blocked).toBe('Stand clear');
  // A width between Level's stops lands on the nearer one, and stays across a switch
  brushes.setRadius(6);
  expect(brushes.radius).toBe(5);
  brushes.choose('sphere');
  brushes.choose('level');
  expect(brushes.radius).toBe(5);
});
