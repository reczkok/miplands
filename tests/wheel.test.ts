import { expect, it } from 'vitest';
import { Kind } from '../src/world/cells.ts';
import { KINDS } from '../src/app/cubes.ts';
import * as playerOf from '../src/sim/player.ts';
import * as wheelOf from '../src/app/wheel.ts';

/** Feeds `frames` of wheel input, a list of deltaY each, from a mouse with `wheelDeltaY` -1.2 × deltaY, and walks the hotbar from soil as the game does. */
function turned(frames: readonly (readonly number[])[], mouse = false) {
  const turns = wheelOf.create();
  let kind: (typeof KINDS)[number] = Kind.soil;
  const picked: number[] = [];
  for (const events of frames) {
    for (const deltaY of events) {
      const step = turns.scroll(deltaY, mouse ? wheelOf.notchesOf(deltaY, -1.2 * deltaY, 0) : wheelOf.notchesOf(deltaY, -3 * deltaY, 0));
      if (step) picked.push((kind = wheelOf.along(KINDS, kind, step)));
    }
    turns.tick();
  }
  return picked;
}

it('steps the hotbar a slot a notch, round from either end', () => {
  // A notch down, a quiet frame, another; then up past the first slot to the last
  expect(turned([[100], [], [100], [], [-100], [], [-100], [], [-100]])).toEqual([
    Kind.stone,
    Kind.sand,
    Kind.stone,
    Kind.soil,
    Kind.drain,
  ]);
});

it('steps a trackpad fling a few slots, not round the hotbar', () => {
  // A second of a fling, frame after frame, then a quiet frame and a turn back, which steps at once
  const fling = Array.from({ length: 60 }, () => [40]);
  expect(turned([...fling, [], [-30]])).toEqual([Kind.stone, Kind.sand, Kind.grass, Kind.lamp, Kind.grass]);
});

it('steps a mouse a slot a notch however fast the frames come, a trackpad as before', () => {
  // A notch in every frame, as a quick roll at a low frame rate; two in one frame step twice
  expect(turned([[100], [100], [100], [200]], true)).toEqual([Kind.stone, Kind.sand, Kind.grass, Kind.wood]);
  expect(turned([[100], [100], [100], [200]])).toEqual([Kind.stone]);
  expect([
    wheelOf.notchesOf(4.5, -13, 0),
    wheelOf.notchesOf(40, -120, 0),
    wheelOf.notchesOf(100, -120, 0),
    wheelOf.notchesOf(-3, 0, 1),
  ]).toEqual([0, 0, 1, -1]);
});

/**
 * A brush's radius after a stream of wheel events from 6, as the game steps it: each event
 * `[ms, deltaY, wheelDeltaY]`, a trackpad's wheelDeltaY -3 × deltaY where left out.
 */
function sized(events: readonly (readonly [ms: number, deltaY: number, wheelDeltaY?: number])[]) {
  const sizes = wheelOf.sizing();
  const stops = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48];
  let at = stops.indexOf(6);
  const seen: number[] = [];
  for (const [ms, deltaY, wheelDeltaY = -3 * deltaY] of events) {
    const step = sizes.scroll(deltaY, wheelOf.notchesOf(deltaY, wheelDeltaY, 0), ms);
    // Up grows the brush, down shrinks it, held at the ends
    if (step) seen.push(stops[(at = Math.min(stops.length - 1, Math.max(0, at - step)))]!);
  }
  return seen;
}

/** Events every `every` ms from `start`, with the deltas `deltas` gives by index. */
const stream = (count: number, every: number, delta: (n: number) => number, start = 0) =>
  Array.from({ length: count }, (_, n) => [start + n * every, delta(n)] as const);

it('sizes a brush a stop a mouse notch, at once, however fast they roll', () => {
  // Chrome's notch: deltaY 100, wheelDeltaY -120; four notches 30 ms apart, then two in one event, which step twice
  expect(
    sized([
      [0, -100, 120],
      [30, -100, 120],
      [60, -100, 120],
      [90, -100, 120],
      [400, 200, -240],
    ]),
  ).toEqual([8, 12, 16, 24, 12]);
});

it('sizes a brush several stops on a slow trackpad drag, the first within a few events', () => {
  // A slow two-finger drag up, 3 px every 16 ms for a second: 180 px of travel
  const drag = stream(60, 16, () => -3);
  const steps = sized(drag);
  expect(steps).toEqual([8, 12, 16, 24]);
  // The first step comes once the drag moves a quarter step, its fifth event, not after 600 px
  expect(sized(drag.slice(0, 5))).toEqual([8]);
  expect(sized(drag.slice(0, 4))).toEqual([]);
  // A frame gap of 50 ms, at 20 fps, does not split the gesture
  expect(sized([...stream(5, 16, () => -3), ...stream(20, 50, () => -3, 130)])).toEqual([8, 12]);
});

it('bounds a trackpad fling to a fourfold change, then a new swipe steps again', () => {
  // A fling down: 80 px events that its momentum decays over a second and a half, no gap between,
  // 1,900 px in all; its first event moves two stops, and it ends four stops down
  const fling = stream(90, 16, (n) => 80 * 0.96 ** n);
  expect(sized(fling)).toEqual([3, 2, 1]);
  // A quiet pause, then a short swipe up steps at once
  expect(sized([...fling, ...stream(4, 16, () => -6, 90 * 16 + 300)])).toEqual([3, 2, 1, 2]);
});

it('turns back at once on a reversal, but not on jitter', () => {
  // A drag up two stops, then back down within the gesture: the turn steps as soon as it moves a quarter step
  const up = stream(30, 16, () => -4);
  const down = stream(10, 16, () => 4, 30 * 16);
  expect(sized([...up, ...down])).toEqual([8, 12, 16, 12]);
  // A resting finger's ±2 px jitter never steps either way
  expect(sized(stream(60, 16, (n) => (n % 2 ? 2 : -2)))).toEqual([]);
});

it('picks a pace from where a thumb is along the slider', () => {
  const steps = playerOf.PACES[1] - playerOf.PACES[0] + 1;
  expect(playerOf.paceAt(-0.2)).toBe(playerOf.PACES[0]);
  expect(playerOf.paceAt(0)).toBe(playerOf.PACES[0]);
  expect(playerOf.paceAt((0.5 - playerOf.PACES[0]) / steps)).toBe(0);
  expect(playerOf.paceAt(0.999)).toBe(playerOf.PACES[1]);
  expect(playerOf.paceAt(1.4)).toBe(playerOf.PACES[1]);
  expect([-3, 0, 2].map(playerOf.paceWords)).toEqual(['1/8×', '1×', '4×']);

  // Each pace up doubles flight's speed, within the slider's ends
  const player = playerOf.create({ solid: () => false, water: () => null });
  const flying = player.speed;
  player.setPace(2);
  expect(player.speed).toBe(flying * 4);
  player.setPace(99);
  expect(player.pace).toBe(playerOf.PACES[1]);
});
