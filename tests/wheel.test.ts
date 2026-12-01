import { expect, it } from 'vitest';
import { Kind } from '../src/cells.ts';
import { KINDS } from '../src/cubes.ts';
import * as playerOf from '../src/player.ts';
import * as wheelOf from '../src/wheel.ts';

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
  expect(turned([[100], [], [100], [], [-100], [], [-100], [], [-100]])).toEqual([Kind.stone, Kind.sand, Kind.stone, Kind.soil, Kind.drain]);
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
  expect([wheelOf.notchesOf(4.5, -13, 0), wheelOf.notchesOf(40, -120, 0), wheelOf.notchesOf(100, -120, 0), wheelOf.notchesOf(-3, 0, 1)]).toEqual([0, 0, 1, -1]);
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
