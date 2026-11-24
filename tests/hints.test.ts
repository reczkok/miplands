import { expect, it } from 'vitest';
import * as hintsOf from '../src/hints.ts';

const still: hintsOf.Moment = { playing: true, aiming: false, falling: false, gliding: false, flying: true, dusk: false, touch: false };
const run = (hints: ReturnType<typeof hintsOf.create>, moment: hintsOf.Moment, seconds: number) => {
  let shown = hints.update(0, moment);
  for (let t = 0; t < seconds; t += 0.1) shown = hints.update(0.1, moment);
  return shown;
};

it('shows a prompt or the trail, never both, and retires a prompt after two uses', () => {
  const hints = hintsOf.create({ uses: { walk: 2, speed: 2 }, skipped: [] });
  const aiming = { ...still, flying: false, aiming: true };
  expect(run(hints, aiming, 1)).toEqual({ prompt: 'dig', step: undefined });
  hints.use('dig');
  expect(run(hints, aiming, 1)).toEqual({ prompt: 'dig', step: undefined });
  hints.use('dig');
  expect(run(hints, aiming, 1)).toEqual({ prompt: 'place', step: undefined });
  hints.use('place');
  hints.use('place');
  // Once nothing calls for a prompt the trail comes back, at its first step not taken
  expect(run(hints, aiming, 0.5).step).toBeUndefined();
  expect(run(hints, aiming, 4)).toEqual({ prompt: undefined, step: 'wings' });
  // A step left too long gives way to the next, which stays untried
  expect(run(hints, aiming, 95).step).toBe('dive');
  expect(hints.untried(true)).not.toContain('speed');
  expect(hints.saved.skipped).toEqual(['wings']);
});
