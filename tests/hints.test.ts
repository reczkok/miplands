import { expect, it } from 'vitest';
import * as hintsOf from '../src/hints.ts';

const still: hintsOf.Moment = { playing: true, aiming: false, falling: false, gliding: false, flying: true, dusk: false };
const aiming = { ...still, flying: false, aiming: true };
const run = (hints: ReturnType<typeof hintsOf.create>, moment: hintsOf.Moment, seconds: number) => {
  let shown = hints.update(0, moment);
  for (let t = 0; t < seconds; t += 0.1) shown = hints.update(0.1, moment);
  return shown;
};

it('retires a prompt at its first use, waits for calm, and tells each prompt once across visits', () => {
  let kept: hintsOf.Saved | undefined;
  const hints = hintsOf.create({ uses: { walk: 1, speed: 1 }, skipped: [] }, (saved) => (kept = saved));
  expect(run(hints, aiming, 1)).toEqual({ prompt: 'dig', step: undefined });
  hints.use('dig');
  // Just after a use the next prompt waits, then comes
  expect(run(hints, aiming, 1).prompt).toBeUndefined();
  expect(run(hints, aiming, 2).prompt).toBe('place');
  // Left unused it stays its while, then never comes back, in this visit or the next
  expect(run(hints, aiming, 9).prompt).toBeUndefined();
  expect(kept?.told).toEqual(['place']);
  expect(run(hintsOf.create(kept), aiming, 3).prompt).toBeUndefined();
});

it('walks the trail in the first visit only, and ends it once most steps are taken', () => {
  let kept: hintsOf.Saved | undefined;
  const first = hintsOf.create({ uses: { walk: 1, speed: 1 }, skipped: [] }, (saved) => (kept = saved));
  first.begin();
  expect(run(first, still, 4)).toEqual({ prompt: undefined, step: 'dig' });
  // A step left too long gives way to the next, which stays untried
  expect(run(first, still, 26).step).toBe('place');
  for (const verb of ['place', 'wings', 'dive'] as const) first.use(verb);
  expect(run(first, still, 4).step).toBeUndefined();
  expect(first.finished).toBe(true);

  const fresh = hintsOf.create({ uses: { walk: 1, speed: 1 }, skipped: [] }, (saved) => (kept = saved));
  fresh.begin();
  const next = hintsOf.create(kept);
  expect(run(next, still, 4).step).toBeUndefined();
  expect(next.untried()).toContain('dig');
});
