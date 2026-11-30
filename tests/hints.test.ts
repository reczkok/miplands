import { expect, it } from 'vitest';
import * as hintsOf from '../src/hints.ts';

const still: hintsOf.Moment = { playing: true, aiming: false, editing: false, falling: false, gliding: false, flying: true, dusk: false };
const aiming = { ...still, flying: false, aiming: true };
const run = (hints: ReturnType<typeof hintsOf.create>, moment: hintsOf.Moment, seconds: number) => {
  let shown = hints.update(0, moment);
  for (let t = 0; t < seconds; t += 0.1) shown = hints.update(0.1, moment);
  return shown;
};

it('retires a prompt at its first use, waits for calm, and tells each prompt once across visits', () => {
  let kept: hintsOf.Saved | undefined;
  const hints = hintsOf.create({ uses: { walk: 1, speed: 1 }, skipped: [] }, (saved) => (kept = saved));
  // Dig and place wait for blocks in hand, and place for a dig
  expect(run(hints, { ...aiming, editing: true }, 1).prompt).toBeUndefined();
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
  const first = hintsOf.create({ uses: { walk: 1, speed: 1 }, skipped: [], told: ['dig', 'place'] }, (saved) => (kept = saved));
  first.begin();
  // Dig waits for a cell in reach with blocks in hand, keeping the time it was shown meanwhile
  expect(run(first, still, 4)).toEqual({ prompt: undefined, step: undefined });
  expect(run(first, aiming, 4)).toEqual({ prompt: undefined, step: 'dig' });
  expect(run(first, { ...aiming, editing: true }, 30).step).toBeUndefined();
  // A step left too long gives way to the next, which stays untried; place follows only a dig
  expect(run(first, aiming, 22).step).toBe('wings');
  for (const verb of ['place', 'wings', 'dive'] as const) first.use(verb);
  expect(run(first, still, 4).step).toBeUndefined();
  expect(first.finished).toBe(true);

  const fresh = hintsOf.create({ uses: { walk: 1, speed: 1 }, skipped: [] }, (saved) => (kept = saved));
  fresh.begin();
  const next = hintsOf.create(kept);
  expect(run(next, still, 4).step).toBeUndefined();
  expect(next.untried()).toContain('dig');
});
