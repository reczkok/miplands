import { expect, it } from 'vitest';
import * as hintsOf from '../src/app/hints.ts';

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
  // Dig shows before a cell is in reach, and waits while a brush is in hand, keeping the time it was shown meanwhile
  expect(run(first, still, 4)).toEqual({ prompt: undefined, step: 'dig' });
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

it('holds the dusk prompt back while the first steps walk', () => {
  const dusk = { ...still, flying: false, dusk: true };
  const first = hintsOf.create({ uses: { walk: 1 }, skipped: [] });
  first.begin();
  expect(run(first, dusk, 60)).toMatchObject({ prompt: undefined, step: 'dive' });
  // Each step left 25 s, the trail gives out at 100 s, and the hour comes
  expect(run(first, dusk, 45)).toEqual({ prompt: 'hour', step: undefined });
});

it('names only keys the page binds, and binds no key it never names', async () => {
  const { readFileSync } = await import('node:fs');
  const { KINDS } = await import('../src/app/cubes.ts');
  const { deskLines } = await import('../src/app/ui.ts');
  const read = (file: string) => readFileSync(new URL(`../${file}`, import.meta.url), 'utf8');
  const page = read('src/index.ts');
  const bound = page + read('src/sim/player.ts');
  const shown = new Set(
    [
      ...deskLines()
        .join(' ')
        .matchAll(/<b class="key"(?: data-key="([^"]+)")?>([^<]*)/g),
      ...read('index.html').matchAll(/<b class="key desk">()([^<]+)<\/b>/g),
    ].flatMap(([, drawn, label]) => drawn || label || []),
  );
  const CODES: Record<string, string> = {
    '-': 'Minus',
    '=': 'Equal',
    ',': 'Comma',
    '.': 'Period',
    '[': 'BracketLeft',
    ']': 'BracketRight',
    Esc: 'Escape',
    Shift: 'ShiftLeft',
    Alt: 'AltLeft',
    Space: 'Space',
    Tab: 'Tab',
  };
  const BUTTONS: Record<string, string> = { click: 'event.button === 0', 'right click': 'event.button === 2', wheel: "'wheel'" };
  // A label's key code, or the line of the page that binds it
  const codeOf = (label: string) => (/^[A-Z]$/.test(label) ? `Key${label}` : (CODES[label] ?? label));
  const binds = (code: string) => new RegExp(`'${code}'|\\b${code}:`).test(bound);
  for (const label of shown) {
    const message = `the HUD names ${label}, which nothing binds`;
    if (/^\d$/.test(label)) expect(Number(label), message).toBeLessThanOrEqual(KINDS.length);
    else if (BUTTONS[label]) expect(bound, message).toContain(BUTTONS[label]);
    else expect(binds(codeOf(label)), message).toBe(true);
  }
  const named = new Set([...shown].map(codeOf));
  for (const [, code] of page.matchAll(/'?\b(Key[A-Z]|Tab|Escape|Minus|Equal|Comma|Period|BracketLeft|BracketRight)\b'?(?=[:,\]\s)]|')/g))
    expect(named, `${code} is bound but never named`).toContain(code);
});
