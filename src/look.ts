/**
 * The town's look variants, as `?look=depth-a,wear,…` turns them on, so the owner can pick by eye
 * and the winners combine later. Set once, before the scene is made; the town reads them as it lays
 * its houses.
 */
export const LOOKS = ['depth-a', 'depth-b', 'wear', 'yards', 'night-a', 'night-b', 'people'] as const;
export type Look = (typeof LOOKS)[number];

const on = new Set<Look>();

/** Turns on the looks a list names, and off the rest. */
export function setLooks(names: readonly string[]) {
  on.clear();
  for (const name of names) if ((LOOKS as readonly string[]).includes(name)) on.add(name as Look);
}

/** Whether a look is on. */
export const looks = (look: Look) => on.has(look);

/** Whether either night look is on: households light some windows, some doors carry lanterns. */
export const nightLook = () => on.has('night-a') || on.has('night-b');

/** Whether either depth look is on. */
export const depthLook = () => on.has('depth-a') || on.has('depth-b');

/** The looks on, as a bit each in `LOOKS` order, for shaders. */
export const lookBits = () => LOOKS.reduce((bits, look, n) => (on.has(look) ? bits | (1 << n) : bits), 0);

/** A look's bit, as `lookBits` sets it. */
export const bitOf = (look: Look) => 1 << LOOKS.indexOf(look);
