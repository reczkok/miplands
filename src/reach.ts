/**
 * How far the land's levels reach, chosen once as the page loads: `?view=1.5` in the address, else
 * the saved View distance, else the quality's on a desk and the nearest on a phone. Every level's
 * map grows by it, and every switch between levels, the water's with them, moves out by it; the
 * volume, the grass and the shadows stay. The maps' sizes are the shaders' constants, so a new
 * choice takes the next load.
 */
export const VIEWS = [1, 1.5, 2] as const;
export type View = (typeof VIEWS)[number];
/**
 * The Water setting's steps, chosen the same way from `?water=4` and the saved Water: the water
 * and lava take this many steps in each 60th of a second, at the same pace in finer strides, and
 * this many times today's tiles past the volume stay awake, so a flood runs on farther from the
 * eye. The steps follow a new choice at once; the awake tiles' buffers take the next load.
 */
export const WATER_STEPS = [1, 2, 4] as const;
export type Water = (typeof WATER_STEPS)[number];

/** A phone, by its coarse pointer and small screen. */
export const PHONE = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 600;

const query = new URLSearchParams(globalThis.location?.search ?? '');
let saved: Record<string, unknown> = {};
try {
  saved = JSON.parse(globalThis.localStorage?.getItem('loam.options') ?? '{}') as typeof saved;
} catch {
  // Unreadable, the defaults stand
}
// As the page's settings take the quality: the address's, profiling's max, the saved, a phone's or a desk's
const quality = query.get('quality') ?? (query.has('profile') ? 'max' : typeof saved.quality === 'string' ? saved.quality : PHONE ? 'medium' : 'high');

/**
 * A setting chosen as the page loads: the address's, today's while profiling unless the address
 * asks for another, the saved, else the first on a phone and the quality's on a desk.
 */
function chosen<T extends number>(name: string, offered: readonly T[], byQuality: Readonly<Record<string, T>>) {
  const has = (value: unknown): value is T => (offered as readonly unknown[]).includes(value);
  const fallback = PHONE ? offered[0]! : (byQuality[quality] ?? offered[0]!);
  const asked = Number(query.get(name));
  const saving = saved[name];
  const value = has(asked) ? asked : query.has('profile') ? offered[0]! : has(saving) ? saving : fallback;
  return { value, fallback, fixed: has(asked) };
}
const view = chosen('view', VIEWS, { low: 1, medium: 1, high: 1, max: 1.5 });
const water = chosen('water', WATER_STEPS, { low: 1, medium: 1, high: 2, max: 4 });

/** The reach the page loaded with: how many times today's each level's map reaches. */
export const VIEW: View = view.value;
/** The View distance a first visit takes. */
export const VIEW_DEFAULT: View = view.fallback;
/** The Water step the page loaded with, which sizes the awake tiles' buffers. */
export const WATER: Water = water.value;
/** The Water step a first visit takes. */
export const WATER_DEFAULT: Water = water.fallback;

/**
 * Saves `to` for the setting `name` and loads the page again, for a GPU whose limits cannot hold
 * the step it loaded; a step the address asks for throws instead, so the page never reloads forever.
 */
function fallBack(name: string, to: number, fixed: boolean, loaded: string): Promise<never> {
  if (fixed) throw new Error(`This GPU’s limits cannot hold ${loaded}: load without ?${name}= or with ?${name}=${to}.`);
  try {
    const kept = JSON.parse(localStorage.getItem('loam.options') ?? '{}') as Record<string, unknown>;
    localStorage.setItem('loam.options', JSON.stringify({ ...kept, [name]: to }));
  } catch {
    throw new Error(`This GPU’s limits cannot hold ${loaded}, and the page cannot save a lighter one.`);
  }
  location.reload();
  return new Promise(() => {});
}
/** Falls back to today's View distance, for a GPU whose buffers cannot hold a farther one's lists. */
export const nearer = () => fallBack('view', 1, view.fixed, `View distance ${VIEW}×`);
/** Falls back to Water 2×, for a GPU that cannot bind the storage the farthest step's awake tiles need. */
export const calmer = () => fallBack('water', 2, water.fixed, `Water ${WATER}×`);

/** The saved settings the load's buffers and pipelines are sized by, which a load that stops resets. */
const GRAPHICS = ['quality', 'view', 'water'] as const;
/** This tab session reset them after a load that stopped. */
const RESET = 'loam.graphics-reset';

/**
 * Removes the saved graphics settings and loads the page again, once a tab session, for a load
 * that stopped before the world loaded; false where the address sets one of them, none is saved
 * or this session reset them already.
 */
export function resetGraphics() {
  if (GRAPHICS.some((name) => query.has(name))) return false;
  try {
    if (sessionStorage.getItem(RESET) !== null) return false;
    const kept = JSON.parse(localStorage.getItem('loam.options') ?? '{}') as Record<string, unknown>;
    if (!GRAPHICS.some((name) => name in kept)) return false;
    for (const name of GRAPHICS) delete kept[name];
    localStorage.setItem('loam.options', JSON.stringify(kept));
    sessionStorage.setItem(RESET, '1');
  } catch {
    return false;
  }
  location.reload();
  return true;
}
/** Whether this tab session reset the saved graphics settings after a load that stopped. */
export function graphicsWereReset() {
  try {
    return sessionStorage.getItem(RESET) !== null;
  } catch {
    return false;
  }
}
/** Lets a later load that stops reset them again, once the world has loaded. */
export function keepGraphics() {
  try {
    sessionStorage.removeItem(RESET);
  } catch {
    // Without storage a load that stops never resets them
  }
}
