import { flag, flagged } from './dev.ts';

/**
 * How far the land's levels reach, decided once as the page loads, before any module that sizes
 * its buffers or shaders by it is evaluated: `?view=1.5` in the address, else the saved View
 * distance, else the quality's on a desk and the nearest on a phone, lowered to the farthest step
 * the adapter's limits hold. Every level's map grows by it, and every switch between levels, the
 * water's with them, moves out by it; the volume, the grass and the shadows stay. The maps' sizes
 * are the shaders' constants, so a new choice takes the next load.
 */
export const VIEWS = [1, 1.5, 2] as const;
export type View = (typeof VIEWS)[number];
/**
 * The Water setting's steps, chosen the same way from `?water=4` and the saved Water: the water
 * takes this many steps in each 60th of a second, at the same pace in finer strides, and
 * this many times today's tiles past the volume stay awake, so a flood runs on farther from the
 * eye. The steps follow a new choice at once; the awake tiles' buffers take the next load.
 */
export const WATER_STEPS = [1, 2, 4] as const;
export type Water = (typeof WATER_STEPS)[number];

/**
 * What each step asks of the adapter: a View distance the bytes of the largest buffer it binds,
 * `faces.LARGEST_BINDING`, and a Water step the storage buffers a stage binds,
 * `fluid.STORAGE_BUFFERS`. A test keeps them equal.
 */
export const NEEDS = {
  view: { 1: 78_118_912, 1.5: 169_869_312, 2: 298_319_872 },
  water: { 1: 8, 2: 8, 4: 9 },
} as const satisfies { view: Record<View, number>; water: Record<Water, number> };

/** The limits a reach is held by. */
export type Limits = Pick<GPUSupportedLimits, 'maxStorageBufferBindingSize' | 'maxBufferSize' | 'maxStorageBuffersPerShaderStage'>;

/** A phone, by its coarse pointer and small screen. */
export const PHONE = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 600;

const offeredOf = <T extends number>(offered: readonly T[], asked: unknown) => (offered as readonly unknown[]).includes(asked) ? (asked as T) : undefined;

/** The reach the page loads with: how many times today's each level's map reaches. Until `decide`, the address's, else the nearest. */
export let VIEW: View = offeredOf(VIEWS, Number(flag('view'))) ?? VIEWS[0];
/** The View distance a first visit takes, as `decide` finds it. */
export let VIEW_DEFAULT: View = VIEWS[0];
/** The farthest View distance the adapter's limits hold, as `decide` finds it. */
export let VIEW_MAX: View = VIEWS[VIEWS.length - 1]!;
/** The Water step the page loads with, which sizes the awake tiles' buffers. Until `decide`, the address's, else the first. */
export let WATER: Water = offeredOf(WATER_STEPS, Number(flag('water'))) ?? WATER_STEPS[0];
/** The Water step a first visit takes, as `decide` finds it. */
export let WATER_DEFAULT: Water = WATER_STEPS[0];
/** The farthest Water step the adapter's limits hold, as `decide` finds it. */
export let WATER_MAX: Water = WATER_STEPS[WATER_STEPS.length - 1]!;

/** Whether `limits` hold each step's needs. */
const fits = {
  view: (limits: Limits, view: View) => Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) >= NEEDS.view[view],
  water: (limits: Limits, water: Water) => limits.maxStorageBuffersPerShaderStage >= NEEDS.water[water],
};

/** What `decide` chose, and the steps it lowered from the asked one for the adapter. */
export interface Reach {
  readonly view: View;
  readonly water: Water;
  readonly lowered: { readonly view?: View; readonly water?: Water };
}

/** Where the page's settings are saved, which the settings write and the reach reads before them. */
export const SAVED = 'miplands.options';

/**
 * Decides the page's View distance and Water step, before the modules sized by them load: the
 * address's, else the saved, else the quality's on a desk and the first on a phone, lowered to the
 * farthest step `limits` hold. Nothing is saved. Throws for a step the address asks for that the
 * limits cannot hold. Without `limits` takes the asked steps as they are, as tests do.
 */
export function decide(limits?: Limits): Reach {
  let saved: Record<string, unknown> = {};
  try {
    saved = JSON.parse(globalThis.localStorage?.getItem(SAVED) ?? '{}') as typeof saved;
  } catch {
    // Unreadable, the defaults stand
  }
  // As the page's settings take the quality: the address's, profiling's max, the saved, a phone's or a desk's
  const quality = flag('quality') ?? (flagged('profile') ? 'max' : typeof saved.quality === 'string' ? saved.quality : PHONE ? 'medium' : 'high');
  /**
   * A setting chosen as the page loads: the address's, today's while profiling unless the address
   * asks for another, the saved, else the first on a phone and the quality's on a desk; then the
   * farthest step the limits hold.
   */
  const choose = <T extends number>(name: 'view' | 'water', offered: readonly T[], byQuality: Readonly<Record<string, T>>, holds: (step: T) => boolean, words: (step: T) => string) => {
    const fallback = PHONE ? offered[0]! : (byQuality[quality] ?? offered[0]!);
    const fixed = offeredOf(offered, Number(flag(name)));
    const asked = fixed ?? (flagged('profile') ? offered[0]! : (offeredOf(offered, saved[name]) ?? fallback));
    if (holds(asked)) return { value: asked, fallback };
    const lower = offered.filter((step) => step < asked && holds(step)).at(-1);
    if (fixed !== undefined) throw new Error(`This GPU’s limits cannot hold ${words(asked)}: load without ?${name}=${lower === undefined ? '' : ` or with ?${name}=${lower}`}.`);
    if (lower === undefined) throw new Error(`This GPU’s limits cannot hold ${words(asked)}.`);
    return { value: lower, fallback, lowered: lower };
  };
  const viewHolds = (step: View) => !limits || fits.view(limits, step);
  const waterHolds = (step: Water) => !limits || fits.water(limits, step);
  const view = choose('view', VIEWS, { low: 1, medium: 1, high: 1, max: 1.5 }, viewHolds, (step) => `View distance ${step}×`);
  const water = choose('water', WATER_STEPS, { low: 1, medium: 1, high: 2, max: 4 }, waterHolds, (step) => `Water ${step}×`);
  VIEW_MAX = limits ? (VIEWS.filter(viewHolds).at(-1) ?? VIEWS[0]!) : VIEWS[VIEWS.length - 1]!;
  WATER_MAX = limits ? (WATER_STEPS.filter(waterHolds).at(-1) ?? WATER_STEPS[0]!) : WATER_STEPS[WATER_STEPS.length - 1]!;
  [VIEW, VIEW_DEFAULT, WATER, WATER_DEFAULT] = [view.value, view.fallback, water.value, water.fallback];
  return { view: VIEW, water: WATER, lowered: { ...(view.lowered && { view: view.lowered }), ...(water.lowered && { water: water.lowered }) } };
}

/** The limits a device for the decided reach asks past WebGPU's defaults, as `requiredLimits`. */
export function required(limits: Limits): Partial<Limits> {
  return {
    ...(VIEW > 1 && { maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize, maxBufferSize: limits.maxBufferSize }),
    ...(NEEDS.water[WATER] > 8 && { maxStorageBuffersPerShaderStage: NEEDS.water[WATER] }),
  };
}

/** Whether `limits` still hold the decided reach, as an adapter after a lost device must. */
export const holds = (limits: Limits) => fits.view(limits, VIEW) && fits.water(limits, WATER);

/** The settings the load's buffers and pipelines are sized by, which loading with the default graphics forgets. */
const GRAPHICS = ['quality', 'view', 'water'] as const;

const savedOptions = (): Record<string, unknown> => {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(SAVED) ?? '{}');
    return typeof saved === 'object' && saved !== null ? (saved as Record<string, unknown>) : {};
  } catch {
    return {};
  }
};

/** Whether the address or the saved settings choose any of the graphics settings. */
export function graphicsChosen() {
  const saved = savedOptions();
  return GRAPHICS.some((name) => flagged(name) || name in saved);
}

/** Forgets the saved graphics settings, takes them out of the address, and loads the page again with the defaults. */
export function loadDefaultGraphics() {
  const kept = savedOptions();
  for (const name of GRAPHICS) delete kept[name];
  try {
    localStorage.setItem(SAVED, JSON.stringify(kept));
  } catch {
    // Without storage the address alone chose them
  }
  const url = new URL(location.href);
  for (const name of GRAPHICS) url.searchParams.delete(name);
  location.replace(url);
}
