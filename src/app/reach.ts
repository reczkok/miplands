import { flag, flagged } from './dev.ts';

// Scene modules capture VIEW in buffer dimensions and shader constants at import time
export const VIEWS = [1, 1.5, 2] as const;
export type View = (typeof VIEWS)[number];

// Water substeps update live. Resizing the awake tile pool takes a reload
export const WATER_STEPS = [1, 2, 4] as const;
export type Water = (typeof WATER_STEPS)[number];

// Keep these startup estimates in sync with the largest face binding and solver storage count
export const NEEDS = {
  view: { 1: 78_118_912, 1.5: 169_869_312, 2: 298_319_872 },
  water: { 1: 8, 2: 8, 4: 9 },
} as const satisfies { view: Record<View, number>; water: Record<Water, number> };

export type Limits = Pick<GPUSupportedLimits, 'maxStorageBufferBindingSize' | 'maxBufferSize' | 'maxStorageBuffersPerShaderStage'>;

export const PHONE =
  typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 600;

const offeredOf = <T extends number>(offered: readonly T[], asked: unknown) =>
  (offered as readonly unknown[]).includes(asked) ? (asked as T) : undefined;

export let VIEW: View = offeredOf(VIEWS, Number(flag('view'))) ?? VIEWS[0];
export let VIEW_DEFAULT: View = VIEWS[0];
export let VIEW_MAX: View = VIEWS[VIEWS.length - 1]!;

export let WATER: Water = offeredOf(WATER_STEPS, Number(flag('water'))) ?? WATER_STEPS[0];
export let WATER_DEFAULT: Water = WATER_STEPS[0];
export let WATER_MAX: Water = WATER_STEPS[WATER_STEPS.length - 1]!;

const fits = {
  view: (limits: Limits, view: View) => Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) >= NEEDS.view[view],
  water: (limits: Limits, water: Water) => limits.maxStorageBuffersPerShaderStage >= NEEDS.water[water],
};

export interface Reach {
  readonly view: View;
  readonly water: Water;
  readonly lowered: { readonly view?: View; readonly water?: Water };
}

export const SAVED = 'miplands.options';

// Explicit URL overrides that exceed adapter limits fail. Saved settings can fall back
// to the largest supported step below the request
export function decide(limits?: Limits): Reach {
  let saved: Record<string, unknown> = {};
  try {
    saved = JSON.parse(globalThis.localStorage?.getItem(SAVED) ?? '{}') as typeof saved;
  } catch {
    // Ignore unreadable saved settings
  }

  const quality =
    flag('quality') ?? (flagged('profile') ? 'max' : typeof saved.quality === 'string' ? saved.quality : PHONE ? 'medium' : 'high');

  const choose = <T extends number>(
    name: 'view' | 'water',
    offered: readonly T[],
    byQuality: Readonly<Record<string, T>>,
    holds: (step: T) => boolean,
    words: (step: T) => string,
  ) => {
    const fallback = PHONE ? offered[0]! : (byQuality[quality] ?? offered[0]!);
    const fixed = offeredOf(offered, Number(flag(name)));
    const asked = fixed ?? (flagged('profile') ? offered[0]! : (offeredOf(offered, saved[name]) ?? fallback));
    if (holds(asked)) return { value: asked, fallback };
    const lower = offered.filter((step) => step < asked && holds(step)).at(-1);
    if (fixed !== undefined)
      throw new Error(
        `This GPU’s limits cannot hold ${words(asked)}: load without ?${name}=${lower === undefined ? '' : ` or with ?${name}=${lower}`}.`,
      );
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
  return {
    view: VIEW,
    water: WATER,
    lowered: { ...(view.lowered && { view: view.lowered }), ...(water.lowered && { water: water.lowered }) },
  };
}

export function required(limits: Limits): Partial<Limits> {
  return {
    ...(VIEW > 1 && { maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize, maxBufferSize: limits.maxBufferSize }),
    ...(NEEDS.water[WATER] > 8 && { maxStorageBuffersPerShaderStage: NEEDS.water[WATER] }),
  };
}

// Recovery must support the sizes already captured by the scene modules
export const holds = (limits: Limits) => fits.view(limits, VIEW) && fits.water(limits, WATER);

const GRAPHICS = ['quality', 'view', 'water'] as const;

const savedOptions = (): Record<string, unknown> => {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(SAVED) ?? '{}');
    return typeof saved === 'object' && saved !== null ? (saved as Record<string, unknown>) : {};
  } catch {
    return {};
  }
};

export function graphicsChosen() {
  const saved = savedOptions();
  return GRAPHICS.some((name) => flagged(name) || name in saved);
}

export function loadDefaultGraphics() {
  const kept = savedOptions();
  for (const name of GRAPHICS) delete kept[name];
  try {
    localStorage.setItem(SAVED, JSON.stringify(kept));
  } catch {
    // URL settings can still be cleared when storage is unavailable
  }
  const url = new URL(location.href);
  for (const name of GRAPHICS) url.searchParams.delete(name);
  location.replace(url);
}
