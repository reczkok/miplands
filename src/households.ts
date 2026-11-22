import { d } from 'typegpu';
import { DWELLINGS } from './faces.ts';
import { cellOf, localOf, STOREY, type House, type Plot } from './houses.ts';
import { lookBits, nightLook } from './look.ts';

/**
 * Who lives in each house, as far as the look shows it: how old the house is, whether anyone is home
 * at night, which of its windows they light and how warm, whether a lantern hangs by its door, and
 * whether its chimney smokes. Each follows from the plot alone, so a house keeps its household
 * through every rebuild and the near cells, the far stand-ins and the shader agree.
 */

type V3 = [number, number, number];

export interface Household {
  /** From 0, a house just built, clean, to 1, an old one, weathered and mended. */
  age: number;
  /** A number of its own, from 0 to 1, for its patches and mended row. */
  seed: number;
  /** Whether anyone is home after dark. */
  home: boolean;
  /** Which windows are lit, a bit each by `windowBit`. */
  lit: number;
  /** From 0, a bright fire-and-lamp light, to 1, a low candle's. */
  warmth: number;
  /** Whether a lantern hangs by its door. */
  lantern: boolean;
  /** Whether its chimney smokes by day, as when a meal is cooking; every home smokes after dark. */
  cooking: boolean;
}

/** A small seeded generator. */
export function seeded(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A plot's own generator, from its corner, the same through every rebuild. */
export const plotRandom = (plot: Plot, salt = 0) => seeded(Math.imul(plot.x + 40503, 0x9e3779b1) ^ Math.imul(plot.z + 7919, 0x85ebca6b) ^ salt);

/**
 * A window cell's bit in its household's lit mask, from its place in the house: `u` across, `v` back
 * and `course` up from the floor. The shader works out the same from the cell it shades.
 */
export const windowBit = (u: number, v: number, course: number) => (((u * 7 + v * 13 + course * 5) % 32) + 32) % 32;

const known = new WeakMap<House, Household>();

/** The household of a house. */
export function householdOf(house: House): Household {
  let household = known.get(house);
  if (household) return household;
  const random = plotRandom(house.plot, 0x51ed);
  const age = random();
  const seed = random();
  const home = random() < 0.9;
  // At dusk most homes light most rooms, some only one or two; the candle-lit ones run warmer
  const share = 0.35 + random() * 0.65;
  const warmth = random();
  const lantern = home && random() < 0.45;
  const cooking = random() < 0.55;
  let lit = 0;
  if (home) {
    const bits = house.windows.map((window) => bitAt(house, window.cell));
    const order = bits.map((bit) => ({ bit, key: random() })).sort((a, b) => a.key - b.key);
    const count = Math.max(1, Math.round(order.length * share));
    for (const { bit } of order.slice(0, count)) lit |= 1 << bit;
  }
  household = { age, seed, home, lit, warmth, lantern, cooking };
  known.set(house, household);
  return household;
}

/** The bit of the window in a cell of a house. */
export function bitAt(house: House, cell: readonly number[]) {
  const [u, v] = localOf(house.plot, cell[0]!, cell[2]!);
  return windowBit(u, v, cell[1]! - house.floor);
}

/**
 * A window's light at full dusk with the night looks on: nothing if its room is dark, else its
 * household's warmth, at `level` times the plain light: `NEAR_LEVEL` on the cells and the panes set
 * into them, the far stand-ins' `NIGHT_LEVEL` by default.
 */
export function windowLight(house: House, window: { cell: V3 }, full: V3, level = NIGHT_LEVEL): V3 {
  if (!nightLook()) return full;
  const household = householdOf(house);
  if (!(household.lit & (1 << bitAt(house, window.cell)))) return [0, 0, 0];
  const tint = warmthTint(household.warmth);
  return [full[0] * tint[0] * level, full[1] * tint[1] * level, full[2] * tint[2] * level];
}

/**
 * How much brighter a lit window burns with the night looks on, where fewer are lit: near, a
 * little, so a pane stays a pane without a halo over its wall; on the far stand-ins, enough that
 * the town reads from the hill as warm points.
 */
export const NEAR_LEVEL = 1.5;
export let NIGHT_LEVEL = 1.5;
/**
 * A far pane's level at a distance: the cells' near level where the stand-ins take over, rising to
 * the far level by the hill's distance, so nothing brightens at the hand-over; with the night looks
 * off, the plain light. Kept to eighths, so a steady eye writes nothing.
 */
export function levelAt(at: readonly number[], eye: readonly number[]) {
  if (!nightLook()) return 1;
  const far = Math.hypot(at[0]! - eye[0]!, at[1]! - eye[1]!, at[2]! - eye[2]!);
  const share = Math.min(1, Math.max(0, (far - 50) / 120));
  return Math.round((NEAR_LEVEL + (NIGHT_LEVEL - NEAR_LEVEL) * share) * 8) / 8;
}
/** Sets the night looks' window level, as the shots that find it do. */
export const setNightLevel = (level: number) => (NIGHT_LEVEL = level);

/** A household's light against the plain window's: paler for lamps and a fire, deeper for candles. */
export function warmthTint(warmth: number): V3 {
  return [1, 1.12 - 0.3 * warmth, 1.25 - 0.6 * warmth];
}

/** Whether a house's chimney smokes now: every home after dark, the cooking ones by day; with the night looks off, all. */
export function smokes(house: House, night: boolean) {
  if (!nightLook()) return true;
  const household = householdOf(house);
  return night ? household.home : household.cooking;
}

/**
 * The town's houses as the faces' shader reads them, `faces.Dwellings`: each plot's corner, axes,
 * floor and eaves, its household's age, warmth and lit windows, and the row of its roof once mended.
 */
export function dwellingsOf(houses: readonly House[]) {
  const homes = Array.from({ length: DWELLINGS }, (_, n) => {
    const house = houses[n];
    if (!house) return { place: d.vec4f(), axes: d.vec4f(), size: d.vec4f(), seed: 0, mended: -1, lit: 0 };
    const { plot, floor } = house;
    const household = householdOf(house);
    const [ox, oz] = cellOf(plot, 0, 0);
    const [ux, uz] = cellOf(plot, 1, 0);
    const [vx, vz] = cellOf(plot, 0, 1);
    const rows = Math.floor((plot.width + 1) / 2) + 1;
    return {
      place: d.vec4f(ox, oz, floor, floor + STOREY * plot.storeys),
      axes: d.vec4f(ux - ox, uz - oz, vx - ox, vz - oz),
      size: d.vec4f(plot.width, plot.depth, household.age, household.warmth),
      seed: household.seed,
      mended: 1 + Math.floor(household.seed * 7) % Math.max(1, rows - 2),
      lit: household.lit >>> 0,
    };
  });
  return { count: Math.min(houses.length, DWELLINGS), looks: lookBits(), level: NEAR_LEVEL, homes };
}
