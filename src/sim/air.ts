import type { Box } from '../world/bricks.ts';
import { Kind, SEA } from '../world/cells.ts';
import type { Terrain } from '../terrain/terrain.ts';

/** The way the wind blows over the land, along x and z, and how far upwind a slope is read. */
export const WIND = [0.8, 0.6] as const;
const UPWIND = 14;
/**
 * Wind rising over a slope that faces it: `GAIN` cells a second for each cell the slope climbs per
 * cell, up to `MOST`, fading out `ABOVE` cells over the slope and more over a taller one.
 */
const RIDGE = { gain: 11, most: 10, above: 45 } as const;
/**
 * Warm air off sunny ground: one column at most in each square this many cells wide, rising this
 * fast over its kind of ground by day, this wide, and up to `CEILING` or this high over the
 * ground, whichever is higher.
 */
const SQUARE = 220;
const WARMTH: Partial<Record<number, number>> = { [Kind.ash]: 15, [Kind.clay]: 11, [Kind.sand]: 8, [Kind.stone]: 5 };
const RADIUS = 32;
const HEIGHT = 300;
const CEILING = 900;
/** The most squares kept read, the oldest let go first: one read again comes out the same. */
const KEPT = 1024;

/** A column of warm air: where it stands, the highest ground around its foot, how fast it rises there and how high it reaches. */
export interface Thermal {
  x: number;
  z: number;
  base: number;
  rise: number;
  top: number;
}

/** The same small numbers from a square every time, salted. */
export const rolls = (x: number, z: number, salt = 0) => {
  let seed = (Math.imul(x, 73856093) ^ Math.imul(z, 19349663) ^ Math.imul(salt, 83492791)) >>> 0;
  return () => ((seed = Math.imul(seed ^ (seed >>> 15), 2246822507) >>> 0) % 10007) / 10007;
};

/**
 * Creates the air over the land: wind lifting off the slopes that face it, and warm columns over
 * dry rock and ash, strongest at noon. `surfaceAt` reads the land once it is known, at the maps'
 * `mapsRevision`; `sun` says how strongly the sun warms the ground, from 0 at night to 1.
 */
export function create(land: Pick<Terrain, 'surfaceAt' | 'heightAt' | 'mapsRevision'>, sun: () => number) {
  const { surfaceAt, heightAt } = land;
  /** Each square's warm column as last read, or null for none, and the revision the maps must reach before a square the land changed under is read again. */
  const squares = new Map<string, Thermal | null>();
  const stale = new Map<string, number>();

  /** The warm column of a square, if it has one, once the land under it is known: read again once the maps show a change to it. */
  function thermalOf(x: number, z: number) {
    const key = `${x},${z}`;
    const known = squares.get(key);
    const until = stale.get(key);
    if (known !== undefined && (until === undefined || land.mapsRevision < until)) return known ?? undefined;
    const roll = rolls(x, z, 5);
    const at = [x * SQUARE + 50 + roll() * (SQUARE - 100), z * SQUARE + 50 + roll() * (SQUARE - 100)] as const;
    const surface = surfaceAt(at[0], at[1]);
    if (surface === undefined) return known ?? undefined;
    const warmth = surface.height > SEA + 6 ? (WARMTH[surface.kind] ?? 0) : 0;
    // Birds circle over the highest ground around, clear of a slope beside the column
    let base = surface.height;
    for (let n = 0; n < 8; n++) base = Math.max(base, heightAt(at[0] + Math.cos(n * 0.785) * RADIUS * 1.5, at[1] + Math.sin(n * 0.785) * RADIUS * 1.5) ?? base);
    const top = Math.max(base + HEIGHT, CEILING);
    const thermal = warmth > 0 && roll() < 0.75 ? { x: at[0], z: at[1], base, rise: warmth * (0.8 + roll() * 0.4), top } : null;
    squares.delete(key);
    stale.delete(key);
    squares.set(key, thermal);
    if (squares.size > KEPT) {
      const oldest = squares.keys().next().value!;
      squares.delete(oldest);
      stale.delete(oldest);
    }
    return thermal ?? undefined;
  }

  return {
    /** Reads again, once the maps reach `revision`, the squares whose land a change in `box` reached. */
    forget(box: Box, revision: number) {
      for (let sz = Math.floor(box[2] / SQUARE); sz <= Math.floor((box[5] - 1) / SQUARE); sz++) {
        for (let sx = Math.floor(box[0] / SQUARE); sx <= Math.floor((box[3] - 1) / SQUARE); sx++) {
          const key = `${sx},${sz}`;
          if (squares.has(key)) stale.set(key, Math.max(stale.get(key) ?? revision, revision));
        }
      }
    },

    /** How fast the air rises at a point, in cells a second, off slopes and warm ground. */
    updraft(x: number, y: number, z: number) {
      const ground = heightAt(x, z);
      if (ground === undefined) return 0;
      let rise = 0;
      // Wind meets a slope and rides up it, and over the crest a little way
      const upwind = heightAt(x - WIND[0] * UPWIND, z - WIND[1] * UPWIND);
      const lee = heightAt(x + WIND[0] * UPWIND, z + WIND[1] * UPWIND);
      if (upwind !== undefined && lee !== undefined) {
        const climb = Math.max(ground - upwind, (lee - upwind) * 0.5) / UPWIND;
        const above = y - Math.max(ground, lee);
        const reach = RIDGE.above + Math.max(0, ground - upwind) * 1.5;
        if (climb > 0 && above < reach) rise = Math.min(RIDGE.most, climb * RIDGE.gain) * (1 - Math.max(0, above) / reach);
      }
      const warm = sun();
      if (warm > 0) {
        const [squareX, squareZ] = [Math.floor(x / SQUARE), Math.floor(z / SQUARE)];
        for (let sz = squareZ - 1; sz <= squareZ + 1; sz++) {
          for (let sx = squareX - 1; sx <= squareX + 1; sx++) {
            const thermal = thermalOf(sx, sz);
            if (!thermal) continue;
            const off = Math.hypot(x - thermal.x, z - thermal.z) / RADIUS;
            if (off < 1 && y > thermal.base && y < thermal.top) {
              rise = Math.max(rise, thermal.rise * warm * (1 - off * off) * Math.min(1, (thermal.top - y) / 60));
            }
          }
        }
      }
      return rise;
    },

    /** The warm columns within `around` squares of a point, standing while the sun is up. */
    thermals(x: number, z: number) {
      const around = 2;
      const found: Thermal[] = [];
      if (sun() <= 0) return found;
      const [squareX, squareZ] = [Math.floor(x / SQUARE), Math.floor(z / SQUARE)];
      for (let sz = squareZ - around; sz <= squareZ + around; sz++) {
        for (let sx = squareX - around; sx <= squareX + around; sx++) {
          const thermal = thermalOf(sx, sz);
          if (thermal) found.push(thermal);
        }
      }
      return found.sort((a, b) => Math.hypot(a.x - x, a.z - z) - Math.hypot(b.x - x, b.z - z));
    },
  };
}

export type Air = ReturnType<typeof create>;
