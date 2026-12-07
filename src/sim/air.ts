import type { Box } from '../world/bricks.ts';
import { Kind, SEA } from '../world/cells.ts';
import type { Terrain } from '../terrain/terrain.ts';

export const WIND = [0.8, 0.6] as const;
const UPWIND = 14;
/** Windward slope sets the vertical speed. Lift decays with altitude above the ridge */
const RIDGE = { gain: 11, most: 10, above: 45 } as const;

/** At most one thermal per square. Its base strength depends on the ground material */
const SQUARE = 220;
const WARMTH: Partial<Record<number, number>> = { [Kind.ash]: 15, [Kind.clay]: 11, [Kind.sand]: 8, [Kind.stone]: 5 };
const RADIUS = 32;
const HEIGHT = 300;
const CEILING = 900;
/** Evicted squares regenerate from their coordinates */
const KEPT = 1024;

export interface Thermal {
  x: number;
  z: number;
  base: number;
  rise: number;
  top: number;
}

export const rolls = (x: number, z: number, salt = 0) => {
  let seed = (Math.imul(x, 73856093) ^ Math.imul(z, 19349663) ^ Math.imul(salt, 83492791)) >>> 0;
  return () => ((seed = Math.imul(seed ^ (seed >>> 15), 2246822507) >>> 0) % 10007) / 10007;
};

export function create(land: Pick<Terrain, 'surfaceAt' | 'heightAt' | 'mapsRevision'>, sun: () => number) {
  const { surfaceAt, heightAt } = land;
  /** Cache dry squares as null. Wait for the edited map revision before resampling */
  const squares = new Map<string, Thermal | null>();
  const stale = new Map<string, number>();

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

    // Use the highest surrounding ground so circling birds clear nearby slopes
    let base = surface.height;
    for (let n = 0; n < 8; n++) {
      const x = at[0] + Math.cos(n * 0.785) * RADIUS * 1.5;
      const z = at[1] + Math.sin(n * 0.785) * RADIUS * 1.5;
      base = Math.max(base, heightAt(x, z) ?? base);
    }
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
  const found: Thermal[] = [];

  return {
    /** Invalidate overlapping squares once the CPU map reaches revision */
    forget(box: Box, revision: number) {
      for (let sz = Math.floor(box[2] / SQUARE); sz <= Math.floor((box[5] - 1) / SQUARE); sz++) {
        for (let sx = Math.floor(box[0] / SQUARE); sx <= Math.floor((box[3] - 1) / SQUARE); sx++) {
          const key = `${sx},${sz}`;
          if (squares.has(key)) stale.set(key, Math.max(stale.get(key) ?? revision, revision));
        }
      }
    },

    /** Combined slope and thermal lift, in cells per second */
    updraft(x: number, y: number, z: number) {
      const ground = heightAt(x, z);
      if (ground === undefined) return 0;
      let rise = 0;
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

    /** The warm columns within `around` squares of a point, standing while the sun is up, nearest first. The list is reused by the next call */
    thermals(x: number, z: number): readonly Thermal[] {
      const around = 2;
      found.length = 0;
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
