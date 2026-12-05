import { instances, materials, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, type TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { rolls } from './air.ts';
import type { Box } from '../world/bricks.ts';
import { Kind, SEA } from '../world/cells.ts';
import type { Terrain } from '../terrain/terrain.ts';

/**
 * One wisp at most over each square of land this many cells wide, the squares this far around
 * shown. Each square looks for the best of `TRIES` spots on a glide route: a ridge's crest, a
 * canyon's floor, the rock of a landmark; a square with none keeps a wisp high over it now and then.
 */
export const SQUARE = 176;
const AROUND = 5;
const ACROSS = AROUND * 2 + 1;
const SHOWN = ACROSS ** 2;
const TRIES = 12;
/** How far around a spot the land is read to say whether it stands out or sinks in. */
const RING = 36;
/** How high a stray wisp floats over plain land, at least and at most, and how near a body catches it. */
const FLOAT = [36, 70] as const;
const CATCH = 3.2;
/** Spots read from the coarse far levels are read again once the body comes this near, and then stay. */
const FIXES = 420;
/** The most spots kept that are not fixed, the oldest let go first: one read again comes out the same. */
const KEPT = 1024;
/** Wisps fade in over this many cells inward of the shown squares' nearest edge. */
const FADING = 90;
const LIGHT = d.vec3f(0.75, 0.95, 1);
const CLIMB = [[4, 0], [-4, 0], [0, 4], [0, -4]] as const;
const BELOW = [[0, 0], [2, 0], [-2, 0], [0, 2], [0, -2]] as const;
/** How far around a square's spots its reads reach: the ring, a crest's four steps of climb and the ground under the wisp. */
const READS = RING + 4 * 4 + 2;

/** A shape that only glows, as bright as its instance's `glow`. */
const Wisp = instances.define('Wisp', {
  host: { glow: d.f32 },
  material: (pixel) => {
    'use gpu';
    return materials.glow(LIGHT, pixel.instance.glow);
  },
});

/**
 * Creates the wisps: lights strung along the glide routes, skimming ridges, down canyons and over
 * the volcanoes' and mesas' rock, so that one leads to the next. Each is a faceted core in a turning
 * ring. `surfaceAt` reads the land, once it is known.
 */
export function create(root: TgpuRoot, land: Pick<Terrain, 'surfaceAt' | 'heightAt' | 'mapsRevision'>) {
  const { surfaceAt, heightAt } = land;
  const core = meshes.icosphere({ radius: 0.55, segments: 1 });
  const ring = meshes.torus({ radius: 1.25, tube: 0.06, ringSegments: 32, tubeSegments: 6 });
  const pool = meshPool.create(root, meshPool.roomFor([core, ring]));
  const shapes = [pool.add(core), pool.add(ring)] as const;
  const set = instances.create(root, pool, { kind: Wisp, capacity: SHOWN * 2 });
  const shown = Array.from({ length: SHOWN }, () => shapes.map((shape) => set.add(shape, { scale: 0 })));
  const { position, scale, rotation, glow } = set.fields;
  const coreSpin = quat.create();
  const ringSpin = quat.create();
  const keys = Array.from({ length: SHOWN }, () => '');
  let lastX = NaN;
  let lastZ = NaN;
  /**
   * The squares whose wisp was caught; each square's wisp as last read, or undefined for none,
   * `fixed` once read near the body and so kept, `rough` while read from afar; and the revision the
   * maps must reach before a rough square the land changed under is read again.
   */
  const caught = new Set<string>();
  const fixed = new Map<string, [number, number, number] | undefined>();
  const rough = new Map<string, [number, number, number] | undefined>();
  const stale = new Map<string, number>();
  /** Where each shown wisp floats now, easing towards its spot when the spot is read again. */
  const floating = new Map<string, [number, number, number]>();
  let time = 0;

  const judged = { score: 0, over: 0 };
  /** How a spot serves a glide route, and where over it the wisp floats. */
  function judge(x: number, z: number) {
    const surface = surfaceAt(x, z);
    if (surface === undefined) return undefined;
    const { height, kind } = surface;
    let ring = 0;
    for (let n = 0; n < 8; n++) ring += heightAt(x + Math.cos(n * 0.785) * RING, z + Math.sin(n * 0.785) * RING) ?? height;
    ring /= 8;
    const landmark = kind === Kind.ash || kind === Kind.clay ? 10 : 0;
    // A crest stands out of the land around it: the wisp skims it, low enough to reach on foot
    const crest = height - ring;
    const sunk = ring - height;
    if (height > SEA + 20 && crest > 5) {
      judged.score = crest + landmark + (height - SEA) * 0.04;
      judged.over = 3;
    } else if (sunk > 16 && height > SEA) {
      // A canyon sinks into high land: the wisp hangs between its walls
      judged.score = sunk * 0.9 + landmark;
      judged.over = Math.min(16, sunk * 0.45);
    } else {
      judged.score = landmark;
      judged.over = 8;
    }
    return judged;
  }

  /** The wisp of a square, if it has one: where it floats, or undefined until the land is known. */
  function wispOf(key: string, x: number, z: number, body: readonly number[]) {
    if (fixed.has(key)) return fixed.get(key);
    const known = rough.has(key);
    const was = rough.get(key);
    const until = stale.get(key);
    if (known && until !== undefined && land.mapsRevision < until) return was;
    const near = Math.hypot((x + 0.5) * SQUARE - body[0]!, (z + 0.5) * SQUARE - body[2]!) < FIXES;
    if (known && !near && until === undefined) return was;
    const roll = rolls(x, z);
    let best: number | undefined;
    let over = 0;
    let bestX = 0;
    let bestZ = 0;
    for (let n = 0; n < TRIES; n++) {
      const sx = x * SQUARE + 20 + roll() * (SQUARE - 40);
      const sz = z * SQUARE + 20 + roll() * (SQUARE - 40);
      const spot = judge(sx, sz);
      if (!spot) return was;
      if (best === undefined || spot.score > best) {
        best = spot.score;
        over = spot.over;
        bestX = sx;
        bestZ = sz;
      }
    }
    let at: [number, number, number] | undefined;
    if (best !== undefined && best > 7) {
      // Climb to the top of the crest, then float over the highest ground under the wisp
      for (let n = 0; n < 4 && over === 3; n++) {
        let top = heightAt(bestX, bestZ)!;
        let stepX = 0;
        let stepZ = 0;
        for (const [dx, dz] of CLIMB) {
          const there = heightAt(bestX + dx, bestZ + dz) ?? 0;
          if (there > top) {
            top = there;
            stepX = dx;
            stepZ = dz;
          }
        }
        bestX += stepX;
        bestZ += stepZ;
      }
      let under = 0;
      for (const [dx, dz] of BELOW) under = Math.max(under, heightAt(bestX + dx, bestZ + dz) ?? 0);
      at = [bestX, under + over, bestZ];
    } else if (roll() < 0.3) {
      const spot = [x * SQUARE + 40 + roll() * (SQUARE - 80), z * SQUARE + 40 + roll() * (SQUARE - 80)] as const;
      at = [spot[0], (heightAt(spot[0], spot[1]) ?? SEA) + FLOAT[0] + roll() * (FLOAT[1] - FLOAT[0]), spot[1]];
    }
    rough.delete(key);
    stale.delete(key);
    if (near) fixed.set(key, at);
    else if (rough.set(key, at).size > KEPT) {
      const oldest = rough.keys().next().value!;
      rough.delete(oldest);
      stale.delete(oldest);
    }
    return at;
  }

  return {
    renderer: set.renderer(),
    /** Reads again, once the maps reach `revision`, the spots not yet fixed whose land a change in `box` reached. */
    forget(box: Box, revision: number) {
      for (let sz = Math.floor((box[2] - READS) / SQUARE); sz <= Math.floor((box[5] - 1 + READS) / SQUARE); sz++) {
        for (let sx = Math.floor((box[0] - READS) / SQUARE); sx <= Math.floor((box[3] - 1 + READS) / SQUARE); sx++) {
          const key = `${sx},${sz}`;
          if (rough.has(key)) stale.set(key, Math.max(stale.get(key) ?? revision, revision));
        }
      }
    },

    /** How many wisps have been caught. */
    get found() {
      return caught.size;
    },
    /** The squares whose wisp was caught, by key, which a world built again takes back with `recall`. */
    get caught(): ReadonlySet<string> {
      return caught;
    },
    /** Counts the wisps of the squares `keys` as caught, as the last world caught them. */
    recall(keys: Iterable<string>) {
      for (const key of keys) caught.add(key);
    },

    /** The wisps still to catch around a body, where they float. */
    around(body: readonly number[]) {
      const [squareX, squareZ] = [Math.floor(body[0]! / SQUARE), Math.floor(body[2]! / SQUARE)];
      const found: [number, number, number][] = [];
      for (let z = squareZ - AROUND; z <= squareZ + AROUND; z++) {
        for (let x = squareX - AROUND; x <= squareX + AROUND; x++) {
          const key = `${x},${z}`;
          const at = caught.has(key) ? undefined : wispOf(key, x, z, body);
          if (at) found.push(at);
        }
      }
      return found;
    },

    /**
     * Turns the wisps around a body and catches any it flies or walks through. Returns where a wisp
     * was caught this frame, if one was.
     */
    update(dt: number, body: readonly number[]) {
      time += dt;
      const squareX = Math.floor(body[0]! / SQUARE);
      const squareZ = Math.floor(body[2]! / SQUARE);
      const moved = squareX !== lastX || squareZ !== lastZ;
      lastX = squareX;
      lastZ = squareZ;
      const ease = 1 - Math.exp(-2 * dt);
      quat.fromEuler(time * 0.7, time, 0, 'xyz', coreSpin);
      quat.fromEuler(1.1 + Math.sin(time * 0.5) * 0.3, time * 1.6, 0, 'xyz', ringSpin);
      let found: [number, number, number] | undefined;
      for (let n = 0; n < shown.length; n++) {
        const coreId = shown[n]![0]!;
        const ringId = shown[n]![1]!;
        const x = squareX + (n % ACROSS) - AROUND;
        const z = squareZ + Math.floor(n / ACROSS) - AROUND;
        const key = moved ? (keys[n] = `${x},${z}`) : keys[n]!;
        const at = caught.has(key) ? undefined : wispOf(key, x, z, body);
        if (at && Math.hypot(at[0] - body[0]!, at[1] - body[1]! - 0.9, at[2] - body[2]!) < CATCH) {
          caught.add(key);
          found = at;
        }
        const away = at && Math.hypot(at[0] - body[0]!, at[2] - body[2]!);
        const shownBy = away === undefined ? 0 : Math.min(1, Math.max(0, (AROUND * SQUARE - away) / FADING));
        if (!at || found === at || shownBy === 0) {
          floating.delete(key);
          scale.set(coreId, 0, 0, 0);
          scale.set(ringId, 0, 0, 0);
          continue;
        }
        let now = floating.get(key);
        if (!now) floating.set(key, (now = [...at]));
        for (let i = 0; i < 3; i++) now[i]! += (at[i]! - now[i]!) * ease;
        const bob = Math.sin(time * 1.3 + n) * 0.4;
        const pulse = (5 + Math.sin(time * 3 + n * 2) * 1.5) * shownBy;
        position.set(coreId, now[0], now[1] + bob, now[2]);
        position.set(ringId, now[0], now[1] + bob, now[2]);
        scale.set(coreId, shownBy, shownBy, shownBy);
        scale.set(ringId, shownBy, shownBy, shownBy);
        rotation.write(coreId, coreSpin);
        rotation.write(ringId, ringSpin);
        glow.write(coreId, pulse);
        glow.write(ringId, 2.5 * shownBy);
      }
      // The wisps of squares no longer shown float in afresh when shown again
      if (moved) for (const key of floating.keys()) if (!keys.includes(key)) floating.delete(key);
      set.flush();
      return found;
    },

    destroy() {
      set.destroy();
      pool.destroy();
    },
  };
}
