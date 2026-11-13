import { instances, materials, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, type TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { rolls } from './air.ts';
import { Kind, SEA } from './cells.ts';
import type { Surface } from './terrain.ts';

/**
 * One wisp at most over each square of land this many cells wide, the squares this far around
 * shown. Each square looks for the best of `TRIES` spots on a glide route: a ridge's crest, a
 * canyon's floor, the rock of a landmark; a square with none keeps a wisp high over it now and then.
 */
const SQUARE = 176;
const AROUND = 5;
const SHOWN = (AROUND * 2 + 1) ** 2;
const TRIES = 12;
/** How far around a spot the land is read to say whether it stands out or sinks in. */
const RING = 36;
/** How high a stray wisp floats over plain land, at least and at most, and how near a body catches it. */
const FLOAT = [36, 70] as const;
const CATCH = 3.2;
/** Spots read from the coarse far levels are read again once the body comes this near. */
const SHARP = 420;
/** Wisps fade in over this many cells inward of the shown squares' nearest edge. */
const FADING = 90;
const LIGHT = d.vec3f(0.75, 0.95, 1);

/** A shape that only glows, as bright as its instance's `glow`. */
const Wisp = instances.define('Wisp', {
  host: { glow: d.f32 },
  material: (_point, wisp) => {
    'use gpu';
    return materials.glow(LIGHT, wisp.glow);
  },
});


/**
 * Creates the wisps: lights strung along the glide routes, skimming ridges, down canyons and over
 * the volcanoes' and mesas' rock, so that one leads to the next. Each is a faceted core in a turning
 * ring. `surfaceAt` reads the land, once it is known.
 */
export function create(root: TgpuRoot, surfaceAt: (x: number, z: number) => Surface | undefined) {
  const core = meshes.icosphere({ radius: 0.55, segments: 1 });
  const ring = meshes.torus({ radius: 1.25, tube: 0.06, ringSegments: 32, tubeSegments: 6 });
  const pool = meshPool.create(root, meshPool.roomFor([core, ring]));
  const shapes = [pool.add(core), pool.add(ring)] as const;
  const set = instances.create(root, pool, { kind: Wisp, capacity: SHOWN * 2 });
  const shown = Array.from({ length: SHOWN }, () => shapes.map((shape) => set.add(shape, { scale: 0 })));
  /** The squares whose wisp was caught, and each square's wisp as last read, if any, and how sharply. */
  const caught = new Set<string>();
  const spots = new Map<string, { at?: [number, number, number]; sharp: boolean }>();
  /** Where each shown wisp floats now, easing towards its spot when the spot is read again. */
  const floating = new Map<string, [number, number, number]>();
  let time = 0;

  const heightAt = (x: number, z: number) => surfaceAt(x, z)?.height;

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
    if (height > SEA + 20 && crest > 5) return { score: crest + landmark + (height - SEA) * 0.04, over: 3 };
    // A canyon sinks into high land: the wisp hangs between its walls
    const sunk = ring - height;
    if (sunk > 16 && height > SEA) return { score: sunk * 0.9 + landmark, over: Math.min(16, sunk * 0.45) };
    return { score: landmark, over: 8 };
  }

  /** The wisp of a square, if it has one: where it floats, or undefined until the land is known. */
  function wispOf(x: number, z: number, body: readonly number[]) {
    const key = `${x},${z}`;
    const known = spots.get(key);
    const near = Math.hypot((x + 0.5) * SQUARE - body[0]!, (z + 0.5) * SQUARE - body[2]!) < SHARP;
    if (known && (known.sharp || !near)) return known.at;
    const roll = rolls(x, z);
    let best: { score: number; over: number; x: number; z: number } | undefined;
    for (let n = 0; n < TRIES; n++) {
      const at = [x * SQUARE + 20 + roll() * (SQUARE - 40), z * SQUARE + 20 + roll() * (SQUARE - 40)] as const;
      const spot = judge(at[0], at[1]);
      if (!spot) return undefined;
      if (!best || spot.score > best.score) best = { ...spot, x: at[0], z: at[1] };
    }
    let at: [number, number, number] | undefined;
    if (best && best.score > 7) {
      // Climb to the top of the crest, then float over the highest ground under the wisp
      for (let n = 0; n < 4 && best.over === 3; n++) {
        let top = heightAt(best.x, best.z)!;
        let step: [number, number] = [0, 0];
        for (const [dx, dz] of [[4, 0], [-4, 0], [0, 4], [0, -4]] as const) {
          const there = heightAt(best.x + dx, best.z + dz) ?? 0;
          if (there > top) [top, step] = [there, [dx, dz]];
        }
        best.x += step[0];
        best.z += step[1];
      }
      let under = 0;
      for (const [dx, dz] of [[0, 0], [2, 0], [-2, 0], [0, 2], [0, -2]] as const) under = Math.max(under, heightAt(best.x + dx, best.z + dz) ?? 0);
      at = [best.x, under + best.over, best.z];
    } else if (roll() < 0.3) {
      const spot = [x * SQUARE + 40 + roll() * (SQUARE - 80), z * SQUARE + 40 + roll() * (SQUARE - 80)] as const;
      at = [spot[0], (heightAt(spot[0], spot[1]) ?? SEA) + FLOAT[0] + roll() * (FLOAT[1] - FLOAT[0]), spot[1]];
    }
    spots.set(key, { at, sharp: near });
    return at;
  }

  return {
    renderer: set.renderer(),
    /** How many wisps have been caught. */
    get found() {
      return caught.size;
    },

    /** The wisps still to catch around a body, where they float. */
    around(body: readonly number[]) {
      const [squareX, squareZ] = [Math.floor(body[0]! / SQUARE), Math.floor(body[2]! / SQUARE)];
      const found: [number, number, number][] = [];
      for (let z = squareZ - AROUND; z <= squareZ + AROUND; z++) {
        for (let x = squareX - AROUND; x <= squareX + AROUND; x++) {
          const at = caught.has(`${x},${z}`) ? undefined : wispOf(x, z, body);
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
      const [squareX, squareZ] = [Math.floor(body[0]! / SQUARE), Math.floor(body[2]! / SQUARE)];
      let found: [number, number, number] | undefined;
      shown.forEach(([coreId, ringId], n) => {
        const x = squareX + (n % (AROUND * 2 + 1)) - AROUND;
        const z = squareZ + Math.floor(n / (AROUND * 2 + 1)) - AROUND;
        const at = caught.has(`${x},${z}`) ? undefined : wispOf(x, z, body);
        if (at && Math.hypot(at[0] - body[0]!, at[1] - body[1]! - 0.9, at[2] - body[2]!) < CATCH) {
          caught.add(`${x},${z}`);
          found = at;
        }
        const away = at && Math.hypot(at[0] - body[0]!, at[2] - body[2]!);
        const shownBy = away === undefined ? 0 : Math.min(1, Math.max(0, (AROUND * SQUARE - away) / FADING));
        if (!at || found === at || shownBy === 0) {
          floating.delete(`${x},${z}`);
          set.write(coreId!, { scale: 0 });
          set.write(ringId!, { scale: 0 });
          return;
        }
        const now = floating.get(`${x},${z}`) ?? [...at];
        for (let i = 0; i < 3; i++) now[i]! += (at[i]! - now[i]!) * (1 - Math.exp(-2 * dt));
        floating.set(`${x},${z}`, now);
        const bob = Math.sin(time * 1.3 + n) * 0.4;
        const position: [number, number, number] = [now[0], now[1] + bob, now[2]];
        const pulse = (5 + Math.sin(time * 3 + n * 2) * 1.5) * shownBy;
        set.write(coreId!, { position, scale: shownBy, rotation: quat.fromEuler(time * 0.7, time, 0, 'xyz'), glow: pulse });
        set.write(ringId!, { position, scale: shownBy, rotation: quat.fromEuler(1.1 + Math.sin(time * 0.5) * 0.3, time * 1.6, 0, 'xyz'), glow: 2.5 * shownBy });
      });
      set.flush();
      return found;
    },

    destroy() {
      set.destroy();
      pool.destroy();
    },
  };
}

export type Wisps = ReturnType<typeof create>;
