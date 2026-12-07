import { instances, materials, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';
import { mat4, quat } from 'wgpu-matrix';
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
const CATCH_GLIDE = 4.4;
/** While gliding within `SLIPSTREAM` cells, a wisp playfully curves into the glider's path. */
const SLIPSTREAM = 14;
/** Consecutive wisp catches within `CHAIN_WINDOW` seconds escalate glide flow and tint the aurora. */
const CHAIN_WINDOW = 16;
/** How long the next corridor wisp pulses as a visual beacon after a catch. */
const BEACON_TIME = 10;
/** Gentle buoyant updraft radiated beneath uncollected wisps so gliders can climb into them cleanly. */
const UPDRAFT = { radius: 18, below: 28, above: 4, rise: 5.5 };
/** Spots read from the coarse far levels are read again once the body comes this near, and then stay. */
const FIXES = 420;
/** The most spots kept that are not fixed, the oldest let go first: one read again comes out the same. */
const KEPT = 1024;
/** Wisps fade in over this many cells inward of the shown squares' nearest edge. */
const FADING = 90;
const CLIMB = [[4, 0], [-4, 0], [0, 4], [0, -4]] as const;
const BELOW = [[0, 0], [2, 0], [-2, 0], [0, 2], [0, -2]] as const;
/** How far around a square's spots its reads reach: the ring, a crest's four steps of climb and the ground under the wisp. */
const READS = RING + 4 * 4 + 2;

const toM4 = (m: Float32Array) =>
  d.mat4x4f(
    m[0]!, m[1]!, m[2]!, m[3]!,
    m[4]!, m[5]!, m[6]!, m[7]!,
    m[8]!, m[9]!, m[10]!, m[11]!,
    m[12]!, m[13]!, m[14]!, m[15]!,
  );

/**
 * Sky-spirit material: warm sunlit ivory-gold star heart transitioning via Fresnel rim to glacial
 * aquamarine/aurora, shifting toward golden radiance as the player's glide flow chain climbs.
 */
const Wisp = instances.define('Wisp', {
  host: { glow: d.f32, part: d.f32, chain: d.f32 },
  material: (pixel) => {
    'use gpu';
    const fresnel = std.pow(1 - std.abs(std.dot(pixel.point.normal, pixel.point.view)), 1.65);
    const core = d.vec3f(1.0, 0.88, 0.56);
    const aqua = std.mix(d.vec3f(0.14, 0.86, 1.0), d.vec3f(1.0, 0.72, 0.24), pixel.instance.chain);
    const petal = std.mix(d.vec3f(0.24, 0.92, 1.0), d.vec3f(1.0, 0.82, 0.36), pixel.instance.chain);
    const shade = std.select(
      std.mix(core, aqua, 0.28 + 0.72 * fresnel),
      std.mix(petal, core, fresnel * 0.55),
      pixel.instance.part > 0.5,
    );
    return materials.glow(shade, pixel.instance.glow * (0.75 + 0.65 * fresnel));
  },
});

/** Builds the two crafted sky-spirit meshes: an elongated faceted crystal diamond heart and a crown of swept orbital shards. */
function buildSpiritMeshes() {
  const unitCrystal = meshes.sphere({ radius: 1, segments: 6, rings: 2 });
  const shardBase = meshes.sphere({ radius: 1, segments: 4, rings: 2 });

  const heartMat = mat4.scaling([0.46, 1.24, 0.46]);
  const heart = meshes.transform(unitCrystal, toM4(heartMat));

  const parts: meshes.IndexedGeometry[] = [];
  for (let i = 0; i < 3; i++) {
    const angle = (i * Math.PI * 2) / 3;
    const m = mat4.identity();
    mat4.rotateY(m, angle, m);
    mat4.translate(m, [1.24, 0.06, 0], m);
    mat4.rotateZ(m, -0.44, m);
    mat4.rotateX(m, 0.24, m);
    mat4.scale(m, [0.15, 0.72, 0.085], m);
    parts.push(meshes.transform(shardBase, toM4(m)));

    // Smaller interleaved spark-crystals hovering slightly higher around the outer crown
    const s = mat4.identity();
    mat4.rotateY(s, angle + Math.PI / 3, s);
    mat4.translate(s, [1.5, 0.34, 0], s);
    mat4.rotateZ(s, 0.32, s);
    mat4.scale(s, [0.09, 0.28, 0.09], s);
    parts.push(meshes.transform(shardBase, toM4(s)));
  }
  const petals = meshes.concat(...parts);
  return { heart, petals };
}

/**
 * Creates the wisps: luminous sky-spirits strung along glide routes, skimming ridges, down canyons
 * and over volcanic and mesa landmarks. Each is a faceted crystal diamond surrounded by individually
 * phased orbital shards, with magnetic slipstream catch, flow chains, next-wisp corridor beacons,
 * and a gentle buoyant updraft underneath.
 */
export function create(root: TgpuRoot, land: Pick<Terrain, 'surfaceAt' | 'heightAt' | 'mapsRevision'>) {
  const { surfaceAt, heightAt } = land;
  const { heart, petals } = buildSpiritMeshes();
  const pool = meshPool.create(root, meshPool.roomFor([heart, petals]));
  const shapes = [pool.add(heart), pool.add(petals)] as const;
  const set = instances.create(root, pool, { kind: Wisp, capacity: SHOWN * 2 });
  const shown = Array.from({ length: SHOWN }, () => shapes.map((shape) => set.add(shape, { scale: 0 })));
  const { position, scale, rotation, glow, part, chain: chainField } = set.fields;
  for (const [heartId, petalId] of shown) {
    part.set(heartId!, 0);
    part.set(petalId!, 1);
  }
  const heartSpin = quat.create();
  const petalSpin = quat.create();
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
  /** Where each shown wisp floats now, easing towards its spot (or curving toward a nearby glider). */
  const floating = new Map<string, [number, number, number]>();
  let time = 0;
  let chain = 0;
  let chainLeft = 0;
  let beaconKey: string | undefined;
  let beaconLeft = 0;
  let nearest: { readonly position: [number, number, number]; readonly distance: number } | undefined;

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

  /** Picks the best uncollected wisp ahead along `heading` to pulse as a corridor beacon after a catch. */
  function pickBeacon(body: readonly number[], heading: readonly [number, number]) {
    const [squareX, squareZ] = [Math.floor(body[0]! / SQUARE), Math.floor(body[2]! / SQUARE)];
    let bestKey: string | undefined;
    let bestScore = -Infinity;
    for (let z = squareZ - AROUND; z <= squareZ + AROUND; z++) {
      for (let x = squareX - AROUND; x <= squareX + AROUND; x++) {
        const key = `${x},${z}`;
        if (caught.has(key)) continue;
        const at = fixed.get(key) ?? rough.get(key);
        if (!at) continue;
        const dx = at[0] - body[0]!;
        const dz = at[2] - body[2]!;
        const dist = Math.hypot(dx, dz);
        if (dist < 45 || dist > 680) continue;
        const align = (dx * heading[0] + dz * heading[1]) / dist;
        if (align < 0.4) continue;
        const score = align * 1.4 - dist / 680;
        if (score > bestScore) {
          bestScore = score;
          bestKey = key;
        }
      }
    }
    beaconKey = bestKey;
    beaconLeft = bestKey ? BEACON_TIME : 0;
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
    /** Active consecutive wisp glide-flow chain count. */
    get chain() {
      return chain;
    },
    /** The closest visible uncollected wisp and its distance from the player, for dynamic lighting and spirit motes. */
    get nearest() {
      return nearest;
    },
    /** The squares whose wisp was caught, by key, which a world built again takes back with `recall`. */
    get caught(): ReadonlySet<string> {
      return caught;
    },
    /** Counts the wisps of the squares `keys` as caught, as the last world caught them. */
    recall(keys: Iterable<string>) {
      for (const key of keys) caught.add(key);
    },

    /** Gentle localized updraft beneath uncollected nearby wisps so gliders buoyantly climb into them. */
    updraft(x: number, y: number, z: number) {
      const [sx, sz] = [Math.floor(x / SQUARE), Math.floor(z / SQUARE)];
      let lift = 0;
      for (let dz = -1; dz <= 1; dz++) {
        for (let dx = -1; dx <= 1; dx++) {
          const key = `${sx + dx},${sz + dz}`;
          if (caught.has(key)) continue;
          const at = floating.get(key) ?? fixed.get(key) ?? rough.get(key);
          if (!at) continue;
          const off = Math.hypot(x - at[0], z - at[2]) / UPDRAFT.radius;
          if (off >= 1) continue;
          const below = at[1] - y;
          if (below < -UPDRAFT.above || below > UPDRAFT.below) continue;
          const vertical = below >= 0 ? 1 - below / UPDRAFT.below : 1 + below / UPDRAFT.above;
          lift = Math.max(lift, UPDRAFT.rise * (1 - off * off) * vertical);
        }
      }
      return lift;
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
     * Turns the wisps around a body with individual phases, pulls nearby wisps gently into a
     * glider's slipstream, and catches any the body meets. Returns where a wisp was caught.
     */
    update(dt: number, body: readonly number[], flow?: { readonly gliding?: boolean; readonly heading?: readonly [number, number] }) {
      time += dt;
      if (chainLeft > 0) {
        chainLeft -= dt;
        if (chainLeft <= 0) {
          chain = 0;
          chainLeft = 0;
        }
      }
      if (beaconLeft > 0) {
        beaconLeft -= dt;
        if (beaconLeft <= 0) beaconKey = undefined;
      }
      const gliding = flow?.gliding === true;
      const catchRadius = gliding ? CATCH_GLIDE : CATCH;
      const chainWarm = Math.min(1, Math.max(0, (chain - 1) / 3));
      const squareX = Math.floor(body[0]! / SQUARE);
      const squareZ = Math.floor(body[2]! / SQUARE);
      const moved = squareX !== lastX || squareZ !== lastZ;
      lastX = squareX;
      lastZ = squareZ;
      const ease = 1 - Math.exp(-2 * dt);
      const pullEase = 1 - Math.exp(-7.5 * dt);
      let found: [number, number, number] | undefined;
      let closestDist = Infinity;
      let closestPos: [number, number, number] | undefined;

      for (let n = 0; n < shown.length; n++) {
        const heartId = shown[n]![0]!;
        const petalId = shown[n]![1]!;
        const x = squareX + (n % ACROSS) - AROUND;
        const z = squareZ + Math.floor(n / ACROSS) - AROUND;
        const key = moved ? (keys[n] = `${x},${z}`) : keys[n]!;
        const at = caught.has(key) ? undefined : wispOf(key, x, z, body);
        let now = at ? floating.get(key) : undefined;
        if (at && !now) floating.set(key, (now = [...at]));

        const bodyY = body[1]! + 0.9;
        const checkPos = now ?? at;
        const dist3 = checkPos ? Math.hypot(checkPos[0] - body[0]!, checkPos[1] - bodyY, checkPos[2] - body[2]!) : Infinity;
        if (at && dist3 < catchRadius) {
          caught.add(key);
          found = at;
          chain = chainLeft > 0 ? chain + 1 : 1;
          chainLeft = CHAIN_WINDOW;
          if (flow?.heading) pickBeacon(body, flow.heading);
        }

        const away = at && Math.hypot(at[0] - body[0]!, at[2] - body[2]!);
        const shownBy = away === undefined ? 0 : Math.min(1, Math.max(0, (AROUND * SQUARE - away) / FADING));
        if (!at || found === at || shownBy === 0 || !now) {
          floating.delete(key);
          scale.set(heartId, 0, 0, 0);
          scale.set(petalId, 0, 0, 0);
          continue;
        }

        // Magnetic slipstream pull: while gliding within SLIPSTREAM cells, the wisp darts playfully into your path
        if (gliding && dist3 < SLIPSTREAM) {
          const grab = 1 - dist3 / SLIPSTREAM;
          const k = pullEase * (0.35 + 0.65 * grab);
          now[0] += (body[0]! - now[0]) * k;
          now[1] += (bodyY - now[1]) * k;
          now[2] += (body[2]! - now[2]) * k;
        } else {
          for (let i = 0; i < 3; i++) now[i]! += (at[i]! - now[i]!) * ease;
        }

        // Individual deterministic phase & gentle tilt per square so wisps never spin in lockstep
        const roll = rolls(x, z, 11);
        const phase = roll() * Math.PI * 2;
        const tilt = (roll() - 0.5) * 0.45;
        const speed = 0.85 + roll() * 0.35;
        const bob = Math.sin(time * 1.45 * speed + phase) * 0.46;
        const wy = now[1] + bob;

        if (dist3 < closestDist) {
          closestDist = dist3;
          closestPos = [now[0], wy, now[2]];
        }

        const isBeacon = key === beaconKey && beaconLeft > 0;
        const beaconBoost = isBeacon ? 0.28 * (0.65 + 0.35 * Math.sin(time * 5.5)) : 0;
        const s = shownBy * (1 + beaconBoost);
        const pulse = (2.6 + Math.sin(time * 2.8 * speed + phase * 1.7) * 0.65 + (isBeacon ? 2.1 : 0)) * shownBy;

        quat.fromEuler(tilt * 0.5, time * 0.75 * speed + phase, Math.sin(time * 0.6 + phase) * 0.14, 'xyz', heartSpin);
        quat.fromEuler(0.32 + Math.sin(time * 0.55 * speed + phase) * 0.22, -time * 1.35 * speed + phase * 1.3, tilt, 'xyz', petalSpin);

        position.set(heartId, now[0], wy, now[2]);
        position.set(petalId, now[0], wy, now[2]);
        scale.set(heartId, s, s, s);
        scale.set(petalId, s, s, s);
        rotation.write(heartId, heartSpin);
        rotation.write(petalId, petalSpin);
        glow.set(heartId, pulse * 1.12);
        glow.set(petalId, pulse * 0.78);
        chainField.set(heartId, isBeacon ? Math.max(chainWarm, 0.45) : chainWarm);
        chainField.set(petalId, isBeacon ? Math.max(chainWarm, 0.45) : chainWarm);
      }
      nearest = closestPos ? { position: closestPos, distance: closestDist } : undefined;
      set.flush();
      return found;
    },

    destroy() {
      set.destroy();
      pool.destroy();
    },
  };
}
