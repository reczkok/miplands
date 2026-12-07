import { instances, materials, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';
import { mat4, quat } from 'wgpu-matrix';
import { rolls } from './air.ts';
import type { Box } from '../world/bricks.ts';
import { Kind, SEA } from '../world/cells.ts';
import type { Terrain } from '../terrain/terrain.ts';

/** Each square tries deterministic spots along ridges, canyon floors and landmarks, with at most one wisp */
export const SQUARE = 176;
const AROUND = 5;
const ACROSS = AROUND * 2 + 1;
const SHOWN = ACROSS ** 2;
const TRIES = 12;
/** Radius for comparing a candidate spot to its surroundings */
const RING = 36;

const FLOAT = [36, 70] as const;
const CATCH = 3.2;
const CATCH_GLIDE = 4.4;
const SLIPSTREAM = 14;
const CHAIN_WINDOW = 16;
const BEACON_TIME = 10;
const UPDRAFT = { radius: 18, below: 28, above: 4, rise: 5.5 };

/** Resample coarse terrain inside this distance and keep that placement permanently */
const FIXES = 420;
/** Evict rough samples oldest first. Their deterministic seeds give the same candidates on a retry */
const KEPT = 1024;
/** Fade distance from the edge of the visible squares */
const FADING = 90;
const CLIMB = [
  [4, 0],
  [-4, 0],
  [0, 4],
  [0, -4],
] as const;
const BELOW = [
  [0, 0],
  [2, 0],
  [-2, 0],
  [0, 2],
  [0, -2],
] as const;
/** Invalidation radius includes the terrain ring, four uphill steps and the final ground samples */
const READS = RING + 4 * 4 + 2;

const toM4 = (m: Float32Array) =>
  d.mat4x4f(m[0]!, m[1]!, m[2]!, m[3]!, m[4]!, m[5]!, m[6]!, m[7]!, m[8]!, m[9]!, m[10]!, m[11]!, m[12]!, m[13]!, m[14]!, m[15]!);

const Wisp = instances.define('Wisp', {
  host: { glow: d.f32, part: d.f32, chain: d.f32 },
  material: (pixel) => {
    'use gpu';
    const fresnel = std.pow(1 - std.abs(std.dot(pixel.point.normal, pixel.point.view)), 1.65);
    const core = d.vec3f(1.0, 0.88, 0.56);
    const aqua = std.mix(d.vec3f(0.14, 0.86, 1.0), d.vec3f(1.0, 0.72, 0.24), pixel.instance.chain);
    const petal = std.mix(d.vec3f(0.24, 0.92, 1.0), d.vec3f(1.0, 0.82, 0.36), pixel.instance.chain);
    const shade = std.select(std.mix(core, aqua, 0.28 + 0.72 * fresnel), std.mix(petal, core, fresnel * 0.55), pixel.instance.part > 0.5);
    return materials.glow(shade, pixel.instance.glow * (0.75 + 0.65 * fresnel));
  },
});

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

  /** Fixed samples survive terrain changes. Rough samples wait for the edited map revision before resampling */
  const caught = new Set<string>();
  const fixed = new Map<string, [number, number, number] | undefined>();
  const rough = new Map<string, [number, number, number] | undefined>();
  const stale = new Map<string, number>();

  const floating = new Map<string, [number, number, number]>();
  let time = 0;
  let chain = 0;
  let chainLeft = 0;
  let beaconKey: string | undefined;
  let beaconLeft = 0;
  let nearest: { readonly position: [number, number, number]; readonly distance: number } | undefined;

  const judged = { score: 0, over: 0 };
  function judge(x: number, z: number) {
    const surface = surfaceAt(x, z);
    if (surface === undefined) return undefined;
    const { height, kind } = surface;
    let ring = 0;
    for (let n = 0; n < 8; n++) ring += heightAt(x + Math.cos(n * 0.785) * RING, z + Math.sin(n * 0.785) * RING) ?? height;
    ring /= 8;
    const landmark = kind === Kind.ash || kind === Kind.clay ? 10 : 0;

    const crest = height - ring;
    const sunk = ring - height;
    if (height > SEA + 20 && crest > 5) {
      judged.score = crest + landmark + (height - SEA) * 0.04;
      judged.over = 3;
    } else if (sunk > 16 && height > SEA) {
      judged.score = sunk * 0.9 + landmark;
      judged.over = Math.min(16, sunk * 0.45);
    } else {
      judged.score = landmark;
      judged.over = 8;
    }
    return judged;
  }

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
      if (over === 3) {
        for (let n = 0; n < 4; n++) {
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
    /** Invalidate rough placements when the CPU maps reach this revision */
    forget(box: Box, revision: number) {
      for (let sz = Math.floor((box[2] - READS) / SQUARE); sz <= Math.floor((box[5] - 1 + READS) / SQUARE); sz++) {
        for (let sx = Math.floor((box[0] - READS) / SQUARE); sx <= Math.floor((box[3] - 1 + READS) / SQUARE); sx++) {
          const key = `${sx},${sz}`;
          if (rough.has(key)) stale.set(key, Math.max(stale.get(key) ?? revision, revision));
        }
      }
    },

    get found() {
      return caught.size;
    },
    get chain() {
      return chain;
    },
    get nearest() {
      return nearest;
    },
    get caught(): ReadonlySet<string> {
      return caught;
    },
    recall(keys: Iterable<string>) {
      for (const key of keys) caught.add(key);
    },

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

        if (gliding && dist3 < SLIPSTREAM) {
          const grab = 1 - dist3 / SLIPSTREAM;
          const k = pullEase * (0.35 + 0.65 * grab);
          now[0] += (body[0]! - now[0]) * k;
          now[1] += (bodyY - now[1]) * k;
          now[2] += (body[2]! - now[2]) * k;
        } else {
          for (let i = 0; i < 3; i++) now[i]! += (at[i]! - now[i]!) * ease;
        }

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
