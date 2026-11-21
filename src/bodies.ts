import { instances, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import type { TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { FEET, HIP, NEAR, type Stilt, type Stilts } from './stilts.ts';

type V = [number, number, number];
const UP: V = [0, 1, 0];
const ALONG_X: V = [1, 0, 0];
const DOWN: V = [0, -1, 0.001];

/** Terracotta over the body, against the teal shallows, its saddle and tail darker, the head pale bone, the legs and bill near black. */
const CLAY: V = [0.4, 0.15, 0.07];
const SADDLE: V = [0.1, 0.05, 0.03];
const HEAD: V = [0.66, 0.6, 0.5];
const SHANK: V = [0.04, 0.035, 0.03];

/** A thigh's and a shin's length, a neck's two halves, and how thick a leg and a neck are up close. */
const THIGH = 2;
const SHIN = 2.05;
const NECK = 1.25;
const LEG = 0.11;
const THROAT = 0.17;
/** From this far a stilt's legs and neck thicken with distance, so it keeps its outline, by at most this much. */
const THICKEN = 80;
const THICKEST = 4;

/** A ring on the water: how long it lasts and how fast it spreads, in cells a second. */
const RING = { life: 2.4, spread: 1.1, most: 192 };

function vector(out: V, x: number, y: number, z: number) {
  out[0] = x;
  out[1] = y;
  out[2] = z;
  return out;
}

const add = (a: V, b: V, k: number, out: V) => vector(out, a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k);
const mix = (a: V, b: V, t: number, out: V) => vector(out, a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t);
const length = (a: V) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V, magnitude = length(a)) => {
  const l = magnitude || 1;
  return vector(a, a[0] / l, a[1] / l, a[2] / l);
};
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/**
 * Creates the stilts' bodies: fifteen blocks for each, posed from what its stilt does, its legs
 * reaching from the hips to where its feet stand, and the rings its feet and bill leave on the water.
 */
export function create(root: TgpuRoot, stilts: Stilts) {
  const box = meshes.box();
  const torus = meshes.torus({ radius: 0.5, tube: 0.035, ringSegments: 40, tubeSegments: 6 });
  const pool = meshPool.create(root, meshPool.roomFor([box, torus]));
  const cube = pool.add(box);
  const hoop = pool.add(torus);
  const count = stilts.stilts.length;
  const PARTS = 7 + FEET.length * 2;
  const set = instances.create(root, pool, { capacity: count * PARTS });
  const { position, rotation, scale } = set.fields;
  const parts = stilts.stilts.map(() =>
    Array.from({ length: PARTS }, (_, n) => {
      const color = n === 0 ? CLAY : n === 1 || n === 2 ? SADDLE : n === 5 ? HEAD : n === 3 || n === 4 ? CLAY : SHANK;
      return set.add(cube, { scale: 0, color, roughness: 0.85 });
    }),
  );
  const drawn = new Array<boolean>(count).fill(false);

  const ringSet = instances.create(root, pool, { capacity: RING.most });
  const ringFields = ringSet.fields;
  const rings = Array.from({ length: RING.most }, () => ({
    id: ringSet.add(hoop, { scale: 0, color: [0.8, 0.86, 0.9], roughness: 0.4, opacity: 0 }),
    at: [0, 0, 0] as V,
    age: RING.life,
    size: 1,
  }));
  let nextRing = 0;

  const turn = quat.create();
  const tilt = quat.create();
  const spin = quat.create();
  const boneMid: V = [0, 0, 0];
  const jointAlong: V = [0, 0, 0];
  const jointSide: V = [0, 0, 0];
  const middle: V = [0, 0, 0];
  const fwd: V = [0, 0, 0];
  const side: V = [0, 0, 0];
  const shoulders: V = [0, 0, 0];
  const head: V = [0, 0, 0];
  const crook: V = [0, 0, 0];
  const bend: V = [0, 0, 0];
  const point: V = [0, 0, 0];
  const bill: V = [0, 0, 0];
  const hip: V = [0, 0, 0];
  const footAt: V = [0, 0, 0];
  const knee: V = [0, 0, 0];
  type Part = (typeof parts)[number][number];

  function write(id: Part, at: V, spin: ReturnType<typeof quat.create>, x: number, y: number, z: number) {
    position.write(id, at);
    rotation.write(id, spin);
    scale.set(id, x, y, z);
  }

  /** A joint between bones of lengths `a` and `b`: a knee or the crook of a neck. */
  function joint(root: V, tip: V, a: number, b: number, bend: V, out: V) {
    add(tip, root, -1, jointAlong);
    const reach = length(jointAlong);
    const d = Math.min(Math.max(reach, 1e-3), a + b - 1e-3);
    unit(jointAlong, reach);
    const x = (a * a - b * b + d * d) / (2 * d);
    const h = Math.sqrt(Math.max(0, a * a - x * x));
    unit(add(bend, jointAlong, -dot(bend, jointAlong), jointSide));
    add(add(root, jointAlong, x, out), jointSide, h, out);
  }

  /** Writes one block from `from` to `to`, `width` thick. */
  function bone(id: Part, from: V, to: V, width: number) {
    add(to, from, -1, boneMid);
    const reach = length(boneMid);
    quat.rotationTo(UP, unit(boneMid, reach), spin);
    write(id, mix(from, to, 0.5, boneMid), spin, width, reach + width * 0.5, width);
  }

  function pose(stilt: Stilt, i: number, far: number) {
    const ids = parts[i]!;
    const c = Math.cos(stilt.heading);
    const s = Math.sin(stilt.heading);
    vector(fwd, c, 0, s);
    vector(side, -s, 0, c);
    const thick = Math.min(THICKEST, Math.max(1, far / THICKEN));
    const { dip, alarm, fold } = stilt;

    // The hips ride high over the bed, stretch up in alarm, sink as the head goes down and fold onto the water at night
    let hips = stilt.bed + HIP + alarm * 0.25 - dip * 0.45;
    hips += (stilt.water + 0.45 - hips) * fold;
    vector(middle, stilt.x, hips + 0.2, stilt.z);
    quat.fromAxisAngle(UP, -stilt.heading, turn);
    quat.rotateZ(turn, alarm * 0.12 - dip * 0.18, tilt);

    write(ids[0]!, middle, tilt, 1.35, 0.72, 0.62);
    write(ids[1]!, add(add(middle, UP, 0.4, point), fwd, -0.1, point), tilt, 1.05, 0.14, 0.5);
    quat.rotateZ(tilt, 0.5, spin);
    write(ids[2]!, add(add(middle, fwd, -0.85, point), UP, 0.22, point), spin, 0.5, 0.12, 0.24);

    // The neck from the shoulders to the head: raised, raised high in alarm, down to the water, tucked back for the night
    const facing = stilt.heading + stilt.look * 0.6;
    vector(bill, Math.cos(facing), 0, Math.sin(facing));
    add(add(middle, fwd, 0.68, shoulders), UP, 0.18, shoulders);
    add(add(shoulders, bill, 0.55, head), UP, 2.05, head);
    mix(head, add(add(shoulders, bill, 0.2, point), UP, 2.45, point), alarm, head);
    mix(head, vector(point, middle[0] + c * 1.45, stilt.water + 0.72, middle[2] + s * 1.45), dip, head);
    mix(head, add(add(middle, fwd, 0.3, point), UP, 0.75, point), fold, head);
    unit(mix(add(fwd, UP, -2, bend), UP, 0.4 + dip * 0.6, bend));
    joint(shoulders, head, NECK, NECK, bend, crook);
    bone(ids[3]!, shoulders, crook, THROAT * thick);
    bone(ids[4]!, crook, head, THROAT * 0.85 * thick);
    const looking = stilt.heading + stilt.look;
    vector(bill, Math.cos(looking), 0, Math.sin(looking));
    unit(mix(mix(bill, DOWN, dip * 0.92, bill), fwd, fold, bill));
    quat.rotationTo(ALONG_X, bill, spin);
    const broad = Math.min(thick, 1.6);
    write(ids[5]!, add(head, bill, 0.12, point), spin, 0.52 * broad, 0.3 * broad, 0.27 * broad);
    write(ids[6]!, add(head, bill, 0.62, point), spin, 0.62, 0.07 * thick, 0.07 * thick);

    // Each leg from its hip to its foot, the knee bent back
    unit(add(fwd, UP, -0.25 - fold, bend));
    vector(bend, -bend[0], -bend[1], -bend[2]);
    for (let n = 0; n < FEET.length; n++) {
      const [fx, fz] = FEET[n]!;
      const foot = stilt.feet[n]!;
      vector(footAt, foot.x, foot.y, foot.z);
      add(add(add(middle, fwd, fx * 0.8, hip), side, fz * 0.75, hip), UP, -0.22, hip);
      joint(hip, footAt, THIGH, SHIN, bend, knee);
      bone(ids[7 + n * 2]!, hip, knee, LEG * 1.25 * thick);
      bone(ids[8 + n * 2]!, knee, footAt, LEG * thick);
    }
  }

  return {
    renderer: set.renderer(),
    /** The rings on the water, blended over the water's surface. */
    rings: ringSet.renderer({ blend: 'translucent' }),

    /** Starts a ring spreading on the water at a point. */
    ripple(x: number, y: number, z: number, size: number) {
      const ring = rings[nextRing]!;
      nextRing = (nextRing + 1) % RING.most;
      vector(ring.at, x, y + 0.04, z);
      ring.age = 0;
      ring.size = size;
    },

    /** Poses each stilt that moved and spreads the rings, the eye at `eye`. */
    update(dt: number, eye: readonly number[]) {
      for (let i = 0; i < count; i++) {
        const stilt = stilts.stilts[i]!;
        const shown = stilts.shown(i);
        if (shown) {
          const far = Math.hypot(stilt.x - eye[0]!, stilt.z - eye[2]!);
          if (stilt.waited === 0 || far < NEAR) pose(stilt, i, far);
        } else if (drawn[i]) for (const id of parts[i]!) scale.set(id, 0, 0, 0);
        drawn[i] = shown;
      }
      for (const ring of rings) {
        if (ring.age >= RING.life) continue;
        ring.age += dt;
        const left = Math.max(0, 1 - ring.age / RING.life);
        const reach = ring.size * (0.3 + ring.age * RING.spread) * 2;
        ringFields.position.write(ring.id, ring.at);
        if (left > 0) ringFields.scale.set(ring.id, reach, 0.3, reach);
        else ringFields.scale.set(ring.id, 0, 0, 0);
        ringFields.opacity.write(ring.id, 0.5 * left * left);
      }
      set.flush();
      ringSet.flush();
    },

    destroy() {
      set.destroy();
      ringSet.destroy();
      pool.destroy();
    },
  };
}
