import { instances, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import type { TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { FEET, HIP, NEAR, type Stilt, type Stilts } from './stilts.ts';

type V = [number, number, number];
const UP: V = [0, 1, 0];
const ALONG_X: V = [1, 0, 0];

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

const add = (a: readonly number[], b: readonly number[], k = 1): V => [a[0]! + b[0]! * k, a[1]! + b[1]! * k, a[2]! + b[2]! * k];
const mix = (a: readonly number[], b: readonly number[], t: number): V => [a[0]! + (b[0]! - a[0]!) * t, a[1]! + (b[1]! - a[1]!) * t, a[2]! + (b[2]! - a[2]!) * t];
const length = (a: readonly number[]) => Math.hypot(a[0]!, a[1]!, a[2]!);
const unit = (a: readonly number[], magnitude = length(a)): V => {
  const l = magnitude || 1;
  return [a[0]! / l, a[1]! / l, a[2]! / l];
};
const dot = (a: readonly number[], b: readonly number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;

/**
 * The joint between two bones from `root` to `tip`, `a` and `b` long, bent towards `bend`: a
 * stilt's knee, which bends back, or the crook of its neck.
 */
function joint(root: V, tip: V, a: number, b: number, bend: V): V {
  const towards = add(tip, root, -1);
  const reach = length(towards);
  const d = Math.min(Math.max(reach, 1e-3), a + b - 1e-3);
  const along = unit(towards, reach);
  const x = (a * a - b * b + d * d) / (2 * d);
  const h = Math.sqrt(Math.max(0, a * a - x * x));
  const side = unit(add(bend, along, -dot(bend, along)));
  return add(add(root, along, x), side, h);
}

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
  const parts = stilts.stilts.map(() =>
    Array.from({ length: PARTS }, (_, n) => {
      const color = n === 0 ? CLAY : n === 1 || n === 2 ? SADDLE : n === 5 ? HEAD : n === 3 || n === 4 ? CLAY : SHANK;
      return set.add(cube, { scale: 0, color, roughness: 0.85 });
    }),
  );
  const drawn = new Array<boolean>(count).fill(false);

  const ringSet = instances.create(root, pool, { capacity: RING.most });
  const rings = Array.from({ length: RING.most }, () => ({
    id: ringSet.add(hoop, { scale: 0, color: [0.8, 0.86, 0.9], roughness: 0.4, opacity: 0 }),
    at: [0, 0, 0] as V,
    age: RING.life,
    size: 1,
  }));
  let nextRing = 0;

  const turn = quat.create();
  const tilt = quat.create();
  type Part = (typeof parts)[number][number];

  /** Writes one block from `from` to `to`, `width` thick. */
  function bone(id: Part, from: V, to: V, width: number) {
    const along = add(to, from, -1);
    const reach = length(along);
    set.write(id, {
      position: mix(from, to, 0.5),
      rotation: quat.rotationTo(UP, unit(along, reach), quat.create()),
      scale: [width, reach + width * 0.5, width],
    });
  }

  function pose(stilt: Stilt, i: number, far: number) {
    const ids = parts[i]!;
    const [c, s] = [Math.cos(stilt.heading), Math.sin(stilt.heading)];
    const fwd: V = [c, 0, s];
    const side: V = [-s, 0, c];
    const thick = Math.min(THICKEST, Math.max(1, far / THICKEN));
    const { dip, alarm, fold } = stilt;

    // The hips ride high over the bed, stretch up in alarm, sink as the head goes down and fold onto the water at night
    let hips = stilt.bed + HIP + alarm * 0.25 - dip * 0.45;
    hips += (stilt.water + 0.45 - hips) * fold;
    const middle: V = [stilt.x, hips + 0.2, stilt.z];
    quat.fromAxisAngle(UP, -stilt.heading, turn);
    quat.rotateZ(turn, alarm * 0.12 - dip * 0.18, tilt);

    set.write(ids[0], { position: middle, rotation: tilt, scale: [1.35, 0.72, 0.62] });
    set.write(ids[1], { position: add(add(middle, UP, 0.4), fwd, -0.1), rotation: tilt, scale: [1.05, 0.14, 0.5] });
    const tail = quat.rotateZ(tilt, 0.5, quat.create());
    set.write(ids[2], { position: add(add(middle, fwd, -0.85), UP, 0.22), rotation: tail, scale: [0.5, 0.12, 0.24] });

    // The neck from the shoulders to the head: raised, raised high in alarm, down to the water, tucked back for the night
    const facing: V = [Math.cos(stilt.heading + stilt.look * 0.6), 0, Math.sin(stilt.heading + stilt.look * 0.6)];
    const shoulders = add(add(middle, fwd, 0.68), UP, 0.18);
    let head = add(add(shoulders, facing, 0.55), UP, 2.05);
    head = mix(head, add(add(shoulders, facing, 0.2), UP, 2.45), alarm);
    head = mix(head, [middle[0] + c * 1.45, stilt.water + 0.72, middle[2] + s * 1.45], dip);
    head = mix(head, add(add(middle, fwd, 0.3), UP, 0.75), fold);
    const crook = joint(shoulders, head, NECK, NECK, unit(mix(add(fwd, UP, -2), UP, 0.4 + dip * 0.6)));
    bone(ids[3]!, shoulders, crook, THROAT * thick);
    bone(ids[4]!, crook, head, THROAT * 0.85 * thick);
    const looking: V = [Math.cos(stilt.heading + stilt.look), 0, Math.sin(stilt.heading + stilt.look)];
    const bill = unit(mix(mix(looking, [0, -1, 0.001], dip * 0.92), fwd, fold));
    const aim = quat.rotationTo(ALONG_X, bill, quat.create());
    set.write(ids[5], { position: add(head, bill, 0.12), rotation: aim, scale: [0.52, 0.3, 0.27].map((v) => v * Math.min(thick, 1.6)) as V });
    set.write(ids[6], { position: add(head, bill, 0.62), rotation: aim, scale: [0.62, 0.07 * thick, 0.07 * thick] });

    // Each leg from its hip to its foot, the knee bent back
    FEET.forEach(([fx, fz], n) => {
      const foot = stilt.feet[n]!;
      const hip = add(add(add(middle, fwd, fx * 0.8), side, fz * 0.75), UP, -0.22);
      const knee = joint(hip, [foot.x, foot.y, foot.z], THIGH, SHIN, unit(add(fwd, UP, -0.25 - fold)).map((v) => -v) as V);
      bone(ids[7 + n * 2]!, hip, knee, LEG * 1.25 * thick);
      bone(ids[8 + n * 2]!, knee, [foot.x, foot.y, foot.z], LEG * thick);
    });
  }

  return {
    renderer: set.renderer(),
    /** The rings on the water, blended over the water's surface. */
    rings: ringSet.renderer({ blend: 'translucent' }),

    /** Starts a ring spreading on the water at a point. */
    ripple(x: number, y: number, z: number, size: number) {
      const ring = rings[nextRing]!;
      nextRing = (nextRing + 1) % RING.most;
      Object.assign(ring, { at: [x, y + 0.04, z], age: 0, size });
    },

    /** Poses each stilt that moved and spreads the rings, the eye at `eye`. */
    update(dt: number, eye: readonly number[]) {
      stilts.stilts.forEach((stilt, i) => {
        const shown = stilts.shown(i);
        if (shown) {
          const far = Math.hypot(stilt.x - eye[0]!, stilt.z - eye[2]!);
          if (stilt.waited === 0 || far < NEAR) pose(stilt, i, far);
        } else if (drawn[i]) for (const id of parts[i]!) set.write(id, { scale: 0 });
        drawn[i] = shown;
      });
      for (const ring of rings) {
        if (ring.age >= RING.life) continue;
        ring.age += dt;
        const left = Math.max(0, 1 - ring.age / RING.life);
        const reach = ring.size * (0.3 + ring.age * RING.spread) * 2;
        ringSet.write(ring.id, { position: ring.at, scale: left > 0 ? [reach, 0.3, reach] : 0, opacity: 0.5 * left * left });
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
