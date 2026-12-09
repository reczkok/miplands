import { instances, materials, meshPool } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Boxes } from '../render/boxes.ts';
import { axisOf, planeOf, type Faces } from '../render/faces.ts';
import { roughnessOf } from '../world/land.ts';
import type { Motes } from './motes.ts';

/**
 * Chunks of bark and wood knocked out of a felled tree's cells: each tumbles, bounces once off
 * the ground or bobs on water, lies a moment and breaks into chips. They wear the bark and rings
 * of the cell they came from, so a breaking trunk reads as the same wood flying apart.
 */

const CAPACITY = 512;
/** Pull in cells per second squared */
const GRAVITY = 26;
/** Share of the landing speed kept by the one bounce, and of the sideways speed and spin */
const BOUNCE = { kept: [0.28, 0.38], slide: 0.55, spin: 0.5, least: 1.6 } as const;
/** Seconds a chunk lies before it breaks up, and seconds it takes to shrink away */
const LIES = [0.55, 1.05] as const;
const SHRINKS = 0.22;
/** Water: the pull back to the surface, its damping, how deep a chunk floats and how long it may drift */
const FLOAT = { spring: 60, damping: 7, sinks: 0.12, drag: 2.2 } as const;
/** Seconds a chunk may fly before it gives up, as one lost off the land */
const FLIES = 6;
/** How fast a lying chunk turns to lie flat on a face */
const SETTLES = 14;
/** Effects per frame at most, so a giant breaking up does not flood the motes */
const MOST = { dust: 3, splash: 2, chips: 4 } as const;
/** Chunks this big or bigger spray a few chips as they go */
const CHIPPED = 0.05;

/** Proportions of a chunky bark block, a split billet and a bark slab, as `[low, high]` per axis */
const SHAPES = [
  [
    [0.38, 0.48],
    [0.38, 0.48],
    [0.38, 0.48],
  ],
  [
    [0.22, 0.28],
    [0.44, 0.58],
    [0.22, 0.28],
  ],
  [
    [0.34, 0.44],
    [0.16, 0.24],
    [0.3, 0.4],
  ],
] as const;

const enum Phase {
  free = 0,
  flying = 1,
  lying = 2,
  breaking = 3,
}

export interface Ground {
  /** Top of the ground in the column holding `x, z`, standing trees left out */
  groundAt(x: number, z: number): number;
  /** The water's surface over a point in water, or undefined in the dry */
  waterAt(x: number, y: number, z: number): number | undefined;
}

export interface Juice {
  readonly motes: Pick<Motes, 'broke' | 'landed' | 'splash'>;
}

export interface Bursting {
  /** Velocity every chunk starts with, in cells per second */
  readonly velocity?: readonly [number, number, number];
  /** Random speed on top in any direction, upward biased */
  readonly scatter?: number;
  /** A point the chunks are flung away from, at `push` cells per second */
  readonly from?: readonly [number, number, number];
  readonly push?: number;
}

const between = ([low, high]: readonly [number, number]) => low + Math.random() * (high - low);

export function create(root: TgpuRoot, { pool, box }: Boxes, faces: Pick<Faces, 'timber'>, ground: Ground, juice: Juice) {
  const { timber } = faces;

  /** `cell` holds the point of the cell whose bark the chunk wears, and its kind */
  const Timber = instances.define('Timber', {
    host: { cell: d.vec4f },
    // Where the vertex sits in the cell it came from, and the direction its face looks, so bark stays on the chunk
    carry: (vertexIndex, instance) => {
      'use gpu';
      const vertex = meshPool.vertexAt(vertexIndex);
      const n = vertex.normal;
      const a = std.abs(n);
      let direction = std.select(d.f32(0), 1, n.x < 0);
      if (a.y >= a.x && a.y >= a.z) direction = std.select(d.f32(2), 3, n.y < 0);
      else if (a.z >= a.x) direction = std.select(d.f32(4), 5, n.z < 0);
      return d.vec4f(instance.cell.xyz + vertex.position * instance.scale, direction);
    },
    material: (pixel) => {
      'use gpu';
      const direction = d.u32(pixel.carried.w + 0.5);
      const uv = planeOf(pixel.carried.xyz, axisOf(direction));
      // Gradients first, while every pixel runs
      const across = std.dpdx(uv);
      const down = std.dpdy(uv);
      const kind = d.u32(pixel.instance.cell.w);
      const cell = pixel.instance.cell.xyz;
      let color = timber.colorOf(kind, direction, std.floor(cell), uv, across, down);
      randf.seed3(cell);
      color *= 1 + (randf.sample() - 0.5) * 0.12;
      const look = materials.matte(color);
      look.roughness = roughnessOf(kind);
      look.occlusion = 0.8;
      return look;
    },
  });

  const set = instances.create(root, pool, { kind: Timber, capacity: CAPACITY });
  // A first row makes the box's draw state, so a burst later makes nothing
  set.remove(set.add(box));
  set.flush();
  const renderer = set.renderer();
  const { position, rotation, scale, cell } = set.fields;
  type Id = ReturnType<typeof set.add>;

  const ids: (Id | undefined)[] = Array.from({ length: CAPACITY }, () => undefined);
  const phase = new Uint8Array(CAPACITY);
  const kinds = new Uint8Array(CAPACITY);
  const p = new Float32Array(CAPACITY * 3);
  const v = new Float32Array(CAPACITY * 3);
  /** Unit quaternion, and spin in radians per second about world axes */
  const q = new Float32Array(CAPACITY * 4);
  const w = new Float32Array(CAPACITY * 3);
  const size = new Float32Array(CAPACITY * 3);
  const age = new Float32Array(CAPACITY);
  /** Seconds left lying, or spent breaking */
  const timer = new Float32Array(CAPACITY);
  const bounced = new Uint8Array(CAPACITY);
  /** The water's surface under a floating chunk, or NaN */
  const floating = new Float32Array(CAPACITY);
  const free: number[] = Array.from({ length: CAPACITY }, (_, n) => CAPACITY - 1 - n);
  let live = 0;
  let born = 0;
  const order = new Float64Array(CAPACITY);
  const spent = { dust: 0, splash: 0, chips: 0 };

  const remove = (n: number) => {
    set.remove(ids[n]!);
    ids[n] = undefined;
    phase[n] = Phase.free;
    free.push(n);
    live--;
  };

  /** The chunk to give up for room: the oldest lying one, or else the oldest */
  const oldest = () => {
    let found = -1;
    let grounded = false;
    for (let n = 0; n < CAPACITY; n++) {
      if (phase[n] === Phase.free) continue;
      const lies = phase[n] !== Phase.flying;
      if (found >= 0 && !(lies && !grounded) && !(lies === grounded && order[n]! < order[found]!)) continue;
      found = n;
      grounded = lies;
    }
    return found;
  };

  /** Half the chunk's height as it is turned now, so its lowest corner rests on what it hits */
  const reachDown = (n: number) => {
    const o = n * 4;
    const x = q[o]!;
    const y = q[o + 1]!;
    const z = q[o + 2]!;
    const s = q[o + 3]!;
    // The world y row of the chunk's rotation
    const rx = 2 * (x * y + s * z);
    const ry = 1 - 2 * (x * x + z * z);
    const rz = 2 * (y * z - s * x);
    return 0.5 * (Math.abs(rx) * size[n * 3]! + Math.abs(ry) * size[n * 3 + 1]! + Math.abs(rz) * size[n * 3 + 2]!);
  };

  /** Writes a quaternion into chunk `n`, normalised */
  const turnTo = (n: number, x: number, y: number, z: number, s: number) => {
    const o = n * 4;
    const length = Math.hypot(x, y, z, s);
    q[o] = x / length;
    q[o + 1] = y / length;
    q[o + 2] = z / length;
    q[o + 3] = s / length;
  };

  /** Turns the chunk by its spin over `dt`: q += (w, 0) q dt / 2 */
  const spin = (n: number, dt: number) => {
    const o = n * 4;
    const x = q[o]!;
    const y = q[o + 1]!;
    const z = q[o + 2]!;
    const s = q[o + 3]!;
    const a = w[n * 3]! * dt * 0.5;
    const b = w[n * 3 + 1]! * dt * 0.5;
    const c = w[n * 3 + 2]! * dt * 0.5;
    turnTo(n, x + a * s + b * z - c * y, y - a * z + b * s + c * x, z + a * y - b * x + c * s, s - a * x - b * y - c * z);
  };

  /** Turns a lying chunk towards lying flat on the face nearest the ground, keeping its heading */
  const settle = (n: number, dt: number) => {
    const o = n * 4;
    const x = q[o]!;
    const y = q[o + 1]!;
    const z = q[o + 2]!;
    const s = q[o + 3]!;
    // The world y row of the rotation says which local axis stands most upright
    const r0 = 2 * (x * y + s * z);
    const r1 = 1 - 2 * (x * x + z * z);
    const r2 = 2 * (y * z - s * x);
    const a0 = Math.abs(r0);
    const a1 = Math.abs(r1);
    const a2 = Math.abs(r2);
    // That axis in the world, pointing up
    let dx: number;
    let dy: number;
    let dz: number;
    if (a0 >= a1 && a0 >= a2) {
      const sign = r0 < 0 ? -1 : 1;
      dx = (1 - 2 * (y * y + z * z)) * sign;
      dy = a0;
      dz = 2 * (x * z - s * y) * sign;
    } else if (a1 >= a2) {
      const sign = r1 < 0 ? -1 : 1;
      dx = 2 * (x * y - s * z) * sign;
      dy = a1;
      dz = 2 * (y * z + s * x) * sign;
    } else {
      const sign = r2 < 0 ? -1 : 1;
      dx = 2 * (x * z + s * y) * sign;
      dy = a2;
      dz = (1 - 2 * (x * x + y * y)) * sign;
    }
    // The shortest turn from that axis to straight up, about (d × up), as a half-angle quaternion
    const length = Math.hypot(dz, dx, 1 + dy);
    if (length < 1e-5) return;
    const cx = -dz / length;
    const cz = dx / length;
    const cs = (1 + dy) / length;
    // Eased towards that turn applied on top of the chunk's own
    const k = 1 - Math.exp(-SETTLES * dt);
    const tx = cs * x + cx * s - cz * y;
    const ty = cs * y - cx * z + cz * x;
    const tz = cs * z + cx * y + cz * s;
    const ts = cs * s - cx * x - cz * z;
    turnTo(n, x + (tx - x) * k, y + (ty - y) * k, z + (tz - z) * k, s + (ts - s) * k);
  };

  /** Starts a chunk lying where it came to rest */
  const lie = (n: number) => {
    phase[n] = Phase.lying;
    timer[n] = between(LIES);
    v[n * 3] = v[n * 3 + 1] = v[n * 3 + 2] = 0;
    w[n * 3] = w[n * 3 + 1] = w[n * 3 + 2] = 0;
  };

  const land = (n: number, top: number, down: number) => {
    const at = n * 3;
    const falling = -v[at + 1]!;
    p[at + 1] = top + down;
    if (bounced[n] || falling < BOUNCE.least) return lie(n);
    bounced[n] = 1;
    v[at + 1] = falling * between(BOUNCE.kept);
    v[at] = v[at]! * BOUNCE.slide;
    v[at + 2] = v[at + 2]! * BOUNCE.slide;
    for (let k = 0; k < 3; k++) w[at + k] = w[at + k]! * BOUNCE.spin;
    if (spent.dust++ < MOST.dust) juice.motes.landed([p[at]!, top, p[at + 2]!], Math.max(4.5, falling), kinds[n]!);
  };

  const fly = (n: number, dt: number) => {
    const at = n * 3;
    age[n] = age[n]! + dt;
    if (age[n]! > FLIES) return remove(n);
    v[at + 1] = v[at + 1]! - GRAVITY * dt;
    for (let k = 0; k < 3; k++) p[at + k] = p[at + k]! + v[at + k]! * dt;
    spin(n, dt);
    if (v[at + 1]! > 0) return;
    const down = reachDown(n);
    const bottom = p[at + 1]! - down;
    const top = ground.groundAt(Math.floor(p[at]!), Math.floor(p[at + 2]!));
    if (bottom <= top) return land(n, top, down);
    const water = ground.waterAt(p[at]!, bottom, p[at + 2]!);
    if (water === undefined) return;
    if (spent.splash++ < MOST.splash) juice.motes.splash([p[at]!, water, p[at + 2]!], Math.max(4, -v[at + 1]!));
    floating[n] = water;
    v[at + 1] = v[at + 1]! * 0.3;
    lie(n);
    // Afloat it keeps drifting a little and turning
    v[at] = v[at]! * 0.25;
    v[at + 2] = v[at + 2]! * 0.25;
    timer[n] = between(LIES) + 0.25;
  };

  /** A lying chunk turns flat, or bobs and drifts on water, until it breaks up */
  const rest = (n: number, dt: number) => {
    const at = n * 3;
    settle(n, dt);
    const down = reachDown(n);
    const water = floating[n]!;
    if (Number.isNaN(water)) p[at + 1] = ground.groundAt(Math.floor(p[at]!), Math.floor(p[at + 2]!)) + down;
    else {
      const sag = water - FLOAT.sinks + down - p[at + 1]!;
      v[at + 1] = v[at + 1]! + (sag * FLOAT.spring - v[at + 1]! * FLOAT.damping) * dt;
      const drag = Math.exp(-FLOAT.drag * dt);
      v[at] = v[at]! * drag;
      v[at + 2] = v[at + 2]! * drag;
      for (let k = 0; k < 3; k++) p[at + k] = p[at + k]! + v[at + k]! * dt;
    }
    timer[n] = timer[n]! - dt;
    if (timer[n]! > 0) return;
    phase[n] = Phase.breaking;
    timer[n] = 0;
    const big = size[at]! * size[at + 1]! * size[at + 2]! >= CHIPPED;
    if (big && spent.chips++ < MOST.chips) juice.motes.broke(p[at]! - 0.5, p[at + 1]! - 0.5, p[at + 2]! - 0.5, kinds[n]!, 2);
  };

  const shrink = (n: number, dt: number) => {
    timer[n] = timer[n]! + dt;
    if (timer[n]! >= SHRINKS) return remove(n);
    const t = timer[n]! / SHRINKS;
    const kept = 1 - t * t * (3 - 2 * t);
    const at = n * 3;
    scale.set(ids[n]!, size[at]! * kept, size[at + 1]! * kept, size[at + 2]! * kept);
  };

  return {
    renderer,

    get active() {
      return live > 0;
    },

    /** Whether any chunk lies within `radius` of column `x, z` */
    near(x: number, z: number, radius: number) {
      if (live === 0) return false;
      for (let n = 0; n < CAPACITY; n++) {
        if (phase[n] !== Phase.free && Math.hypot(p[n * 3]! - x, p[n * 3 + 2]! - z) < radius) return true;
      }
      return false;
    },

    /**
     * Knocks `count` chunks of `kind`'s bark or wood out of cell `x, y, z`, tumbling up and out,
     * flung with `options.velocity` and away from `options.from`
     */
    burst(x: number, y: number, z: number, kind: number, count: number, options: Bursting = {}) {
      const scatter = options.scatter ?? 2.4;
      const push = options.push ?? 2.5;
      for (let k = 0; k < count; k++) {
        if (free.length === 0) remove(oldest());
        const n = free.pop()!;
        const at = n * 3;
        const shape = SHAPES[Math.floor(Math.random() * SHAPES.length)]!;
        for (let a = 0; a < 3; a++) size[at + a] = between(shape[a]!);
        // Somewhere in the cell, wearing the bark of that spot
        const px = x + 0.5 + (Math.random() - 0.5) * 0.6;
        const py = y + 0.5 + (Math.random() - 0.5) * 0.6;
        const pz = z + 0.5 + (Math.random() - 0.5) * 0.6;
        p[at] = px;
        p[at + 1] = py;
        p[at + 2] = pz;
        let vx = options.velocity?.[0] ?? 0;
        let vy = options.velocity?.[1] ?? 0;
        let vz = options.velocity?.[2] ?? 0;
        if (options.from) {
          const fx = px - options.from[0];
          const fz = pz - options.from[2];
          const away = Math.hypot(fx, fz);
          const turn = Math.random() * Math.PI * 2;
          const speed = push * (0.6 + Math.random() * 0.8);
          vx += (away > 0.05 ? fx / away : Math.cos(turn)) * speed;
          vz += (away > 0.05 ? fz / away : Math.sin(turn)) * speed;
        }
        v[at] = vx + (Math.random() * 2 - 1) * scatter;
        v[at + 1] = vy + (0.35 + Math.random() * 0.9) * scatter;
        v[at + 2] = vz + (Math.random() * 2 - 1) * scatter;
        // Any way up, spinning fast
        const u1 = Math.random();
        const u2 = Math.random();
        const u3 = Math.random();
        const r1 = Math.sqrt(1 - u1);
        const r2 = Math.sqrt(u1);
        const o = n * 4;
        turnTo(
          n,
          r1 * Math.sin(2 * Math.PI * u2),
          r1 * Math.cos(2 * Math.PI * u2),
          r2 * Math.sin(2 * Math.PI * u3),
          r2 * Math.cos(2 * Math.PI * u3),
        );
        for (let a = 0; a < 3; a++) w[at + a] = (Math.random() * 2 - 1) * 11;
        age[n] = 0;
        bounced[n] = 0;
        floating[n] = Number.NaN;
        kinds[n] = kind;
        phase[n] = Phase.flying;
        order[n] = born++;
        const id = set.add(box);
        ids[n] = id;
        scale.set(id, size[at]!, size[at + 1]!, size[at + 2]!);
        cell.set(id, px, py, pz, kind);
        position.set(id, px, py, pz);
        rotation.set(id, q[o]!, q[o + 1]!, q[o + 2]!, q[o + 3]!);
        live++;
      }
    },

    /** Steps every chunk and uploads them, before the frame draws them */
    update(dt: number) {
      spent.dust = spent.splash = spent.chips = 0;
      if (live > 0 && dt > 0) {
        for (let n = 0; n < CAPACITY; n++) {
          const now = phase[n];
          if (now === Phase.free) continue;
          if (now === Phase.flying) fly(n, dt);
          else if (now === Phase.lying) rest(n, dt);
          else shrink(n, dt);
          if (phase[n] === Phase.free) continue;
          const id = ids[n]!;
          position.set(id, p[n * 3]!, p[n * 3 + 1]!, p[n * 3 + 2]!);
          rotation.set(id, q[n * 4]!, q[n * 4 + 1]!, q[n * 4 + 2]!, q[n * 4 + 3]!);
        }
      }
      set.flush();
    },

    destroy() {
      set.destroy();
    },
  };
}

export type Chunks = ReturnType<typeof create>;
