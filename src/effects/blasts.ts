import { Mode, type Shape, stampIndex } from '../world/blocks.ts';
import { Kind } from '../world/cells.ts';

/** Cells per second squared */
export const GRAVITY = 22;
/** Fuse seconds for a placed charge, and for a thrown one once it lands */
const FUSE = 2.2;
const LANDED = 0.55;
/** Throw speed, plus the boost at full charge hold */
const THROW = 17;
const THROW_BOOST = 14;
/** Restitution off floors and walls, tangential damping, settle speed and max bounces */
const BOUNCE = { floor: 0.44, wall: 0.52, friction: 0.72, settle: 3.2, max: 3 };
/** Big charges burn this long once at rest, or burst at once on landing faster than `IMPACT` */
const HEAVY_FUSE = 4.2;
export const IMPACT = 34;

/** Deterministic seeded sequence in [0, 1) */
export function sequence(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), state | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Deterministic per-cell value in [0, 1) */
function cellNoise(x: number, y: number, z: number, seed: number) {
  let h = Math.imul(x, 0x27d4eb2d) ^ Math.imul(y, 0x165667b1) ^ Math.imul(z, 0x9e3779b1) ^ seed;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/**
 * One stamp per `stamps` entry over a box around `centre`; `which` maps a cell's offset to a stamp
 * index or -1. Yields after each layer so large shapes spread over several frames
 */
function* shapesOf(
  centre: readonly number[],
  [reach, down, up]: readonly [reach: number, down: number, up: number],
  stamps: readonly (readonly [kind: number, mode: number])[],
  which: (dx: number, dy: number, dz: number) => number,
): Generator<void, Shape[]> {
  const min = [Math.floor(centre[0]!) - reach, Math.floor(centre[1]!) - down, Math.floor(centre[2]!) - reach] as [number, number, number];
  const side = reach * 2 + 1;
  const tall = down + up + 1;
  const bits = stamps.map(() => new Uint32Array(Math.ceil((side * side * tall) / 32)));
  for (let y = 0; y < tall; y++) {
    for (let z = 0; z < side; z++) {
      for (let x = 0; x < side; x++) {
        const marked = which(min[0] + x + 0.5 - centre[0]!, min[1] + y + 0.5 - centre[1]!, min[2] + z + 0.5 - centre[2]!);
        if (marked < 0) continue;
        const bit = stampIndex(x, y, z, side, side);
        bits[marked]![bit >> 5]! |= 1 << (bit & 31);
      }
    }
    yield;
  }
  return stamps.map(([kind, mode], n) => ({ min, size: [side, tall, side], kind, mode, bits: bits[n]! }));
}

/** `bowl` and `pushes` are in radii; `below` and `above` stretch distance vertically; `rind` is scorched rock depth */
interface Form {
  readonly bowl: number;
  readonly lobes: number;
  readonly pushes: readonly [least: number, most: number];
  readonly below: number;
  readonly above: number;
  readonly rind: number;
  /** Open craters rise straight through all the land above the burst */
  readonly open?: boolean;
}
const CHARGE: Form = { bowl: 0.8, lobes: 5, pushes: [0.1, 0.3], below: 1.45, above: 0.85, rind: 1.4 };
export const HEAVY: Form = { bowl: 0.88, lobes: 7, pushes: [0.04, 0.1], below: 2.1, above: 1.3, rind: 2.5, open: true };

/** Fibonacci sphere directions used to bound lobe pushes */
const WAYS = Array.from({ length: 2048 }, (_, n) => {
  const y = 1 - (2 * n + 1) / 2048;
  const [across, turn] = [Math.sqrt(1 - y * y), n * Math.PI * (3 - Math.sqrt(5))];
  return [across * Math.cos(turn), y, across * Math.sin(turn)] as const;
});

/** Conservative bound on the total lobe push: the max over `WAYS` plus a tenth of all weight for directions between */
function pushedMost(lobes: readonly (readonly [number, number, number, number])[]) {
  let most = 0;
  for (const [x, y, z] of WAYS) {
    let push = 0;
    for (const [wx, wy, wz, weight] of lobes) push += weight * Math.max(0, x * wx + y * wy + z * wz) ** 3;
    most = Math.max(most, push);
  }
  return Math.min(
    most + 0.1 * lobes.reduce((sum, lobe) => sum + lobe[3], 0),
    lobes.reduce((sum, lobe) => sum + lobe[3], 0),
  );
}

/** A lobed, ragged bowl lined with a scorched rind, yielded a layer per step for `blocks.stamp` */
export function crater(at: readonly number[], radius: number, seed: number, form: Form = CHARGE) {
  const next = sequence(seed);
  const [least, most] = form.pushes;
  const lobes = Array.from({ length: form.lobes }, () => {
    const [a, b] = [next() * Math.PI * 2, Math.acos(next() * 2 - 1)];
    return [Math.sin(b) * Math.cos(a), Math.cos(b), Math.sin(b) * Math.sin(a), least + (most - least) * next()] as const;
  });
  const farthest = radius * (form.bowl + pushedMost(lobes)) + form.rind + 0.6;
  const box = [Math.ceil(farthest), Math.ceil(farthest / form.below), Math.ceil(farthest / form.above)] as const;
  return shapesOf(
    at,
    box,
    [
      [Kind.air, form.open ? Mode.open : Mode.all],
      [Kind.ash, Mode.coat],
    ],
    (dx, high, dz) => {
      // Open craters never roof over, keeping their burst-level width all the way up
      const dy = form.open ? Math.min(high, 0) : high;
      const squash = dy * (dy < 0 ? form.below : form.above);
      const away = Math.sqrt(dx * dx + squash * squash + dz * dz);
      if (away > farthest) return -1;
      // Inside the narrowest possible bowl regardless of lobes and ragged edge
      if (away < radius * form.bowl - 0.6) return 0;
      const length = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
      let bowl = form.bowl;
      for (const [wx, wy, wz, weight] of lobes) bowl += weight * Math.max(0, (dx * wx + dy * wy + dz * wz) / length) ** 3;
      const edge = radius * bowl;
      const ragged = (cellNoise(Math.floor(at[0]! + dx), Math.floor(at[1]! + dy), Math.floor(at[2]! + dz), seed) - 0.5) * 1.2;
      if (away < edge + ragged) return 0;
      return away < edge + form.rind ? 1 : -1;
    },
  );
}

interface World {
  solid(x: number, y: number, z: number): boolean;
}

/** Big charges never burst in the air */
export interface Charge {
  position: number[];
  velocity: number[];
  fuse: number;
  resting: boolean;
  radius: number;
  big: boolean;
  bounces: number;
}

export function create(
  world: World,
  burst: (charge: Readonly<Charge>) => void,
  onBounce?: (charge: Readonly<Charge>, speed: number) => void,
) {
  const charges: Charge[] = [];
  /** Steps a flight under gravity, or returns undefined on hitting a solid cell */
  const flown = (position: readonly number[], velocity: number[], dt: number) => {
    velocity[1]! -= GRAVITY * dt;
    const next = position.map((along, n) => along + velocity[n]! * dt);
    return world.solid(Math.floor(next[0]!), Math.floor(next[1]!), Math.floor(next[2]!)) ? undefined : next;
  };

  return {
    get burning(): readonly Readonly<Charge>[] {
      return charges;
    },

    /** `power` is the charge-up hold in [0, 1] */
    throw(from: readonly number[], direction: readonly number[], radius = 6, power = 0) {
      const speed = THROW + THROW_BOOST * Math.min(1, Math.max(0, power));
      charges.push({
        position: [...from],
        velocity: direction.map((v, n) => v * speed + (n === 1 ? 4 + 2.5 * power : 0)),
        fuse: 4.5,
        resting: false,
        radius,
        big: false,
        bounces: 0,
      });
    },

    /** Throws a big charge on top of the thrower's `carried` velocity */
    heave(from: readonly number[], direction: readonly number[], carried: readonly number[], radius: number) {
      const charge: Charge = {
        position: [...from],
        velocity: direction.map((v, n) => v * THROW + carried[n]! + (n === 1 ? 4 : 0)),
        fuse: HEAVY_FUSE,
        resting: false,
        radius,
        big: true,
        bounces: 0,
      };
      charges.push(charge);
      return charge as Readonly<Charge>;
    },

    /** Predicts the landing point by stepping the flight as frames would, or undefined past `seconds` */
    landing(charge: Readonly<Charge>, dt = 1 / 60, seconds = 2): readonly number[] | undefined {
      if (charge.resting) return charge.position;
      let position: readonly number[] = charge.position;
      const velocity = [...charge.velocity];
      for (let n = 0; n * dt < seconds; n++) {
        const next = flown(position, velocity, dt);
        if (!next) return position;
        position = next;
      }
      return undefined;
    },

    place(x: number, y: number, z: number, radius = 8) {
      charges.push({
        position: [x + 0.5, y + 0.15, z + 0.5],
        velocity: [0, 0, 0],
        fuse: FUSE,
        resting: true,
        radius,
        big: false,
        bounces: 0,
      });
    },

    /** Chain-triggers nearby charges in a staggered ripple and knocks small ones loose */
    trigger(at: readonly number[], radius: number) {
      const reach = radius * 2.4;
      for (const charge of charges) {
        const dx = charge.position[0]! - at[0]!;
        const dy = charge.position[1]! - at[1]!;
        const dz = charge.position[2]! - at[2]!;
        const dist = Math.hypot(dx, dy, dz);
        if (dist > reach) continue;
        const delay = 0.1 + 0.16 * (dist / Math.max(reach, 1));
        charge.fuse = Math.min(charge.fuse, delay);
        if (!charge.big && dist > 0.2) {
          const knock = 9 * (1 - dist / reach);
          charge.resting = false;
          charge.bounces = Math.max(charge.bounces, BOUNCE.max - 1);
          charge.velocity[0] = (charge.velocity[0] ?? 0) + (dx / dist) * knock;
          charge.velocity[1] = Math.max(charge.velocity[1] ?? 0, 3.5 + knock * 0.45);
          charge.velocity[2] = (charge.velocity[2] ?? 0) + (dz / dist) * knock;
        }
      }
    },

    update(dt: number) {
      for (let n = charges.length - 1; n >= 0; n--) {
        const charge = charges[n]!;
        if (!charge.big || charge.resting) charge.fuse -= dt;
        if (!charge.resting) {
          if (charge.big) {
            const next = flown(charge.position, charge.velocity, dt);
            if (!next) {
              charge.resting = true;
              if (Math.hypot(...charge.velocity) > IMPACT) charge.fuse = 0;
            } else charge.position = next;
          } else {
            charge.velocity[1]! -= GRAVITY * dt;
            const prev = charge.position;
            const pos = [prev[0]!, prev[1]!, prev[2]!];
            let hitAxis = -1;
            let hitSpeed = 0;
            for (const axis of [0, 2, 1] as const) {
              const cand = pos[axis]! + charge.velocity[axis]! * dt;
              const cx = Math.floor(axis === 0 ? cand : pos[0]!);
              const cy = Math.floor(axis === 1 ? cand : pos[1]!);
              const cz = Math.floor(axis === 2 ? cand : pos[2]!);
              if (world.solid(cx, cy, cz)) {
                hitAxis = axis;
                hitSpeed = Math.max(hitSpeed, Math.abs(charge.velocity[axis]!));
                const rest = axis === 1 ? BOUNCE.floor : BOUNCE.wall;
                charge.velocity[axis] = -charge.velocity[axis]! * rest;
                for (let other = 0; other < 3; other++) if (other !== axis) charge.velocity[other]! *= BOUNCE.friction;
              } else {
                pos[axis] = cand;
              }
            }
            charge.position = pos;
            if (hitAxis >= 0) {
              charge.bounces++;
              onBounce?.(charge, hitSpeed);
              const floorRest = hitAxis === 1 && Math.abs(charge.velocity[1]!) < BOUNCE.settle;
              if (floorRest || charge.bounces >= BOUNCE.max) {
                charge.resting = true;
                charge.velocity.fill(0);
                charge.fuse = Math.min(charge.fuse, LANDED);
              }
            }
          }
        }
        if (charge.fuse <= 0) {
          charges.splice(n, 1);
          burst(charge);
        }
      }
    },
  };
}
