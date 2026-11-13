import { Mode, type Shape } from './blocks.ts';
import { Kind } from './cells.ts';

/** A charge's pull down, in cells a second squared, and how long one placed burns. */
const GRAVITY = 22;
const FUSE = 2.2;
/** How long a thrown charge burns after it lands, and how hard it is thrown. */
const LANDED = 0.35;
const THROW = 17;

/** Numbers from 0 to 1 that follow from a seed, the same each time. */
export function sequence(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), state | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A number from 0 to 1 for a cell, the same each time for the same seed. */
function cellNoise(x: number, y: number, z: number, seed: number) {
  let h = Math.imul(x, 0x27d4eb2d) ^ Math.imul(y, 0x165667b1) ^ Math.imul(z, 0x9e3779b1) ^ seed;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/**
 * Stamps of the cells in a box around `centre`, one to each kind and mode in `stamps`: `which`
 * tells, from a cell's offset from the centre, which stamp marks it, or -1 for none. Yields after
 * each layer, so a large one can be shaped over several frames.
 */
function* shapesOf(
  centre: readonly number[],
  reach: number,
  stamps: readonly (readonly [kind: number, mode: number])[],
  which: (dx: number, dy: number, dz: number) => number,
): Generator<void, Shape[]> {
  const min = centre.map((along) => Math.floor(along) - reach) as [number, number, number];
  const side = reach * 2 + 1;
  const bits = stamps.map(() => new Uint32Array(Math.ceil(side ** 3 / 32)));
  for (let y = 0; y < side; y++) {
    for (let z = 0; z < side; z++) {
      for (let x = 0; x < side; x++) {
        const marked = which(min[0] + x + 0.5 - centre[0]!, min[1] + y + 0.5 - centre[1]!, min[2] + z + 0.5 - centre[2]!);
        if (marked < 0) continue;
        const bit = x + side * (z + side * y);
        bits[marked]![bit >> 5]! |= 1 << (bit & 31);
      }
    }
    yield;
  }
  return stamps.map(([kind, mode], n) => ({ min, size: [side, side, side], kind, mode, bits: bits[n]! }));
}

/**
 * The crater a charge blasts at a point: a bowl wider than it is deep, pushed out in a few lobes
 * and ragged at its edge, then a rind of scorched rock lining what it leaves. Shaped a layer a
 * step, as `blocks.stamp` takes it.
 */
export function crater(at: readonly number[], radius: number, seed: number) {
  const next = sequence(seed);
  const lobes = Array.from({ length: 5 }, () => {
    const [a, b] = [next() * Math.PI * 2, Math.acos(next() * 2 - 1)];
    return [Math.sin(b) * Math.cos(a), Math.cos(b), Math.sin(b) * Math.sin(a), 0.1 + 0.2 * next()] as const;
  });
  /** The farthest the bowl reaches along any way, past which no cell is looked at closely. */
  const farthest = radius * (0.8 + lobes.reduce((sum, lobe) => sum + lobe[3], 0)) + 1.4 + 0.6;
  const reach = Math.ceil(farthest / 0.85);
  return shapesOf(at, reach, [[Kind.air, Mode.all], [Kind.ash, Mode.coat]], (dx, dy, dz) => {
    // How far a cell lies, its depth counting more, and how far the bowl reaches its way
    const squash = dy * (dy < 0 ? 1.45 : 0.85);
    const away = Math.sqrt(dx * dx + squash * squash + dz * dz);
    if (away > farthest) return -1;
    // Inside the narrowest the bowl can be, however its lobes and edge fall
    if (away < radius * 0.8 - 0.6) return 0;
    const length = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
    let bowl = 0.8;
    for (const [wx, wy, wz, weight] of lobes) bowl += weight * Math.max(0, (dx * wx + dy * wy + dz * wz) / length) ** 3;
    const edge = radius * bowl;
    const ragged = (cellNoise(Math.floor(at[0]! + dx), Math.floor(at[1]! + dy), Math.floor(at[2]! + dz), seed) - 0.5) * 1.2;
    if (away < edge + ragged) return 0;
    return away < edge + 1.4 ? 1 : -1;
  });
}

/** Shapes stamps at once. */
function shaped(shaping: Generator<void, Shape[]>) {
  for (;;) {
    const step = shaping.next();
    if (step.done) return step.value;
  }
}

/** A mound of `kind` raised on the ground at a point, a dome that fills only the air. */
export function mound(at: readonly number[], radius: number, kind: number): Shape {
  const [shape] = shaped(shapesOf(at, Math.ceil(radius) + 1, [[kind, Mode.fill]], (dx, dy, dz) =>
    dy > -radius * 0.6 && Math.sqrt(dx * dx + dy * dy * 2.56 + dz * dz) < radius ? 0 : -1,
  ));
  return shape!;
}

export interface World {
  solid(x: number, y: number, z: number): boolean;
}

/** A charge on its way or burning where it came to rest. */
interface Charge {
  position: number[];
  velocity: number[];
  fuse: number;
  thrown: boolean;
  resting: boolean;
  radius: number;
}

/**
 * Creates the charges: thrown along a direction to burst soon after they land, or set down to
 * burst after a fuse. `burst` takes each where it goes off.
 */
export function create(world: World, burst: (at: readonly number[], radius: number) => void) {
  const charges: Charge[] = [];

  return {
    /** The charges burning, for the fizz of their fuses. */
    get burning(): readonly { readonly position: readonly number[] }[] {
      return charges;
    },

    /** Throws a charge from a point along a direction. */
    throw(from: readonly number[], direction: readonly number[], radius = 6) {
      charges.push({ position: [...from], velocity: direction.map((v, n) => v * THROW + (n === 1 ? 4 : 0)), fuse: 4, thrown: true, resting: false, radius });
    },

    /** Sets a charge down on a cell's top. */
    place(x: number, y: number, z: number, radius = 8) {
      charges.push({ position: [x + 0.5, y + 0.15, z + 0.5], velocity: [0, 0, 0], fuse: FUSE, thrown: false, resting: true, radius });
    },

    update(dt: number) {
      for (let n = charges.length - 1; n >= 0; n--) {
        const charge = charges[n]!;
        charge.fuse -= dt;
        if (!charge.resting) {
          charge.velocity[1]! -= GRAVITY * dt;
          const next = charge.position.map((along, n) => along + charge.velocity[n]! * dt);
          if (world.solid(Math.floor(next[0]!), Math.floor(next[1]!), Math.floor(next[2]!))) {
            charge.resting = true;
            if (charge.thrown) charge.fuse = Math.min(charge.fuse, LANDED);
          } else charge.position = next;
        }
        if (charge.fuse <= 0) {
          charges.splice(n, 1);
          burst(charge.position, charge.radius);
        }
      }
    },
  };
}

export type Blasts = ReturnType<typeof create>;
