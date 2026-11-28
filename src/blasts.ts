import { Mode, type Shape, stampIndex } from './blocks.ts';
import { Kind } from './cells.ts';

/** A charge's pull down, in cells a second squared, and how long one placed burns. */
export const GRAVITY = 22;
const FUSE = 2.2;
/** How long a thrown charge burns after it lands, and how hard it is thrown. */
const LANDED = 0.35;
const THROW = 17;
/** A big charge burns this long after it comes to rest, unless it lands faster than `IMPACT` and bursts at once. */
const HEAVY_FUSE = 10;
export const IMPACT = 40;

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
export function cellNoise(x: number, y: number, z: number, seed: number) {
  let h = Math.imul(x, 0x27d4eb2d) ^ Math.imul(y, 0x165667b1) ^ Math.imul(z, 0x9e3779b1) ^ seed;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/**
 * Stamps of the cells in a box around `centre`, `reach` cells to each side and `down` and `up`
 * under and over it, one to each kind and mode in `stamps`: `which` tells, from a cell's offset
 * from the centre, which stamp marks it, or -1 for none. Yields after each layer, so a large one
 * can be shaped over several frames.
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

/**
 * A crater's form: the least its bowl reaches, in radii; how many lobes push it out and how far
 * each at most, in radii; how much a cell's depth and height count against its distance; and how
 * deep its rind of scorched rock lies.
 */
interface Form {
  readonly bowl: number;
  readonly lobes: number;
  readonly pushes: readonly [least: number, most: number];
  readonly below: number;
  readonly above: number;
  readonly rind: number;
  /** Whether it is open to the sky: over the burst it rises as wide as it is there, through all the land above. */
  readonly open?: boolean;
}
/** A charge's crater, and the big charge's: wider for its depth, rounder, with a deeper rind. */
const CHARGE: Form = { bowl: 0.8, lobes: 5, pushes: [0.1, 0.3], below: 1.45, above: 0.85, rind: 1.4 };
export const HEAVY: Form = { bowl: 0.88, lobes: 7, pushes: [0.04, 0.1], below: 2.1, above: 1.3, rind: 2.5, open: true };

/** Ways spread evenly over a sphere, which a crater's lobes are summed along. */
const WAYS = Array.from({ length: 2048 }, (_, n) => {
  const y = 1 - (2 * n + 1) / 2048;
  const [across, turn] = [Math.sqrt(1 - y * y), n * Math.PI * (3 - Math.sqrt(5))];
  return [across * Math.cos(turn), y, across * Math.sin(turn)] as const;
});

/**
 * The most lobes push a bowl out along any way, in radii, never under: the most along `WAYS`, and
 * a tenth of all their weight for the ways between, which no lobe's push changes more over.
 */
function pushedMost(lobes: readonly (readonly [number, number, number, number])[]) {
  let most = 0;
  for (const [x, y, z] of WAYS) {
    let push = 0;
    for (const [wx, wy, wz, weight] of lobes) push += weight * Math.max(0, x * wx + y * wy + z * wz) ** 3;
    most = Math.max(most, push);
  }
  return Math.min(most + 0.1 * lobes.reduce((sum, lobe) => sum + lobe[3], 0), lobes.reduce((sum, lobe) => sum + lobe[3], 0));
}

/**
 * The crater a charge blasts at a point: a bowl wider than it is deep, pushed out in a few lobes
 * and ragged at its edge, then a rind of scorched rock lining what it leaves. Shaped a layer a
 * step, as `blocks.stamp` takes it.
 */
export function crater(at: readonly number[], radius: number, seed: number, form: Form = CHARGE) {
  const next = sequence(seed);
  const [least, most] = form.pushes;
  const lobes = Array.from({ length: form.lobes }, () => {
    const [a, b] = [next() * Math.PI * 2, Math.acos(next() * 2 - 1)];
    return [Math.sin(b) * Math.cos(a), Math.cos(b), Math.sin(b) * Math.sin(a), least + (most - least) * next()] as const;
  });
  /** The farthest the bowl reaches along any way, past which no cell is looked at closely. */
  const farthest = radius * (form.bowl + pushedMost(lobes)) + form.rind + 0.6;
  const box = [Math.ceil(farthest), Math.ceil(farthest / form.below), Math.ceil(farthest / form.above)] as const;
  return shapesOf(at, box, [[Kind.air, form.open ? Mode.open : Mode.all], [Kind.ash, Mode.coat]], (dx, high, dz) => {
    // Open, it never roofs itself over: over the burst it stands as it is level with it
    const dy = form.open ? Math.min(high, 0) : high;
    // How far a cell lies, its depth counting more, and how far the bowl reaches its way
    const squash = dy * (dy < 0 ? form.below : form.above);
    const away = Math.sqrt(dx * dx + squash * squash + dz * dz);
    if (away > farthest) return -1;
    // Inside the narrowest the bowl can be, however its lobes and edge fall
    if (away < radius * form.bowl - 0.6) return 0;
    const length = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
    let bowl = form.bowl;
    for (const [wx, wy, wz, weight] of lobes) bowl += weight * Math.max(0, (dx * wx + dy * wy + dz * wz) / length) ** 3;
    const edge = radius * bowl;
    const ragged = (cellNoise(Math.floor(at[0]! + dx), Math.floor(at[1]! + dy), Math.floor(at[2]! + dz), seed) - 0.5) * 1.2;
    if (away < edge + ragged) return 0;
    return away < edge + form.rind ? 1 : -1;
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
  const [shape] = shaped(shapesOf(at, [Math.ceil(radius) + 1, Math.ceil(radius) + 1, Math.ceil(radius) + 1], [[kind, Mode.fill]], (dx, dy, dz) =>
    dy > -radius * 0.6 && Math.sqrt(dx * dx + dy * dy * 2.56 + dz * dz) < radius ? 0 : -1,
  ));
  return shape!;
}

interface World {
  solid(x: number, y: number, z: number): boolean;
}

/** A charge on its way or burning where it came to rest; a big one never bursts in the air. */
export interface Charge {
  position: number[];
  velocity: number[];
  fuse: number;
  resting: boolean;
  radius: number;
  big: boolean;
}

/**
 * Creates the charges: thrown along a direction to burst soon after they land, or set down to
 * burst after a fuse. `burst` takes each where it goes off.
 */
export function create(world: World, burst: (charge: Readonly<Charge>) => void) {
  const charges: Charge[] = [];
  /** A flight's next place after `dt`, its velocity pulled down as it goes, or undefined where that place is solid. */
  const flown = (position: readonly number[], velocity: number[], dt: number) => {
    velocity[1]! -= GRAVITY * dt;
    const next = position.map((along, n) => along + velocity[n]! * dt);
    return world.solid(Math.floor(next[0]!), Math.floor(next[1]!), Math.floor(next[2]!)) ? undefined : next;
  };

  return {
    /** The charges burning, for the fizz of their fuses. */
    get burning(): readonly Readonly<Charge>[] {
      return charges;
    },

    /** Throws a charge from a point along a direction. */
    throw(from: readonly number[], direction: readonly number[], radius = 6) {
      charges.push({ position: [...from], velocity: direction.map((v, n) => v * THROW + (n === 1 ? 4 : 0)), fuse: 4, resting: false, radius, big: false });
    },

    /**
     * Throws a big charge from a point along a direction, on top of a velocity it takes from what
     * throws it: it burns for `HEAVY_FUSE` once it comes to rest, or bursts as it lands from high.
     */
    heave(from: readonly number[], direction: readonly number[], carried: readonly number[], radius: number) {
      const charge = { position: [...from], velocity: direction.map((v, n) => v * THROW + carried[n]! + (n === 1 ? 4 : 0)), fuse: HEAVY_FUSE, resting: false, radius, big: true };
      charges.push(charge);
      return charge as Readonly<Charge>;
    },

    /**
     * Where a charge comes to rest: its place when resting, or where its flight, stepped `dt` at a
     * time as the frames step it, meets the land within `seconds`, or undefined past them.
     */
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

    /** Sets a charge down on a cell's top. */
    place(x: number, y: number, z: number, radius = 8) {
      charges.push({ position: [x + 0.5, y + 0.15, z + 0.5], velocity: [0, 0, 0], fuse: FUSE, resting: true, radius, big: false });
    },

    update(dt: number) {
      for (let n = charges.length - 1; n >= 0; n--) {
        const charge = charges[n]!;
        if (!charge.big || charge.resting) charge.fuse -= dt;
        if (!charge.resting) {
          const next = flown(charge.position, charge.velocity, dt);
          if (!next) {
            charge.resting = true;
            if (charge.big && Math.hypot(...charge.velocity) > IMPACT) charge.fuse = 0;
            else if (!charge.big) charge.fuse = Math.min(charge.fuse, LANDED);
          } else charge.position = next;
        }
        if (charge.fuse <= 0) {
          charges.splice(n, 1);
          burst(charge);
        }
      }
    },
  };
}
