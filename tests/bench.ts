import { Kind } from '../src/cells.ts';

type Blocks = { ground(x: number, z: number): number; solid(x: number, y: number, z: number): boolean; set(x: number, y: number, z: number, kind: number): void };
type Pouring = { pour(x: number, z: number, options: { seconds: number; reach?: number; water?: number }): void };

/** The bench's size along x and z, in cells, and how long its pours run. */
const SIZE = [32, 18] as const;
const FOREVER = 1e6;

/**
 * Builds the falls' bench at `x, z`, its corner, on a stone floor: a six-cell fall at thin and at
 * thick flux side by side, a staircase of one-cell steps, a stream down a long slope of steps four
 * cells apart and a spring pouring off a ledge, all falling towards -z; returns where to stand,
 * looking at it along +z.
 */
export function fallsBench(blocks: Blocks, fluid: Pouring, x: number, z: number) {
  let floor = 0;
  for (let dz = 0; dz < SIZE[1]; dz++) for (let dx = 0; dx < SIZE[0]; dx++) floor = Math.max(floor, blocks.ground(x + dx, z + dz));
  const fill = (x0: number, z0: number, x1: number, z1: number, y0: number, y1: number, kind: number) => {
    for (let cz = z0; cz < z1; cz++) for (let cx = x0; cx < x1; cx++) for (let y = y0; y < y1; y++) blocks.set(x + cx, y, z + cz, kind);
  };
  for (let dz = 0; dz < SIZE[1]; dz++) {
    for (let dx = 0; dx < SIZE[0]; dx++) {
      for (let y = blocks.ground(x + dx, z + dz); y < floor; y++) blocks.set(x + dx, y, z + dz, Kind.stone);
      for (let y = floor; y < floor + 16; y++) if (blocks.solid(x + dx, y, z + dz)) blocks.set(x + dx, y, z + dz, Kind.air);
    }
  }
  const f = floor;
  // Two six-cell falls, thin and thick, from a basin walled on three sides and split down the middle
  fill(1, 10, 10, 14, f, f + 6, Kind.stone);
  fill(1, 13, 10, 14, f + 6, f + 7, Kind.stone);
  fill(1, 10, 2, 14, f + 6, f + 7, Kind.stone);
  fill(9, 10, 10, 14, f + 6, f + 7, Kind.stone);
  fill(5, 10, 6, 14, f + 6, f + 7, Kind.stone);
  fluid.pour(x + 3.5, z + 12.5, { water: 2, reach: 0.5, seconds: FOREVER });
  fluid.pour(x + 7.5, z + 12, { water: 6, reach: 1, seconds: FOREVER });
  // A staircase of one-cell steps, two cells deep, walled at its sides
  for (let k = 0; k < 6; k++) fill(12, 12 - 2 * k, 15, 14 - 2 * k, f, f + 6 - k, Kind.stone);
  fill(11, 2, 12, 14, f, f + 7, Kind.stone);
  fill(15, 2, 16, 14, f, f + 7, Kind.stone);
  fluid.pour(x + 13.5, z + 13, { water: 8, reach: 1, seconds: FOREVER });
  // A long slope: a step down every four cells
  for (let k = 0; k < 4; k++) fill(17, 14 - 4 * (k + 1), 21, 18 - 4 * (k + 1), f, f + 4 - k, Kind.stone);
  fill(17, 14, 21, 18, f, f + 4, Kind.stone);
  fill(16, 0, 17, 18, f, f + 5, Kind.stone);
  fill(21, 0, 22, 18, f, f + 5, Kind.stone);
  fluid.pour(x + 19, z + 16.5, { water: 8, reach: 1.5, seconds: FOREVER });
  // A spring on a ledge, four cells up, its water free to pour off the front
  fill(24, 10, 30, 14, f, f + 4, Kind.stone);
  fill(24, 13, 30, 14, f + 4, f + 5, Kind.stone);
  fluid.pour(x + 27, z + 12, { water: 6, reach: 1, seconds: FOREVER });
  return { stand: [x + SIZE[0] / 2, f + 1, z - 14] as [number, number, number], yaw: Math.PI };
}

/**
 * Builds the corners' bench at `x, z`, its corner, on a sand floor, all falling towards -z or
 * round into it: a ledge whose water spills over two faces round an outer corner, an L-shaped
 * ledge spilling into its inner corner, a ledge with notches one and two cells wide, and three
 * steps with a notch in each, and behind them rough stone steps of uneven heights, falling
 * diagonally, with single columns dropped; returns the floor's height and the corners to look at.
 */
export function cornersBench(blocks: Blocks, fluid: Pouring, x: number, z: number) {
  const size = [46, 36] as const;
  let floor = 0;
  for (let dz = 0; dz < size[1]; dz++) for (let dx = 0; dx < size[0]; dx++) floor = Math.max(floor, blocks.ground(x + dx, z + dz));
  const fill = (x0: number, z0: number, x1: number, z1: number, y0: number, y1: number, kind: number) => {
    for (let cz = z0; cz < z1; cz++) for (let cx = x0; cx < x1; cx++) for (let y = y0; y < y1; y++) blocks.set(x + cx, y, z + cz, kind);
  };
  for (let dz = 0; dz < size[1]; dz++) {
    for (let dx = 0; dx < size[0]; dx++) {
      for (let y = blocks.ground(x + dx, z + dz); y < floor; y++) blocks.set(x + dx, y, z + dz, Kind.sand);
      for (let y = floor; y < floor + 16; y++) if (blocks.solid(x + dx, y, z + dz)) blocks.set(x + dx, y, z + dz, Kind.air);
    }
  }
  const f = floor;
  const sand = Kind.sand;
  // An outer corner: a ledge rimmed at its back and left, spilling over its front and right
  fill(1, 8, 6, 14, f, f + 4, sand);
  fill(1, 13, 6, 14, f + 4, f + 5, sand);
  fill(1, 8, 2, 14, f + 4, f + 5, sand);
  fluid.pour(x + 4, z + 10.5, { water: 12, reach: 1.5, seconds: FOREVER });
  // An inner corner: an L-shaped ledge rimmed outside, spilling off its inner faces
  fill(9, 11, 17, 14, f, f + 4, sand);
  fill(9, 6, 12, 11, f, f + 4, sand);
  fill(9, 13, 17, 14, f + 4, f + 5, sand);
  fill(9, 6, 10, 14, f + 4, f + 5, sand);
  fill(16, 11, 17, 14, f + 4, f + 5, sand);
  fill(9, 6, 12, 7, f + 4, f + 5, sand);
  fluid.pour(x + 11, z + 12.5, { water: 8, reach: 1, seconds: FOREVER });
  // A ledge with notches one and two cells wide, two deep
  fill(19, 9, 31, 14, f, f + 4, sand);
  fill(19, 13, 31, 14, f + 4, f + 5, sand);
  fill(19, 9, 20, 14, f + 4, f + 5, sand);
  fill(30, 9, 31, 14, f + 4, f + 5, sand);
  fill(22, 9, 23, 11, f, f + 4, Kind.air);
  fill(26, 9, 28, 11, f, f + 4, Kind.air);
  fluid.pour(x + 25, z + 12, { water: 10, reach: 1.5, seconds: FOREVER });
  // Three steps, two cells tall, walled at their sides, a notch cut into each
  fill(32, 3, 33, 17, f, f + 8, sand);
  fill(43, 3, 44, 17, f, f + 8, sand);
  fill(33, 13, 43, 17, f, f + 6, sand);
  fill(33, 9, 43, 13, f, f + 4, sand);
  fill(33, 6, 43, 9, f, f + 2, sand);
  fill(33, 16, 43, 17, f + 6, f + 7, sand);
  fill(40, 13, 41, 14, f + 4, f + 6, Kind.air);
  fill(36, 9, 38, 10, f + 2, f + 4, Kind.air);
  fill(39, 6, 40, 7, f, f + 2, Kind.air);
  fluid.pour(x + 38, z + 15, { water: 10, reach: 1.5, seconds: FOREVER });
  // Rough stone steps falling towards -z and -x, uneven by a fixed hash, single columns sunk two
  const hash = (a: number, b: number) => {
    const v = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
    return v - Math.floor(v);
  };
  for (let cz = 20; cz < 34; cz++) {
    for (let cx = 2; cx < 30; cx++) {
      const jitter = hash(cx, cz);
      let h = Math.round((cz - 20) * 0.4 + (cx - 2) * 0.2) + (jitter < 0.2 ? -1 : jitter > 0.85 ? 1 : 0);
      if (hash(cz, cx) < 0.08) h -= 2;
      fill(cx, cz, cx + 1, cz + 1, f, f + Math.max(h, 0) + 1, Kind.stone);
    }
  }
  fill(1, 20, 2, 35, f, f + 12, Kind.stone);
  fill(30, 20, 31, 35, f, f + 12, Kind.stone);
  fill(2, 34, 30, 35, f, f + 12, Kind.stone);
  fluid.pour(x + 27, z + 32, { water: 14, reach: 2, seconds: FOREVER });
  const at = (dx: number, dy: number, dz: number) => [x + dx, f + dy, z + dz] as [number, number, number];
  return {
    floor: f,
    views: {
      outer: { at: at(6, 2, 8), eye: at(10.5, 7, 3) },
      inner: { at: at(12, 2, 11), eye: at(16.5, 7.5, 5) },
      notches: { at: at(25, 2, 9.5), eye: at(25, 9, 1) },
      notch1: { at: at(22.5, 2, 9.5), eye: at(25, 6, 5) },
      notch2: { at: at(27, 2, 9.5), eye: at(24.5, 6.5, 5) },
      steps: { at: at(38, 3, 9), eye: at(35, 10, 1) },
      stepsSide: { at: at(38, 3, 10), eye: at(41.5, 8, 4) },
      rough: { at: at(16, 5, 27), eye: at(12, 15, 12) },
      roughHigh: { at: at(22, 7, 29), eye: at(18, 12, 21) },
      roughLow: { at: at(10, 4, 24), eye: at(7, 9, 17) },
      roughTop: { at: at(16, 5, 26), eye: at(15, 13, 22) },
    },
  };
}

/**
 * Builds the caves' bench at `x, z`, its corner, on a stone floor: a chamber dug into stone, a cell
 * square open to the sky at one corner of its roof, a pit open to the sky and a chamber dug open
 * over its near half, each with a pool drawn down to about a cell deep; returns the views into each.
 */
export function cavesBench(blocks: Blocks, fluid: { pour(x: number, z: number, options: { seconds: number; water?: number; reach?: number; y?: number; top?: number }): void }, x: number, z: number) {
  const size = [58, 18] as const;
  let floor = 0;
  for (let dz = 0; dz < size[1]; dz++) for (let dx = 0; dx < size[0]; dx++) floor = Math.max(floor, blocks.ground(x + dx, z + dz));
  const fill = (x0: number, z0: number, x1: number, z1: number, y0: number, y1: number, kind: number) => {
    for (let cz = z0; cz < z1; cz++) for (let cx = x0; cx < x1; cx++) for (let y = y0; y < y1; y++) blocks.set(x + cx, y, z + cz, kind);
  };
  for (let dz = 0; dz < size[1]; dz++) {
    for (let dx = 0; dx < size[0]; dx++) {
      for (let y = blocks.ground(x + dx, z + dz); y < floor; y++) blocks.set(x + dx, y, z + dz, Kind.stone);
      for (let y = floor; y < floor + 16; y++) if (blocks.solid(x + dx, y, z + dz)) blocks.set(x + dx, y, z + dz, Kind.air);
    }
  }
  const f = floor;
  // A chamber under four cells of rock, lit only through a shaft at its far corner
  fill(1, 1, 17, 17, f, f + 10, Kind.stone);
  fill(3, 3, 15, 15, f + 1, f + 6, Kind.air);
  fill(13, 13, 14, 14, f + 6, f + 10, Kind.air);
  fluid.pour(x + 9, z + 9, { water: -4, top: f + 2.3, reach: 9, seconds: 10, y: f + 2 });
  // A pit as deep, open to the sky, and a chamber dug open over its near half, both on a plinth
  fill(21, 1, 55, 17, f, f + 4, Kind.stone);
  fill(21, 1, 37, 17, f + 4, f + 10, Kind.stone);
  fill(23, 3, 35, 15, f + 5, f + 10, Kind.air);
  fluid.pour(x + 29, z + 9, { water: -4, top: f + 6.3, reach: 9, seconds: 10, y: f + 6 });
  fill(39, 1, 55, 17, f + 4, f + 14, Kind.stone);
  fill(41, 3, 53, 15, f + 5, f + 10, Kind.air);
  fill(41, 3, 53, 9, f + 10, f + 14, Kind.air);
  fluid.pour(x + 47, z + 9, { water: -4, top: f + 6.3, reach: 9, seconds: 10, y: f + 6 });
  const at = (dx: number, dy: number, dz: number) => [x + dx, f + dy, z + dz] as [number, number, number];
  return {
    views: {
      cave: { at: at(10, 1.5, 11), eye: at(4.5, 4.5, 4.5) },
      caveFar: { at: at(13, 1.5, 13), eye: at(3.5, 3, 3.5) },
      pit: { at: at(30, 5.5, 11), eye: at(24.5, 12, 2.5) },
      dug: { at: at(47, 5.5, 13), eye: at(46.5, 13, 4.5) },
      dugLow: { at: at(47, 5.5, 14), eye: at(46.5, 8.5, 5) },
    },
  };
}

/**
 * Builds the tall fall's bench at `x, z`, its corner, on a stone floor: a tower twenty cells high
 * with a basin on top that spills through a notch four cells wide, towards +z, into a walled pool;
 * returns where to pour on the basin and where to stand, looking at the fall from the side.
 */
export function tallBench(blocks: Blocks, x: number, z: number) {
  const size = [34, 30] as const;
  let floor = 0;
  for (let dz = 0; dz < size[1]; dz++) for (let dx = 0; dx < size[0]; dx++) floor = Math.max(floor, blocks.ground(x + dx, z + dz));
  const fill = (x0: number, z0: number, x1: number, z1: number, y0: number, y1: number, kind: number) => {
    for (let cz = z0; cz < z1; cz++) for (let cx = x0; cx < x1; cx++) for (let y = y0; y < y1; y++) blocks.set(x + cx, y, z + cz, kind);
  };
  for (let dz = 0; dz < size[1]; dz++) {
    for (let dx = 0; dx < size[0]; dx++) {
      for (let y = blocks.ground(x + dx, z + dz); y < floor; y++) blocks.set(x + dx, y, z + dz, Kind.stone);
      for (let y = floor; y < floor + 28; y++) if (blocks.solid(x + dx, y, z + dz)) blocks.set(x + dx, y, z + dz, Kind.air);
    }
  }
  const f = floor;
  fill(1, 1, 17, 9, f, f + 22, Kind.stone);
  fill(3, 2, 15, 8, f + 20, f + 22, Kind.air);
  fill(7, 8, 11, 9, f + 20, f + 22, Kind.air);
  fill(1, 9, 17, 25, f, f + 2, Kind.stone);
  fill(2, 9, 16, 24, f + 1, f + 2, Kind.air);
  const at = (dx: number, dy: number, dz: number) => [x + dx, f + dy, z + dz] as [number, number, number];
  return { pour: at(9, 21, 4), view: { at: at(9, 10, 9), eye: at(24, 12, 27) } };
}
