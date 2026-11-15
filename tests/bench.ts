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
