/**
 * The ways people take through a town: the cheapest walk over its columns from one cell to
 * another, stepping in eight directions, round the cells `blocked` holds and dearer up a slope,
 * eased into a line of points.
 */

export type Point = [number, number];

/** What a step up or down a cell costs over a step on the level, and the most a step may climb. */
const CLIMB = 2.5;
const STEEPEST = 1;
const STEPS: readonly [number, number, number][] = [
  [1, 0, 1],
  [-1, 0, 1],
  [0, 1, 1],
  [0, -1, 1],
  [1, 1, Math.SQRT2],
  [1, -1, Math.SQRT2],
  [-1, 1, Math.SQRT2],
  [-1, -1, Math.SQRT2],
];

export interface Way {
  /** The middles of the walk's cells, eased. */
  line: Point[];
  /** Whether it ends where `arrived` accepts; otherwise it ends at the cell nearest the goal it could reach. */
  reached: boolean;
}

/**
 * The cheapest walk from cell `from` to the first cell `arrived` accepts, within `reach` cells of
 * `middle`; or, if there is none, the walk to the cell nearest `goal` it can reach. A walk that
 * starts on blocked cells may cross them until it first leaves them, as from a doorstep.
 */
/**
 * The search's arrays, kept between walks and cleared for each: each cell's cost and the cell it
 * was reached from; its height and whether it is blocked, read once, 0 not yet read, 1 open, 2
 * blocked; whether it was walked on from, at its cheapest; and whether it was reached over blocked
 * cells only, from a blocked start.
 */
let scratch: ReturnType<typeof scratchOf> | undefined;
const scratchOf = (cells: number) => ({ cost: new Float32Array(cells), came: new Int32Array(cells), heights: new Float32Array(cells), read: new Uint8Array(cells), done: new Uint8Array(cells), leaving: new Uint8Array(cells) });
function scratchFor(cells: number) {
  if (scratch?.cost.length !== cells) scratch = scratchOf(cells);
  scratch.cost.fill(Infinity);
  scratch.came.fill(-1);
  scratch.read.fill(0);
  scratch.done.fill(0);
  scratch.leaving.fill(0);
  return scratch;
}

export function wayBetween(
  from: Point,
  arrived: (x: number, z: number) => boolean,
  goal: Point,
  middle: Point,
  reach: number,
  heightAt: (x: number, z: number) => number,
  blocked: (x: number, z: number) => boolean,
): Way {
  const side = reach * 2 + 1;
  const [ox, oz] = [middle[0] - reach, middle[1] - reach];
  const index = (x: number, z: number) => x - ox + (z - oz) * side;
  const inside = (x: number, z: number) => x >= ox && z >= oz && x < ox + side && z < oz + side;
  const guess = (x: number, z: number) => Math.hypot(goal[0] - x, goal[1] - z);
  if (!inside(...from)) return { line: [[from[0] + 0.5, from[1] + 0.5]], reached: false };
  const { cost, came, heights, read, done, leaving } = scratchFor(side * side);
  const look = (x: number, z: number, k: number) => {
    if (read[k] === 0) {
      heights[k] = heightAt(x, z);
      read[k] = blocked(x, z) ? 2 : 1;
    }
    return read[k] === 2;
  };
  const shut = (x: number, z: number) => inside(x, z) && look(x, z, index(x, z));
  const open = heap();
  const start = index(...from);
  let nearest = { at: start, away: guess(...from) };
  cost[start] = 0;
  leaving[start] = look(from[0], from[1], start) ? 1 : 0;
  open.push(start, guess(...from));
  const lineTo = (at: number, reached: boolean): Way => {
    const cells: Point[] = [];
    for (let k = at; k !== -1; k = came[k]!) cells.push([ox + (k % side) + 0.5, oz + Math.floor(k / side) + 0.5]);
    return { line: eased(cells.reverse()), reached };
  };
  while (open.size) {
    const at = open.pop();
    if (done[at]) continue;
    done[at] = 1;
    const [x, z] = [ox + (at % side), oz + Math.floor(at / side)];
    if (arrived(x, z)) return lineTo(at, true);
    const away = guess(x, z);
    if (away < nearest.away) nearest = { at, away };
    const height = heights[at]!;
    for (const [dx, dz, step] of STEPS) {
      const [nx, nz] = [x + dx, z + dz];
      if (!inside(nx, nz)) continue;
      const k = index(nx, nz);
      if (done[k]) continue;
      const free = leaving[at] === 1 || arrived(nx, nz);
      const shutHere = look(nx, nz, k);
      if (shutHere && !free) continue;
      // A diagonal step may not cut a blocked corner
      if (dx && dz && !free && (shut(x + dx, z) || shut(x, z + dz))) continue;
      const climb = Math.abs(heights[k]! - height);
      // An unknown height, NaN, is no step at all
      if (!(climb <= STEEPEST)) continue;
      const next = cost[at]! + step + climb * CLIMB;
      if (!(next < cost[k]!)) continue;
      cost[k] = next;
      came[k] = at;
      leaving[k] = leaving[at] === 1 && shutHere ? 1 : 0;
      open.push(k, next + guess(nx, nz));
    }
  }
  return lineTo(nearest.at, false);
}

/** A binary heap of indices by priority, cheapest first; an index pushed again is popped at its cheapest first, and its later pops are skipped. */
function heap() {
  const items: number[] = [];
  const keys: number[] = [];
  const swap = (a: number, b: number) => {
    [items[a], items[b]] = [items[b]!, items[a]!];
    [keys[a], keys[b]] = [keys[b]!, keys[a]!];
  };
  return {
    get size() {
      return items.length;
    },
    push(item: number, key: number) {
      items.push(item);
      keys.push(key);
      for (let n = items.length - 1; n > 0; ) {
        const up = (n - 1) >> 1;
        if (keys[up]! <= keys[n]!) break;
        swap(n, up);
        n = up;
      }
    },
    pop() {
      const top = items[0]!;
      const last = items.length - 1;
      swap(0, last);
      items.pop();
      keys.pop();
      for (let n = 0; ; ) {
        const [l, r] = [n * 2 + 1, n * 2 + 2];
        let least = n;
        if (l < items.length && keys[l]! < keys[least]!) least = l;
        if (r < items.length && keys[r]! < keys[least]!) least = r;
        if (least === n) break;
        swap(n, least);
        n = least;
      }
      return top;
    },
  };
}

/** A walk's cells eased into a line: each point drawn a little towards its neighbours, the ends kept. */
function eased(cells: Point[]): Point[] {
  if (cells.length < 3) return cells;
  let line = cells;
  for (let pass = 0; pass < 2; pass++) {
    line = line.map((point, n) => {
      if (n === 0 || n === line.length - 1) return point;
      const [a, b] = [line[n - 1]!, line[n + 1]!];
      return [point[0] * 0.5 + (a[0] + b[0]) * 0.25, point[1] * 0.5 + (a[1] + b[1]) * 0.25];
    });
  }
  return line;
}
