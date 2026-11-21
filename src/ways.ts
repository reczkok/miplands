/**
 * The ways people take through a town: the cheapest walk over its columns from one cell to
 * another, stepping in eight directions, round the cells `blocked` holds and dearer up a slope,
 * eased into a line of points.
 */

type Point = [number, number];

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

/**
 * The cheapest walk from cell `from` to the first cell `arrived` accepts, within `reach` cells of
 * `middle`, as the middles of its cells, or undefined if there is none.
 */
export function wayBetween(
  from: Point,
  arrived: (x: number, z: number) => boolean,
  goal: Point,
  middle: Point,
  reach: number,
  heightAt: (x: number, z: number) => number,
  blocked: (x: number, z: number) => boolean,
): Point[] | undefined {
  const side = reach * 2 + 1;
  const [ox, oz] = [middle[0] - reach, middle[1] - reach];
  const index = (x: number, z: number) => (x - ox) + (z - oz) * side;
  const inside = (x: number, z: number) => x >= ox && z >= oz && x < ox + side && z < oz + side;
  const cost = new Float32Array(side * side).fill(Infinity);
  const came = new Int32Array(side * side).fill(-1);
  const open: { at: number; x: number; z: number; f: number }[] = [];
  const guess = (x: number, z: number) => Math.hypot(goal[0] - x, goal[1] - z);
  if (!inside(...from)) return undefined;
  cost[index(...from)] = 0;
  open.push({ at: index(...from), x: from[0], z: from[1], f: guess(...from) });
  while (open.length) {
    // The open list stays small in a town: a linear pick of the cheapest is enough
    let best = 0;
    for (let n = 1; n < open.length; n++) if (open[n]!.f < open[best]!.f) best = n;
    const { at, x, z } = open[best]!;
    open[best] = open[open.length - 1]!;
    open.pop();
    if (arrived(x, z)) {
      const cells: Point[] = [];
      for (let k = at; k !== -1; k = came[k]!) cells.push([ox + (k % side) + 0.5, oz + Math.floor(k / side) + 0.5]);
      return eased(cells.reverse());
    }
    const height = heightAt(x, z);
    for (const [dx, dz, step] of STEPS) {
      const [nx, nz] = [x + dx, z + dz];
      if (!inside(nx, nz) || (blocked(nx, nz) && !arrived(nx, nz))) continue;
      // A diagonal step may not cut a blocked corner
      if (dx && dz && (blocked(x + dx, z) || blocked(x, z + dz))) continue;
      const climb = Math.abs(heightAt(nx, nz) - height);
      if (climb > STEEPEST) continue;
      const next = cost[at]! + step + climb * CLIMB;
      const k = index(nx, nz);
      if (next >= cost[k]!) continue;
      cost[k] = next;
      came[k] = at;
      open.push({ at: k, x: nx, z: nz, f: next + guess(nx, nz) });
    }
  }
  return undefined;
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
