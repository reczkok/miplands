import { Kind } from '../cells.ts';
import { type Built, endInside, firstInside, type V3 } from './builder.ts';
import { type Box, farBoxesOf, type Mass, massesOf } from './far.ts';
import { FULL } from './schema.ts';

/**
 * The wood that carries a crown's leaves: in each view, the runs on the shortest way of joined wood
 * from the stem into every mass that view draws, so no mass floats, and that wood baked into whole
 * cells for the rings.
 */

/** Whether wood `run` reaches into one of `mass`'s cells. */
const enters = (run: Built['runs'][number], mass: Mass) => cellsIn(run).some((cell) => mass.boxes.some(({ low, high }) => cell.every((v, k) => v >= low[k]! && v < high[k]!)));

/** The cells whose middles lie inside `run`, a cell across where thin wood is thinner than one. */
const cellsIn = (run: Built['runs'][number]) => {
  const [first, end] = [[0, 0, 0], [0, 0, 0]];
  for (let k = 0; k < 3; k++) {
    let [a, b] = [run.low[k]!, run.high[k]!];
    if (run.radius < FULL && b - a < 1) [a, b] = [Math.floor((a + b) * 0.5), Math.floor((a + b) * 0.5) + 1];
    [first[k], end[k]] = [firstInside(a), endInside(b)];
  }
  const cells: V3[] = [];
  for (let y = first[1]!; y < end[1]!; y++) for (let z = first[2]!; z < end[2]!; z++) for (let x = first[0]!; x < end[0]!; x++) cells.push([x, y, z]);
  return cells;
};

/**
 * The first ring, of a world tree's four, whose cells are too coarse for a limb to show: from it
 * a crown's wood is only what keeps its masses from floating, its stem and a way into each mass
 * its other masses leave unheld.
 */
export const HELD = 2;
/** How near, in cells, two boxes of a tree stand to read as one piece. */
const JOINED = 0.3;
/** Whether the boxes `a` and `b` stand within `JOINED` of each other. */
export const joined = (a: Box, b: Box) => [0, 1, 2].every((k) => a.low[k]! <= b.high[k]! + JOINED && b.low[k]! <= a.high[k]! + JOINED);

/**
 * Which of `runs` carry one of `masses`: the stem, the whole wood, and every run on the shortest
 * way of joined wood from the stem to a run that reaches into each mass, so wherever a mass draws,
 * wood draws into it. Leaves carry nothing, but a palm's frond leaves hold the next along the frond.
 * Where only the crown must not float, `held`, the stem alone carries, and the way into a mass
 * only for each mass no wood carried so far reaches and no mass held so far meets face to face,
 * the nearest first.
 */
const carryingOf = (runs: Built['runs'], masses: Mass[], held = false) => {
  const pieces: Box[] = [...runs, ...masses.flatMap((mass) => (mass.chained ? mass.boxes : []))];
  // Each piece listed in the cells its box reaches, to find the pieces it joins
  const holding = new Map<string, number[]>();
  const reached = pieces.map((piece, n) => {
    const keys: string[] = [];
    const [low, high] = [piece.low.map((v) => Math.floor(v - JOINED)), piece.high.map((v) => Math.floor(v + JOINED))];
    for (let y = low[1]!; y <= high[1]!; y++) for (let z = low[2]!; z <= high[2]!; z++) for (let x = low[0]!; x <= high[0]!; x++) keys.push(`${x},${y},${z}`);
    for (const key of keys) holding.set(key, [...(holding.get(key) ?? []), n]);
    return keys;
  });
  const parent = pieces.map(() => -1);
  const depth = pieces.map((_, n) => (n < runs.length && runs[n]!.stem ? 0 : Infinity));
  const queue = runs.flatMap((run, n) => (run.stem ? [n] : []));
  for (let head = 0; head < queue.length; head++) {
    const n = queue[head]!;
    for (const key of reached[n]!) {
      for (const m of holding.get(key) ?? []) {
        if (depth[m]! <= depth[n]! + 1 || !joined(pieces[n]!, pieces[m]!)) continue;
        depth[m] = depth[n]! + 1;
        parent[m] = n;
        queue.push(m);
      }
    }
  }
  const carries = runs.map((run) => run.stem === true || (!held && run.radius >= FULL));
  const mark = (from: number) => {
    for (let n = from; n >= 0; n = parent[n]!) if (n < runs.length) carries[n] = true;
  };
  for (let n = runs.length; n < pieces.length; n++) mark(n);
  const bests = masses.map((mass) => {
    let best = -1;
    for (const [n, run] of runs.entries()) if (depth[n]! < (best < 0 ? Infinity : depth[best]!) && enters(run, mass)) best = n;
    return best;
  });
  if (!held) {
    for (const [m, mass] of masses.entries()) if (!mass.chained) mark(bests[m]!);
    return carries;
  }
  const up = masses.map(() => false);
  for (;;) {
    // The masses the wood carried so far reaches, and those they meet face to face
    for (let grew = true; grew; ) {
      grew = false;
      for (const [m, mass] of masses.entries()) {
        if (up[m] || !(runs.some((run, n) => carries[n] && enters(run, mass)) || masses.some((other, k) => up[k] && faced(mass, other)))) continue;
        up[m] = grew = true;
      }
    }
    let next = -1;
    for (const [m, best] of bests.entries()) if (!up[m] && best >= 0 && (next < 0 || depth[best]! < depth[bests[next]!]!)) next = m;
    if (next < 0) return carries;
    mark(bests[next]!);
    up[next] = true;
  }
};

/** Whether two masses meet face to face, sharing more than an edge. */
const faced = (a: Mass, b: Mass) =>
  a.boxes.some((x) =>
    b.boxes.some((y) => {
      const overlaps = [0, 1, 2].map((k) => Math.min(x.high[k]!, y.high[k]!) - Math.max(x.low[k]!, y.low[k]!));
      return overlaps.every((o) => o >= 0) && overlaps.filter((o) => o > 0).length >= 2;
    }),
  );

/**
 * A world tree's `runs` that carry in a ring, in the boxes the ring walks: the cells they take but
 * those the leaf boxes `hidden` there fill, merged into boxes, so a rod's many boxes are walked
 * once, here. The stem's whole wood stands as it is.
 */
const bakedWoodOf = (runs: Built['runs'], hidden: Box[]) => {
  const covered = (x: number, y: number, z: number) =>
    hidden.some(({ low, high }) => [x, y, z].every((v, k) => v + 0.5 > low[k]! && v + 0.5 < high[k]!));
  const cells = new Map<string, { at: V3; kind: number }>();
  for (const run of runs) {
    if (run.radius >= FULL && run.stem) continue;
    for (const at of cellsIn(run)) if (!covered(...at)) cells.set(`${at},${run.kind}`, { at, kind: run.kind });
  }
  // Each box grows from its lowest cell along x, then z, then y, while the cells it takes are free
  const taken = new Set<string>();
  const free = (x: number, y: number, z: number, kind: number) => cells.has(`${x},${y},${z},${kind}`) && !taken.has(`${x},${y},${z},${kind}`);
  const boxes: Built['runs'] = [];
  const order = [...cells.values()].sort((a, b) => a.at[1] - b.at[1] || a.at[2] - b.at[2] || a.at[0] - b.at[0]);
  for (const { at, kind } of order) {
    const [x, y, z] = at;
    if (!free(x, y, z, kind)) continue;
    let [w, h, l] = [1, 1, 1];
    while (free(x + w, y, z, kind)) w++;
    const row = (zz: number, yy: number) => Array.from({ length: w }, (_, i) => free(x + i, yy, zz, kind)).every(Boolean);
    while (row(z + l, y)) l++;
    while (Array.from({ length: l }, (_, j) => row(z + j, y + h)).every(Boolean)) h++;
    for (let yy = y; yy < y + h; yy++) for (let zz = z; zz < z + l; zz++) for (let xx = x; xx < x + w; xx++) taken.add(`${xx},${yy},${zz},${kind}`);
    boxes.push({ low: [x, y, z], high: [x + w, y + h, z + l], radius: FULL, kind });
  }
  return boxes;
};

/**
 * A template's runs as the table holds them, those that carry its masses near first; and for a
 * `world` tree its far boxes, and its wood in each ring: its stem, and the wood that carries the
 * ring's own leaf boxes a cell across but where they stand, so it reaches every mass the ring
 * draws and never pokes through one.
 */
export const rowOf = (built: Built, world: boolean) => {
  const far = world && built.clusters.length > 0 ? farBoxesOf(built.clusters) : { near: [], farthest: [] };
  const [near, ...rings] = massesOf(built, far);
  // Near, the wood that carries the masses as the volume draws them or as one box each, which a
  // bench tree draws in every ring
  const [layered, massed] = [carryingOf(built.runs, near!), carryingOf(built.runs, rings[1]!)];
  for (const [n, run] of built.runs.entries()) run.carries = layered[n]! || massed[n]!;
  // The stem first, from its foot up, then the whole wood, then the thin wood that carries a
  // mass, each rod's boxes kept in turn so the rings take a rod cell by cell, then the fine twigs
  const order = (run: Built['runs'][number]) => (run.stem ? 0 : run.radius >= FULL ? 1 : run.carries ? 2 : 3);
  const runs = [...built.runs].sort((a, b) => order(a) - order(b));
  const boxed = runs.filter((run) => run.carries).length;
  if (!world) return { runs, boxed, rings: [[], [], [], []], far, near: near!, masses: rings, carried: [] };

  const stem = built.runs.filter((run) => run.radius >= FULL && run.stem);
  const palm = built.clusters.some((cluster) => cluster.kind === Kind.frond);
  const carried = rings.map((masses, ring) => {
    const carries = ring === 1 ? massed : carryingOf(built.runs, masses, ring >= HELD && !palm);
    return built.runs.filter((_, n) => carries[n]);
  });
  const woods = rings.map((masses, ring) => [...stem, ...bakedWoodOf(carried[ring]!, masses.flatMap((mass) => mass.boxes))]);
  return { runs, boxed, rings: woods, far, near: near!, masses: rings, carried };
};
