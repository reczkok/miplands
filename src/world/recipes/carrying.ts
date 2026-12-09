import { Kind } from '../cells.ts';
import { type Built, endInside, firstInside, type V3 } from './builder.ts';
import { type Box, farBoxesOf, type Mass, massesOf } from './far.ts';
import { FULL } from './schema.ts';

const enters = (run: Built['runs'][number], mass: Mass) =>
  cellsIn(run).some((cell) => mass.boxes.some(({ low, high }) => cell.every((v, k) => v >= low[k]! && v < high[k]!)));

/** Thin wood covers at least one cell across */
const cellsIn = (run: Built['runs'][number]) => {
  const [first, end] = [
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let k = 0; k < 3; k++) {
    let [a, b] = [run.low[k]!, run.high[k]!];
    if (run.radius < FULL && b - a < 1) [a, b] = [Math.floor((a + b) * 0.5), Math.floor((a + b) * 0.5) + 1];
    [first[k], end[k]] = [firstInside(a), endInside(b)];
  }
  const cells: V3[] = [];
  for (let y = first[1]!; y < end[1]!; y++)
    for (let z = first[2]!; z < end[2]!; z++) for (let x = first[0]!; x < end[0]!; x++) cells.push([x, y, z]);
  return cells;
};

/** Starting at this ring, retain only the wood required to support the visible crown */
export const HELD = 2;
const JOINED = 0.3;
export const joined = (a: Box, b: Box) => [0, 1, 2].every((k) => a.low[k]! <= b.high[k]! + JOINED && b.low[k]! <= a.high[k]! + JOINED);

/**
 * Keep paths of connected wood from the stem to the leaf masses. Fronds also support adjacent frond boxes.
 * In coarse rings a face shared with an already supported mass is enough
 */
const carryingOf = (runs: Built['runs'], masses: Mass[], held = false) => {
  const pieces: Box[] = [...runs, ...masses.flatMap((mass) => (mass.chained ? mass.boxes : []))];

  const holding = new Map<string, number[]>();
  const reached = pieces.map((piece, n) => {
    const keys: string[] = [];
    const [low, high] = [piece.low.map((v) => Math.floor(v - JOINED)), piece.high.map((v) => Math.floor(v + JOINED))];
    for (let y = low[1]!; y <= high[1]!; y++)
      for (let z = low[2]!; z <= high[2]!; z++) for (let x = low[0]!; x <= high[0]!; x++) keys.push(`${x},${y},${z}`);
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
    for (let grew = true; grew;) {
      grew = false;
      for (const [m, mass] of masses.entries()) {
        if (up[m] || !(runs.some((run, n) => carries[n] && enters(run, mass)) || masses.some((other, k) => up[k] && faced(mass, other))))
          continue;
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

const faced = (a: Mass, b: Mass) =>
  a.boxes.some((x) =>
    b.boxes.some((y) => {
      const overlaps = [0, 1, 2].map((k) => Math.min(x.high[k]!, y.high[k]!) - Math.max(x.low[k]!, y.low[k]!));
      return overlaps.every((o) => o >= 0) && overlaps.filter((o) => o > 0).length >= 2;
    }),
  );

/** Merge exposed cells of the supporting wood into boxes for the ring. Keep full-width stem runs intact */
const bakedWoodOf = (runs: Built['runs'], hidden: Box[]) => {
  const covered = (x: number, y: number, z: number) =>
    hidden.some(({ low, high }) => [x, y, z].every((v, k) => v + 0.5 > low[k]! && v + 0.5 < high[k]!));
  const cells = new Map<string, { at: V3; kind: number }>();
  for (const run of runs) {
    if (run.radius >= FULL && run.stem) continue;
    for (const at of cellsIn(run)) if (!covered(...at)) cells.set(`${at},${run.kind}`, { at, kind: run.kind });
  }

  const taken = new Set<string>();
  const free = (x: number, y: number, z: number, kind: number) =>
    cells.has(`${x},${y},${z},${kind}`) && !taken.has(`${x},${y},${z},${kind}`);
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
    for (let yy = y; yy < y + h; yy++)
      for (let zz = z; zz < z + l; zz++) for (let xx = x; xx < x + w; xx++) taken.add(`${xx},${yy},${zz},${kind}`);
    boxes.push({ low: [x, y, z], high: [x + w, y + h, z + l], radius: FULL, kind });
  }
  return boxes;
};

/** Faces closer than this share a plane */
const COPLANAR = 0.004;
const INSET = 0.005;
const MIN_SPAN = 0.06;

/**
 * Draw the corner cell of a same-width turn once: the run that yields it ends flush against the other's face. The carrying run
 * keeps it where only one carries, since Medium and Low draw only carrying wood; otherwise the earlier run does
 */
const drawnOf = (runs: Built['runs']) => {
  const drawn = new Map(runs.map((run) => [run, { low: [...run.low] as V3, high: [...run.high] as V3 }]));
  for (const run of runs) {
    const { turn } = run;
    if (!turn) continue;
    const [yields, keeps] = run.carries && !turn.carries ? [turn, run] : [run, turn];
    // The yielding run reaches past the corner only along its own axis
    const k = [0, 1, 2].find((k) => yields.high[k]! - yields.low[k]! > keeps.high[k]! - keeps.low[k]!)!;
    const [from, to] = [Math.max(run.low[k]!, turn.low[k]!), Math.min(run.high[k]!, turn.high[k]!)];
    if (from - yields.low[k]! < yields.high[k]! - to) drawn.get(yields)!.low[k] = to;
    else drawn.get(yields)!.high[k] = from;
  }
  return drawn;
};

/**
 * Pull thin runs' faces off cell planes and off the same-facing faces of earlier thin runs they touch, so no two faces fight
 * for depth. Earlier runs keep their faces, so carrying and thicker wood wins
 */
const separateThinRuns = (runs: Built['runs']) => {
  const near = (a: number, b: number) => Math.abs(a - b) < COPLANAR;
  const drawn = drawnOf(runs);
  const placed: Built['runs'] = [];
  const cells = new Map<string, number[]>();
  return runs.map((source) => {
    if (source.radius >= FULL) return source;
    const { turn: _, ...rest } = source;
    const run = { ...rest, ...drawn.get(source)! };
    const { low, high } = run;
    // Hash each placed run under every cell its box touches, so only neighbours are compared
    const keys: string[] = [];
    const [from, to] = [low.map((v) => Math.floor(v - COPLANAR)), high.map((v) => Math.floor(v + COPLANAR))];
    for (let y = from[1]!; y <= to[1]!; y++)
      for (let z = from[2]!; z <= to[2]!; z++) for (let x = from[0]!; x <= to[0]!; x++) keys.push(`${x},${y},${z}`);
    const others = [...new Set(keys.flatMap((key) => cells.get(key) ?? []))].map((n) => placed[n]!);
    const across = (other: Built['runs'][number], k: number) =>
      [0, 1, 2].every((m) => m === k || Math.min(high[m]!, other.high[m]!) - Math.max(low[m]!, other.low[m]!) > -COPLANAR);
    for (let k = 0; k < 3; k++) {
      const fights = (side: 'low' | 'high') =>
        near(run[side][k]!, Math.round(run[side][k]!)) || others.some((other) => across(other, k) && near(run[side][k]!, other[side][k]!));
      while (fights('low') && high[k]! - (low[k]! + INSET) >= MIN_SPAN) low[k]! += INSET;
      while (fights('high') && high[k]! - INSET - low[k]! >= MIN_SPAN) high[k]! -= INSET;
    }
    for (const key of keys) cells.set(key, [...(cells.get(key) ?? []), placed.length]);
    placed.push(run);
    return run;
  });
};

/** Order near runs first, then build each ring's supporting wood against its own leaf boxes */
export const rowOf = (built: Built, world: boolean) => {
  const far = world && built.clusters.length > 0 ? farBoxesOf(built.clusters) : { near: [], farthest: [] };
  const [near, ...rings] = massesOf(built, far);
  // Bench trees can draw either the layered crown or one box per cluster
  const [layered, massed] = [carryingOf(built.runs, near!), carryingOf(built.runs, rings[1]!)];
  for (const [n, run] of built.runs.entries()) run.carries = layered[n]! || massed[n]!;

  // Stable sorting preserves the original box order within each rod
  const order = (run: Built['runs'][number]) => (run.stem ? 0 : run.radius >= FULL ? 1 : run.carries ? 2 : 3);
  const runs = separateThinRuns([...built.runs].sort((a, b) => order(a) - order(b)));
  const boxed = runs.filter((run) => run.carries).length;
  if (!world) return { runs, boxed, rings: [[], [], [], []], far, near: near!, masses: rings, carried: [] };

  const stem = built.runs.filter((run) => run.radius >= FULL && run.stem);
  const palm = built.clusters.some((cluster) => cluster.kind === Kind.frond);
  const carried = rings.map((masses, ring) => {
    const carries = ring === 1 ? massed : carryingOf(built.runs, masses, ring >= HELD && !palm);
    return built.runs.filter((_, n) => carries[n]);
  });
  const woods = rings.map((masses, ring) => [
    ...stem,
    ...bakedWoodOf(
      carried[ring]!,
      masses.flatMap((mass) => mass.boxes),
    ),
  ]);
  return { runs, boxed, rings: woods, far, near: near!, masses: rings, carried };
};
