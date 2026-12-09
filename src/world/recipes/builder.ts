import { FULL } from './schema.ts';

/** Sink the trunk below its base so it meets sloping ground */
export const SINK = 2;

/** Radius in sixteenths at which a trunk spans two cells */
const THICK = 16;
const ROD_STEP = 0.4;
/** Maximum horizontal or vertical tread for a slanted rod, in cells */
const ROD_TREAD = 0.15;

export type V3 = [number, number, number];
export interface Built {
  runs: {
    low: V3;
    high: V3;
    radius: number;
    kind: number;
    stem?: boolean;
    carries?: boolean;
    /** The run this one turns from at the same width, sharing its corner cell */
    turn?: Built['runs'][number];
  }[];
  /** An isolated cluster keeps its own far box, preserving the gap above a low bough */
  clusters: { centre: V3; half: V3; box: boolean; kind: number; apart?: boolean }[];
  wood: number;
}

export const streamOf = (seed: number) => {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

export const builderOf = (wood: number) => {
  const built: Built = { runs: [], clusters: [], wood };
  const box = (low: V3, high: V3, radius: number, kind = wood) => built.runs.push({ low, high, radius, kind });

  /** Thin runs overlap past the centres of their end cells to keep joints solid at turns */
  const branch = (cells: V3[], from: number, to: number) => {
    const radiusAt = (n: number) => from + (to - from) * (cells.length < 2 ? 0 : n / (cells.length - 1));
    const bucket = (r: number) => (r >= THICK ? THICK : r >= FULL ? FULL : Math.min(Math.max(Math.round(r), 1), FULL - 1));
    let [prevAxis, prevR] = [-1, -1];
    const lay = (first: number, last: number, r: number, axis: number) => {
      const w = r / 16;
      const a = cells[first]!;
      const b = cells[last]!;
      const low: V3 = [0, 0, 0];
      const high: V3 = [0, 0, 0];
      for (let k = 0; k < 3; k++) {
        // A two-cell-wide run is centred on a cell boundary across its axis
        const middle = r >= THICK && k !== axis ? 0 : 0.5;
        if (k === axis && r >= FULL) [low[k], high[k]] = [Math.min(a[k]!, b[k]!) + 0.01, Math.max(a[k]!, b[k]!) + 0.99];
        else [low[k], high[k]] = [Math.min(a[k]!, b[k]!) + middle - w, Math.max(a[k]!, b[k]!) + middle + w];
      }
      const turn = r < FULL && r === prevR && axis !== prevAxis ? built.runs[built.runs.length - 1] : undefined;
      box(low, high, r);
      if (turn) built.runs[built.runs.length - 1]!.turn = turn;
      [prevAxis, prevR] = [axis, r];
    };
    if (cells.length === 1) return lay(0, 0, bucket(from), 1);
    const axisOf = (n: number) => [0, 1, 2].find((k) => cells[n + 1]![k] !== cells[n]![k])!;
    const radiusOf = (n: number) => bucket(Math.min((radiusAt(n) + radiusAt(n + 1)) / 2, from));
    let first = 0;
    for (let n = 1; n <= cells.length - 1; n++) {
      if (n === cells.length - 1 || axisOf(n) !== axisOf(first) || radiusOf(n) !== radiusOf(first)) {
        lay(first, n, radiusOf(first), axisOf(first));
        first = n;
      }
    }
  };

  const rod = (points: V3[], from: number, to: number, kind = wood) => {
    const lengths = [0];
    for (let n = 1; n < points.length; n++)
      lengths.push(
        lengths[n - 1]! +
          Math.hypot(points[n]![0] - points[n - 1]![0], points[n]![1] - points[n - 1]![1], points[n]![2] - points[n - 1]![2]),
      );
    const total = lengths[lengths.length - 1]!;
    // Use smaller steps on slants to limit the visible treads between overlapping boxes
    let slant = 0;
    for (let n = 1; n < points.length; n++) {
      const [a, b] = [points[n - 1]!, points[n]!];
      slant += Math.min(Math.hypot(b[0] - a[0], b[2] - a[2]), Math.abs(b[1] - a[1]));
    }
    const count = Math.max(1, Math.ceil(total / ROD_STEP), Math.ceil(slant / ROD_TREAD));
    const at = (s: number): V3 => {
      let n = 1;
      while (n < points.length - 1 && lengths[n]! < s) n++;
      const span = lengths[n]! - lengths[n - 1]!;
      const t = span > 0 ? (s - lengths[n - 1]!) / span : 0;
      const [a, b] = [points[n - 1]!, points[n]!];
      return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    };
    for (let n = 0; n < count; n++) {
      const [a, b] = [at((n / count) * total), at(((n + 1) / count) * total)];
      const r = Math.min(from + (to - from) * ((n + 0.5) / count), FULL - 0.5);
      const w = (0.15 + 0.07 * r) / 2;
      box(
        [Math.min(a[0], b[0]) - w, Math.min(a[1], b[1]) - w, Math.min(a[2], b[2]) - w],
        [Math.max(a[0], b[0]) + w, Math.max(a[1], b[1]) + w, Math.max(a[2], b[2]) + w],
        r,
        kind,
      );
    }
  };

  /** Step through x, z, then y so consecutive branch cells share a face */
  const limb = (points: V3[], from: number, to: number) => {
    const cells: V3[] = [cellOf(points[0]!)];
    for (const point of points.slice(1)) {
      const end = cellOf(point);
      const cell: V3 = [...cells[cells.length - 1]!];
      for (const k of [0, 2, 1]) {
        while (cell[k] !== end[k]) {
          cell[k] += Math.sign(end[k]! - cell[k]!);
          cells.push([...cell]);
        }
      }
    }
    branch(cells, from, to);
  };
  const vine = (at: V3, length: number, kind: number) => {
    const w = 2.5 / 16;
    box([at[0] + 0.5 - w, at[1] + 1 - length, at[2] + 0.5 - w], [at[0] + 0.5 + w, at[1] + 1, at[2] + 0.5 + w], 2.5, kind);
  };
  const blob = (centre: V3, half: V3, kind: number, apart = false) => built.clusters.push({ centre, half, box: false, kind, apart });
  const leafBox = (centre: V3, half: V3, kind: number) => built.clusters.push({ centre, half, box: true, kind });
  /** Mark all runs on this path as stem wood, retained in every ring */
  const trunk = (grow: () => void) => {
    const from = built.runs.length;
    grow();
    for (const run of built.runs.slice(from)) run.stem = true;
  };
  return { built, box, rod, limb, vine, blob, leafBox, trunk };
};

export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const along = (angle: number, out: number, up: number): V3 => [Math.cos(angle) * out, up, Math.sin(angle) * out];
export const cellOf = (p: V3): V3 => [Math.floor(p[0]), Math.floor(p[1]), Math.floor(p[2])];

const bend = (a: V3, b: V3, c: V3, t: number): V3 => {
  const [u, v, w] = [(1 - t) * (1 - t), 2 * t * (1 - t), t * t];
  return [u * a[0] + v * b[0] + w * c[0], u * a[1] + v * b[1] + w * c[1], u * a[2] + v * b[2] + w * c[2]];
};
export const outThenUp = (a: V3, c: V3): V3[] => {
  const knee: V3 = [a[0] + (c[0] - a[0]) * 0.75, a[1] + (c[1] - a[1]) * 0.15, a[2] + (c[2] - a[2]) * 0.75];
  return [a, bend(a, knee, c, 0.5), c];
};

/** Cardinal steps in quarter-turn order from +x */
export const WAYS = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
] as const;
export const wayNear = (angle: number) => ((Math.round(angle / (Math.PI / 2)) % 4) + 4) % 4;

/** Use golden-ratio spacing to distribute successive samples around a turn */
export const spread = (n: number, random: () => number) => (n * 0.618034 + random() * 0.15) % 1;

export const firstInside = (low: number) => Math.floor(low - 0.5) + 1;
export const endInside = (high: number) => Math.ceil(high - 0.5);
