import { FULL } from './schema.ts';

/**
 * Grows recipes on the CPU: a seeded stream of numbers, and a builder that lays a tree's wood as
 * runs along the axes, thin curves as rods of short boxes, and its leaves as clusters, with the
 * small vector helpers the species share.
 */

/** How far a trunk sinks into the ground, so none floats where the ground falls away from it. */
export const SINK = 2;

/** Wood this thick and over is two cells wide. */
const THICK = 16;

/** How far apart, in cells, the samples of a curve of thin wood lie. */
const ROD_STEP = 0.4;

/** How far, in cells, one sample of a slanting curve of thin wood steps across and up, at most. */
const ROD_TREAD = 0.15;

export type V3 = [number, number, number];
/** A recipe as built: its runs of wood, its leaf clusters and its wood's kind. */
export interface Built {
  runs: { low: V3; high: V3; radius: number; kind: number; stem?: boolean; carries?: boolean }[];
  /** A cluster `apart` keeps a far box of its own, so the far tree keeps the notch over it. */
  clusters: { centre: V3; half: V3; box: boolean; kind: number; apart?: boolean }[];
  wood: number;
}

/** A seeded stream of numbers from 0 to 1. */
export const streamOf = (seed: number) => {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

/**
 * Grows recipes into runs and clusters. A path of cells becomes runs along their axes, a run
 * through each stretch the path keeps its axis and its radius, so each turn of a branch is a joint
 * that both runs fill. Wood of radius 16 and over is two cells wide, its axis on the cells' corner.
 */
export const builderOf = (wood: number) => {
  const built: Built = { runs: [], clusters: [], wood };
  /** A box of wood, or of `kind`, from `low` to `high`, `radius` sixteenths thick. */
  const box = (low: V3, high: V3, radius: number, kind = wood) => built.runs.push({ low, high, radius, kind });
  /**
   * A branch through `cells`, its radius running from `from` to `to`, never growing outward, a post
   * as wide as its radius says, in whole sixteenths under `FULL`. Thin runs reach half their width
   * past the middles of their end cells, so the runs at a turn overlap in a joint as wide as the
   * thicker.
   */
  const branch = (cells: V3[], from: number, to: number) => {
    const radiusAt = (n: number) => from + (to - from) * (cells.length < 2 ? 0 : n / (cells.length - 1));
    const bucket = (r: number) => (r >= THICK ? THICK : r >= FULL ? FULL : Math.min(Math.max(Math.round(r), 1), FULL - 1));
    const lay = (first: number, last: number, r: number, axis: number) => {
      const w = r / 16;
      const a = cells[first]!;
      const b = cells[last]!;
      const low: V3 = [0, 0, 0];
      const high: V3 = [0, 0, 0];
      for (let k = 0; k < 3; k++) {
        // Across a thick run its axis stands on the corner; along any run it spans its cells
        const middle = r >= THICK && k !== axis ? 0 : 0.5;
        if (k === axis && r >= FULL) [low[k], high[k]] = [Math.min(a[k]!, b[k]!) + 0.01, Math.max(a[k]!, b[k]!) + 0.99];
        else [low[k], high[k]] = [Math.min(a[k]!, b[k]!) + middle - w, Math.max(a[k]!, b[k]!) + middle + w];
      }
      box(low, high, r);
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
  /**
   * Thin wood through `points` in turn, its radius running from `from` to `to`: short boxes, each
   * from one sample to the next, overlapping, so a curve leans through offsets smaller than a cell.
   */
  const rod = (points: V3[], from: number, to: number, kind = wood) => {
    const lengths = [0];
    for (let n = 1; n < points.length; n++) lengths.push(lengths[n - 1]! + Math.hypot(points[n]![0] - points[n - 1]![0], points[n]![1] - points[n - 1]![1], points[n]![2] - points[n - 1]![2]));
    const total = lengths[lengths.length - 1]!;
    // A slanting rod steps finer, so the lit treads and risers where its boxes overlap stay short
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
      box([Math.min(a[0], b[0]) - w, Math.min(a[1], b[1]) - w, Math.min(a[2], b[2]) - w], [Math.max(a[0], b[0]) + w, Math.max(a[1], b[1]) + w, Math.max(a[2], b[2]) + w], r, kind);
    }
  };
  /**
   * A limb through `points` in turn, each step squared into straight runs along x, then z, then up,
   * so it turns only at joints, its radius running from `from` at its first point to `to` at its
   * last: the way a limb carries less towards its tips.
   */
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
  /** A thin hanging vine, `length` cells down from the top of the cell `at`. */
  const vine = (at: V3, length: number, kind: number) => {
    const w = 2.5 / 16;
    box([at[0] + 0.5 - w, at[1] + 1 - length, at[2] + 0.5 - w], [at[0] + 0.5 + w, at[1] + 1, at[2] + 0.5 + w], 2.5, kind);
  };
  const blob = (centre: V3, half: V3, kind: number, apart = false) => built.clusters.push({ centre, half, box: false, kind, apart });
  const leafBox = (centre: V3, half: V3, kind: number) => built.clusters.push({ centre, half, box: true, kind });
  /** Grows wood with `grow` as the stem: the path from the foot up into the crown, which every ring draws whole. */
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

/** The point a quadratic curve from `a` past `b` to `c` reaches at `t`. */
const bend = (a: V3, b: V3, c: V3, t: number): V3 => {
  const [u, v, w] = [(1 - t) * (1 - t), 2 * t * (1 - t), t * t];
  return [u * a[0] + v * b[0] + w * c[0], u * a[1] + v * b[1] + w * c[1], u * a[2] + v * b[2] + w * c[2]];
};
/** Three points along a curve from `a` that leaves out level towards `c` and turns up into it. */
export const outThenUp = (a: V3, c: V3): V3[] => {
  const knee: V3 = [a[0] + (c[0] - a[0]) * 0.75, a[1] + (c[1] - a[1]) * 0.15, a[2] + (c[2] - a[2]) * 0.75];
  return [a, bend(a, knee, c, 0.5), c];
};

/** The four ways out from a trunk along the axes, as x and z, at angles 0, a quarter, a half and three quarters of a turn. */
export const WAYS = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
] as const;
/** The way of `WAYS` nearest `angle`. */
export const wayNear = (angle: number) => (((Math.round(angle / (Math.PI / 2)) % 4) + 4) % 4);

/** Spreads `n` values over 0 to 1 evenly and shuffled by the golden ratio. */
export const spread = (n: number, random: () => number) => (n * 0.618034 + random() * 0.15) % 1;

export const firstInside = (low: number) => Math.floor(low - 0.5) + 1;
export const endInside = (high: number) => Math.ceil(high - 0.5);
