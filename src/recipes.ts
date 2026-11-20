import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { barky, Kind, SEA } from './cells.ts';
import { columnAt, downhillOf, GIANT_TALL, GROVE, heightOf, OAK_TALL, PALM_TALL, recipeTrees, SMALL_GIANT_TALL, treeOf } from './land.ts';

/**
 * Trees built from a recipe: wood as axis-aligned runs with a radius in sixteenths of a cell, and
 * leaves as clusters at the branch ends. A recipe is a pure function of its seed, built once on the
 * CPU into a small table that the volume fill, the rings, the map fill and the twigs all read, so
 * the far tree is the body of the near one.
 *
 * Wood of radius 8 and over fills whole cells; thinner wood is a twig, drawn as a narrow post of its
 * own. A recipe's cells are relative to its foot, the first cell of air over the ground at the
 * trunk; the trunk's axis stands on a cell's corner for an even trunk and on its middle for an odd.
 */

/**
 * A template of the library: a recipe built once, which the bench's trees and the world's stand as,
 * turned. Its cells' bounds from the foot, its runs and clusters by first and count, its leaves'
 * lowest and highest cell, its wood's kind, how far round its foot the groves' own trees give way to
 * it, its stamp's first word, how many of its runs, first, the rings draw, its wood as each ring
 * past the finest draws it, by first and count, and its leaves in a few boxes for the rings past the
 * finest, followed by fewer for the farthest: where they start, then how many of each, the first in
 * its low byte. A world tree's runs come thickest first, its trunk first of all.
 */
export const Template = d.struct({
  low: d.vec3i,
  high: d.vec3i,
  runs: d.vec2u,
  clusters: d.vec2u,
  crown: d.vec2i,
  wood: d.u32,
  clear: d.f32,
  stamp: d.u32,
  boxed: d.u32,
  rings: d.arrayOf(d.vec2u, 4),
  far: d.vec2u,
});
/**
 * One of the bench's trees: its foot in the world, and its word, as `kindIn` takes it; then its
 * template's bounds, runs, clusters, crown, wood and clearing, which the rings and the twigs read.
 */
export const Recipe = d.struct({
  foot: d.vec3i,
  word: d.u32,
  low: d.vec3i,
  high: d.vec3i,
  runs: d.vec2u,
  clusters: d.vec2u,
  crown: d.vec2i,
  wood: d.u32,
  clear: d.f32,
});
/** A run of wood, or a vine: a box from the tree's foot, its radius in sixteenths of a cell, its tree and kind. */
export const Run = d.struct({ low: d.vec3f, high: d.vec3f, radius: d.f32, tree: d.u32, kind: d.u32 });
/** A cluster of leaves: a blob round `centre` as wide as `half` each way, or a solid box, and its kind. */
export const Cluster = d.struct({ centre: d.vec3f, half: d.vec3f, box: d.u32, kind: d.u32 });
/** How many trees' feet one workgroup settles. */
const SETTLING = 16;
/** How many trees a square of the index holds at most. */
export const SLOTS = 8;
/** A square of the index, `SQUARE` cells a side: the square it holds now, and the trees reaching into it, -1 past the last. */
const Square = d.struct({ key: d.vec2i, ids: d.arrayOf(d.i32, SLOTS) });
const NONE = tgpu.const(d.arrayOf(d.i32, SLOTS), Array.from({ length: SLOTS }, () => -1));
/** A box from `low` to `high`. */
export const Bounds = d.struct({ low: d.vec3f, high: d.vec3f });

/** The index's squares are 16 cells a side, 32 by 32 of them round the world, by their place modulo 32. */
const SQUARE = 16;
const SQUARES = 32;
const MAX_TREES = 32;
/** A stamp holds a cell in two bits, sixteen to a word: air, wood, leaf, or a leaf the dents may take. */
const [WOODEN, LEAFY, DENTED] = [1, 2, 3];
/**
 * The world's oaks: three sizes by `zoned`'s heights, 4 and 5, 6 and 7, and 8 and over, each in
 * `OAK_SEEDS` templates. A grove's square picks its seed so that no two neighbours share one.
 */
const OAK_SIZES = [0.65, 0.9, 1.1] as const;
const OAK_SEEDS = 16;
/** The world's giants: the smaller ones under the canopy in two sizes, then the grown ones in two, each in `GIANT_SEEDS` templates. */
const GIANT_SIZES = [0.35, 0.45, 0.85, 1] as const;
const GIANT_SEEDS = 12;
/** The world's palms: four leans, each in `PALM_SEEDS` templates, all leaning along +x before their turn. */
const PALM_LEANS = [0.2, 0.5, 0.8, 1] as const;
const PALM_SEEDS = 8;
/** Wood this thick and over fills whole cells. */
export const FULL = 8;
/**
 * The world's trees felled, by the grove square their trunk stands in, each square's tree its own:
 * a bit for each square `FELLED_SQUARES` across round the square `centre`, which the farthest
 * level the volume's trees fill reaches, at its place modulo `FELLED_SQUARES`, so a recentre
 * rewrites the bits and moves none.
 */
const FELLED_SQUARES = 256;
const FELLED_HALF = FELLED_SQUARES / 2;
const Felled = d.struct({ centre: d.vec2i, bits: d.arrayOf(d.u32, (FELLED_SQUARES * FELLED_SQUARES) / 32) });
/** Wood this thick and over is two cells wide. */
const THICK = 16;
/** Thin wood comes in two sizes, a branch and a twig, each well under a cell across. */
const [BRANCH, TWIG] = [6, 3];
/** Wood this thick and over the rings draw, a cell across where it is thinner. */
export const RINGED = 5;
/** A world tree's leaves past the finest ring stand in this many boxes. */
const FAR_BOXES = 4;
/** How far a buttress sinks into the ground, so none floats where the ground falls away from the trunk. */
const SINK = 2;
/** How wide wood of `radius` stands: thin wood narrower than its radius says, so it never passes for a cell. */
const widthOf = (radius: number) => (radius >= FULL ? radius / 8 : 0.15 + 0.07 * radius);
const NOWHERE_KEY = -0x40000000;
/** A blob's body is this many boxes, each this far out along each axis, in its half sizes. */
export const LAYERS = 3;
const LAYER_REACHES = [[1, 0.45, 1], [0.78, 0.7, 0.78], [0.48, 0.95, 0.48]] as const;
const LAYER_REACH = tgpu.const(d.arrayOf(d.vec3f, LAYERS), LAYER_REACHES.map(([x, y, z]) => d.vec3f(x, y, z)));
/** A root's thin wood, under the 5 the far rings draw, so they leave roots out. */
const ROOT = 4;
/** How far, in cells, a root's plate steps down from the one before, at most. */
const RISER = 0.12;
/** How far apart, in cells, the samples of a curve of thin wood lie. */
const ROD_STEP = 0.4;
/** How far, in cells, a palm frond runs out of the hub as a thin stalk before its leaves start. */
const STALK = 1.8;
/** How far, in cells, one sample of a slanting curve of thin wood steps across and up, at most. */
const ROD_TREAD = 0.15;

export type Species = 'oak' | 'giant' | 'palm';
/** A tree to grow: its species, its seed and its trunk's column; its size, 1 when grown; and a palm's lean, from 0 to 1. */
export interface Planted {
  readonly species: Species;
  readonly seed: number;
  readonly at: readonly [number, number];
  readonly size?: number;
  readonly lean?: number;
}

type V3 = [number, number, number];
interface Built {
  runs: { low: V3; high: V3; radius: number; kind: number; stem?: boolean }[];
  /** A cluster `apart` keeps a far box of its own, so the far tree keeps the notch over it. */
  clusters: { centre: V3; half: V3; box: boolean; kind: number; apart?: boolean }[];
  wood: number;
}

/** A seeded stream of numbers from 0 to 1. */
const streamOf = (seed: number) => {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

/** The cells a line from `a` to `b` passes through, each sharing a face with the one before. */
const walk = (a: V3, b: V3): V3[] => {
  const cell: V3 = [Math.floor(a[0]), Math.floor(a[1]), Math.floor(a[2])];
  const end: V3 = [Math.floor(b[0]), Math.floor(b[1]), Math.floor(b[2])];
  const dir = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const step = dir.map(Math.sign);
  const delta = dir.map((v) => (v === 0 ? Infinity : Math.abs(1 / v)));
  const next = [0, 1, 2].map((k) => (dir[k] === 0 ? Infinity : (dir[k]! > 0 ? cell[k]! + 1 - a[k]! : a[k]! - cell[k]!) * delta[k]!));
  const cells: V3[] = [[...cell]];
  for (let n = 0; n < 512 && (cell[0] !== end[0] || cell[1] !== end[1] || cell[2] !== end[2]); n++) {
    const k = next[0]! < next[1]! ? (next[0]! < next[2]! ? 0 : 2) : next[1]! < next[2]! ? 1 : 2;
    cell[k] += step[k]!;
    next[k] += delta[k]!;
    cells.push([...cell]);
  }
  return cells;
};

/**
 * Grows recipes into runs and clusters. A path of cells becomes runs along their axes, a run
 * through each stretch the path keeps its axis and its radius, so each turn of a branch is a joint
 * that both runs fill. Wood of radius 16 and over is two cells wide, its axis on the cells' corner.
 */
const builderOf = (wood: number) => {
  const built: Built = { runs: [], clusters: [], wood };
  /** A box of wood, or of `kind`, from `low` to `high`, `radius` sixteenths thick. */
  const box = (low: V3, high: V3, radius: number, kind = wood) => built.runs.push({ low, high, radius, kind });
  /**
   * A branch through `cells`, its radius running from `from` to `to`, never growing outward. Thin
   * runs reach half their width past the middles of their end cells, so the runs at a turn overlap
   * in a joint as wide as the thicker.
   */
  const branch = (cells: V3[], from: number, to: number) => {
    const radiusAt = (n: number) => from + (to - from) * (cells.length < 2 ? 0 : n / (cells.length - 1));
    const bucket = (r: number) => (r >= THICK ? THICK : r >= FULL ? FULL : r >= 4.5 ? BRANCH : TWIG);
    const lay = (first: number, last: number, r: number, axis: number) => {
      const w = widthOf(r) / 2;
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
      const w = widthOf(r) / 2;
      box([Math.min(a[0], b[0]) - w, Math.min(a[1], b[1]) - w, Math.min(a[2], b[2]) - w], [Math.max(a[0], b[0]) + w, Math.max(a[1], b[1]) + w, Math.max(a[2], b[2]) + w], r, kind);
    }
  };
  /**
   * A root from a trunk whose axis is `centre` and whose face is `from` cells out, along `angle` for
   * `reach` cells and bending `swing` radians by its end: a plate `height` cells up the bole at the
   * trunk that arches down into the soil, `thick` cells across at the trunk, losing width as it loses
   * height and ending under the grass, all of it thin wood, so no whole cell stands upright out of it.
   * A root that `forks` sends a lower, shorter one off to one side partway out.
   */
  const root = (centre: V3, from: number, angle: number, reach: number, height: number, thick: number, swing: number, forks: boolean, random: () => number) => {
    const at = (s: number) => {
      const a = angle + swing * (s / reach) ** 2;
      return [centre[0] + Math.cos(a) * (from + s), centre[2] + Math.sin(a) * (from + s)] as const;
    };
    const topAt = (s: number) => height * Math.pow(Math.max(0, 1 - s / reach), 1.6) - 0.3;
    // Plates, overlapping, so the root curves through offsets smaller than a cell, each stepping
    // down no more than `RISER`: thin wood under the far rings' notice. Where the ground falls away
    // from the trunk, the plates follow it down as they are drawn
    for (let s = 0; s < reach; ) {
      const slope = height * 1.6 * Math.pow(Math.max(0, 1 - s / reach), 0.6) / reach;
      // Low down, where the eye sees its treads from above, it steps finer still
      const riser = topAt(s) < 1.5 ? RISER / 2 : RISER;
      const step = Math.min(0.4, Math.max(0.05, riser / Math.max(slope, 1e-3)));
      const top = topAt(s + step / 2);
      if (top < 0) break;
      const [p, q] = [at(s), at(s + step)];
      const w = (thick / 2) * (0.25 + 0.75 * Math.pow(top / height, 0.5));
      box([Math.min(p[0], q[0]) - w, -SINK, Math.min(p[1], q[1]) - w], [Math.max(p[0], q[0]) + w, top, Math.max(p[1], q[1]) + w], ROOT);
      s += step;
    }
    if (!forks) return;
    const split = reach * (0.35 + random() * 0.15);
    const [x, z] = at(split);
    root([x, 0, z], 0, angle + swing * (split / reach) ** 2 + (random() < 0.5 ? -1 : 1) * (0.5 + random() * 0.3), reach * (0.4 + random() * 0.2), topAt(split) + 0.3, thick * 0.7, (random() - 0.5) * 0.6, false, random);
  };
  /**
   * A bough of whole cells from the cell `start` out along the axis way `way` of `WAYS`, in runs
   * `runs` cells long, each a cell higher than the last and starting over its last cell, so every
   * joint's end lies under the run after it. Returns its last cell.
   */
  const stairs = (start: V3, way: number, runs: readonly number[]) => {
    const [dx, dz] = WAYS[way]!;
    let at: V3 = [...start];
    for (const [n, run] of runs.entries()) {
      const end: V3 = [at[0] + dx * (run - 1), at[1], at[2] + dz * (run - 1)];
      box([Math.min(at[0], end[0]), at[1], Math.min(at[2], end[2])], [Math.max(at[0], end[0]) + 1, at[1] + 1, Math.max(at[2], end[2]) + 1], FULL);
      at = n === runs.length - 1 ? end : [end[0], end[1] + 1, end[2]];
    }
    return at;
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
  return { built, box, branch, rod, root, stairs, vine, blob, leafBox, trunk };
};

const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const along = (angle: number, out: number, up: number): V3 => [Math.cos(angle) * out, up, Math.sin(angle) * out];
const cellOf = (p: V3): V3 => [Math.floor(p[0]), Math.floor(p[1]), Math.floor(p[2])];

/** The point a quadratic curve from `a` past `b` to `c` reaches at `t`. */
const bend = (a: V3, b: V3, c: V3, t: number): V3 => {
  const [u, v, w] = [(1 - t) * (1 - t), 2 * t * (1 - t), t * t];
  return [u * a[0] + v * b[0] + w * c[0], u * a[1] + v * b[1] + w * c[1], u * a[2] + v * b[2] + w * c[2]];
};
/** `count` + 1 points along a curve from `a` that leaves out level towards `c` and turns up into it. */
const outThenUp = (a: V3, c: V3, count = 6): V3[] => {
  const knee: V3 = [a[0] + (c[0] - a[0]) * 0.75, a[1] + (c[1] - a[1]) * 0.15, a[2] + (c[2] - a[2]) * 0.75];
  return Array.from({ length: count + 1 }, (_, n) => bend(a, knee, c, n / count));
};

/** The four ways out from a trunk along the axes, as x and z, at angles 0, a quarter, a half and three quarters of a turn. */
const WAYS = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
] as const;
/** The way of `WAYS` nearest `angle`. */
const wayNear = (angle: number) => (((Math.round(angle / (Math.PI / 2)) % 4) + 4) % 4);

/** Spreads `n` values over 0 to 1 evenly and shuffled by the golden ratio. */
const spread = (n: number, random: () => number) => (n * 0.618034 + random() * 0.15) % 1;

/** `count` headings round a trunk at uneven gaps, no two in one line: never side by side, parallel or opposite. */
const rootWays = (count: number, random: () => number) => {
  let ways: number[] = [];
  for (let attempt = 0; attempt < 32; attempt++) {
    const gaps = Array.from({ length: count }, () => 0.6 + random());
    const sum = gaps.reduce((a, b) => a + b, 0);
    let at = random() * Math.PI * 2;
    ways = gaps.map((gap) => (at += (gap / sum) * Math.PI * 2));
    if (ways.every((a, i) => ways.every((b, j) => i === j || Math.abs(Math.sin(a - b)) > 0.4))) break;
  }
  return ways;
};

/**
 * A broadleaf oak of `size` 1 when grown, younger under it, its low bough reaching towards `open`:
 * a trunk two cells wide, one when young, on two unequal roots. A grown oak's low bough leaves
 * one face of the trunk at its fork and runs out in long runs with few risers under a mass of its
 * own, with daylight under it and a notch of sky over it; the trunk narrows to a leader of one cell
 * that climbs into the dome, a thin daughter bending up off it higher up and a third bough leaving the trunk
 * between. Leaf masses sit on twigs that leave the boughs out and then up, overlapping into a dome
 * with holes, wide and low or narrower and tall, leaning a little one way.
 */
const oak = (seed: number, size: number, open: number) => {
  const random = streamOf(seed);
  const { built, box, rod, root, stairs, blob, trunk } = builderOf(Kind.oakBark);
  const grown = size >= 0.8;
  const fork = Math.max(3, Math.round((5 + random() * 2.5) * size));
  // A grown trunk stands on the cells' corner, a young one in its cell
  const middle = grown ? 0 : 0.5;
  const half = grown ? 1 : 0.5;
  for (const [n, angle] of rootWays(2, random).entries()) {
    const big = n === 0 ? 1 : 0.6;
    root([middle, 0, middle], half, angle, ((1.8 + random()) * big * Math.max(size, 0.6) + 1.2), (1.8 + random() * 0.6) * big * Math.max(size, 0.6) + 0.5, grown ? 0.55 : 0.35, (random() - 0.5) * 0.8, false, random);
  }
  // The dome the masses lie on, from wide and low to narrower and tall, leaning a little one way
  const shape = random();
  const wide = (10 - 3 * shape) * size;
  const high = (4 + 3 * shape) * Math.max(size, 0.7);
  const lean = random() * Math.PI * 2;
  const dome = add([middle, fork + (4.5 + random() * 1.5) * size, middle], along(lean, random() * 2 * size, 0));
  const low = wayNear(open + (random() - 0.5) * 1.2);
  const reaches = (low * Math.PI) / 2;
  const boughs: { angle: number; end: V3 }[] = [];
  let lowEnd: V3;
  /** Where the leader ends, in its own mass. */
  let top: V3 = add(dome, [0, high * 0.45 - 1.2, 0]);
  if (grown) {
    trunk(() => box([-1, -SINK, -1], [1, fork + 1, 1], 20));
    // The trunk's cells on a way's face, or either across it
    const sideOf = (d: number) => (d > 0 ? 0 : d < 0 ? -1 : random() < 0.5 ? -1 : 0);
    const facing = (way: number, y: number): V3 => [sideOf(WAYS[way]![0]), y, sideOf(WAYS[way]![1])];
    const back = (low + 2) % 4;
    // The height: a leader of one cell off the trunk's back half that steps once further back as
    // it climbs, leaning off the reach, into the top mass
    const [bx, bz] = WAYS[back]!;
    const leader = facing(back, fork + 1);
    const jog = fork + 2 + Math.floor(random() * 2);
    const crest = Math.max(jog + 4, Math.round(dome[1] + high * 0.2));
    const leaned: V3 = [leader[0] + bx, jog, leader[2] + bz];
    trunk(() => {
      box(leader, [leader[0] + 1, jog + 1, leader[2] + 1], FULL);
      box(leaned, [leaned[0] + 1, crest, leaned[2] + 1], FULL);
    });
    top = [leaned[0] + 0.5, crest - 0.5, leaned[2] + 0.5];
    boughs.push({ angle: reaches + Math.PI, end: top });
    // The reach: a heavy limb off the low face three cells under the fork that rises as it leaves,
    // in overlapping steps each a cell higher, then narrows to thin wood climbing on out at a
    // third of a turn's slope into its own mass
    const base = add(stairs(facing(low, fork - 3), low, [2, 2, 2]), [0.5, 0.5, 0.5]);
    const out = Math.max(2, wide * 0.6 - 1.5);
    lowEnd = add(base, along(reaches, out, out * 0.65));
    rod([base, add(base, along(reaches, out * 0.5, out * 0.3)), lowEnd, add(lowEnd, along(reaches, 1.2, 1))], FULL - 0.5, BRANCH);
    // The daughter climbs off the leader steeply, away from the low bough or across it, in thin
    // wood that bends from out to up, so it never steps
    const daughter = random() < 0.5 ? back : (low + (random() < 0.5 ? 1 : 3)) % 4;
    const up = Math.min(jog + 1 + Math.floor(random() * 2), crest - 2);
    const climb = 3 + Math.floor(random() * 2);
    const [wx, wz] = WAYS[daughter]!;
    const start: V3 = [leaned[0] + 0.5, up + 0.5, leaned[2] + 0.5];
    const end = add(start, [wx * 2.5, climb, wz * 2.5]);
    rod([start, add(start, [wx * 1.4, climb * 0.35, wz * 1.4]), end], FULL - 0.5, BRANCH);
    boughs.push({ angle: (daughter * Math.PI) / 2, end });
    // A third bough off another face between the two, bending up in thin wood
    const third = [1, 3].map((k) => (low + k) % 4).find((way) => way !== daughter)!;
    const [tx, tz] = WAYS[third]!;
    const side: V3 = add(facing(third, fork), [0.5 + tx * 0.5, 0.5, 0.5 + tz * 0.5]);
    const tip = add(side, [tx * 3, 2.5, tz * 3]);
    rod([side, add(side, [tx * 2, 0.6, tz * 2]), tip], FULL - 0.5, BRANCH);
    boughs.push({ angle: (third * Math.PI) / 2, end: tip });
  } else {
    trunk(() => box([0, -SINK, 0], [1, fork + 1, 1], FULL));
    /** A bough from the trunk at `y` out along `angle`, `out` cells out and `up` cells up. */
    const bough = (angle: number, y: number, out: number, up: number, thick: boolean) => {
      const from: V3 = add([middle, y, middle], along(angle, half * 0.5, 0));
      const end = add(from, along(angle, out, up));
      rod(outThenUp(from, end), thick ? BRANCH + 1.5 : BRANCH, BRANCH - 1);
      boughs.push({ angle, end });
      return end;
    };
    const climbs = reaches + Math.PI + (random() - 0.5) * 0.8;
    bough(climbs, fork, wide * 0.15, high * 0.5 + 1.5, true);
    lowEnd = bough(reaches, fork - 1, wide * 0.75 + 1, 1 + random(), false);
    boughs.pop();
    bough(climbs + Math.PI / 2 + (random() - 0.5) * 0.4, fork, wide * 0.4, high * 0.35, false);
  }
  // The low bough's own mass, low and out round its tip; the far tree
  // keeps it apart, with the notch over it
  const lowHalf = (2.6 + random() * 0.6) * Math.max(size, 0.7);
  blob(add(lowEnd, along(reaches, grown ? 1.2 : 1, grown ? 1.1 : 0.6)), [lowHalf, 1.3, lowHalf * (0.85 + random() * 0.3)], Kind.leaf, true);
  // The dome's masses, none low over the low bough, so sky shows over its mass
  const masses = Math.round((12 + random() * 4) * Math.min(1, size + 0.15));
  const turn = random() * Math.PI * 2;
  for (let n = 0; n < masses; n++) {
    const angle = turn + ((n + (random() - 0.5) * 0.6) / masses) * Math.PI * 2;
    const rise = -0.2 + 0.9 * spread(n, random);
    if (Math.cos(angle - reaches) > 0.55 && rise < 0.55) continue;
    const tip = add(dome, along(angle, wide * Math.cos(rise) * (0.6 + random() * 0.15), high * Math.sin(rise)));
    const near = boughs.reduce((best, b) => (Math.cos(b.angle - angle) > Math.cos(best.angle - angle) ? b : best));
    const width = (2.6 + random() * 0.8) * Math.max(size, 0.75);
    // The twig starts inside its bough's last cell
    rod(outThenUp(near.end, add(tip, [0, -0.6, 0]), 4), grown ? BRANCH : TWIG + 1, TWIG);
    blob(add(tip, [0, 0.6, 0]), [width, 1.5 + random() * 0.4, width * (0.85 + random() * 0.3)], Kind.leaf);
  }
  // The top mass, round the leader's end
  blob(add(top, [0, 1.2, 0]), [3 * Math.max(size, 0.75), 2, 3 * Math.max(size, 0.75)], Kind.leaf);
  return built;
};

/**
 * A jungle tree of `size` 1 for a giant, down to a third for the smaller trees of the canopy under
 * it, a crown's lobe taller or shorter than its neighbours: a bole three cells wide narrowing to two
 * high up, one cell for a small tree, on three to five buttress roots at uneven angles, some forking,
 * each arching down into the soil; a leader on up into the highest mass; and three or four forks
 * leaving the bole high on different faces at staggered heights, each a thick cell and a whole cell
 * stepping up off the bole, then thin wood that splits into a bough that climbs and one that
 * reaches, each ending inside its own mass, the reaching one's set lower. One fork grows lower, its masses deeper, with sky over them, and the
 * giant carries masses on long side limbs under its canopy; or instead a dominant fork leaves the
 * bole low on one side for a lower crown of its own, off the bole's axis. Vines hang from it, the
 * longest thick.
 */
const giant = (seed: number, size: number) => {
  const random = streamOf(seed);
  const { built, box, branch, rod, root, vine, blob, trunk } = builderOf(Kind.giantBark);
  const grown = size >= 0.7;
  // Giants stand a crown's lobe apart in height, by their seed, so their crowns clear each other
  const tall = Math.max(9, Math.round((25 + 4 * ((seed >> 4) % 3) + random() * 5) * size));
  const scale = Math.max(size, 0.55);
  // A giant's upper bole stands on its cells' corner, a small tree's in its cell
  const middle = grown ? 1 : 0.5;
  trunk(() => {
    if (grown) {
      const narrows = Math.floor(tall * 0.55);
      box([-1, -SINK, -1], [2, narrows, 2], 24);
      box([0, narrows - 1, 0], [2, tall + 1, 2], 16);
    } else box([0, -SINK, 0], [1, tall + 1, 1], FULL);
  });
  const roots = grown ? 3 + Math.floor(random() * 3) : 2 + Math.floor(random() * 2);
  for (const angle of rootWays(roots, random)) {
    root([0.5, 0, 0.5], grown ? 1.5 : 0.5, angle, grown ? 4 + random() * 2.5 : 1.8 + random(), grown ? 3.5 + random() : 1.4 + random() * 0.6, grown ? 0.7 : 0.4, (random() - 0.5) * 0.9, grown && random() < 0.6, random);
  }
  const turn = random() * Math.PI * 2;
  // The leader, one cell of the bole on up into the highest mass
  const top: V3 = [middle, tall + (3 + random() * 3) * scale, middle];
  trunk(() => {
    if (grown) box([0, tall, 0], [1, top[1], 1], FULL);
    else rod([[0.5, tall + 0.5, 0.5], [0.5, top[1], 0.5]], BRANCH + 1, BRANCH);
  });
  blob(add(top, [0, 1, 0]), [4.4 * scale, 2, 4.4 * scale], Kind.leaf);
  const forks = grown ? 3 + Math.floor(random() * 2) : 2 + Math.floor(random() * 2);
  // Some grown giants carry a dominant fork low on one side, its crown lower and off the bole's
  // axis, in place of a lowered fork and the side limbs
  const sided = grown && random() < 0.4;
  const lowered = sided ? -1 : Math.floor(random() * forks);
  const placed: { centre: V3; half: V3 }[] = [];
  /** A mass over a fork's tip, or an outer one round it and lower, the tip lost inside it. */
  const mass = (tip: V3, deep: boolean, outer: boolean) => {
    const half: V3 = [(4.1 + random() * 1.1) * scale, (1.6 + random() * 0.4) * Math.max(scale, 0.8) * (deep ? 1.3 : 1), 0];
    half[2] = half[0] * (0.85 + random() * 0.3);
    const centre = add(tip, [0, half[1] * (outer ? -0.2 : 0.45), 0]);
    blob(centre, half, Kind.leaf);
    placed.push({ centre, half });
  };
  for (let n = 0; n < forks; n++) {
    const angle = turn + ((n + (random() - 0.5) * 0.35) / forks) * Math.PI * 2;
    const lower = n === lowered;
    const y = Math.round(tall - (lower ? 10 : 1 + ((n * 2) % 5)) * scale);
    const from = add([middle, y, middle], along(angle, grown ? 1.2 : 0.5, 0));
    const out = (3 + random()) * scale;
    const rise = (lower ? 1.5 : 2.5 + random()) * scale;
    const split = add(from, along(angle, out, rise));
    const side = random() < 0.5 ? -1 : 1;
    const climb = add(split, along(angle + 0.4 * side, (2 + random()) * scale, (lower ? 1.5 : 3 + random()) * scale));
    const reach = add(split, along(angle - 0.6 * side, (3.5 + random()) * scale, (lower ? 1.5 : 1 + random()) * scale));
    if (grown) {
      // A thick cell off the bole and a whole cell a step up and out, then thin wood climbs through
      // the split into both masses, so no square elbow or end shows against the sky
      const elbow = add(from, along(angle, 1.2, 1));
      branch(walk(from, add(from, along(angle, 0.6, 0))), THICK, THICK);
      branch(walk(add(from, along(angle, 0.6, 0)), elbow), FULL, FULL);
      rod([add(elbow, [0, 0.5, 0]), split, add(split, along(angle + 0.4 * side, 0.6, 1.2)), climb], FULL - 0.5, BRANCH);
      rod([split, add(split, along(angle - 0.6 * side, 1.6, 0.4)), reach], BRANCH + 1, BRANCH);
    } else {
      rod([from, split], BRANCH + 1.5, BRANCH);
      rod(outThenUp(split, climb, 4), BRANCH, TWIG + 1);
      rod(outThenUp(split, reach, 4), BRANCH, TWIG + 1);
    }
    mass(climb, false, false);
    mass(reach, lower, true);
  }
  if (!grown) return built;
  if (sided) {
    const angle = turn + Math.PI / forks;
    const from = add([middle, Math.round(tall * (0.45 + random() * 0.08)), middle], along(angle, 1.2, 0));
    const split = add(from, along(angle, 4 * scale, 3 * scale));
    // As the forks: a thick cell off the bole, a whole cell a step on, then thin wood into both masses
    const elbow = add(from, along(angle, 1.2, 1));
    branch(walk(from, add(from, along(angle, 0.6, 0))), THICK, THICK);
    branch(walk(add(from, along(angle, 0.6, 0)), elbow), FULL, FULL);
    const tip = add(split, along(angle + 0.35, (4.5 + random()) * scale, 1.5 * scale));
    rod([add(elbow, [0, 0.5, 0]), split, add(split, along(angle + 0.35, 2 * scale, 0.4 * scale)), tip], FULL - 0.5, BRANCH);
    const climb = add(split, along(angle - 0.5, 2 * scale, 4 * scale));
    rod([split, add(split, along(angle - 0.5, 0.8, 1.4)), climb], BRANCH + 1, BRANCH);
    const crown: V3 = [(5 + random() * 0.8) * scale, 2.6, (4.6 + random() * 0.8) * scale];
    blob(add(tip, [0, 0.8, 0]), crown, Kind.leaf, true);
    placed.push({ centre: add(tip, [0, 0.8, 0]), half: crown });
    blob(add(climb, [0, 1.2, 0]), [3.2 * scale, 1.8, 3.2 * scale], Kind.leaf);
  }
  const sides = sided ? 0 : 2;
  for (let n = 0; n < sides; n++) {
    const angle = turn + ((n * 2 + 1) / (forks * 2)) * Math.PI * 2 + n * Math.PI;
    // A side limb leaves the bole a whole cell, then rises narrowing in thin wood into a small mass
    // of its own, its tip inside it, so no square end shows against the sky
    const from = add([middle, tall - 11 - Math.floor(random() * 4), middle], along(angle, 1.2, 0));
    const reach = 2.5 + random();
    const tip = add(from, along(angle, reach + 3 + random(), 3.2));
    const stub = add(from, along(angle, 1, 0));
    branch(walk(from, stub), FULL, FULL);
    rod([stub, add(from, along(angle, reach * 0.8 + 1, 0.5)), add(from, along(angle, reach + 2, 1.6)), tip], FULL - 0.5, BRANCH);
    blob(add(tip, [0, 0.5, 0]), [2.4 + random() * 0.5, 1.5, 2.4 + random() * 0.5], Kind.leaf);
  }
  // Vines from the canopy's underside: the longest a thick strand that tapers, the rest thin
  const vines = 3 + Math.floor(random() * 3);
  for (let n = 0; n < vines; n++) {
    const { centre, half } = placed[Math.floor(random() * placed.length)]!;
    const at = cellOf(add(centre, [(random() - 0.5) * half[0] * 1.2, -half[1] * 0.8, (random() - 0.5) * half[2] * 1.2]));
    if (n === 0) rod([[at[0] + 0.5, at[1] + 1, at[2] + 0.5], [at[0] + 0.5, at[1] - 10, at[2] + 0.5]], 4.5, 2, Kind.leaf);
    else vine(at, 4 + Math.floor(random() * 6), Kind.leaf);
  }
  return built;
};

/** The small jungle trees' forms, by a template's place in its size: stacked, leaning, many-stemmed, flat. */
const CANOPY_FORMS = ['stacked', 'leaning', 'stems', 'flat', 'stacked', 'leaning', 'stems', 'stacked', 'leaning', 'flat', 'stems', 'stacked'] as const;

/**
 * A small jungle tree of the canopy under the giants, of `size` near 1, in the form `form`: a
 * stacked tree's crown two or three rounded masses, each over and beside the last and smaller; a
 * leaning tree's stepped trunk out to one side under two masses; a many-stemmed tree's two or
 * three trunks parting from one foot, a mass on each; a flat one's wide flat mass over a smaller
 * one. Every trunk stands in whole cells, on two or three small roots, and about a third of the
 * trees trail vines.
 */
const canopy = (seed: number, size: number, form: (typeof CANOPY_FORMS)[number]) => {
  const random = streamOf(seed);
  const { built, box, branch, rod, root, vine, blob, trunk } = builderOf(Kind.giantBark);
  const tall = Math.round((6 + random() * 3) * size);
  for (const angle of rootWays(2 + Math.floor(random() * 2), random)) root([0.5, 0, 0.5], 0.5, angle, 1.8 + random(), 1.4 + random() * 0.6, 0.4, (random() - 0.5) * 0.9, false, random);
  const turn = random() * Math.PI * 2;
  const masses: { centre: V3; half: V3 }[] = [];
  /** A rounded mass round `centre`, `wide` cells out and `deep` high each way. */
  const mass = (centre: V3, wide: number, deep: number) => {
    const half: V3 = [wide * size, deep * size, wide * size * (0.85 + random() * 0.3)];
    blob(centre, half, Kind.leaf);
    masses.push({ centre, half });
  };
  /** A trunk of whole cells from the cell middle `a` to `b`, with a twig on into its mass. */
  const stem = (a: V3, b: V3) => {
    const cells = walk(a, b);
    trunk(() => branch(cells, FULL, FULL));
    const last = cells[cells.length - 1]!;
    rod([add(last, [0.5, 0.5, 0.5]), add(last, [0.5, 2.5, 0.5])], BRANCH, TWIG + 1);
    return add(last, [0.5, 0.5, 0.5]);
  };
  box([0, -SINK, 0], [1, 2, 1], FULL);
  if (form === 'stacked') {
    const top = stem([0.5, 1.5, 0.5], [0.5, tall + 0.5, 0.5]);
    const count = 2 + Math.floor(random() * 2);
    let at: V3 = add(top, [0, 0.5, 0]);
    for (let n = 0; n < count; n++) {
      const shrink = 1 - n * 0.2;
      mass(at, (2.8 + random() * 0.6) * shrink, (2.4 + random() * 0.4) * shrink);
      if (n > 0) rod([add(top, [0, -1, 0]), at], BRANCH, TWIG + 1);
      at = add(at, along(turn + n * 2.3, 1 + random() * 0.8, (3 + random() * 0.6) * shrink));
    }
  } else if (form === 'leaning') {
    const out = (3 + random() * 2.5) * size;
    const top = stem([0.5, 1.5, 0.5], add([0.5, tall + 0.5, 0.5], along(turn, out, 0)));
    mass(add(top, [0, 1, 0]), 2.9 + random() * 0.5, 2.3 + random() * 0.3);
    mass(add(top, along(turn + Math.PI * (0.7 + random() * 0.6), 2 + random(), -1.5)), 2.2 + random() * 0.4, 2);
  } else if (form === 'stems') {
    const count = 2 + Math.floor(random() * 2);
    for (let n = 0; n < count; n++) {
      const angle = turn + (n / count) * Math.PI * 2 + (random() - 0.5) * 0.6;
      const top = stem([0.5, 1.5, 0.5], add([0.5, tall * (0.85 + random() * 0.4) + 0.5, 0.5], along(angle, (2 + random() * 1.5) * size, 0)));
      mass(add(top, along(angle, 0.6, 1.2)), 2.4 + random() * 0.5, 2.2 + random() * 0.4);
    }
  } else {
    const top = stem([0.5, 1.5, 0.5], [0.5, tall + 3.5, 0.5]);
    mass(add(top, [0, 1, 0]), 3.8 + random() * 0.8, 1.3 + random() * 0.2);
    mass(add(top, along(turn, 1.5, -1.8)), 2.2 + random() * 0.4, 1.4);
  }
  if (random() < 0.35) {
    const vines = 1 + Math.floor(random() * 3);
    for (let n = 0; n < vines; n++) {
      const { centre, half } = masses[Math.floor(random() * masses.length)]!;
      vine(cellOf(add(centre, [(random() - 0.5) * half[0] * 1.2, -half[1] * 0.8, (random() - 0.5) * half[2] * 1.2])), 3 + Math.floor(random() * 4), Kind.leaf);
    }
  }
  return built;
};

/**
 * A palm leaning `lean` of the way out towards `way`: a full cell at its foot, then thin wood that
 * leans a little more at each short step, narrowing to the hub, on a low flare towards its lean;
 * and six or seven fronds leaving the hub at staggered heights with gaps of sky between them, one
 * reaching long over the lean or to one side and the one across from it short, each rising briefly
 * and falling steeply far under the hub: a thin stalk out of the hub, then a cell wide, leaflets on
 * both sides of every other cell over the arch, then a strand thinner than a cell falling to its tip.
 */
const palm = (seed: number, way: number, lean: number) => {
  const random = streamOf(seed);
  const { built, box, rod, blob, leafBox, trunk } = builderOf(Kind.palmBark);
  const tall = 12 + Math.floor(random() * 3);
  const angle = way + (random() - 0.5) * 0.4;
  const sway = (2 + random() * 2) * (0.5 + lean);
  const at = (t: number): V3 => add([0.5, 0.6, 0.5], along(angle, sway * Math.pow(t, 1.8), (tall - 0.6) * t));
  box([0, -SINK, 0], [1, 1, 1], FULL);
  // A flare where the trunk meets the sand on the side it leans to, narrower than the trunk, and a
  // lower one past it
  for (const [out, half, top] of [[0.55, 0.4, 0.3], [0.95, 0.25, 0.08]] as const) {
    const [x, z] = [0.5 + Math.cos(angle) * out, 0.5 + Math.sin(angle) * out];
    box([x - half, -SINK, z - half], [x + half, top, z + half], FULL - 0.5);
  }
  trunk(() => rod(Array.from({ length: 25 }, (_, n) => at(n / 24)), FULL - 0.5, 4.5));
  const hub = at(1);
  blob(add(hub, [0, 0.3, 0]), [0.6, 0.5, 0.6], Kind.frond);
  const laid = new Set<string>();
  const leaf = (x: number, y: number, z: number) => {
    const key = `${x},${y},${z}`;
    if (laid.has(key)) return;
    laid.add(key);
    leafBox([x + 0.5, y + 0.5, z + 0.5], [0.5, 0.5, 0.5], Kind.frond);
  };
  const fronds = 6 + Math.floor(random() * 2);
  // Unequal gaps between the fronds, two of them wide enough to show sky
  const gaps = Array.from({ length: fronds }, (_, n) => (n < 2 ? 1.6 : 0.8) + random() * 0.4);
  const sum = gaps.reduce((a, b) => a + b, 0);
  // The first frond reaches long over the lean, which is the water's way, or out to one side; the
  // one most nearly across from it is short, and one of the others hangs lowest
  const reach = angle + (random() < 0.55 ? 0 : (random() < 0.5 ? -1 : 1) * (Math.PI / 2)) + (random() - 0.5) * 0.3;
  const headings: number[] = [];
  for (let n = 0, heading = reach; n < fronds; heading += (gaps[++n % fronds]! / sum) * Math.PI * 2) headings.push(heading);
  const short = headings.reduce((best, heading, n) => (Math.cos(heading - reach) < Math.cos(headings[best]! - reach) ? n : best), 1);
  const lowest = [...headings.keys()].filter((n) => n !== 0 && n !== short)[Math.floor(random() * (fronds - 2))]!;
  for (const [n, heading] of headings.entries()) {
    const long = n === 0;
    const length = (8.5 + random() * 2) * (long ? 1.3 : n === short ? 0.65 : 1);
    // Each frond leaves the hub rising, turns over within its first cell or two and falls ever
    // more steeply, its outer half 45 to 70 degrees under level, its tip far below the hub
    const [rise, fall] = [(56 + random() * 12) * (Math.PI / 180), Math.min(85, (68 + random() * 10) * (long ? 0.7 : n === lowest ? 1.08 : 1)) * (Math.PI / 180)];
    const across = Math.abs(Math.cos(heading)) >= Math.abs(Math.sin(heading)) ? 2 : 0;
    // The fronds leave the hub at heights spread over a cell
    let point: V3 = add(hub, [0, (spread(n, random) - 0.5) * 1.2, 0]);
    let count = 0;
    const strand: V3[] = [];
    // A thin stalk out of the hub, so the hub stays small with sky between the fronds
    const stalk: V3[] = [point];
    for (let s = 0; s <= length; s += 0.2) {
      const pitch = rise - (rise + fall) * (1 - Math.pow(1 - s / length, 2.2));
      point = add(point, along(heading, 0.2 * Math.cos(pitch), 0.2 * Math.sin(pitch)));
      if (s < STALK) {
        stalk.push(point);
        continue;
      }
      // Past its crest the frond narrows to a strand thinner than a cell, down to its tip
      if (s > length * 0.55) {
        strand.push(point);
        continue;
      }
      const cell = cellOf(point);
      if (laid.has(`${cell[0]},${cell[1]},${cell[2]}`)) continue;
      leaf(...cell);
      strand.splice(0, strand.length, add(cell, [0.5, 0.5, 0.5]));
      const beside = (sides: readonly number[]) => {
        for (const side of sides) {
          const out: V3 = [...cell];
          out[across] += side;
          leaf(...out);
        }
      };
      // Leaflets on every other cell over the arch
      if (s > 2.6 && count++ % 2 === 0) beside([-1, 1]);
    }
    rod(stalk, 4.5, 4.5, Kind.frond);
    rod(strand, 4.5, TWIG, Kind.frond);
  }
  return built;
};

/** The bench's stands north of the spawn: a jungle patch of giants over smaller trees on the meadow, a wood edge of oaks inland of the shore, palms along the sand. */
export const BENCH: readonly Planted[] = [
  { species: 'oak', seed: 0x0a4, at: [3690, -2814] },
  { species: 'oak', seed: 0x1b7, at: [3677, -2806], size: 0.8 },
  { species: 'oak', seed: 0x2c3, at: [3667, -2818], size: 1.1 },
  { species: 'oak', seed: 0x3d9, at: [3686, -2828], size: 0.65 },
  { species: 'oak', seed: 0x4e1, at: [3673, -2832], size: 0.9 },
  { species: 'oak', seed: 0x5f2, at: [3655, -2827], size: 1.15 },
  { species: 'oak', seed: 0x60a, at: [3662, -2842], size: 0.7 },
  { species: 'oak', seed: 0x71c, at: [3679, -2843], size: 0.6 },
  { species: 'giant', seed: 0x91a, at: [3734, -2768] },
  { species: 'giant', seed: 0xa2b, at: [3708, -2772], size: 0.9 },
  { species: 'giant', seed: 0xb3c, at: [3697, -2752], size: 0.8 },
  { species: 'giant', seed: 0xc4d, at: [3722, -2756], size: 0.4 },
  { species: 'giant', seed: 0xd5e, at: [3719, -2780], size: 0.35 },
  { species: 'giant', seed: 0xe6f, at: [3711, -2759], size: 0.45 },
  { species: 'giant', seed: 0xf70, at: [3690, -2765], size: 0.4 },
  { species: 'palm', seed: 0x9a1, at: [3702, -2834] },
  { species: 'palm', seed: 0x9b2, at: [3714, -2821], lean: 0.2 },
  { species: 'palm', seed: 0x9c3, at: [3723, -2809], lean: 0.8 },
  { species: 'palm', seed: 0x9d4, at: [3732, -2799], lean: 1 },
  { species: 'palm', seed: 0x9e5, at: [3746, -2789], lean: 0.4 },
];
/** Where `?bench=trees` stands the player: south of the stands on the meadow, the jungle nearest, looking at them. */
export const BENCH_SPAWN = { position: [3688.5, 70, -2722.5], yaw: -0.35, pitch: 0.16 } as const;

const grow = (tree: Planted): Built => {
  // The oaks' low boughs reach out over the beach, north-east of them
  if (tree.species === 'oak') return oak(tree.seed, tree.size ?? 1, -Math.PI / 4);
  if (tree.species === 'giant') return giant(tree.seed, tree.size ?? 1);
  // Out over the sea, which lies north-east of the bench's shore
  return palm(tree.seed, -Math.PI / 4, tree.lean ?? 0.6);
};

/** A template as the CPU builds it: its recipe, its bounds, crown and clearing, and its stamp. */
interface Built2 {
  built: Built;
  low: V3;
  high: V3;
  crown: [number, number];
  clear: number;
  stamp: Uint32Array;
}

/**
 * A world tree's clusters gathered into `FAR_BOXES` boxes for the far rings: each cluster kept
 * `apart` in a box of its own, the rest each round the clusters nearest one of their middles, which
 * start at clusters far apart and move to their clusters' middles. Then the farthest rings' boxes:
 * those kept apart again, and one round the rest.
 */
const farBoxesOf = (clusters: Built['clusters']) => {
  const apart = clusters.filter((cluster) => cluster.apart);
  const leaves = clusters.filter((cluster) => !cluster.apart);
  const gap = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const middles: V3[] = [leaves[0]!.centre];
  const nearest = (at: V3) => Math.min(...middles.map((middle) => gap(middle, at)));
  while (middles.length < Math.min(FAR_BOXES - apart.length, leaves.length)) middles.push(leaves.reduce((best, cluster) => (nearest(cluster.centre) > nearest(best.centre) ? cluster : best)).centre);
  let groups: Built['clusters'][] = [];
  for (let round = 0; round < 8; round++) {
    groups = middles.map(() => []);
    for (const cluster of leaves) groups[middles.reduce((best, middle, k) => (gap(middle, cluster.centre) < gap(middles[best]!, cluster.centre) ? k : best), 0)]!.push(cluster);
    for (const [n, group] of groups.entries()) if (group.length) middles[n] = [0, 1, 2].map((k) => group.reduce((sum, cluster) => sum + cluster.centre[k]!, 0) / group.length) as V3;
  }
  const around = (group: Built['clusters']) => {
    const low = [0, 1, 2].map((k) => Math.min(...group.map((cluster) => cluster.centre[k]! - cluster.half[k]!)));
    const high = [0, 1, 2].map((k) => Math.max(...group.map((cluster) => cluster.centre[k]! + cluster.half[k]!)));
    return { centre: low.map((v, k) => (v + high[k]!) / 2) as V3, half: low.map((v, k) => (high[k]! - v) / 2) as V3, box: false, kind: group[0]!.kind };
  };
  const kept = apart.map((cluster) => around([cluster]));
  return { near: [...kept, ...groups.filter((group) => group.length).map(around)], farthest: [...kept, around(leaves)] };
};

/** The grid a world tree's wood stands on in the second ring past the finest, where its leaves stand in a few far boxes. */
const COARSE = 4;
/** How much of a blob's half a ring past the finest draws, its whole mass but a little. */
const MASS = [0.95, 0.8, 0.95] as const;

/** A box from `low` to `high`, a leaf box as a ring draws it. */
type Box = { low: V3; high: V3 };
/** The box round `centre` reaching `half` scaled by `reach` each way. */
const reaching = (centre: V3, half: V3, reach: readonly number[]): Box => ({
  low: centre.map((v, k) => v - half[k]! * reach[k]!) as V3,
  high: centre.map((v, k) => v + half[k]! * reach[k]!) as V3,
});

/**
 * A world tree's wood in the boxes a ring walks: the cells its whole wood but its stem's takes,
 * and its thin wood that the rings stand a cell across, but those its leaves' boxes `hidden` in
 * that ring fill, each cell of the `grid` that holds any of them, merged into boxes, so a rod's
 * many boxes are walked once, here.
 */
const bakedWoodOf = (runs: Built['runs'], grid: number, hidden: Box[]) => {
  const covered = (x: number, y: number, z: number) =>
    hidden.some(({ low, high }) => [x, y, z].every((v, k) => v + 0.5 > low[k]! && v + 0.5 < high[k]!));
  const cells = new Map<string, { at: V3; kind: number }>();
  for (const run of runs) {
    const whole = run.radius >= FULL;
    if (run.radius < RINGED || (whole && run.stem)) continue;
    // The cells whose middles lie inside it, a cell across where thin wood is thinner than one
    const [first, last] = [[0, 0, 0], [0, 0, 0]];
    for (let k = 0; k < 3; k++) {
      let [a, b] = [run.low[k]!, run.high[k]!];
      if (!whole && b - a < 1) [a, b] = [Math.floor((a + b) * 0.5), Math.floor((a + b) * 0.5) + 1];
      [first[k], last[k]] = [Math.floor(a - 0.5) + 1, Math.ceil(b - 0.5) - 1];
    }
    for (let y = first[1]!; y <= last[1]!; y++) {
      for (let z = first[2]!; z <= last[2]!; z++) {
        for (let x = first[0]!; x <= last[0]!; x++) {
          if (covered(x, y, z)) continue;
          const at: V3 = [Math.floor(x / grid), Math.floor(y / grid), Math.floor(z / grid)];
          cells.set(`${at},${run.kind}`, { at, kind: run.kind });
        }
      }
    }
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
    boxes.push({ low: [x * grid, y * grid, z * grid], high: [(x + w) * grid, (y + h) * grid, (z + l) * grid], radius: FULL, kind });
  }
  return boxes;
};

/**
 * A world tree's wood as each ring draws it, cells 1, 2, 4 and 8 or more wide, no finer than its
 * leaves there and none they hide: its stem, and its other wood baked from the boxes its leaves
 * stand in there; from a grove's spacing out its stem alone, a palm's trunk and stalks baked too.
 */
const ringsWoodOf = (built: Built, far: { near: Built['clusters']; farthest: Built['clusters'] }, palm: boolean) => {
  const stem = built.runs.filter((run) => run.radius >= FULL && run.stem);
  const bodies = (clusters: Built['clusters'], reaches: readonly (readonly number[])[]) =>
    clusters.flatMap((cluster) => (cluster.box ? [reaching(cluster.centre, cluster.half, [1, 1, 1])] : reaches.map((reach) => reaching(cluster.centre, cluster.half, reach))));
  const finest = bodies(built.clusters, [LAYER_REACHES[0], LAYER_REACHES[2]]);
  return [
    [...stem, ...bakedWoodOf(built.runs, 1, finest)],
    [...stem, ...bakedWoodOf(built.runs, palm ? 1 : 2, bodies(built.clusters, [MASS]))],
    [...stem, ...bakedWoodOf(built.runs, palm ? 1 : COARSE, bodies(far.near, [MASS]))],
    palm ? [...stem, ...bakedWoodOf(built.runs, 1, bodies(far.farthest, [MASS]))] : stem,
  ];
};

/** Bounds, crown, clearing and stamp of a built recipe. */
const templateOf = (built: Built): Built2 => {
  const low: V3 = [Infinity, Infinity, Infinity];
  const high: V3 = [-Infinity, -Infinity, -Infinity];
  const span = (a: V3, b: V3) => {
    for (let k = 0; k < 3; k++) {
      low[k] = Math.min(low[k]!, Math.floor(a[k]!));
      high[k] = Math.max(high[k]!, Math.ceil(b[k]!));
    }
  };
  for (const run of built.runs) span(run.low, run.high);
  let [crownLow, crownHigh] = [Infinity, -Infinity];
  for (const cluster of built.clusters) {
    const reach = cluster.box ? cluster.half : (cluster.half.map((h) => h * 1.15) as V3);
    span(add(cluster.centre, reach.map((v) => -v) as V3), add(cluster.centre, reach));
    crownLow = Math.min(crownLow, Math.floor(cluster.centre[1] - cluster.half[1]));
    crownHigh = Math.max(crownHigh, Math.ceil(cluster.centre[1] + cluster.half[1]));
  }
  const clear = Math.max(-low[0], high[0], -low[2], high[2]) + 3;
  // The cells as `kindIn` reads them, x fastest, then z, then y: wood over leaves, a leaf held
  // whole over one the dents may take
  const size = [high[0] - low[0], high[1] - low[1], high[2] - low[2]];
  const codes = new Uint8Array(size[0]! * size[1]! * size[2]!);
  const fill = (a: V3, b: V3, code: number) => {
    // The cells whose middles lie strictly inside the box
    const first = a.map((v) => Math.floor(v - 0.5) + 1);
    const last = b.map((v) => Math.ceil(v - 0.5) - 1);
    for (let y = Math.max(first[1]!, low[1]); y <= Math.min(last[1]!, high[1] - 1); y++) {
      for (let z = Math.max(first[2]!, low[2]); z <= Math.min(last[2]!, high[2] - 1); z++) {
        for (let x = Math.max(first[0]!, low[0]); x <= Math.min(last[0]!, high[0] - 1); x++) {
          const at = x - low[0] + size[0]! * (z - low[2] + size[2]! * (y - low[1]));
          const had = codes[at]!;
          if (had === WOODEN || had === code || (had === LEAFY && code === DENTED)) continue;
          codes[at] = code;
        }
      }
    }
  };
  for (const run of built.runs) if (run.radius >= FULL) fill(run.low, run.high, WOODEN);
  for (const cluster of built.clusters) {
    if (cluster.box) {
      fill(add(cluster.centre, cluster.half.map((v) => -v) as V3), add(cluster.centre, cluster.half), LEAFY);
      continue;
    }
    for (const [x, y, z] of LAYER_REACHES) {
      const reach: V3 = [cluster.half[0] * x, cluster.half[1] * y, cluster.half[2] * z];
      const [a, b] = [add(cluster.centre, reach.map((v) => -v) as V3), add(cluster.centre, reach)];
      fill(a.map((v) => v + 1) as V3, b.map((v) => v - 1) as V3, LEAFY);
      fill(a, b, DENTED);
    }
  }
  // Wood keeps the leaves round it: a blob's outer cells beside wood take no dents, and a limb's
  // end that reaches its crown grows leaves on its open sides, so no tip pokes out of its mass
  const cellAt = (x: number, y: number, z: number) =>
    x < 0 || y < 0 || z < 0 || x >= size[0]! || y >= size[1]! || z >= size[2]! ? -1 : x + size[0]! * (z + size[2]! * y);
  const SIDES = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as const;
  const leafCode = (code: number) => code === LEAFY || code === DENTED;
  const covered: number[] = [];
  for (let y = 0; y < size[1]!; y++) {
    for (let z = 0; z < size[2]!; z++) {
      for (let x = 0; x < size[0]!; x++) {
        if (codes[cellAt(x, y, z)] !== WOODEN) continue;
        let wood = 0;
        let crowned = false;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dz = -1; dz <= 1; dz++) {
            for (let dx = -1; dx <= 1; dx++) {
              const at = cellAt(x + dx, y + dy, z + dz);
              if (at < 0 || (dx === 0 && dy === 0 && dz === 0)) continue;
              if (codes[at] === WOODEN) wood++;
              else if (leafCode(codes[at]!)) crowned = true;
            }
          }
        }
        for (const [dx, dy, dz] of SIDES) {
          const at = cellAt(x + dx, y + dy, z + dz);
          if (at < 0) continue;
          if (codes[at] === DENTED || (codes[at] === 0 && crowned && wood <= 1)) covered.push(at);
        }
      }
    }
  }
  for (const at of covered) codes[at] = LEAFY;
  const stamp = new Uint32Array(Math.ceil(codes.length / 16));
  for (let n = 0; n < codes.length; n++) stamp[n >>> 4]! |= codes[n]! << ((n & 15) * 2);
  return { built, low, high, crown: [crownLow, crownHigh], clear, stamp };
};

/** What `create` grows: the bench's trees, and with `world` the world's oaks in place of the groves' broadleaves. */
export interface Growing {
  readonly world?: boolean;
}

/**
 * Creates the template library and the table of `planted`'s trees. The bench's trees each stand as
 * a template of their own; with `world`, the world's broadleaf and amber groves stand as oaks
 * picked from the library by their square. Their feet settle on the ground on the GPU, from the
 * land itself; everything else is built here, once.
 */
export function create(root: TgpuRoot, planted: readonly Planted[] = [], growing: Growing = {}) {
  const world = growing.world === true;
  // The bench's templates first, a tree's at its row's index, then the world's oaks
  const templates = planted.slice(0, MAX_TREES).map((tree) => templateOf(grow(tree)));
  const OAKS = templates.length;
  const GIANTS = OAKS + OAK_SIZES.length * OAK_SEEDS;
  const PALMS = GIANTS + GIANT_SIZES.length * GIANT_SEEDS;
  if (world) {
    for (const [bucket, size] of OAK_SIZES.entries()) {
      for (let n = 0; n < OAK_SEEDS; n++) templates.push(templateOf(oak(0x5a0 + bucket * 0x101 + n * 0x9e3, size, 0)));
    }
    for (const [bucket, size] of GIANT_SIZES.entries()) {
      // The canopy's small trees under the giants in all their forms, then the giants
      for (let n = 0; n < GIANT_SEEDS; n++) templates.push(templateOf(size < 0.7 ? canopy(0x7b1 + bucket * 0x10 + n * 0x131, size / 0.4, CANOPY_FORMS[n]!) : giant(0x7b1 + bucket * 0x10 + n * 0x131, size)));
    }
    for (const [bucket, lean] of PALM_LEANS.entries()) {
      for (let n = 0; n < PALM_SEEDS; n++) templates.push(templateOf(palm(0x3c5 + bucket * 0x17 + n * 0x2b9, 0, lean)));
    }
  }

  const templateRows: d.Infer<typeof Template>[] = [];
  const runRows: d.Infer<typeof Run>[] = [];
  const clusterRows: d.Infer<typeof Cluster>[] = [];
  const stamps: number[] = [];
  for (const [id, template] of templates.entries()) {
    const { built, low, high, crown, clear, stamp } = template;
    // A bench template's runs name its tree, which the twigs read
    const tree = id < OAKS ? id : 0;
    const far = id >= OAKS && built.clusters.length > 0 ? farBoxesOf(built.clusters) : { near: [], farthest: [] };
    // A world tree's stem first, from its foot up, then its whole wood, then the thin wood that
    // carries its masses, each rod's boxes kept in turn so the rings take a rod cell by cell, then
    // its fine twigs
    const order = (run: (typeof built.runs)[number]) => (run.stem ? 0 : run.radius >= FULL ? 1 : run.radius >= RINGED ? 2 : 3);
    if (id >= OAKS) built.runs.sort((a, b) => order(a) - order(b));
    const baked = id < OAKS ? [[], [], [], []] : ringsWoodOf(built, far, id >= PALMS);
    const firsts: number[] = [];
    let next = runRows.length + built.runs.length;
    for (const wood of baked) {
      firsts.push(next);
      next += wood.length;
    }
    const rings = baked.map((wood, ring) => d.vec2u(firsts[ring]!, wood.length));
    templateRows.push({
      low: d.vec3i(...low),
      high: d.vec3i(...high),
      runs: d.vec2u(runRows.length, built.runs.length),
      clusters: d.vec2u(clusterRows.length, built.clusters.length),
      crown: d.vec2i(...crown),
      wood: built.wood,
      clear,
      stamp: stamps.length,
      boxed: id >= OAKS ? built.runs.filter((run) => run.stem || run.radius >= RINGED).length : built.runs.length,
      rings,
      far: d.vec2u(clusterRows.length + built.clusters.length, far.near.length | (far.farthest.length << 8)),
    });
    for (const run of [...built.runs, ...baked.flat()]) runRows.push({ low: d.vec3f(...run.low), high: d.vec3f(...run.high), radius: run.radius, tree, kind: run.kind });
    for (const cluster of [...built.clusters, ...far.near, ...far.farthest]) clusterRows.push({ centre: d.vec3f(...cluster.centre), half: d.vec3f(...cluster.half), box: cluster.box ? 1 : 0, kind: cluster.kind });
    for (const word of stamp) stamps.push(word);
  }
  // The bench's runs come first, so the twigs draw those alone
  const benchRuns = OAKS ? templateRows[OAKS - 1]!.runs.x + templateRows[OAKS - 1]!.runs.y : 0;

  // The lowest cell any template reaches from its foot, and the highest a bench template does
  const LOWEST = Math.min(0, ...templateRows.map((row) => row.low.y));
  const HIGHEST = Math.max(0, ...templateRows.slice(0, OAKS).map((row) => row.high.y));

  const table: d.Infer<typeof Recipe>[] = [];
  const index = Array.from({ length: SQUARES * SQUARES }, () => ({ key: d.vec2i(NOWHERE_KEY), ids: Array.from({ length: SLOTS }, () => -1) }));
  for (const [id, tree] of planted.slice(0, MAX_TREES).entries()) {
    const row = templateRows[id]!;
    const leaf = templates[id]!.built.clusters[0]?.kind ?? Kind.leaf;
    table.push({ foot: d.vec3i(tree.at[0], 0, tree.at[1]), word: id | (leaf << 11), low: row.low, high: row.high, runs: row.runs, clusters: row.clusters, crown: row.crown, wood: row.wood, clear: row.clear });
    // The tree, and the groves it clears, reach every square they cover
    const reach = Math.max(row.clear, -row.low.x, row.high.x, -row.low.z, row.high.z);
    for (let z = Math.floor((tree.at[1] - reach) / SQUARE); z <= Math.floor((tree.at[1] + reach) / SQUARE); z++) {
      for (let x = Math.floor((tree.at[0] - reach) / SQUARE); x <= Math.floor((tree.at[0] + reach) / SQUARE); x++) {
        const slot = (((z % SQUARES) + SQUARES) % SQUARES) * SQUARES + (((x % SQUARES) + SQUARES) % SQUARES);
        const entry = index[slot]!;
        if (entry.key.x !== x || entry.key.y !== z) Object.assign(entry, { key: d.vec2i(x, z), ids: Array.from({ length: SLOTS }, () => -1) });
        const free = entry.ids.indexOf(-1);
        if (free < 0) throw new Error(`More than ${SLOTS} trees reach the square at ${x * SQUARE}, ${z * SQUARE}`);
        entry.ids[free] = id;
      }
    }
  }

  /** The bench's rows, the index's squares, the library's templates, and the runs, clusters and stamps the templates hold. */
  const Table = d.struct({
    trees: d.arrayOf(Recipe, MAX_TREES),
    squares: d.arrayOf(Square, SQUARES * SQUARES),
    templates: d.arrayOf(Template, Math.max(templateRows.length, 1)),
    runs: d.arrayOf(Run, Math.max(runRows.length, 1)),
    clusters: d.arrayOf(Cluster, Math.max(clusterRows.length, 1)),
    stamps: d.arrayOf(d.u32, Math.max(stamps.length, 1)),
  });
  // One buffer, so a kernel that reads the trees binds one buffer for them
  const held = root.createBuffer(Table).$usage('storage');
  const padded = <T>(rows: T[], length: number, empty: T) => [...rows, ...Array.from({ length: length - rows.length }, () => empty)];
  held.write({
    trees: padded(table, MAX_TREES, { foot: d.vec3i(), word: 0, low: d.vec3i(), high: d.vec3i(), runs: d.vec2u(), clusters: d.vec2u(), crown: d.vec2i(), wood: 0, clear: 0 }),
    squares: index,
    templates: padded(templateRows, Math.max(templateRows.length, 1), { low: d.vec3i(), high: d.vec3i(), runs: d.vec2u(), clusters: d.vec2u(), crown: d.vec2i(), wood: 0, clear: 0, stamp: 0, boxed: 0, rings: [d.vec2u(), d.vec2u(), d.vec2u(), d.vec2u()], far: d.vec2u() }),
    runs: padded(runRows, Math.max(runRows.length, 1), { low: d.vec3f(), high: d.vec3f(), radius: 0, tree: 0, kind: 0 }),
    clusters: padded(clusterRows, Math.max(clusterRows.length, 1), { centre: d.vec3f(), half: d.vec3f(), box: 0, kind: 0 }),
    stamps: padded(stamps, Math.max(stamps.length, 1), 0),
  });
  const read = held.as('readonly');
  const fellings = root.createBuffer(Felled).$usage('storage');
  const felled = fellings.as('readonly');
  /** Every square felled this session, by key, which the bits hold round their centre. */
  const fellAt = new Map<string, [number, number]>();
  let felledCentre: [number, number] | undefined;
  const writeFelled = () => {
    const [cx, cz] = felledCentre ?? [0, 0];
    const bits = new Uint32Array((FELLED_SQUARES * FELLED_SQUARES) / 32);
    for (const [sx, sz] of fellAt.values()) {
      if (Math.abs(sx - cx) >= FELLED_HALF || Math.abs(sz - cz) >= FELLED_HALF) continue;
      const bit = ((sz & (FELLED_SQUARES - 1)) << 8) | (sx & (FELLED_SQUARES - 1));
      bits[bit >>> 5]! |= 1 << (bit & 31);
    }
    fellings.write({ centre: d.vec2i(cx, cz), bits: Array.from(bits) });
  };
  /** Whether the world tree with its trunk at `trunk` was felled. */
  const felledAt = (trunk: d.v2i) => {
    'use gpu';
    const square = std.bitShiftRight(trunk, d.vec2u(3));
    const off = std.abs(square - felled.$.centre);
    if (std.max(off.x, off.y) >= FELLED_HALF) return false;
    const bit = d.u32(((square.y & (FELLED_SQUARES - 1)) << 8) | (square.x & (FELLED_SQUARES - 1)));
    return ((felled.$.bits[bit >>> 5] >>> (bit & 31)) & 1) === 1;
  };

  // The feet, SETTLING to a workgroup, settle on the land's own height at their columns
  if (table.length) {
    const settled = held.as('mutable');
    root
      .with(recipeTrees, world)
      .createComputePipeline({
        compute: tgpu.computeFn({ workgroupSize: [SETTLING], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
          'use gpu';
          if (id.x >= d.u32(table.length)) return;
          const foot = settled.$.trees[id.x].foot;
          settled.$.trees[id.x].foot = d.vec3i(foot.x, heightOf(columnAt(foot.xz, 1, d.vec4f(99, 0, 0, 0)).column), foot.z);
        }),
      })
      .dispatchWorkgroups(Math.ceil(table.length / SETTLING));
  }

  /** The trees reaching into the square of the index over `xz`, -1 for none. */
  const idsAt = (xz: d.v2i) => {
    'use gpu';
    const square = std.bitShiftRight(xz, d.vec2u(4));
    const entry = read.$.squares[d.u32((square.y & (SQUARES - 1)) * SQUARES + (square.x & (SQUARES - 1)))];
    if (std.all(std.eq(entry.key, square))) return std.copy(entry.ids);
    return std.copy(NONE.$);
  };
  /** Whether a point `q` from a tree's foot lies inside a box from `low` to `high`. */
  const inside = (q: d.v3f, low: d.v3f, high: d.v3f) => {
    'use gpu';
    return std.all(std.gt(q, low)) && std.all(std.lt(q, high));
  };
  /**
   * The crown of the tallest tree whose foot stands in the square from `cell`, `spacing` wide, as a
   * far level draws a tree: one column up to its crown's top, of its leaves' kind; or 0s.
   */
  const crownIn = (cell: d.v2i, spacing: number) => {
    'use gpu';
    let crown = d.vec2u();
    for (let id = d.u32(0); id < d.u32(table.length); id++) {
      const tree = read.$.trees[id];
      if (std.any(std.lt(tree.foot.xz, cell)) || std.any(std.ge(tree.foot.xz, cell + spacing))) continue;
      const top = d.u32(tree.foot.y + tree.crown.y);
      if (top > crown.x) crown = d.vec2u(top, read.$.clusters[tree.clusters.x].kind);
    }
    return crown;
  };
  /** A blob's body, the same in the volume and the rings: box `n` of `LAYERS`, from its wide middle to its narrow top and bottom. */
  const layerOf = (cluster: d.Infer<typeof Cluster>, n: number) => {
    'use gpu';
    const reach = cluster.half * LAYER_REACH.$[n];
    return Bounds({ low: cluster.centre - reach, high: cluster.centre + reach });
  };

  /** A cell from a tree's foot, turned back into its template: undoing `turn`'s quarter turns about the cell at the foot, then its mirror. */
  const unturned = (q: d.v3i, turn: number) => {
    'use gpu';
    let x = q.x;
    let z = q.z;
    for (let k = d.u32(0); k < (turn & 3); k++) {
      const was = x;
      x = z;
      z = -was;
    }
    if ((turn & 4) !== 0) x = -x;
    return d.vec3i(x, q.y, z);
  };
  /**
   * A box from a template's foot, turned as a tree's `turn` turns its template: its mirror, then its
   * quarter turns, each about the middle of the foot's cell, so a box covers the cells `unturned`
   * takes back to it.
   */
  const turnedBounds = (low: d.v3f, high: d.v3f, turn: number) => {
    'use gpu';
    let a = d.vec3f(low);
    let b = d.vec3f(high);
    if ((d.u32(turn) & 4) !== 0) {
      a = d.vec3f(1 - high.x, low.y, low.z);
      b = d.vec3f(1 - low.x, high.y, high.z);
    }
    for (let k = d.u32(0); k < (d.u32(turn) & 3); k++) {
      const was = d.vec3f(a);
      const wasHigh = d.vec3f(b);
      a = d.vec3f(1 - wasHigh.z, was.y, was.x);
      b = d.vec3f(1 - was.z, wasHigh.y, wasHigh.x);
    }
    return Bounds({ low: a, high: b });
  };
  /** A template's stamp at a cell `q` from its foot: air, wood, a leaf, or a leaf the dents may take. */
  const codeAt = (template: number, q: d.v3i) => {
    'use gpu';
    const held = read.$.templates[template];
    if (std.any(std.lt(q, held.low)) || std.any(std.ge(q, held.high))) return d.u32(0);
    const size = held.high - held.low;
    const p = q - held.low;
    const at = d.u32(p.x + size.x * (p.z + size.z * p.y));
    return (read.$.stamps[held.stamp + (at >>> 4)] >>> ((at & 15) * 2)) & 3;
  };
  /**
   * What a tree grows in the world's cell `cell`: its wood, its leaves, or 0. Its `word` holds its
   * template, its turn and mirror over that, and its leaves' kind over those; its foot stands at
   * `foot`. A blob's outer cells take dents, in clumps of two cells each way, which show half the
   * faces single cells would.
   */
  const kindIn = (word: number, foot: d.v3i, cell: d.v3i) => {
    'use gpu';
    const template = word & 0xff;
    const code = codeAt(template, unturned(cell - foot, (word >>> 8) & 7));
    if (code === 0) return d.u32(0);
    if (code === WOODEN) return read.$.templates[template].wood;
    if (code === DENTED) {
      randf.seed3(std.floor(d.vec3f(cell) * 0.5) + 0.37);
      if (randf.sample() < 0.22) return d.u32(0);
    }
    return (word >>> 11) & 0x1f;
  };

  /**
   * The word of the world's recipe tree standing for the grove's tree of the packed column `under`
   * at its trunk `trunk`, or 0 where the tree is none of the world's, or the world grows none: a
   * palm leaning down the land, a giant, grown where it is its square's, or an oak. Its size follows
   * the tree's height or a roll, its seed its square, so that no two neighbours share one, and its
   * turn a roll of its square.
   */
  const wordOf = (trunk: d.v2i, under: number) => {
    'use gpu';
    if (!world) return d.u32(0);
    const tree = treeOf(under);
    if (tree.tall === 0 || (tree.leaf !== Kind.leaf && tree.leaf !== Kind.rust) || felledAt(trunk)) return d.u32(0);
    const square = std.bitShiftRight(trunk, d.vec2u(3));
    randf.seed2(d.vec2f(square) + 0.61);
    let turn = d.u32(randf.sample() * 8) & 7;
    const pick = randf.sample();
    let template = d.u32(OAKS) + d.u32(std.clamp(tree.tall - OAK_TALL, 0, 2)) * OAK_SEEDS + d.u32((((square.x * 5 + square.y * 3) % OAK_SEEDS) + OAK_SEEDS) % OAK_SEEDS);
    if (tree.leaf === Kind.leaf && tree.tall === PALM_TALL) {
      // A palm at the water's edge leans furthest, out over the water
      const lean = std.select(d.u32(pick * 3.99), d.u32(PALM_LEANS.length - 1), heightOf(under) < SEA + 2);
      template = d.u32(PALMS) + lean * PALM_SEEDS + d.u32((((square.x * 3 + square.y) % PALM_SEEDS) + PALM_SEEDS) % PALM_SEEDS);
      turn = downhillOf(trunk);
    } else if (tree.leaf === Kind.leaf && (tree.tall === GIANT_TALL || tree.tall === SMALL_GIANT_TALL)) {
      const grown = tree.tall === GIANT_TALL;
      template = d.u32(GIANTS) + (d.u32(pick * 1.99) + std.select(d.u32(0), d.u32(2), grown)) * GIANT_SEEDS + d.u32((((square.x * 5 + square.y * 3) % GIANT_SEEDS) + GIANT_SEEDS) % GIANT_SEEDS);
    }
    return template | (turn << 8) | (std.select(tree.leaf, d.u32(Kind.frond), template >= PALMS) << 11);
  };
  /** Whether a grove's tree, of the packed column `under`, gives way to a world recipe tree. */
  const replaces = (under: number) => {
    'use gpu';
    if (!world) return false;
    const tree = treeOf(under);
    return tree.tall > 0 && (tree.leaf === Kind.leaf || tree.leaf === Kind.rust);
  };

  /** What the bench's trees grow in the world's cell `cell`: wood over leaves, or 0. */
  const benchKindAt = (cell: d.v3i) => {
    'use gpu';
    const ids = idsAt(cell.xz);
    let leaf = d.u32(0);
    for (let k = 0; k < SLOTS; k++) {
      const id = ids[k];
      if (id < 0) break;
      const tree = read.$.trees[id];
      const kind = kindIn(tree.word, tree.foot, cell);
      if (barky(kind)) return kind;
      if (leaf === 0) leaf = kind;
    }
    return leaf;
  };

  /**
   * The world's recipe tree standing for the grove's tree whose trunk is `trunk` and its packed
   * column `under`: its foot, and in w its word with its template's top over the foot from bit 16;
   * a w of 0 where none stands.
   */
  const treeAt = (trunk: d.v2i, under: number) => {
    'use gpu';
    const word = wordOf(trunk, under);
    if (word === 0) return d.vec4i(trunk.x, 0, trunk.y, 0);
    return d.vec4i(trunk.x, heightOf(under), trunk.y, d.i32(word | (d.u32(read.$.templates[word & 0xff].high.y) << 16)));
  };

  /**
   * What the recipes grow in the four cells from `cell` along x, which share a grove's square: a
   * tree's wood, its leaves, or 0. The world's trees stand on the groves within two squares, as
   * `oakNear` gives each square's from `treeAt`.
   */
  const kindsAtWith = (oakNear: (square: d.v2i) => d.v4i) => (cell: d.v3i) => {
    'use gpu';
    let kinds = d.vec4u();
    for (let k = 0; k < 4; k++) kinds[k] = benchKindAt(cell + d.vec3i(k, 0, 0));
    if (!world) return kinds;
    const square = std.bitShiftRight(cell.xz, d.vec2u(3));
    for (let n = 0; n < 25; n++) {
      const oak = oakNear(square + d.vec2i(n % 5, std.intdiv(n, 5)) - 2);
      const rise = cell.y - oak.y;
      if (oak.w === 0 || rise < LOWEST || rise >= d.i32(d.u32(oak.w) >>> 16)) continue;
      for (let k = 0; k < 4; k++) {
        if (barky(kinds[k])) continue;
        const grown = kindIn(d.u32(oak.w), oak.xyz, cell + d.vec3i(k, 0, 0));
        if (barky(grown) || kinds[k] === 0) kinds[k] = grown;
      }
    }
    return kinds;
  };

  /** Whether a grove's tree with its trunk at `trunk` gives way to one of the bench's. */
  const clears = (trunk: d.v2i) => {
    'use gpu';
    const ids = idsAt(trunk);
    let cleared = false;
    for (let k = 0; k < SLOTS; k++) {
      const id = ids[k];
      if (id < 0) break;
      const tree = read.$.trees[id];
      if (std.distance(d.vec2f(trunk), d.vec2f(tree.foot.xz)) < tree.clear) cleared = true;
    }
    return cleared;
  };

  /**
   * Where the leaves at `at` turn out from, across the ground: the middle of the bench's cluster
   * nearest them, by its own size, of the trees whose box holds them; else `otherwise`.
   */
  const centreNear = (at: d.v3f, otherwise: d.v2f) => {
    'use gpu';
    const ids = idsAt(d.vec2i(std.floor(at.xz)));
    let centre = d.vec2f(otherwise);
    let best = d.f32(4);
    for (let k = 0; k < SLOTS; k++) {
      const id = ids[k];
      if (id < 0) break;
      const tree = read.$.trees[id];
      const q = at - d.vec3f(tree.foot);
      if (!inside(q, d.vec3f(tree.low), d.vec3f(tree.high))) continue;
      for (let n = d.u32(0); n < tree.clusters.y; n++) {
        const cluster = read.$.clusters[tree.clusters.x + n];
        const off = (q - cluster.centre) / (cluster.half + 0.5);
        const e = std.dot(off, off);
        if (e < best) {
          best = e;
          centre = d.vec2f(tree.foot.xz) + cluster.centre.xz;
        }
      }
    }
    return centre;
  };

  /** The first cell and the count of cells, as `low` and `high`, whose middles lie strictly inside a box from `low` to `high`. */
  const cellsOf = (low: d.v3f, high: d.v3f) => {
    'use gpu';
    const first = d.vec3i(std.floor(low - 0.5)) + 1;
    const last = d.vec3i(std.ceil(high - 0.5)) - 1;
    return Bounds({ low: d.vec3f(first), high: d.vec3f(std.max(last - first + 1, d.vec3i())) });
  };

  return {
    planted,
    /** The bench's rows as built, their feet before they settle. */
    rows: table,
    /** The bench's rows, and the library's templates, runs, clusters and stamps, for the rings and the twigs. */
    table: read,
    idsAt,
    kindsAtWith,
    treeAt,
    wordOf,
    replaces,
    clears,
    crownIn,
    centreNear,
    cellsOf,
    layerOf,
    turnedBounds,
    /** How many runs the bench's trees hold, thin and full. */
    runCount: benchRuns,
    /** How many templates the library holds, the bench's and the world's. */
    templateCount: templateRows.length,
    /** Whether the world's groves stand as recipe oaks. */
    world,
    /** How many cells over its foot the bench's tallest tree reaches. */
    highest: HIGHEST,
    /** How many cells over its foot the library's tallest tree reaches, the bench's or the world's. */
    tallest: Math.max(0, ...templateRows.map((row) => row.high.y)),
    /**
     * Fells the world's tree whose trunk stands nearest the point `x, z`, in cells, from the next
     * fill on, for the session. Trunks stand in a square's columns 1 to 6, so a point within a cell
     * and a half of one names its square.
     */
    fell(x: number, z: number) {
      const square: [number, number] = [Math.floor((x + 0.5) / GROVE), Math.floor((z + 0.5) / GROVE)];
      fellAt.set(`${square[0]},${square[1]}`, square);
      writeFelled();
    },
    /** Centres the felled squares' bits on the column `x, z`, the centre of the farthest level that fills the volume's trees. */
    centre(x: number, z: number) {
      const square: [number, number] = [Math.floor(x / GROVE), Math.floor(z / GROVE)];
      if (felledCentre && felledCentre[0] === square[0] && felledCentre[1] === square[1]) return;
      felledCentre = square;
      writeFelled();
    },
    destroy() {
      held.destroy();
      fellings.destroy();
    },
  };
}
export type Recipes = ReturnType<typeof create>;
