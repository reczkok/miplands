import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { barky, Kind, SEA } from './cells.ts';
import { columnAt, downhillOf, GIANT_TALL, GROVE, heightOf, OAK_TALL, PALM_TALL, SMALL_GIANT_TALL, SPIRE_TALL, treeOf } from './land.ts';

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
 * lowest and highest cell, its wood's kind, its stamp's first word, how many of its runs, first,
 * the rings draw, its wood as each ring
 * past the finest draws it, by first and count, and its leaves in a few boxes for the rings past the
 * finest, followed by fewer for the farthest: where they start, then how many of each, the first in
 * its low byte. A world tree's runs come thickest first, its trunk first of all.
 */
const Template = d.struct({
  low: d.vec3i,
  high: d.vec3i,
  runs: d.vec2u,
  clusters: d.vec2u,
  crown: d.vec2i,
  wood: d.u32,
  stamp: d.u32,
  boxed: d.u32,
  rings: d.arrayOf(d.vec2u, 4),
  far: d.vec2u,
});
/**
 * One of the bench's trees: its foot in the world, and its word, as `kindIn` takes it; then its
 * template's bounds, clusters, crown top and the distance at which it clears grove trees.
 */
const Recipe = d.struct({
  foot: d.vec3i,
  word: d.u32,
  low: d.vec3i,
  high: d.vec3i,
  clusters: d.vec2u,
  crownTop: d.i32,
  clear: d.f32,
});
/** A run of wood, or a vine: a box from the tree's foot, its radius in sixteenths of a cell, its tree and kind. */
const Run = d.struct({ low: d.vec3f, high: d.vec3f, radius: d.f32, tree: d.u32, kind: d.u32 });
/** A cluster of leaves: a blob round `centre` as wide as `half` each way, or a solid box, and its kind. */
const Cluster = d.struct({ centre: d.vec3f, half: d.vec3f, box: d.u32, kind: d.u32 });
/** How many trees' feet one workgroup settles. */
const SETTLING = 16;
/** How many trees a square of the index holds at most. */
export const SLOTS = 8;
const NONE = tgpu.const(d.arrayOf(d.i32, SLOTS), Array.from({ length: SLOTS }, () => -1));
/** A box from `low` to `high`. */
export const Bounds = d.struct({ low: d.vec3f, high: d.vec3f });
const CellBox = d.struct({ low: d.vec3i, size: d.vec3i });

const SQUARE_SHIFT = 4;
const SQUARE = 1 << SQUARE_SHIFT;
const MAX_TREES = 32;
/** A stamp holds a cell in two bits, sixteen to a word: air, wood, leaf, or a leaf the dents may take. */
const [WOODEN, LEAFY, DENTED] = [1, 2, 3];
/** How many templates a tree's word can name, in its 8 bits. */
export const TEMPLATES = 1 << 8;
/**
 * A tree's word packs its template in 8 bits, its turn and mirror over that in 3 and its leaves'
 * kind in 5. A listed near tree sets `CARRYING_ONLY`, and `treeAt` packs its template's top over
 * its foot from `TOP_SHIFT`.
 */
export const treeWordOf = (template: number, turn: number, leaves: number) => {
  'use gpu';
  return d.u32(template) | (d.u32(turn) << 8) | (d.u32(leaves) << 11);
};
/** A listed near tree's word bit: it stands past the twigs' fade, so only its stem and carrying wood are drawn. */
export const CARRYING_ONLY = 1 << 16;
export const TOP_SHIFT = 17;
export const treeTemplateOf = (word: number) => {
  'use gpu';
  return word & 0xff;
};
export const treeTurnOf = (word: number) => {
  'use gpu';
  return (word >>> 8) & 7;
};
/** The kind of a tree's leaves, its crown, from its word. */
export const crownOf = (word: number) => {
  'use gpu';
  return (word >>> 11) & 0x1f;
};
/** A tree's template's top over its foot, from the word `treeAt` gives. */
export const treeTopOf = (word: number) => {
  'use gpu';
  return d.i32(d.u32(word) >>> TOP_SHIFT);
};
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
/** The spires: two sizes, each in `SPIRE_SEEDS` templates. */
const SPIRE_SIZES = [0.8, 1.05] as const;
const SPIRE_SEEDS = 12;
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
/** A world tree's leaves past the finest ring stand in this many boxes. */
const FAR_BOXES = 4;
/** How far a trunk sinks into the ground, so none floats where the ground falls away from it. */
const SINK = 2;
/** A blob's body is this many boxes, each this far out along each axis, in its half sizes. */
export const LAYERS = 3;
const LAYER_REACHES = [[1, 0.45, 1], [0.78, 0.7, 0.78], [0.48, 0.95, 0.48]] as const;
const LAYER_REACH = tgpu.const(d.arrayOf(d.vec3f, LAYERS), LAYER_REACHES.map(([x, y, z]) => d.vec3f(x, y, z)));
/** How far apart, in cells, the samples of a curve of thin wood lie. */
const ROD_STEP = 0.4;
/** A palm trunk's radius at its foot and under its hub, in sixteenths. */
const PALM_TRUNK = [6, 4] as const;
/** How far, in cells, a palm frond runs out of the hub before its first cube, past the hub's own cell. */
const STALK = 1.4;
/** How far, in cells, a palm frond runs before its leaflets start, and the shares of its length past which they hang a cell lower, then stop. */
const LEAFLET_FROM = 2.6;
const LEAFLETS = [0.55, 0.8] as const;
/** How far, in cells, one sample of a slanting curve of thin wood steps across and up, at most. */
const ROD_TREAD = 0.15;

type Species = 'oak' | 'giant' | 'palm' | 'spire';
/** A tree to grow: its species, its seed and its trunk's column; its size, 1 when grown; and a palm's lean, from 0 to 1. */
interface Planted {
  readonly species: Species;
  readonly seed: number;
  readonly at: readonly [number, number];
  readonly size?: number;
  readonly lean?: number;
}

type V3 = [number, number, number];
interface Built {
  runs: { low: V3; high: V3; radius: number; kind: number; stem?: boolean; carries?: boolean }[];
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

const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const along = (angle: number, out: number, up: number): V3 => [Math.cos(angle) * out, up, Math.sin(angle) * out];
const cellOf = (p: V3): V3 => [Math.floor(p[0]), Math.floor(p[1]), Math.floor(p[2])];

/** The point a quadratic curve from `a` past `b` to `c` reaches at `t`. */
const bend = (a: V3, b: V3, c: V3, t: number): V3 => {
  const [u, v, w] = [(1 - t) * (1 - t), 2 * t * (1 - t), t * t];
  return [u * a[0] + v * b[0] + w * c[0], u * a[1] + v * b[1] + w * c[1], u * a[2] + v * b[2] + w * c[2]];
};
/** Three points along a curve from `a` that leaves out level towards `c` and turns up into it. */
const outThenUp = (a: V3, c: V3): V3[] => {
  const knee: V3 = [a[0] + (c[0] - a[0]) * 0.75, a[1] + (c[1] - a[1]) * 0.15, a[2] + (c[2] - a[2]) * 0.75];
  return [a, bend(a, knee, c, 0.5), c];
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

/**
 * A broadleaf oak of `size` 1 when grown, younger under it, its low bough reaching towards `open`:
 * a trunk two cells wide, one when young. A grown oak's low bough leaves
 * one face of the trunk at its fork and runs out in long runs with few risers under a mass of its
 * own, with daylight under it and a notch of sky over it; the trunk narrows to a leader of one cell
 * that climbs into the dome, a thin daughter bending up off it higher up and a third bough leaving the trunk
 * between. Leaf masses sit on twigs that leave the boughs out and then up, overlapping into a dome
 * with holes, wide and low or narrower and tall, leaning a little one way.
 */
const oak = (seed: number, size: number, open: number) => {
  const random = streamOf(seed);
  const { built, box, limb, blob, trunk } = builderOf(Kind.oakBark);
  const grown = size >= 0.8;
  const fork = Math.max(3, Math.round((5 + random() * 2.5) * size));
  // A grown trunk stands on the cells' corner, a young one in its cell
  const middle = grown ? 0 : 0.5;
  const half = grown ? 1 : 0.5;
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
  let climbEnd: V3 = top;
  if (grown) {
    trunk(() => box([-1, -SINK, -1], [1, fork + 1, 1], 20));
    // The trunk's cells on a way's face, or either across it
    const sideOf = (d: number) => (d > 0 ? 0 : d < 0 ? -1 : random() < 0.5 ? -1 : 0);
    const facing = (way: number, y: number): V3 => [sideOf(WAYS[way]![0]), y, sideOf(WAYS[way]![1])];
    const back = (low + 2) % 4;
    // The height: a leader of one cell off the trunk's back half, straight up into the top mass
    const leader = facing(back, fork + 1);
    const crest = Math.max(fork + 6, Math.round(dome[1] + high * 0.2));
    trunk(() => box(leader, [leader[0] + 1, crest, leader[2] + 1], FULL));
    top = [leader[0] + 0.5, crest - 0.5, leader[2] + 0.5];
    boughs.push({ angle: reaches + Math.PI, end: top });
    // The reach: the heaviest limb, off the low face three cells under the fork, out level, up a
    // cell, out and up again into its own mass, thinning as it goes
    const [lx, lz] = WAYS[low]!;
    const foot = facing(low, fork - 3);
    const base: V3 = [foot[0] + lx + 0.5, foot[1] + 0.5, foot[2] + lz + 0.5];
    const out = Math.max(2, wide * 0.6 - 1.5) + 3;
    lowEnd = add(base, along(reaches, out, out * 0.5 + 1));
    limb([base, add(base, along(reaches, out * 0.35, 0)), add(base, along(reaches, out * 0.35, 1)), add(base, along(reaches, out * 0.7, 1)), add(base, along(reaches, out * 0.7, out * 0.3 + 1)), lowEnd, add(lowEnd, along(reaches, 1.2, 1))], 7, 4);
    // The daughter climbs off the leader steeply, away from the low bough or across it
    const daughter = random() < 0.5 ? back : (low + (random() < 0.5 ? 1 : 3)) % 4;
    const up = Math.min(fork + 2 + Math.floor(random() * 2), crest - 2);
    const climb = 3 + Math.floor(random() * 2);
    const [wx, wz] = WAYS[daughter]!;
    const start: V3 = [leader[0] + 0.5, up + 0.5, leader[2] + 0.5];
    const end = add(start, [wx * 2.5, climb, wz * 2.5]);
    limb([start, add(start, [wx * 1.4, 0, wz * 1.4]), add(start, [wx * 1.4, climb * 0.6, wz * 1.4]), end], 6, 4);
    boughs.push({ angle: (daughter * Math.PI) / 2, end });
    // A third bough off another face between the two, out and then up
    const third = [1, 3].map((k) => (low + k) % 4).find((way) => way !== daughter)!;
    const [tx, tz] = WAYS[third]!;
    const side: V3 = add(facing(third, fork), [0.5 + tx, 0.5, 0.5 + tz]);
    const tip = add(side, [tx * 3, 2.5, tz * 3]);
    limb([side, add(side, [tx * 2, 0, tz * 2]), add(side, [tx * 2, 1.5, tz * 2]), tip], 6, 4);
    boughs.push({ angle: (third * Math.PI) / 2, end: tip });
  } else {
    trunk(() => box([0, -SINK, 0], [1, fork + 1, 1], FULL));
    /** A bough from the trunk at `y` out along `angle`, `out` cells out and `up` cells up. */
    const bough = (angle: number, y: number, out: number, up: number, thick: boolean) => {
      const from: V3 = add([middle, y, middle], along(angle, half * 0.5, 0));
      const end = add(from, along(angle, out, up));
      limb(outThenUp(from, end), thick ? 6 : 5, 4);
      boughs.push({ angle, end });
      return end;
    };
    const climbs = reaches + Math.PI + (random() - 0.5) * 0.8;
    climbEnd = bough(climbs, fork, wide * 0.15, high * 0.5 + 1.5, true);
    lowEnd = bough(reaches, fork - 1, wide * 0.75 + 1, 1 + random(), false);
    boughs.pop();
    bough(climbs + Math.PI / 2 + (random() - 0.5) * 0.4, fork, wide * 0.4, high * 0.35, false);
  }
  // The low bough's own mass, low and out round its tip; the far tree
  // keeps it apart, with the notch over it
  const lowHalf = (2.6 + random() * 0.6) * Math.max(size, 0.7);
  const lowMass = add(lowEnd, along(reaches, grown ? 1.2 : 1, grown ? 1.1 : 0.6));
  // A young tree's low bough runs on into its mass's middle, as the grown one's reach does
  if (!grown) limb([lowEnd, lowMass], 4, 4);
  blob(lowMass, [lowHalf, 1.3, lowHalf * (0.85 + random() * 0.3)], Kind.leaf, true);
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
    // The twig starts inside its bough's last cell and ends in its mass's middle
    limb([near.end, add(tip, [0, 0.6, 0])], grown ? 5 : 4, 2);
    blob(add(tip, [0, 0.6, 0]), [width, 1.5 + random() * 0.4, width * (0.85 + random() * 0.3)], Kind.leaf);
  }
  // The top mass, round the leader's end, or a young tree's climbing bough run on into its middle
  if (!grown) limb([climbEnd, add(top, [0, 1.2, 0])], 5, 4);
  blob(add(top, [0, 1.2, 0]), [3 * Math.max(size, 0.75), 2, 3 * Math.max(size, 0.75)], Kind.leaf);
  return built;
};

/**
 * A jungle tree of `size` 1 for a giant, down to a third for the smaller trees of the canopy under
 * it, a crown's lobe taller or shorter than its neighbours: a bole three cells wide narrowing to two
 * high up, one cell for a small tree; a leader on up into the highest mass; and three or four forks
 * leaving the bole high on different faces at staggered heights, each a thick cell and a whole cell
 * stepping up off the bole, then thin wood that splits into a bough that climbs and one that
 * reaches, each ending inside its own mass, the reaching one's set lower. One fork grows lower, its masses deeper, with sky over them, and the
 * giant carries masses on long side limbs under its canopy; or instead a dominant fork leaves the
 * bole low on one side for a lower crown of its own, off the bole's axis. Vines hang from it, the
 * longest thick.
 */
const giant = (seed: number, size: number) => {
  const random = streamOf(seed);
  const { built, box, rod, limb, vine, blob, trunk } = builderOf(Kind.giantBark);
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
  const turn = random() * Math.PI * 2;
  // The leader, one cell of the bole on up into the highest mass
  const top: V3 = [middle, tall + (3 + random() * 3) * scale, middle];
  trunk(() => {
    if (grown) box([0, tall, 0], [1, top[1] + 1, 1], FULL);
    else limb([[0.5, tall + 0.5, 0.5], [0.5, top[1], 0.5]], 6, 5);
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
    // A limb off the bole out level, then up to the split, where a bough climbs into one mass and
    // one reaches into the other, each thinner than the limb
    limb([from, add(from, along(angle, out * 0.5, 0)), add(from, along(angle, out * 0.5, rise * 0.6)), split], grown ? 7 : 6, grown ? 6 : 5);
    limb([split, add(split, [0, (climb[1] - split[1]) * 0.4, 0]), climb], grown ? 6 : 5, grown ? 4 : 3);
    limb([split, add(split, along(angle - 0.6 * side, 1.6, 0)), reach], grown ? 6 : 5, grown ? 4 : 3);
    mass(climb, false, false);
    mass(reach, lower, true);
  }
  if (!grown) return built;
  if (sided) {
    const angle = turn + Math.PI / forks;
    const from = add([middle, Math.round(tall * (0.45 + random() * 0.08)), middle], along(angle, 1.2, 0));
    const split = add(from, along(angle, 4 * scale, 3 * scale));
    // As the forks: a limb off the bole to the split, then thinner boughs into both masses
    const tip = add(split, along(angle + 0.35, (4.5 + random()) * scale, 1.5 * scale));
    limb([from, add(from, along(angle, 2 * scale, 0)), add(from, along(angle, 2 * scale, 2 * scale)), split], 7, 6);
    limb([split, add(split, along(angle + 0.35, 2 * scale, 0)), tip], 6, 4);
    const climb = add(split, along(angle - 0.5, 2 * scale, 4 * scale + 1.2));
    limb([split, add(split, [0, 2 * scale, 0]), climb], 6, 4);
    const crown: V3 = [(5 + random() * 0.8) * scale, 2.6, (4.6 + random() * 0.8) * scale];
    blob(add(tip, [0, 0.8, 0]), crown, Kind.leaf, true);
    placed.push({ centre: add(tip, [0, 0.8, 0]), half: crown });
    blob(climb, [3.2 * scale, 1.8, 3.2 * scale], Kind.leaf);
  }
  const sides = sided ? 0 : 2;
  for (let n = 0; n < sides; n++) {
    const angle = turn + ((n * 2 + 1) / (forks * 2)) * Math.PI * 2 + n * Math.PI;
    // A side limb leaves the bole level, then rises narrowing into a small mass of its own, its tip
    // inside it
    const from = add([middle, tall - 11 - Math.floor(random() * 4), middle], along(angle, 1.2, 0));
    const reach = 2.5 + random();
    const tip = add(from, along(angle, reach + 3 + random(), 3.2));
    limb([from, add(from, along(angle, reach + 1, 0)), add(from, along(angle, reach + 1, 1.6)), tip], 6, 4);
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
 * one. Every trunk stands in whole cells, and about a third of the trees trail vines.
 */
const canopy = (seed: number, size: number, form: (typeof CANOPY_FORMS)[number]) => {
  const random = streamOf(seed);
  const { built, box, limb, vine, blob, trunk } = builderOf(Kind.giantBark);
  const tall = Math.round((6 + random() * 3) * size);
  const turn = random() * Math.PI * 2;
  const masses: { centre: V3; half: V3 }[] = [];
  /** A rounded mass round `centre`, `wide` cells out and `deep` high each way. */
  const mass = (centre: V3, wide: number, deep: number) => {
    const half: V3 = [wide * size, deep * size, wide * size * (0.85 + random() * 0.3)];
    blob(centre, half, Kind.leaf);
    masses.push({ centre, half });
  };
  /**
   * A trunk from the cell middle `a` to `b`, with a twig on into its mass: whole cells straight up,
   * or a post that rises, turns out at a joint and rises again, on its own foot in the ground.
   */
  const stem = (a: V3, b: V3) => {
    const [x, y, z] = cellOf(a);
    const last = cellOf(b);
    if (x === last[0] && z === last[2]) {
      trunk(() => {
        box([0, -SINK, 0], [1, 2, 1], FULL);
        box([x, Math.min(y, last[1]) + 0.01, z], [x + 1, Math.max(y, last[1]) + 0.99, z + 1], FULL);
      });
    } else {
      const knee: V3 = [a[0], a[1] + (b[1] - a[1]) * 0.45, a[2]];
      trunk(() => limb([[a[0], 0.5 - SINK, a[2]], knee, [b[0], knee[1], b[2]], b], 7, 6));
    }
    limb([add(last, [0.5, 0.5, 0.5]), add(last, [0.5, 2.5, 0.5])], 5, 3);
    return add(last, [0.5, 0.5, 0.5]);
  };
  if (form === 'stacked') {
    const top = stem([0.5, 1.5, 0.5], [0.5, tall + 0.5, 0.5]);
    const count = 2 + Math.floor(random() * 2);
    let at: V3 = add(top, [0, 0.5, 0]);
    for (let n = 0; n < count; n++) {
      const shrink = 1 - n * 0.2;
      mass(at, (2.8 + random() * 0.6) * shrink, (2.4 + random() * 0.4) * shrink);
      if (n > 0) limb([add(top, [0, -1, 0]), at], 5, 3);
      at = add(at, along(turn + n * 2.3, 1 + random() * 0.8, (3 + random() * 0.6) * shrink));
    }
  } else if (form === 'leaning') {
    const out = (3 + random() * 2.5) * size;
    const top = stem([0.5, 1.5, 0.5], add([0.5, tall + 0.5, 0.5], along(turn, out, 0)));
    mass(add(top, [0, 1, 0]), 2.9 + random() * 0.5, 2.3 + random() * 0.3);
    // The lower mass hangs to one side on a limb of its own off the stem
    const hung = add(top, along(turn + Math.PI * (0.7 + random() * 0.6), 2 + random(), -1.5));
    limb([add(top, [0, -1.5, 0]), hung], 5, 3);
    mass(hung, 2.2 + random() * 0.4, 2);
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
 * A palm leaning `lean` of the way out towards `way`: a full cell at its foot, then a square trunk of
 * thin wood narrowing to the hub, upright between whole-cell steps sideways that lean it a little more as it climbs; and six or seven fronds leaving the hub at staggered heights with gaps of sky between them, one
 * reaching long over the lean or to one side and the one across from it short, each rising briefly
 * and falling steeply far under the hub: leaf cubes stepping along its curve from the hub's edge to
 * its tip, a leaflet on both sides of every other cube, hanging lower as it falls, none at the tip.
 */
const palm = (seed: number, way: number, lean: number) => {
  const random = streamOf(seed);
  const { built, box, limb, blob, leafBox, trunk } = builderOf(Kind.palmBark);
  const tall = 12 + Math.floor(random() * 3);
  const angle = way + (random() - 0.5) * 0.4;
  const sway = (2 + random() * 2) * (0.5 + lean);
  const at = (t: number): V3 => add([0.5, 0.6, 0.5], along(angle, sway * Math.pow(t, 1.8), (tall - 0.6) * t));
  // A full cell at its foot, then square sections through whole cells, stepping a cell sideways
  // where the lean has carried the curve over a cell's edge, each step a short level run between two
  // upright ones
  trunk(() => {
    box([0, -SINK, 0], [1, 1, 1], FULL);
    limb(Array.from({ length: tall + 1 }, (_, n) => at(n / tall)), PALM_TRUNK[0], PALM_TRUNK[1]);
  });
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
    for (let s = 0; s <= length; s += 0.2) {
      const pitch = rise - (rise + fall) * (1 - Math.pow(1 - s / length, 2.2));
      point = add(point, along(heading, 0.2 * Math.cos(pitch), 0.2 * Math.sin(pitch)));
      // The hub's own cell stays its blob, so sky shows between the fronds
      if (s < STALK) continue;
      const cell = cellOf(point);
      if (laid.has(`${cell[0]},${cell[1]},${cell[2]}`)) continue;
      leaf(...cell);
      // A leaflet on both sides of every other cube, level over the arch, a cell lower past it as the
      // frond falls, and none near the tip
      const out = s / length;
      if (s > LEAFLET_FROM && out < LEAFLETS[1] && count++ % 2 === 0) {
        for (const side of [-1, 1]) {
          const leaflet: V3 = [...cell];
          leaflet[across] += side;
          if (out > LEAFLETS[0]) leaflet[1] -= 1;
          leaf(...leaflet);
        }
      }
    }
  }
  return built;
};

/**
 * A spire of `size` 1 when grown: a tall narrow tree, a trunk a cell wide
 * standing straight up through a column of rounded masses that narrow and shorten towards a
 * pointed top, each on a short twig out from the trunk and turning round it a little, so the
 * crown reads as one tall column, not stacked plates; the lowest leaves a third of the way up.
 */
const spire = (seed: number, size: number) => {
  const random = streamOf(seed);
  const { built, box, limb, blob, trunk } = builderOf(Kind.oakBark);
  const tall = Math.round((16 + random() * 5) * size);
  trunk(() => box([0, -SINK, 0], [1, tall + 1, 1], FULL));
  const bottom = Math.round(tall * (0.28 + random() * 0.08));
  // Masses a cell and a bit apart and twice as tall, so they run together with no waist between
  const masses = Math.max(8, Math.round((tall - bottom) / 1.2));
  const turn = random() * Math.PI * 2;
  for (let n = 0; n < masses; n++) {
    const t = n / (masses - 1);
    const y = bottom + 1.5 + (tall - bottom - 1.5) * t;
    const wide = Math.max(1, (2.4 - 1.4 * t) * Math.max(size, 0.85) * (0.8 + random() * 0.4));
    const out = (1 - t) * (0.3 + random() * 0.6);
    const centre = add([0.5, y, 0.5], along(turn + n * 2.4, out, 0));
    // A twig out of the trunk's cell under the mass, into its middle
    if (out > 0.5) limb([[0.5, y - 1, 0.5], centre], 4, 3);
    blob(centre, [wide, 2 + random() * 0.4 - 0.6 * t, wide * (0.8 + random() * 0.4)], Kind.leaf);
  }
  blob([0.5, tall + 1.3, 0.5], [0.9, 1.4, 0.9], Kind.leaf);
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
/** Where the tree bench stands the player: south of the stands on the meadow, the jungle nearest, looking at them. */
export const BENCH_SPAWN = { position: [3688.5, 70, -2722.5], yaw: -0.35, pitch: 0.16 } as const;

const grow = (tree: Planted): Built => {
  // The oaks' low boughs reach out over the beach, north-east of them
  if (tree.species === 'oak') return oak(tree.seed, tree.size ?? 1, -Math.PI / 4);
  if (tree.species === 'giant') return giant(tree.seed, tree.size ?? 1);
  if (tree.species === 'spire') return spire(tree.seed, tree.size ?? 1);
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
export const farBoxesOf = (clusters: Built['clusters']) => {
  const apart = clusters.filter((cluster) => cluster.apart);
  const leaves = clusters.filter((cluster) => !cluster.apart);
  const gap = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const middles: V3[] = leaves.slice(0, 1).map((cluster) => cluster.centre);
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
  return { near: [...kept, ...groups.filter((group) => group.length).map(around)], farthest: [...kept, ...[leaves].filter((rest) => rest.length).map(around)] };
};

/** A box from `low` to `high`, a leaf box as a ring draws it. */
type Box = { low: V3; high: V3 };
/** The box round `centre` reaching `half` scaled by `reach` each way. */
const reaching = (centre: V3, half: V3, reach: readonly number[]): Box => ({
  low: centre.map((v, k) => v - half[k]! * reach[k]!) as V3,
  high: centre.map((v, k) => v + half[k]! * reach[k]!) as V3,
});
/** How far a blob reaches past the finest ring, each way, in its half sizes: one box of its whole mass. */
export const MASS_REACH = [0.95, 0.8, 0.95] as const;
/** The box a ring past the finest draws for `cluster`. */
const massOf = (cluster: Built['clusters'][number]) => reaching(cluster.centre, cluster.half, cluster.box ? [1, 1, 1] : MASS_REACH);
/** The boxes of `cluster` a blob's layers `reaches` draw. */
const layersOf = (cluster: Built['clusters'][number], reaches: readonly (readonly number[])[]) =>
  cluster.box ? [reaching(cluster.centre, cluster.half, [1, 1, 1])] : reaches.map((reach) => reaching(cluster.centre, cluster.half, reach));
/**
 * A leaf mass as one view draws it: its boxes, each the cells whose middles it holds. A palm's
 * frond leaves, `chained`, are the frond itself, laid along it, each held by the one before it.
 */
export interface Mass {
  boxes: Box[];
  chained: boolean;
}
/** Whether wood `run` reaches into one of `mass`'s cells. */
const enters = (run: Built['runs'][number], mass: Mass) => cellsIn(run).some((cell) => mass.boxes.some(({ low, high }) => cell.every((v, k) => v >= low[k]! && v < high[k]!)));

const firstInside = (low: number) => Math.floor(low - 0.5) + 1;
const endInside = (high: number) => Math.ceil(high - 0.5);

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
 * A tree's leaf masses as each view draws them: near, all of a blob's layers; in the finest ring a
 * world tree's blob's wide base and tall core; past it one box for each cluster; then a world
 * tree's far boxes.
 */
const massesOf = (built: Built, far: ReturnType<typeof farBoxesOf>) => {
  const snapped = ({ low, high }: Box): Box => ({ low: low.map(firstInside) as V3, high: high.map(endInside) as V3 });
  const of = (clusters: Built['clusters'], boxes: (cluster: Built['clusters'][number]) => Box[]): Mass[] =>
    clusters.map((cluster) => ({ boxes: boxes(cluster).map(snapped), chained: cluster.kind === Kind.frond }));
  const whole = (clusters: Built['clusters']) => of(clusters.length ? clusters : built.clusters, (cluster) => [massOf(cluster)]);
  return [
    of(built.clusters, (cluster) => layersOf(cluster, LAYER_REACHES)),
    of(built.clusters, (cluster) => layersOf(cluster, [LAYER_REACHES[0], LAYER_REACHES[2]])),
    whole(built.clusters),
    whole(far.near),
    whole(far.farthest),
  ];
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
    const first = a.map(firstInside);
    const end = b.map(endInside);
    for (let y = Math.max(first[1]!, low[1]); y < Math.min(end[1]!, high[1]); y++) {
      for (let z = Math.max(first[2]!, low[2]); z < Math.min(end[2]!, high[2]); z++) {
        for (let x = Math.max(first[0]!, low[0]); x < Math.min(end[0]!, high[0]); x++) {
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

/**
 * The template library: the bench's trees by row index, then the world's oaks, canopy trees,
 * giants and palms. `OAKS` is the first world template.
 */
export const libraryOf = (planted: readonly Planted[]) => {
  const templates = planted.slice(0, MAX_TREES).map((tree) => templateOf(grow(tree)));
  const OAKS = templates.length;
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
  for (const [bucket, size] of SPIRE_SIZES.entries()) {
    for (let n = 0; n < SPIRE_SEEDS; n++) templates.push(templateOf(spire(0x6d3 + bucket * 0x29 + n * 0x1f7, size)));
  }
  if (templates.length > TEMPLATES) throw new Error(`A tree's word names ${TEMPLATES} templates, not the library's ${templates.length}.`);
  return { templates, OAKS };
};

/**
 * The template library's rows as the table holds them, built a template at a time: it yields the
 * share built after each, so a page can take a frame between, and returns the rows.
 */
export function* rowsOf(planted: readonly Planted[] = []) {
  const { templates, OAKS } = libraryOf(planted);
  const templateRows: d.Infer<typeof Template>[] = [];
  const runRows: d.Infer<typeof Run>[] = [];
  const clusterRows: d.Infer<typeof Cluster>[] = [];
  const stamps: number[] = [];
  for (const [id, template] of templates.entries()) {
    const { built, low, high, crown, stamp } = template;
    // A bench template's runs name its tree, which the twigs read
    const tree = id < OAKS ? id : 0;
    const { runs, boxed, rings: baked, far } = rowOf(built, id >= OAKS);
    const firsts: number[] = [];
    let next = runRows.length + runs.length;
    for (const wood of baked) {
      firsts.push(next);
      next += wood.length;
    }
    const rings = baked.map((wood, ring) => d.vec2u(firsts[ring]!, wood.length));
    templateRows.push({
      low: d.vec3i(...low),
      high: d.vec3i(...high),
      runs: d.vec2u(runRows.length, runs.length),
      clusters: d.vec2u(clusterRows.length, built.clusters.length),
      crown: d.vec2i(...crown),
      wood: built.wood,
      stamp: stamps.length,
      boxed,
      rings,
      far: d.vec2u(clusterRows.length + built.clusters.length, far.near.length | (far.farthest.length << 8)),
    });
    for (const run of [...runs, ...baked.flat()]) runRows.push({ low: d.vec3f(...run.low), high: d.vec3f(...run.high), radius: run.radius, tree, kind: run.kind });
    for (const cluster of [...built.clusters, ...far.near, ...far.farthest]) clusterRows.push({ centre: d.vec3f(...cluster.centre), half: d.vec3f(...cluster.half), box: cluster.box ? 1 : 0, kind: cluster.kind });
    for (const word of stamp) stamps.push(word);
    yield (id + 1) / templates.length;
  }
  return { templates, OAKS, templateRows, runRows, clusterRows, stamps };
}
export type Library = ReturnType<typeof rowsOf> extends Generator<unknown, infer Rows> ? Rows : never;

/** Builds the library's rows at once. */
const rowsNow = (planted: readonly Planted[]) => {
  const rows = rowsOf(planted);
  let step = rows.next();
  while (!step.done) step = rows.next();
  return step.value;
};

/** Lets the page run its waiting tasks, without the 4 ms a nested `setTimeout` waits each time. */
const gap = () =>
  new Promise<void>((resume) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => resume();
    port2.postMessage(0);
  });

/**
 * Builds the library's rows, giving the page a frame whenever `budget` milliseconds have gone and
 * telling `onProgress` the share built.
 */
export async function bake(planted: readonly Planted[] = [], onProgress?: (share: number) => void, budget = 8) {
  const rows = rowsOf(planted);
  let since = performance.now();
  for (;;) {
    const step = rows.next();
    if (step.done) return step.value;
    if (performance.now() - since > budget) {
      onProgress?.(step.value);
      await gap();
      since = performance.now();
    }
  }
}

/**
 * Creates the template library and the table of `planted`'s trees. The bench's trees each stand as
 * a template of their own. The world picks its templates from the library by grove square. Their feet settle on the ground on the GPU, from the
 * land itself; everything else is built here, once.
 */
export function create(root: TgpuRoot, planted: readonly Planted[] = [], library: Library = rowsNow(planted)) {
  const { templates, OAKS, templateRows, runRows, clusterRows, stamps } = library;
  const GIANTS = OAKS + OAK_SIZES.length * OAK_SEEDS;
  const PALMS = GIANTS + GIANT_SIZES.length * GIANT_SEEDS;
  const SPIRES = PALMS + PALM_LEANS.length * PALM_SEEDS;

  // The bench's runs come first, so the twigs draw those alone
  const benchRuns = OAKS ? templateRows[OAKS - 1]!.runs.x + templateRows[OAKS - 1]!.runs.y : 0;

  // The lowest cell any template reaches from its foot, and the highest a bench template does
  const LOWEST = Math.min(0, ...templateRows.map((row) => row.low.y));
  const HIGHEST = Math.max(0, ...templateRows.slice(0, OAKS).map((row) => row.high.y));

  const table: d.Infer<typeof Recipe>[] = [];
  for (const [id, tree] of planted.slice(0, MAX_TREES).entries()) {
    const row = templateRows[id]!;
    const { built, clear } = templates[id]!;
    const leaf = built.clusters[0]?.kind ?? Kind.leaf;
    table.push({ foot: d.vec3i(tree.at[0], 0, tree.at[1]), word: treeWordOf(id, 0, leaf), low: row.low, high: row.high, clusters: row.clusters, crownTop: row.crown.y, clear });
  }

  const footprints = table.map(({ foot, clear }) => ({
    left: Math.floor((foot.x - clear) / SQUARE),
    right: Math.floor((foot.x + clear) / SQUARE),
    back: Math.floor((foot.z - clear) / SQUARE),
    front: Math.floor((foot.z + clear) / SQUARE),
  }));
  const left = OAKS ? Math.min(...footprints.map((box) => box.left)) : 0;
  const back = OAKS ? Math.min(...footprints.map((box) => box.back)) : 0;
  const width = OAKS ? Math.max(...footprints.map((box) => box.right)) - left + 1 : 1;
  const height = OAKS ? Math.max(...footprints.map((box) => box.front)) - back + 1 : 1;
  const index = Array.from({ length: width * height }, () => Array<number>(SLOTS).fill(-1));
  for (const [id, footprint] of footprints.entries()) {
    for (let z = footprint.back; z <= footprint.front; z++) {
      for (let x = footprint.left; x <= footprint.right; x++) {
        const ids = index[(z - back) * width + x - left]!;
        const free = ids.indexOf(-1);
        if (free < 0) throw new Error(`More than ${SLOTS} trees reach the square at ${x * SQUARE}, ${z * SQUARE}`);
        ids[free] = id;
      }
    }
  }

  /** The bench's rows, the index's squares, the library's templates, and the runs, clusters and stamps the templates hold. */
  const Table = d.struct({
    trees: d.arrayOf(Recipe, Math.max(OAKS, 1)),
    squares: d.arrayOf(d.arrayOf(d.i32, SLOTS), index.length),
    templates: d.arrayOf(Template, Math.max(templateRows.length, 1)),
    runs: d.arrayOf(Run, Math.max(runRows.length, 1)),
    clusters: d.arrayOf(Cluster, Math.max(clusterRows.length, 1)),
    stamps: d.arrayOf(d.u32, Math.max(stamps.length, 1)),
  });
  // One buffer, so a kernel that reads the trees binds one buffer for them
  const held = root.createBuffer(Table).$usage('storage');
  const padded = <T>(rows: T[], length: number, empty: T) => [...rows, ...Array.from({ length: length - rows.length }, () => empty)];
  held.write({
    trees: padded(table, Math.max(OAKS, 1), { foot: d.vec3i(), word: 0, low: d.vec3i(), high: d.vec3i(), clusters: d.vec2u(), crownTop: 0, clear: 0 }),
    squares: index,
    templates: padded(templateRows, Math.max(templateRows.length, 1), { low: d.vec3i(), high: d.vec3i(), runs: d.vec2u(), clusters: d.vec2u(), crown: d.vec2i(), wood: 0, stamp: 0, boxed: 0, rings: [d.vec2u(), d.vec2u(), d.vec2u(), d.vec2u()], far: d.vec2u() }),
    runs: padded(runRows, Math.max(runRows.length, 1), { low: d.vec3f(), high: d.vec3f(), radius: 0, tree: 0, kind: 0 }),
    clusters: padded(clusterRows, Math.max(clusterRows.length, 1), { centre: d.vec3f(), half: d.vec3f(), box: 0, kind: 0 }),
    stamps: padded(stamps, Math.max(stamps.length, 1), 0),
  });
  const read = held.as('readonly');
  const fellings = root.createBuffer(Felled).$usage('storage');
  const felled = fellings.as('readonly');
  const felledBytes = fellings.arrayBuffer;
  const felledOrigin = new Int32Array(felledBytes, d.memoryLayoutOf(Felled, (state) => state.centre).offset, 2);
  const felledBits = new Uint32Array(felledBytes, d.memoryLayoutOf(Felled, (state) => state.bits).offset, (FELLED_SQUARES * FELLED_SQUARES) / 32);
  /** Every square felled this session, by key, which the bits hold round their centre. */
  const fellAt = new Map<string, [number, number]>();
  let centred = false;
  let felledX = 0;
  let felledZ = 0;
  const writeFelled = () => {
    felledOrigin[0] = felledX;
    felledOrigin[1] = felledZ;
    felledBits.fill(0);
    for (const [sx, sz] of fellAt.values()) {
      if (Math.abs(sx - felledX) >= FELLED_HALF || Math.abs(sz - felledZ) >= FELLED_HALF) continue;
      const bit = ((sz & (FELLED_SQUARES - 1)) << 8) | (sx & (FELLED_SQUARES - 1));
      felledBits[bit >>> 5]! |= 1 << (bit & 31);
    }
    fellings.write(felledBytes);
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
    if (OAKS === 0) return std.copy(NONE.$);
    const square = std.bitShiftRight(xz, d.vec2u(SQUARE_SHIFT)) - d.vec2i(left, back);
    if (std.any(std.lt(square, d.vec2i())) || std.any(std.ge(square, d.vec2i(width, height)))) return std.copy(NONE.$);
    return std.copy(read.$.squares[square.y * width + square.x]);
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
      const top = d.u32(tree.foot.y + tree.crownTop);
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
    const template = treeTemplateOf(word);
    const code = codeAt(template, unturned(cell - foot, treeTurnOf(word)));
    if (code === 0) return d.u32(0);
    if (code === WOODEN) return read.$.templates[template].wood;
    if (code === DENTED) {
      randf.seed3(std.floor(d.vec3f(cell) * 0.5) + 0.37);
      if (randf.sample() < 0.22) return d.u32(0);
    }
    return crownOf(word);
  };

  /**
   * The word of the world's recipe tree standing for the grove's tree of the packed column `under`
   * at its trunk `trunk`, or 0 for a felled tree or one without a recipe. The recipes grow a
   * palm leaning down the land, a giant, grown where it is its square's, or an oak. Its size follows
   * the tree's height or a roll, its seed its square, so that no two neighbours share one, and its
   * turn a roll of its square.
   */
  const wordOf = (trunk: d.v2i, under: number) => {
    'use gpu';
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
    } else if ((tree.leaf === Kind.leaf && tree.tall === GIANT_TALL) || tree.tall === SMALL_GIANT_TALL) {
      const grown = tree.tall === GIANT_TALL;
      template = d.u32(GIANTS) + (d.u32(pick * 1.99) + std.select(d.u32(0), d.u32(2), grown)) * GIANT_SEEDS + d.u32((((square.x * 5 + square.y * 3) % GIANT_SEEDS) + GIANT_SEEDS) % GIANT_SEEDS);
    } else if (tree.tall === SPIRE_TALL) {
      template = d.u32(SPIRES) + d.u32(pick * 1.99) * SPIRE_SEEDS + d.u32((((square.x * 5 + square.y * 3) % SPIRE_SEEDS) + SPIRE_SEEDS) % SPIRE_SEEDS);
    }
    const leaves = std.select(tree.leaf, d.u32(Kind.frond), template >= PALMS && template < SPIRES);
    return treeWordOf(template, turn, leaves);
  };
  /** Whether a grove's tree, of the packed column `under`, gives way to a world recipe tree. */
  const replaces = (under: number) => {
    'use gpu';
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
   * column `under`: its foot, and in w its word with its template's top over the foot from `TOP_SHIFT`;
   * a w of 0 where none stands.
   */
  const treeAt = (trunk: d.v2i, under: number) => {
    'use gpu';
    const word = wordOf(trunk, under);
    if (word === 0) return d.vec4i(trunk.x, 0, trunk.y, 0);
    return d.vec4i(trunk.x, heightOf(under), trunk.y, d.i32(word | (d.u32(read.$.templates[treeTemplateOf(word)].high.y) << TOP_SHIFT)));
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
    const square = std.bitShiftRight(cell.xz, d.vec2u(3));
    for (let n = 0; n < 25; n++) {
      const oak = oakNear(square + d.vec2i(n % 5, std.intdiv(n, 5)) - 2);
      const rise = cell.y - oak.y;
      if (oak.w === 0 || rise < LOWEST || rise >= treeTopOf(oak.w)) continue;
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

  /** The integer box of cells whose middles lie strictly inside `low` and `high`. */
  const cellsOf = (low: d.v3f, high: d.v3f) => {
    'use gpu';
    const first = d.vec3i(std.floor(low - 0.5)) + 1;
    const end = d.vec3i(std.ceil(high - 0.5));
    return CellBox({ low: d.vec3i(first), size: std.max(end - first, d.vec3i()) });
  };

  return {
    /** The bench's rows as built, their feet before they settle. */
    rows: table,
    /** The bench's rows, and the library's templates, runs, clusters and stamps, for the rings and the twigs. */
    table: read,
    idsAt,
    kindsAtWith,
    treeAt,
    wordOf,
    felledAt,
    replaces,
    clears,
    crownIn,
    centreNear,
    cellsOf,
    layerOf,
    turnedBounds,
    /** How many runs the bench's trees hold, thin and full. */
    runCount: benchRuns,
    /** How many cells over its foot the bench's tallest tree reaches. */
    highest: HIGHEST,
    /** How many cells over its foot the library's tallest tree reaches, the bench's or the world's. */
    tallest: Math.max(0, ...templateRows.map((row) => row.high.y)),
    /**
     * Fells the world's tree whose trunk stands nearest the point `x, z`, in cells, from the next
     * fill on, for the session. Trunks stand in a square's columns 1 to 6, so a point within a cell
     * and a half of one names its square.
     */
    /** Whether the world's tree whose trunk stands nearest the point `x, z` was felled, as `fell` names it. */
    felled: (x: number, z: number) => fellAt.has(`${Math.floor((x + 0.5) / GROVE)},${Math.floor((z + 0.5) / GROVE)}`),
    fell(x: number, z: number) {
      const square: [number, number] = [Math.floor((x + 0.5) / GROVE), Math.floor((z + 0.5) / GROVE)];
      fellAt.set(`${square[0]},${square[1]}`, square);
      writeFelled();
    },
    /** Centres the felled squares' bits on the column `x, z`, the centre of the farthest level that fills the volume's trees. */
    centre(x: number, z: number) {
      const sx = Math.floor(x / GROVE);
      const sz = Math.floor(z / GROVE);
      if (centred && felledX === sx && felledZ === sz) return;
      centred = true;
      felledX = sx;
      felledZ = sz;
      writeFelled();
    },
    destroy() {
      held.destroy();
      fellings.destroy();
    },
  };
}
export type Recipes = ReturnType<typeof create>;
