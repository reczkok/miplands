import { Kind } from '../cells.ts';
import { add, along, builderOf, type Built, cellOf, outThenUp, SINK, spread, streamOf, type V3, WAYS, wayNear } from './builder.ts';
import { palm } from './palm.ts';
import { FULL } from './schema.ts';

/**
 * The recipe trees' species, each a pure function of its seed: oaks, the jungle's giants and the
 * small trees of the canopy under them, and spires; palms grow in `palm`. Then the catalogue the
 * library builds the world's templates from, and the bench's stands.
 */

/**
 * The world's oaks: three sizes by `zoned`'s heights, 4 and 5, 6 and 7, and 8 and over, each in
 * `OAK_SEEDS` templates. A grove's square picks its seed so that no two neighbours share one.
 */
export const OAK_SIZES = [0.65, 0.9, 1.1] as const;
export const OAK_SEEDS = 16;
/** The world's giants: the smaller ones under the canopy in two sizes, then the grown ones in two, each in `GIANT_SEEDS` templates. */
export const GIANT_SIZES = [0.35, 0.45, 0.85, 1] as const;
export const GIANT_SEEDS = 12;
/** The world's palms: four leans, each in `PALM_SEEDS` templates, all leaning along +x before their turn. */
export const PALM_LEANS = [0.2, 0.5, 0.8, 1] as const;
export const PALM_SEEDS = 8;
/** The spires: two sizes, each in `SPIRE_SEEDS` templates. */
export const SPIRE_SIZES = [0.8, 1.05] as const;
export const SPIRE_SEEDS = 12;

export type Species = 'oak' | 'giant' | 'palm' | 'spire';
/** A tree to grow: its species, its seed and its trunk's column; its size, 1 when grown; and a palm's lean, from 0 to 1. */
export interface Planted {
  readonly species: Species;
  readonly seed: number;
  readonly at: readonly [number, number];
  readonly size?: number;
  readonly lean?: number;
}

/**
 * A broadleaf oak of `size` 1 when grown, younger under it, its low bough reaching towards `open`:
 * a trunk two cells wide, one when young. A grown oak's low bough leaves
 * one face of the trunk at its fork and runs out in long runs with few risers under a mass of its
 * own, with daylight under it and a notch of sky over it; the trunk narrows to a leader of one cell
 * that climbs into the dome, a thin daughter bending up off it higher up and a third bough leaving the trunk
 * between. Leaf masses sit on twigs that leave the boughs out and then up, overlapping into a dome
 * with holes, wide and low or narrower and tall, leaning a little one way.
 */
export const oak = (seed: number, size: number, open: number) => {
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
export const giant = (seed: number, size: number) => {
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
export const CANOPY_FORMS = ['stacked', 'leaning', 'stems', 'flat', 'stacked', 'leaning', 'stems', 'stacked', 'leaning', 'flat', 'stems', 'stacked'] as const;

/**
 * A small jungle tree of the canopy under the giants, of `size` near 1, in the form `form`: a
 * stacked tree's crown two or three rounded masses, each over and beside the last and smaller; a
 * leaning tree's stepped trunk out to one side under two masses; a many-stemmed tree's two or
 * three trunks parting from one foot, a mass on each; a flat one's wide flat mass over a smaller
 * one. Every trunk stands in whole cells, and about a third of the trees trail vines.
 */
export const canopy = (seed: number, size: number, form: (typeof CANOPY_FORMS)[number]) => {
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
 * A spire of `size` 1 when grown: a tall narrow tree, a trunk a cell wide
 * standing straight up through a column of rounded masses that narrow and shorten towards a
 * pointed top, each on a short twig out from the trunk and turning round it a little, so the
 * crown reads as one tall column, not stacked plates; the lowest leaves a third of the way up.
 */
export const spire = (seed: number, size: number) => {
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

export const grow = (tree: Planted): Built => {
  // The oaks' low boughs reach out over the beach, north-east of them
  if (tree.species === 'oak') return oak(tree.seed, tree.size ?? 1, -Math.PI / 4);
  if (tree.species === 'giant') return giant(tree.seed, tree.size ?? 1);
  if (tree.species === 'spire') return spire(tree.seed, tree.size ?? 1);
  // Out over the sea, which lies north-east of the bench's shore
  return palm(tree.seed, -Math.PI / 4, tree.lean ?? 0.6);
};
