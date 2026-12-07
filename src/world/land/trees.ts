import { randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { Kind, SEA, turfy } from '../cells.ts';
import * as perlin from '../perlin.ts';
import { countryOf, lowlandOf } from './countries.ts';
import { Ground } from './geography.ts';
import { birchCrown, firRadius, GROVE, GROVE_SHIFT } from './groves.ts';
import { ALPINE, SEED, warped } from './relief.ts';
import { standsAt } from './stands.ts';

export const Grove = d.struct({ trunk: d.vec2i, roll: d.f32, tall: d.u32, leaf: d.u32, pick: d.f32, age: d.f32, grain: d.f32 });

/** Sample the stand's species mix at the grove so the crown agrees across levels */
const standOf = (xz: d.v2f, height: number, pick: number) => {
  'use gpu';
  const p = xz + SEED;
  const montane = std.smoothstep(SEA + 120, SEA + 320, height);
  const low = 1 - std.smoothstep(SEA + 10, SEA + 40, height);
  const firLed = std.smoothstep(-0.3, 0.3, perlin.sample(p / 160 + 3.7) + montane * 1.2 - 0.2);
  const birchLed = (1 - firLed) * low * std.smoothstep(-0.2, 0.3, perlin.sample(p / 130 + 9.1));
  const broadLed = 1 - firLed - birchLed;
  let fir = firLed * 0.7 + broadLed * std.mix(0.25, 0.05, low) + birchLed * 0.05;
  let birch = firLed * 0.05 + broadLed * std.mix(0.05, 0.25, low) + birchLed * 0.7;
  const gold = standsAt(xz, d.f32(0)).x;
  fir = std.mix(fir, 0.08, gold);
  birch = std.mix(birch, 0.72, gold);
  let leaf = d.u32(Kind.leaf);
  if (pick < fir) leaf = Kind.fir;
  else if (pick < fir + birch) leaf = Kind.birch;
  return leaf;
};

/** Thin the forest edge gradually down to isolated trees */
export const densityOf = (forest: number, xz: d.v2f) => {
  'use gpu';
  const gaps = std.mix(0.6, 1, std.smoothstep(-0.25, 0.15, perlin.sample((xz + SEED) / 30 + 5.3)));
  return std.saturate(forest * 1.5) * gaps;
};

export const groveOf = tgpu.fn(
  [d.vec2i],
  Grove,
)((square) => {
  'use gpu';
  randf.seed2(d.vec2f(square));
  // Skipped draws preserve the seeded grove layout. trunkOf must consume the same prefix
  randf.sample();
  randf.sample();
  const trunk = square * GROVE + 1 + d.vec2i(d.vec2f(randf.sample(), randf.sample()) * 5.99);
  const roll = randf.sample();
  randf.sample();
  const pick = randf.sample();
  const age = randf.sample();
  const grain = randf.sample();
  return Grove({ trunk, roll, tall: 0, leaf: Kind.leaf, pick, age, grain });
});

/** Forest density and stand type control leaf kind and tree height */
export const zoned = (grove: d.Infer<typeof Grove>, height: number, forest: number) => {
  'use gpu';
  const montane = std.smoothstep(SEA + 120, SEA + 320, height);
  const high = std.smoothstep(ALPINE.treeline - 250, ALPINE.treeline, height);
  const p = d.vec2f(grove.trunk) + SEED;
  let leaf = standOf(d.vec2f(grove.trunk), height, grove.pick);
  const edge = 1 - std.smoothstep(0.25, 0.5, forest);
  const clump = perlin.sample(p / 20 + 21.3) > 0.25 && perlin.sample(p / 400 + 5.1) > -0.1;
  if (forest < 0.75 && clump && montane < 0.5 && leaf === Kind.leaf) leaf = Kind.rust;
  const grown = 5 + 3.5 * std.smoothstep(0.15, 0.8, forest) + montane * (1 - high) - high * 2.5;
  // Use the age and grain draws to vary height within a stand
  let tall = std.clamp(std.round(grown + std.select(d.f32(0), 1, leaf === Kind.fir) + (grove.grain - 0.5) * 5.5), 4, 9);
  if (grove.age < edge * 0.45) tall = 4;
  if (grove.age > 0.967 && high < 0.5) tall = 10;
  const stand = standsAt(d.vec2f(grove.trunk), d.f32(0));
  if (stand.z > 0.5) tall = std.max(tall - 1, 4);
  if (stand.x > 0.5 && leaf === Kind.leaf && grove.age > 0.8) leaf = Kind.rust;
  const aspen = stand.x > 0.5 && (leaf === Kind.birch || leaf === Kind.leaf) && grove.grain > 0.5;
  if ((aspen || (stand.w > 0.5 && (leaf === Kind.leaf || leaf === Kind.fir) && grove.grain > 0.12)) && high < 0.8) {
    leaf = Kind.leaf;
    tall = SPIRE_ZONE;
  }
  return Grove({ trunk: grove.trunk, roll: grove.roll, tall: d.u32(tall), leaf, pick: grove.pick, age: grove.age, grain: grove.grain });
};

export const trunkOf = tgpu.fn(
  [d.vec2i],
  d.vec2i,
)((xz) => {
  'use gpu';
  // Match the trunk draws in groveOf
  const square = std.bitShiftRight(xz, d.vec2u(GROVE_SHIFT));
  randf.seed2(d.vec2f(square));
  randf.sample();
  randf.sample();
  return square * GROVE + 1 + d.vec2i(d.vec2f(randf.sample(), randf.sample()) * 5.99);
});

/** These packed heights identify recipe tree families and sizes */
export const OAK_TALL = 4;
export const SPIRE_TALL = 10;
export const SPIRE_ZONE = 11;
export const SMALL_GIANT_TALL = 7;
export const GIANT_TALL = 8;
export const PALM_TALL = 9;

/** Each giant-grid square can contain at most one giant */
const GIANT_SHIFT = 5;
const GIANT_GRID = 1 << GIANT_SHIFT;
const GIANT_CLEAR = 14;
const GIANT_GROVES = GIANT_GRID / GROVE;
/** The lower-priority grown giant yields inside this distance */
const GIANT_APART = 26;

/**
 * A giant's lane through the canopy round it: how far it reaches, its half width at the giant and
 * per cell out, and how far each grove's edge strays either way.
 */
const LANE_LONG = 18;
const LANE_WIDE = 3;
const LANE_FLARE = 0.2;
const LANE_RAGGED = 1.5;
const PALMS = 0.3;

/** Match the crown heights of the library templates for coarse levels */
const OAK_TOPS = [13, 16, 19] as const;
const [SMALL_GIANT_TOP, GIANT_TOP, PALM_TOP] = [15, 37, 15];
/**
 * How far a crown reaches from its trunk, in cells: a recipe oak's in its three sizes and a small
 * giant's, as the library's templates reach. A tree's wood reaches `LIMBS` of its crown's reach,
 * and its crown's core is the inner `CORE` of it.
 */
const OAK_REACH = [8.5, 11, 12.5] as const;
export const SMALL_GIANT_REACH = 6;
/** How far a spire's crown reaches, and how high it stands far off, as the library's templates do */
const SPIRE_REACH = 3;
const SPIRE_TOP = 20;
export const OAK_REACHES = tgpu.const(d.arrayOf(d.f32, 3), [...OAK_REACH]);
const [LIMBS, CORE] = [0.55, 0.25];
export const reachOf = (tree: d.Infer<typeof Grove>, under: d.Infer<typeof Ground>) => {
  'use gpu';
  if (tree.tall === SPIRE_ZONE) return d.f32(SPIRE_REACH);
  if (tree.leaf === Kind.fir) return d.f32(firRadius(d.i32(tree.tall))) + 0.5;
  if (tree.leaf === Kind.leaf || tree.leaf === Kind.rust) {
    if (tree.leaf === Kind.leaf && under.lakes >= 0.5 && under.height < SEA + 60) return d.f32(SMALL_GIANT_REACH);
    return OAK_REACHES.$[std.select(std.select(d.u32(2), 1, tree.tall <= 7), 0, tree.tall <= 5)];
  }
  return birchCrown(d.i32(tree.tall), d.u32(0)).wide + 0.5;
};
/**
 * Limit reach so a branch cannot enter a neighbouring trunk's core. If even the smallest crown
 * will not fit, the lower roll wins. Evaluate neighbours on the same ground for every level
 */
export const roomOf = (grove: d.Infer<typeof Grove>, under: d.Infer<typeof Ground>, standing: number, least: number) => {
  'use gpu';
  const square = std.bitShiftRight(grove.trunk, d.vec2u(GROVE_SHIFT));
  let room = d.f32(64);
  for (let n = 0; n < 25; n++) {
    if (n === 12) continue;
    const near = groveOf(square + d.vec2i((n % 5) - 2, std.intdiv(n, 5) - 2));
    if (near.roll >= densityOf(under.forest, d.vec2f(near.trunk)) * standing) continue;
    const fits = std.distance(d.vec2f(grove.trunk), d.vec2f(near.trunk)) / (LIMBS + CORE);
    if (fits >= least) room = std.min(room, fits);
    else if (near.roll < grove.roll) room = 0;
  }
  return room;
};

const giantIn = (square: d.v2i) => {
  'use gpu';
  randf.seed2(d.vec2f(square) + 0.29);
  const pick = d.vec2i(std.floor(d.vec2f(randf.sample(), randf.sample()) * 3.99));
  const kept = randf.sample() < 0.2;
  const trunk = trunkOf((square * GIANT_GROVES + pick) * GROVE);
  return d.vec3i(trunk, std.select(d.i32(0), 1, kept));
};
/**
 * The way the lane runs from the giant of `square`, cleared of groves so its foot, trunk and first
 * fork read from that side, on two giants in five; zero on the rest.
 */
const laneOf = (square: d.v2i) => {
  'use gpu';
  randf.seed2(d.vec2f(square) + 0.29);
  // Skip the draws consumed by the giant itself
  randf.sample();
  randf.sample();
  randf.sample();
  const opens = randf.sample() < 0.4;
  const angle = randf.sample() * Math.PI * 2;
  return std.select(d.vec2f(), d.vec2f(std.cos(angle), std.sin(angle)), opens);
};
/**
 * Which of the four ways along the axes, as `WAYS` in the recipes order them, the lowland falls
 * fastest from the column `trunk`: the way a palm leans. Palms grow only on warm shores a few cells
 * over the sea, where the land is the lowland's shore, so its height alone serves, without the
 * ranges, relief and landmarks the whole ground puts over it.
 */
export const downhillOf = (trunk: d.v2i) => {
  'use gpu';
  const at = d.vec2f(trunk) + 0.5 + SEED;
  // Use one lowland call site for all four samples to limit shader inlining
  let way = d.u32(0);
  let lowest = d.f32(0);
  for (let k = d.u32(0); k < 4; k++) {
    const along = std.select(d.f32(3), -3, k >= 2);
    const q = warped(at + std.select(d.vec2f(along, 0), d.vec2f(0, along), (k & 1) === 1));
    const height = lowlandOf(q, countryOf(q)).x;
    if (k === 0 || height < lowest) {
      way = k;
      lowest = height;
    }
  }
  return way;
};
/**
 * What grows at the grove whose trunk is `trunk`, rolling `roll`,
 * on the ground `under` its trunk: -1 nothing, 0 the grove's own tree, or a giant's or palm's tall. A warm shore grows palms alone; in the lake district a square's giant stands
 * whatever its grove rolled, clears the groves round it and along its lane, and the broadleaves past
 * it grow as the smaller giants under it.
 */
export const worldTreeOf = (trunk: d.v2i, roll: number, under: d.Infer<typeof Ground>) => {
  'use gpu';
  if (under.pond > 0) return d.i32(0);
  if ((under.kind === Kind.sand || turfy(under.kind)) && under.height >= SEA && under.height < SEA + 6 && under.warm > 0.3)
    return std.select(d.i32(-1), PALM_TALL, roll < PALMS);
  if ((!turfy(under.kind) && under.kind !== Kind.basalt) || under.lakes < 0.5 || under.height >= SEA + 60) return d.i32(0);
  const square = std.bitShiftRight(trunk, d.vec2u(GIANT_SHIFT));
  const own = giantIn(square);
  let grown = own.z === 1 && std.all(std.eq(own.xy, trunk));
  let cleared = false;
  randf.seed2(d.vec2f(trunk) + 0.53);
  const ragged = (randf.sample() * 2 - 1) * LANE_RAGGED;
  // The giants of the squares round it, where the lake district reaches them: a grown one gives way
  // to one before it too near, and the rest clear the groves round them
  for (let n = 0; n < 9; n++) {
    const step = d.vec2i((n % 3) - 1, std.intdiv(n, 3) - 1);
    const near = giantIn(square + step);
    if (near.z !== 1 || std.all(std.eq(near.xy, trunk))) continue;
    const off = d.vec2f(trunk - near.xy);
    const far = std.length(off);
    const yields = grown && n < 4 && far < GIANT_APART;
    const lane = laneOf(square + step);
    const along = std.dot(off, lane);
    const opened = along > 0 && along < LANE_LONG && std.abs(off.x * lane.y - off.y * lane.x) < LANE_WIDE + along * LANE_FLARE + ragged;
    if (!yields && (grown || (far >= GIANT_CLEAR && !opened))) continue;
    if (countryOf(warped(d.vec2f(near.xy) + 0.5 + SEED)).z < 0.5) continue;
    if (yields) grown = false;
    if (far < GIANT_CLEAR || opened) cleared = true;
  }
  if (grown) return d.i32(GIANT_TALL);
  if (cleared) return d.i32(-1);
  return d.i32(SMALL_GIANT_TALL);
};
/** How high far off the crown of a grove's tree `tree` stands over the ground, where `worldTreeOf` gave `world`: its own height, or its recipe tree's crown */
export const farTopOf = (tree: d.Infer<typeof Grove>, world: number) => {
  'use gpu';
  let top = d.i32(tree.tall) + 1;
  if (world === 0 && tree.leaf !== Kind.leaf && tree.leaf !== Kind.rust) return top;
  if (world === GIANT_TALL) top = GIANT_TOP;
  else if (world === PALM_TALL) top = PALM_TOP;
  else if (world === SMALL_GIANT_TALL && tree.leaf === Kind.leaf) top = SMALL_GIANT_TOP;
  else if (tree.tall === SPIRE_ZONE) top = SPIRE_TOP;
  else if (tree.leaf === Kind.leaf || tree.leaf === Kind.rust)
    top = std.select(std.select(d.i32(OAK_TOPS[2]), OAK_TOPS[1], tree.tall <= 7), OAK_TOPS[0], tree.tall <= 5);
  return top;
};
