import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { CEILING, DRY_SHIFT, HEIGHT_MASK, Kind, KIND_SHIFT, SEA, TREE_SHIFT } from './cells.ts';

/** One tree may stand in each square of this many columns, its crown inside the square. */
export const GROVE = 8;
/** The thick lawn grows on turf this many cells around the eye. */
export const LAWN = 14;

/** How thick the grass of a cell grows, around 0.15 to 1.35: a slow noise of clumps. */
export const clumpOf = (cell: d.v2f) => {
  'use gpu';
  return perlin2d.sample(cell * 0.13) * 0.6 + 0.75;
};

/** The linear colour of each kind, by `Kind`. */
export const COLORS = [
  d.vec3f(),
  d.vec3f(0.2, 0.115, 0.065),
  d.vec3f(0.25, 0.25, 0.3),
  d.vec3f(0.46, 0.37, 0.23),
  d.vec3f(0.05, 0.14, 0.024),
  d.vec3f(1, 0.55, 0.2),
  d.vec3f(0.07, 0.045, 0.03),
  d.vec3f(0.035, 0.115, 0.025),
  d.vec3f(0.7, 0.72, 0.8),
  d.vec3f(0.025, 0.095, 0.04),
  d.vec3f(0.11, 0.19, 0.035),
  d.vec3f(0.3, 0.095, 0.025),
  d.vec3f(0.52, 0.5, 0.45),
  d.vec3f(0.06, 0.055, 0.06),
  d.vec3f(0.34, 0.115, 0.05),
  d.vec3f(0.012, 0.016, 0.02),
];

const PALETTE = tgpu.const(d.arrayOf(d.vec3f, COLORS.length), COLORS);
/** How rough each kind's surface is, by `Kind`: snow and rock catch a low sun, turf and soil scatter it. */
const ROUGHNESS = tgpu.const(d.arrayOf(d.f32, COLORS.length), [1, 0.9, 0.55, 0.8, 0.9, 0.6, 0.75, 0.7, 0.4, 0.75, 0.7, 0.7, 0.7, 0.65, 0.7, 0.12]);
/** The roughness of a kind's surface. */
export const roughnessOf = (kind: number) => {
  'use gpu';
  return ROUGHNESS.$[kind];
};
/** The colour of a kind's surface. */
export const colorOf = (kind: number) => {
  'use gpu';
  return d.vec3f(PALETTE.$[kind]);
};
const STRAW = d.vec3f(0.3, 0.25, 0.08);
/** The colour of turf, from lush at 0 to dry at 1. */
export const turfOf = (dry: number) => {
  'use gpu';
  return std.mix(PALETTE.$[Kind.grass], STRAW, dry);
};
/** What grows and lies on the ground: moss in the wet and shade, leaf litter under woods, gravel under cliffs. */
const MOSS = d.vec3f(0.1, 0.147, 0.056);
const LITTER = d.vec3f(0.15, 0.08, 0.035);
const GRAVEL = d.vec3f(0.29, 0.27, 0.24);
/**
 * How thickly pebbles strew a column's top, from 0 to 1: beaches at the water's edge, fans under
 * cliffs where the land's look bares rock, and bare stony floors.
 */
export const strewnOf = (kind: number, height: number, rock: number) => {
  'use gpu';
  const sandy = kind === Kind.sand;
  const beach = std.select(d.f32(0), std.saturate(1 - std.abs(height - SEA - 1) / 3), sandy);
  const scree = std.select(d.f32(0), rock, sandy || kind === Kind.soil || kind === Kind.grass);
  const stony = std.select(d.f32(0), 0.35 + 0.5 * rock, kind === Kind.stone || kind === Kind.clay || kind === Kind.ash);
  return std.max(std.max(beach * 0.6, scree), stony);
};
/**
 * The mean colour of pebbles over ground of a kind and colour: its own rock's on red rock and ash,
 * else gravel, taking a little of the ground's.
 */
export const pebbleOf = (kind: number, ground: d.v3f) => {
  'use gpu';
  const stone = std.select(GRAVEL, colorOf(kind) * 0.8, kind === Kind.clay || kind === Kind.ash);
  return std.mix(stone, ground, 0.35) * 0.75;
};
/** Blades vary between these, and towards the turf's colour where the land is dry. */
export const LUSH = d.vec3f(0.04, 0.125, 0.02);
export const YOUNG = d.vec3f(0.12, 0.19, 0.028);
/** The colour of a blade over turf of colour `bare`: `shade` picks between lush and young. */
export const bladeOf = (bare: d.v3f, dry: number, shade: number) => {
  'use gpu';
  return std.mix(std.mix(LUSH, YOUNG, shade), bare, 0.3 + dry * 0.7);
};
/** Flowers' petals: cream, yellow and violet. */
const PETALS = tgpu.const(d.arrayOf(d.vec3f, 3), [d.vec3f(0.85, 0.82, 0.7), d.vec3f(0.9, 0.6, 0.08), d.vec3f(0.45, 0.25, 0.75)]);
/** The share of a lawn's blades that flower in the thick of a colony, and of its face their heads cover from afar. */
export const BLOOMING = 0.05;
const PETAL_COVER = 0.12;
/** How far, in cells, colonies tint a meadow seen from afar. */
const BLOOMS_SEEN = 600;
/**
 * Flowers grow in colonies over the meadows, each of one colour: how thickly at a point, from 0
 * to 1, in w, and the colony's petal colour.
 */
export const bloomOf = (xz: d.v2f) => {
  'use gpu';
  const colony = std.saturate((perlin2d.sample(xz * 0.045 + 11.3) - 0.2) * 3);
  const hue = perlin2d.sample(xz * 0.02 + 3.7);
  const petal = PETALS.$[std.select(std.select(d.u32(2), d.u32(1), hue < 0.2), d.u32(0), hue < -0.2)];
  return d.vec4f(petal, colony);
};
/**
 * The colour of a lawn `away` cells from the eye, its blades over turf of colour `bare`, shaded at
 * their feet, with the heads of its flowers.
 */
export const lawnOf = (bare: d.v3f, dry: number, xz: d.v2f, away: number) => {
  'use gpu';
  const lawn = std.mix(bladeOf(bare, dry, 0.5) * 0.8, bare, 0.2);
  // Past where a colony shrinks to a few pixels, the meadow keeps its plain colour
  const seen = std.saturate((BLOOMS_SEEN - away) / (BLOOMS_SEEN * 0.5)) * (1 - dry);
  if (seen <= 0) return lawn;
  const bloom = bloomOf(xz);
  return std.mix(lawn, bloom.xyz, bloom.w * PETAL_COVER * seen);
};
/** The share of a grove's ground its tree's crown covers, about. */
const CROWN = 0.35;

/**
 * How a map cell looks from afar, kept beside its column: the colour of its top under the cover it
 * grows, the share of it under crowns, the land's slope over a few cells, how open it lies to the
 * sky and the share of it that is bare rock face. Every level holds the same world's fields filtered
 * to its cells, so a coarse cell looks as the fine cells under it do on average.
 */
export const Look = d.struct({
  color: d.vec3f,
  canopy: d.f32,
  normal: d.vec3f,
  open: d.f32,
  rock: d.f32,
});
/** A look's two words: its colour, in square roots, and canopy; then its slope, openness and rock. */
export const packLook = (look: d.Infer<typeof Look>) => {
  'use gpu';
  return d.vec2u(
    std.pack4x8unorm(d.vec4f(std.sqrt(std.saturate(look.color)), look.canopy)),
    std.pack4x8unorm(d.vec4f(look.normal.xz * 0.5 + 0.5, look.open, look.rock)),
  );
};
export const unpackLook = (words: d.v2u) => {
  'use gpu';
  const first = std.unpack4x8unorm(words.x);
  const second = std.unpack4x8unorm(words.y);
  const across = second.xy * 2 - 1;
  return Look({
    color: first.xyz * first.xyz,
    canopy: first.w,
    normal: d.vec3f(across.x, std.sqrt(std.max(1 - std.dot(across, across), 0)), across.y),
    open: second.z,
    rock: second.w,
  });
};
/** A look `t` of the way to `other`. */
export const mixLooks = (look: d.Infer<typeof Look>, other: d.Infer<typeof Look>, t: number) => {
  'use gpu';
  return Look({
    color: std.mix(look.color, other.color, t),
    canopy: std.mix(look.canopy, other.canopy, t),
    normal: std.normalize(std.mix(look.normal, other.normal, t)),
    open: std.mix(look.open, other.open, t),
    rock: std.mix(look.rock, other.rock, t),
  });
};

/** Where the world's one seed places the origin in the noise. */
const SEED = d.vec2f(1830, -2440);

const Ground = d.struct({ height: d.f32, kind: d.u32, dry: d.f32, forest: d.f32 });
/** A map cell: its packed column, and the first word of its look. */
export const Cell = d.struct({ column: d.u32, look: d.u32 });
const Grove = d.struct({ trunk: d.vec2i, roll: d.f32, tall: d.u32, leaf: d.u32 });
/**
 * A column's tree: `tall` trunk cells, 0 for none, standing `offset` columns into its cell and
 * `rise` cells over its top, on the ground of its trunk's own column, so every level draws a
 * grove's tree as the same tree.
 */
export const Tree = d.struct({ tall: d.i32, leaf: d.u32, offset: d.vec2i, rise: d.i32 });

/** How much of an octave `wavelength` columns long survives sampling every `spacing` columns. */
const kept = (wavelength: number, spacing: number) => {
  'use gpu';
  return std.saturate(wavelength / (2 * spacing) - 0.5);
};

/** The side of a volcano's cell, and of a mesa's or an island ring's: each holds one at most. */
const VOLCANO_CELL = 2048;
const FEATURE_CELL = 896;
/** On a canyon's floor, one boulder may lie in each square this wide, a shrub in each `SHRUB`, a spire in each `SPIRE`. */
const BOULDER = 12;
const SHRUB = 5;
const SPIRE = 150;

/** The volcano of a cell `VOLCANO_CELL` wide: its centre, radius and height, the height 0 where none stands. */
const volcanoOf = (cell: d.v2f) => {
  'use gpu';
  randf.seed3(d.vec3f(cell, 11.3));
  const centre = (cell + 0.25 + d.vec2f(randf.sample(), randf.sample()) * 0.5) * VOLCANO_CELL;
  const active = randf.sample() < 0.28;
  const radius = 240 + 110 * randf.sample();
  const tall = 170 + 70 * randf.sample();
  return d.vec4f(centre, radius, std.select(d.f32(0), tall, active));
};

/** How far a column lies from the nearest volcano's centre, in that volcano's radii: past 1 off its cone. */
export const volcanoNear = (xz: d.v2f) => {
  'use gpu';
  const p = xz + SEED;
  const home = std.floor(p / VOLCANO_CELL);
  let nearest = d.f32(2);
  for (let n = 0; n < 9; n++) {
    const volcano = volcanoOf(home + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1));
    if (volcano.w > 0) nearest = std.min(nearest, std.distance(p, volcano.xy) / volcano.z);
  }
  return nearest;
};

/** Steps of `rise` cells with short slopes between them, as rock that weathers in strata. */
const strata = (height: number, rise: number) => {
  'use gpu';
  const tread = height / rise;
  return (std.floor(tread) + std.smoothstep(0.42, 0.58, std.fract(tread))) * rise;
};

/**
 * Fine relief in four octaves that settle on slopes: each octave weighs less where the ones before
 * it already slope, so hollows stay smooth and crests stay rough. Octaves finer than `spacing`
 * fade out.
 */
const damped = (q: d.v2f, spacing: number) => {
  'use gpu';
  let sum = d.f32(0);
  let slope = d.vec2f();
  let wavelength = d.f32(160);
  let weight = d.f32(1);
  for (let octave = 0; octave < 4; octave++) {
    const sample = perlin2d.sampleWithGradient(q / wavelength + d.vec2f(17.3, 41.7) * d.f32(octave));
    slope += sample.yz;
    const keep = std.smoothstep(2 * spacing, 4 * spacing, wavelength);
    sum += (keep * weight * sample.x) / (1 + 0.8 * std.dot(slope, slope));
    wavelength /= 1.95;
    weight *= 0.5;
  }
  return sum;
};

/**
 * The land at a point. A warped field lays out lakes and lowland; long belts of ridged mountains
 * cross it with saddles between their peaks; dry country rises into plateaus that break in strata
 * of red rock; wide dry canyons wind through the belts and plateaus; and a few landmarks stand out
 * on cells of their own: volcanoes with a crater, lone mesas, rings of cliffed islands in the
 * lakes. Every one of these is the same at every level; only the fine relief fades with `spacing`.
 */
const groundAt = tgpu.fn([d.vec2f, d.f32], Ground)((xz, spacing) => {
  'use gpu';
  const p = xz + SEED;
  // One warp for every large field, so shores, belts and canyons bend together
  const q = p + d.vec2f(perlin2d.sample(p / 900 + 3.7), perlin2d.sample(p / 900 + 41.9)) * 90;
  const patchy = perlin2d.sample(q / 140 + 21.9);

  // Lowland: basins that fill into lakes, and swells between them
  const basin = perlin2d.sample(q / 560 + 37.1) + perlin2d.sample(q / 2600) * 0.6;
  const inland = std.smoothstep(-0.36, -0.14, basin);
  const upland = std.smoothstep(-0.2, 0.3, basin);
  const swell = perlin2d.sample(q / 150 + 5.3) * 0.5 + 0.5;
  const knoll = perlin2d.sample(q / 61 + 19.7) * kept(61, spacing);
  let height = SEA - 10 + inland * (12 + swell * swell * (6 + upland * 16) + knoll * 4);

  // Mountain belts: narrow across, long along a turned axis, peaks on ridged spines, saddles
  // where the crest line sags
  const r = d.vec2f(q.x * 0.8139 - q.y * 0.581, q.x * 0.581 + q.y * 0.8139);
  const across = perlin2d.sample(r / d.vec2f(3000, 640) + 11.7);
  const range = std.smoothstep(-0.08, 0.2, perlin2d.sample(q / 3400 + 61.3) + upland * 0.15);
  const belt = (1 - std.smoothstep(0.04, 0.24, std.abs(across))) * (0.35 + 0.65 * inland) * range;
  const crest = 0.35 + 0.65 * std.smoothstep(-0.3, 0.3, perlin2d.sample(r / d.vec2f(760, 2400) + 5.1));
  const spineLong = 1 - std.abs(perlin2d.sample(r / d.vec2f(420, 170) + 43.2));
  const spineShort = 1 - std.abs(perlin2d.sample(q / 150 + 9.4));
  const spine = std.pow(spineLong, 3) * 0.75 + std.pow(spineShort, 3) * 0.25 * kept(150, spacing);
  const rise = belt * belt * (24 + crest * (30 + 200 * std.pow(spine, 1.6)));
  height += rise;

  // Dry country: plateaus in strata with a narrow edge, so their rims stand as cliffs
  const dryness = perlin2d.sample(q / 1300 + 73.4);
  const dry = std.smoothstep(-0.02, 0.28, dryness) * inland;
  const lift = std.smoothstep(0.16, 0.22, perlin2d.sample(q / 700 + 8.9) + dry * 0.25);
  const plateau = dry * lift * (1 - belt);
  const shelf = strata(84 + 26 * perlin2d.sample(q / 600 + 21.9), d.f32(12));
  height = std.mix(height, std.max(height, shelf), plateau);

  // Canyons: the zero line of a warped field, its distance in cells from its gradient; floors
  // stay dry above the sea
  const line = perlin2d.sampleWithGradient(q / d.vec2f(1000, 700) + 83.1);
  const gradient = line.yz / d.vec2f(1000, 700);
  const apart = std.abs(line.x) / std.max(std.length(gradient), 1 / 1500);
  const reaches =
    inland * std.smoothstep(0.08, 0.35, std.max(belt, dry)) * std.smoothstep(0.02, 0.2, perlin2d.sample(q / 2400 + 17.7));
  const floor = SEA + 6 + 3 * perlin2d.sample(q / 400 + 2.2);
  const shoulder = (1 - std.smoothstep(48, 120, apart)) * reaches;
  const wall = (1 - std.smoothstep(26, 46, apart)) * reaches;
  height = std.mix(height, std.min(height, floor + (height - floor) * 0.5), shoulder);
  height = std.mix(height, std.min(height, floor), wall);

  // Fine relief, rough on mountains, quiet on plateaus and canyon floors
  const relief = (4 + 30 * belt * belt) * (1 - wall) * (1 - plateau * 0.8);
  height += damped(q, spacing) * relief;

  // A canyon's floor: a dry bed winding down its middle, boulders fallen from the walls, low
  // shrubs and here and there a spire of red rock the walls left standing
  let bed = d.f32(0);
  let boulder = d.f32(0);
  let shrub = d.u32(0);
  let spire = d.f32(0);
  const onFloor = wall * std.saturate(floor + 3 - height);
  if (onFloor > 0) {
    const across = line.x / std.max(std.length(gradient), 1 / 1500);
    const channel = std.abs(across - perlin2d.sample(q / 170 + 13.3) * 16);
    bed = (1 - std.smoothstep(2, 4.5 + spacing * 0.5, channel)) * onFloor;
    height -= bed * 1.5;

    const square = std.floor(p / BOULDER);
    randf.seed3(d.vec3f(square, 51.7));
    const radius = 1.3 + 1.6 * randf.sample();
    const centre = (square + 0.25 + d.vec2f(randf.sample(), randf.sample()) * 0.5) * BOULDER;
    const off = std.distance(p, centre) / radius;
    if (randf.sample() < 0.3 && off < 1) {
      boulder = std.saturate(onFloor * 2 - 1) * std.saturate((radius * 2) / spacing - 0.5);
      height += boulder * radius * 1.3 * std.sqrt(1 - off * off);
    }

    const spireSquare = std.floor(p / SPIRE);
    randf.seed3(d.vec3f(spireSquare, 63.1));
    const spireAt = (spireSquare + 0.3 + d.vec2f(randf.sample(), randf.sample()) * 0.4) * SPIRE;
    const width = 3 + 3 * randf.sample();
    const tall = 18 + 26 * randf.sample();
    const reach = std.distance(p, spireAt) / width;
    if (randf.sample() < 0.6 && reach < 1.5) {
      spire = std.smoothstep(1.5, 0.9, reach) * onFloor;
      height = std.max(height, strata(floor + tall * std.mix(0.12, 1, std.smoothstep(1.5, 0.95, reach)), d.f32(3)) * spire + height * (1 - spire));
    }

    const shrubSquare = std.floor(xz / SHRUB);
    randf.seed3(d.vec3f(shrubSquare, 77.9));
    const shrubAt = shrubSquare * SHRUB + 1 + std.floor(d.vec2f(randf.sample(), randf.sample()) * 2.99);
    const plus = std.abs(std.floor(xz) - shrubAt);
    if (spacing < 2 && randf.sample() < 0.35 && plus.x + plus.y <= 1 && onFloor > 0.7 && bed < 0.3) {
      shrub = std.select(d.u32(Kind.rust), d.u32(Kind.fir), randf.sample() < 0.6);
    }
  }

  // Landmarks, each from its cell's own seed, so they stand the same wherever they are asked
  let ash = d.f32(0);
  let mesa = d.f32(0);
  const volcanoCell = std.floor(p / VOLCANO_CELL);
  for (let n = 0; n < 9; n++) {
    const volcano = volcanoOf(volcanoCell + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1));
    const tall = volcano.w;
    const off = std.distance(p, volcano.xy) / volcano.z;
    if (tall > 0 && off < 1) {
      const rim = tall * std.pow(0.8, 1.4);
      let cone = tall * std.pow(1 - off, 1.4);
      if (off < 0.2) cone = std.mix(rim - 58, rim, std.smoothstep(0.09, 0.2, off));
      height = std.max(height, SEA - 6 + cone + perlin2d.sample(q / 30) * 3 * (1 - off));
      ash = std.max(ash, std.smoothstep(0.75, 0.55, off));
    }
  }
  const featureCell = std.floor(p / FEATURE_CELL);
  for (let n = 0; n < 9; n++) {
    const cell = featureCell + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1);
    randf.seed3(d.vec3f(cell, 29.7));
    const centre = (cell + 0.3 + d.vec2f(randf.sample(), randf.sample()) * 0.4) * FEATURE_CELL;
    const roll = randf.sample();
    const radius = 70 + 70 * randf.sample();
    const top = SEA + 64 + 48 * randf.sample();
    const off = std.distance(p, centre) / radius;
    if (roll < 0.22 && off < 1.6) {
      // A lone mesa: a flat top on cliffs over a skirt of fallen rock
      const cliff = std.smoothstep(1, 0.9, off);
      const skirt = std.smoothstep(1.6, 1, off) * 0.3;
      height = std.max(height, strata(std.mix(height, top, std.max(cliff, skirt)), d.f32(6)));
      mesa = std.max(mesa, std.smoothstep(1.2, 0.95, off));
    } else if (roll > 0.7 && off < 2.4 && height < SEA - 1) {
      // A ring of islands in a lake, walled in cliffs
      const isle = perlin2d.sample(q / 58 + cell * 7.1) + 0.3 * (1 - off / 2.4) - 0.12;
      const raised = SEA + 5 + 9 * std.saturate(isle * 4);
      height = std.mix(height, raised, std.smoothstep(0.0, 0.05, isle));
    }
  }
  height = std.clamp(height, 2, CEILING - 14);

  // Surfaces: beaches, bare spines, snowy crests, red rock in dry country and dark ash
  const bare = rise > 64 + patchy * 24 || height > 165 + patchy * 10;
  const red = (plateau > 0.25 && height > SEA + 14) || (wall + shoulder * 0.6) * (0.4 + dry) > 0.3 || mesa > 0.5;
  let kind = d.u32(Kind.grass);
  if (height < SEA + 1.6 + patchy * 1.5) kind = Kind.sand;
  if (height < SEA - 7) kind = Kind.soil;
  if (red) kind = Kind.clay;
  // Canyon walls keep their red bands through a range; their floors are sand or grass
  if (bare && wall + shoulder * 0.6 < 0.5) kind = Kind.stone;
  if (wall > 0.5 && height < floor + 2) kind = std.select(d.u32(Kind.grass), d.u32(Kind.sand), dry > 0.2);
  if (bed > 0.5) kind = std.select(d.u32(Kind.sand), d.u32(Kind.stone), perlin2d.sample(p / 3.1) > 0.35);
  if (boulder > 0.3) kind = Kind.stone;
  if (spire > 0.5) kind = Kind.clay;
  if (shrub !== 0) {
    height += 1;
    kind = shrub;
  }
  if (ash > 0.5 && height > SEA + 3) kind = Kind.ash;
  if (height > 212 + patchy * 14) kind = Kind.snow;

  // Woods fill the wet valleys and thin out up the slopes; dry country holds a tree here and there
  const woods = std.smoothstep(-0.05, 0.3, perlin2d.sample(q / 260 + 71.3));
  const clumps = perlin2d.sample(q / 47 + 15.4) * 0.5 + 0.5;
  const valley = (1 - std.smoothstep(SEA + 20, SEA + 90, height)) * (1 - dry * 0.92);
  return Ground({
    height: std.floor(height),
    kind,
    dry: std.saturate(dry * 0.8 + (height - 90) / 80 + patchy * 0.3),
    forest: (0.02 + woods * (0.1 + clumps * 0.75) * valley) * (1 - std.smoothstep(130, 170, height)),
  });
});

/** The tree that may stand in a grove: its trunk's column and what it rolls for size and leaf. */
const groveOf = tgpu.fn([d.vec2i], Grove)((square) => {
  'use gpu';
  randf.seed2(d.vec2f(square));
  // A crown reaches three cells from its trunk, so a trunk four from the square's edge keeps it inside
  const trunk = square * GROVE + 3 + d.vec2i(d.vec2f(randf.sample(), randf.sample()) * 1.99);
  const roll = randf.sample();
  let tall = d.u32(4 + randf.sample() * 3.99);
  const pick = randf.sample();
  let leaf = d.u32(Kind.leaf);
  if (pick > 0.45) leaf = Kind.fir;
  if (pick > 0.78) {
    leaf = Kind.birch;
    tall += 2;
  }
  if (pick > 0.93) leaf = Kind.rust;
  return Grove({ trunk, roll, tall, leaf });
});

/** The column a grove's tree stands on, whether or not one grows there. */
export const trunkOf = tgpu.fn([d.vec2i], d.vec2i)((xz) => {
  'use gpu';
  return groveOf(std.bitShiftRight(xz, 3)).trunk;
});

/**
 * The colour of the top of a ground of `kind` around `xz`, under the cover its place grows: moss
 * where it lies wet and sheltered, leaf litter under woods, and the land's slow changes of tone, all
 * fixed in the world and filtered to cells `spacing` wide.
 */
export const groundColorOf = (kind: number, dry: number, forest: number, xz: d.v2f, spacing: number) => {
  'use gpu';
  const p = xz + SEED;
  let color = colorOf(kind);
  if (kind === Kind.grass) color = turfOf(dry);
  const soft = kind === Kind.grass || kind === Kind.soil || kind === Kind.stone;
  const mossy = perlin2d.sample(p / 23 + 7.1) * kept(23, spacing) + perlin2d.sample(p / 96 + 2.9) * 0.7 + (0.55 - dry) * 1.2;
  const strewn = forest * 1.8 + perlin2d.sample(p / 13 + 4.4) * 0.4 * kept(13, spacing) - 0.25;
  if (soft) {
    color = std.mix(color, MOSS, std.saturate(mossy * 1.5) * 0.65);
    if (kind !== Kind.stone) color = std.mix(color, LITTER, std.saturate(strewn) * 0.7);
  }
  return color * (1 + 0.09 * perlin2d.sample(p / 37 + 5.5) * kept(37, spacing) + 0.07 * perlin2d.sample(p / 170 + 8.8));
};

/**
 * The column of a level's cell, `spacing` columns wide from `cell`, packed: its height, surface
 * kind, dryness and tree; and its look's colour. Up to a spacing of 4 a cell holds the tree whose
 * trunk stands in it; a wider cell rises to the crowns as often as crowns cover the ground under
 * it, and takes their colour.
 */
export const columnAt = tgpu.fn([d.vec2i, d.i32], Cell)((cell, spacing) => {
  'use gpu';
  const centre = d.vec2f(cell) + d.f32(spacing) * 0.5;
  const ground = groundAt(centre, d.f32(spacing));
  const grove = groveOf(std.bitShiftRight(cell + std.intdiv(spacing, 2), 3));
  let height = d.u32(ground.height);
  let kind = ground.kind;
  let tree = d.u32(0);
  const offset = d.vec2u(grove.trunk - cell);
  if (spacing >= GROVE) {
    if (kind === Kind.grass && grove.roll < ground.forest * CROWN) {
      height += grove.tall + 1;
      kind = grove.leaf;
    }
  } else if (std.all(std.lt(offset, d.vec2u(d.u32(spacing))))) {
    const under = groundAt(d.vec2f(grove.trunk) + 0.5, 1);
    if (under.kind === Kind.grass && grove.roll < under.forest) {
      const rise = d.u32(std.clamp(d.i32(under.height) - d.i32(height), -8, 7)) & 0xf;
      tree = (grove.tall - 3) | ((grove.leaf - Kind.leaf) << 3) | (offset.x << 6) | (offset.y << 8) | (rise << 10);
    }
  }
  const canopy = std.select(ground.forest * CROWN, d.f32(1), kind !== ground.kind);
  const color = groundColorOf(kind, ground.dry, ground.forest, centre, d.f32(spacing));
  return Cell({
    column: height | (kind << KIND_SHIFT) | (d.u32(ground.dry * 31) << DRY_SHIFT) | (tree << TREE_SHIFT),
    look: std.pack4x8unorm(d.vec4f(std.sqrt(std.saturate(color)), canopy)),
  });
});

/**
 * The look of a cell from its column and its neighbours' heights, by x then z, at `spacing`: its
 * colour from `first` with gravel strewn under the cliffs over it, its slope, how open it lies and
 * how much rock face it bares.
 */
export const lookOf = (first: number, kind: number, top: number, around: d.v4i, spacing: number) => {
  'use gpu';
  const colored = std.unpack4x8unorm(first);
  let color = colored.xyz * colored.xyz;
  const heights = d.vec4f(around - top) / spacing;
  const over = std.max(std.max(heights.x, heights.y), std.max(heights.z, heights.w));
  const under = -std.min(std.min(heights.x, heights.y), std.min(heights.z, heights.w));
  if (kind === Kind.grass || kind === Kind.sand || kind === Kind.soil) {
    color = std.mix(color, GRAVEL, std.smoothstep(1.5, 4, over) * 0.6);
  }
  const normal = std.normalize(d.vec3f(heights.x - heights.y, 2, heights.z - heights.w));
  const hollow = std.saturate((heights.x + heights.y + heights.z + heights.w) * 0.25 / 3);
  return Look({
    color,
    canopy: colored.w,
    normal,
    open: (1 - 0.45 * hollow) * (1 - 0.35 * colored.w),
    rock: std.saturate(std.max(over, under) / 3 - 0.2),
  });
};

/** The height of a packed column's top surface. */
export const heightOf = tgpu.fn([d.u32], d.i32)((column) => {
  'use gpu';
  return d.i32(column & HEIGHT_MASK);
});

/** The kind of a packed column's top cell. */
export const kindOf = tgpu.fn([d.u32], d.u32)((column) => {
  'use gpu';
  return (column >>> KIND_SHIFT) & 0xf;
});

/** Whether a kind is leaves, which let some of the sky through. */
export const leafy = (kind: number) => {
  'use gpu';
  return kind === Kind.leaf || (kind >= Kind.fir && kind <= Kind.rust);
};

/** How dry a packed column's grass is, from 0 to 1. */
export const dryOf = tgpu.fn([d.u32], d.f32)((column) => {
  'use gpu';
  return d.f32((column >>> DRY_SHIFT) & 0x1f) / 31;
});

/**
 * The kind of the cell `offset` cells from the foot of a tree: bark, leaf or air. Firs carry tiers
 * that narrow to a tip, broadleaves a crown bulging out in a cross, and birches a pale trunk under
 * a tall crown. The crowns are the boxes `faces` draws a far tree with, so a tree keeps its shape
 * when the volume takes it over from a ring.
 */
export const treeAt = tgpu.fn([d.vec3i, Tree], d.u32)((offset, tree) => {
  'use gpu';
  const x = std.abs(offset.x);
  const z = std.abs(offset.z);
  const y = offset.y;
  const tall = tree.tall;
  const reach = std.max(x, z);
  if (tree.leaf === Kind.fir) {
    if (reach === 0 && y >= 0 && y < tall) return d.u32(Kind.wood);
    const tiers = (y >= 2 && y <= 3 && reach <= 2) || (y >= 4 && y <= tall && reach <= 1) || (y === tall + 1 && reach === 0);
    return std.select(d.u32(0), tree.leaf, tiers);
  }
  const birch = tree.leaf === Kind.birch;
  if (reach === 0 && y >= 0 && y < tall - 2) return std.select(d.u32(Kind.wood), d.u32(Kind.bark), birch);
  let crown = y >= tall - 2 && y <= tall + 1 && reach <= 1;
  if (!birch) {
    const bulge = y === tall - 1 && ((x <= 3 && z <= 1) || (x <= 1 && z <= 3));
    crown = (y >= tall - 2 && y <= tall && reach <= 2) || bulge || (y === tall + 1 && reach <= 1);
  }
  return std.select(d.u32(0), tree.leaf, crown);
});

/** The tree of a packed column. */
export const treeOf = tgpu.fn([d.u32], Tree)((column) => {
  'use gpu';
  const bits = column >>> TREE_SHIFT;
  const tall = d.i32(bits & 0x7);
  return Tree({
    tall: std.select(d.i32(0), tall + 3, tall > 0),
    leaf: ((bits >>> 3) & 0x7) + Kind.leaf,
    offset: d.vec2i(d.i32((bits >>> 6) & 0x3), d.i32((bits >>> 8) & 0x3)),
    rise: d.i32(column) >> 28,
  });
});
