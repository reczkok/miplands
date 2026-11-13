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
];

/** Where the world's one seed places the origin in the noise. */
const SEED = d.vec2f(1830, -2440);

const Ground = d.struct({ height: d.f32, kind: d.u32, dry: d.f32, forest: d.f32 });
const Grove = d.struct({ trunk: d.vec2i, roll: d.f32, tall: d.u32, leaf: d.u32 });
/** A column's tree: `tall` trunk cells, 0 for none, standing `offset` columns into its cell. */
export const Tree = d.struct({ tall: d.i32, leaf: d.u32, offset: d.vec2i });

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
    const cell = volcanoCell + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1);
    randf.seed3(d.vec3f(cell, 11.3));
    const centre = (cell + 0.25 + d.vec2f(randf.sample(), randf.sample()) * 0.5) * VOLCANO_CELL;
    const active = randf.sample() < 0.28;
    const radius = 240 + 110 * randf.sample();
    const tall = 170 + 70 * randf.sample();
    const off = std.distance(p, centre) / radius;
    if (active && off < 1) {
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
 * Packs the column of a level's cell, `spacing` columns wide from `cell`: its height, surface
 * kind, dryness and tree. Up to a spacing of 4 a cell holds the tree whose trunk stands in it; a
 * wider cell under trees rises to their crowns and takes their colour.
 */
export const columnAt = tgpu.fn([d.vec2i, d.i32], d.u32)((cell, spacing) => {
  'use gpu';
  const ground = groundAt(d.vec2f(cell) + d.f32(spacing) * 0.5, d.f32(spacing));
  const grove = groveOf(std.bitShiftRight(cell + std.intdiv(spacing, 2), 3));
  let height = d.u32(ground.height);
  let kind = ground.kind;
  let tree = d.u32(0);
  const offset = d.vec2u(grove.trunk - cell);
  if (spacing >= GROVE) {
    if (kind === Kind.grass && grove.roll < ground.forest) {
      height += grove.tall + 1;
      kind = grove.leaf;
    }
  } else if (std.all(std.lt(offset, d.vec2u(d.u32(spacing))))) {
    const under = groundAt(d.vec2f(grove.trunk) + 0.5, 1);
    if (under.kind === Kind.grass && grove.roll < under.forest) {
      tree = (grove.tall - 3) | ((grove.leaf - Kind.leaf) << 3) | (offset.x << 6) | (offset.y << 8);
    }
  }
  return height | (kind << KIND_SHIFT) | (d.u32(ground.dry * 31) << DRY_SHIFT) | (tree << TREE_SHIFT);
});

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
  });
});
