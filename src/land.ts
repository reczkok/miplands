import { pigment } from './leaftile.ts';
import { randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { CEILING, DRAFT, DRY_MASK, DRY_SHIFT, HEIGHT_MASK, Kind, KIND_MASK, KIND_SHIFT, GROVE_LEAVES, leafKindOf, leafPlaceOf, leafy, SEA, TREE_SHIFT, turfy } from './cells.ts';
import * as perlin from './perlin.ts';

/** One tree may stand in each square of this many columns, its crown inside the square. */
export const GROVE = 8;
/** The thick lawn grows on turf this many cells around the eye. */
export const LAWN = 14;

/** How thick the grass of a cell grows, around 0.15 to 1.35: a slow noise of clumps. */
export const clumpOf = (cell: d.v2f) => {
  'use gpu';
  return perlin.sample(cell * 0.13) * 0.6 + 0.75;
};

/** Linear colour and roughness by `Kind`. */
const MATERIALS = [
  [d.vec3f(), 1],
  [d.vec3f(0.2, 0.115, 0.065), 0.9],
  [d.vec3f(0.22, 0.2, 0.175), 0.55],
  [d.vec3f(0.46, 0.37, 0.23), 0.8],
  [d.vec3f(0.06, 0.135, 0.03), 0.9],
  [d.vec3f(1, 0.55, 0.2), 0.6],
  [d.vec3f(0.07, 0.045, 0.03), 0.75],
  [d.vec3f(0.035, 0.115, 0.025), 0.7],
  [d.vec3f(0.7, 0.72, 0.8), 0.4],
  [d.vec3f(0.025, 0.095, 0.04), 0.75],
  [d.vec3f(0.11, 0.19, 0.035), 0.7],
  [d.vec3f(0.3, 0.095, 0.025), 0.7],
  [d.vec3f(0.52, 0.5, 0.45), 0.7],
  // Ash is matte, so burnt land reads dark under a bright sky
  [d.vec3f(0.06, 0.055, 0.06), 0.95],
  [d.vec3f(0.34, 0.115, 0.05), 0.7],
  [d.vec3f(0.012, 0.016, 0.02), 0.12],
  [d.vec3f(0.028, 0.024, 0.022), 0.9],
  [d.vec3f(0.11, 0.085, 0.06), 0.8],
  [d.vec3f(0.14, 0.13, 0.11), 0.75],
  [d.vec3f(0.2, 0.145, 0.085), 0.75],
  [d.vec3f(0.15, 0.25, 0.05), 0.7],
  [d.vec3f(0.069), 0.9],
  // A wood's litter, moss, coarse dirt and gravel
  [d.vec3f(0.042, 0.025, 0.008), 0.95],
  [d.vec3f(0.045, 0.085, 0.022), 0.95],
  [d.vec3f(0.15, 0.1, 0.062), 0.9],
  [d.vec3f(0.2, 0.19, 0.17), 0.8],
  // A spring's wet pale stone and a drain's dark iron
  [d.vec3f(0.38, 0.44, 0.47), 0.2],
  [d.vec3f(0.09, 0.09, 0.1), 0.45],
] as const;

export const COLORS = MATERIALS.map(([color]) => color);
const PALETTE = tgpu.const(d.arrayOf(d.vec3f, COLORS.length), COLORS);
const ROUGHNESS = tgpu.const(d.arrayOf(d.f32, MATERIALS.length), MATERIALS.map(([, roughness]) => roughness));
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
/** The muted olive of the meadows high on the ranges and of the lowland's drier turf. */
const MEADOW = d.vec3f(0.15, 0.15, 0.065);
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
  const scree = std.select(d.f32(0), rock, sandy || kind === Kind.soil || turfy(kind));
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
  return std.mix(stone, ground, 0.48) * 0.75;
};
/**
 * Blades vary between these, and towards the turf's colour where the land is dry: deep and not
 * too yellow, so a lawn lit through reads green, not lime.
 */
const FERN = pigment('fern');
const LEAF = pigment('leaf');
/** The colour of a blade over turf of colour `bare`: `shade` picks between lush and young. */
export const bladeOf = (bare: d.v3f, dry: number, shade: number) => {
  'use gpu';
  // Blades take much of the turf's patch, so its tones read through them
  return std.mix(std.mix(FERN, LEAF, shade), bare, 0.30 + dry * 0.45);
};
/** Flowers' petals: cream, honey and dusty rose. */
const PETALS = tgpu.const(d.arrayOf(d.vec3f, 3), [pigment('salt'), pigment('seed'), pigment('rose')]);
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
  // A colony keeps to whole cells and thickens in steps
  const at = std.floor(xz) + 0.5;
  const colony = std.floor(std.saturate((perlin.sample(at * 0.045 + 11.3) - 0.2) * 3) * 3 + 0.5) / 3;
  const hue = perlin.sample(at * 0.02 + 3.7);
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
const CROWN = 0.6;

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
export const packLookColor = (color: d.v3f, canopy: number) => {
  'use gpu';
  return std.pack4x8unorm(d.vec4f(std.sqrt(std.saturate(color)), canopy));
};

/** A look's two words: its colour, in square roots, and canopy; then its slope, openness and rock. */
export const packLook = (look: d.Infer<typeof Look>) => {
  'use gpu';
  return d.vec2u(
    packLookColor(look.color, look.canopy),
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
export const SEED = d.vec2f(1830, -2440);

/** A point's land: its height, surface kind, dryness and woods, and the depth of a pond over it. */
const Ground = d.struct({ height: d.f32, kind: d.u32, dry: d.f32, forest: d.f32, pond: d.f32, lakes: d.f32, warm: d.f32, floor: d.vec2f });
/**
 * A map cell: its packed column, the first word of its look, and the top of the still water the
 * land holds over it, as `stillOf` reads it: the sea's, a pond's, or 0 for none.
 */
export const Cell = d.struct({ column: d.u32, look: d.u32, still: d.u32 });
const Grove = d.struct({ trunk: d.vec2i, roll: d.f32, tall: d.u32, leaf: d.u32, pick: d.f32, age: d.f32, grain: d.f32 });
/**
 * A column's tree: `tall` trunk cells, 0 for none, standing `offset` columns into its cell and
 * `rise` cells over its top, on the ground of its trunk's own column, so every level draws a
 * grove's tree as the same tree.
 */
const Tree = d.struct({ tall: d.i32, leaf: d.u32, offset: d.vec2i, rise: d.i32 });

/** How much of an octave `wavelength` columns long survives sampling every `spacing` columns. */
export const kept = (wavelength: number, spacing: number) => {
  'use gpu';
  return std.saturate(wavelength / (2 * spacing) - 0.5);
};

/**
 * How much of a cell `spacing` wide round `p` lies under a wood's litter, in x,
 * and of that under moss, in y: 0 or 1 at a column, and the shares a coarser cell covers, so each
 * level's colour holds the mean of the finer ones. Litter covers the ground where woods stand thick,
 * in patches tens of cells across broken a few cells at a time, and moss takes the damp of it.
 */
const FLOOR_FIELD = { broad: 41, fine: 9, damp: 27 };
const floorOf = (p: d.v2f, forest: number, dry: number, spacing: number) => {
  'use gpu';
  const keepBroad = kept(FLOOR_FIELD.broad, spacing);
  const keepFine = kept(FLOOR_FIELD.fine, spacing);
  const keepDamp = kept(FLOOR_FIELD.damp, spacing);
  const broad = perlin.sample(p / FLOOR_FIELD.broad + 13.1) * keepBroad;
  const fine = perlin.sample(p / FLOOR_FIELD.fine + 5.7) * keepFine;
  const litter = forest * 1.8 - 0.56 + 0.32 * broad + 0.2 * fine;
  const damp = perlin.sample(p / FLOOR_FIELD.damp + 31.7) * keepDamp * 0.9 + 0.25 * fine + (0.3 - dry) * 0.8 + forest * 0.2 - 0.58;
  // What sampling loses of the patches widens the edge, so a coarse cell takes the share under it
  const softLitter = 0.32 * (1 - keepBroad) + 0.2 * (1 - keepFine) + 1e-3;
  const softDamp = 0.9 * (1 - keepDamp) + 0.25 * (1 - keepFine) + 1e-3;
  return d.vec2f(std.smoothstep(-softLitter, softLitter, litter), std.smoothstep(-softDamp, softDamp, damp));
};

/** The side of a volcano's cell, and of a mesa's or an island ring's: each holds one at most. */
/**
 * Canyon country: how high its tableland stands over the sea, the height of each of its tiers,
 * how many steps a canyon's walls climb in, and how far out per cell of depth they reach.
 */
const CANYONS = { table: 210, tier: 30, steps: 4, spread: 0.3 };
/**
 * Red rock bares where the dry country's shelves or the canyon tableland stand at least this many
 * cells over the land they rose from, give or take `feather` cells with the patches.
 */
const CLAY = { stands: 12, feather: 4 };
/**
 * Old lava fills the low ground round a cinder cone up to this many cells over the lowland's floor
 * at its foot, shallower out to `reach` of its radii, give or take `feather` cells with the patches
 * and `broken` with a finer field, whose highs over `pockets` keep their turf; trees take it at
 * `wooded` of their share on grass.
 */
const BASALT = { level: 40, reach: 6, feather: 3, broken: 8, pockets: 0.2, wooded: 0.2 };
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
  // Most stand together in volcanic fields, a few alone
  const active = randf.sample() < std.mix(0.06, 0.85, countryOf(warped(centre)).w);
  const radius = 300 + 160 * randf.sample();
  const tall = 220 + 130 * randf.sample();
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

/**
 * The side of a raised pond's cell, which holds one at most, the share of cells that hold one in
 * a lake district, the districts' noise scale, and the radii a pond's bank reaches past its shore.
 */
const TARN_CELL = 512;
const TARNS = 0.85;
const DISTRICTS = 4200;
const BANK = 1.6;
/**
 * A pond stands only where the broad land a radius from its centre, at `SHORE` points around it
 * in the warped field, lies at most this many cells under its surface, so no bank stands as a dam
 * over land falling away.
 */
const FALLS = 10;
const SHORE = 4;

/** A point of the noise warped as every large field bends. */
const warped = (p: d.v2f) => {
  'use gpu';
  return p + d.vec2f(perlin.sample(p / 900 + 3.7), perlin.sample(p / 900 + 41.9)) * 90;
};

/**
 * The lowland at a warped point in a `country`: basins that fill into lakes, swells between them
 * and hill country inland, as its
 * height, how far inland it lies, and how far inland its country lies at the scale of the ranges,
 * which rise from the land and sink towards the great lakes and the inland sea, never from one
 * shore to the next, and leave the volcanic fields open.
 */
const lowlandOf = (q: d.v2f, country: d.v4f) => {
  'use gpu';
  const broad = perlin.sample(q / 2600);
  const sea = plateauAndSeaOf(q).y;
  // Canyon country holds no lakes, forest and volcanic fields few; a lake district holds more
  const basin = perlin.sample(q / 560 + 37.1) + broad * 0.6 - sea * 0.9 + country.x * 0.7 + country.y * 0.45 + country.w * 0.3 - country.z * 0.12;
  const inland = std.smoothstep(-0.36, -0.14, basin);
  const upland = std.smoothstep(-0.2, 0.3, basin);
  const swell = perlin.sample(q / 150 + 5.3) * 0.5 + 0.5;
  // Away from the water, hill country a kilometre or two across, escarpments where a bed of rock
  // breaks off, and broad river valleys that carry the hills down to the lakes
  const rolling = std.saturate(perlin.sample(q / 1600 + 12.7) + 0.5 * perlin.sample(q / 700 + 44.1) + 0.3) * HILLS.tall;
  const scarp = std.smoothstep(-0.01, 0.02, perlin.sample(q / 2600 + 71.9)) * HILLS.scarp;
  const river = carved(std.abs(perlin.sample(q / 2200 + 29.3)), d.f32(HILLS.river[0]), d.f32(HILLS.river[1]));
  const hilly = upland * inland * (1 - sea) * (1 - 0.6 * country.z) * (1 - country.x);
  const hills = (rolling + scarp) * (1 - 0.9 * river) * hilly;
  return d.vec3f(SEA - 10 + inland * (12 + swell * swell * (6 + upland * 16)) + hills, inland, std.smoothstep(-0.5, 0.05, broad) * (1 - sea) * (1 - 0.85 * country.w));
};

/**
 * The countries of the lowland, each some kilometres across, from a wet and a warm field: red
 * canyon country where it is dry and warm, deep forest where it is wet and cool, a lake district
 * where it is wet and warm, and apart from those a volcanic field, a high plateau on cliffs and an
 * inland sea, each where its own field rises. Returns the canyon country, forest, lake district
 * and volcanic field, from 0 to 1.
 */
const COUNTRIES = 9000;
const countryOf = (q: d.v2f) => {
  'use gpu';
  const wet = perlin.sample(q / COUNTRIES + 5.7);
  const warm = perlin.sample(q / COUNTRIES + 61.2);
  const canyons = std.smoothstep(0.06, 0.16, warm) * std.smoothstep(0.04, -0.06, wet);
  const forest = std.smoothstep(0.06, 0.16, wet) * std.smoothstep(0.08, -0.02, warm);
  const lakes = std.smoothstep(0.02, 0.12, wet) * std.smoothstep(0.0, 0.1, warm);
  const fire = std.smoothstep(0.24, 0.31, perlin.sample(q / 7000 + 33.3));
  return d.vec4f(canyons, forest, lakes, fire);
};
/** How far a warped point lies on the high plateau, and in the inland sea. */
const plateauAndSeaOf = (q: d.v2f) => {
  'use gpu';
  return d.vec2f(std.smoothstep(0.27, 0.31, perlin.sample(q / 6000 + 47.1)), std.smoothstep(-0.27, -0.37, perlin.sample(q / 11000 + 91.7)));
};

/**
 * Hill country in the lowland: how high its hills roll, how high an escarpment stands, and the
 * floor and wall of its river valleys in their field's value.
 */
const HILLS = { tall: 90, scarp: 40, river: [0.015, 0.12] as const };

/**
 * Mountain ranges: belts whose spine's noise runs this many cells along and across, how high
 * their massif stands at a saddle and on a crest, how high their ridged peaks rise over it, and
 * the foothills' swell where a belt rises from the lowland. The belts shift so one rises across
 * the lake from the start.
 */
const RANGES = { shift: d.vec2f(0, 11900), along: 16000, across: 4200, saddle: 420, crest: 1000, peaks: 540, hills: 90, top: 1400 };
/**
 * A range's character changes by region over this many cells: jagged spires and big walls, broad
 * glaciated domes, or tables on sheer walls.
 */
const CHARACTER = 7000;
/**
 * Gullies and spurs: the longest wavelength the land erodes in, each next half as long, how many,
 * the relief of each as a share of its wavelength, so a range is rough at every scale, how much
 * an octave gives way to the slope it lands on, and the finest two on walls, the share of its slope that steers the next, and
 * how strongly the far land shades them on soft ground.
 */
export const GULLIES = { longest: 700, octaves: 4, relief: 0.3, damped: 0.4, walls: 1.5, branch: 0.15, soft: 0.3 };
/** The cells across which the fall line is measured. */
const FALL = 320;
/**
 * U-shaped valleys along the zero lines of two fields: how far from its line, in the field's
 * own value, a main valley's flat floor reaches and its walls rise into the land; a tributary's;
 * a main valley's floor over the lowland at the belt's edge and at its heart, and how much higher
 * a tributary's lies, so it hangs over a main valley where it meets one. Measured in the field's
 * value rather than in cells, a valley widens where its field flattens out instead of leaving
 * land standing where a distance from the gradient would run off to infinity.
 */
const VALLEYS = { main: [0.04, 0.45] as const, tributary: [0.03, 0.33] as const, low: 30, deep: 260, hangs: 140 };
/**
 * On the ranges, woods thin out to this treeline, over meadows that give way to bare rock and
 * scree from this high; under the treeline, roots hold slopes `clings` steeper again.
 */
export const ALPINE = { treeline: SEA + 620, bare: SEA + 880, clings: 0.6 };
/** A drop to a neighbour steeper than this, in cells per cell, bares the land to rock over the treeline. */
export const STEEP = 2.2;

/** The slope, in cells per cell, that bares the land to rock `height` cells high. */
export const bareSlopeAt = (height: number) => {
  'use gpu';
  return STEEP * (1 + ALPINE.clings * (1 - std.smoothstep(ALPINE.treeline - 200, ALPINE.treeline, height)));
};
/**
 * Snow lies over this height, raised by up to `aspect` on slopes that face the noon sun and
 * lowered as much on those that face away, ragged by `ragged`, and slides off slopes steeper than
 * `holds` of `STEEP`; under the bare heights' line, a slope steeper than `scree` of it lies in
 * loose rock.
 */
export const SNOW = { line: SEA + 840, aspect: 120, ragged: 50, holds: 0.7, scree: 0.45 };

/** The snow line at `xz` on a slope facing the noon sun by `sunward`, from -1 away to 1 towards. */
export const snowLineAt = (xz: d.v2f, sunward: number) => {
  'use gpu';
  return SNOW.line + SNOW.aspect * sunward + SNOW.ragged * perlin.sample(xz / 170 + 4.7);
};

/**
 * Rock lies in strata of this mean thickness in cells, unevenly thick, tilted across the land by
 * up to `tilt` cells and broken by faults that shift them by up to `faults` of a band.
 */
export const STRATA = { band: 30, uneven: 0.4, tilt: 40, faults: 0.5 };

/** How far up through the strata a point of rock lies, in bands: the whole part its stratum, the fraction how far up through it. */
export const stratumOf = (height: number, xz: d.v2f) => {
  'use gpu';
  const p = xz + SEED;
  const t = (height + perlin.sample(p / 900 + 5.5) * STRATA.tilt) / STRATA.band + perlin.sample(p / 260 + 3.3) * STRATA.faults;
  return t + STRATA.uneven * perlin.sample(d.vec2f(t * 0.37, 5.1));
};

/** A point of the noise turned to a mountain belt's axis. */
const turned = (q: d.v2f) => {
  'use gpu';
  return d.vec2f(q.x * 0.8139 - q.y * 0.581, q.x * 0.581 + q.y * 0.8139);
};

/**
 * A range at a warped point: how far into its heart the
 * point lies, from 0 off any to 1, how far into its foothills, the height it rises over the
 * lowland, and how far onto a valley's floor it lies.
 */
const Range = d.struct({ core: d.f32, foot: d.f32, rise: d.f32, floor: d.f32 });

/** How much of a U-shaped valley's depth a point takes, `apart` from its line: all on its floor, then less up walls that steepen off the floor and ease into the shoulder above. */
const carved = (apart: number, floor: number, wall: number) => {
  'use gpu';
  return 1 - std.smoothstep(floor, wall, apart);
};

/** Steps of `rise` cells with short slopes between them, as rock that weathers in strata. */
const strata = (height: number, rise: number) => {
  'use gpu';
  const tread = height / rise;
  return (std.floor(tread) + std.smoothstep(0.42, 0.58, std.fract(tread))) * rise;
};

/** How far a point lies in each character's country, from 0 to 1: spires, domes and tables. */
const characterOf = (q: d.v2f) => {
  'use gpu';
  const temper = perlin.sample(q / CHARACTER + 31.7);
  const tables = std.smoothstep(0.1, 0.2, perlin.sample(q / CHARACTER + 71.1));
  const spires = std.smoothstep(0.06, 0.18, temper) * (1 - tables);
  const domes = (1 - std.smoothstep(-0.18, -0.06, temper)) * (1 - tables);
  return d.vec3f(spires, domes, tables);
};

/**
 * A range's shape over the lowland before it erodes: a broad massif that sags into saddles, ridged
 * spines up to pyramidal peaks, a profile that hollows its flanks into wide valleys under sharp
 * summits, tables in their country, and the U-shaped valleys carved through it all.
 */
const shapeOf = (q: d.v2f, country: number, character: d.v3f, spacing: number) => {
  'use gpu';
  const r = turned(q);
  // Belts meander and break off, so ranges end in foothills rather than running on as stripes
  const bent = r + d.vec2f(0, perlin.sample(q / 7000 + 2.2) * RANGES.across * 0.7);
  const across = std.abs(perlin.sample(bent / d.vec2f(RANGES.along, RANGES.across) + 11.7));
  const runs = std.smoothstep(0, 0.25, perlin.sample(q / 7000 + 61.3) + country * 0.15) * (0.35 + 0.65 * country);
  const core = (1 - std.smoothstep(0.03, 0.45, across)) * runs;
  const foot = (1 - std.smoothstep(0.03, 0.7, across)) * runs;
  const crest = std.smoothstep(-0.35, 0.35, perlin.sample(r / d.vec2f(5200, 2600) + 5.1));
  const massif = std.pow(core, 1.4) * std.mix(RANGES.saddle, RANGES.crest, crest);
  // Ridged spines, the first stretched along the axis, each finer octave sharpest where the one
  // before it crests, so arêtes run up to pyramidal peaks
  let ridge = d.f32(0);
  let weight = d.f32(1);
  let amplitude = d.f32(0.5);
  let scale = d.vec2f(3200, 1400);
  let point = std.copy(r);
  for (let octave = 0; octave < 3; octave++) {
    const line = 1 - std.abs(perlin.sample(point / scale + d.f32(octave) * 17.3 + 43.2));
    const sharp = line * line * weight;
    ridge += sharp * amplitude * kept(scale.y, spacing);
    weight = std.saturate(sharp * 1.6);
    amplitude *= 0.5;
    scale = d.vec2f(scale.y * 1.1, scale.y * 0.5);
    point = std.copy(q);
  }
  const hills = foot * (1 - core) * (perlin.sample(q / 700 + 3.9) * 0.5 + 0.5) * RANGES.hills;
  const peaks = RANGES.peaks * (1 + 0.5 * character.x - 0.7 * character.y);
  let rise = massif + core * core * ridge * peaks + hills + foot * 30;
  // Concave under spires, so summits sharpen and valleys open wide; convex under domes
  const profile = 1.35 + 0.35 * character.x - 0.6 * character.y;
  rise = RANGES.top * std.pow(std.max(rise, 1e-3) / RANGES.top, profile);
  // Tables: in their country the heart of a range stands in flat tops on sheer walls, in tiers
  const block = std.smoothstep(0.04, 0.1, perlin.sample(q / 1300 + 77.7) + core - 0.8);
  const table = strata(core * (560 + 240 * perlin.sample(q / 4000 + 9.1)), d.f32(70));
  rise = std.mix(rise, std.mix(rise * 0.45, std.max(rise * 0.45, table), block), character.z);
  // Valleys: tributaries first, then the main ones, deeper, so a tributary's floor ends high on a
  // main valley's wall
  const main = std.abs(perlin.sample(q / d.vec2f(2800, 2000) + 37.9));
  const tributary = std.abs(perlin.sample(q / d.vec2f(1100, 800) + 52.3));
  const low = std.mix(VALLEYS.low, VALLEYS.deep, core);
  const mainFloor = d.f32(VALLEYS.main[0]);
  const tributaryFloor = d.f32(VALLEYS.tributary[0]);
  rise = std.mix(rise, std.min(rise, low + VALLEYS.hangs * (0.4 + core)), carved(tributary, tributaryFloor, d.f32(VALLEYS.tributary[1])) * core);
  rise = std.mix(rise, std.min(rise, low), carved(main, mainFloor, d.f32(VALLEYS.main[1])) * foot);
  const floor = std.max(carved(main, mainFloor, mainFloor * 1.5) * foot, carved(tributary, tributaryFloor, tributaryFloor * 1.5) * core);
  return Range({ core, foot, rise, floor });
};

/**
 * Gullies and spurs a wavelength apart, running down the fall line: kernels on a grid of the
 * wavelength, each a wave across the slope measured from its own jittered centre, so its phase
 * never reaches further than a kernel, blended by distance. Returns the height, from -1 to 1, and
 * its gradient per cell.
 */
export const gulliesAt = (q: d.v2f, wavelength: number, across: d.v2f) => {
  'use gpu';
  const p = q / wavelength;
  const home = std.floor(p);
  let sum = d.vec3f();
  let weights = d.f32(0);
  for (let n = 0; n < 9; n++) {
    const cell = home + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1);
    randf.seed3(d.vec3f(cell, wavelength));
    const to = p - cell - d.vec2f(randf.sample(), randf.sample());
    const weight = std.exp(-3 * std.dot(to, to));
    const phase = std.dot(to, across) * 2 * Math.PI;
    sum += d.vec3f(std.cos(phase), across * (-std.sin(phase) * ((2 * Math.PI) / wavelength))) * weight;
    weights += weight;
  }
  return sum / weights;
};

/**
 * A range at a warped point over a lowland `low` high, as `lowlandOf` gives it: how far into its
 * heart and foothills the point lies, the height it rises over the lowland, and how far onto a
 * valley's floor. Its flanks erode into gullies and spurs at every scale down the fall line,
 * branching as each finer octave follows the slopes the ones before it left; bare and steep rock
 * breaks in cliff bands. Octaves finer than `spacing` fade,
 * while the fall line is the same at every spacing, so every level agrees on the gullies.
 */
const rangeOf = (at: d.v2f, low: d.v3f, spacing: number) => {
  'use gpu';
  const q = at + RANGES.shift;
  const character = characterOf(q);
  // The range at the point, then its rise at the finest spacing there and a fall's step east and
  // north, from one call: phone compilers inline each call of the shape, so four calls compiled
  // four copies of it into every shader that generates land
  let range = Range();
  let base = d.f32(0);
  let east = d.f32(0);
  let north = d.f32(0);
  for (let n = 0; n < 4; n++) {
    if (n === 1 && spacing === 1) {
      base = range.rise;
      continue;
    }
    const at = std.select(q + d.vec2f(std.select(d.f32(0), d.f32(FALL), n === 2), std.select(d.f32(0), d.f32(FALL), n === 3)), q, n < 2);
    const shaped = shapeOf(at, low.z, character, std.select(d.f32(1), spacing, n === 0));
    if (n === 0) {
      range = Range(shaped);
      if (range.foot < 1e-3) break;
    } else if (n === 1) base = shaped.rise;
    else if (n === 2) east = shaped.rise;
    else north = shaped.rise;
  }
  if (range.foot < 1e-3) return range;
  let slope = d.vec2f(east - base, north - base) / FALL;
  // Gullies cut slopes, not flats: valley floors, table tops and the lowland stay calm
  const reach =
    std.smoothstep(0.02, 0.25, range.foot) * (1 - range.floor) * std.smoothstep(0.03, 0.3, std.length(slope)) *
    (1 + 0.35 * character.x - 0.6 * character.y);
  let rugged = d.f32(0);
  let wavelength = d.f32(GULLIES.longest);
  let flow = std.copy(slope);
  for (let octave = 0; octave < GULLIES.octaves; octave++) {
    // Each finer octave runs down the fall line the ones before it left, but only a share of
    // theirs steers it, and it fades where the flow stalls, so it never spins round a peak or a pit
    const fall = flow / std.max(std.length(flow), 1e-4);
    const gully = gulliesAt(q, wavelength, d.vec2f(-fall.y, fall.x));
    // Each octave weighs less where the land is already steep, so slopes never stack into walls;
    // the finest weigh much less, so steep walls stay solid and spurs end in broad horns
    const damped = std.select(d.f32(GULLIES.damped), d.f32(GULLIES.walls), octave >= 2);
    const relief = (wavelength * GULLIES.relief * reach * std.smoothstep(0.1, 0.5, std.length(flow))) / (1 + damped * std.dot(slope, slope));
    rugged += gully.x * relief * kept(wavelength, spacing);
    slope += gully.yz * relief;
    flow += gully.yz * relief * GULLIES.branch;
    wavelength *= 0.5;
  }
  let rise = range.rise + rugged;
  // Cliff bands: where the rock is bare or steep, each stratum stands as a cliff over its top
  // fifth on a ledge below it
  const height = low.x + rise;
  const bare = std.smoothstep(ALPINE.treeline - 60, ALPINE.treeline + 80, height);
  const steep = std.length(slope);
  const banded = std.max(bare * std.smoothstep(0.3, 0.9, steep) * 0.6, std.smoothstep(0.8, 1.6, steep)) * std.smoothstep(0.05, 0.3, range.foot) * kept(STRATA.band * 2, spacing);
  const tread = stratumOf(height, q);
  const stepped = std.floor(tread) + std.smoothstep(0.78, 0.96, std.fract(tread));
  rise += (stepped - tread) * STRATA.band * banded;
  return Range({ core: range.core, foot: range.foot, rise, floor: range.floor });
};

/**
 * How dry a warped point's country is, and how far it lies on a plateau, given how far into a
 * range's foothills it lies and its `country`: dry all over canyon country, in patches elsewhere
 * but forest and lake districts, and red rock country stays off the ranges.
 */
const aridOf = (q: d.v2f, inland: number, foot: number, country: d.v4f) => {
  'use gpu';
  const patch = std.smoothstep(-0.02, 0.28, perlin.sample(q / 1300 + 73.4));
  const dry = std.max(patch * 0.3 * (1 - country.y - country.z), country.x * (0.7 + 0.3 * patch)) * inland * (1 - foot * 0.6);
  const lift = std.smoothstep(0.16, 0.22, perlin.sample(q / 700 + 8.9) + dry * 0.25);
  return d.vec2f(dry, dry * lift * (1 - foot));
};

/**
 * The raised pond of the cell `TARN_CELL` wide over `p`, where `p` lies within its bank and it
 * stands: its centre, radius and surface, the surface 0 where none does. Ponds lie above the sea
 * in the lowland, off the mountains and plateaus, or high on a range's valley floor, away from
 * volcanoes, at the land's height at their centre, and stand where the broad land about their
 * shore lies at most `FALLS` under their surface all around. The land at the centre and round the
 * shore comes from one call of the range: phone compilers inline each call of it.
 */
const tarnAt = (p: d.v2f) => {
  'use gpu';
  const cell = std.floor(p / TARN_CELL);
  randf.seed3(d.vec3f(cell, 91.3));
  const centre = (cell + 0.3 + d.vec2f(randf.sample(), randf.sample()) * 0.4) * TARN_CELL;
  // Most ponds are small and a few wide, and they gather in districts with little water between
  const size = randf.sample();
  const radius = 10 + 80 * size * size * size;
  const q = warped(centre);
  const country = countryOf(q);
  const district = std.max(std.smoothstep(0, 0.3, perlin.sample(centre / DISTRICTS + 8.1)) * 0.3 * (1 - country.y), country.z);
  if (randf.sample() > TARNS * district) return d.vec4f(centre, radius, 0);
  const off = std.distance(p, centre) / radius;
  let surface = d.f32(0);
  for (let n = 0; n <= SHORE; n++) {
    // The centre first, then the shore all around
    const angle = (d.f32(n - 1) / SHORE) * Math.PI * 2;
    const at = std.select(q + d.vec2f(std.cos(angle), std.sin(angle)) * radius, q, n === 0);
    let there = std.copy(country);
    if (n > 0) there = countryOf(at);
    const low = lowlandOf(at, there);
    const range = rangeOf(at, low, d.f32(1));
    if (n === 0) {
      const arid = aridOf(at, low.y, range.foot, there);
      surface = std.floor(low.x + range.rise) + 1;
      const lowland = range.foot < 0.02 && arid.y < 0.02;
      const high = range.floor > 0.999 && range.rise > 300;
      const fits = (lowland || high) && surface >= SEA + 3 && volcanoNear(centre - SEED) > 1.3;
      // Off its bank a pond shapes nothing, so its shore is never measured
      if (!fits || off >= BANK) return d.vec4f(centre, radius, 0);
    } else if (low.x + range.rise < surface - FALLS) return d.vec4f(centre, radius, 0);
  }
  return d.vec4f(centre, radius, surface);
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
    const sample = perlin.sampleWithGradient(q / wavelength + d.vec2f(17.3, 41.7) * d.f32(octave));
    slope += sample.yz;
    const keep = std.smoothstep(2 * spacing, 4 * spacing, wavelength);
    sum += (keep * weight * sample.x) / (1 + 0.8 * std.dot(slope, slope));
    wavelength /= 1.95;
    weight *= 0.5;
  }
  return sum;
};

/**
 * The land at a point. A warped field lays out lakes and lowland; long ranges rise from it through
 * foothills to ridged peaks over a kilometre high, with saddles, U-shaped valleys and tributaries
 * that hang over them; dry country rises into plateaus that break in strata of red rock; wide dry
 * canyons wind through it; and a few landmarks stand out on cells of their own: volcanoes with a
 * crater, lone mesas, cinder cones over the volcanic fields, rings of cliffed islands in the lakes. Every one of these is the same at
 * every level; only the fine relief fades with `spacing`.
 */
const groundAt = tgpu.fn([d.vec2f, d.f32], Ground)((xz, spacing) => {
  'use gpu';
  const p = xz + SEED;
  // One warp for every large field, so shores, belts and canyons bend together
  const q = warped(p);
  const patchy = perlin.sample(q / 140 + 21.9);

  // Lowland: basins that fill into lakes, swells between them and knolls on the swells
  const country = countryOf(q);
  const low = lowlandOf(q, country);
  const inland = low.y;
  const knoll = perlin.sample(q / 61 + 19.7) * kept(61, spacing);
  let height = low.x + inland * knoll * 4;

  const range = rangeOf(q, low, spacing);
  const core = range.core;
  height += range.rise;

  // The high plateau: grassland raised on cliffs in tiers, off the ranges
  const table = plateauAndSeaOf(q).x * inland * (1 - range.foot);
  const tiers = strata(150 + 50 * perlin.sample(q / 1400 + 3.3) + 12 * perlin.sample(q / 300 + 8.8), d.f32(24));
  height = std.mix(height, std.max(height, SEA + tiers), table);

  // Dry country: plateaus in strata with a narrow edge, so their rims stand as cliffs
  const arid = aridOf(q, inland, range.foot, country);
  const dry = arid.x;
  const plateau = arid.y;
  const shelf = strata(84 + 26 * perlin.sample(q / 600 + 21.9), d.f32(12));
  const lower = height;
  height = std.mix(height, std.max(height, shelf), plateau);
  // Canyon country stands on a tableland of red rock tiers a couple of hundred cells up
  const highland = std.smoothstep(0.35, 0.65, country.x * inland) * (1 - range.foot);
  const tableland = strata(SEA + CANYONS.table + 70 * perlin.sample(q / 2000 + 4.1) + 20 * perlin.sample(q / 500 + 1.1), d.f32(CANYONS.tier));
  height = std.mix(height, std.max(height, tableland), highland);
  const risen = height - lower;

  // Canyons: the zero line of a warped field, its distance in cells from its gradient; floors
  // stay dry above the sea
  const line = perlin.sampleWithGradient(q / d.vec2f(1000, 700) + 83.1);
  const gradient = line.yz / d.vec2f(1000, 700);
  const main = std.abs(line.x) / std.max(std.length(gradient), 1 / 1500);
  // On the tableland a finer network of side canyons joins them, leaving mesas and buttes
  // standing between the cuts
  const side = perlin.sampleWithGradient(q / d.vec2f(900, 650) + 19.9);
  const sideApart = std.abs(side.x) / std.max(std.length(side.yz / d.vec2f(900, 650)), 1 / 1200);
  const apart = std.select(main, std.min(main, sideApart * 1.4), highland > 0.5);
  // Canyons cut low country and the tableland only: one cut into a range would leave it
  // standing on sheer walls
  const reaches =
    inland * std.smoothstep(0.08, 0.35, dry) * (1 - range.foot) * (1 - std.smoothstep(SEA + 80, SEA + 220, lower)) *
    std.max(std.smoothstep(0.02, 0.2, perlin.sample(q / 2400 + 17.7)), country.x);
  const floor = SEA + 6 + 3 * perlin.sample(q / 400 + 2.2);
  const shoulder = (1 - std.smoothstep(48, 120, apart)) * reaches;
  const wall = (1 - std.smoothstep(26, 46, apart)) * reaches;
  // Walls climb in steps, a ledge under each cliff, wider the deeper the canyon
  const deep = std.max(height - floor, 0);
  const out = std.saturate((apart - 26) / (20 + deep * CANYONS.spread));
  const climbed = (std.floor(out * CANYONS.steps) + std.smoothstep(0.75, 1, std.fract(out * CANYONS.steps))) / CANYONS.steps;
  height = std.mix(height, std.min(height, floor + deep * climbed), reaches);

  // Fine relief, rough on mountains, quiet on plateaus, canyon floors and valley floors
  const relief = (4 + 30 * core * core) * (1 - wall) * (1 - plateau * 0.8) * (1 - range.floor * 0.85);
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
    const channel = std.abs(across - perlin.sample(q / 170 + 13.3) * 16);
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
      if (off < 0.2) cone = std.mix(rim - 75, rim, std.smoothstep(0.09, 0.2, off));
      height = std.max(height, SEA - 6 + cone + perlin.sample(q / 30) * 3 * (1 - off));
      ash = std.max(ash, std.smoothstep(0.75, 0.55, off));
    }
  }
  const featureCell = std.floor(p / FEATURE_CELL);
  // How near the nearest cinder cone stands, in its radii
  let vent = d.f32(BASALT.reach);
  for (let n = 0; n < 9; n++) {
    const cell = featureCell + d.vec2f(d.f32(n % 3) - 1, d.f32(std.intdiv(n, 3)) - 1);
    randf.seed3(d.vec3f(cell, 29.7));
    const centre = (cell + 0.3 + d.vec2f(randf.sample(), randf.sample()) * 0.4) * FEATURE_CELL;
    const roll = randf.sample();
    const radius = 70 + 70 * randf.sample();
    const top = SEA + 64 + 48 * randf.sample();
    const off = std.distance(p, centre) / radius;
    if (roll >= 0.22 && roll < 0.7 && country.w > 0.05) vent = std.min(vent, off);
    if (roll < 0.22 && off < 1.6) {
      // A lone mesa: a flat top on cliffs over a skirt of fallen rock
      const cliff = std.smoothstep(1, 0.9, off);
      const skirt = std.smoothstep(1.6, 1, off) * 0.3;
      height = std.max(height, strata(std.mix(height, top, std.max(cliff, skirt)), d.f32(6)));
      mesa = std.max(mesa, std.smoothstep(1.2, 0.95, off));
    } else if (roll < 0.7 && off < 1 && country.w > 0.05) {
      // In a volcanic field, a cinder cone of dark ash with a crater in its top
      const tall = radius * 0.5 * country.w;
      const cone = tall * std.pow(1 - off, 1.3) - std.smoothstep(0.3, 0.12, off) * tall * 0.35;
      height += cone;
      ash = std.max(ash, std.smoothstep(0.95, 0.7, off) * std.step(0.5, country.w));
    } else if (roll > 0.7 && off < 2.4 && height < SEA - 1) {
      // A ring of islands in a lake, walled in cliffs
      const isle = perlin.sample(q / 58 + cell * 7.1) + 0.3 * (1 - off / 2.4) - 0.12;
      const raised = SEA + 5 + 9 * std.saturate(isle * 4);
      height = std.mix(height, raised, std.smoothstep(0.0, 0.05, isle));
    }
  }
  height = std.clamp(height, 2, CEILING - 14);
  // A raised pond, shaped last so nothing raises its bed: a bowl under its surface, and a bank a
  // cell over it all around, as far as a column beside the water, that slopes back to the land,
  // so each column of water stands beside water at its surface or land over it
  const tarn = tarnAt(p);
  let pond = d.f32(0);
  if (tarn.w > 0) {
    const off = std.distance(p, tarn.xy) / tarn.z;
    height = std.max(height, std.mix(tarn.w + 1, height, std.smoothstep(std.max(1.05, 1 + 1 / tarn.z), BANK, off)));
    if (off < 1) {
      height = std.min(height, tarn.w - 0.5 - 4 * (1 - off * off) + perlin.sample(q / 9) * 0.6);
      pond = tarn.w - std.floor(height);
    }
  }

  // Surfaces: beaches, bare heights, red rock in dry country and dark ash; snow and scree follow
  // the slopes in `terrain`
  const bare = height > ALPINE.bare + patchy * 70;
  const red = (risen > CLAY.stands + patchy * CLAY.feather && height > SEA + 14) || (wall + shoulder * 0.6) * (0.4 + dry) > 0.3 || mesa > 0.5;
  let kind = d.u32(Kind.grass);
  if (height < SEA + 1.6 + patchy * 1.5) kind = Kind.sand;
  if (height < SEA - 7) kind = Kind.soil;
  if (red) kind = Kind.clay;
  // Canyon walls keep their red bands through a range; their floors are sand or grass
  if (bare && wall + shoulder * 0.6 < 0.5) kind = Kind.stone;
  if (wall > 0.5 && height < floor + 2) kind = std.select(d.u32(Kind.grass), d.u32(Kind.sand), dry > 0.2);
  if (bed > 0.5) kind = std.select(d.u32(Kind.sand), d.u32(Kind.stone), perlin.sample(p / 3.1) > 0.35);
  if (boulder > 0.3) kind = Kind.stone;
  if (spire > 0.5) kind = Kind.clay;
  if (shrub !== 0 && pond === 0) {
    height += 1;
    kind = shrub;
  }
  if (ash > 0.5 && height > SEA + 3) kind = Kind.ash;
  // Old lava runs out from a volcanic field's cinder cones into the low ground round them, shallower
  // further out: the lowland's height over its floor, its swells, hills and knolls, against a level,
  // broken by pockets of turf
  const reach = (1 - std.smoothstep(1, BASALT.reach, vent)) * std.saturate(country.w * inland * (1 - table) * (1 - range.foot) * 2);
  if (kind === Kind.grass && reach > 0) {
    const over = low.x - (SEA - 10 + inland * 12) + inland * knoll * 4;
    const pocket = perlin.sample(q / 31 + 6.6);
    if (pocket < BASALT.pockets && over + pocket * BASALT.broken < BASALT.level * reach + patchy * BASALT.feather) kind = Kind.basalt;
  }
  if (pond > 0) kind = Kind.sand;

  // Woods fill the wet valleys and thin out up the slopes; on the ranges they cloak the flanks up to
  // the treeline, over meadows that dry as they climb; dry country holds a tree here and there
  const mountain = std.smoothstep(0.02, 0.2, range.foot);
  const woods = std.max(std.max(std.smoothstep(-0.05, 0.3, perlin.sample(q / 260 + 71.3)), mountain * 0.85), country.y);
  const clumps = perlin.sample(q / 47 + 15.4) * 0.5 + 0.5;
  const valley = std.max(std.max(1 - std.smoothstep(SEA + 20, SEA + 90, height), mountain * 0.8), country.y) * (1 - dry * 0.92);
  const treeline = std.mix(1 - std.smoothstep(130, 170, height), 1 - std.smoothstep(ALPINE.treeline - 200, ALPINE.treeline, height + patchy * 40), mountain);
  const climbing = std.mix((height - 90) / 80, std.smoothstep(ALPINE.treeline - 100, ALPINE.treeline + 250, height) * 0.75 - 0.25, mountain);
  const parched = std.saturate(dry * 0.8 + climbing + patchy * 0.3);
  const forest = (0.02 + woods * (0.65 + clumps * 0.35) * valley) * treeline * std.select(d.f32(1), 0, pond > 0) * std.select(d.f32(1), BASALT.wooded, kind === Kind.basalt);
  // A wood's turf gives way to its litter, and to moss where it lies damp
  let litter = d.vec2f();
  if (kind === Kind.grass) {
    litter = floorOf(p, forest, parched, spacing);
    if (litter.x >= 0.5) kind = std.select(d.u32(Kind.podzol), d.u32(Kind.moss), litter.y >= 0.5);
  }
  return Ground({
    height: std.floor(height),
    kind,
    dry: parched,
    forest,
    pond,
    lakes: country.z,
    warm: std.max(country.x, country.z),
    floor: litter,
  });
});

/**
 * The stands a world point lies in, each 0 or 1 but for a cell or two at its edge,
 * from fields 140 to 230 cells across, so a hillside holds a few and they read from afar: in x a
 * stand of aspens turned gold, in y a deep green one, in z a light green one of young trees, and
 * in w a stand of spires.
 */
const STANDS = { autumn: 230, tone: 170, spires: 140, broken: 55, edge: 0.03 };
export const standsAt = (xz: d.v2f, blur: number) => {
  'use gpu';
  const p = xz + SEED;
  // Far off, the edges' breaks fade and each edge widens to the pixel, so no stand flickers
  const broken = kept(STANDS.broken, blur);
  const edge = STANDS.edge + blur * 0.03;
  let autumn = perlin.sample(p / STANDS.autumn + 41.3);
  let tone = perlin.sample(p / STANDS.tone + 17.9);
  let spires = perlin.sample(p / STANDS.spires + 61.1);
  // The breaks are read only where they still show
  if (broken > 0) {
    autumn += 0.3 * perlin.sample(p / STANDS.broken + 9.9) * broken;
    tone += 0.25 * perlin.sample(p / STANDS.broken + 2.2) * broken;
    spires += 0.25 * perlin.sample(p / STANDS.broken + 5.4) * broken;
  }
  const gold = std.smoothstep(0.14 - edge, 0.14 + edge, autumn);
  const spired = std.smoothstep(0.18 - edge, 0.18 + edge, spires) * (1 - gold);
  return d.vec4f(
    gold,
    std.max(1 - std.smoothstep(-0.15 - edge, -0.15 + edge, tone), spired) * (1 - gold),
    std.smoothstep(0.15 - edge, 0.15 + edge, tone) * (1 - gold) * (1 - spired),
    spired,
  );
};
/** The gold of a turned aspen's leaves, and how a deep or a light stand changes a crown's green. */
const GOLD = d.vec3f(0.3, 0.19, 0.01);
const DEEP = d.vec3f(0.5, 0.66, 0.8);
const LIGHT = d.vec3f(1.75, 1.5, 0.85);
const lumaOf = (color: d.v3f) => {
  'use gpu';
  return std.dot(color, d.vec3f(0.2126, 0.7152, 0.0722));
};
/**
 * A crown's colour `color` in the stands `stand`, as `standsAt` gives them, as
 * far as it is `broad`leaf: gold at its own lightness where aspens turn, darker in a deep stand
 * and lighter in a young one.
 */
export const standColorOf = (color: d.v3f, stand: d.v4f, broad: number) => {
  'use gpu';
  const gold = GOLD * (lumaOf(color) / lumaOf(colorOf(Kind.leaf)));
  const turned = std.mix(color, gold, stand.x * broad);
  return turned * std.mix(d.vec3f(1), DEEP, stand.y) * std.mix(d.vec3f(1), LIGHT, stand.z);
};

/**
 * The leaf a grove's tree takes, rolled by `pick` from the mix of the stand it
 * grows in. A stand has a dominant kind, a companion and a rare accent, 70, 25 and 5 in a hundred:
 * firs lead on high ground and with broadleaf on their flanks, broadleaf leads in the lowland with
 * birch low down and fir higher up, and birch leads in loose stands low by the water. Fields 130 to
 * 160 cells across pick the stand, so a hillside holds two or three, shading into each other.
 */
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
  // A stand of aspens is mostly white-barked birch, with a few firs and broadleaves among them
  const gold = standsAt(xz, d.f32(0)).x;
  fir = std.mix(fir, 0.08, gold);
  birch = std.mix(birch, 0.72, gold);
  let leaf = d.u32(Kind.leaf);
  if (pick < fir) leaf = Kind.fir;
  else if (pick < fir + birch) leaf = Kind.birch;
  return leaf;
};

/**
 * How thick woods stand: the forest's own share, so edges thin to lone trees as it falls, with
 * gaps from 60 to 100 trees in a hundred that clump over a field 30 cells across.
 */
const densityOf = (forest: number, xz: d.v2f) => {
  'use gpu';
  const gaps = std.mix(0.6, 1, std.smoothstep(-0.25, 0.15, perlin.sample((xz + SEED) / 30 + 5.3)));
  return std.saturate(forest * 1.5) * gaps;
};

/**
 * The tree that may stand in a grove: its trunk's column, anywhere in its square (the volume reads
 * the neighbours' crowns), and what it rolls for its place, leaf, age and height. `zoned` grows it.
 */
const groveOf = tgpu.fn([d.vec2i], Grove)((square) => {
  'use gpu';
  randf.seed2(d.vec2f(square));
  // The first two draws and the sixth are spent, so each grove keeps the tree it grows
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

/**
 * A grove's tree as it grows on ground `height` cells high, where woods stand `forest` thick: the
 * stand picks the leaf, and the height runs smoothly, tall inside a stand, shorter at its thin
 * edge and with altitude, up a range's flanks taller, then shrinking towards the treeline.
 */
const zoned = (grove: d.Infer<typeof Grove>, height: number, forest: number) => {
  'use gpu';
  const montane = std.smoothstep(SEA + 120, SEA + 320, height);
  const high = std.smoothstep(ALPINE.treeline - 250, ALPINE.treeline, height);
  const p = d.vec2f(grove.trunk) + SEED;
  let leaf = standOf(d.vec2f(grove.trunk), height, grove.pick);
  // Amber comes in groups of a few broadleaves, away from a wood's heart, in some stands only
  const edge = 1 - std.smoothstep(0.25, 0.5, forest);
  const clump = perlin.sample(p / 20 + 21.3) > 0.25 && perlin.sample(p / 400 + 5.1) > -0.1;
  if (forest < 0.75 && clump && montane < 0.5 && leaf === Kind.leaf) leaf = Kind.rust;
  // The stand's height, then a cell or two either way; saplings at edges, one old tree in thirty
  const grown = 5 + 3.5 * std.smoothstep(0.15, 0.8, forest) + montane * (1 - high) - high * 2.5;
  // Heights spread wide, young stands stand lower, a few broadleaves among the aspens rust, and a
  // stand of spires takes the place of its broadleaves and firs
  let tall = std.clamp(std.round(grown + std.select(d.f32(0), 1, leaf === Kind.fir) + (grove.grain - 0.5) * 5.5), 4, 9);
  if (grove.age < edge * 0.45) tall = 4;
  if (grove.age > 0.967 && high < 0.5) tall = 10;
  const stand = standsAt(d.vec2f(grove.trunk), d.f32(0));
  if (stand.z > 0.5) tall = std.max(tall - 1, 4);
  if (stand.x > 0.5 && leaf === Kind.leaf && grove.age > 0.8) leaf = Kind.rust;
  // Among the aspens half stand as gold spires
  const aspen = stand.x > 0.5 && (leaf === Kind.birch || leaf === Kind.leaf) && grove.grain > 0.5;
  if ((aspen || (stand.w > 0.5 && (leaf === Kind.leaf || leaf === Kind.fir) && grove.grain > 0.12)) && high < 0.8) {
    leaf = Kind.leaf;
    tall = SPIRE_ZONE;
  }
  return Grove({ trunk: grove.trunk, roll: grove.roll, tall: d.u32(tall), leaf, pick: grove.pick, age: grove.age, grain: grove.grain });
};

/** The column a grove's tree stands on, whether or not one grows there. */
export const trunkOf = tgpu.fn([d.vec2i], d.vec2i)((xz) => {
  'use gpu';
  // As `groveOf` draws it, without the draws after
  const square = std.bitShiftRight(xz, d.vec2u(3));
  randf.seed2(d.vec2f(square));
  randf.sample();
  randf.sample();
  return square * GROVE + 1 + d.vec2i(d.vec2f(randf.sample(), randf.sample()) * 5.99);
});

/**
 * A recipe tree's packed height names its recipe: an oak
 * of size 0, 1 or 2 from `OAK_TALL`, and of a broadleaf a small giant, a grown giant or a palm.
 */
export const OAK_TALL = 4;
/** A spire's packed height, beside the broadleaves' recipes, and the height `zoned` marks one with. */
export const SPIRE_TALL = 10;
const SPIRE_ZONE = 11;
export const SMALL_GIANT_TALL = 7;
export const GIANT_TALL = 8;
export const PALM_TALL = 9;
/** A square of this many columns may grow one giant; a giant clears the groves this far round it. */
const GIANT_GRID = 32;
const GIANT_CLEAR = 14;
const GIANT_GROVES = GIANT_GRID / GROVE;
/** Two grown giants stand at least this far apart: the later one gives way. */
const GIANT_APART = 26;
/**
 * A giant's lane through the canopy round it: how far it reaches, its half width at the giant and
 * per cell out, and how far each grove's edge strays either way.
 */
const LANE_LONG = 18;
const LANE_WIDE = 3;
const LANE_FLARE = 0.2;
const LANE_RAGGED = 1.5;
/** The share of warm shores' groves a palm stands in. */
const PALMS = 0.3;
/**
 * How high far off a recipe tree's crown stands over its foot, as the library's templates stand on
 * the mean: an oak in its three sizes by `zoned`'s height, a small giant, a grown one and a palm.
 */
const OAK_TOPS = [13, 16, 19] as const;
const [SMALL_GIANT_TOP, GIANT_TOP, PALM_TOP] = [15, 37, 15];
/**
 * How far a crown reaches from its trunk, in cells: a recipe oak's in its three sizes and a small
 * giant's, as the library's templates reach. A tree's wood reaches `LIMBS` of its crown's reach,
 * and its crown's core is the inner `CORE` of it.
 */
export const OAK_REACH = [8.5, 11, 12.5] as const;
export const SMALL_GIANT_REACH = 6;
/** How far a spire's crown reaches, and how high it stands far off, as the library's templates do. */
export const SPIRE_REACH = 3;
const SPIRE_TOP = 20;
const OAK_REACHES = tgpu.const(d.arrayOf(d.f32, 3), [...OAK_REACH]);
const [LIMBS, CORE] = [0.55, 0.25];
/** How far the crown of a grove's tree reaches on ground `under`. */
const reachOf = (tree: d.Infer<typeof Grove>, under: d.Infer<typeof Ground>) => {
  'use gpu';
  if (tree.tall === SPIRE_ZONE) return d.f32(SPIRE_REACH);
  if (tree.leaf === Kind.fir) return d.f32(firRadius(d.i32(tree.tall))) + 0.5;
  if (tree.leaf === Kind.leaf || tree.leaf === Kind.rust) {
    if (tree.leaf === Kind.leaf && under.lakes >= 0.5 && under.height < SEA + 60) return d.f32(SMALL_GIANT_REACH);
    return OAK_REACHES.$[std.select(std.select(d.u32(2), d.u32(1), tree.tall <= 7), d.u32(0), tree.tall <= 5)];
  }
  return birchCrown(d.i32(tree.tall), d.u32(0)).wide + 0.5;
};
/**
 * The reach a grove's tree `grove` may grow to on ground `under`, at least `least`: a crown no
 * wider than its trunk's distance to each neighbour's over `LIMBS + CORE`, so neither tree's wood
 * reaches the other's core. A neighbour nearer than room for `least` gives way to the tree that
 * rolled lower; a reach of 0 where this one does. Each neighbour grows as it would on this tree's
 * ground, so every level finds the same room for a trunk.
 */
const roomOf = (grove: d.Infer<typeof Grove>, under: d.Infer<typeof Ground>, standing: number, least: number) => {
  'use gpu';
  const square = std.bitShiftRight(grove.trunk, d.vec2u(3));
  let room = d.f32(64);
  for (let n = 0; n < 25; n++) {
    if (n === 12) continue;
    const near = groveOf(square + d.vec2i(n % 5 - 2, std.intdiv(n, 5) - 2));
    if (near.roll >= densityOf(under.forest, d.vec2f(near.trunk)) * standing) continue;
    const fits = std.distance(d.vec2f(grove.trunk), d.vec2f(near.trunk)) / (LIMBS + CORE);
    if (fits >= least) room = std.min(room, fits);
    else if (near.roll < grove.roll) room = 0;
  }
  return room;
};

/**
 * The giant that the square of `GIANT_GRID` columns `square` may grow: its trunk, one of its
 * groves', and in z 1 where it grows, about a fifth of them, as the lake district allows.
 */
const giantIn = (square: d.v2i) => {
  'use gpu';
  randf.seed2(d.vec2f(square) + 0.29);
  const pick = d.vec2i(std.floor(d.vec2f(randf.sample(), randf.sample()) * 3.99));
  const kept = randf.sample() < 0.2;
  const trunk = trunkOf((square * GIANT_GROVES + pick) * GROVE);
  return d.vec3i(trunk, std.select(d.i32(0), d.i32(1), kept));
};
/**
 * The way the lane runs from the giant of `square`, cleared of groves so its foot, trunk and first
 * fork read from that side, on two giants in five; zero on the rest.
 */
const laneOf = (square: d.v2i) => {
  'use gpu';
  randf.seed2(d.vec2f(square) + 0.29);
  // The giant's own three draws
  randf.sample();
  randf.sample();
  randf.sample();
  const opens = randf.sample() < 0.4;
  const angle = randf.sample() * Math.PI * 2;
  return std.select(d.vec2f(), d.vec2f(std.cos(angle), std.sin(angle)), opens);
};
/** Which of the four ways along the axes, as `WAYS` in the recipes order them, the land falls fastest from the column `trunk`: the way a palm leans. */
export const downhillOf = (trunk: d.v2i) => {
  'use gpu';
  const at = d.vec2f(trunk) + 0.5;
  // Four samples from one call of the ground: compilers inline each call
  let way = d.u32(0);
  let lowest = d.f32(0);
  for (let k = d.u32(0); k < 4; k++) {
    const along = std.select(d.f32(3), d.f32(-3), k >= 2);
    const height = groundAt(at + std.select(d.vec2f(along, 0), d.vec2f(0, along), (k & 1) === 1), 1).height;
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
const worldTreeOf = (trunk: d.v2i, roll: number, under: d.Infer<typeof Ground>) => {
  'use gpu';
  if (under.pond > 0) return d.i32(0);
  if ((under.kind === Kind.sand || turfy(under.kind)) && under.height >= SEA && under.height < SEA + 6 && under.warm > 0.3) return std.select(d.i32(-1), d.i32(PALM_TALL), roll < PALMS);
  if ((!turfy(under.kind) && under.kind !== Kind.basalt) || under.lakes < 0.5 || under.height >= SEA + 60) return d.i32(0);
  const square = std.bitShiftRight(trunk, d.vec2u(5));
  const own = giantIn(square);
  let grown = own.z === 1 && std.all(std.eq(own.xy, trunk));
  let cleared = false;
  // Where a lane's edge passes this grove, so the lane's sides are ragged, not ruled
  randf.seed2(d.vec2f(trunk) + 0.53);
  const ragged = (randf.sample() * 2 - 1) * LANE_RAGGED;
  // The giants of the squares round it, where the lake district reaches them: a grown one gives way
  // to one before it too near, and the rest clear the groves round them
  for (let n = 0; n < 9; n++) {
    const step = d.vec2i(n % 3 - 1, std.intdiv(n, 3) - 1);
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
/** How high far off the crown of a grove's tree `tree` stands over the ground, where `worldTreeOf` gave `world`: its own height, or its recipe tree's crown. */
const farTopOf = (tree: d.Infer<typeof Grove>, world: number) => {
  'use gpu';
  let top = d.i32(tree.tall) + 1;
  if (world === 0 && tree.leaf !== Kind.leaf && tree.leaf !== Kind.rust) return top;
  if (world === GIANT_TALL) top = GIANT_TOP;
  else if (world === PALM_TALL) top = PALM_TOP;
  else if (world === SMALL_GIANT_TALL && tree.leaf === Kind.leaf) top = SMALL_GIANT_TOP;
  else if (tree.tall === SPIRE_ZONE) top = SPIRE_TOP;
  else if (tree.leaf === Kind.leaf || tree.leaf === Kind.rust) top = std.select(std.select(d.i32(OAK_TOPS[2]), d.i32(OAK_TOPS[1]), tree.tall <= 7), d.i32(OAK_TOPS[0]), tree.tall <= 5);
  return top;
};

/** The trees' colours: their leaves' by their place in `GROVE_LEAVES`, then their wood's. */
const LEAVES = tgpu.const(d.arrayOf(d.vec3f, GROVE_LEAVES.length + 1), [
  d.vec3f(0.042, 0.112, 0.024),
  d.vec3f(0.02, 0.072, 0.03),
  d.vec3f(0.095, 0.165, 0.035),
  d.vec3f(0.19, 0.11, 0.03),
  d.vec3f(0.055, 0.036, 0.022),
]);
/** The forest floor under and between crowns: dark moss that sits with the canopy. */
export const FLOOR = d.vec3f(0.03, 0.05, 0.02);
/**
 * A tree part's colour: leaves take the stands' palette and every trunk but a birch's dark bark;
 * the tree in grove `square` moves its value up to 12% either way, and its stand carries a slight
 * tone of its own.
 */
export const treeColorOf = (kind: number, square: d.v2f) => {
  'use gpu';
  const toned = tonedTreeColorOf(kind, square);
  if (!standing(kind)) return toned;
  // The grove's stand, read at its middle, so a crown takes its stand's colour on every level
  return standColorOf(toned, standsAt(square * GROVE + GROVE / 2, d.f32(0)), broadleafOf(kind));
};
/** Whether `treeColorOf` gives `kind` its stand's colour. */
export const standing = (kind: number) => {
  'use gpu';
  return leafy(kind) && kind !== Kind.frond;
};
/** How far a crown of `kind` turns gold with its stand. */
export const broadleafOf = (kind: number) => {
  'use gpu';
  return std.select(d.f32(0), d.f32(1), kind === Kind.leaf || kind === Kind.birch);
};
/** A tree part's colour before its stand's, as `treeColorOf` starts from it. */
export const tonedTreeColorOf = (kind: number, square: d.v2f) => {
  'use gpu';
  if (!(leafy(kind) || kind === Kind.wood) || kind === Kind.frond) return colorOf(kind);
  randf.seed2(square + 0.5);
  const value = 1 + (randf.sample() - 0.5) * 0.24;
  const tone = perlin.sample((square * GROVE + SEED) / 160 + 7.7) * 0.12;
  const color = LEAVES.$[std.select(leafPlaceOf(kind), d.u32(GROVE_LEAVES.length), kind === Kind.wood)];
  return color * value * d.vec3f(1 + tone, 1, 1 - tone);
};

/** How much darker rock `height` cells high lies in the stratum `tread` gives: from the treeline up, in bands, filtered to cells `spacing` wide. */
export const alpineToneOf = (height: number, tread: number, spacing: number) => {
  'use gpu';
  const bands = 0.88 + 0.17 * perlin.sample(d.vec2f(tread * 0.5, 1.3)) * kept(STRATA.band * 2, spacing);
  return std.mix(1, 0.8 * bands, std.smoothstep(ALPINE.treeline - 100, ALPINE.bare, height));
};

/**
 * Turf's tones, from the lush dark of a wood's edge to the olive of open
 * meadow, that it takes in patches: a few hundred cells across, then tens, then a few, each step
 * a tone of its own at a column, and the shares of them a coarser cell covers.
 */
const TONES = tgpu.const(d.arrayOf(d.vec3f, 4), [
  d.vec3f(0.022, 0.06, 0.016),
  d.vec3f(0.04, 0.09, 0.022),
  d.vec3f(0.066, 0.088, 0.027),
  d.vec3f(0.1, 0.096, 0.038),
]);
const TONE_FIELD = { region: 380, patch: 47, tuft: 8 };
const TONE_MEAN = d.vec3f(0.057, 0.0835, 0.0258);
const toneOf = (p: d.v2f, spacing: number) => {
  'use gpu';
  const keepPatch = kept(TONE_FIELD.patch, spacing);
  const keepTuft = kept(TONE_FIELD.tuft, spacing);
  const tone =
    perlin.sample(p / TONE_FIELD.region + 1.1) * 0.55 +
    perlin.sample(p / TONE_FIELD.patch + 3.3) * 0.5 * keepPatch +
    perlin.sample(p / TONE_FIELD.tuft + 7.7) * 0.28 * keepTuft;
  const soft = 0.5 * (1 - keepPatch) + 0.28 * (1 - keepTuft) + 1e-3;
  const darker = std.smoothstep(-soft, soft, tone + 0.28);
  const olive = std.smoothstep(-soft, soft, tone - 0.12);
  const driest = std.smoothstep(-soft, soft, tone - 0.42);
  return std.mix(std.mix(std.mix(TONES.$[0], TONES.$[1], darker), TONES.$[2], olive), TONES.$[3], driest);
};

/**
 * The colour of the top of a ground of `kind` `height` cells high around `xz`, under the cover its
 * place grows: moss where it lies wet and sheltered and under the treeline on rock, leaf litter
 * under woods, rock that darkens in
 * bands over the treeline, and the land's slow changes of tone, all fixed in the world and filtered
 * to cells `spacing` wide.
 */
export const groundColorOf = (kind: number, dry: number, forest: number, height: number, xz: d.v2f, spacing: number) => {
  'use gpu';
  const p = xz + SEED;
  let color = colorOf(kind);
  if (kind === Kind.grass) {
    color = std.mix(turfOf(dry), MEADOW, std.smoothstep(SEA + 120, SEA + 450, height) * 0.75);
    // Across the lowland turf turns from moss to olive over a few kilometres, and in patches
    const tint = perlin.sample(p / 2400 + 21.7) + 0.5 * perlin.sample(p / 600 + 9.9) * kept(600, spacing);
    color = std.mix(color, MEADOW, std.saturate(tint * 1.6) * 0.55);
    color = std.mix(color, MOSS, std.saturate(-tint * 1.6) * 0.45);
    // The tones step the turf's colour wherever it lies, as far as it is not straw
    color = color * std.mix(d.vec3f(1), toneOf(p, spacing) / TONE_MEAN, 1 - dry * 0.7);
  }
  // Turf's patches are kinds of their own; soil and stone take these soft overlays
  const soft = kind === Kind.soil || kind === Kind.stone;
  const mossy = perlin.sample(p / 23 + 7.1) * kept(23, spacing) + perlin.sample(p / 96 + 2.9) * 0.7 + (0.55 - dry) * 1.2;
  // Moss keeps to rock under the treeline
  const mossGrows = std.select(d.f32(1), 1 - std.smoothstep(ALPINE.treeline - 200, ALPINE.treeline, height), kind === Kind.stone);
  const strewn = forest * 1.8 + perlin.sample(p / 13 + 4.4) * 0.4 * kept(13, spacing) - 0.25;
  if (soft) {
    color = std.mix(color, MOSS, std.saturate(mossy * 1.5) * 0.65 * mossGrows);
    if (kind !== Kind.stone) color = std.mix(color, LITTER, std.saturate(strewn) * 0.7);
  }
  if (kind === Kind.stone) color = color * alpineToneOf(height, stratumOf(height, xz), spacing);
  return color * (1 + 0.09 * perlin.sample(p / 37 + 5.5) * kept(37, spacing) + 0.07 * perlin.sample(p / 170 + 8.8));
};

/**
 * A big blast's footprint in bands, in its reaches out from the burst once its edge is broken:
 * bare ash with nothing standing, then charred ground under bare trunks, then out to 1 a wide
 * scorched fringe where crowns thin, most burnt bare, the rest turned.
 */
const BURNT = { bare: 0.22, charred: 0.45 };
/** How far out a blast's lobes push its outline, and how far out a lobe may still scorch, in reaches. */
const [LOBES, SCORCHES] = [0.6, 1.5];
/** How far a blast's footprint reaches at most, in its reaches: 2D Perlin noise stays within half a root of 2. */
export const BURNT_REACH = SCORCHES * (1 + LOBES * Math.SQRT1_2);
/**
 * How far into a blast a point lies, before the lee of the land: its reach, how broken its edge
 * is, and whether the land 8 cells on from the burst can still move it, which `leeOf` then adds.
 */
const Burn = d.struct({ reach: d.f32, broken: d.f32, lee: d.bool });
/** Heat's colours out from a burst: grey ash, charcoal, scorched earth and browned turf. */
const ASHEN = d.vec3f(0.18, 0.175, 0.165);
const CHARCOAL = d.vec3f(0.05, 0.046, 0.042);
const SCORCHED = d.vec3f(0.085, 0.066, 0.05);
const BROWNED = d.vec3f(0.085, 0.072, 0.056);
/**
 * How far into a big blast's footprint a point lies, in its reaches, under 1 inside it: from
 * `blast`, the reach at which it lies from the nearest burst, the way from that burst and the
 * blast's seed. Broad lobes, two or three a blast, push its outline out and in; past the bowl
 * streaks running out from the burst break each band's edges by up to a band, and `leeOf` keeps a
 * slope that falls away from the burst, which the heat met edge-on, greener. Filtered to cells
 * `spacing` wide.
 */
const burntOf = (blast: d.v4f, xz: d.v2f, spacing: number) => {
  'use gpu';
  const way = blast.yz;
  const lobed = blast.x / (1 + LOBES * perlin.sample(way * 0.7 + blast.w * 7.31));
  if (lobed >= SCORCHES) return Burn({ reach: lobed, broken: 0, lee: false });
  const streaks = perlin.sample(way * 14 + lobed * 0.6 + 4.1) * 0.6 + perlin.sample(way * 37 + lobed * 1.2 + 9.7) * 0.4 * kept(13, spacing);
  const fields = perlin.sample((xz + SEED) / 60 + 3.9);
  const broken = std.smoothstep(0, 0.45, lobed);
  const streaked = lobed + 0.04 * fields + broken * 0.6 * streaks;
  // Past where the lee could bring a point back in, nothing it does shows: the land ahead goes unread
  return Burn({ reach: streaked, broken, lee: streaked - 0.3 * broken < 1.15 });
};
/** A point's reach into a blast with the lee of the land `height` high there and `ahead` high 8 cells on from the burst, as `burntOf` asked for. */
const leeOf = (burn: d.Infer<typeof Burn>, height: number, ahead: number) => {
  'use gpu';
  const lee = std.clamp((height - ahead) / 8, -1, 1);
  return burn.reach + burn.broken * 0.3 * lee;
};

/** The colour of ground a big blast burnt to `burnt` reaches out, as `burntOf` gives it, over its own `color`: each band fades into the next. */
const heatOf = (burnt: number, color: d.v3f) => {
  'use gpu';
  let heat = std.mix(ASHEN, CHARCOAL, std.smoothstep(0.1, BURNT.bare * 1.3, burnt));
  heat = std.mix(heat, SCORCHED, std.smoothstep(BURNT.bare * 0.9, BURNT.charred * 1.1, burnt));
  heat = std.mix(heat, BROWNED, std.smoothstep(BURNT.charred * 0.9, 0.95, burnt));
  return std.mix(heat, color, std.smoothstep(0.75, 1.1, burnt));
};

/**
 * The column of a level's cell, `spacing` columns wide from `cell`, packed: its height, surface
 * kind, dryness and tree; and its look's colour. Up to a grove's spacing a cell holds the tree
 * whose trunk stands in it; a wider cell rises to the crowns as often as crowns cover the ground
 * under it, and takes their colour. `blast` is where the cell lies in the nearest big blast's
 * footprint, as `burntOf` takes it: in its bands the ground burns to ash, under bare trunks, or
 * browns under thinned, turned crowns.
 */
export const columnAt = tgpu.fn([d.vec2i, d.i32, d.vec4f], Cell)((cell, spacing, blast) => {
  'use gpu';
  const centre = d.vec2f(cell) + d.f32(spacing) * 0.5;
  // The ground at the cell, the land 8 cells on from a blast's burst where its lee shows, and where
  // a coarser cell holds a grove's trunk the ground under the trunk, from one call of the ground:
  // compilers inline each call
  let ground = Ground();
  let under = Ground();
  let burn = Burn();
  let burnt = d.f32(0);
  let grove = Grove();
  let offset = d.vec2u();
  let trunked = false;
  for (let n = 0; n < 3; n++) {
    if (n === 1 && !burn.lee) continue;
    if (n === 2 && !trunked) break;
    const at = std.select(std.select(centre, centre + blast.yz * 8, n === 1), d.vec2f(grove.trunk) + 0.5, n === 2);
    const found = groundAt(at, std.select(d.f32(spacing), d.f32(1), n === 2));
    if (n === 0) {
      ground = Ground(found);
      under = Ground(found);
      burn = burntOf(blast, centre, d.f32(spacing));
      burnt = burn.reach;
      grove = groveOf(std.bitShiftRight(cell + std.intdiv(spacing, 2), 3));
      offset = d.vec2u(grove.trunk - cell);
      // A grove's cell holds a trunk anywhere in it in steps of two, so two bits still hold it
      if (spacing === GROVE) offset = d.vec2u(std.bitShiftRight(grove.trunk - cell - 1, d.vec2u(1)));
      trunked = !(spacing === 1 || spacing > GROVE || ground.pond !== 0 || !std.all(std.lt(offset, d.vec2u(d.u32(std.min(spacing, 4))))));
    } else if (n === 1) burnt = leeOf(burn, ground.height, found.height);
    else under = Ground(found);
  }
  // How hot it burnt, from 1 at the charred ground out to 0 past the fringe; in the fringe how
  // many trees stand, and how many of those burnt bare, the rest turned
  const scorch = std.smoothstep(1, BURNT.charred, burnt);
  const fringe = burnt >= BURNT.charred && burnt < 1;
  const standing = std.select(d.f32(1), 1 - 0.5 * scorch, fringe);
  const barren = std.select(d.f32(0), std.mix(0.65, 0.95, scorch), fringe);
  let height = d.u32(ground.height);
  let kind = ground.kind;
  let tree = d.u32(0);
  // A pond lies over its bed, where no tree stands, and the sea over land under its surface
  const still = std.select(std.select(d.u32(0), d.u32(SEA), ground.height < SEA), d.u32(ground.height) + d.u32(ground.pond), ground.pond > 0);
  if (spacing > GROVE) {
    const world = worldTreeOf(grove.trunk, grove.roll, ground);
    const crowns = grove.roll < densityOf(ground.forest, centre) * CROWN * standing * (1 - barren);
    if (burnt >= BURNT.charred && world >= 0 && (((turfy(kind) || kind === Kind.basalt) && crowns) || world === PALM_TALL || world === GIANT_TALL)) {
      const tree = zoned(grove, ground.height, ground.forest);
      height += d.u32(farTopOf(tree, world));
      kind = std.select(std.select(tree.leaf, d.u32(Kind.frond), world === PALM_TALL), d.u32(Kind.rust), fringe);
    }
  } else if (ground.pond === 0 && std.all(std.lt(offset, d.vec2u(d.u32(std.min(spacing, 4)))))) {
    // At spacing 1 the admitted offset is zero, so the cell is the trunk's column, and `under` its ground
    const growing = densityOf(under.forest, d.vec2f(grove.trunk)) * standing;
    const world = worldTreeOf(grove.trunk, grove.roll, under);
    const grows = (turfy(under.kind) || under.kind === Kind.basalt) && grove.roll < growing;
    if (burnt >= BURNT.bare && world >= 0 && (grows || world === PALM_TALL || world === GIANT_TALL)) {
      const zone = zoned(grove, under.height, under.forest);
      let tall = zone.tall;
      let crown = zone.leaf;
      // A recipe tree's kind rides in a broadleaf's height
      if (world === PALM_TALL || world === GIANT_TALL) {
        tall = d.u32(world);
        crown = Kind.leaf;
      } else if (world === SMALL_GIANT_TALL && crown === Kind.leaf) tall = SMALL_GIANT_TALL;
      else if (zone.tall === SPIRE_ZONE) tall = SPIRE_TALL;
      else if (crown === Kind.leaf || crown === Kind.rust) tall = OAK_TALL + std.select(std.select(d.u32(2), d.u32(1), tall <= 7), d.u32(0), tall <= 5);
      // A tree takes the room the groves before it leave: an oak grows smaller to fit, any other
      // gives way where it does not
      let fits = true;
      if (world !== PALM_TALL && world !== GIANT_TALL) {
        const oak = world !== SMALL_GIANT_TALL && tall !== SPIRE_TALL && (crown === Kind.leaf || crown === Kind.rust);
        const room = roomOf(grove, under, standing, std.select(reachOf(zone, under), d.f32(SMALL_GIANT_REACH), oak));
        if (oak) {
          while (tall > OAK_TALL && OAK_REACHES.$[tall - OAK_TALL] > room) tall -= 1;
          // An oak with no room for its smallest crown stands as one of the canopy's small trees
          if (OAK_REACHES.$[tall - OAK_TALL] > room) tall = SMALL_GIANT_TALL;
        }
        fits = room > 0;
      }
      const rise = d.u32(std.clamp(d.i32(under.height) - d.i32(height), -8, 7)) & 0xf;
      const turned = std.select(crown, d.u32(Kind.rust), fringe);
      const leaf = leafPlaceOf(turned);
      if (fits) tree = (tall - 3) | (leaf << 3) | (offset.x << 5) | (offset.y << 7) | (rise << 9);
      // A tree whose crown burnt off stands bare on the ash at its foot
      if (fits && grove.roll < growing * barren) kind = Kind.ash;
    }
  }
  const crowned = leafy(kind);
  if (ground.pond === 0 && burnt < BURNT.charred) kind = Kind.ash;
  // The fringe's turf dries, and burns off to soil but for patches, fewer nearer in
  else if (ground.pond === 0 && fringe && turfy(kind) && perlin.sample((centre + SEED) / 9 + 6.3) * 0.5 + 0.5 < 0.15 + scorch * 0.75) kind = Kind.soil;
  const dry = std.max(ground.dry, scorch);
  // The far land paints woods wherever the canopy reaches, so the woods fray out into the fringe
  // and the burnt land has none, its crowns standing alone; on ash the canopy is the share its
  // bare trunks stand over, which darken it from afar as they would; so on the fringe's soil
  let canopy = std.select(densityOf(ground.forest, centre) * CROWN, d.f32(1), crowned) * std.smoothstep(0.7, 1.1, burnt);
  if ((kind === Kind.ash || kind === Kind.soil) && burnt >= BURNT.bare && burnt < 1) canopy = densityOf(ground.forest, centre) * standing;
  let color = groundColorOf(kind, dry, ground.forest, ground.height, centre, d.f32(spacing));
  // A far wood keeps its stand's colour, toned as its trees are, over a floor dark as their shade
  if (leafy(kind)) color = treeColorOf(kind, d.vec2f(std.bitShiftRight(grove.trunk, d.vec2u(3))));
  const floored = kind === Kind.grass || kind === Kind.podzol || kind === Kind.moss;
  if (floored) {
    // Turf darkens in a wood's shade less, its litter and moss carrying the dark; a coarse cell
    // takes each in the share it covers
    const turf = std.mix(groundColorOf(Kind.grass, dry, ground.forest, ground.height, centre, d.f32(spacing)), FLOOR, std.saturate(ground.forest * 1.6) * 0.45);
    const litter = groundColorOf(Kind.podzol, dry, ground.forest, ground.height, centre, d.f32(spacing));
    const moss = groundColorOf(Kind.moss, dry, ground.forest, ground.height, centre, d.f32(spacing));
    color = std.mix(turf, std.mix(litter, moss, ground.floor.y), ground.floor.x);
  } else if (kind === Kind.soil) color = std.mix(color, FLOOR, std.saturate(ground.forest * 1.6) * 0.75);
  if (burnt < 1.1 && !crowned && ground.pond === 0) color = heatOf(burnt, color);
  return Cell({
    column: height | (kind << KIND_SHIFT) | (d.u32(dry * DRY_MASK + 0.5) << DRY_SHIFT) | (tree << TREE_SHIFT),
    look: packLookColor(color, canopy),
    still,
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
  if (turfy(kind) || kind === Kind.sand || kind === Kind.soil) {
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

/**
 * Open water, which gives as much as is drawn: a lowland tile of the sea all of whose `samples`
 * points `reach` cells about its middle lie under the sea too, as the generator lays it at a
 * coarse `spacing`. Water narrower than that, a lake, holds only what it holds.
 */
export const OPEN = { reach: 256, samples: 12, spacing: 16 } as const;
/** The cell, `OPEN.spacing` wide, of point `n` of the ring about the tile `tile`, 16 columns a side. */
export const openCellOf = (tile: d.v2i, n: number) => {
  'use gpu';
  const turn = (d.f32(n) * 2 * Math.PI) / OPEN.samples;
  return d.vec2i(std.floor(d.vec2f(tile * 16 + 8) + d.vec2f(std.cos(turn), std.sin(turn)) * OPEN.reach)) - d.i32(OPEN.spacing / 2);
};
/** The blast `columnAt` takes for land no blast reaches. */
export const UNBLASTED = d.vec4f(2, 0, 0, 0);

/**
 * A still top that a tile's settled water stands for in place of the generator's, as `settledTop`
 * makes it: this bit, `SETTLED_PLANE` where it draws as a plane, and its surface in 1024ths of a
 * cell, 0 for a tile left dry.
 */
export const SETTLED = 0x80000000;
export const SETTLED_PLANE = 0x40000000;
const SETTLED_STEPS = 1024;
/** How deep a tile's settled water must stand over a column's ground to wet it. */
const SETTLED_DRY = 0.02;
/** The still top of a tile's water settled at `level`, drawn as a plane or not. */
export const settledTop = (level: number, plane: boolean) => {
  'use gpu';
  return d.u32(SETTLED) | std.select(d.u32(0), d.u32(SETTLED_PLANE), plane) | d.u32(std.max(level, 0) * SETTLED_STEPS + 0.5);
};

/**
 * The surface of still water whose top, as `columnAt` gives it, is `top`: the sea's level, or a
 * pond's surface the draft under its top; or of a tile's settled water, as `settledTop` makes it.
 */
export const stillOf = (top: number) => {
  'use gpu';
  if ((top & SETTLED) !== 0) return d.f32(top & 0x1fffff) / SETTLED_STEPS;
  return d.f32(top) - DRAFT;
};

/**
 * A map cell's water word holds its kind in the low two bits and its surface from bit 10. The kind
 * says how the water draws, not how it flows: `sea` is a flat plane at the word's surface, the
 * sea's or a lake's drained under it; `pool` draws as boxes.
 */
export const Water = { dry: 0, sea: 1, pool: 2 } as const;
/** Steps of a cell's height in a water word's surface. */
const SURFACE_STEPS = 1024;
export const waterWord = (kind: number, surface: number) => {
  'use gpu';
  return d.u32(kind) | (d.u32(std.max(surface, 0) * SURFACE_STEPS + 0.5) << 10);
};
/**
 * The water word of still water whose top is `top`, a whole cell of it, as the generator lays it
 * or a tile's settled water does over ground `ground` high, which water under it leaves dry.
 */
export const stillWord = (top: number, ground: number) => {
  'use gpu';
  if (top === 0 || ((top & SETTLED) !== 0 && stillOf(top) < ground + SETTLED_DRY)) return d.u32(0);
  return waterWord(std.select(d.u32(Water.pool), d.u32(Water.sea), top === SEA || (top & SETTLED_PLANE) !== 0), stillOf(top));
};
/** Whether a water word holds water. */
export const wetOf = (word: number) => {
  'use gpu';
  return (word & 3) !== Water.dry;
};
/** Whether a water word holds the sea. */
export const seaOf = (word: number) => {
  'use gpu';
  return (word & 3) === Water.sea;
};
/** The surface of the water a water word holds. */
export const surfaceOf = (word: number) => {
  'use gpu';
  return d.f32(word >>> 10) / SURFACE_STEPS;
};
/** The kind of a packed column's top cell. */
export const kindOf = tgpu.fn([d.u32], d.u32)((column) => {
  'use gpu';
  return (column >>> KIND_SHIFT) & KIND_MASK;
});


/** How dry a packed column's grass is, from 0 to 1. */
export const dryOf = tgpu.fn([d.u32], d.f32)((column) => {
  'use gpu';
  return d.f32((column >>> DRY_SHIFT) & DRY_MASK) / DRY_MASK;
});

/** A box of a tree's shape, from its foot. */
const Part = d.struct({ low: d.vec3i, size: d.vec3i });
/** How many boxes a tree's shape is made of, the trunk first: enough for the tallest fir's tiers and spike. */
export const SHAPE_BOXES = 8;
/**
 * A grove's tree's rolls, from its trunk's column: in its low two bits which way its crown leans,
 * and over them a birch's crown start, whether it grows a lobe, and on which side.
 */
export const turnOf = (trunk: d.v2i) => {
  'use gpu';
  randf.seed2(d.vec2f(std.bitShiftRight(trunk, d.vec2u(3))) + 0.25);
  const lean = d.u32(randf.sample() * 3.99);
  return lean | (d.u32(randf.sample() * 63.99) << 2);
};

/** How high a fir's lowest skirt stands over its foot. */
const PLATE_BASE = 2;
/** The radius of a fir's lowest skirt: 2 on a sapling, 3 to 5 as it grows. */
const firRadius = (tall: number) => {
  'use gpu';
  return std.clamp(d.i32(std.round(d.f32(tall) * 0.6)), 2, 5);
};
/**
 * A fir's tier `k` of a fir whose lowest skirt has `radius`: its skirt spreads `radius - k` out, and
 * its top a cell over it two less, so every skirt overhangs the top of the tier under it.
 */
const skirtOf = (radius: number, k: number) => {
  'use gpu';
  return std.max(radius - k, 1);
};
const tierTopOf = (radius: number, k: number) => {
  'use gpu';
  return std.max(radius - k - 2, 1);
};
/** Whether a fir's layer `r` out holds the cell `x`, `z` from its trunk: a diamond with its points cut. */
const firHolds = (x: number, z: number, r: number) => {
  'use gpu';
  return std.max(x, z) <= r && x + z <= r + (r >> 1);
};
const Crown = d.struct({ centre: d.vec3f, wide: d.f32, high: d.f32 });
const birchCrown = (tall: number, turn: number) => {
  'use gpu';
  const lean = d.vec2f(d.f32(turn & 1) * 2 - 1, d.f32((turn >>> 1) & 1) * 2 - 1);
  const grown = std.clamp(d.f32(tall) * 0.2, 1.2, 2.2);
  const wide = std.min(grown * 1.5, 3.6);
  const high = wide * 1.6;
  const trunk = high * 2 * (0.45 / 0.55);
  const bottom = trunk * (0.6 + 0.15 * d.f32((turn >>> 2) & 3));
  const reach = high + (trunk - bottom) / 2;
  const pushed = lean * (wide * 0.12);
  return Crown({ centre: d.vec3f(0.5 + pushed.x, bottom + reach, 0.5 + pushed.y), wide, high: reach });
};
/**
 * One birch in four grows a lobe off the side of its crown.
 */
const lobeOf = (tall: number, turn: number) => {
  'use gpu';
  const crown = birchCrown(tall, turn);
  const side = d.f32((turn >>> 7) & 1) * 2 - 1;
  const out = std.select(d.vec2f(0, side), d.vec2f(side, 0), ((turn >>> 6) & 1) === 1) * crown.wide;
  const grows = ((turn >>> 4) & 3) === 0;
  const centre = crown.centre + d.vec3f(out.x, -crown.high * 0.35, out.y);
  return Crown({ centre, wide: std.select(d.f32(0), 1.6, grows), high: std.select(d.f32(0), 1.2, grows) });
};
/** The first cell and the count of cells whose middles lie within `half` of `centre`. */
const spanOf = (centre: number, half: number) => {
  'use gpu';
  const low = d.i32(std.ceil(centre - half - 0.5));
  return d.vec2i(low, std.max(d.i32(std.floor(centre + half - 0.5)) - low + 1, 1));
};

/**
 * The kind of a tree's cell `offset` from its foot, standing on `trunk`: bark, leaf or air. A fir
 * is a cone of tiers on a trunk, each a wide skirt under a narrower top that the next skirt
 * overhangs, every skirt a diamond whose rim breaks into unequal boughs, some drooping a cell, up
 * to a two-cell spike. A birch fills its crown's boxes and the cells of its ellipsoid, a third
 * of those on its surface rolled out
 * and a few just outside rolled in, per tree and cell. Its boxes, `shapeBox`, are what `faces`
 * draws a far tree with, so a tree keeps its shape when the volume takes it over from a ring.
 */
export const treeAt = tgpu.fn([d.vec3i, Tree, d.vec2i], d.u32)((offset, tree, trunk) => {
  'use gpu';
  const centred = offset.x === 0 && offset.z === 0;
  if (tree.leaf === Kind.fir) {
    const radius = firRadius(tree.tall);
    const top = PLATE_BASE + 2 * radius + 1;
    if (centred && offset.y >= 0) return std.select(std.select(d.u32(0), tree.leaf, offset.y <= top + 2), d.u32(Kind.wood), offset.y <= top);
    const k = offset.y - PLATE_BASE;
    if (k < -1 || k > top - PLATE_BASE) return d.u32(0);
    const x = std.abs(offset.x);
    const z = std.abs(offset.z);
    randf.seed4(d.vec4f(d.vec2f(trunk), d.f32(offset.y), d.f32(offset.x * 16 + offset.z)));
    const roll = randf.sample();
    const bough = x === 0 || z === 0 || x === z;
    if ((k & 1) === 0) {
      // A skirt's rim breaks into unequal boughs: a few of its cells give way to daylight, and
      // along the axes and diagonals some boughs reach a cell past it
      const r = skirtOf(radius, k >> 1);
      const held = firHolds(x, z, r);
      if (r < 2 || firHolds(x, z, r - 1)) return std.select(d.u32(0), tree.leaf, held);
      if (!firHolds(x, z, r + 1)) return d.u32(0);
      if (held) return std.select(tree.leaf, d.u32(0), roll < 0.3);
      return std.select(d.u32(0), tree.leaf, bough && roll < 0.55);
    }
    // Between two skirts: the top of the tier under, and the tips of the skirt over that droop
    const over = skirtOf(radius, (k + 1) >> 1);
    const droops = over >= 2 && firHolds(x, z, over) && !firHolds(x, z, over - 1) && bough && roll < 0.5;
    return std.select(d.u32(0), tree.leaf, (k >= 1 && firHolds(x, z, tierTopOf(radius, (k - 1) >> 1))) || droops);
  }
  const turn = turnOf(trunk);
  const crown = birchCrown(tree.tall, turn);
  if (centred && offset.y >= 0 && d.f32(offset.y) < crown.centre.y) return d.u32(Kind.bark);
  // The crown's boxes are its body, full, as the rings draw it far off
  for (let n = 1; n <= 5; n++) {
    const part = shapeBox(tree.leaf, tree.tall, turn, n);
    if (std.all(std.ge(offset, part.low)) && std.all(std.lt(offset, part.low + part.size))) return tree.leaf;
  }
  const off = (d.vec3f(offset) + 0.5 - crown.centre) / d.vec3f(crown.wide, crown.high, crown.wide);
  const q = std.dot(off, off);
  const lobe = lobeOf(tree.tall, turn);
  const aside = (d.vec3f(offset) + 0.5 - lobe.centre) / std.max(d.vec3f(lobe.wide, lobe.high, lobe.wide), d.vec3f(1e-3));
  const inLobe = lobe.wide > 0 && std.dot(aside, aside) <= 1;
  if (q > 1.35 && !inLobe) return d.u32(0);
  randf.seed4(d.vec4f(d.vec2f(trunk), d.f32(offset.y), d.f32(offset.x * 16 + offset.z)));
  const roll = randf.sample();
  const inner = 1 - 1 / std.min(crown.wide, crown.high);
  if (q <= 1) return std.select(tree.leaf, d.u32(0), q > inner * inner && roll < 0.33);
  if (inLobe) return std.select(tree.leaf, d.u32(0), roll < 0.33);
  return std.select(d.u32(0), tree.leaf, roll < 0.15);
});

/**
 * Box `n` of a tree of `leaf`, `tall` and `turn`, an empty one past its last: a fir's trunk, then
 * one box per tier up to the spike; a birch's trunk, then its crown's hull: a narrow box, a cross of two at its widest, a narrow box over
 * them, and a birch's lobe.
 */
export const shapeBox = (leaf: number, tall: number, turn: number, n: number) => {
  'use gpu';
  let part = Part({ low: d.vec3i(), size: d.vec3i() });
  if (leaf === Kind.fir) {
    const radius = firRadius(tall);
    const tiers = radius + 1;
    const top = PLATE_BASE + 2 * radius + 1;
    const k = d.i32(n) - 1;
    if (n === 0) part = Part({ low: d.vec3i(0, 0, 0), size: d.vec3i(1, top + 1, 1) });
    if (n >= 1 && k < tiers) {
      const r = skirtOf(radius, k);
      part = Part({ low: d.vec3i(-r, PLATE_BASE + 2 * k, -r), size: d.vec3i(2 * r + 1, 2, 2 * r + 1) });
    }
    if (k === tiers) part = Part({ low: d.vec3i(0, top + 1, 0), size: d.vec3i(1, 2, 1) });
    return part;
  }
  const crown = birchCrown(tall, turn);
  const across = spanOf(crown.centre.x, crown.wide);
  const along = spanOf(crown.centre.z, crown.wide);
  const narrowX = spanOf(crown.centre.x, crown.wide * 0.7);
  const narrowZ = spanOf(crown.centre.z, crown.wide * 0.7);
  const up = spanOf(crown.centre.y, crown.high);
  const low = up.x + d.i32(std.round(d.f32(up.y) * 0.25));
  const high = up.x + d.i32(std.round(d.f32(up.y) * 0.75));
  if (n === 0) part = Part({ low: d.vec3i(0, 0, 0), size: d.vec3i(1, d.i32(std.ceil(crown.centre.y)), 1) });
  if (n === 1) part = Part({ low: d.vec3i(narrowX.x, up.x, narrowZ.x), size: d.vec3i(narrowX.y, low - up.x, narrowZ.y) });
  if (n === 2) part = Part({ low: d.vec3i(across.x, low, narrowZ.x), size: d.vec3i(across.y, high - low, narrowZ.y) });
  if (n === 3) part = Part({ low: d.vec3i(narrowX.x, low, along.x), size: d.vec3i(narrowX.y, high - low, along.y) });
  if (n === 4) part = Part({ low: d.vec3i(narrowX.x, high, narrowZ.x), size: d.vec3i(narrowX.y, up.x + up.y - high, narrowZ.y) });
  const lobe = lobeOf(tall, turn);
  if (n === 5 && lobe.wide > 0) {
    const x = spanOf(lobe.centre.x, lobe.wide * 0.65);
    const y = spanOf(lobe.centre.y, lobe.high * 0.6);
    const z = spanOf(lobe.centre.z, lobe.wide * 0.65);
    part = Part({ low: d.vec3i(x.x, y.x, z.x), size: d.vec3i(x.y, y.y, z.y) });
  }
  return part;
};
/**
 * Box `n` of a grove's tree as the coarsest ring that draws trees takes it, an empty one past its
 * last: a birch's trunk, then its crown's hull, as wide as its widest box; a fir's
 * tiers in two boxes from the ground, each as wide as its middle skirt, the upper to the spike.
 */
export const groveBox = (leaf: number, tall: number, turn: number, n: number) => {
  'use gpu';
  let part = Part({ low: d.vec3i(), size: d.vec3i() });
  if (leaf === Kind.fir) {
    const radius = firRadius(tall);
    const tiers = radius + 1;
    const split = tiers >> 1;
    const middle = PLATE_BASE + 2 * split;
    const r = skirtOf(radius, std.select(split + ((tiers - split) >> 1), split >> 1, n === 0));
    if (n === 0) part = Part({ low: d.vec3i(-r, 0, -r), size: d.vec3i(2 * r + 1, middle, 2 * r + 1) });
    if (n === 1) part = Part({ low: d.vec3i(-r, middle, -r), size: d.vec3i(2 * r + 1, PLATE_BASE + 2 * radius + 4 - middle, 2 * r + 1) });
    return part;
  }
  let low = d.vec3i(64);
  let high = d.vec3i(-64);
  for (let k = d.u32(1); k < SHAPE_BOXES; k++) {
    const box = shapeBox(leaf, tall, turn, k);
    if (box.size.y <= 0) continue;
    low = std.min(low, box.low);
    high = std.max(high, box.low + box.size);
  }
  if (n === 0) part = shapeBox(leaf, tall, turn, 0);
  if (n === 1) part = Part({ low, size: high - low });
  return part;
};
/** The tree of a packed column. */
export const treeOf = tgpu.fn([d.u32], Tree)((column) => {
  'use gpu';
  const bits = column >>> TREE_SHIFT;
  const tall = d.i32(bits & 0x7);
  return Tree({
    tall: std.select(d.i32(0), tall + 3, tall > 0),
    leaf: leafKindOf((bits >>> 3) & 0x3),
    offset: d.vec2i(d.i32((bits >>> 5) & 0x3), d.i32((bits >>> 7) & 0x3)),
    rise: d.i32(column) >> 28,
  });
});
