import { d, std, tgpu } from 'typegpu';
import { pigment } from '../pigment.ts';
import { Kind, SEA, turfy } from '../cells.ts';
import * as perlin from '../perlin.ts';
import { ALPINE, kept, SEED, STRATA, stratumOf } from './relief.ts';

/**
 * What the land is made of and how it looks: each kind's colour and roughness, turf, pebbles,
 * blades and flowers, a column's top under the cover it grows, and the look a map cell keeps from afar.
 */

/** The thick lawn grows on turf this many cells around the eye. */
export const LAWN = 14;

/** How thick the grass of a cell grows, around 0.15 to 1.35: a slow noise of clumps. */
export const clumpOf = (cell: d.v2f) => {
  'use gpu';
  return perlin.sample(cell * 0.13) * 0.6 + 0.75;
};

/** Linear colour and roughness by `Kind` (modulated per-texel by relief in `material.ts` so crevices stay matte and rock ridges catch subtle raking light). */
const MATERIALS = [
  [d.vec3f(), 1],
  [d.vec3f(0.2, 0.115, 0.065), 0.9],
  [d.vec3f(0.22, 0.2, 0.175), 0.78],
  [d.vec3f(0.46, 0.37, 0.23), 0.88],
  [d.vec3f(0.06, 0.135, 0.03), 0.88],
  [d.vec3f(1, 0.55, 0.2), 0.6],
  [d.vec3f(0.07, 0.045, 0.03), 0.82],
  [d.vec3f(0.035, 0.115, 0.025), 0.84],
  [d.vec3f(0.7, 0.72, 0.8), 0.55],
  [d.vec3f(0.025, 0.095, 0.04), 0.84],
  [d.vec3f(0.11, 0.19, 0.035), 0.84],
  [d.vec3f(0.3, 0.095, 0.025), 0.84],
  [d.vec3f(0.52, 0.5, 0.45), 0.82],
  // Ash is matte, so burnt land reads dark under a bright sky
  [d.vec3f(0.06, 0.055, 0.06), 0.92],
  [d.vec3f(0.34, 0.115, 0.05), 0.8],
  [d.vec3f(0.42, 0.56, 0.64), 0.06],
  [d.vec3f(0.028, 0.024, 0.022), 0.84],
  [d.vec3f(0.11, 0.085, 0.06), 0.82],
  [d.vec3f(0.14, 0.13, 0.11), 0.82],
  [d.vec3f(0.2, 0.145, 0.085), 0.82],
  [d.vec3f(0.15, 0.25, 0.05), 0.84],
  [d.vec3f(0.069), 0.88],
  // A wood's litter, moss, coarse dirt and gravel
  [d.vec3f(0.042, 0.025, 0.008), 0.92],
  [d.vec3f(0.045, 0.085, 0.022), 0.9],
  [d.vec3f(0.15, 0.1, 0.062), 0.9],
  [d.vec3f(0.2, 0.19, 0.17), 0.84],
  // A spring's wet pale stone and a drain's forged gunmetal iron
  [d.vec3f(0.38, 0.44, 0.47), 0.2],
  [d.vec3f(0.24, 0.27, 0.31), 0.16],
  // Configurable sleek stained glass, architectural metal (gold/iron/chrome/copper), and living volcanic magma
  [d.vec3f(0.58, 0.58, 0.60), 0.06],
  [d.vec3f(0.82, 0.56, 0.16), 0.19],
  [d.vec3f(0.82, 0.26, 0.04), 0.9],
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

/** The forest floor under and between crowns: dark moss that sits with the canopy. */
export const FLOOR = d.vec3f(0.03, 0.05, 0.02);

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
