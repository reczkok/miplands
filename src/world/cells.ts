import { d, tgpu } from 'typegpu';

/** The sea's surface: a column lower than this stands in water. */
export const SEA = 40;
/** The water sits below a sea-level block's top, leaving a lip at the shore. */
export const DRAFT = 0.15;
export const LEVEL = SEA - DRAFT;
/** Columns end below this height, within their 11 bits: the tallest peaks stand some 1,500 cells over the sea. */
export const CEILING = 2040;
/** The world's lowest storeys, up to this height, are bedrock: nothing digs, blasts or places into them. */
export const BEDROCK = 1;
/** The view's near plane on the ground, the nearest it comes. */
export const NEAR = 0.15;
/** The side of the volume of cells kept around the player, in cells. */
export const VOLUME = 128;
/** The volume's height in cells, up from a floor that follows the eye. */
export const STOREYS = 128;

/** What a cell is made of. Keys 1 to 9 place the hotbar's, as `KINDS` in cubes.ts lists them. */
export const Kind = {
  air: 0,
  soil: 1,
  stone: 2,
  sand: 3,
  grass: 4,
  lamp: 5,
  wood: 6,
  leaf: 7,
  snow: 8,
  fir: 9,
  birch: 10,
  rust: 11,
  bark: 12,
  /** The dark rock of a volcano's cone and crater. */
  ash: 13,
  /** The banded red rock of mesas and canyon walls. */
  clay: 14,
  /** Clear leaded architectural glass: transparent to sight, sunlight, sky, and GI. */
  glass: 15,
  /** The rough dark rock lava cools into. */
  basalt: 16,
  /** A recipe oak's grey-brown bark. */
  oakBark: 17,
  /** A jungle giant's pale grey bark. */
  giantBark: 18,
  /** A palm's ringed tan bark. */
  palmBark: 19,
  /** A palm's fronds: a lighter, yellower green than a fir's. */
  frond: 20,
  /** The dark rock at the bottom of the world, under every column. */
  bedrock: 21,
  /** A wood's floor: dark earth under fallen leaves and needles. */
  podzol: 22,
  /** A carpet of moss in damp shade. */
  moss: 23,
  /** Coarse dirt strewn with stones, on open slopes. */
  coarse: 24,
  /** Loose grey stones, on steeper slopes. */
  gravel: 25,
  /** A wet pale stone that wells water over it while it stands. */
  spring: 26,
  /** A dark grate that draws down the water over it while it stands. */
  drain: 27,
  /** Ruby-amber cathedral stained glass: transparent and tints sunlight, sky, and GI passing through it. */
  stained: 28,
  /** Polished gilded gold: true PBR metal catching crisp highlights and world reflections. */
  gold: 29,
  /** Crusted molten volcanic magma: living animated lava pouring fiery multi-bounce GI. */
  magma: 30,
} as const;
/** A class of kinds the land, the faces and the tools treat alike. */
type Trait = 'woody' | 'barky' | 'leafy' | 'turfy' | 'floored' | 'layered' | 'rocky' | 'welling' | 'glassy' | 'metallic' | 'luminous';
/**
 * Each kind's classes, by name, so that a kind's number never decides its class. Woody kinds are a
 * tree's: wood, bark and leaves; barky ones a recipe tree's bark, which wraps its wood on every
 * side; leafy ones leaves, which let some of the sky through. Turfy ground grows turf or trees,
 * floored ground is the soft litter, moss, dirt and gravel woods and slopes lay, layered ground
 * shows soil and then stone down a ring's side, rocky ground is the land's bare rocks besides
 * stone, and welling kinds pour while they stand.
 */
export const TRAITS: { readonly [K in keyof typeof Kind]: readonly Trait[] } = {
  air: [],
  soil: ['layered'],
  stone: ['layered'],
  sand: ['layered'],
  grass: ['turfy', 'layered'],
  lamp: [],
  wood: ['woody'],
  leaf: ['woody', 'leafy'],
  snow: ['layered'],
  fir: ['woody', 'leafy'],
  birch: ['woody', 'leafy'],
  rust: ['woody', 'leafy'],
  bark: ['woody'],
  ash: ['rocky'],
  clay: ['rocky'],
  glass: ['glassy'],
  basalt: ['rocky'],
  oakBark: ['woody', 'barky'],
  giantBark: ['woody', 'barky'],
  palmBark: ['woody', 'barky'],
  frond: ['woody', 'leafy'],
  bedrock: [],
  podzol: ['turfy', 'floored', 'layered'],
  moss: ['turfy', 'floored', 'layered'],
  coarse: ['turfy', 'floored', 'layered'],
  gravel: ['floored', 'layered'],
  spring: ['welling'],
  drain: ['welling'],
  stained: ['glassy'],
  gold: ['metallic'],
  magma: ['luminous'],
};
/** The kinds with `trait`, a bit to a kind: 5-bit kinds fit one word. */
const maskOf = (trait: Trait) =>
  tgpu.const(d.u32, (Object.keys(TRAITS) as (keyof typeof Kind)[]).reduce((mask, name) => (TRAITS[name].includes(trait) ? mask | (1 << Kind[name]) : mask), 0) >>> 0);
const WOODY = maskOf('woody');
const BARKY = maskOf('barky');
const LEAFY = maskOf('leafy');
const TURFY = maskOf('turfy');
const FLOORED = maskOf('floored');
const LAYERED = maskOf('layered');
const ROCKY = maskOf('rocky');
const WELLING = maskOf('welling');
const GLASSY = maskOf('glassy');
const METALLIC = maskOf('metallic');
const LUMINOUS = maskOf('luminous');
/** Whether a kind is a tree's: its wood, bark or leaves. */
export const woody = (kind: number) => {
  'use gpu';
  return ((WOODY.$ >>> kind) & 1) !== 0;
};
/** Whether a kind is a recipe tree's bark, which wraps its wood on every side, its ends too. */
export const barky = (kind: number) => {
  'use gpu';
  return ((BARKY.$ >>> kind) & 1) !== 0;
};
/** Whether a kind is leaves, which let some of the sky through. */
export const leafy = (kind: number) => {
  'use gpu';
  return ((LEAFY.$ >>> kind) & 1) !== 0;
};
/** Whether a kind is ground that grows turf or trees: grass, and the floors and dirt that vary it. */
export const turfy = (kind: number) => {
  'use gpu';
  return ((TURFY.$ >>> kind) & 1) !== 0;
};
/** Whether a kind is one of the soft grounds woods and slopes lay: litter, moss, coarse dirt and gravel. */
export const floored = (kind: number) => {
  'use gpu';
  return ((FLOORED.$ >>> kind) & 1) !== 0;
};
/** Whether a kind is ground that shows soil and then stone under it down a ring's side. */
export const layered = (kind: number) => {
  'use gpu';
  return ((LAYERED.$ >>> kind) & 1) !== 0;
};
/** Whether a kind is one of the land's bare rocks besides stone: ash, clay, glass and basalt. */
export const rocky = (kind: number) => {
  'use gpu';
  return ((ROCKY.$ >>> kind) & 1) !== 0;
};
/** Whether a kind is a spring or a drain, which pours while it stands. */
export const welling = (kind: number) => {
  'use gpu';
  return ((WELLING.$ >>> kind) & 1) !== 0;
};
/** Whether a kind is transparent architectural glass (clear or stained). */
export const glassy = (kind: number) => {
  'use gpu';
  return ((GLASSY.$ >>> kind) & 1) !== 0;
};
/** Whether a kind is a polished PBR metal conductor. */
export const metallic = (kind: number) => {
  'use gpu';
  return ((METALLIC.$ >>> kind) & 1) !== 0;
};
/** Whether a kind is an area-emissive luminous volcanic magma block. */
export const luminous = (kind: number) => {
  'use gpu';
  return ((LUMINOUS.$ >>> kind) & 1) !== 0;
};
/** The kind a brush lays for a kind: stone for a spring or a drain, which only stand one at a time. */
export const laidOf = (kind: number) => (welling(kind) ? Kind.stone : kind);

/** The leaves a grove's tree grows, as a column's tree holds them in 2 bits: their place here. */
export const GROVE_LEAVES = [Kind.leaf, Kind.fir, Kind.birch, Kind.rust] as const;
const LEAF_KINDS = tgpu.const(d.arrayOf(d.u32, GROVE_LEAVES.length), [...GROVE_LEAVES]);
const LEAF_PLACES = tgpu.const(
  d.arrayOf(d.u32, 32),
  Array.from({ length: 32 }, (_, kind) => Math.max(0, GROVE_LEAVES.indexOf(kind as (typeof GROVE_LEAVES)[number]))),
);
/** The place in `GROVE_LEAVES` of a grove tree's leaves, `kind`. */
export const leafPlaceOf = (kind: number) => {
  'use gpu';
  return LEAF_PLACES.$[kind];
};
/** The grove tree's leaves at `place` in `GROVE_LEAVES`. */
export const leafKindOf = (place: number) => {
  'use gpu';
  return LEAF_KINDS.$[place];
};

/**
 * A word of the volume packs four cells' kinds along x, a byte each from the lowest: the cell
 * `cell` of the volume sits in word `cell >>> 2` at `cell & 3`.
 */
export const kindInWord = (word: number, at: number) => {
  'use gpu';
  return (word >>> (d.u32(at) * 8)) & 0xff;
};
/** The word of four cells `word` with its cell at `at` made `kind`. */
export const withKindInWord = (word: number, at: number, kind: number) => {
  'use gpu';
  const shift = d.u32(at) * 8;
  return (word & ~(d.u32(0xff) << shift)) | (d.u32(kind) << shift);
};

/**
 * A column packs its top's height in 11 bits, its surface kind in 5, its grass's dryness in 3 and
 * the tree standing in it in 13.
 */
export const HEIGHT_MASK = 0x7ff;
export const KIND_SHIFT = 11;
export const KIND_MASK = 0x1f;
export const DRY_SHIFT = 16;
export const DRY_MASK = 0x7;
export const TREE_SHIFT = 19;
