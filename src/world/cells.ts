import { d, tgpu } from 'typegpu';

/** Columns below this height stand in water */
export const SEA = 40;
/** Water sits below a sea-level block's top, leaving a lip at the shore */
export const DRAFT = 0.15;
export const LEVEL = SEA - DRAFT;
/** Exclusive column height limit within 11 bits. The tallest peaks reach about 1,500 cells above the sea */
export const CEILING = 2040;
/** Storeys below this height are bedrock that no tool can dig, blast or place into */
export const BEDROCK = 1;
/** Near plane distance at ground level */
export const NEAR = 0.15;
/** Horizontal size of the cell volume kept around the player */
export const VOLUME = 128;
/** Volume height above a floor that follows the eye */
export const STOREYS = 128;

/** Keys 1 to 9 place the hotbar kinds listed by `KINDS` in cubes.ts */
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
  /** Volcano cone and crater rock */
  ash: 13,
  /** Banded red rock of mesas and canyon walls */
  clay: 14,
  /** Clear glass, transparent to sight, sunlight, sky and GI */
  glass: 15,
  /** Cooled lava */
  basalt: 16,
  oakBark: 17,
  giantBark: 18,
  palmBark: 19,
  frond: 20,
  bedrock: 21,
  /** Forest floor litter */
  podzol: 22,
  moss: 23,
  coarse: 24,
  gravel: 25,
  /** Emits water while it stands */
  spring: 26,
  /** Drains water above it while it stands */
  drain: 27,
  /** Transparent glass that tints sunlight, sky and GI passing through */
  stained: 28,
  /** PBR metal with world reflections */
  gold: 29,
  /** Animated emissive lava that feeds GI */
  magma: 30,
} as const;

type Trait = 'woody' | 'barky' | 'leafy' | 'turfy' | 'floored' | 'layered' | 'rocky' | 'welling' | 'glassy' | 'metallic' | 'luminous';
/** Traits are listed by name so a kind's numeric id never decides its class */
const TRAITS: { readonly [K in keyof typeof Kind]: readonly Trait[] } = {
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

/** One bit per kind. 5-bit kind ids fit in one word */
const maskOf = (trait: Trait) =>
  tgpu.const(
    d.u32,
    (Object.keys(TRAITS) as (keyof typeof Kind)[]).reduce(
      (mask, name) => (TRAITS[name].includes(trait) ? mask | (1 << Kind[name]) : mask),
      0,
    ) >>> 0,
  );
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

/** Tree wood, bark or leaves */
export const woody = (kind: number) => {
  'use gpu';
  return ((WOODY.$ >>> kind) & 1) !== 0;
};
/** Recipe-tree bark, which wraps its wood on every side including the ends */
export const barky = (kind: number) => {
  'use gpu';
  return ((BARKY.$ >>> kind) & 1) !== 0;
};
/** Leaves let some sky through */
export const leafy = (kind: number) => {
  'use gpu';
  return ((LEAFY.$ >>> kind) & 1) !== 0;
};
/** Ground that grows turf or trees */
export const turfy = (kind: number) => {
  'use gpu';
  return ((TURFY.$ >>> kind) & 1) !== 0;
};
export const floored = (kind: number) => {
  'use gpu';
  return ((FLOORED.$ >>> kind) & 1) !== 0;
};
/** Ground that shows soil, then stone, down a ring's side */
export const layered = (kind: number) => {
  'use gpu';
  return ((LAYERED.$ >>> kind) & 1) !== 0;
};
/** Bare rock other than stone */
export const rocky = (kind: number) => {
  'use gpu';
  return ((ROCKY.$ >>> kind) & 1) !== 0;
};
export const welling = (kind: number) => {
  'use gpu';
  return ((WELLING.$ >>> kind) & 1) !== 0;
};
export const glassy = (kind: number) => {
  'use gpu';
  return ((GLASSY.$ >>> kind) & 1) !== 0;
};
export const metallic = (kind: number) => {
  'use gpu';
  return ((METALLIC.$ >>> kind) & 1) !== 0;
};
export const luminous = (kind: number) => {
  'use gpu';
  return ((LUMINOUS.$ >>> kind) & 1) !== 0;
};
/** Brushes lay stone for springs and drains, which are placed one at a time */
export const laidOf = (kind: number) => (welling(kind) ? Kind.stone : kind);

/** A column's tree stores its leaf kind as a 2-bit index into this list */
export const GROVE_LEAVES = [Kind.leaf, Kind.fir, Kind.birch, Kind.rust] as const;
const LEAF_KINDS = tgpu.const(d.arrayOf(d.u32, GROVE_LEAVES.length), [...GROVE_LEAVES]);
const LEAF_PLACES = tgpu.const(
  d.arrayOf(d.u32, 32),
  Array.from({ length: 32 }, (_, kind) => Math.max(0, GROVE_LEAVES.indexOf(kind as (typeof GROVE_LEAVES)[number]))),
);
export const leafPlaceOf = (kind: number) => {
  'use gpu';
  return LEAF_PLACES.$[kind];
};
export const leafKindOf = (place: number) => {
  'use gpu';
  return LEAF_KINDS.$[place];
};

/** Volume words pack four x-adjacent kinds a byte each, low first: cell `c` is word `c >>> 2`, byte `c & 3` */
export const kindInWord = (word: number, at: number) => {
  'use gpu';
  return (word >>> (d.u32(at) * 8)) & 0xff;
};
export const withKindInWord = (word: number, at: number, kind: number) => {
  'use gpu';
  const shift = d.u32(at) * 8;
  return (word & ~(d.u32(0xff) << shift)) | (d.u32(kind) << shift);
};

/** Column layout: 11-bit top height, 5-bit surface kind, 3-bit grass dryness, 13-bit tree */
export const HEIGHT_MASK = 0x7ff;
export const KIND_SHIFT = 11;
export const KIND_MASK = 0x1f;
export const DRY_SHIFT = 16;
export const DRY_MASK = 0x7;
export const TREE_SHIFT = 19;
