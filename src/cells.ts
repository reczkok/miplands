/** Whether a kind is a tree's: its wood, bark or leaves. */
export const woody = (kind: number) => {
  'use gpu';
  return kind === Kind.wood || kind === Kind.leaf || (kind >= Kind.fir && kind <= Kind.bark) || barky(kind) || kind === Kind.frond;
};
/** Whether a kind is a recipe tree's bark, which wraps its wood on every side, its ends too. */
export const barky = (kind: number) => {
  'use gpu';
  return kind >= Kind.oakBark && kind <= Kind.palmBark;
};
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
  /** The black glass lava sets to where water quenches it. */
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
} as const;
/** Whether a kind is a spring or a drain, which pours while it stands. */
export const welling = (kind: number) => kind === Kind.spring || kind === Kind.drain;
/** The kind a heap or a brush lays for a kind: stone for a spring or a drain, which only stand one at a time. */
export const laidOf = (kind: number) => (welling(kind) ? Kind.stone : kind);

/** Whether a kind is ground that grows turf or trees: grass, and the floors and dirt that vary it. */
export const turfy = (kind: number) => {
  'use gpu';
  return kind === Kind.grass || (kind >= Kind.podzol && kind <= Kind.coarse);
};
/** Whether a kind is one of the soft grounds woods and slopes lay: litter, moss, coarse dirt and gravel. */
export const floored = (kind: number) => {
  'use gpu';
  return kind >= Kind.podzol && kind <= Kind.gravel;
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
