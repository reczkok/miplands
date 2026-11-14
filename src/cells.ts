/** Whether a kind is a tree's: its wood, bark or leaves. */
export const woody = (kind: number) => {
  'use gpu';
  return kind === Kind.wood || kind === Kind.leaf || (kind >= Kind.fir && kind <= Kind.bark);
};
/** The sea's surface: a column lower than this stands in water. */
export const SEA = 40;
/** Columns end below this height, within their 11 bits: the tallest peaks stand some 1,500 cells over the sea. */
export const CEILING = 2040;
/** The view's near plane on the ground, the nearest it comes. */
export const NEAR = 0.15;
/** The side of the volume of cells kept around the player, in cells. */
export const VOLUME = 128;
/** The volume's height in cells, up from a floor that follows the eye. */
export const STOREYS = 128;

/** What a cell is made of. Keys 1 to 7 place the first seven. */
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
  /**
   * A raised pond's still surface, on a level's map alone: the volume holds the ground under it
   * and the fluid the water.
   */
  water: 17,
} as const;

/**
 * A column packs its top's height in 11 bits, its surface kind in 5, its grass's dryness in 3 and
 * the tree standing in it in 13, or for a pond's surface the pond's depth from the tree's fourth.
 */
export const HEIGHT_MASK = 0x7ff;
export const KIND_SHIFT = 11;
export const KIND_MASK = 0x1f;
export const DRY_SHIFT = 16;
export const DRY_MASK = 0x7;
export const TREE_SHIFT = 19;
