/** The sea's surface: a column lower than this stands in water. */
export const SEA = 40;
/** Columns end below this height: the tallest peaks stand some 260 cells over the sea. */
export const CEILING = 320;
/** The side of the volume of cells kept around the player, in cells. */
export const VOLUME = 128;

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
} as const;

/**
 * A column packs its top's height in 9 bits, its surface kind in 4, its grass's dryness in 5 and
 * the tree standing in it in 14.
 */
export const HEIGHT_MASK = 0x1ff;
export const KIND_SHIFT = 9;
export const DRY_SHIFT = 13;
export const TREE_SHIFT = 18;
