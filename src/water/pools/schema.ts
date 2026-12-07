import { d } from 'typegpu';
import { SIDE } from '../../world/bricks.ts';
import { CEILING, Kind, VOLUME, woody } from '../../world/cells.ts';
import { WATER } from '../../app/reach.ts';

export const POOLS = 8192;
export const RESTS = POOLS * SIDE * SIDE;
export const SKY = 1e6;
export const RECORD = 12;
export const AWAKE = 512 * WATER;
export const WINDOW_TILES = (VOLUME / SIDE) ** 2;
export const WINDOW_SPACES = 65536;
export const BED_REPORTS = 512;
export const BED_DEFERRED = 1;
export const BED_PUBLISHED = 2;

/** Departure reports pack wet and discard flags below the retained page count */
export const DEPARTED = { wet: 1, discarded: 2 } as const;
export const DEPARTED_PAGES_SHIFT = 2;

export const COLUMNS = SIDE * SIDE;
export const PAGE_SHIFT = 9;
export const PAGE_RECORDS = 1 << PAGE_SHIFT;
/** Pages the window may hold: a column table for each tile, and its spaces' records rounded up to pages */
export const WINDOW_PAGES = WINDOW_TILES + Math.ceil(WINDOW_SPACES / PAGE_RECORDS);
export const LOGICAL_SHIFT = 18;
export const LOGICAL_MASK = (1 << LOGICAL_SHIFT) - 1;
/** A full tile is addressable even if it occupies nearly all of the store */
const MAX_TILE_PAGES = Math.ceil((COLUMNS * (CEILING / 2)) / PAGE_RECORDS);
export const LINKS = 1 + 2 * COLUMNS;
export const HEADER = LINKS + Math.ceil((MAX_TILE_PAGES - 1) / 2);
export const PAGE_WORDS = HEADER + PAGE_RECORDS * RECORD;
/** The page arena, directories and free lists share a 15 MiB budget */
export const RECORD_PAGES = Math.floor(((15 * 1024 * 1024) / 4 - POOLS) / (PAGE_WORDS + 2));

/** Where the free-page stack, the retired anchors and the pages start among the pools' `words` */
export const FREE = POOLS;
export const RETIRED = FREE + RECORD_PAGES;
export const ARENA = RETIRED + RECORD_PAGES;

export const pagesFor = (bound: number) => Math.ceil(bound / PAGE_RECORDS);

export const pageAt = (page: number) => {
  'use gpu';
  return ARENA + (page - 1) * PAGE_WORDS;
};

export const openToWater = (kind: number) => {
  'use gpu';
  return kind === Kind.air || woody(kind);
};

export const packFloors = (even: number, odd: number) => {
  'use gpu';
  return d.u32(even) | (d.u32(odd) << 16);
};

/**
 * After a tile releases its slot, level and volume describe its settled water. A lake value of 1
 * covers the whole tile. Values from 2 index the column masks with an offset of 2
 */
export const TileWater = d.struct({ key: d.u32, level: d.f32, volume: d.f32, state: d.u32, lake: d.u32 });
/** Above the state flags, four bits mark connections in +x, -x, +z, -z order */
export const SETTLE = { settled: 1, plane: 2, lake: 4 } as const;
export const SIDES_SHIFT = 3;

/** A square of up to SETTLED_SIDE tiles per side maps to distinct initial buckets */
export const SETTLED_SIDE = 128;
export const SETTLED_ENTRIES = SETTLED_SIDE * SETTLED_SIDE;
/** The most tiles of a lake that hold another body's water in some of their columns, whose masks the pools keep */
export const LAKE_MASKS = 512;
export const SETTLED_PROBES = 32;
/** Both signed 16-bit coordinates fit in the key. A zero key is valid when state is nonzero */
export const settledKeyOf = (bx: number, bz: number) => {
  'use gpu';
  return (((bx & 0xffff) << 16) | (bz & 0xffff)) ^ 0x80008000;
};
export const settledEntryOf = (bx: number, bz: number) => {
  'use gpu';
  return ((bx & (SETTLED_SIDE - 1)) * SETTLED_SIDE) | (bz & (SETTLED_SIDE - 1));
};

export const LeaseDirectory = d.struct({
  count: d.u32,
  /** Sorted by tile x then z. Each entry holds those coordinates, the slot and the awake index. */
  tiles: d.arrayOf(d.vec4i, POOLS),
});

export const PoolData = d.struct({
  depths: d.arrayOf(d.f32, 2 * RESTS),
  /** Cut stores the free count at the first refusal since settlement, or -1 */
  heap: d.struct({ free: d.atomic(d.i32), retired: d.atomic(d.u32), refused: d.atomic(d.u32), cut: d.atomic(d.i32) }),
  /** The resident bed generation and the most recent attempt, with success in its low bit */
  status: d.arrayOf(d.vec2u, AWAKE),
  reports: d.arrayOf(d.vec2u, BED_REPORTS),
  written: d.arrayOf(d.u32, POOLS),
  geometry: d.arrayOf(d.u32, POOLS),
  confirmed: d.arrayOf(d.vec2u, POOLS),
  words: d.arrayOf(d.u32, ARENA + PAGE_WORDS * RECORD_PAGES),
  /** Adjacent ground heights, the even column in the low 16 bits */
  floors: d.arrayOf(d.u32, RESTS / 2),
  directory: LeaseDirectory,
  settled: d.arrayOf(TileWater, SETTLED_ENTRIES),
  /** A lake's water banked since it began, in `lakes.BANKED` units, wrapping: what crossed its faces into it, then what tiles joining it held */
  banked: d.arrayOf(d.atomic(d.u32), 2),
  /** One bit per column, x fastest, for tiles shared with another body of water */
  masks: d.arrayOf(d.u32, LAKE_MASKS * 8),
  /** The lake's tiles, open-addressed by `settledKeyOf` (0 = empty) starting at `settledEntryOf` */
  members: d.arrayOf(d.u32, SETTLED_ENTRIES),
});

export const MASKS_AT = d.memoryLayoutOf(PoolData, (pools) => pools.masks).offset;
export const MEMBERS_AT = d.memoryLayoutOf(PoolData, (pools) => pools.members).offset;
