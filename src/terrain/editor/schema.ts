import { d, std } from 'typegpu';
import { SIDE } from '../../world/bricks.ts';
import { HEIGHT_MASK, LEVEL, SEA } from '../../world/cells.ts';
import { settledIn } from '../../water/pools.ts';
import { type Editing, SPAN } from '../terrain.ts';

/** A column of bricks not opened, a tile with no derived columns, and a tile holding no water of its own. */
export const SHUT = 0xffffffff;
/** A tile's columns, and the threads of a kernel that takes a tile a workgroup. */
export const COLUMNS = SIDE * SIDE;
/** A tile's cells at level 1, the most a lay job reduces. */
export const REDUCED = (SIDE / 2) * (SIDE / 2);
/**
 * The most columns a pass of the editor's generator gives its kernel, as `gen.ts` writes them into
 * the pool: as many as the lays ask for, a cell of level 1 for each of a frame's jobs, the most of
 * any kernel's.
 */
export const GENERATED = (1 << 13) * REDUCED;

/**
 * A derived column is a map word, its top and kind, with a bit set where the edits changed it,
 * the generated top in it, and the depth of a pond the generator lays over that top.
 */
export const EDITED = 0x80000000;
export const BASE_SHIFT = 16;
export const POND_SHIFT = 27;
/** The generated top of a derived column. */
export const baseOf = (column: number) => {
  'use gpu';
  return (column >>> BASE_SHIFT) & HEIGHT_MASK;
};
/** The top of the still water the generator laid over a derived column, as `columnAt` gives it, or 0. */
export const stillTop = (column: number) => {
  'use gpu';
  const base = baseOf(column);
  const pond = (column >>> POND_SHIFT) & 0xf;
  return std.select(std.select(d.u32(0), d.u32(SEA), base < SEA), base + pond, pond > 0);
};

/** Water this near the sea's surface is the sea's. */
const SEA_NEAR = 0.05;
/** How far under the sea's surface a drained sea-level lake still draws as the sea. */
export const LOWERED = 3;
/** Whether water over a column at `surface` is the sea's. */
export const seaAt = (surface: number) => {
  'use gpu';
  return std.abs(surface - LEVEL) < SEA_NEAR;
};
/** Whether still water at `surface` stands where a sea-level lake's does: at the sea's surface or drained up to `LOWERED` under it. */
export const seaBand = (surface: number) => {
  'use gpu';
  return surface > LEVEL - LOWERED && surface < LEVEL + SEA_NEAR;
};

/** Whether a cell lies on a level's map. */
export const onMap = (cell: d.v2i) => {
  'use gpu';
  return std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(SPAN)));
};
/** A cell's word among the levels' maps. */
export const mapIndex = (level: number, cell: d.v2i) => {
  'use gpu';
  return d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x);
};

/**
 * A place laid over a level's map, a tile or a cell wider than a tile from its least column, with
 * its tiles' slots from `list` in the lay lists. `level` carries `WATER_ONLY` when only its
 * places' water changed: it lays the water alone and leaves the land as the last lay left it.
 */
export const LayJob = d.struct({ least: d.vec2i, level: d.u32, list: d.u32 });
export const WATER_ONLY = 1 << 8;
/** A place to lay over a level's map: a tile, or a cell wider than a tile, by its least column. */
export interface Lay {
  level: number;
  x: number;
  z: number;
  water: boolean;
}

/** The word each field of a struct starts at, for jobs written into typed arrays. */
export const fieldsOf = <T extends Record<string, d.AnyWgslData>>(schema: d.WgslStruct<T>) =>
  Object.fromEntries(Object.keys(schema.propTypes).map((key) => [key, d.memoryLayoutOf(schema, (value) => (value as Record<string, unknown>)[key]).offset / 4])) as Record<keyof T, number>;

/** What the editor's parts read: the terrain's `Editing`, its settled tiles, and where level 0's base holds the land. */
export interface Context extends Editing {
  readonly settled: ReturnType<typeof settledIn>;
  /**
   * Whether the columns from `corner`, `size` a side, lie inside level 0's map short of its edge
   * columns, which shape against themselves: there `landAt` holds what the generator and shaping
   * give, and a kernel reads it in place of calling the generator.
   */
  readonly inBase: (corner: d.v2i, size: number) => boolean;
}

export function contextOf(editing: Editing): Context {
  const { where } = editing;
  const inBase = (corner: d.v2i, size: number) => {
    'use gpu';
    const at = corner - where.$.levels[0].xy;
    return std.all(std.ge(at, d.vec2i(1))) && std.all(std.lt(at + size, d.vec2i(SPAN - 1)));
  };
  return { ...editing, settled: settledIn(editing.pools), inBase };
}
