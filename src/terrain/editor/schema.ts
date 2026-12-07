import { d, std } from 'typegpu';
import { SIDE } from '../../world/bricks.ts';
import { HEIGHT_MASK, LEVEL, SEA } from '../../world/cells.ts';
import { settledIn } from '../../water/pools.ts';
import { type Editing, SPAN } from '../terrain.ts';

/** Missing opening, derived slot or private water slot */
export const SHUT = 0xffffffff;
/** Tile columns and lanes per tile workgroup */
export const COLUMNS = SIDE * SIDE;
/** Maximum output cells for one reduced tile, at level 1 */
export const REDUCED = (SIDE / 2) * (SIDE / 2);
/** Reserve room for every lay job to request its full level-1 footprint */
export const GENERATED = (1 << 13) * REDUCED;

/** The low fields hold the edited top and kind. Preserve the generated top and pond depth for water */
export const EDITED = 0x80000000;
export const BASE_SHIFT = 16;
export const POND_SHIFT = 27;
export const baseOf = (column: number) => {
  'use gpu';
  return (column >>> BASE_SHIFT) & HEIGHT_MASK;
};
/** Generated still-water surface, encoded as in columnAt. Zero means dry */
export const stillTop = (column: number) => {
  'use gpu';
  const base = baseOf(column);
  const pond = (column >>> POND_SHIFT) & 0xf;
  return std.select(std.select(d.u32(0), SEA, base < SEA), base + pond, pond > 0);
};

/** Tolerance around sea level, in cells */
const SEA_NEAR = 0.05;
/** Maximum drawdown for a lake still rendered as sea */
export const LOWERED = 3;
export const seaAt = (surface: number) => {
  'use gpu';
  return std.abs(surface - LEVEL) < SEA_NEAR;
};
/** Includes drained lakes within LOWERED cells of sea level */
export const seaBand = (surface: number) => {
  'use gpu';
  return surface > LEVEL - LOWERED && surface < LEVEL + SEA_NEAR;
};

export const onMap = (cell: d.v2i) => {
  'use gpu';
  return std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(SPAN)));
};
export const mapIndex = (level: number, cell: d.v2i) => {
  'use gpu';
  return d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x);
};

/** A job covers one tile or one coarser map cell. WATER_ONLY preserves the last land result */
export const LayJob = d.struct({ least: d.vec2i, level: d.u32, list: d.u32 });
export const WATER_ONLY = 1 << 8;
export interface Lay {
  level: number;
  x: number;
  z: number;
  water: boolean;
}

/** Offsets in 32-bit words for writing GPU structs from typed arrays */
export const fieldsOf = <T extends Record<string, d.AnyWgslData>>(schema: d.WgslStruct<T>) =>
  Object.fromEntries(
    Object.keys(schema.propTypes).map((key) => [
      key,
      d.memoryLayoutOf(schema, (value) => (value as Record<string, unknown>)[key]).offset / 4,
    ]),
  ) as Record<keyof T, number>;

export interface Context extends Editing {
  readonly settled: ReturnType<typeof settledIn>;
  /** Exclude map edges because shaping clamps their neighbours. Inside, level 0 can replace generation */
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
