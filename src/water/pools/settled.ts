import { d, std, type TgpuMutable } from 'typegpu';
import { SIDE, SIDE_SHIFT } from '../../world/bricks.ts';
import { SEA } from '../../world/cells.ts';
import { heightOf, settledTop } from '../../world/land.ts';
import { type PoolData, SETTLE, SETTLED_ENTRIES, SETTLED_PROBES, SETTLED_SIDE, SIDES_SHIFT, TileWater } from './schema.ts';

/**
 * The settled tiles' lookups over a view of the pools: the entry of the tile `tile`, its `state` 0
 * where it holds none; whether the tile `tile` is the lake's; whether the column `cell` of a lake's tile whose `lake` word is `lake`
 * holds another body's water; and the still top over `cell`, the generator's `generated` or its
 * tile's settled water's, as `land.settledTop` packs it, the generator's where it holds another body's.
 */
export const settledIn = (pools: TgpuMutable<typeof PoolData>) => {
  const at = (tile: d.v2i) => {
    'use gpu';
    const key = (((d.u32(tile.x) & 0xffff) << 16) | (d.u32(tile.y) & 0xffff)) ^ 0x80008000;
    let entry = ((d.u32(tile.x) & (SETTLED_SIDE - 1)) * SETTLED_SIDE) | (d.u32(tile.y) & (SETTLED_SIDE - 1));
    // Only a matching occupied record is read whole; empty entries hold state 0
    for (let n = 0; n < SETTLED_PROBES; n++) {
      if (pools.$.settled[entry].state === 0) break;
      if (pools.$.settled[entry].key === key) return TileWater(pools.$.settled[entry]);
      entry = (entry + 1) & (SETTLED_ENTRIES - 1);
    }
    return TileWater();
  };
  const member = (tile: d.v2i) => {
    'use gpu';
    const raw = (((d.u32(tile.x) & 0xffff) << 16) | (d.u32(tile.y) & 0xffff)) ^ 0x80008000;
    const key = std.select(raw, d.u32(1), raw === 0);
    let entry = ((d.u32(tile.x) & (SETTLED_SIDE - 1)) * SETTLED_SIDE) | (d.u32(tile.y) & (SETTLED_SIDE - 1));
    for (let n = 0; n < SETTLED_PROBES; n++) {
      const got = pools.$.members[entry];
      if (got === 0) return false;
      if (got === key) return true;
      entry = (entry + 1) & (SETTLED_ENTRIES - 1);
    }
    return false;
  };
  const outsideOf = (lake: number, cell: d.v2i) => {
    'use gpu';
    if (lake < 2) return false;
    const n = (d.u32(cell.y) & (SIDE - 1)) * SIDE + (d.u32(cell.x) & (SIDE - 1));
    return ((pools.$.masks[(lake - 2) * 8 + (n >>> 5)] >>> (n & 31)) & 1) !== 0;
  };
  const still = (cell: d.v2i, generated: number) => {
    'use gpu';
    const own = std.bitShiftRight(cell, d.vec2u(SIDE_SHIFT));
    const found = at(own);
    if ((found.state & SETTLE.lake) !== 0 && outsideOf(found.lake, cell)) return generated;
    let level = found.level;
    // A lake's tiles stand at their fronts' levels: each column blends the middles of the four tiles
    // nearest it, those its lake's water reaches across their sides, so neighbours meet at their edges
    if ((found.state & SETTLE.lake) !== 0) {
      const spot = (d.vec2f(cell) + 0.5 - SIDE / 2) / SIDE;
      const corner = d.vec2i(std.floor(spot));
      const f = spot - std.floor(spot);
      const east = corner.x === own.x;
      const south = corner.y === own.y;
      const step = d.vec2i(std.select(d.i32(-1), d.i32(1), east), std.select(d.i32(-1), d.i32(1), south));
      const toward = d.vec2f(std.select(1 - f.x, f.x, east), std.select(1 - f.y, f.y, south));
      const xSide = std.select(d.u32(2), d.u32(1), east);
      const zSide = std.select(d.u32(8), d.u32(4), south);
      const sides = found.state >>> SIDES_SHIFT;
      let x = level;
      let z = level;
      let both = level;
      let xSides = d.u32(0);
      let zSides = d.u32(0);
      if ((sides & xSide) !== 0) {
        const beside = at(own + d.vec2i(step.x, 0));
        if ((beside.state & SETTLE.lake) !== 0) {
          x = beside.level;
          xSides = beside.state >>> SIDES_SHIFT;
        }
      }
      if ((sides & zSide) !== 0) {
        const beside = at(own + d.vec2i(0, step.y));
        if ((beside.state & SETTLE.lake) !== 0) {
          z = beside.level;
          zSides = beside.state >>> SIDES_SHIFT;
        }
      }
      if ((xSides & zSide) !== 0 || (zSides & xSide) !== 0) {
        const beside = at(own + step);
        if ((beside.state & SETTLE.lake) !== 0) both = beside.level;
      }
      level = std.mix(std.mix(level, x, toward.x), std.mix(z, both, toward.x), toward.y);
    }
    return std.select(generated, settledTop(level, (found.state & SETTLE.plane) !== 0), found.state !== 0);
  };
  return { at, member, outsideOf, still };
};

/** The generator's sea covers this entire column to the sea plane. */
export const seaColumn = (column: number, still: number) => {
  'use gpu';
  return still === SEA && heightOf(column) < SEA;
};
