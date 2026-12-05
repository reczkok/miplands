import { d, std } from 'typegpu';
import { DRAFT, SEA } from '../cells.ts';

/**
 * Still water as the generator and the settled tiles lay it: open sea, a still top's surface and
 * the packed water word a map cell holds.
 */

/**
 * Open water, which gives as much as is drawn: a lowland tile of the sea all of whose `samples`
 * points `reach` cells about its middle lie under the sea too, as the generator lays it at a
 * coarse `spacing`. Water narrower than that, a lake, holds only what it holds.
 */
export const OPEN = { reach: 256, samples: 12, spacing: 16 } as const;
/** The cell, `OPEN.spacing` wide, of point `n` of the ring about the tile `tile`, 16 columns a side. */
export const openCellOf = (tile: d.v2i, n: number) => {
  'use gpu';
  const turn = (d.f32(n) * 2 * Math.PI) / OPEN.samples;
  return d.vec2i(std.floor(d.vec2f(tile * 16 + 8) + d.vec2f(std.cos(turn), std.sin(turn)) * OPEN.reach)) - d.i32(OPEN.spacing / 2);
};

/**
 * A still top that a tile's settled water stands for in place of the generator's, as `settledTop`
 * makes it: this bit, `SETTLED_PLANE` where it draws as a plane, and its surface in 1024ths of a
 * cell, 0 for a tile left dry.
 */
export const SETTLED = 0x80000000;
export const SETTLED_PLANE = 0x40000000;
const SETTLED_STEPS = 1024;
/** How deep a tile's settled water must stand over a column's ground to wet it. */
const SETTLED_DRY = 0.02;
/** The still top of a tile's water settled at `level`, drawn as a plane or not. */
export const settledTop = (level: number, plane: boolean) => {
  'use gpu';
  return d.u32(SETTLED) | std.select(d.u32(0), d.u32(SETTLED_PLANE), plane) | d.u32(std.max(level, 0) * SETTLED_STEPS + 0.5);
};

/**
 * The surface of still water whose top, as `columnAt` gives it, is `top`: the sea's level, or a
 * pond's surface the draft under its top; or of a tile's settled water, as `settledTop` makes it.
 */
export const stillOf = (top: number) => {
  'use gpu';
  if ((top & SETTLED) !== 0) return d.f32(top & 0x1fffff) / SETTLED_STEPS;
  return d.f32(top) - DRAFT;
};

/**
 * A map cell's water word holds its kind in the low two bits and its surface from bit 10. The kind
 * says how the water draws, not how it flows: `sea` is a flat plane at the word's surface, the
 * sea's or a lake's drained under it; `pool` draws as boxes.
 */
export const Water = { dry: 0, sea: 1, pool: 2 } as const;
/** Steps of a cell's height in a water word's surface. */
const SURFACE_STEPS = 1024;
export const waterWord = (kind: number, surface: number) => {
  'use gpu';
  return d.u32(kind) | (d.u32(std.max(surface, 0) * SURFACE_STEPS + 0.5) << 10);
};
/**
 * The water word of still water whose top is `top`, a whole cell of it, as the generator lays it
 * or a tile's settled water does over ground `ground` high, which water under it leaves dry.
 */
export const stillWord = (top: number, ground: number) => {
  'use gpu';
  if (top === 0 || ((top & SETTLED) !== 0 && stillOf(top) < ground + SETTLED_DRY)) return d.u32(0);
  return waterWord(std.select(d.u32(Water.pool), d.u32(Water.sea), top === SEA || (top & SETTLED_PLANE) !== 0), stillOf(top));
};
/** Whether a water word holds water. */
export const wetOf = (word: number) => {
  'use gpu';
  return (word & 3) !== Water.dry;
};
/** Whether a water word holds the sea. */
export const seaOf = (word: number) => {
  'use gpu';
  return (word & 3) === Water.sea;
};
/** The surface of the water a water word holds. */
export const surfaceOf = (word: number) => {
  'use gpu';
  return d.f32(word >>> 10) / SURFACE_STEPS;
};
