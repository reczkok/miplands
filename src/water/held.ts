import { cameras } from '@typegpu/kit';
import { d, std, type TgpuUniform } from 'typegpu';
import { FADE, fadeOf, type Shown } from '../render/faces.ts';
import { LEVELS, levelReach, SHELVES, SPAN, UNDER_BAND, WATERS, WETS, type Terrain } from '../terrain/terrain.ts';
import { heightOf, seaOf, surfaceOf, wetOf } from '../world/land.ts';
import type { Fluid } from './fluid.ts';

/** What a level's cell holds: whether it is wet and whether with the sea, its surface, and the ground the land draws there. */
export const Held = d.struct({ wet: d.bool, sea: d.bool, surface: d.f32, ground: d.f32 });

/** Reads what the levels' maps hold of the water, and which of a point's levels shows it. */
export function create(terrain: Terrain, fluid: Fluid, shown: TgpuUniform<typeof Shown>) {
  const map = terrain.maps.as('readonly');
  const { where } = terrain;

  /** How many columns a cell of `level`'s map spans. */
  const spacingOf = (level: number) => {
    'use gpu';
    return d.f32(d.i32(1) << d.u32(level));
  };
  /** The index of a cell of `level`'s map, clamped to the map. */
  const indexOf = (level: number, cell: d.v2i) => {
    'use gpu';
    const inside = std.clamp(cell, d.vec2i(), d.vec2i(SPAN - 1));
    return d.u32((d.i32(level) * SPAN + inside.y) * SPAN + inside.x);
  };
  /** The cell of `level`'s map a point lies over, clamped to the map, as an index. */
  const cellIn = (level: number, xz: d.v2f) => {
    'use gpu';
    return indexOf(level, d.vec2i(std.floor((xz - d.vec2f(where.$.levels[level].xy)) / spacingOf(level))));
  };
  /**
   * What the cell at an index of the levels' maps holds. Wet, its ground is the stretch the water
   * lies on, the highest top of its runs at or under the surface, not a roof over it.
   */
  const heldIn = (cell: number) => {
    'use gpu';
    const word = map.$[WATERS + cell];
    const wet = wetOf(word);
    const surface = surfaceOf(word);
    const ground = std.select(d.f32(heightOf(map.$[cell])), fluid.groundUnder(cell, surface), wet);
    return Held({ wet, sea: seaOf(word), surface, ground });
  };
  /** How many spaces the wet list at `block` of the maps lists, none where `block` is 0. */
  const wetsIn = (block: number) => {
    'use gpu';
    return std.select(std.min((map.$[block] & 0xffff) >>> 1, SHELVES), d.u32(0), block === 0);
  };
  /** Whether the `i`th space the wet list at `block` lists is a band of caves, under the grounds. */
  const caveIn = (block: number, i: number) => {
    'use gpu';
    return (map.$[block + 1 + i * 2] & UNDER_BAND) !== 0;
  };
  /** The floor and surface of the `i`th space the wet list at `block` lists. */
  const wetIn = (block: number, i: number) => {
    'use gpu';
    return d.vec2f(d.f32(map.$[block + 1 + i * 2] & ~d.u32(UNDER_BAND)), std.bitcastU32toF32(map.$[block + 2 + i * 2]));
  };
  /**
   * The floor and surface of the water in the highest space other than the ground's of the cell at
   * an index of the levels' maps whose floor lies under height `y`, a surface of -1e9 where none
   * does. A cave counts only for a `y` under the cell's ground, so what stands over a lake reads the lake.
   */
  const shelfIn = (cell: number, y: number) => {
    'use gpu';
    const block = map.$[WETS + cell];
    let shelf = d.vec2f(0, -1e9);
    for (let i = d.u32(0); i < wetsIn(block); i++) {
      const wet = wetIn(block, i);
      if (wet.x - 0.5 <= y && (!caveIn(block, i) || y < d.f32(heightOf(map.$[cell])) - 0.5)) shelf = d.vec2f(wet);
    }
    return shelf;
  };
  /**
   * What the cell at an index of the levels' maps holds about height `y`: the water in a space other
   * than its ground's where `y` stands in or over that space, else what `heldIn` gives.
   */
  const withShelf = (cell: number, shelf: d.v2f) => {
    'use gpu';
    if (shelf.y > -1e8) return Held({ wet: true, sea: false, surface: shelf.y, ground: shelf.x });
    return heldIn(cell);
  };
  const wetAt = (cell: number, y: number) => {
    'use gpu';
    return withShelf(cell, shelfIn(cell, y));
  };
  const waterWordAt = (level: number, xz: d.v2f) => {
    'use gpu';
    return map.$[WATERS + cellIn(level, xz)];
  };
  /**
   * The two levels whose land a point may show, the finer and the coarser, as the land's rings
   * trade them across a fade band, or one level twice outside one. With `levels` at 2 the finer
   * level fills each band alone, at 3 the coarser.
   */
  const bandOf = (at: d.v3f) => {
    'use gpu';
    const reach = levelReach(std.abs(at - cameras.current.$.position));
    const octave = d.i32(std.floor(std.log2(std.max(reach, 1) / FADE)));
    if (octave < 0) return d.vec2i(0, 0);
    if (octave >= LEVELS - 1) return d.vec2i(LEVELS - 1, LEVELS - 1);
    const faded = fadeOf(octave, reach);
    let finer = std.select(octave, octave + 1, faded >= 1);
    let coarser = std.select(octave, octave + 1, faded > 0);
    if (shown.$.levels === 2) coarser = finer;
    if (shown.$.levels === 3) finer = coarser;
    return d.vec2i(finer, coarser);
  };
  /** The level of a point's band whose water a point shows: the finer where it is wet, else the coarser. */
  const servedAt = (at: d.v3f) => {
    'use gpu';
    const band = bandOf(at);
    return std.select(band.y, band.x, wetOf(waterWordAt(band.x, at.xz)));
  };

  return { map, where, spacingOf, indexOf, cellIn, heldIn, wetsIn, caveIn, wetIn, shelfIn, withShelf, wetAt, waterWordAt, bandOf, servedAt };
}

export type Levels = ReturnType<typeof create>;
