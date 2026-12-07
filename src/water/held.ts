import { cameras } from '@typegpu/kit';
import { d, std, type TgpuUniform } from 'typegpu';
import { FADE, fadeOf, type Shown } from '../render/lod.ts';
import { LEVELS, levelReach, SHELVES, SPAN, spacingOf, UNDER_BAND, WATERS, WETS, type Terrain } from '../terrain/terrain.ts';
import { heightOf, seaOf, surfaceOf, wetOf } from '../world/land.ts';
import type { Fluid } from './fluid.ts';

export const Held = d.struct({ wet: d.bool, sea: d.bool, surface: d.f32, ground: d.f32 });

export function create(terrain: Terrain, fluid: Fluid, shown: TgpuUniform<typeof Shown>) {
  const map = terrain.maps.as('readonly');
  const { where } = terrain;

  const indexOf = (level: number, cell: d.v2i) => {
    'use gpu';
    const inside = std.clamp(cell, d.vec2i(), d.vec2i(SPAN - 1));
    return d.u32((d.i32(level) * SPAN + inside.y) * SPAN + inside.x);
  };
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
  const wetsIn = (block: number) => {
    'use gpu';
    return std.select(std.min((map.$[block] & 0xffff) >>> 1, SHELVES), 0, block === 0);
  };
  const caveIn = (block: number, i: number) => {
    'use gpu';
    return (map.$[block + 1 + i * 2] & UNDER_BAND) !== 0;
  };
  /** Packed wet interval as (floor, surface) */
  const wetIn = (block: number, i: number) => {
    'use gpu';
    return d.vec2f(map.$[block + 1 + i * 2] & ~d.u32(UNDER_BAND), std.bitcastU32toF32(map.$[block + 2 + i * 2]));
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
  /** Use the land's fade band so water and terrain select matching levels */
  const bandOf = (at: d.v3f) => {
    'use gpu';
    const reach = levelReach(std.abs(at - cameras.current.$.position));
    const octave = d.i32(std.floor(std.log2(std.max(reach, 1) / FADE)));
    if (octave < 0) return d.vec2i();
    if (octave >= LEVELS - 1) return d.vec2i(LEVELS - 1);
    const faded = fadeOf(octave, reach);
    let finer = std.select(octave, octave + 1, faded >= 1);
    let coarser = std.select(octave, octave + 1, faded > 0);
    if (shown.$.levels === 2) coarser = finer;
    if (shown.$.levels === 3) finer = coarser;
    return d.vec2i(finer, coarser);
  };
  const servedAt = (at: d.v3f) => {
    'use gpu';
    const band = bandOf(at);
    return std.select(band.y, band.x, wetOf(waterWordAt(band.x, at.xz)));
  };

  return { map, where, indexOf, cellIn, heldIn, wetsIn, caveIn, wetIn, shelfIn, withShelf, wetAt, waterWordAt, bandOf, servedAt };
}

export type Levels = ReturnType<typeof create>;
