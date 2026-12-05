import { d, std } from 'typegpu';
import { HANDLES } from '../../terrain/terrain.ts';
import { heightOf } from '../../world/land.ts';
import { topOf } from '../../world/runs.ts';
import { SKY } from '../pools.ts';
import { countOf, firstOf, Space, WET } from './schema.ts';
import type { Pace } from './pace.ts';
import type { State } from './state.ts';

/**
 * The window's water as drawn: between the last two steps', as far as the frame lies past the
 * last step, so it moves on every frame whatever the steps' rate.
 */
export function create(state: State, pace: Pace) {
  const { held, map, cornerOf, slotOf, within, unbacked } = state;
  const { paced } = pace;

  /** The water over a slot's ground as drawn. */
  const shownAt = (slot: number) => {
    'use gpu';
    return std.mix(held.$.columns[slot].before, held.$.columns[slot].water, paced.$.alpha);
  };
  /** A space's water as drawn, from the depth its flows were set at to its own. */
  const shownIn = (space: d.Infer<typeof Space>) => {
    'use gpu';
    return std.mix(space.top - space.floor, space.water, paced.$.alpha);
  };
  /** Whether a world column lies in the window, where the columns, not the sea's plane, hold the water. */
  const inside = (column: d.v2i) => {
    'use gpu';
    return within(column - cornerOf());
  };
  /** The ground and water of a world column in the window as drawn; a ground of -1 outside it. */
  const columnAt = (column: d.v2i) => {
    'use gpu';
    if (!inside(column)) return d.vec2f(-1, 0);
    return d.vec2f(held.$.columns[slotOf(column)].seen, shownAt(slotOf(column)));
  };
  /** A world column's other spaces in the window: the first's index and how many, none outside it. */
  const shelvesOf = (column: d.v2i) => {
    'use gpu';
    if (!inside(column)) return d.vec2u();
    const packed = held.$.columns[slotOf(column)].shelves;
    return d.vec2u(firstOf(packed), countOf(packed));
  };
  /** A space by its index, as `shelvesOf` gives them, its water as drawn. */
  const shelfAt = (index: number) => {
    'use gpu';
    const space = Space(held.$.spaces[index]);
    space.water = shownIn(space);
    return space;
  };
  /** The ceiling over a world column's ground in the window, `SKY` where none stands. */
  const ceilingOf = (column: d.v2i) => {
    'use gpu';
    if (!inside(column)) return d.f32(SKY);
    return held.$.columns[slotOf(column)].ceiling;
  };
  /**
   * The space at height `y` over a world column in the window, as drawn: its floor, its water, and
   * its index as the spaces count them, 0 for the ground's and -1 where `y` is solid; -2 where the
   * column lies past the window.
   */
  const spaceAt = (column: d.v2i, y: number) => {
    'use gpu';
    if (!inside(column)) return d.vec3f(0, 0, -2);
    const ground = columnAt(column);
    if (ground.x <= y && y < ceilingOf(column)) return d.vec3f(ground.x, ground.y, 0);
    const shelves = shelvesOf(column);
    for (let k = d.u32(0); k < shelves.y; k++) {
      const shelf = shelfAt(shelves.x + k);
      if (shelf.floor <= y && y < shelf.ceiling) return d.vec3f(shelf.floor, shelf.water, d.f32(k + 1));
    }
    return d.vec3f(0, 0, -1);
  };
  /**
   * The ground a wet cell of the levels' maps holds its water on: the highest top of its runs at or
   * under `surface`, not a roof over it, or its column's height.
   */
  const groundUnder = (cell: number, surface: number) => {
    'use gpu';
    let ground = d.f32(heightOf(map.$[cell]));
    const block = map.$[HANDLES + cell];
    if (block === 0) return ground;
    const count = map.$[block] & 0xffff;
    for (let i = d.u32(0); i < count; i++) {
      const top = d.f32(topOf(map.$[block + 1 + i]));
      if (top <= surface) ground = top;
    }
    return ground;
  };

  return {
    shownAt, shownIn, inside, columnAt, shelvesOf, shelfAt, ceilingOf, spaceAt, groundUnder,
    /**
     * The surface of the water a world column of the window holds about height `y`, in its highest
     * space whose floor lies within half a cell under `y`, the ground's among them; -1e9 where that
     * space is dry, closes under `y` or the column lies past the window.
     */
    waterBy: (column: d.v2i, y: number) => {
      'use gpu';
      if (!inside(column)) return d.f32(-1e9);
      const there = held.$.columns[slotOf(column)];
      // A space under the ground's, a cave under a lake's bed, holds water the ground's never reaches
      let found = d.vec3f(-1e9, 0, 0);
      if (there.seen - 0.5 <= y) found = d.vec3f(there.seen, there.ceiling, shownAt(slotOf(column)));
      const shelves = shelvesOf(column);
      for (let k = d.u32(0); k < shelves.y; k++) {
        const space = shelfAt(shelves.x + k);
        if (space.floor - 0.5 <= y && space.floor > found.x) found = d.vec3f(space.floor, space.ceiling, space.water);
      }
      return std.select(d.f32(-1e9), found.x + found.z, found.z > WET && found.y > y);
    },
    /** The water over a world column's ground in the window as drawn, in cells deep, or 0 past it. */
    wetAt: (column: d.v2i) => {
      'use gpu';
      if (!inside(column)) return d.f32(0);
      return shownAt(slotOf(column));
    },
    /** Whether the live window owns this column's shelves, rather than its stored tile. */
    ownsShelves: (column: d.v2i) => {
      'use gpu';
      const local = column - cornerOf();
      return within(local) && !unbacked(local);
    },
  };
}
export type Shown = ReturnType<typeof create>;
