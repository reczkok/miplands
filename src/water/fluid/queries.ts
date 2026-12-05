import { d, std } from 'typegpu';
import { SPAN, WATERS } from '../../terrain/terrain.ts';
import { SIDE, SIDES } from '../../world/bricks.ts';
import { columnAt as generatedColumn, heightOf, stillOf, surfaceOf, wetOf } from '../../world/land.ts';
import { AROUND, Awake, COLUMNS, FACE, faceIndex, faceKind, firstOf, MOVED, SHUT } from './schema.ts';
import type { Spaces } from './spaces.ts';
import type { Shown } from './shown.ts';
import type { State } from './state.ts';

/** What other systems ask of the water on the GPU: the places its columns step in, and the water a fill or preview finds. */
export function create(state: State, shown: Shown, spaces: Spaces, farBesideOf: (index: number, at: number, side: number) => d.v2u) {
  const {
    terrain, records, where, held, far, pool, map, flowed, ringed, ringSea, rim, seaSides, bed, cornerOf, slotOf, within, mapped, inTile, tileOf, ringAt,
    unbacked, readySlice, hasBed, liveFace, farColumnOf,
  } = state;
  const { columnAt, spaceAt, groundUnder } = shown;
  const { awakeFace } = spaces;
  const leaseAt = terrain.water.leaseAt;

  /** The stored interval that feeds the far draw. -2 means the slot has no written image. */
  const storedSpaceAt = (column: d.v2i, y: number, stored: number) => {
    'use gpu';
    if (stored < 0 || pool.$.written[d.u32(stored)] === 0) return d.vec3f(0, 0, -2);
    const slot = d.u32(stored);
    const lane = inTile(column);
    const at = slot * COLUMNS + lane;
    const floor = d.f32((pool.$.floors[at >>> 1] >>> ((at & 1) * 16)) & 0xffff);
    const block = records.blockOf(slot);
    const entry = records.entryOf(block, lane);
    if (floor <= y && y < records.roofIn(entry.y)) return d.vec3f(floor, pool.$.depths[at], 0);
    const first = records.firstIn(block, entry.x);
    for (let k = d.u32(0); k < records.countIn(entry.y); k++) {
      const record = records.atRecord(first, k);
      const bottom = records.floorOf(record);
      if (bottom <= y && y < records.ceilingOf(record)) return d.vec3f(bottom, records.valueOf(record, 1), d.f32(k + 1));
    }
    return d.vec3f(0, 0, -1);
  };
  const mappedSpaceAt = (cell: d.v2i, y: number) => {
    'use gpu';
    const at = d.u32(cell.y * SPAN + cell.x);
    const word = map.$[WATERS + at];
    if (wetOf(word)) {
      const top = surfaceOf(word);
      const floor = groundUnder(at, top);
      if (floor <= y) return d.vec3f(floor, top - floor, 0);
    }
    return d.vec3f(0, 0, -2);
  };
  const inMaps = (cell: d.v2i) => {
    'use gpu';
    return std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(SPAN)));
  };

  /**
   * A column by where its water steps, in the window or an awake tile: its world column, then the
   * awake tile's index and the column's place in it, an index of -1 in the window and -2 where it
   * is neither. Of a world column in the window or a tile about it.
   */
  const placeAt = (column: d.v2i) => {
    'use gpu';
    if (within(column - cornerOf())) return d.vec4i(column, -1, 0);
    const tile = tileOf(column) - tileOf(cornerOf()) + 1;
    if (std.any(std.lt(tile, d.vec2i())) || std.any(std.ge(tile, d.vec2i(AROUND)))) return d.vec4i(column, -2, 0);
    const past = ringed.$.codes[ringAt(column)];
    const code = liveFace(past.x, past.w);
    return d.vec4i(column, std.select(d.i32(-2), d.i32(faceIndex(code)), faceKind(code) === FACE.tile), d.i32(inTile(column)));
  };

  return {
    placeAt,
    /** The place across side `side` of a place, as `placeAt` gives them. */
    placeBeside: (place: d.v4i, side: number) => {
      'use gpu';
      const column = place.xy + SIDES.$[side];
      if (place.z === -1) return placeAt(column);
      if (place.z < 0) return d.vec4i(column, -2, 0);
      const there = farBesideOf(d.u32(place.z), d.u32(place.w), side);
      if (faceKind(there.x) === FACE.tile) return d.vec4i(column, d.i32(faceIndex(there.x)), d.i32(there.y));
      return d.vec4i(column, std.select(d.i32(-2), d.i32(-1), faceKind(there.x) === FACE.window), 0);
    },
    /** A place's ground, the top of its water as it stands and the ceiling over it; a ground of -1 where the place is none. */
    groundOf: (place: d.v4i) => {
      'use gpu';
      if (place.z === -1) {
        const here = columnAt(place.xy);
        return d.vec3f(here.x, here.x + here.y, held.$.columns[slotOf(place.xy)].ceiling);
      }
      if (place.z < 0 || !hasBed(d.u32(place.z), Awake(far.$.tiles[place.z]))) return d.vec3f(-1, 0, 0);
      const index = d.u32(place.z);
      const at = d.u32(place.w);
      const column = farColumnOf(index, at);
      const floor = bed.$[index * COLUMNS + at];
      return d.vec3f(floor, floor + pool.$.depths[column.y * COLUMNS + at], records.roofIn(column.w));
    },
    /** The water a place's ground space sent across its sides at the last step, in cells a second towards +x, -x, +z and -z. */
    sentFrom: (place: d.v4i) => {
      'use gpu';
      if (place.z === -1) return d.vec4f(held.$.columns[slotOf(place.xy)].kept);
      if (place.z < 0) return d.vec4f();
      return d.vec4f(flowed.$[MOVED + d.u32(place.z) * COLUMNS + d.u32(place.w)]);
    },
    /** The water a preview finds at height `y` over a world column, from the window, a stored tile, the maps or the generator; -2 where it is unknown. */
    previewSpaceAt: (column: d.v2i, y: number) => {
      'use gpu';
      const local = column - cornerOf();
      if (within(local) && !unbacked(local)) return spaceAt(column, y);
      const lease = leaseAt(tileOf(column));
      if (lease.y >= 0) {
        const index = d.u32(lease.y);
        // The ghost's workgroup already found an awake bed
        if (hasBed(index, Awake(far.$.tiles[index]))) return d.vec3f(0, 0, -2);
      }
      const stored = storedSpaceAt(column, y, lease.x);
      if (stored.z > -2) return stored;
      const cell = column - where.$.levels[0].xy;
      if (inMaps(cell)) return mappedSpaceAt(cell, y);
      // A tile outside the finest map still has the generator's column height and still water
      const made = generatedColumn(column, 1, d.vec4f(2, 0, 0, 0));
      const floor = d.f32(heightOf(made.column));
      if (made.still !== 0 && floor <= y) return d.vec3f(floor, std.max(stillOf(made.still) - floor, 0), 0);
      return d.vec3f(0, 0, -2);
    },
    /** Fill's settlement only samples columns inside level 0. */
    basinCold: (column: d.v2i, y: number) => {
      'use gpu';
      const lease = leaseAt(tileOf(column));
      // A requested awake bed still has to publish before Fill can consider it settled
      if (lease.y >= 0) return d.vec3f(0, 0, -2);
      const stored = storedSpaceAt(column, y, lease.x);
      if (stored.z > -2) return stored;
      return mappedSpaceAt(column - where.$.levels[0].xy, y);
    },
    basinNear: (column: d.v2i, y: number) => {
      'use gpu';
      const local = column - cornerOf();
      if (!within(local) || unbacked(local) || !readySlice(column, local)) return d.vec3f(0, 0, -2);
      const space = spaceAt(column, y);
      if (space.z < 0) return space;
      const here = held.$.columns[slotOf(column)];
      if (space.z === 0) return d.vec3f(space.x, here.water, 0);
      const shelf = held.$.spaces[firstOf(here.shelves) + d.u32(space.z) - 1];
      return d.vec3f(shelf.floor, shelf.water, space.z);
    },
    basinTile: (index: number) => {
      'use gpu';
      const tile = Awake(far.$.tiles[index]);
      if (tile.slot === SHUT) return d.vec3i();
      return d.vec3i(tile.tile, std.select(d.i32(2), d.i32(1), hasBed(index, tile)));
    },
    basinNearOutlet: (column: d.v2i, level: number) => {
      'use gpu';
      for (let side = d.u32(0); side < 4; side++) {
        const at = column + SIDES.$[side];
        const local = at - cornerOf();
        if (within(local)) continue;
        const n = ringAt(at);
        // The sea's water past the window's edge, or a lake's, which takes what spills as the sea does
        const kind = faceKind(ringed.$.codes[n].x);
        if (((kind === FACE.sea && ringSea.$[n] !== 0) || kind === FACE.lake) && heightOf(map.$[mapped(local)]) < level) return true;
      }
      return false;
    },
    basinFarOutlet: (index: number, column: d.v2i, level: number) => {
      'use gpu';
      const tile = Awake(far.$.tiles[index]);
      const local = column - tile.tile * SIDE;
      for (let side = d.u32(0); side < 4; side++) {
        const kind = faceKind(awakeFace(tile, index, local + SIDES.$[side], side));
        if (kind !== FACE.lake && (kind !== FACE.sea || ((seaSides.$[index] >>> side) & 1) === 0)) continue;
        const along = std.select(local.x, local.y, side < 2);
        if (rim.$[index * 4 * SIDE + side * SIDE + d.u32(along)].x < d.f32(level)) return true;
      }
      return false;
    },
  };
}
