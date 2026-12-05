import { d, std } from 'typegpu';
import { SIDE } from '../../world/bricks.ts';
import { AWAKE } from '../pools.ts';
import { along, CHURNS, COLUMNS, countOf, deepOf, FACE, FACE_SHIFT, faceIndex, faceKind, firstOf, SET, Space, tileFace, type Awake } from './schema.ts';
import type { State } from './state.ts';

/**
 * How much of a flux from a space between `floor` and `ceiling` with its water's top at `top`
 * goes into a space of the column past the face: the height of the opening between the two its
 * water stands in, times how far it stands over the other's top; -1 where the two do not meet
 * or the other is full, which takes no share.
 */
const weightOf = (floor: number, ceiling: number, top: number, gap: d.v3f) => {
  'use gpu';
  const low = std.max(floor, gap.x);
  const high = std.min(ceiling, gap.y);
  if (low >= high || gap.z >= gap.y) return d.f32(-1);
  return std.max(std.min(high, top) - low, 0) * std.max(top - gap.z, 0);
};

/**
 * How water crosses the faces between the spaces of two columns, over any way of reading a
 * column's spaces: space 0 its ground's, then the others from the lowest, each as its floor,
 * ceiling and top, its top as the flows were set or with `now` as it stands.
 */
function spaceFlows<Column>(
  countOf: (column: Column) => number,
  gapOf: (column: Column, at: number, k: number, now: boolean) => d.v3f,
  outOf: (column: Column, at: number, k: number) => d.v4f,
  scaleOf: (column: Column, at: number, k: number) => number,
  standingOf: (column: Column, at: number, k: number) => d.v3f,
) {
  /**
   * The share of a space's flux across a face, the space `gap`, that goes into space `to` of the
   * column past it. If no space stands under its water, the lowest one it meets takes all of it.
   */
  const shareOf = (gap: d.v3f, column: Column, at: number, count: number, to: number) => {
    'use gpu';
    let total = d.f32(0);
    let mine = d.f32(0);
    let lowest = d.i32(-1);
    let floor = d.f32(1e9);
    for (let k = d.i32(0); k <= d.i32(count); k++) {
      const other = gapOf(column, at, d.u32(k), false);
      const weight = weightOf(gap.x, gap.y, gap.z, other);
      if (weight < 0) continue;
      // The ground's space stands over the others where they lie under an overhang
      if (other.x < floor) {
        lowest = k;
        floor = other.x;
      }
      total += weight;
      if (k === d.i32(to)) mine = weight;
    }
    if (total > 0) return mine / total;
    return std.select(d.f32(0), d.f32(1), lowest === d.i32(to));
  };
  /** What space k sends across a side after the spaces past it accept their shares. */
  const sentOf = (column: Column, at: number, k: number, side: number, there: Column, beside: number) => {
    'use gpu';
    const out = along(outOf(column, at, k), side);
    if (out === 0) return d.f32(0);
    const gap = gapOf(column, at, k, false);
    const count = countOf(there);
    let sent = d.f32(0);
    for (let j = d.u32(0); j <= count; j++) {
      const share = shareOf(gap, there, beside, count, j);
      if (share > 0) sent += out * share * scaleOf(there, beside, j);
    }
    return sent;
  };
  /** What comes into space k across a side, scaled by the share it takes, and with `churn` how hard what falls in churns it. */
  const comingOf = (column: Column, at: number, k: number, side: number, there: Column, beside: number, scale: number, churn: boolean) => {
    'use gpu';
    const own = countOf(column);
    const count = countOf(there);
    const space = gapOf(column, at, k, false);
    let coming = d.vec2f();
    for (let j = d.u32(0); j <= count; j++) {
      const out = along(outOf(there, beside, j), side ^ 1);
      if (out === 0) continue;
      const gap = gapOf(there, beside, j, false);
      const share = shareOf(gap, column, at, own, k);
      if (share <= 0) continue;
      const inflow = out * share * scale;
      coming.x += inflow;
      if (churn && gap.x > space.z) {
        coming.y += (inflow / deepOf(gap, space)) * std.max(gap.z - space.z - CHURNS.drop, 0);
      }
    }
    return coming;
  };
  /**
   * How far a space between `floor` and `ceiling`, its water's top at `top`, stands over the
   * spaces it meets of the next column: most over any, and 1 where it meets one.
   */
  const fallOf = (floor: number, ceiling: number, top: number, column: Column, at: number) => {
    'use gpu';
    const count = countOf(column);
    let fall = d.f32(-1e9);
    let meets = d.f32(0);
    for (let k = d.u32(0); k <= count; k++) {
      const gap = standingOf(column, at, k);
      if (weightOf(floor, ceiling, top, gap) < 0) continue;
      meets = 1;
      fall = std.max(fall, top - gap.z);
    }
    return d.vec2f(fall, meets);
  };
  /** The interval containing `y`: -1 for solid, 0 for ground, then each other space. */
  const intervalAt = (column: Column, at: number, y: number) => {
    'use gpu';
    const count = countOf(column);
    for (let k = d.u32(0); k <= count; k++) {
      const gap = gapOf(column, at, k, false);
      if (gap.x <= y && y < gap.y) return d.i32(k);
    }
    return d.i32(-1);
  };
  return { sentOf, comingOf, fallOf, intervalAt };
}

/** A column's address, where an awake tile's index of `AWAKE` marks a window column, and its ground or lane. */
const FlowColumn = d.struct({ address: d.vec4u, ground: d.f32, lane: d.u32 });

/** The spaces of the window's columns and of the awake tiles', and how water crosses between them. */
export function create(state: State) {
  const { cell, held, flowed, pool, bed, records, far, ringed, slotOf, within, unbacked, ringAt, inTile, liveFace, cornerOf, farColumnIn, farColumnOf } = state;

  /** The window's columns by slot, as `spaceFlows` reads them through `cells`, the ground given by the caller. */
  function windowSpaces(cells: typeof cell | typeof held) {
    const gap = (slot: number, ground: number, k: number, now: boolean) => {
      'use gpu';
      if (k === 0) {
        const column = cells.$.columns[slot];
        if (!now) return d.vec3f(column.seen, column.ceiling, column.top);
        return d.vec3f(ground, column.ceiling, ground + column.water);
      }
      const space = Space(cells.$.spaces[firstOf(cells.$.columns[slot].shelves) + d.u32(k) - 1]);
      return d.vec3f(space.floor, space.ceiling, std.select(space.top, space.floor + space.water, now));
    };
    const count = (slot: number) => {
      'use gpu';
      return countOf(cells.$.columns[slot].shelves);
    };
    const out = (slot: number, _ground: number, k: number) => {
      'use gpu';
      if (k === 0) return d.vec4f(cells.$.columns[slot].waterOut);
      return d.vec4f(cells.$.spaces[firstOf(cells.$.columns[slot].shelves) + d.u32(k) - 1].out);
    };
    const scale = (slot: number, _ground: number, k: number) => {
      'use gpu';
      if (k === 0) return cells.$.columns[slot].scale;
      return cells.$.spaces[firstOf(cells.$.columns[slot].shelves) + d.u32(k) - 1].scale;
    };
    const standing = (slot: number, ground: number, k: number) => {
      'use gpu';
      return gap(slot, ground, k, true);
    };
    return { count, gap, out, scale, standing };
  }
  const window = windowSpaces(cell);
  const readonlyWindow = windowSpaces(held);

  /**
   * Space `k` of an awake tile's column, as `window.gap` gives the window's: 0 its ground's, then
   * its records' from the lowest; its top as the flows were set, or with `now` as it stands.
   */
  const farGapOf = (column: d.v4u, at: number, k: number, now: boolean) => {
    'use gpu';
    if (k === 0) {
      const floor = bed.$[column.x * COLUMNS + at];
      const top = std.select(flowed.$[SET + column.x * COLUMNS + at].x, floor + pool.$.depths[column.y * COLUMNS + at], now);
      return d.vec3f(floor, records.roofIn(column.w), top);
    }
    const record = records.atRecord(column.z, d.u32(k) - 1);
    const floor = records.floorOf(record);
    return d.vec3f(floor, records.ceilingOf(record), std.select(records.valueOf(record, 2), floor + records.valueOf(record, 1), now));
  };
  // Proposals need current depths only. The window proposal kernel has eight storage bindings.
  const farStanding = (column: d.v4u, at: number, k: number) => {
    'use gpu';
    if (k === 0) {
      const floor = bed.$[column.x * COLUMNS + at];
      return d.vec3f(floor, records.roofIn(column.w), floor + pool.$.depths[column.y * COLUMNS + at]);
    }
    const record = records.atRecord(column.z, d.u32(k) - 1);
    const floor = records.floorOf(record);
    return d.vec3f(floor, records.ceilingOf(record), floor + records.valueOf(record, 1));
  };
  /** The flows space `k` of an awake tile's column would send, and the share of what comes into it that it takes. */
  const farOutOf = (column: d.v4u, at: number, k: number) => {
    'use gpu';
    if (k === 0) return d.vec4f(flowed.$[column.x * COLUMNS + at]);
    return records.flowsOf(records.atRecord(column.z, d.u32(k) - 1), 4);
  };
  const farScaleOf = (column: d.v4u, at: number, k: number) => {
    'use gpu';
    if (k === 0) return flowed.$[SET + column.x * COLUMNS + at].y;
    return records.valueOf(records.atRecord(column.z, d.u32(k) - 1), 3);
  };
  const farCount = (column: d.v4u) => {
    'use gpu';
    return records.countIn(column.w);
  };

  const windowColumn = (slot: number, ground: number) => {
    'use gpu';
    return FlowColumn({ address: d.vec4u(AWAKE, slot, 0, 0), ground, lane: 0 });
  };
  const awakeColumn = (address: d.v4u, lane: number) => {
    'use gpu';
    return FlowColumn({ address, ground: 0, lane });
  };
  /** Flows between a window column and an awake tile's, over `near` for the window's side. */
  function flowOver(near: ReturnType<typeof windowSpaces>) {
    const count = (column: d.Infer<typeof FlowColumn>) => {
      'use gpu';
      if (column.address.x === AWAKE) return near.count(column.address.y);
      return farCount(column.address);
    };
    const gap = (column: d.Infer<typeof FlowColumn>, _at: number, k: number, now: boolean) => {
      'use gpu';
      if (column.address.x === AWAKE) return near.gap(column.address.y, column.ground, k, now);
      return farGapOf(column.address, column.lane, k, now);
    };
    const out = (column: d.Infer<typeof FlowColumn>, _at: number, k: number) => {
      'use gpu';
      if (column.address.x === AWAKE) return near.out(column.address.y, column.ground, k);
      return farOutOf(column.address, column.lane, k);
    };
    const scale = (column: d.Infer<typeof FlowColumn>, _at: number, k: number) => {
      'use gpu';
      if (column.address.x === AWAKE) return near.scale(column.address.y, column.ground, k);
      return farScaleOf(column.address, column.lane, k);
    };
    const standing = (column: d.Infer<typeof FlowColumn>, _at: number, k: number) => {
      'use gpu';
      if (column.address.x === AWAKE) return near.standing(column.address.y, column.ground, k);
      return farStanding(column.address, column.lane, k);
    };
    return spaceFlows(count, gap, out, scale, standing);
  }

  /** The face past a world column at `local` in the window: its kind, the window's slot or awake index, and the slot of its water. */
  const nearFace = (column: d.v2i, local: d.v2i) => {
    'use gpu';
    if (within(local)) {
      if (unbacked(local)) return d.vec3u(FACE.sealed, 0, 0);
      return d.vec3u(FACE.window, slotOf(column), 0);
    }
    const past = ringed.$.codes[ringAt(column)];
    const face = liveFace(past.x, past.w);
    return d.vec3u(faceKind(face), faceIndex(face), past.y);
  };
  const nearBeside = (column: d.v2i, face: d.v3u) => {
    'use gpu';
    if (face.x === FACE.window) return windowColumn(face.y, cell.$.columns[face.y].seen);
    const lane = inTile(column);
    return awakeColumn(farColumnIn(face.y, face.z, lane), lane);
  };
  /** The face across side `side` of an awake tile's column, `next` its neighbour's place from the tile's least column. */
  const awakeFace = (me: d.Infer<typeof Awake>, index: number, next: d.v2i, side: number) => {
    'use gpu';
    const inside = next.x >= 0 && next.y >= 0 && next.x < SIDE && next.y < SIDE;
    if (inside) return tileFace(index);
    const face = me.sides[side];
    if (faceKind(face) === FACE.window) {
      const local = me.tile * SIDE + next - cornerOf();
      if (unbacked(local)) return d.u32(FACE.sealed << FACE_SHIFT);
    }
    if (faceKind(face) !== FACE.tile) return d.u32(face);
    return liveFace(face, far.$.tiles[faceIndex(face)].generation);
  };
  const awakeBeside = (column: d.v2i, face: number) => {
    'use gpu';
    if (faceKind(face) === FACE.window) return windowColumn(slotOf(column), held.$.columns[slotOf(column)].seen);
    const lane = inTile(column);
    return awakeColumn(farColumnOf(faceIndex(face), lane), lane);
  };

  return {
    window,
    readonlyWindow,
    /** Window columns trading with window columns. */
    windowFlows: spaceFlows(window.count, window.gap, window.out, window.scale, window.standing),
    /** Window columns trading with awake tiles' columns, as the window's kernels see them. */
    nearFlows: flowOver(window),
    /** Awake tiles' columns trading with window columns, as the far kernels see them. */
    farFlows: flowOver(readonlyWindow),
    /** Awake tiles' columns trading with each other. */
    tileFlows: spaceFlows(farCount, farGapOf, farOutOf, farScaleOf, farStanding),
    farGapOf, farStanding, farCount,
    windowColumn, awakeColumn, nearFace, nearBeside, awakeFace, awakeBeside,
  };
}
export type Spaces = ReturnType<typeof create>;
