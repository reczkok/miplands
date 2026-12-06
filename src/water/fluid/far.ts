import { d, std, tgpu } from 'typegpu';
import { SIDE, SIDES } from '../../world/bricks.ts';
import { LEVEL } from '../../world/cells.ts';
import { Edge, edgeOf } from '../edges.ts';
import { RESTS } from '../pools.ts';
import {
  along, Awake, COLUMNS, deepOf, DIFFERS, DRIES, EDITED, FACE, faceIndex, faceKind, FLOWING, FLUX, KEEPS, LEVELLED, LEVELLED_TOP, maskOf, MILLIONTHS,
  MOVED, PULL, SET, SHUT, sideOf, SPACED, TAU, WAKE_HEAD, WET,
} from './schema.ts';
import type { Pace } from './pace.ts';
import type { Spaces } from './spaces.ts';
import type { State } from './state.ts';

/**
 * The awake tiles past the window step as its columns do, a workgroup to a tile, each reading
 * the window's and the other awake tiles' columns across their faces.
 */
export function create(state: State, spaces: Spaces, pace: Pace) {
  const { root, far, flowed, pool, bed, rim, seaSides, poured, activity, held, records, settled, slotOf, acrossOf, laneAt, inTile, hasBed, groupHasBed, farColumnOf } = state;
  const { readonlyWindow, farFlows, tileFlows, farGapOf, farStanding, farCount, windowColumn, awakeColumn, awakeFace, awakeBeside } = spaces;
  const { paced, lasting, pulled, limitedFlow, pouredStep, bankedOf } = pace;
  /** Of a tile's columns in a step: the most a depth moved, as bits, the marks they set, their levels and what they sent a lake. */
  const stirring = tgpu.workgroupVar(d.atomic(d.u32));
  const marking = tgpu.workgroupVar(d.atomic(d.u32));
  const levelled = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), 3));
  /** Water a workgroup's columns sent to a lake's reservoir at a step, in `BANKED.faces` units, wrapping. */
  const banking = tgpu.workgroupVar(d.atomic(d.u32));
  const tileKernel = tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } });
  /** The rim of an awake tile's column across a side its tile does not share with an awake one. */
  const rimOf = (index: number, side: number, local: d.v2i) => {
    'use gpu';
    return d.vec2f(rim.$[index * 4 * SIDE + d.u32(side) * SIDE + d.u32(std.select(local.x, local.y, side < 2))]);
  };
  /** Whether pour `n` reaches a world column, and pours into space `k` of its awake column. */
  const pours = (n: number, column: d.v2i, own: d.v4u, lane: number, k: number) => {
    'use gpu';
    const pour = poured.$.items[n];
    const off = d.vec2f(column - pour.at);
    return std.dot(off, off) <= pour.reach * pour.reach && pour.water !== 0 && tileFlows.intervalAt(own, lane, pour.y) === d.i32(k);
  };

  /** Gives each awake tile that just woke with no flows of its own still ones, once, before the frame's steps. */
  const prime = root.createComputePipeline({
    compute: tileKernel(({ wid, lid }) => {
      'use gpu';
      const me = Awake(far.$.tiles[wid.x]);
      if (me.fresh === 0 || !hasBed(wid.x, me)) return;
      flowed.$[wid.x * COLUMNS + lid] = d.vec4f();
      flowed.$[SET + wid.x * COLUMNS + lid] = d.vec4f();
      flowed.$[MOVED + wid.x * COLUMNS + lid] = d.vec4f();
    }),
  });

  /**
   * Sets the flows of the awake tiles' columns as the window's `flow` sets its own: across a side,
   * another awake tile and the window trade water, an untouched tile wholly the sea gives and
   * takes it, and anything else is a wall, which a head across it from either side wakes. A
   * column's other spaces flow to the awake columns beside as the ground's does, walled in
   * elsewhere. Marks the sides with a head and a face crossed fast.
   */
  const flow = root.createComputePipeline({
    compute: tileKernel(({ wid, lid }) => {
      'use gpu';
      const me = Awake(far.$.tiles[wid.x]);
      if (!groupHasBed(wid.x, lid, me)) return;
      const local = laneAt(lid);
      const column = me.tile * SIDE + local;
      const own = farColumnOf(wid.x, lid);
      const water = pool.$.depths[me.slot * COLUMNS + lid];
      const floor = bed.$[wid.x * COLUMNS + lid];
      const top = floor + water;
      const mine = d.vec3f(floor, records.roofIn(own.w), top);
      const seas = seaSides.$[wid.x];
      // The generator's own disagreements are no head: one side or the other must be off its rest
      const offHere = (me.edited & EDITED) !== 0 || std.abs(water - pool.$.depths[RESTS + me.slot * COLUMNS + lid]) > WET;
      let falls = d.vec4f();
      let fed = d.vec4f();
      let open = d.vec4f();
      let waits = d.vec4f();
      let deep = d.vec4f(1);
      let parting = d.vec4f();
      let lake = d.vec4f();
      const rose = flowed.$[SET + wid.x * COLUMNS + lid].z;
      let marks = d.u32(0);
      for (let side = 0; side < 4; side++) {
        const mask = maskOf(side);
        const face = awakeFace(me, wid.x, local + SIDES.$[side], side);
        const kind = faceKind(face);
        const past = faceIndex(face);
        const at = acrossOf(local, side);
        // Another body's column in a lake's tile stands at the generator's water, as the sea's does
        const other = kind === FACE.lake && settled.outsideOf(settled.at(me.tile + SIDES.$[side]).lake, column + SIDES.$[side]);
        if (kind === FACE.tile) {
          const there = farColumnOf(past, at);
          const meets = tileFlows.fallOf(mine.x, mine.y, mine.z, there, at);
          if (meets.y > 0) {
            falls += mask * meets.x;
            open += mask;
            deep += mask * (deepOf(mine, farStanding(there, at, d.u32(0))) - 1);
            parting += mask * (rose - flowed.$[SET + past * COLUMNS + at].z);
          }
        } else if (kind === FACE.window) {
          const there = slotOf(column + SIDES.$[side]);
          const land = held.$.columns[there].seen;
          const meets = farFlows.fallOf(mine.x, mine.y, mine.z, windowColumn(there, land), 0);
          if (meets.y > 0) {
            falls += mask * meets.x;
            open += mask;
            deep += mask * (deepOf(mine, readonlyWindow.gap(there, land, d.u32(0), true)) - 1);
          }
        } else if (kind === FACE.held) {
          waits += mask;
        } else if (kind === FACE.lake && !other) {
          // The rest of a lake's tile stands at its level, giving where its edge is wet
          const edge = rimOf(wid.x, side, local);
          const head = std.max(paced.$.lake, edge.x);
          fed += mask * d.f32(paced.$.lake > edge.x + WET);
          open += mask;
          lake += mask;
          falls += mask * (top - head);
          deep += mask * (deepOf(mine, d.vec3f(edge.x, mine.y, head)) - 1);
        } else {
          const edge = rimOf(wid.x, side, local);
          if ((kind === FACE.sea && ((seas >>> d.u32(side)) & 1) !== 0) || other) {
            fed += mask;
            open += mask;
            falls += mask * (top - std.max(LEVEL, edge.x));
            deep += mask * (deepOf(mine, d.vec3f(edge.x, mine.y, std.max(LEVEL, edge.x))) - 1);
          } else {
            let surface = edge.y;
            let offThere = ((me.edited >>> d.u32(side)) & 1) !== 0;
            const slot = me.slots[side];
            if (slot !== SHUT) {
              const there = pool.$.depths[slot * COLUMNS + at];
              surface = edge.x + there;
              offThere = offThere || std.abs(there - pool.$.depths[RESTS + slot * COLUMNS + at]) > WET;
            } else {
              // A tile that settled after this one was bedded holds its record's level, not its rim's
              const found = settled.at(me.tile + SIDES.$[side]);
              if (found.state !== 0) surface = std.max(found.level, edge.x);
            }
            if (offHere || offThere) {
              if ((water > WET && top > surface + WAKE_HEAD) || (surface > edge.x + WET && surface > top + WAKE_HEAD)) marks |= d.u32(1) << d.u32(side);
            }
          }
        }
      }
      // As the window's, the flows build on what moved at the last step, not on what was offered
      const flows = pulled(flowed.$[MOVED + wid.x * COLUMNS + lid], falls + parting * (TAU / paced.$.step), deep, open);
      const out = std.max(flows, d.vec4f());
      const flux = limitedFlow(out, water) + std.min(flows, d.vec4f()) * fed + flowed.$[wid.x * COLUMNS + lid] * waits;
      flowed.$[wid.x * COLUMNS + lid] = d.vec4f(flux);
      if (std.any(std.ne(lake, d.vec4f()))) std.atomicAdd(banking.$, bankedOf(flux, lake));
      // Its neighbours read how far it rose at this step, so only the rest is written
      flowed.$[SET + wid.x * COLUMNS + lid].x = top;
      flowed.$[SET + wid.x * COLUMNS + lid].y = 1;
      // Water standing in a deck against a sleeping column can wake it
      for (let k = d.u32(0); k < records.countIn(own.w); k++) {
        const record = records.atRecord(own.z, k);
        const bottom = records.floorOf(record);
        const ceiling = records.ceilingOf(record);
        const holds = records.valueOf(record, 1);
        const surface = bottom + holds;
        let rises = d.vec4f();
        let meets = d.vec4f();
        let held = d.vec4f();
        for (let side = 0; side < 4; side++) {
          const face = awakeFace(me, wid.x, local + SIDES.$[side], side);
          const kind = faceKind(face);
          const mask = maskOf(side);
          if (kind === FACE.tile || kind === FACE.window) {
            let fall = d.vec2f();
            if (kind === FACE.tile) {
              const at = acrossOf(local, side);
              fall = tileFlows.fallOf(bottom, ceiling, surface, farColumnOf(faceIndex(face), at), at);
            } else fall = farFlows.fallOf(bottom, ceiling, surface, awakeBeside(column + SIDES.$[side], face), 0);
            rises += mask * fall.x;
            meets += mask * fall.y;
          } else if (kind === FACE.held) {
            held += mask;
          } else if (holds > WET && surface > rimOf(wid.x, side, local).x + WAKE_HEAD) {
            marks |= d.u32(1) << d.u32(side);
          }
        }
        const sends = std.max((records.flowsOf(record, 8) * lasting(KEEPS) + rises * (paced.$.step * PULL)) * meets, d.vec4f());
        records.setFlows(record, 4, limitedFlow(sends, holds) + records.flowsOf(record, 4) * held);
        records.setValue(record, 2, surface);
      }
      if (marks !== 0) std.atomicOr(marking.$, marks);
      std.workgroupBarrier();
      if (lid !== 0) return;
      const marked = std.atomicLoad(marking.$);
      if (marked !== 0) std.atomicOr(activity.$[wid.x * 2 + 1], marked);
      const banked = std.atomicLoad(banking.$);
      if (banked !== 0) std.atomicAdd(pool.$.banked[0], banked);
    }),
  });

  /** Sets the share of the water flowing into each space of the awake tiles' columns at this step that it takes, as the window's `accept` does. */
  const accept = root.createComputePipeline({
    compute: tileKernel(({ wid, lid }) => {
      'use gpu';
      const me = Awake(far.$.tiles[wid.x]);
      if (!groupHasBed(wid.x, lid, me)) return;
      const local = laneAt(lid);
      const column = me.tile * SIDE + local;
      const own = farColumnOf(wid.x, lid);
      const from = awakeColumn(own, lid);
      for (let k = d.u32(0); k <= farCount(own); k++) {
        let coming = d.f32(0);
        for (let side = 0; side < 4; side++) {
          const face = awakeFace(me, wid.x, local + SIDES.$[side], side);
          const kind = faceKind(face);
          if (kind === FACE.tile) {
            const at = acrossOf(local, side);
            coming += tileFlows.comingOf(own, lid, k, side, farColumnOf(faceIndex(face), at), at, d.f32(1), false).x;
          } else if (kind === FACE.window) {
            coming += farFlows.comingOf(from, 0, k, side, awakeBeside(column + SIDES.$[side], face), 0, d.f32(1), false).x;
          }
        }
        const gap = farGapOf(own, lid, k, false);
        const scale = std.min(1, std.max(gap.y - gap.z, 0) / std.max(coming * paced.$.step, 1e-9));
        if (k === 0) flowed.$[SET + wid.x * COLUMNS + lid].y = scale;
        else records.setValue(records.atRecord(own.z, d.u32(k) - 1), 3, scale);
      }
    }),
  });

  /**
   * Moves the awake tiles' water along their flows, as the window's `move` does, and adds the
   * most a depth moved to its tile's sum; water coming in fast from the window marks it.
   */
  const move = root.createComputePipeline({
    compute: tileKernel(({ wid, lid }) => {
      'use gpu';
      const me = Awake(far.$.tiles[wid.x]);
      if (!groupHasBed(wid.x, lid, me)) return;
      const local = laneAt(lid);
      const column = me.tile * SIDE + local;
      const own = farColumnOf(wid.x, lid);
      const from = awakeColumn(own, lid);
      const was = pool.$.depths[me.slot * COLUMNS + lid];
      const scale = flowed.$[SET + wid.x * COLUMNS + lid].y;
      // What crosses each side as the spaces past it take it; past a side not awake, all of it
      let sent = d.vec4f(flowed.$[wid.x * COLUMNS + lid]);
      let water = was;
      let fastest = d.f32(0);
      for (let side = 0; side < 4; side++) {
        const face = awakeFace(me, wid.x, local + SIDES.$[side], side);
        const kind = faceKind(face);
        if (kind === FACE.held) water += paced.$.step * along(flowed.$[wid.x * COLUMNS + lid], side);
        if (kind === FACE.tile) {
          const at = acrossOf(local, side);
          const there = farColumnOf(faceIndex(face), at);
          sent = std.select(sent, d.vec4f(tileFlows.sentOf(own, lid, d.u32(0), side, there, at)), sideOf(side));
          const inflow = tileFlows.comingOf(own, lid, d.u32(0), side, there, at, scale, false).x;
          water += paced.$.step * inflow;
          fastest = std.max(fastest, inflow);
        } else if (kind === FACE.window) {
          const there = awakeBeside(column + SIDES.$[side], face);
          sent = std.select(sent, d.vec4f(farFlows.sentOf(from, 0, d.u32(0), side, there, 0)), sideOf(side));
          const inflow = farFlows.comingOf(from, 0, d.u32(0), side, there, 0, scale, false).x;
          water += paced.$.step * inflow;
          fastest = std.max(fastest, inflow);
        }
        if (kind !== FACE.held) fastest = std.max(fastest, std.abs(along(sent, side)));
      }
      water -= paced.$.step * std.dot(sent, d.vec4f(1));
      flowed.$[MOVED + wid.x * COLUMNS + lid] = d.vec4f(sent);
      // The water poured on its columns, as the window's take it
      for (let n = d.u32(0); n < poured.$.count; n++) {
        if (pours(n, column, own, lid, 0)) water += pouredStep(poured.$.items[n].water, poured.$.items[n].top, bed.$[own.x * COLUMNS + lid], water);
      }
      if (water < WET) water -= paced.$.step * DRIES;
      water = std.max(water, 0);
      pool.$.depths[me.slot * COLUMNS + lid] = water;
      flowed.$[SET + wid.x * COLUMNS + lid].z = water - was;
      let moved = std.abs(water - was);
      let differs = std.abs(water - pool.$.depths[RESTS + me.slot * COLUMNS + lid]) > WET;
      const ground = bed.$[own.x * COLUMNS + lid];
      if (water > WET) {
        std.atomicMax(levelled.$[0], d.u32((ground + water) * 1024));
        std.atomicMax(levelled.$[1], d.u32((LEVELLED_TOP - ground - water) * 1024));
      } else std.atomicMax(levelled.$[2], d.u32((LEVELLED_TOP - ground) * 1024));
      // The column's other spaces trade water with the awake columns beside as the ground's does
      for (let k = d.u32(1); k <= records.countIn(own.w); k++) {
        const record = records.atRecord(own.z, d.u32(k) - 1);
        const before = records.valueOf(record, 1);
        const share = records.valueOf(record, 3);
        let out = d.vec4f();
        let kept = before;
        for (let side = 0; side < 4; side++) {
          const face = awakeFace(me, wid.x, local + SIDES.$[side], side);
          const kind = faceKind(face);
          if (kind === FACE.held) {
            const flux = along(records.flowsOf(record, 4), side);
            out = std.select(out, d.vec4f(flux), sideOf(side));
            kept += paced.$.step * flux;
          }
          if (kind === FACE.tile) {
            const at = acrossOf(local, side);
            const there = farColumnOf(faceIndex(face), at);
            out = std.select(out, d.vec4f(tileFlows.sentOf(own, lid, k, side, there, at)), sideOf(side));
            const inflow = tileFlows.comingOf(own, lid, k, side, there, at, share, false).x;
            kept += paced.$.step * inflow;
            fastest = std.max(fastest, inflow);
          } else if (kind === FACE.window) {
            const there = awakeBeside(column + SIDES.$[side], face);
            out = std.select(out, d.vec4f(farFlows.sentOf(from, 0, k, side, there, 0)), sideOf(side));
            const inflow = farFlows.comingOf(from, 0, k, side, there, 0, share, false).x;
            kept += paced.$.step * inflow;
            fastest = std.max(fastest, inflow);
          }
          if (kind !== FACE.held) fastest = std.max(fastest, std.abs(along(out, side)));
        }
        kept -= paced.$.step * std.dot(out, d.vec4f(1));
        for (let n = d.u32(0); n < poured.$.count; n++) {
          if (pours(n, column, own, lid, k)) kept = std.max(kept + pouredStep(poured.$.items[n].water, poured.$.items[n].top, records.floorOf(record), kept), 0);
        }
        if (kept < WET) kept -= paced.$.step * DRIES;
        kept = std.max(kept, 0);
        records.setValue(record, 1, kept);
        records.setFlows(record, 8, out);
        moved = std.max(moved, std.abs(kept - before));
        differs = differs || kept > WET;
        if (kept > WET) std.atomicOr(marking.$, SPACED);
      }
      std.atomicMax(stirring.$, std.bitcastF32toU32(moved));
      if (fastest > FLUX) std.atomicOr(marking.$, FLOWING);
      if (differs) std.atomicOr(marking.$, DIFFERS);
      std.workgroupBarrier();
      if (lid !== 0) return;
      const most = std.bitcastU32toF32(std.atomicLoad(stirring.$));
      std.atomicAdd(activity.$[wid.x * 2], d.u32(std.min(most, 10) * MILLIONTHS));
      const marked = std.atomicLoad(marking.$);
      if (marked !== 0) std.atomicOr(activity.$[wid.x * 2 + 1], marked);
      for (let k = d.u32(0); k < 3; k++) std.atomicMax(activity.$[LEVELLED + wid.x * 3 + k], std.atomicLoad(levelled.$[k]));
    }),
  });

  /** An awake tile's place in tiles, and 1 where it holds a slot, else 0, by its index. */
  const farTileOf = (index: number) => {
    'use gpu';
    const me = Awake(far.$.tiles[index]);
    return d.vec3i(me.tile, std.select(d.i32(0), d.i32(1), hasBed(index, me)));
  };
  /** How many spaces over its ground's an awake tile's column at `at` has, by the tile's index. */
  const farSpacesOf = (index: number, at: number) => {
    'use gpu';
    return records.countIn(farColumnOf(index, at).w);
  };
  /** The floor of space `k` of an awake tile's column, 0 its ground's. */
  const farFloorOf = (index: number, at: number, k: number) => {
    'use gpu';
    return farGapOf(farColumnOf(index, at), at, k, true).x;
  };
  /** The space at height `y` over a world column of the awake tile at `index`, as `spaceAt` gives the window's; -2 where its water is not laid. */
  const farSpaceAt = (index: number, column: d.v2i, y: number) => {
    'use gpu';
    if (!hasBed(index, Awake(far.$.tiles[index]))) return d.vec3f(0, 0, -2);
    const at = inTile(column);
    const own = farColumnOf(index, at);
    const k = tileFlows.intervalAt(own, at, y);
    if (k < 0) return d.vec3f(0, 0, -1);
    const space = farStanding(own, at, d.u32(k));
    return d.vec3f(space.x, space.z - space.x, d.f32(k));
  };
  /** The face code and the adjoining column's place in its tile. */
  const farBesideOf = (index: number, at: number, side: number) => {
    'use gpu';
    const me = Awake(far.$.tiles[index]);
    const local = laneAt(at);
    return d.vec2u(awakeFace(me, index, local + SIDES.$[side], side), acrossOf(local, side));
  };
  /**
   * The fall across side `side` of an awake tile's column from its space `k` over its ground's,
   * as the window's falls find one, onto the space past the face that holds the floor's height:
   * its lip, foot, flux and way along the side's axis, or none, with flux 0.
   */
  const farFallOver = (index: number, at: number, k: number, side: number) => {
    'use gpu';
    const own = farColumnOf(index, at);
    if (!hasBed(index, Awake(far.$.tiles[index])) || k < 1 || k > records.countIn(own.w)) return d.vec4f();
    const beside = farBesideOf(index, at, side);
    if (faceKind(beside.x) !== FACE.tile) return d.vec4f();
    const record = records.atRecord(own.z, d.u32(k) - 1);
    const flux = along(records.flowsOf(record, 8), side);
    if (flux <= 0.05) return d.vec4f();
    const floor = d.f32(records.floorOf(record));
    const lip = floor + records.valueOf(record, 1);
    const there = farColumnOf(faceIndex(beside.x), beside.y);
    let landing = d.vec2f(-1e9, -1e9);
    for (let j = d.u32(0); j <= records.countIn(there.w); j++) {
      const gap = farGapOf(there, beside.y, j, true);
      if (gap.x <= floor && gap.y > floor) landing = d.vec2f(gap.z, gap.y);
    }
    const edge = edgeOf(d.vec2f(floor, lip), d.vec2f(landing.x));
    if (landing.y <= floor || edge.kind !== Edge.open || std.min(records.ceilingOf(record), landing.y) <= lip) return d.vec4f();
    return d.vec4f(edge.lip, edge.foot, flux, std.select(d.f32(-1), d.f32(1), side === 0 || side === 2));
  };

  return { prime, flow, accept, move, farTileOf, farSpacesOf, farFloorOf, farSpaceAt, farBesideOf, farFallOver };
}
