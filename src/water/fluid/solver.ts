import { d, std, tgpu } from 'typegpu';
import { SIDES } from '../../world/bricks.ts';
import { LEVEL, VOLUME } from '../../world/cells.ts';
import { heightOf, stillOf } from '../../world/land.ts';
import { RESTS } from '../pools.ts';
import { edgeOf, FILM } from '../edges.ts';
import {
  along, CHURNS, COLUMNS, countOf, deepOf, DRIES, FACE, faceIndex, faceKind, firstOf, KEEPS, maskOf, PULL, RING_WAKES, sideOf, SHUT, Space, TAU,
  TILES, WAKE_HEAD, WET, Cell,
} from './schema.ts';
import type { Pace } from './pace.ts';
import type { Spaces } from './spaces.ts';
import type { State } from './state.ts';

/**
 * The window's shallow-water steps, a column a thread: `flow` proposes each space's flows from how
 * far its surface stands over its neighbours', `accept` sets the share of what flows in that each
 * space has room for, and `move` carries the water along what crossed, with the pours.
 */
export function create(state: State, spaces: Spaces, pace: Pace) {
  const {
    root, cell, pool, poured, activity, ringed, ringSea, stills, map, settled, slotOf, within, mapped, inTile, tileOf, ringAt, restAt, writeDepth,
    unbacked, threadOf, liveFace, farColumnIn,
  } = state;
  const { window, windowFlows, nearFlows, farStanding, windowColumn, awakeColumn, nearFace, nearBeside } = spaces;
  const { paced, lasting, pulled, limitedFlow, pouredStep, bankedOf } = pace;

  /** How far the water of the column at `slot` rose at the last step. */
  const roseOf = (slot: number) => {
    'use gpu';
    return cell.$.columns[slot].water - cell.$.columns[slot].before;
  };

  const columnKernel = tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } });
  /** Sets each column's flows out from how far its surfaces stand over its neighbours'. */
  const flow = root.createComputePipeline({
    compute: columnKernel(({ id }) => {
      'use gpu';
      const thread = threadOf(id);
      if (unbacked(thread.zw)) return;
      const slot = id.y * VOLUME + id.x;
      const here = Cell(cell.$.columns[slot]);
      const ground = here.seen;
      // Past the window's edge an awake tile trades water with it as a column of the window would;
      // an untouched tile wholly the sea stands at its level, giving and taking water; anything
      // else holds still, a wall to the window's water, which a head across it wakes
      let falls = d.vec4f();
      let fed = d.vec4f();
      let open = d.vec4f();
      let waits = d.vec4f();
      let deep = d.vec4f(1);
      let parting = d.vec4f();
      let lake = d.vec4f();
      let wakes = d.u32(0);
      const top = ground + here.water;
      const rose = roseOf(slot);
      const mine = d.vec3f(ground, here.ceiling, top);
      const own = tileOf(thread.zw);
      const ownAt = d.u32(own.y * TILES + own.x);
      const offHere = ((ringed.$.edited[ownAt >>> 5] >>> (ownAt & 31)) & 1) !== 0 || std.abs(here.water - restAt(thread.zw)) > WET;
      for (let side = 0; side < 4; side++) {
        const next = thread.zw + SIDES.$[side];
        const mask = maskOf(side);
        if (!within(next)) {
          const n = ringAt(thread.xy + SIDES.$[side]);
          const past = ringed.$.codes[n];
          const code = liveFace(past.x, past.w);
          const land = d.f32(heightOf(map.$[mapped(next)]));
          // Another body's column in a lake's tile stands at the generator's water, as the sea's does
          const beside = thread.xy + SIDES.$[side];
          const other = faceKind(code) === FACE.lake && settled.outsideOf(settled.at(tileOf(beside)).lake, beside);
          const at = inTile(beside);
          if (faceKind(code) === FACE.tile) {
            const there = farColumnIn(faceIndex(code), past.y, at);
            const meets = nearFlows.fallOf(mine.x, mine.y, mine.z, awakeColumn(there, at), 0);
            if (meets.y > 0) {
              falls += mask * meets.x;
              open += mask;
              deep += mask * (deepOf(mine, farStanding(there, at, d.u32(0))) - 1);
            }
          } else if (faceKind(code) === FACE.held) {
            waits += mask;
          } else if ((faceKind(code) === FACE.sea && ringSea.$[n] !== 0) || other) {
            fed += mask;
            open += mask;
            falls += mask * (top - std.max(LEVEL, land));
            deep += mask * (deepOf(mine, d.vec3f(land, here.ceiling, std.max(LEVEL, land))) - 1);
          } else if (faceKind(code) === FACE.lake) {
            // The rest of a lake's tile stands at its level, giving where its edge is wet
            const head = std.max(paced.$.lake, land);
            fed += mask * d.f32(paced.$.lake > land + WET);
            open += mask;
            lake += mask;
            falls += mask * (top - head);
            deep += mask * (deepOf(mine, d.vec3f(land, here.ceiling, head)) - 1);
          } else {
            const still = stills.$[mapped(next)];
            let surface = std.select(land, std.max(stillOf(still), land), still > 0);
            let offThere = past.z !== 0;
            if (past.y !== SHUT && pool.$.written[past.y] !== 0) {
              const there = pool.$.depths[past.y * COLUMNS + at];
              surface = land + there;
              offThere = offThere || std.abs(there - pool.$.depths[RESTS + past.y * COLUMNS + at]) > WET;
            }
            if (offHere || offThere) {
              if ((here.water > WET && top > surface + WAKE_HEAD) || (surface > land + WET && surface > top + WAKE_HEAD)) wakes |= d.u32(1) << d.u32(side);
            }
          }
          continue;
        }
        if (unbacked(next)) continue;
        // A neighbour's members this phase does not write, while its own thread writes the rest
        const there = slotOf(thread.xy + SIDES.$[side]);
        const beside = cell.$.columns[there].seen;
        // The water stands against the spaces past the side it meets, most over the lowest top
        const meets = windowFlows.fallOf(mine.x, mine.y, mine.z, there, beside);
        if (meets.y > 0) {
          falls += mask * meets.x;
          open += mask;
          deep += mask * (deepOf(mine, d.vec3f(beside, cell.$.columns[there].ceiling, beside + cell.$.columns[there].water)) - 1);
          parting += mask * (rose - roseOf(there));
        }
      }
      const flows = pulled(here.kept, falls + parting * (TAU / paced.$.step), deep, open);
      const waterOut = std.max(flows, d.vec4f());
      for (let side = 0; side < 4; side++) {
        const n = ringAt(thread.xy + SIDES.$[side]);
        if ((wakes & (d.u32(1) << d.u32(side))) !== 0) std.atomicOr(activity.$[RING_WAKES + (n >>> 5)], d.u32(1) << (n & 31));
      }
      // No column gives more than it holds; the sea gives as much as is drawn
      const sends = limitedFlow(waterOut, here.water) + std.min(flows, d.vec4f()) * fed + here.waterOut * waits;
      cell.$.columns[slot].waterOut = d.vec4f(sends);
      if (std.any(std.ne(lake, d.vec4f()))) std.atomicAdd(pool.$.banked[0], bankedOf(sends, lake));
      cell.$.columns[slot].top = top;
      // The column's other spaces flow through the same faces that its ground's space sees
      const count = countOf(here.shelves);
      for (let k = d.u32(0); k < count; k++) {
        const index = firstOf(here.shelves) + k;
        const space = Space(cell.$.spaces[index]);
        const surface = space.floor + space.water;
        let rises = d.vec4f();
        let meets = d.vec4f();
        let waits = d.vec4f();
        for (let side = 0; side < 4; side++) {
          const next = thread.zw + SIDES.$[side];
          const column = thread.xy + SIDES.$[side];
          const face = nearFace(column, next);
          const mask = maskOf(side);
          if (face.x === FACE.held) waits += mask;
          if (face.x !== FACE.window && face.x !== FACE.tile) continue;
          let fall = d.vec2f();
          if (face.x === FACE.window) fall = windowFlows.fallOf(space.floor, space.ceiling, surface, face.y, cell.$.columns[face.y].seen);
          else fall = nearFlows.fallOf(space.floor, space.ceiling, surface, nearBeside(column, face), 0);
          rises += mask * fall.x;
          meets += mask * fall.y;
        }
        const out = std.max((space.kept * lasting(KEEPS) + rises * (paced.$.step * PULL)) * meets, d.vec4f());
        cell.$.spaces[index].out = limitedFlow(out, space.water) + space.out * waits;
        cell.$.spaces[index].top = surface;
      }
    }),
  });

  /**
   * Sets the share of the water flowing into each space at this step that it takes: all it has
   * room for under its ceiling, the same share of every flow into it.
   */
  const accept = root.createComputePipeline({
    compute: columnKernel(({ id }) => {
      'use gpu';
      const thread = threadOf(id);
      if (unbacked(thread.zw)) return;
      const slot = id.y * VOLUME + id.x;
      const ground = cell.$.columns[slot].seen;
      const own = windowColumn(slot, ground);
      const count = window.count(slot);
      for (let k = d.u32(0); k <= count; k++) {
        let coming = d.f32(0);
        for (let side = 0; side < 4; side++) {
          const next = thread.zw + SIDES.$[side];
          const column = thread.xy + SIDES.$[side];
          const face = nearFace(column, next);
          if (face.x === FACE.window) {
            coming += windowFlows.comingOf(slot, ground, k, side, face.y, cell.$.columns[face.y].seen, d.f32(1), false).x;
          } else if (face.x === FACE.tile) {
            coming += nearFlows.comingOf(own, 0, k, side, nearBeside(column, face), 0, d.f32(1), false).x;
          }
        }
        const gap = window.gap(slot, ground, k, false);
        const scale = std.min(1, std.max(gap.y - gap.z, 0) / std.max(coming * paced.$.step, 1e-9));
        if (k === 0) cell.$.columns[slot].scale = scale;
        else cell.$.spaces[firstOf(cell.$.columns[slot].shelves) + k - 1].scale = scale;
      }
    }),
  });

  /** Whether pour `n` reaches a world column, and pours into its space `k`. */
  const pours = (n: number, column: d.v2i, slot: number, ground: number, k: number) => {
    'use gpu';
    const pour = poured.$.items[n];
    const off = d.vec2f(column - pour.at);
    return std.dot(off, off) <= pour.reach * pour.reach && pour.water !== 0 && windowFlows.intervalAt(slot, ground, pour.y) === d.i32(k);
  };

  /** Moves the water along the flows that crossed, adds the pours, and churns where water falls in. */
  const move = root.createComputePipeline({
    compute: columnKernel(({ id }) => {
      'use gpu';
      const thread = threadOf(id);
      if (unbacked(thread.zw)) return;
      const slot = id.y * VOLUME + id.x;
      const here = Cell(cell.$.columns[slot]);
      const ground = here.seen;
      let sent = d.vec4f(here.waterOut);
      let leaves = d.vec4f();
      const own = d.vec2f(ground, ground + here.water);
      const from = windowColumn(slot, ground);
      for (let side = 0; side < 4; side++) {
        const next = thread.zw + SIDES.$[side];
        const column = thread.xy + SIDES.$[side];
        const face = nearFace(column, next);
        if (face.x === FACE.window) {
          const floor = cell.$.columns[face.y].seen;
          sent = std.select(sent, d.vec4f(windowFlows.sentOf(slot, ground, d.u32(0), side, face.y, floor)), sideOf(side));
          const beside = d.vec2f(floor, cell.$.columns[face.y].top);
          if (beside.y < own.y) leaves = std.select(leaves, d.vec4f(1 - edgeOf(own, beside).joined), sideOf(side));
        } else if (face.x === FACE.tile) {
          const there = nearBeside(column, face);
          sent = std.select(sent, d.vec4f(nearFlows.sentOf(from, 0, d.u32(0), side, there, 0)), sideOf(side));
        }
      }
      let water = here.water - paced.$.step * std.dot(sent, d.vec4f(1));
      let falling = d.f32(0);
      for (let side = 0; side < 4; side++) {
        const column = thread.xy + SIDES.$[side];
        const next = thread.zw + SIDES.$[side];
        const face = nearFace(column, next);
        if (face.x === FACE.held) water += paced.$.step * along(here.waterOut, side);
        if (face.x === FACE.window) {
          const inflow = windowFlows.comingOf(slot, ground, d.u32(0), side, face.y, cell.$.columns[face.y].seen, here.scale, true);
          water += paced.$.step * inflow.x;
          falling += inflow.y;
        } else if (face.x === FACE.tile) {
          water += paced.$.step * nearFlows.comingOf(from, 0, d.u32(0), side, nearBeside(column, face), 0, here.scale, false).x;
        }
      }
      for (let n = d.u32(0); n < poured.$.count; n++) {
        if (pours(n, thread.xy, slot, ground, 0)) water += pouredStep(poured.$.items[n].water, poured.$.items[n].top, ground, water);
      }
      if (water < WET) water -= paced.$.step * DRIES;
      water = std.max(water, 0);
      cell.$.columns[slot].water = water;
      const runs = sent * (d.vec4f(1) - leaves);
      cell.$.columns[slot].drift = (runs.xz - runs.yw) / std.max(water, FILM);
      cell.$.columns[slot].churn = std.mix(here.churn, falling, 1 - lasting(1 - CHURNS.follows));
      cell.$.columns[slot].kept = d.vec4f(sent);
      cell.$.columns[slot].before = here.water;
      writeDepth(slot, water, here.churn, ground);
      // The column's other spaces trade water as the ground's does, and take what is poured at their height
      const count = countOf(here.shelves);
      for (let k = d.u32(1); k <= count; k++) {
        const index = firstOf(here.shelves) + k - 1;
        const space = Space(cell.$.spaces[index]);
        let out = d.vec4f();
        let coming = d.f32(0);
        for (let side = 0; side < 4; side++) {
          const next = thread.zw + SIDES.$[side];
          const column = thread.xy + SIDES.$[side];
          const face = nearFace(column, next);
          if (face.x === FACE.held) {
            const flux = along(space.out, side);
            out = std.select(out, d.vec4f(flux), sideOf(side));
            coming += flux;
          }
          if (face.x === FACE.window) {
            const floor = cell.$.columns[face.y].seen;
            out = std.select(out, d.vec4f(windowFlows.sentOf(slot, ground, k, side, face.y, floor)), sideOf(side));
            coming += windowFlows.comingOf(slot, ground, k, side, face.y, floor, space.scale, false).x;
          } else if (face.x === FACE.tile) {
            const there = nearBeside(column, face);
            out = std.select(out, d.vec4f(nearFlows.sentOf(from, 0, k, side, there, 0)), sideOf(side));
            coming += nearFlows.comingOf(from, 0, k, side, there, 0, space.scale, false).x;
          }
        }
        let kept = space.water - paced.$.step * std.dot(out, d.vec4f(1)) + paced.$.step * coming;
        for (let n = d.u32(0); n < poured.$.count; n++) {
          if (pours(n, thread.xy, slot, ground, k)) kept = std.max(kept + pouredStep(poured.$.items[n].water, poured.$.items[n].top, space.floor, kept), 0);
        }
        if (kept < WET) kept -= paced.$.step * DRIES;
        cell.$.spaces[index].water = std.max(kept, 0);
        cell.$.spaces[index].kept = d.vec4f(out);
      }
    }),
  });

  return { flow, accept, move };
}
