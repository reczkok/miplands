import { cameras, passes } from '@typegpu/kit';
import { d, std } from 'typegpu';
import { WATERS } from '../../terrain/terrain.ts';
import { SIDES } from '../../world/bricks.ts';
import { surfaceOf, wetOf } from '../../world/land.ts';
import { Edge, edgeOf, FILM, riseOf } from '../edges.ts';
import { CHURNS, deepOf, lineOf, maskOf, QUAD, Wave, waterline, WET } from './schema.ts';
import { create as createQuads } from './quads.ts';
import type { State } from './state.ts';
import type { Shown } from './shown.ts';

const NOWHERE = d.vec4f(0, 0, 2, 1);
const Around = d.struct({ top: d.f32, deep: d.f32, churn: d.f32, drift: d.vec2f, wet: d.f32 });

export function create(state: State, shown: Shown, foamAbout: (corner: d.v2i) => number) {
  const { held, map, shelfDraws, cornerOf, slotOf, within, mapped } = state;
  const { shownAt, columnAt, shelvesOf, shelfAt, groundUnder } = shown;

  /** Resolve a shared corner from its four columns. Water across an open lip rises only as far as the falling sheet allows */
  const aroundCorner = (corner: d.v2i, own: d.v2f) => {
    'use gpu';
    let top = d.f32(-1e9);
    let sums = d.vec4f();
    let past = d.f32(0);
    let wet = d.f32(0);
    let grounds = d.vec4f();
    let surfaces = d.vec4f();
    let heights = d.vec4f(-1e9);
    let joined = d.vec4f();

    // Each window column's ground and water's top, dry or not, for the lips about the corner
    let floors = d.vec4f();
    let levels = d.vec4f(1e9);
    for (let n = 0; n < 4; n++) {
      const column = corner - d.vec2i(n & 1, n >> 1);
      const local = column - cornerOf();
      if (!within(local)) {
        const word = map.$[WATERS + mapped(local)];
        if (!wetOf(word)) continue;
        const surface = surfaceOf(word);
        const far = d.vec2f(groundUnder(mapped(local), surface), surface);
        const rise = riseOf(far, own);
        if (rise.y > 0) top = std.max(top, rise.x);
        // It shares as a window column does, as far as the side between them would join
        past += std.select(rise.y, rise.y * edgeOf(own, far).joined, surface < own.y);
        continue;
      }
      const water = shownAt(slotOf(column));
      floors[n] = held.$.columns[slotOf(column)].seen;
      levels[n] = floors[n] + water;
      if (water <= WET) continue;
      grounds[n] = floors[n];
      surfaces[n] = levels[n];
      const rise = riseOf(d.vec2f(grounds[n], surfaces[n]), own);
      heights[n] = rise.x;
      joined[n] = rise.y;
    }

    // A four-column corner needs at most three rounds to propagate a height
    for (let link = 0; link < 3; link++) {
      for (let n = 0; n < 4; n++) {
        for (let m = 0; m < 4; m++) {
          if (joined[m] <= 0 || joined[n] >= 1 || surfaces[n] <= surfaces[m]) continue;
          const edge = edgeOf(d.vec2f(grounds[n], surfaces[n]), d.vec2f(grounds[m], surfaces[m]));
          heights[n] = std.max(heights[n], std.mix(heights[m], surfaces[n], joined[m] * edge.joined));
          joined[n] = std.max(joined[n], joined[m] * edge.joined);
        }
      }
    }

    // Average drift, depth and churn only over connected water. The pool below an open fall flows independently
    let shares = d.f32(0);
    for (let n = 0; n < 4; n++) {
      if (joined[n] <= 0) continue;
      const slot = slotOf(corner - d.vec2i(n & 1, n >> 1));
      const there = held.$.columns[slot];
      top = std.max(top, heights[n]);
      let share = joined[n];
      if (surfaces[n] < own.y) share *= edgeOf(own, d.vec2f(grounds[n], surfaces[n])).joined;
      sums += d.vec4f(shownAt(slot), there.churn, there.drift) * share;
      shares += share;
      wet += joined[n];
    }

    // When all four columns share a water body, preserve a planar slope through their tops
    let body = d.f32(1);
    for (let n = 0; n < 4; n++) {
      if (levels[n] > 1e8 || levels[n] - floors[n] <= WET) body = 0;
    }
    for (let side = 0; side < 4 && body > 0; side++) {
      // Column pairs across x are (0, 1) and (2, 3). Across z they are (0, 2) and (1, 3)
      const n = std.select(side - 2, side * 2, side < 2);
      const m = n + std.select(2, 1, side < 2);
      body = std.min(body, edgeOf(d.vec2f(floors[n], levels[n]), d.vec2f(floors[m], levels[m])).joined);
    }
    if (body > 0) {
      const slope = d.vec2f(levels.x + levels.z - levels.y - levels.w, levels.x + levels.y - levels.z - levels.w) * 0.5;
      const plane = (levels.x + levels.y + levels.z + levels.w) * 0.25 + (std.abs(slope.x) + std.abs(slope.y)) * 0.5;
      top = std.mix(top, plane, body);
    }

    // Clip a partly joined corner to the lip so the surface meets the falling sheet
    let lip = d.f32(-1e9);
    let open = d.f32(0);
    let brink = d.f32(0);
    for (let n = 0; n < 4; n++) {
      if (levels[n] - floors[n] <= WET || levels[n] > 1e8) continue;
      const column = corner - d.vec2i(n & 1, n >> 1);
      for (let k = 1; k < 3; k++) {
        const m = n ^ k;
        if (levels[m] >= levels[n]) continue;
        const edge = edgeOf(d.vec2f(floors[n], levels[n]), d.vec2f(floors[m], levels[m]));
        if (edge.kind !== Edge.open) continue;
        lip = std.max(lip, levels[n]);
        open = std.max(open, 1 - edge.joined);

        // Its drift leaves out what goes over open sides, so the flux comes from its flows
        const lipped = held.$.columns[slotOf(column)];
        const runs = std.max(std.dot(lipped.kept.xz - lipped.kept.yw, d.vec2f(corner - d.vec2i(m & 1, m >> 1) - column)), 0);
        const deep = deepOf(d.vec3f(floors[n], 1e9, levels[n]), d.vec3f(floors[m], 1e9, levels[m]));
        brink = std.max(brink, joined[n] * (1 - edge.joined) * (runs / deep) * std.max(levels[n] - levels[m] - CHURNS.drop, 0));
      }
    }
    if (open > 0) top = std.mix(top, std.min(top, lip), open);
    const mean = 1 / std.max(shares, 1e-4);
    return Around({ top, deep: sums.x * mean, churn: sums.y * mean + brink, drift: sums.zw * mean, wet: wet + past });
  };

  /** Split through the diagonal with the stronger pair of exposed tips so each triangle slopes down to its lip */
  const splitsAcross = (column: d.v2i, own: d.v2f) => {
    'use gpu';
    // How open the column's sides stand towards lower water: +x, -x, +z and -z
    let open = d.vec4f();
    for (let side = 0; side < 4; side++) {
      const there = columnAt(column + SIDES.$[side]);
      const level = there.x + there.y;
      if (there.x < 0 || level >= own.y) continue;
      const edge = edgeOf(own, d.vec2f(there.x, level));
      if (edge.kind === Edge.open) open[side] = 1 - edge.joined;
    }
    // Its own and far corners lie between -x and -z and between +x and +z, the others between +x and -z and between -x and +z
    return std.min(open.y, open.w) + std.min(open.x, open.z) > std.min(open.x, open.w) + std.min(open.y, open.z);
  };

  const quads = createQuads(state, shown, foamAbout, { aroundCorner, splitsAcross });

  const cornerWave = (world: d.v3f, normal: d.v3f, deep: number, drift: d.v2f, churn: number) => {
    'use gpu';
    const view = cameras.current.$;
    return Wave({
      position: view.viewProjection * d.vec4f(world, 1),
      near: world - view.position,
      normal: d.vec3f(normal),
      deep,
      drift: d.vec2f(drift),
      churn,
    });
  };
  const dry = () => {
    'use gpu';
    return Wave({ position: NOWHERE, near: d.vec3f(), normal: d.vec3f(0, 1, 0), deep: 0, drift: d.vec2f(), churn: 0 });
  };

  const waveAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corner = quads.cornerAt(vertexIndex, instanceIndex);
    return cornerWave(corner.world, corner.normal, corner.deep, corner.drift, corner.churn);
  };

  /**
   * The height of the water's surface over a point in the window, as its quads draw it across the
   * column's corners; -1e9 outside the window or where the column holds no water.
   */
  const surfaceAt = (xz: d.v2f) => {
    'use gpu';
    const column = d.vec2i(std.floor(xz));
    const own = columnAt(column);
    if (own.x < 0 || own.y <= WET) return d.f32(-1e9);
    const water = d.vec2f(own.x, own.x + own.y);
    const low = aroundCorner(column, water).top;
    const across = aroundCorner(column + d.vec2i(1, 0), water).top;
    const along = aroundCorner(column + d.vec2i(0, 1), water).top;
    const high = aroundCorner(column + d.vec2i(1, 1), water).top;
    // Sample the same diagonal used to draw this quad
    const f = xz - d.vec2f(column);
    if (splitsAcross(column, water)) {
      if (f.x >= f.y) return low + (across - low) * f.x + (high - across) * f.y;
      return low + (along - low) * f.y + (high - along) * f.x;
    }
    if (f.x + f.y < 1) return low + (across - low) * f.x + (along - low) * f.y;
    return high + (along - high) * (1 - f.x) + (across - high) * (1 - f.y);
  };

  /** A neighbouring interval can join this corner only if its ceiling clears the shelf floor. Apply the same edge rule as ground water */
  const aroundShelf = (corner: d.v2i, floor: number, surface: number) => {
    'use gpu';
    const own = d.vec2f(floor, surface);
    let top = d.f32(-1e9);
    let sums = d.vec3f();
    let wet = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const column = corner - d.vec2i(n & 1, n >> 1);
      if (!within(column - cornerOf())) continue;
      const there = held.$.columns[slotOf(column)];
      const water = shownAt(slotOf(column));
      if (water > WET && there.ceiling > floor) {
        const rise = riseOf(d.vec2f(there.seen, there.seen + water), own);
        if (rise.y > 0) top = std.max(top, rise.x);
        sums += d.vec3f(water, there.drift) * rise.y;
        wet += rise.y;
      }
      const shelves = shelvesOf(column);
      for (let k = d.u32(0); k < shelves.y; k++) {
        const space = shelfAt(shelves.x + k);
        if (space.water <= WET || space.ceiling <= floor) continue;
        const rise = riseOf(d.vec2f(space.floor, space.floor + space.water), own);
        if (rise.y > 0) top = std.max(top, rise.x);
        sums += d.vec3f(space.water, (space.kept.xz - space.kept.yw) / std.max(space.water, FILM)) * rise.y;
        wet += rise.y;
      }
    }
    const mean = 1 / std.max(wet, 1e-4);
    return Around({ top, deep: sums.x * mean, churn: 0, drift: sums.yz * mean, wet });
  };

  const shelfWave = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const space = shelfAt(held.$.base + instanceIndex);
    if (space.water <= WET) return dry();
    const corner = held.$.columns[space.slot].owner + QUAD.$[vertexIndex % 6];
    const surface = space.floor + space.water;
    const here = aroundShelf(corner, space.floor, surface);
    let heights = d.vec4f();
    for (let side = 0; side < 4; side++) {
      const there = aroundShelf(corner + SIDES.$[side], space.floor, surface);
      heights += maskOf(side) * std.mix(here.top, there.top, std.min(there.wet, 1));
    }
    const normal = d.vec3f(heights.y - heights.x, 2, heights.w - heights.z);
    return cornerWave(d.vec3f(corner.x, here.top, corner.y), normal, here.deep, here.drift, d.f32(0));
  };

  return {
    surfaceAt,
    quads,
    /**
     * The water's surface over the window into the waterline the sea reads. The waterline's depth
     * starts at the land's, so the land hides what lies behind it before it shades.
     */
    water: passes.drawing({
      label: 'water',
      Vertex: Wave,
      at: waveAt,
      pixelOf: lineOf,
      color: waterline,
      primitive: { cullMode: 'none' },
      draw: quads.draw,
    }),
    waterDepth: passes.drawing({ label: 'water depth', Vertex: Wave, at: waveAt, primitive: { cullMode: 'none' }, draw: quads.draw }),
    shelves: passes.drawing({
      label: 'shelves',
      Vertex: Wave,
      at: shelfWave,
      pixelOf: lineOf,
      color: waterline,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.drawIndirect(shelfDraws),
    }),
    shelvesDepth: passes.drawing({
      label: 'shelves depth',
      Vertex: Wave,
      at: shelfWave,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.drawIndirect(shelfDraws),
    }),
  };
}
