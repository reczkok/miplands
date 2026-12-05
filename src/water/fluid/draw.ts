import { cameras, passes } from '@typegpu/kit';
import { d, std } from 'typegpu';
import { WATERS } from '../../terrain/terrain.ts';
import { SIDES } from '../../world/bricks.ts';
import { VOLUME } from '../../world/cells.ts';
import { surfaceOf, wetOf } from '../../world/land.ts';
import { Edge, edgeOf, FILM, riseOf } from '../edges.ts';
import { beds, CHURNS, deepOf, foamChurn, lineOf, maskOf, QUAD, Wave, waterline, WET } from './schema.ts';
import type { State } from './state.ts';
import type { Shown } from './shown.ts';

/** The columns at the window's edge over which its water's drift fades to the far water's none. */
const EDGE_RUNS = 8;
const NOWHERE = d.vec4f(0, 0, 2, 1);
/** What the water joins about a corner: the height it meets it at, its depth, churn and drift, and how much of it joins. */
const Around = d.struct({ top: d.f32, deep: d.f32, churn: d.f32, drift: d.vec2f, wet: d.f32 });

/** The window's water drawn into the waterline: a quad over each column and each other space that holds water. */
export function create(state: State, shown: Shown, foamAbout: (corner: d.v2i) => number) {
  const { held, map, shelfDraws, cornerOf, slotOf, within, mapped } = state;
  const { shownAt, columnAt, shelvesOf, shelfAt, groundUnder } = shown;

  /**
   * About a corner where four columns meet, the height a quad over a column whose water stands on
   * `own.x` up to `own.y` meets it at, the mean depth, drift and churn of the water it joins there,
   * and how much of it it joins, which weighs the corner in the normals of the quads beside it.
   * Water below an open side in the window counts, so a lip's surface leans toward its fall across
   * its last cell, as water draws down over a brink; the far water past the window counts only as
   * far as the side would join, so a far lip does not lean down the whole fall. Water rises to each
   * column's as the side between them is, by `edgeOf`: wholly to a lower top or up a submerged
   * side, partly over the hand-over, not at all up an open side, where a fall carries the water
   * down instead. It rises in turn to what those columns' water rises to, so every quad of one body
   * of water meets the corner at one height, also where the ground steps under it. Past the
   * window's edge the far water, as level 0 lays it, joins by the same rule, so the window's edge
   * meets the far water's tops.
   */
  const aroundCorner = (corner: d.v2i, own: d.v2f) => {
    'use gpu';
    let top = d.f32(-1e9);
    let sums = d.vec4f();
    let past = d.f32(0);
    let wet = d.f32(0);
    // Each wet column's ground and top, how high its water raises the corner and how much of it joins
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
    // A chain through four columns is at most three sides long
    for (let link = 0; link < 3; link++) {
      for (let n = 0; n < 4; n++) {
        for (let m = 0; m < 4; m++) {
          if (joined[m] <= 0 || joined[n] >= 1 || surfaces[n] <= surfaces[m]) continue;
          const edge = edgeOf(d.vec2f(grounds[n], surfaces[n]), d.vec2f(grounds[m], surfaces[m]));
          // As far up as the side lets it, and no further than the column it rises through is joined
          heights[n] = std.max(heights[n], std.mix(heights[m], surfaces[n], joined[m] * edge.joined));
          joined[n] = std.max(joined[n], joined[m] * edge.joined);
        }
      }
    }
    // The water's depth, churn and drift come from the columns it joins, but water below this one
    // across an open side, as the pool under a fall, runs apart from it: it shares as far as the
    // side between them would join, so a lip's corners keep the lip's running water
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
    // Where the corner's four columns are one body of water, the corner lies on the plane through
    // their tops, at its highest column. Where the tops lie on a plane, as over a lake or a steady
    // slope, that is the highest top. Down a stair the depth wobbles from row to row, and the
    // highest top alone would tilt every other triangle; the plane cancels the wobble and keeps
    // the stair's slope. It holds as far as the corner's least joined side does, and every quad
    // that meets the corner finds the same plane
    let body = d.f32(1);
    for (let n = 0; n < 4; n++) {
      if (levels[n] > 1e8 || levels[n] - floors[n] <= WET) body = 0;
    }
    for (let side = 0; side < 4 && body > 0; side++) {
      // The sides about the corner: across x between columns 0 and 1 and 2 and 3, across z between 0 and 2 and 1 and 3
      const n = std.select(side - 2, side * 2, side < 2);
      const m = n + std.select(2, 1, side < 2);
      body = std.min(body, edgeOf(d.vec2f(floors[n], levels[n]), d.vec2f(floors[m], levels[m])).joined);
    }
    if (body > 0) {
      const slope = d.vec2f(levels.x + levels.z - levels.y - levels.w, levels.x + levels.y - levels.z - levels.w) * 0.5;
      const plane = (levels.x + levels.y + levels.z + levels.w) * 0.25 + (std.abs(slope.x) + std.abs(slope.y)) * 0.5;
      top = std.mix(top, plane, body);
    }
    // Where water falls from a column over an open side at this corner, the surface meets the
    // corner no higher than that lip, as far as the side stands open, so it comes down to the
    // sheet even where the lip's column also joins deeper water, as down a diagonal stair. The
    // lips are the corner's own, whichever column's quad asks, so quads that met still meet.
    // Water running toward an open side churns before it goes over, as hard as it will churn the
    // water it lands in, as the steps count it: the flux it carries toward the side over the depth
    // across the side, times how far past `CHURNS.drop` it falls, as far as the side stands open.
    // A step's spill no higher than that stays clear, as its landing does. The water a quad joins
    // carries it, so it fades in across the lip's last cell
    let lip = d.f32(-1e9);
    let open = d.f32(0);
    let brink = d.f32(0);
    for (let n = 0; n < 4; n++) {
      if (levels[n] - floors[n] <= WET || levels[n] > 1e8) continue;
      const column = corner - d.vec2i(n & 1, n >> 1);
      // The columns beside it about the corner, along x and along z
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

  /**
   * Whether the water's quad over a column whose water stands on `own.x` up to `own.y` splits along
   * the diagonal from its own corner to its far corner rather than the other: where its tips weigh
   * more on it. A tip is a corner where both of the column's sides about it fall open, and weighs as
   * far as the less open of them stands open, as the lip cap reads them. Each triangle then rises
   * from its own lip to the water behind it, as over a straight lip, where along a staircase's lip
   * one would lie flat on the lip's film and the other carry the whole rise
   */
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

  /** The corner of the quad over a column, whether its water covers it, and which of `QUAD`'s corners it is. */
  const quadOf = (vertexIndex: number) => {
    'use gpu';
    const quad = std.intdiv(vertexIndex, 6);
    const column = d.vec2i(d.i32(quad % VOLUME), d.i32(std.intdiv(quad, VOLUME))) + cornerOf();
    const there = columnAt(column);
    const covered = there.y > WET;
    let corner = d.i32(vertexIndex % 6);
    if (covered && splitsAcross(column, d.vec2f(there.x, there.x + there.y))) corner += 6;
    return d.vec4i(column + QUAD.$[corner], d.i32(covered), corner);
  };

  /** A wave's corner as the eye sees it, with the normal across the heights about it. */
  const cornerWave = (world: d.v3f, heights: d.v4f, deep: number, drift: d.v2f, churn: number) => {
    'use gpu';
    const view = cameras.current.$;
    return Wave({
      position: view.viewProjection * d.vec4f(world, 1),
      near: world - view.position,
      normal: d.vec3f(heights.y - heights.x, 2, heights.w - heights.z),
      deep,
      drift: d.vec2f(drift),
      churn,
    });
  };
  const dry = () => {
    'use gpu';
    return Wave({ position: NOWHERE, near: d.vec3f(), normal: d.vec3f(0, 1, 0), deep: 0, drift: d.vec2f(), churn: 0 });
  };

  /** The water's surface: a quad over each column that holds water, a corner's normal across its neighbours. */
  const waveAt = (vertexIndex: number) => {
    'use gpu';
    const corner = quadOf(vertexIndex);
    if (corner.z === 0) return dry();
    const column = columnAt(corner.xy - QUAD.$[corner.w]);
    const own = d.vec2f(column.x, column.x + column.y);
    const here = aroundCorner(corner.xy, own);
    let heights = d.vec4f();
    for (let side = 0; side < 4; side++) {
      const there = aroundCorner(corner.xy + SIDES.$[side], own);
      heights += maskOf(side) * std.mix(here.top, there.top, std.min(there.wet, 1));
    }
    // The far water past the window's edge runs nowhere: the drift, with its white water and carried
    // ripples, fades out over the outermost columns so the two meet without a line
    const local = corner.xy - cornerOf();
    const edge = std.min(std.min(local.x, local.y), std.min(VOLUME - local.x, VOLUME - local.y));
    const world = d.vec3f(d.f32(corner.x), here.top, d.f32(corner.y));
    return cornerWave(world, heights, here.deep, here.drift * std.saturate(d.f32(edge) / EDGE_RUNS), std.max(here.churn, foamChurn(foamAbout(corner.xy))));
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
    // The quad's two triangles meet along the diagonal its tips choose, as `splitsAcross` says
    const f = xz - d.vec2f(column);
    if (splitsAcross(column, water)) {
      if (f.x >= f.y) return low + (across - low) * f.x + (high - across) * f.y;
      return low + (along - low) * f.y + (high - along) * f.x;
    }
    if (f.x + f.y < 1) return low + (across - low) * f.x + (along - low) * f.y;
    return high + (along - high) * (1 - f.x) + (across - high) * (1 - f.y);
  };

  /**
   * About a corner where four columns meet, the height a quad over the space on `floor` with its
   * surface at `surface` meets it at, of the water in the spaces open to it, the ground's and the
   * others', their mean depth and drift, and how much of them it joins. A space is open to it where
   * its ceiling lies over `floor`, and it joins their water as `aroundCorner` joins the window's,
   * by the side between them, so water stepping down from space to space meets at the steps
   * rather than lying flat in each column.
   */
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

  /** The water of the spaces over the ground's: a quad over each space that holds water, the last laying's. */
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
    return cornerWave(d.vec3f(d.f32(corner.x), here.top, d.f32(corner.y)), heights, here.deep, here.drift, d.f32(0));
  };

  /** Whether a wave's fragment stands in front of the land drawn under it. */
  const cutout = (wave: d.Infer<typeof Wave>) => {
    'use gpu';
    return wave.position.z <= std.textureLoad(beds.$.depth, d.vec2i(wave.position.xy), 0);
  };
  const quads = (pass: { draw(count: number): void }) => pass.draw(6 * VOLUME * VOLUME);

  return {
    surfaceAt,
    /** The water's surface over the window into the waterline the sea reads, behind the land. */
    water: passes.drawing({ label: 'water', Vertex: Wave, at: waveAt, cutout, pixelOf: lineOf, color: waterline, primitive: { cullMode: 'none' }, draw: quads }),
    /** The water's surface in depth alone, for TAA to follow it and for what flies over it. */
    waterDepth: passes.drawing({ label: 'water depth', Vertex: Wave, at: waveAt, primitive: { cullMode: 'none' }, draw: quads }),
    /** The water in the spaces over the ground's, into the waterline as `water` draws. */
    shelves: passes.drawing({
      label: 'shelves',
      Vertex: Wave,
      at: shelfWave,
      cutout,
      pixelOf: lineOf,
      color: waterline,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.drawIndirect(shelfDraws),
    }),
    /** The same in depth alone. */
    shelvesDepth: passes.drawing({
      label: 'shelves depth',
      Vertex: Wave,
      at: shelfWave,
      primitive: { cullMode: 'none' },
      draw: (pass) => pass.drawIndirect(shelfDraws),
    }),
  };
}
