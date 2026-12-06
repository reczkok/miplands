import { cameras } from '@typegpu/kit';
import { d, std } from 'typegpu';
import { QUARTERED } from '../render/lod.ts';
import { smoothedIn, turnedIn } from '../render/faces/fades.ts';
import { levelReach, SPAN, WATERS } from '../terrain/terrain.ts';
import { heightOf, seaOf, surfaceOf, wetOf } from '../world/land.ts';
import { LEVEL, NEAR, VOLUME } from '../world/cells.ts';
import { WET, type Fluid, type waveOf } from './fluid.ts';
import { Held, type Levels } from './held.ts';

/** The cells past the window's edge over which a drained lake's plane eases from the window's level to its own. */
const EASED = 16;

/**
 * Where a pixel's ray meets the water, if it does before the land, and what of the water: how far
 * along the ray, how far the land's depth may be off there, how much the levels' exact heights take
 * over from it, the plane's level, the levels the pixel shows and the one it crossed, and whether
 * it met the sea's plane, a far lake's, or the plane where it reaches past the sea's cells.
 */
export const Met = d.struct({
  found: d.bool,
  distance: d.f32,
  blur: d.f32,
  exact: d.f32,
  flat: d.f32,
  shows: d.vec2i,
  crossed: d.i32,
  plane: d.bool,
  lake: d.bool,
  reaching: d.bool,
});

/**
 * The sea's plane past the window, the lakes the far land holds, and the shores under both: where a
 * ray meets them and the land under the point it meets.
 */
export function create(fluid: Fluid, maps: Levels) {
  const { map, where, spacingOf, indexOf, wetAt, withShelf, shelfIn, waterWordAt, bandOf } = maps;

  /**
   * Whether the sea's plane reaches past the sea's cells into the cell of `level`'s map at `xz`: a
   * dry cell whose land stands over the sea's surface, beside a cell of the sea, where the land's
   * blended heights find the shore as the land far off is drawn smoothed across its cells. A cell
   * under the surface that holds no sea, a pit or a basin, stays dry.
   */
  const besideSea = (level: number, xz: d.v2f) => {
    'use gpu';
    const cell = std.clamp(d.vec2i(std.floor((xz - d.vec2f(where.$.levels[level].xy)) / spacingOf(level))), d.vec2i(1), d.vec2i(SPAN - 2));
    const own = indexOf(level, cell);
    if (wetOf(map.$[WATERS + own]) || d.f32(heightOf(map.$[own])) < LEVEL) return false;
    for (let n = 0; n < 9; n++) {
      const word = map.$[WATERS + indexOf(level, cell + d.vec2i(n % 3 - 1, std.intdiv(n, 3) - 1))];
      if (seaOf(word) && surfaceOf(word) > LEVEL - 0.05) return true;
    }
    return false;
  };
  /** The surface of the highest lake of `level`'s map within `within`, at most half a cell, of `xz`, or -1 where none lies so near. */
  const lakeNear = (level: number, xz: d.v2f, within: number) => {
    'use gpu';
    const p = (xz - d.vec2f(where.$.levels[level].xy)) / spacingOf(level);
    const corner = std.clamp(d.vec2i(std.floor(p - 0.5)), d.vec2i(), d.vec2i(SPAN - 2));
    let lake = d.f32(-1);
    for (let n = 0; n < 4; n++) {
      const there = corner + d.vec2i(n & 1, n >> 1);
      const word = map.$[WATERS + indexOf(level, there)];
      const off = std.max(std.max(d.vec2f(there) - p, p - d.vec2f(there) - 1), d.vec2f());
      if (wetOf(word) && !seaOf(word) && std.length(off) <= within) lake = std.max(lake, surfaceOf(word));
    }
    return lake;
  };
  /**
   * The surface of the highest lake over `level`'s land at `xz`, or -1 where none lies there: a
   * lake's own cells, and the half cell beside them its bank holds over the land its shore draws
   * under it, as far as the land there has `smoothed` from blocks to its shore, and once the land
   * has `turned` toward the coarser level's, the coarser level's lakes' own cells, where it sinks
   * toward their floor.
   */
  const lakeBeside = (level: number, xz: d.v2f, smoothed: number, turned: number) => {
    'use gpu';
    const lake = lakeNear(level, xz, 0.5 * smoothed);
    if (turned <= 0) return lake;
    return std.max(lake, lakeNear(level + 1, xz, d.f32(0)));
  };
  /** The ground of the cell at an index of the levels' maps about height `y`, at least `least` unless it holds the sea. */
  const groundOver = (cell: number, least: number, y: number) => {
    'use gpu';
    const held = wetAt(cell, y);
    return std.select(std.max(held.ground, least), held.ground, held.sea);
  };
  /**
   * The level of a lake drained under the sea's surface at a point of a level's map, blended
   * between the cells' middles as the land's heights are, so a lake that slopes as it drains draws
   * as one surface rather than a flat step a cell; a cell that holds no such lake takes `own`.
   */
  const drainedAt = (level: number, xz: d.v2f, own: number) => {
    'use gpu';
    const local = (xz - d.vec2f(where.$.levels[level].xy)) / spacingOf(level) - 0.5;
    const cell = d.vec2i(std.floor(local));
    const t = local - d.vec2f(cell);
    let levels = d.vec4f(own);
    for (let n = 0; n < 4; n++) {
      const word = map.$[WATERS + indexOf(level, cell + d.vec2i(n & 1, n >> 1))];
      if (seaOf(word) && surfaceOf(word) < LEVEL - 0.05) levels[n] = surfaceOf(word);
    }
    return std.mix(std.mix(levels.x, levels.y, t.x), std.mix(levels.z, levels.w, t.x), t.y);
  };

  /**
   * The land under a point of the surface, from the level that serves it: the ground of its
   * column, the stretch its water lies on, blended by `smooth`, and wherever that level's land is
   * drawn as one surface rather than blocks, towards the heights around it, so a shore follows the
   * land's contour rather than its cells, how far the point lies from the nearest column that
   * stands out of the water, and the level's spacing. The sea's depth, tint and foam come from
   * these exact heights, not from the depth buffer, whose precision far off is coarser than a
   * shore's lip.
   * Over the window, whose columns level 0 holds, a column stands out where the fluid holds no
   * water, so the window's water and the sea's find their shores alike. The blend takes the land
   * of cells that hold no sea at `least`, so a dry cell under the sea's surface, a pit or a basin,
   * draws no shore toward it. Every read keeps to the level's map, its edge cells standing for
   * what lies past it. Unless `grounded` asks for the land, only how far the shore lies is found.
   */
  const shoreAt = (at: d.v3f, smooth: number, served: number, least: number, grounded: boolean) => {
    'use gpu';
    const xz = at.xz;
    const column = d.vec2i(std.floor(xz));
    const windowed = fluid.inside(column);
    const level = std.select(served, 0, windowed);
    const spacing = spacingOf(level);
    const blend = std.max(smooth, smoothedIn(level + 1, levelReach(std.abs(at - cameras.current.$.position))));
    const local = (xz - d.vec2f(where.$.levels[level].xy)) / spacing;
    const cell = d.vec2i(std.floor(local));
    const own = indexOf(level, cell);
    // Over the window its own columns find the shore: the map's cell matters there only for the land
    // or where the columns about the point reach past the window's edge
    let here = Held({ wet: false, sea: false, surface: 0, ground: 0 });
    let shelved = false;
    if (!windowed || grounded || !(fluid.inside(column - 1) && fluid.inside(column + 1))) {
      const shelf = shelfIn(own, at.y);
      here = withShelf(own, shelf);
      // On water in a space over the ground's, water standing lower beside is no more than land
      shelved = shelf.y > -1e8;
    }
    const inside = local - d.vec2f(cell);
    // The floor the window's water at `at` stands on
    let floor = d.f32(0);
    if (windowed) floor = fluid.spaceAt(column, at.y).x;
    let nearest = d.f32(2);
    for (let n = 0; n < 9; n++) {
      const offset = d.vec2i(n % 3 - 1, std.intdiv(n, 3) - 1);
      const there = cell + offset;
      const column = d.vec2i(where.$.levels[0].xy) + there;
      let dry = false;
      if (windowed && fluid.inside(column)) {
        // A dry column is shore where land stands at the surface or its floor about as high as the
        // water's; one stepping down from it is a drop past an open lip, which water falls over
        const space = fluid.spaceAt(column, at.y);
        dry = fluid.waterBy(column, at.y) < -1e8 && (space.z === -1 || space.x >= floor - 0.5);
      } else {
        let held = Held(here);
        if (n !== 4) held = wetAt(indexOf(level, there), at.y);
        dry = !held.wet || held.surface <= held.ground || (shelved && held.surface < at.y - 1);
      }
      if (dry) {
        const apart = std.max(std.abs(inside - d.vec2f(offset) - 0.5) - 0.5, d.vec2f());
        nearest = std.min(nearest, std.length(apart));
      }
    }
    // Unblended, the land is the cell's own ground; unasked, nothing reads it
    if (!grounded || blend <= 0) return d.vec2f(here.ground, nearest * spacing);
    const corner = d.vec2i(std.floor(local - 0.5));
    const t = local - 0.5 - d.vec2f(corner);
    const near = std.mix(groundOver(indexOf(level, corner), least, at.y), groundOver(indexOf(level, corner + d.vec2i(1, 0)), least, at.y), t.x);
    const far = std.mix(groundOver(indexOf(level, corner + d.vec2i(0, 1)), least, at.y), groundOver(indexOf(level, corner + d.vec2i(1, 1)), least, at.y), t.x);
    const blended = std.mix(near, far, t.y);
    return d.vec2f(std.mix(here.ground, blended, blend), nearest * spacing);
  };

  /** How far along a ray it meets the sea's plane. */
  const planeAlong = (ray: ReturnType<typeof cameras.rayOf>) => {
    'use gpu';
    const down = -ray.direction.y;
    return (cameras.current.$.position.y - LEVEL) / std.select(down, d.f32(1e-5), std.abs(down) < 1e-5);
  };
  /**
   * How far the land's depth `depth`, `reach` along a ray, may be off along it, and how much the
   * levels' exact heights take over from it.
   */
  const blurOf = (depth: number, reach: number) => {
    'use gpu';
    const view = cameras.current.$;
    // From one step of the depth buffer there, and as far as it may be at the nearest near plane,
    // which no move of the eye changes
    const step = std.abs(cameras.distanceOf(view, depth * (1 - 1.2e-7)) - cameras.distanceOf(view, depth));
    const coarsest = (reach * reach * 1.2e-7) / NEAR;
    // Far off, where a step of the depth buffer may span cells, the plane's water takes how deep
    // it lies from the levels' exact heights, or its depth and rims would turn with every move or
    // with the near plane; the depth then only finds land standing well in front of it
    const exact = std.smoothstep(0.5, 2, coarsest);
    return d.vec2f(std.mix(0.03 + step * 1.5, coarsest * 5.5, exact), exact);
  };
  /**
   * Whether no water lies in front of the land `reach` along a ray, give or take `blur`: neither
   * the window's nor a box's, `waved` along it, nor the sea's plane, `meets` along it, nor a far
   * lake's, `lakeT` along it.
   */
  const dryTo = (reach: number, blur: number, waved: number, meets: number, lakeT: number) => {
    'use gpu';
    return waved >= reach + blur && (meets <= 0 || meets >= reach + blur) && lakeT >= reach;
  };
  /**
   * Whether a ray that does not fall, which meets no far lake, meets no water before the land as
   * `meetAt` finds it, without the levels the land was drawn from.
   */
  const missesAt = (ray: ReturnType<typeof cameras.rayOf>, depth: number, reach: number, wave: ReturnType<typeof waveOf>) => {
    'use gpu';
    return -ray.direction.y <= 1e-4 && dryTo(reach, blurOf(depth, reach).x, wave.distance, planeAlong(ray), d.f32(1e9));
  };

  /**
   * Where a pixel's ray meets the water: the window's or a far box's, as the waterline's `wave`
   * holds it, the sea's plane, or a far lake's surface; or that it meets none before the land,
   * `reach` along it, with depth `depth`. `drew` holds the levels the land at the pixel was drawn
   * from, where it holds land.
   */
  const meetAt = (ray: ReturnType<typeof cameras.rayOf>, depth: number, reach: number, drew: d.v2i, wave: ReturnType<typeof waveOf>) => {
    'use gpu';
    const view = cameras.current.$;
    const down = -ray.direction.y;
    let meets = planeAlong(ray);
    const blurred = blurOf(depth, reach);
    const blur = blurred.x;
    const exact = blurred.y;
    // A far lake's surface, which reaches into the dry cells beside it over the land its shore draws under it
    let lake = d.f32(-1);
    let lakeT = d.f32(1e9);
    if (depth > 0 && down > 1e-4 && drew.x >= QUARTERED) {
      const at = ray.origin + ray.direction * reach;
      const far = levelReach(std.abs(at - view.position));
      lake = lakeBeside(drew.x, at.xz, smoothedIn(drew.x + 1, far), turnedIn(drew.x + 1, far));
      if (lake >= 0) lakeT = std.select(d.f32(1e9), (view.position.y - lake) / down, view.position.y > lake);
    }
    // No water lies in front of the land: neither the window's nor a box's, nor the sea's plane or a lake's
    if (dryTo(reach, blur, wave.distance, meets, lakeT)) {
      return Met({ found: false, distance: 0, blur, exact, flat: LEVEL, shows: d.vec2i(), crossed: 0, plane: false, lake: false, reaching: false });
    }
    // Where the ray meets the sea's plane, which holds beyond the window where either level whose
    // land the pixel may draw holds the sea, or over the sky either level about the crossing, or
    // the cell it crosses lies beside the sea, and the window's water and the far boxes
    let crossing = ray.origin + ray.direction * meets;
    let shows = bandOf(crossing);
    if (depth > 0) shows = d.vec2i(drew);
    // A sea-level lake drained under the sea's surface draws as the sea at its own level. A ray
    // that meets the sea's surface over the window and leaves the window before meeting its water
    // finds that level where it leaves, and across the `EASED` cells past the window's edge the
    // plane eases from the window's level there to its own, so the two meet without a gap or step
    let flat = d.f32(LEVEL);
    let probe = crossing.xz;
    let leaves = d.f32(0);
    let exits = d.f32(-1);
    let across = d.f32(0);
    if (down > 1e-4 && fluid.inside(d.vec2i(std.floor(ray.origin.xz)))) {
      const low = d.vec2f(fluid.cornerOf());
      const side = std.select(low, low + VOLUME, std.gt(ray.direction.xz, d.vec2f()));
      const toward = std.select((side - ray.origin.xz) / ray.direction.xz, d.vec2f(1e9), std.lt(std.abs(ray.direction.xz), d.vec2f(1e-6)));
      exits = std.min(toward.x, toward.y);
      across = std.select(std.abs(ray.direction.x), std.abs(ray.direction.z), toward.y < toward.x);
      if (fluid.inside(d.vec2i(std.floor(crossing.xz))) && wave.distance >= exits + 0.01) {
        leaves = exits + 0.01;
        probe = ray.origin.xz + ray.direction.xz * leaves;
      }
    }
    // The ray meets a drained lake between where it leaves the window, or meets the sea's surface,
    // and where it meets the land, which a draining lake may slope across: its level at each end,
    // where that end holds it, else the other end's, and in between, the line that joins them
    const finest = seaOf(waterWordAt(shows.x, probe));
    const met = std.select(waterWordAt(shows.y, probe), waterWordAt(shows.x, probe), finest);
    const from = std.max(meets, leaves);
    const ground = (ray.origin + ray.direction * std.min(reach, from + 1e5)).xz;
    const landWord = std.select(waterWordAt(shows.y, ground), waterWordAt(shows.x, ground), seaOf(waterWordAt(shows.x, ground)));
    const outsideLand = depth > 0 && reach > from && !fluid.inside(d.vec2i(std.floor(ground))) && seaOf(landWord);
    const near = seaOf(met) && surfaceOf(met) < LEVEL - 0.05;
    const beyond = outsideLand && surfaceOf(landWord) < LEVEL - 0.05;
    if ((near || beyond) && down > 1e-4) {
      const start = std.select(surfaceOf(landWord), surfaceOf(met), near);
      const end = std.select(start, surfaceOf(landWord), beyond);
      const rise = (end - start) / std.max(reach - from, 1e-3);
      const sloped = from + std.max(view.position.y - down * from - start, 0) / std.max(down + rise, 1e-4);
      // Where the ray meets the level blended about where it meets that line
      flat = view.position.y - down * sloped;
      flat = drainedAt(std.select(shows.y, shows.x, finest), (ray.origin + ray.direction * sloped).xz, flat);
      meets = std.max((view.position.y - flat) / down, leaves);
      crossing = ray.origin + ray.direction * meets;
    } else if (leaves > meets && seaOf(met) && down > 1e-4) {
      meets = leaves;
      crossing = ray.origin + ray.direction * meets;
    }
    // If a ray heading for sea/lake bed outside the window missed the window's own water or crosses
    // off sea (e.g. over a lowered window or draining Water.pool rim), march forward until it enters sea
    if (outsideLand && down > 1e-4) {
      const startT = std.max(meets, leaves);
      let at = (ray.origin + ray.direction * startT).xz;
      let word = std.select(waterWordAt(shows.y, at), waterWordAt(shows.x, at), seaOf(waterWordAt(shows.x, at)));
      const inWindow = fluid.inside(d.vec2i(std.floor(at)));
      const missedWindow = inWindow && wave.distance >= std.max(exits, startT) + 0.01;
      if (missedWindow || (!inWindow && !seaOf(word) && !besideSea(shows.y, at))) {
        const stride = (spacingOf(shows.y) * 0.5) / std.max(std.length(ray.direction.xz), 1e-3);
        const strides = d.i32(std.ceil((reach - startT) / stride));
        for (let n = 1; n <= strides; n++) {
          const t = std.min(startT + d.f32(n) * stride, reach);
          at = (ray.origin + ray.direction * t).xz;
          if (fluid.inside(d.vec2i(std.floor(at)))) continue;
          word = std.select(waterWordAt(shows.y, at), waterWordAt(shows.x, at), seaOf(waterWordAt(shows.x, at)));
          if (seaOf(word) && view.position.y - down * t <= surfaceOf(word)) {
            flat = surfaceOf(word);
            meets = t;
            crossing = ray.origin + ray.direction * meets;
            break;
          }
        }
      } else if (startT > meets) {
        meets = startT;
        crossing = ray.origin + ray.direction * meets;
      }
    }
    // Ease the plane from the window's lowered edge level across `EASED` cells past the window
    if (down > 1e-4 && exits > 0) {
      const span = EASED / std.max(across, 1e-3);
      if (meets > exits && meets <= exits + span) {
        const edge = fluid.columnAt(d.vec2i(std.floor(ray.origin.xz + ray.direction.xz * (exits - 0.01))));
        const inner = std.select(flat, edge.x + edge.y, edge.y > WET);
        if (inner < flat - 0.01 || ((near || beyond) && std.abs(inner - flat) > 0.01)) {
          const height = view.position.y - down * exits;
          const falls = down + (flat - inner) / span;
          const ramp = std.select(exits + (height - inner) / falls, exits, height <= inner);
          if (height <= inner || (falls > 0 && ramp <= exits + span)) meets = std.max(ramp, leaves);
          flat = view.position.y - down * meets;
          crossing = ray.origin + ray.direction * meets;
        }
      }
    }
    const finer = seaOf(waterWordAt(shows.x, crossing.xz));
    const crossed = std.select(shows.y, shows.x, finer);
    const sea = finer || seaOf(waterWordAt(shows.y, crossing.xz));
    const reaching = !sea && besideSea(crossed, crossing.xz);
    const plane = meets > 0 && !fluid.inside(d.vec2i(std.floor(crossing.xz))) && (sea || reaching);
    // A box's top at the sea's height ties the plane where it holds, and the jitter would choose
    // between them a cell at a time: the plane shades it, a side still in front of it
    const boxed = ray.origin.y + ray.direction.y * wave.distance;
    const tied = wave.normal.y > 0.99 && std.abs(boxed - flat) < 0.1 && meets <= wave.distance + 0.5;
    const onPlane = plane && (meets < wave.distance || tied);
    // So does a far lake's box top its lake's plane, so a far lake shades as one surface
    const lakeTied = wave.normal.y > 0.99 && std.abs(boxed - lake) < 0.1;
    const onLake = lakeT < reach && (lakeT < std.select(wave.distance, meets, onPlane) || lakeTied);
    const distance = std.select(std.select(wave.distance, meets, onPlane), lakeT, onLake);
    return Met({ found: distance < reach + blur, distance, blur, exact, flat, shows, crossed, plane: onPlane, lake: onLake, reaching });
  };

  return { shoreAt, missesAt, meetAt };
}
