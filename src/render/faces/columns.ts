import { d, std, tgpu } from 'typegpu';
import { STOREYS } from '../../world/cells.ts';
import { heightOf, kindOf, mixLooks, surfaceOf, unpackLook, Water } from '../../world/land.ts';
import { bottomOf, runOf, topOf } from '../../world/runs.ts';
import { HANDLES, hiddenBy, LOOKS, overhead, SPAN, WATERS, type Terrain } from '../../terrain/terrain.ts';
import { FLANKS, GENTLE, TURNS } from '../lod.ts';
import { cornerShade, sideShade, towards } from './pack.ts';
import { BY_FACE, RICH, richFace } from './layout.ts';

/**
 * How far from a far lake's surface its shore's land stands, in its level's cells: under it where
 * the lake's cells wet the land, over it where they leave it dry.
 */
const SHORE = 1 / 16;
/** How wet a lake's cells' blend leaves the land where its shore runs, a little over half so a straight shore lies just inside its cells. */
const EDGE = 0.55;

/** Reads of the terrain's level maps: columns, their stretches and water, the land they make and its looks. */
export function createColumns(terrain: Terrain) {
  const map = terrain.maps.as('readonly');
  const looked = terrain.looks.as('readonly');
  const { where } = terrain;

  const mapIndex = tgpu.fn([d.u32, d.vec2i], d.u32)((level, cell) => {
    'use gpu';
    const held = std.clamp(cell, d.vec2i(), d.vec2i(SPAN - 1));
    return (level * SPAN + d.u32(held.y)) * SPAN + d.u32(held.x);
  });
  const columnAt = tgpu.fn([d.u32, d.vec2i], d.u32)((level, cell) => {
    'use gpu';
    return map.$[mapIndex(level, cell)];
  });
  /** The water word of a far level's map cell. */
  const waterAt = (level: number, cell: d.v2i) => {
    'use gpu';
    return map.$[WATERS + mapIndex(d.u32(level), cell)];
  };
  /** The block of runs a cell of `level`'s map holds, or 0 where its column is its top alone. */
  const handleAt = (level: number, cell: d.v2i) => {
    'use gpu';
    return map.$[HANDLES + mapIndex(d.u32(level), cell)];
  };
  /** The block a ring's face shapes by, 0 where `RICH` or the face's `richFace` is off, as the faces away from stretches need none. */
  const blockAt = (level: number, cell: d.v2i) => {
    'use gpu';
    if (!RICH.$) return d.u32(0);
    if (BY_FACE.$) {
      if (!richFace.$) return d.u32(0);
    }
    return handleAt(level, cell);
  };
  /** How many runs a cell's column holds, from its block or, where it has none, its top. */
  const countIn = (block: number, top: number) => {
    'use gpu';
    if (block === 0) return std.select(d.u32(0), d.u32(1), top > 0);
    // A column holds a run a storey at most; a broken block's count would loop on
    return std.min(map.$[block] & 0xffff, STOREYS);
  };
  /** Run `i` of a block of runs. */
  const runAt = (block: number, i: number) => {
    'use gpu';
    return map.$[block + 1 + i];
  };
  /** Run `i` of a cell's column, from its block or its top and kind alone. */
  const runIn = (block: number, column: number, i: number) => {
    'use gpu';
    if (block === 0) {
      const kind = kindOf(column);
      return runOf(0, heightOf(column), kind, kind);
    }
    return runAt(block, i);
  };
  /** The cell of `level`'s map under `xz`. */
  const cellUnder = (level: number, xz: d.v2f) => {
    'use gpu';
    return std.bitShiftRight(d.vec2i(std.floor(xz)) - where.$.levels[level].xy, d.vec2u(d.u32(level)));
  };

  /**
   * The rock a cell's column holds against air at height `eye`, as the volume's air reads it: the
   * highest top of its stretches that start under the eye, the bottom of the lowest one over it,
   * 1e4 for none, and its top.
   */
  const coverIn = (level: number, cell: d.v2i, eye: number) => {
    'use gpu';
    // Read whatever `RICH` is: the volume's roofed faces see the sky through it
    const block = handleAt(level, cell);
    const top = d.f32(heightOf(columnAt(d.u32(level), cell)));
    if (block === 0) return d.vec3f(top, 1e4, top);
    let wall = d.f32(0);
    let lid = d.f32(1e4);
    const count = countIn(block, 0);
    for (let i = d.u32(0); i < count; i++) {
      const run = runAt(block, i);
      const bottom = d.f32(bottomOf(run));
      if (bottom < eye) wall = std.max(wall, d.f32(topOf(run)));
      else lid = std.min(lid, bottom);
    }
    return d.vec3f(wall, lid, top);
  };
  /**
   * The sky a point's air sees under rock hanging over it, by `level`'s columns, as the volume's
   * shelter field sees it near the eye: what hangs over it hides the sky down to where it ends
   * each way, or the last look it reaches.
   */
  const skyUnder = (level: number, point: d.v3f) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const cell = cellUnder(level, point.xz);
    const eye = point.y;
    const own = coverIn(level, cell, eye);
    let open = d.f32(0);
    for (let way = 0; way < 8; way++) {
      const angle = (d.f32(way) * Math.PI) / 4;
      const toward = d.vec2f(std.cos(angle), std.sin(angle));
      let rock = d.f32(0);
      let covered = own.y < 1e4;
      let reach = std.max(spacing * 0.5, 1);
      for (let step = 0; step < 4; step++) {
        const far = LOOKS.$[step];
        const cover = coverIn(level, cell + d.vec2i(std.round((toward * far) / spacing)), eye);
        rock = std.max(rock, hiddenBy(cover, eye, far));
        if (covered && cover.y < 1e4) reach = std.max(reach, far);
        else covered = false;
      }
      if (own.y < 1e4) rock = std.max(rock, overhead(reach, own.y - eye));
      open += 1 - rock;
    }
    return open / 8;
  };
  /** Of a cell's column, the top nearest `y`. */
  const topNear = (level: number, cell: d.v2i, y: number) => {
    'use gpu';
    const block = blockAt(level, cell);
    let near = d.f32(heightOf(columnAt(d.u32(level), cell)));
    if (block === 0) return near;
    const count = countIn(block, 0);
    for (let i = d.u32(0); i + 1 < count; i++) {
      const top = d.f32(topOf(runAt(block, i)));
      if (std.abs(top - y) < std.abs(near - y)) near = top;
    }
    return near;
  };
  /** Of a cell's column, the top of the stretch that holds `y`, or `y` where it is air. */
  const topOver = (level: number, cell: d.v2i, y: number) => {
    'use gpu';
    const column = columnAt(d.u32(level), cell);
    const block = blockAt(level, cell);
    if (block === 0) return std.select(y, heightOf(column), y < heightOf(column));
    const count = countIn(block, 0);
    for (let i = d.u32(0); i < count; i++) {
      const run = runAt(block, i);
      if (y >= bottomOf(run) && y < topOf(run)) return topOf(run);
    }
    return y;
  };
  /** Whether a cell of `level`'s map is solid at `y`. */
  const solidIn = (level: number, cell: d.v2i, y: number) => {
    'use gpu';
    return topOver(level, cell, y) > y;
  };

  /** A wall's shade from `foot` to `top` facing the cell `front`, as the cells of `level` in front to either side, `before` and `after`, and `front` under its foot and over its top shade its corners. */
  const sweptShade = (level: number, before: d.v2i, front: d.v2i, after: d.v2i, foot: number, top: number, upright: boolean) => {
    'use gpu';
    const under = solidIn(level, front, foot - 1);
    const over = solidIn(level, front, top);
    return sideShade(
      cornerShade(solidIn(level, before, foot), under, solidIn(level, before, foot - 1)),
      cornerShade(solidIn(level, after, foot), under, solidIn(level, after, foot - 1)),
      cornerShade(solidIn(level, before, top - 1), over, solidIn(level, before, top)),
      cornerShade(solidIn(level, after, top - 1), over, solidIn(level, after, top)),
      upright,
    );
  };

  /**
   * The corner shade, from 0 to 1, that the coarser level's block over `middle` gives the point
   * `at` of its face facing `direction`, as the rings shade that block's faces.
   */
  const coarserShadeAt = (level: number, direction: number, middle: d.v2f, at: d.v3f) => {
    'use gpu';
    const coarser = d.u32(level + 1);
    const spacing = d.f32(d.i32(1) << coarser);
    const origin = where.$.levels[coarser].xy;
    const cell = std.bitShiftRight(d.vec2i(std.floor(middle)) - origin, d.vec2u(coarser));
    const local = std.saturate((at.xz - d.vec2f(origin + cell * d.i32(spacing))) / spacing);
    const top = heightOf(columnAt(coarser, cell));
    if (direction === 2) {
      const lowX = heightOf(columnAt(coarser, cell + d.vec2i(-1, 0))) > top;
      const highX = heightOf(columnAt(coarser, cell + d.vec2i(1, 0))) > top;
      const lowZ = heightOf(columnAt(coarser, cell + d.vec2i(0, -1))) > top;
      const highZ = heightOf(columnAt(coarser, cell + d.vec2i(0, 1))) > top;
      const near = std.mix(d.f32(cornerShade(lowZ, lowX, heightOf(columnAt(coarser, cell + d.vec2i(-1, -1))) > top)), d.f32(cornerShade(lowZ, highX, heightOf(columnAt(coarser, cell + d.vec2i(1, -1))) > top)), local.x);
      const far = std.mix(d.f32(cornerShade(highZ, lowX, heightOf(columnAt(coarser, cell + d.vec2i(-1, 1))) > top)), d.f32(cornerShade(highZ, highX, heightOf(columnAt(coarser, cell + d.vec2i(1, 1))) > top)), local.x);
      return std.mix(near, far, local.y) / 3;
    }
    const out = towards(direction).xz;
    const turn = std.abs(out.yx);
    const foot = heightOf(columnAt(coarser, cell + out));
    if (foot >= top) return d.f32(1);
    const before = heightOf(columnAt(coarser, cell + out - turn));
    const after = heightOf(columnAt(coarser, cell + out + turn));
    const along = std.dot(local, d.vec2f(turn));
    const up = std.saturate((at.y - d.f32(foot)) / std.min(d.f32(top - foot), spacing));
    const low = std.mix(d.f32(cornerShade(before > foot, true, before > foot - 1)), d.f32(cornerShade(after > foot, true, after > foot - 1)), along);
    const high = std.mix(d.f32(cornerShade(before >= top, false, before > top)), d.f32(cornerShade(after >= top, false, after > top)), along);
    return std.mix(low, high, up) / 3;
  };

  /** The land at a corner of `level`'s cells, `corner` half cells from its origin, as the land there stands at about `y`: the mean of the cells around it that rise or fall gently from there. */
  const cornerGround = (level: number, corner: d.v2i, y: number) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const first = std.bitShiftRight(corner, d.vec2u(1)) - 1;
    let sum = d.f32(0);
    let count = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const height = topNear(level, first + d.vec2i(n & 1, n >> 1), y);
      if (std.abs(height - y) <= std.select(GENTLE, FLANKS, level >= 4) * spacing) {
        sum += height;
        count += 1;
      }
    }
    return std.select(y, sum / count, count > 0);
  };
  /**
   * A far level's land at a point of its grid of half cells, `half` of them from its origin, as
   * the land there stands at about `y`. At a corner of its cells it is the mean of the cells around
   * that rise or fall gently from there, so gentle slopes join into one surface while a cliff keeps
   * its edge and wall, and between corners it runs straight. Within a cell of a lake's or beside
   * one, the lake's cells wet the grid as their centres blend across it, and the land stands under
   * the lake where they wet it more than half and over it elsewhere, so the shore runs across the
   * cells as the water lies in them. With how much the lake's cells wet the point, which is more
   * than none at a corner of every cell a lake's shore can cross.
   */
  const landAt = (level: number, half: d.v2i, y: number) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    // The one, two or four cells whose centres blend at the point
    const low = std.bitShiftRight(half - 1, d.vec2u(1));
    const high = std.bitShiftRight(half, d.vec2u(1));
    let wet = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const cell = std.select(low, high, d.vec2b((n & 1) === 1, (n >> 1) === 1));
      wet += std.select(d.f32(0), d.f32(0.25), (waterAt(level, cell) & 3) === Water.pool);
    }
    // Straight between the corners, as a whole cell's top beside a quartered one runs
    const odd = half - std.bitShiftLeft(high, d.vec2u(1));
    let ground = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const step = d.vec2i(n & 1, n >> 1);
      if (std.any(std.gt(step, odd))) continue;
      ground += cornerGround(level, half - odd + step * 2, y);
    }
    ground /= d.f32((1 + odd.x) * (1 + odd.y));
    // A corner no lake's cell touches lies a cell or more from every lake
    if (wet === 0 && odd.x + odd.y === 0) return d.vec2f(ground, wet);
    if (!RICH.$) return d.vec2f(ground, wet);
    if (BY_FACE.$) {
      if (!richFace.$) return d.vec2f(ground, wet);
    }
    // The highest lake within two half cells, and how far the nearest of its cells lies, in half cells
    let lake = d.f32(-1);
    let near = d.f32(2);
    for (let n = 0; n < 16; n++) {
      const cell = low - 1 + d.vec2i(n % 4, std.intdiv(n, 4));
      if (std.any(std.gt(cell, high + 1))) continue;
      const word = waterAt(level, cell);
      if ((word & 3) !== Water.pool) continue;
      lake = std.max(lake, surfaceOf(word));
      near = std.min(near, std.length(d.vec2f(std.max(std.max(cell * 2 - half, half - cell * 2 - 2), d.vec2i()))));
    }
    // Land standing over the lake, a roof or a deck over it, keeps its own height
    if (lake < 0 || y > lake + 1) return d.vec2f(ground, wet);
    // Through the shore the land runs from under the lake to over it with the wet, and the land's
    // own rise and fall comes back away from the shore, so the land's crossing of the surface is a
    // line wherever it falls in a quarter. The bank holds over the lake for a half cell around its
    // cells, then falls to the land by a cell out, so the lake never shows over lower ground
    const margin = SHORE * spacing;
    const shore = lake + margin * 2 * (EDGE - wet);
    const over = std.saturate((EDGE - wet) / EDGE) * std.max(ground - lake - margin * 2 * EDGE, 0);
    const under = std.saturate((wet - EDGE) / (1 - EDGE)) * std.min(ground - lake + margin * 2 * (1 - EDGE), 0);
    return d.vec2f(std.mix(ground, shore + over + under, std.saturate(2 - near)), wet);
  };
  /** Where a point lies on `level`'s grid of half cells. */
  const halfOf = (level: number, xz: d.v2f) => {
    'use gpu';
    return (xz - d.vec2f(where.$.levels[level].xy)) * (2 / d.f32(d.i32(1) << d.u32(level)));
  };
  /**
   * A level's surface at `xz`, as its land there stands at about `y`: blended from the corners of
   * the cell around it, or of its quarter where a lake's shore crosses the cell, so the finer level
   * can turn into it before it fades.
   */
  const surfaceOver = (level: number, xz: d.v2f, y: number) => {
    'use gpu';
    const p = halfOf(level, xz);
    const cell = d.vec2i(std.floor(p * 0.5));
    let t = p * 0.5 - d.vec2f(cell);
    const a = landAt(level, cell * 2, y);
    const b = landAt(level, cell * 2 + d.vec2i(2, 0), y);
    const c = landAt(level, cell * 2 + d.vec2i(0, 2), y);
    const e = landAt(level, cell * 2 + 2, y);
    // A lake's cells wet a corner of every cell its shore can cross
    if (a.y + b.y + c.y + e.y === 0) return std.mix(std.mix(a.x, b.x, t.x), std.mix(c.x, e.x, t.x), t.y);
    const first = d.vec2i(std.floor(p));
    t = p - d.vec2f(first);
    const near = std.mix(landAt(level, first, y).x, landAt(level, first + d.vec2i(1, 0), y).x, t.x);
    const far = std.mix(landAt(level, first + d.vec2i(0, 1), y).x, landAt(level, first + 1, y).x, t.x);
    return std.mix(near, far, t.y);
  };
  /**
   * The height `level`'s block of `height` under `xz` slides to as it fades to the coarser block's
   * by `morph`, climbing at most `TURNS` of its cells, as the culling allows.
   */
  const slidFrom = (level: number, xz: d.v2f, height: number, morph: number) => {
    'use gpu';
    const most = d.f32(d.i32(1) << d.u32(level)) * TURNS;
    return height + morph * std.clamp(topNear(level + 1, cellUnder(level + 1, xz), height) - height, -most, most);
  };

  /** The look of a level's cell. */
  const lookIn = (level: number, cell: d.v2i) => {
    'use gpu';
    return unpackLook(looked.$[mapIndex(d.u32(level), cell)]);
  };
  /** A level's look at a point: its cell's, blending by `smoothing` into one blended from the four cells around it, which has no edges. */
  const lookSmoothed = (level: number, xz: d.v2f, smoothing: number) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const local = (xz - d.vec2f(where.$.levels[level].xy)) / spacing;
    const look = lookIn(level, d.vec2i(std.floor(local)));
    if (smoothing <= 0) return look;
    const p = local - 0.5;
    const cell = d.vec2i(std.floor(p));
    const t = p - std.floor(p);
    const near = mixLooks(lookIn(level, cell), lookIn(level, cell + d.vec2i(1, 0)), t.x);
    const far = mixLooks(lookIn(level, cell + d.vec2i(0, 1)), lookIn(level, cell + d.vec2i(1, 1)), t.x);
    return mixLooks(look, mixLooks(near, far, t.y), smoothing);
  };

  /** Whether level 0's map holds the four columns `groundUnder` reads round `xz`. */
  const groundHeld = (xz: d.v2f) => {
    'use gpu';
    const cell = d.vec2i(std.floor(xz - 0.5)) - d.vec2i(where.$.levels[0].xy);
    return std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(SPAN - 1)));
  };
  /** The generated ground's height under `xz`, read smoothly between the columns' middles of level 0's map. */
  const groundUnder = (xz: d.v2f) => {
    'use gpu';
    const corner = std.floor(xz - 0.5);
    const t = xz - 0.5 - corner;
    const cell = d.vec2i(corner) - d.vec2i(where.$.levels[0].xy);
    const a = d.f32(heightOf(columnAt(0, cell)));
    const b = d.f32(heightOf(columnAt(0, cell + d.vec2i(1, 0))));
    const c = d.f32(heightOf(columnAt(0, cell + d.vec2i(0, 1))));
    const e = d.f32(heightOf(columnAt(0, cell + d.vec2i(1, 1))));
    return std.mix(std.mix(a, b, t.x), std.mix(c, e, t.x), t.y);
  };

  return {
    map,
    where,
    columnAt,
    waterAt,
    blockAt,
    countIn,
    runAt,
    runIn,
    cellUnder,
    skyUnder,
    topNear,
    topOver,
    solidIn,
    sweptShade,
    coarserShadeAt,
    landAt,
    halfOf,
    surfaceOver,
    slidFrom,
    lookSmoothed,
    groundHeld,
    groundUnder,
  };
}

export type Columns = ReturnType<typeof createColumns>;
