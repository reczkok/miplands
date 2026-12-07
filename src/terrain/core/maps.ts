import type { Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuMutable, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { settledIn, type WaterPools } from '../../water/pools.ts';
import { Kind, KIND_SHIFT, leafy, TREE_SHIFT } from '../../world/cells.ts';
import {
  Cell,
  columnAt,
  dryOf,
  GROVE,
  groundColorOf,
  heightOf,
  kindOf,
  lookOf,
  packLook,
  packLookColor,
  stillWord,
  treeColorOf,
  trunkOf,
} from '../../world/land.ts';
import type { Recipes } from '../../world/recipes.ts';
import { create as createRuns, wordsFor } from '../../world/runs.ts';
import { type Burns, PREPARED } from './burns.ts';
import {
  BASE,
  HANDLES,
  KEPT_UNDER_CROWN,
  LEVEL_CELLS,
  LEVELS,
  MAP_CELLS,
  MAP_TILE,
  MAP_TILES,
  SPAN,
  WATERS,
  WETS,
  type Where,
} from './layout.ts';
import type { Levels } from './levels.ts';
import { shapedColumn } from './shaping.ts';

export interface MapsInputs {
  readonly where: TgpuUniform<typeof Where>;
  readonly levels: Levels;
  readonly burns: Burns;
  readonly recipes: Recipes;
  readonly pool: TgpuMutable<WaterPools['pools']['dataType']>;
}

export function create(root: TgpuRoot, { where, levels, burns, recipes, pool }: MapsInputs) {
  const { kept, redone } = levels;
  const { blastedAt, ahead, ready } = burns;
  // Column, water and list handles share a buffer so each stage needs one binding
  const maps = root.createBuffer(d.arrayOf(d.u32, wordsFor(HANDLES, MAP_CELLS))).$usage('storage');
  const looks = root.createBuffer(d.arrayOf(d.vec2u, MAP_CELLS)).$usage('storage');
  /** Level 0 stores the generated water tops and the shaped columns before edits */
  const stills = root.createBuffer(d.arrayOf(d.u32, 2 * LEVEL_CELLS)).$usage('storage');
  const still = stills.as('mutable');
  const unedited = stills.as('readonly');
  const settled = settledIn(pool);
  const uneditedAt = (xz: d.v2i) => {
    'use gpu';
    const at = std.clamp(xz - where.$.levels[0].xy, d.vec2i(), d.vec2i(SPAN - 1));
    return unedited.$[BASE + d.u32(at.y * SPAN + at.x)];
  };
  const landAt = (xz: d.v2i) => {
    'use gpu';
    const at = std.clamp(xz - where.$.levels[0].xy, d.vec2i(), d.vec2i(SPAN - 1));
    const word = d.u32(at.y * SPAN + at.x);
    return d.vec2u(unedited.$[BASE + word], unedited.$[word]);
  };
  const map = maps.as('mutable');
  const store = createRuns(root, maps, map, HANDLES, MAP_CELLS);
  const look = looks.as('mutable');
  /** Scroll through scratch because a WebGPU buffer copy cannot overlap itself. Shaping also reads unedited neighbours here */
  const scratch = root.createBuffer(d.arrayOf(d.u32, MAP_CELLS)).$usage('storage');
  const between = root.unwrap(scratch);
  const filling = scratch.as('mutable');
  const unshaped = scratch.as('readonly');

  // Every level's tiles, or as many as a 64 KiB uniform holds: a scroll that needs more fills whole
  const tileWords = new Uint32Array(Math.min(LEVELS * MAP_TILES * MAP_TILES, 1 << 14));
  const tiles = root.createBuffer(d.arrayOf(d.vec4u, tileWords.length / 4)).$usage('uniform');
  const tileList = tiles.as('uniform');
  /** Whole fills use a level per dispatch layer. Sparse fills recover the tile and level from the packed workgroup list */
  const refillAt = (thread: d.v3u, workgroups: d.v3u) => {
    'use gpu';
    if (workgroups.y !== 1) return d.vec3u(thread);
    const group = std.intdiv(thread.x, MAP_TILE);
    const tile = tileList.$[std.intdiv(group, 4)][group % 4];
    const x = (tile % MAP_TILES) * MAP_TILE + (thread.x % MAP_TILE);
    const z = (std.intdiv(tile, MAP_TILES) % MAP_TILES) * MAP_TILE + thread.y;
    return d.vec3u(x, z, std.intdiv(tile, MAP_TILES * MAP_TILES));
  };

  const fills = (level: number, column: d.v2u) => {
    'use gpu';
    const at = d.vec2i(column);
    const redone = where.$.redone[level];
    if (std.all(std.ge(at, redone.xy)) && std.all(std.lt(at, redone.zw))) return true;
    const burned = where.$.burned[level];
    if (std.all(std.ge(at, burned.xy)) && std.all(std.lt(at, burned.zw))) return true;
    if (((where.$.moved >>> d.u32(level)) & 1) === 0) return false;
    const kept = where.$.kept[level];
    return std.any(std.lt(at, kept.xy)) || std.any(std.ge(at, kept.zw));
  };

  const neighbour = (column: d.v2u, n: number) => {
    'use gpu';
    const side = d.vec2i(std.select(0, 2 * (n & 1) - 1, n < 2), std.select(2 * (n & 1) - 1, 0, n < 2));
    return std.clamp(d.vec2i(column) + side, d.vec2i(), d.vec2i(SPAN - 1));
  };

  const fillMaps = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [MAP_TILE, MAP_TILE],
      in: { thread: d.builtin.globalInvocationId, workgroups: d.builtin.numWorkgroups },
    })(({ thread, workgroups }) => {
      'use gpu';
      const id = refillAt(thread, workgroups);
      if (id.x >= SPAN || id.y >= SPAN || id.z >= LEVELS) return;
      // Include kept columns next to new ones in scratch so shaping sees the same unedited neighbours as a full fill
      const fresh = fills(id.z, id.xy);
      let beside = false;
      for (let n = 0; n < 4; n++) beside = beside || fills(id.z, d.vec2u(neighbour(id.xy, n)));
      if (!fresh && !beside) return;
      const at = (id.z * SPAN + id.y) * SPAN + id.x;
      const spacing = d.i32(1) << id.z;
      const cell = where.$.levels[id.z].xy + d.vec2i(id.xy) * spacing;

      const word = at * PREPARED.words;
      const rect = ahead.$.rects[id.z];
      let filled = Cell();
      if (((ahead.$.reads >>> id.z) & 1) !== 0 && std.all(std.ge(d.vec2i(id.xy), rect.xy)) && std.all(std.lt(d.vec2i(id.xy), rect.zw))) {
        filled = Cell({ column: ready.$[word], look: ready.$[word + PREPARED.look], still: ready.$[word + PREPARED.still] });
      } else filled = columnAt(cell, spacing, blastedAt(d.vec2f(cell) + d.f32(spacing) * 0.5));
      let column = filled.column;
      if (spacing <= GROVE && column >>> TREE_SHIFT !== 0 && recipes.clears(trunkOf(cell + std.intdiv(spacing, 2))))
        column = column & ((d.u32(1) << TREE_SHIFT) - 1);
      let seen = filled.look;
      if (spacing > GROVE) {
        const crown = recipes.crownIn(cell, spacing);
        if (d.i32(crown.x) > heightOf(column)) {
          column = (column & KEPT_UNDER_CROWN) | crown.x | (crown.y << KIND_SHIFT);
          seen = packLookColor(treeColorOf(crown.y, std.floor(d.vec2f(cell) / GROVE)), 1);
        }
      }
      filling.$[at] = column;
      if (!fresh) return;
      store.give(map.$[HANDLES + at]);
      map.$[HANDLES + at] = 0;
      store.give(map.$[WETS + at]);
      map.$[WETS + at] = 0;
      look.$[at] = d.vec2u(seen, 0);

      const top = settled.still(cell + std.intdiv(spacing, 2), filled.still);
      map.$[WATERS + at] = stillWord(top, d.f32(heightOf(filled.column)));
      if (id.z === 0) still.$[id.y * SPAN + id.x] = top;
    }),
  });

  /** Shape the filled columns after their neighbour heights are available */
  const shape = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [MAP_TILE, MAP_TILE],
      in: { thread: d.builtin.globalInvocationId, workgroups: d.builtin.numWorkgroups },
    })(({ thread, workgroups }) => {
      'use gpu';
      const id = refillAt(thread, workgroups);
      if (id.x >= SPAN || id.y >= SPAN || id.z >= LEVELS) return;
      if (!fills(id.z, id.xy)) return;
      const at = (id.z * SPAN + id.y) * SPAN + id.x;
      const spacing = d.i32(1) << id.z;
      const column = unshaped.$[at];
      let kind = kindOf(column);
      const top = heightOf(column);
      const around = d.vec4i();
      let drop = d.i32(0);
      for (let n = 0; n < 4; n++) {
        const cell = neighbour(id.xy, n);
        const near = d.u32((d.i32(id.z) * SPAN + cell.y) * SPAN + cell.x);
        const beside = unshaped.$[near];
        around[n] = heightOf(beside);
        if (!leafy(kindOf(beside))) drop = std.max(drop, std.abs(heightOf(beside) - top));
      }
      let first = look.$[at].x;
      const xz = d.vec2f(where.$.levels[id.z].xy + d.vec2i(id.xy) * spacing) + d.f32(spacing) * 0.5;
      const shaped = shapedColumn(column, around, drop, xz, spacing);
      map.$[at] = shaped;
      if (shaped !== column) {
        kind = kindOf(shaped);

        // Store the rock colour under snow. Distant terrain applies snow per pixel
        const bare = groundColorOf(
          std.select(kind, Kind.stone, kind === Kind.snow),
          dryOf(column),
          d.f32(0),
          d.f32(top),
          xz,
          d.f32(spacing),
        );
        first = packLookColor(bare, std.unpack4x8unorm(first).w);
      }
      look.$[at] = packLook(lookOf(first, kind, top, around, d.f32(spacing)));
      if (id.z === 0) still.$[BASE + at] = shaped;
    }),
  });

  /** xy holds the scroll offset in map cells. z marks levels that scroll */
  const leaving = root.createUniform(d.arrayOf(d.vec4i, LEVELS));
  const leavingWords = new Int32Array(LEVELS * 4);
  const release = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= SPAN || id.y >= SPAN || id.z >= LEVELS) return;
      const shift = leaving.$[id.z];
      if (shift.z === 0) return;
      const to = d.vec2i(id.xy) - shift.xy;
      if (std.all(std.ge(to, d.vec2i())) && std.all(std.lt(to, d.vec2i(SPAN)))) return;
      const at = (id.z * SPAN + id.y) * SPAN + id.x;
      store.give(map.$[HANDLES + at]);
      map.$[HANDLES + at] = 0;
      store.give(map.$[WETS + at]);
      map.$[WETS + at] = 0;
    }),
  });

  /** Per buffer: bytes per column, scratch byte offset and start of level 0 */
  const SCROLLED = [
    { buffer: maps, size: 4, via: 0, from: 0 },
    { buffer: maps, size: 4, via: 0, from: HANDLES * 4 },
    { buffer: looks, size: 8, via: LEVEL_CELLS * 4, from: 0 },
    { buffer: maps, size: 4, via: 0, from: WATERS * 4 },
    { buffer: maps, size: 4, via: 0, from: WETS * 4 },
  ] as const;
  const SCROLLED_0 = [
    ...SCROLLED,
    { buffer: stills, size: 4, via: 0, from: 0 },
    { buffer: stills, size: 4, via: 0, from: BASE * 4 },
  ] as const;

  /** Expand the exposed region by a column for shaping, except where neighbour reads clamp at the map edge */
  function uploadTiles(moved: number) {
    let count = 0;
    for (let level = 0; level < LEVELS; level++) {
      const redo = redone[level]!;
      if (redo.x < redo.z && redo.y < redo.w) return 0;
      if (((moved >> level) & 1) === 0) continue;
      const keep = kept[level]!;
      if (keep.x === keep.z || keep.y === keep.w) return 0;
      const left = keep.x === 0 ? 0 : Math.ceil((keep.x + 1) / MAP_TILE);
      const top = keep.y === 0 ? 0 : Math.ceil((keep.y + 1) / MAP_TILE);
      const right = keep.z === SPAN ? MAP_TILES : Math.floor((keep.z - 1) / MAP_TILE);
      const bottom = keep.w === SPAN ? MAP_TILES : Math.floor((keep.w - 1) / MAP_TILE);
      for (let z = 0; z < MAP_TILES; z++) {
        const at = (level * MAP_TILES + z) * MAP_TILES;
        const skips = z >= top && z < bottom && left < right;
        const first = skips ? left : MAP_TILES;
        const second = skips ? right : MAP_TILES;
        if (count + first + MAP_TILES - second > tileWords.length) return 0;
        for (let x = 0; x < first; x++) tileWords[count++] = at + x;
        for (let x = second; x < MAP_TILES; x++) tileWords[count++] = at + x;
      }
    }
    if (count) tiles.write(tileWords.subarray(0, count));
    return count;
  }

  return {
    maps,
    looks,
    stills,
    scratch,
    tiles,
    map,
    look,
    still,
    unedited,
    store,
    uneditedAt,
    landAt,
    fillMaps,
    shape,
    release,

    /** Release outgoing list blocks before scrolling their handles into new positions */
    scroll(frame: Frame, moved: number, whole: number, listing: boolean) {
      const raw = root.unwrap(frame.encoder);
      const shifts = levels.shift(moved, whole);
      for (const { level, dx, dz } of shifts) {
        leavingWords[level * 4] = dx;
        leavingWords[level * 4 + 1] = dz;
        leavingWords[level * 4 + 2] = 1;
      }
      if (shifts.length && listing) {
        leaving.write(leavingWords);
        const pass = frame.encoder.beginComputePass();
        release.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
        pass.end();
      }
      leavingWords.fill(0);
      const rawMaps = maps.buffer;
      for (const { level, dx, dz } of shifts) {
        // One row-major copy shifts the map. Any cells that wrap into the next row will be refilled
        const shift = dz * SPAN + dx;
        const count = LEVEL_CELLS - Math.abs(shift);
        for (const { buffer, size, via, from } of level === 0 ? SCROLLED_0 : SCROLLED) {
          const start = from + level * LEVEL_CELLS * size;
          const gpu = root.unwrap(buffer);
          raw.copyBufferToBuffer(gpu, start, between, via, LEVEL_CELLS * size);
          raw.copyBufferToBuffer(between, via + Math.max(shift, 0) * size, gpu, start + Math.max(-shift, 0) * size, count * size);
        }
        // Clear stale handles outside the copy so each block has one owner
        if (listing) {
          for (const handles of [HANDLES, WETS])
            raw.clearBuffer(rawMaps, (handles + level * LEVEL_CELLS + (shift > 0 ? count : 0)) * 4, Math.abs(shift) * 4);
        }
      }
    },

    /** If the sparse tile list exceeds the uniform capacity, dispatch a whole fill */
    fill(pass: TgpuComputePass, moved: number, sparse: boolean) {
      const count = sparse ? uploadTiles(moved) : 0;
      if (count) {
        fillMaps.with(pass).dispatchWorkgroups(count);
        shape.with(pass).dispatchWorkgroups(count);
      } else {
        fillMaps.with(pass).dispatchWorkgroups(MAP_TILES, MAP_TILES, LEVELS);
        shape.with(pass).dispatchWorkgroups(MAP_TILES, MAP_TILES, LEVELS);
      }
    },
  };
}

export type Maps = ReturnType<typeof create>;
