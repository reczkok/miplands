import type { Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuMutable, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { settledIn, type WaterPools } from '../../water/pools.ts';
import { Kind, KIND_SHIFT, leafy, TREE_SHIFT } from '../../world/cells.ts';
import { Cell, columnAt, dryOf, GROVE, groundColorOf, heightOf, kindOf, lookOf, packLook, packLookColor, stillWord, treeColorOf, trunkOf } from '../../world/land.ts';
import type { Recipes } from '../../world/recipes.ts';
import { create as createRuns, wordsFor } from '../../world/runs.ts';
import { type Burns, PREPARED } from './burns.ts';
import { BASE, HANDLES, KEPT_UNDER_CROWN, LEVEL_CELLS, LEVELS, MAP_CELLS, MAP_TILE, MAP_TILES, SPAN, WATERS, WETS, type Where } from './layout.ts';
import type { Levels } from './levels.ts';
import { shapedColumn } from './shaping.ts';

/** What the levels' maps read: the terrain's uniform, where the levels lie, the burns, the recipes' trees and the water's pools. */
export interface MapsInputs {
  readonly where: TgpuUniform<typeof Where>;
  readonly levels: Levels;
  readonly burns: Burns;
  readonly recipes: Recipes;
  readonly pool: TgpuMutable<WaterPools['pools']['dataType']>;
}

/**
 * The levels' maps: each map cell's packed column, water word, wet list and run list in one buffer,
 * their looks, level 0's still water and base, and the kernels that fill, shape and scroll them.
 */
export function create(root: TgpuRoot, { where, levels, burns, recipes, pool }: MapsInputs) {
  const { kept, redone } = levels;
  const { blastedAt, ahead, ready } = burns;
  // The maps hold the water words after the levels' words, then the run lists of edited columns,
  // a handle for each map cell first, 0 where the cell is its column alone, so a stage reading
  // them binds one buffer
  const maps = root.createBuffer(d.arrayOf(d.u32, wordsFor(HANDLES, MAP_CELLS))).$usage('storage');
  /** Each map cell's look, as `land.packLook` packs it. */
  const looks = root.createBuffer(d.arrayOf(d.vec2u, MAP_CELLS)).$usage('storage');
  /**
   * Level 0's still water as generated, its top as `land.columnAt` gives it, which the window takes
   * where no tile holds water, then from `BASE` its map as filled and shaped, before the edits
   * patch it: the volume fills from that, and the edits go in after, so a patched column's top
   * never fills the air under what was placed. One buffer holds both: the editor's kernels that
   * read them are at the stage's limit of storage buffers.
   */
  const stills = root.createBuffer(d.arrayOf(d.u32, 2 * LEVEL_CELLS)).$usage('storage');
  const still = stills.as('mutable');
  const unedited = stills.as('readonly');
  const settled = settledIn(pool);
  /** Level 0's packed column as filled and shaped at the world's column `xz`, clamped to its map. */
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
  /**
   * A level's map, looks and base on their way to their scrolled places, as a copy may not overlap
   * itself; then the maps' columns as filled, which shaping reads while it writes the maps.
   */
  const scratch = root.createBuffer(d.arrayOf(d.u32, MAP_CELLS)).$usage('storage');
  const between = root.unwrap(scratch);
  const filling = scratch.as('mutable');
  const unshaped = scratch.as('readonly');
  // Every level's tiles, or as many as a 64 KiB uniform holds: a scroll that needs more fills whole
  const tileWords = new Uint32Array(Math.min(LEVELS * MAP_TILES * MAP_TILES, 1 << 14));
  const tiles = root.createBuffer(d.arrayOf(d.vec4u, tileWords.length / 4)).$usage('uniform');
  const tileBuffer = root.unwrap(tiles);
  const tileList = tiles.as('uniform');
  /**
   * The column a fill's or shape's thread takes. A whole dispatch covers every level's map, its
   * workgroups `MAP_TILES` down; the sparse one packs its workgroups along x, one row of them, each
   * the tile the tile list names. One kernel takes both, so neither compiles twice.
   */
  const refillAt = (thread: d.v3u, workgroups: d.v3u) => {
    'use gpu';
    if (workgroups.y !== 1) return d.vec3u(thread);
    const group = std.intdiv(thread.x, MAP_TILE);
    const tile = tileList.$[std.intdiv(group, 4)][group % 4];
    const x = (tile % MAP_TILES) * MAP_TILE + thread.x % MAP_TILE;
    const z = (std.intdiv(tile, MAP_TILES) % MAP_TILES) * MAP_TILE + thread.y;
    return d.vec3u(x, z, std.intdiv(tile, MAP_TILES * MAP_TILES));
  };

  /** Whether a level's column fills this frame: its level moved and the column is not kept, or the edits over it changed. */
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

  /** A column's neighbour by x then z, clamped at the map's edge. */
  const neighbour = (column: d.v2u, n: number) => {
    'use gpu';
    const side = d.vec2i(std.select(d.i32(0), 2 * (n & 1) - 1, n < 2), std.select(2 * (n & 1) - 1, d.i32(0), n < 2));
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
      // A kept column beside one that fills lies in the scratch too, as generated, so shaping
      // reads every neighbour without the edits, as a whole fill does
      const fresh = fills(id.z, id.xy);
      let beside = false;
      for (let n = 0; n < 4; n++) beside = beside || fills(id.z, d.vec2u(neighbour(id.xy, n)));
      if (!fresh && !beside) return;
      const spacing = d.i32(1) << id.z;
      const cell = where.$.levels[id.z].xy + d.vec2i(id.xy) * spacing;
      // A burn generated ahead fills its columns from what it generated
      const word = ((id.z * SPAN + id.y) * SPAN + id.x) * PREPARED.words;
      const rect = ahead.$.rects[id.z];
      let filled = Cell();
      if (((ahead.$.reads >>> id.z) & 1) !== 0 && std.all(std.ge(d.vec2i(id.xy), rect.xy)) && std.all(std.lt(d.vec2i(id.xy), rect.zw))) {
        filled = Cell({ column: ready.$[word], look: ready.$[word + PREPARED.look], still: ready.$[word + PREPARED.still] });
      } else filled = columnAt(cell, spacing, blastedAt(d.vec2f(cell) + d.f32(spacing) * 0.5));
      // A grove's tree gives way where a recipe's stands
      let column = filled.column;
      if (spacing <= GROVE && column >>> TREE_SHIFT !== 0 && recipes.clears(trunkOf(cell + std.intdiv(spacing, 2)))) column = column & ((d.u32(1) << TREE_SHIFT) - 1);
      // Far off, a recipe's tree stands as a column of its crown, as a grove's does
      let seen = filled.look;
      if (spacing > GROVE) {
        const crown = recipes.crownIn(cell, spacing);
        if (d.i32(crown.x) > heightOf(column)) {
          column = (column & KEPT_UNDER_CROWN) | crown.x | (crown.y << KIND_SHIFT);
          seen = packLookColor(treeColorOf(crown.y, std.floor(d.vec2f(cell) / GROVE)), 1);
        }
      }
      filling.$[(id.z * SPAN + id.y) * SPAN + id.x] = column;
      if (!fresh) return;
      const at = (id.z * SPAN + id.y) * SPAN + id.x;
      store.give(map.$[HANDLES + at]);
      map.$[HANDLES + at] = 0;
      store.give(map.$[WETS + at]);
      map.$[WETS + at] = 0;
      look.$[(id.z * SPAN + id.y) * SPAN + id.x] = d.vec2u(seen, 0);
      // A tile whose water settled holds that in place of the generator's
      const top = settled.still(cell + std.intdiv(spacing, 2), filled.still);
      map.$[WATERS + (id.z * SPAN + id.y) * SPAN + id.x] = stillWord(top, d.f32(heightOf(filled.column)));
      if (id.z === 0) still.$[id.y * SPAN + id.x] = top;
    }),
  });

  /**
   * Lays snow over the heights and bares grass and snow to rock on a column that drops steeply to
   * a neighbour, so cliffs show stone, and high slopes lie in scree; then finishes each cell's look
   * from its neighbours.
   */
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
      // The neighbours' heights by x then z, and the steepest drop to one that is not a crown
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
        // A snowfield's look keeps the rock under it: the far land lays snow per pixel
        const bare = groundColorOf(std.select(kind, d.u32(Kind.stone), kind === Kind.snow), dryOf(column), d.f32(0), d.f32(top), xz, d.f32(spacing));
        first = packLookColor(bare, std.unpack4x8unorm(first).w);
      }
      look.$[at] = packLook(lookOf(first, kind, top, around, d.f32(spacing)));
      if (id.z === 0) still.$[BASE + at] = shaped;
    }),
  });

  /**
   * For each level, how far its cells move along x and y as it scrolls, and in z whether it does,
   * as `Shift` has them.
   */
  const leaving = root.createUniform(d.arrayOf(d.vec4i, LEVELS));
  const leavingWords = new Int32Array(LEVELS * 4);
  /** Gives back the run lists and wet lists of the cells a scroll moves off their level's map. */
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

  /**
   * What a level's scroll copies: a buffer, its bytes a column, the byte in the scratch where its
   * level waits, and the byte where level 0 starts; level 0 adds its still water and base.
   */
  const SCROLLED = [
    { buffer: maps, size: 4, via: 0, from: 0 },
    { buffer: maps, size: 4, via: 0, from: HANDLES * 4 },
    { buffer: looks, size: 8, via: LEVEL_CELLS * 4, from: 0 },
    { buffer: maps, size: 4, via: 0, from: WATERS * 4 },
    { buffer: maps, size: 4, via: 0, from: WETS * 4 },
  ] as const;
  const SCROLLED_0 = [...SCROLLED, { buffer: stills, size: 4, via: 0, from: 0 }, { buffer: stills, size: 4, via: 0, from: BASE * 4 }] as const;

  /** Lists tiles outside the kept rectangle after reserving a column for shaping along its edges. */
  function uploadTiles(moved: number) {
    let count = 0;
    for (let level = 0; level < LEVELS; level++) {
      const redo = redone[level]!;
      if (redo.x < redo.z && redo.y < redo.w) return 0;
      if (((moved >> level) & 1) === 0) continue;
      const keep = kept[level]!;
      if (keep.x === keep.z || keep.y === keep.w) return 0;
      // Neighbour reads clamp against the map's edge.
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
    if (count) root.device.queue.writeBuffer(tileBuffer, 0, tileWords, 0, count);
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

    /**
     * Scrolls the maps of the levels that moved by less than their side, so each keeps the columns
     * it still holds, and sets which it keeps; a level in `whole` keeps none. Level 0's base scrolls
     * with it. With `listing`, the run lists of the cells a move takes off go back to the store.
     */
    scroll(frame: Frame, moved: number, whole: number, listing: boolean) {
      const raw = root.unwrap(frame.encoder);
      const shifts = levels.shift(moved, whole);
      for (const { level, dx, dz } of shifts) leavingWords.set([dx, dz, 1, 0], level * 4);
      // The run lists of the cells a move takes off a map go back to the store first
      if (shifts.length && listing) {
        leaving.write(leavingWords);
        const pass = frame.encoder.beginComputePass();
        release.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
        pass.end();
      }
      leavingWords.fill(0);
      for (const { level, dx, dz } of shifts) {
        // Row-major: one shifted copy moves every column, and those that wrap to the next row lie
        // in the columns filled again
        const shift = dz * SPAN + dx;
        const count = LEVEL_CELLS - Math.abs(shift);
        for (const { buffer, size, via, from } of level === 0 ? SCROLLED_0 : SCROLLED) {
          const start = from + level * LEVEL_CELLS * size;
          const gpu = root.unwrap(buffer);
          raw.copyBufferToBuffer(gpu, start, between, via, LEVEL_CELLS * size);
          raw.copyBufferToBuffer(between, via + Math.max(shift, 0) * size, gpu, start + Math.max(-shift, 0) * size, count * size);
        }
        // The handles the copy leaves where it did not write still name blocks their columns took along
        if (listing) {
          for (const handles of [HANDLES, WETS]) raw.clearBuffer(root.unwrap(maps), (handles + level * LEVEL_CELLS + (shift > 0 ? count : 0)) * 4, Math.abs(shift) * 4);
        }
      }
    },

    /**
     * Fills and shapes the columns that fill this frame: with `sparse`, only the tiles outside what
     * the levels in `moved` keep, when they fit the tile list; otherwise every column checks.
     */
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
