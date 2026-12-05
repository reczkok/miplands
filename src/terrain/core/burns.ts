import type { Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Row } from '../../app/rows.ts';
import { VOLUME } from '../../world/cells.ts';
import { BURNT_REACH, columnAt } from '../../world/land.ts';
import { BLASTS, Blasts, LEVELS, MAP_CELLS, MAP_TILE, MAP_TILES, SPAN, type Where } from './layout.ts';
import type { Levels } from './levels.ts';

/** A big blast's footprint: its centre column, how far out it burns and the seed of its outline. */
export interface Burn {
  readonly x: number;
  readonly z: number;
  readonly reach: number;
  readonly seed: number;
}

/** Tiles of a burn generated ahead of it in a frame: 512 tiles of 64 columns. */
const AHEAD = 512;
/** A column a burn generated ahead, as the maps lay it out: three words, its column, look and still water. */
export const PREPARED = { column: 0, look: 1, still: 2, words: 3 } as const;

/** No rectangle yet: the first one grown into it replaces it. */
const empty = () => [Infinity, Infinity, -Infinity, -Infinity];
const same = (a: Burn, b: Burn) => a.x === b.x && a.z === b.z && a.reach === b.reach && a.seed === b.seed;
/** The sites as `Blasts` holds them, `BLASTS` of them, empty past the last. */
const sitesOf = (sites: readonly Burn[]) => Array.from({ length: BLASTS }, (_, n) => (sites[n] ? d.vec4f(sites[n].x, sites[n].z, sites[n].reach, sites[n].seed) : d.vec4f()));
/** The footprints that came or went between the sites `was` and `now`, with the world's cells round each, from x and z to x and z. */
const changedOf = (was: readonly Burn[], now: readonly Burn[]) =>
  [...now.filter((site) => !was.some((old) => same(old, site))), ...was.filter((old) => !now.some((site) => same(old, site)))].map((site) => {
    const reach = Math.ceil(site.reach * BURNT_REACH);
    return [site.x - reach, site.z - reach, site.x + reach, site.z + reach] as const;
  });

/**
 * Big blasts' footprints burnt into the land: where a point lies in them for the columns the maps
 * fill, which levels fill again as they come and go, and a burn's columns generated ahead of it.
 */
export function create(root: TgpuRoot, where: TgpuUniform<typeof Where>, levels: Levels, tileRow: Row) {
  const { centres, origins } = levels;
  const blasts = root.createUniform(Blasts);
  /** The footprints last burnt into the land. */
  let burnt: readonly Burn[] = [];

  /**
   * The nearer to `xz` of `nearest` and the blast `site`, as `blastedAt` gives it.
   */
  const nearer = (nearest: d.v4f, site: d.v4f, xz: d.v2f) => {
    'use gpu';
    const off = xz - site.xy;
    const apart = std.length(off);
    return std.select(nearest, d.vec4f(apart / site.z, off / std.max(apart, 1e-3), site.w), apart / site.z < nearest.x);
  };
  /**
   * Where a point lies in the nearest blast's footprint, as `land.burntOf` takes it: how far out,
   * in its reaches, under 1 inside, the way from its burst and its seed.
   */
  const blastedAt = (xz: d.v2f) => {
    'use gpu';
    let nearest = d.vec4f(2, 0, 0, 0);
    for (let n = d.u32(0); n < blasts.$.count; n++) nearest = nearer(nearest, blasts.$.sites[n], xz);
    return nearest;
  };
  /**
   * A burn generated before it happens: the sites the land burns with once it does, each level's
   * columns it fills then, and a bit for each level whose fill this frame reads them from
   * `prepared` instead of generating them.
   */
  const ahead = root.createUniform(d.struct({ blasts: Blasts, rects: d.arrayOf(d.vec4i, LEVELS), reads: d.u32 }));
  /** Where a point lies in the prepared burn's footprints, as `blastedAt` gives it for the land's. */
  const aheadAt = (xz: d.v2f) => {
    'use gpu';
    let nearest = d.vec4f(2, 0, 0, 0);
    for (let n = d.u32(0); n < ahead.$.blasts.count; n++) nearest = nearer(nearest, ahead.$.blasts.sites[n], xz);
    return nearest;
  };
  /** Each level's columns as the prepared burn generates them, laid out as the maps, `PREPARED.words` each. */
  const prepared = root.createBuffer(d.arrayOf(d.u32, PREPARED.words * MAP_CELLS)).$usage('storage');
  const preparing = prepared.as('mutable');
  const ready = prepared.as('readonly');
  /** The tiles the burn generates ahead this frame, packed as the sparse refill's. */
  const aheadTiles = root.createUniform(d.arrayOf(d.vec4u, AHEAD / 4));
  const aheadWords = new Uint32Array(AHEAD);
  /** Generates the prepared burn's columns of this frame's tiles. */
  const prepare = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [MAP_TILE, MAP_TILE],
      in: { thread: d.builtin.globalInvocationId },
    })(({ thread }) => {
      'use gpu';
      const group = std.intdiv(thread.x, MAP_TILE);
      const tile = aheadTiles.$[std.intdiv(group, 4)][group % 4];
      const at = d.vec2i(d.i32((tile % MAP_TILES) * MAP_TILE + thread.x % MAP_TILE), d.i32((std.intdiv(tile, MAP_TILES) % MAP_TILES) * MAP_TILE + thread.y));
      const level = std.intdiv(tile, MAP_TILES * MAP_TILES);
      const rect = ahead.$.rects[level];
      if (std.any(std.lt(at, rect.xy)) || std.any(std.ge(at, rect.zw))) return;
      const spacing = d.i32(1) << level;
      const cell = where.$.levels[level].xy + at * spacing;
      const filled = columnAt(cell, spacing, aheadAt(d.vec2f(cell) + d.f32(spacing) * 0.5));
      const word = ((level * SPAN + d.u32(at.y)) * SPAN + d.u32(at.x)) * PREPARED.words;
      preparing.$[word] = filled.column;
      preparing.$[word + PREPARED.look] = filled.look;
      preparing.$[word + PREPARED.still] = filled.still;
    }),
  });

  /**
   * Levels a burn fills again at the next frame, a bit each, and of each the world's cells round
   * the footprints that came or went, from x and z to x and z. A burn changes the land's kinds,
   * trees and looks, and the coarse levels' heights where crowns burn off, never the ground or
   * its water, so only those columns fill and only what reads them follows.
   */
  let burning = 0;
  const burnRects = Array.from({ length: LEVELS }, empty);
  /** For each level, the columns that fill again as a burn changed them, as `Where.burned` holds them. */
  const burned = Array.from({ length: LEVELS }, () => d.vec4i());
  /**
   * The burn being generated ahead: the site it adds, the sites it burns with, the levels it
   * fills, the tiles to generate in order and how many are done, and
   * where each level's tiles end. `using` holds the levels whose fill read it last frame.
   */
  let coming: { site: Burn; sites: readonly Burn[]; levels: number; tiles: number[]; done: number; ends: number[] } | undefined;
  let using = 0;

  /** A level's columns round the world's cells `rect`, a column more each way for shaping, clamped to its map. */
  function columnsOf(level: number, origin: d.v4i, rect: readonly number[]) {
    const cellOf = (along: number, from: number, round: (n: number) => number, out: number) => Math.min(Math.max(round((along - from) / (1 << level)) + out, 0), SPAN);
    return [cellOf(rect[0]!, origin.x, Math.floor, -1), cellOf(rect[1]!, origin.y, Math.floor, -1), cellOf(rect[2]!, origin.x, Math.ceil, 1), cellOf(rect[3]!, origin.y, Math.ceil, 1)] as const;
  }

  /** The levels holding any of the footprints `changed`, a bit each, with each footprint's cells grown into the levels' `rects`. */
  function scorched(changed: readonly (readonly number[])[], rects: number[][]) {
    let levels = 0;
    for (const [x0, z0, x1, z1] of changed) {
      const [x, z, reach] = [(x0! + x1!) / 2, (z0! + z1!) / 2, (x1! - x0!) / 2];
      for (let level = 0; level < LEVELS; level++) {
        const half = (SPAN / 2) << level;
        const [cx, cz] = centres[level]!;
        if (Math.max(Math.abs(x - cx!), Math.abs(z - cz!)) >= half + reach) continue;
        levels |= 1 << level;
        const rect = rects[level]!;
        rect.splice(0, 4, Math.min(rect[0]!, x0!), Math.min(rect[1]!, z0!), Math.max(rect[2]!, x1!), Math.max(rect[3]!, z1!));
      }
    }
    return levels;
  }

  /**
   * Lays out the generating ahead of a burn adding `site` to those burnt now, at the levels'
   * places now: each level's columns that a fill would generate, its burned columns and those
   * beside them, in tiles, finest level first.
   */
  function plan(site: Burn) {
    const sites = [...burnt, site].slice(-BLASTS);
    const world = Array.from({ length: LEVELS }, empty);
    const levels = scorched(changedOf(burnt, sites), world);
    const rects = Array.from({ length: LEVELS }, () => d.vec4i());
    const [tiles, ends] = [[] as number[], [] as number[]];
    for (let level = 0; level < LEVELS; level++) {
      if ((levels >> level) & 1) {
        const [x0, z0, x1, z1] = columnsOf(level, origins[level]!, world[level]!);
        const rect = (rects[level] = d.vec4i(Math.max(x0 - 1, 0), Math.max(z0 - 1, 0), Math.min(x1 + 1, SPAN), Math.min(z1 + 1, SPAN)));
        for (let tz = Math.floor(rect.y / MAP_TILE); tz < Math.ceil(rect.w / MAP_TILE); tz++) {
          for (let tx = Math.floor(rect.x / MAP_TILE); tx < Math.ceil(rect.z / MAP_TILE); tx++) tiles.push((level * MAP_TILES + tz) * MAP_TILES + tx);
        }
      }
      ends.push(tiles.length);
    }
    ahead.write({ blasts: { count: sites.length, sites: sitesOf(sites) }, rects, reads: 0 });
    coming = { site, sites, levels, tiles, done: 0, ends };
  }

  /** Generates the next tiles of the burn coming, if any are left, at the levels' places this frame. */
  function generateAhead(frame: Frame, moved: number) {
    if (!coming || !tileRow.ready) return;
    if (moved & coming.levels) plan(coming.site);
    const count = Math.min(AHEAD, coming!.tiles.length - coming!.done);
    if (count === 0) return;
    for (let n = 0; n < count; n++) aheadWords[n] = coming!.tiles[coming!.done + n]!;
    root.device.queue.writeBuffer(root.unwrap(aheadTiles), 0, aheadWords, 0, count);
    const pass = frame.encoder.beginComputePass();
    prepare.with(pass).dispatchWorkgroups(count);
    pass.end();
    coming!.done += count;
  }

  /**
   * The levels whose burned columns a fill this frame reads from the burn generated ahead: those
   * it generated whole for the sites burnt now, at the levels' places now.
   */
  function readsAhead(burns: number) {
    const was = coming;
    coming = undefined;
    if (!was || was.sites.length !== burnt.length || !was.sites.every((site, n) => same(site, burnt[n]!))) return 0;
    let levels = 0;
    for (let level = 0; level < LEVELS; level++) if ((burns >> level) & 1 && was.ends[level]! <= was.done) levels |= 1 << level;
    return levels;
  }

  return {
    blastedAt,
    ahead,
    ready,
    prepared,
    prepare,
    burned,

    /** The levels a burn fills again this frame, a bit each, taken so the next frame starts with none. */
    take() {
      const burns = burning;
      burning = 0;
      return burns;
    },

    /**
     * Lets this frame's fill of the levels a burn generated whole, among `burns` and not in
     * `moved`, read it; with no burn, generates the next tiles of the one coming.
     */
    readAhead(frame: Frame, burns: number, moved: number) {
      // A burn generated ahead fills the levels it generated whole that kept their places
      const reads = burns ? readsAhead(burns) & ~moved : 0;
      if (!burns) generateAhead(frame, moved);
      if (reads !== using) ahead.writePartial({ reads });
      using = reads;
    },

    /** Whether the cells round level 0's burnt footprints meet the volume, its corner at `x, z`. */
    meetsVolume(x: number, z: number) {
      const scorched = burnRects[0]!;
      return scorched[0]! < x + VOLUME && scorched[2]! > x && scorched[1]! < z + VOLUME && scorched[3]! > z;
    },

    /** The world's cells round the footprints that came or went in `level`, from x and z to x and z. */
    cellsOf(level: number) {
      return burnRects[level]! as [number, number, number, number];
    },

    /**
     * Sets each level's `burned` columns: those round the footprints a burn left in `levels`, a
     * column more each way for shaping, and nothing for the rest; adds them to the cells whose
     * faces list again in `touched`, as `Edits` has them. Returns a bit for each level whose map
     * holds any.
     */
    columns(levels: number, touched: Int32Array) {
      let burnt = 0;
      for (let level = 0; level < LEVELS; level++) {
        const [origin, cells, rect] = [origins[level]!, burned[level]!, burnRects[level]!];
        cells.x = cells.y = cells.z = cells.w = 0;
        if (((levels >> level) & 1) === 0) continue;
        const [x0, z0, x1, z1] = columnsOf(level, origin, rect);
        rect.splice(0, 4, ...empty());
        if (x0 >= x1 || z0 >= z1) continue;
        [cells.x, cells.y, cells.z, cells.w] = [x0, z0, x1, z1];
        burnt |= 1 << level;
        const at = level * 4;
        const none = touched[at]! >= touched[at + 2]!;
        touched.set(none ? [x0, z0, x1, z1] : [Math.min(touched[at]!, x0), Math.min(touched[at + 1]!, z0), Math.max(touched[at + 2]!, x1), Math.max(touched[at + 3]!, z1)], at);
      }
      return burnt;
    },

    /**
     * Burns `sites`, up to `BLASTS` of them, into the land, telling `regenerated` the world's cells
     * round each footprint that came or went: the levels holding one fill again at the next frame.
     */
    burn(sites: readonly Burn[], regenerated?: (x0: number, z0: number, x1: number, z1: number) => void) {
      const held = sites.slice(-BLASTS);
      const changed = changedOf(burnt, held);
      for (const [x0, z0, x1, z1] of changed) regenerated?.(x0, z0, x1, z1);
      burning |= scorched(changed, burnRects);
      burnt = held;
      blasts.write({ count: held.length, sites: sitesOf(held) });
    },

    plan,
  };
}

export type Burns = ReturnType<typeof create>;
