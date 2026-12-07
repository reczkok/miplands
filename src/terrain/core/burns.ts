import type { Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Row } from '../../app/rows.ts';
import { VOLUME } from '../../world/cells.ts';
import { BURNT_REACH, columnAt, UNBLASTED } from '../../world/land.ts';
import { BLASTS, Blasts, LEVELS, MAP_CELLS, MAP_TILE, MAP_TILES, SPAN, type Where } from './layout.ts';
import type { Levels } from './levels.ts';

export interface Burn {
  readonly x: number;
  readonly z: number;
  readonly reach: number;
  readonly seed: number;
}

/** Prepare up to 512 map tiles per frame */
const AHEAD = 512;
export const PREPARED = { column: 0, look: 1, still: 2, words: 3 } as const;

const empty = () => [Infinity, Infinity, -Infinity, -Infinity];
const same = (a: Burn, b: Burn) => a.x === b.x && a.z === b.z && a.reach === b.reach && a.seed === b.seed;
const NO_SITE = [0, 0, 0, 0] as const;
const sitesOf = (sites: readonly Burn[]) =>
  Array.from({ length: BLASTS }, (_, n) => (sites[n] ? ([sites[n].x, sites[n].z, sites[n].reach, sites[n].seed] as const) : NO_SITE));
/** Bounds of footprints added or removed, in world columns */
const changedOf = (was: readonly Burn[], now: readonly Burn[]) =>
  [...now.filter((site) => !was.some((old) => same(old, site))), ...was.filter((old) => !now.some((site) => same(old, site)))].map(
    (site) => {
      const reach = Math.ceil(site.reach * BURNT_REACH);
      return [site.x - reach, site.z - reach, site.x + reach, site.z + reach] as const;
    },
  );

export function create(root: TgpuRoot, where: TgpuUniform<typeof Where>, levels: Levels, tileRow: Row) {
  const { centres, origins } = levels;
  const blasts = root.createUniform(Blasts);
  let burnt: readonly Burn[] = [];

  const nearer = (nearest: d.v4f, site: d.v4f, xz: d.v2f) => {
    'use gpu';
    const off = xz - site.xy;
    const apart = std.length(off);
    const out = apart / site.z;
    return std.select(nearest, d.vec4f(out, off / std.max(apart, 1e-3), site.w), out < nearest.x);
  };
  /**
   * Where a point lies in the nearest of `sites`' footprints, as `land.burntOf` takes it: how far
   * out, in its reaches, under 1 inside, the way from its burst and its seed.
   */
  const nearestIn = (sites: TgpuUniform<typeof Blasts>) => (xz: d.v2f) => {
    'use gpu';
    let nearest = d.vec4f(UNBLASTED);
    for (let n = d.u32(0); n < sites.$.count; n++) nearest = nearer(nearest, sites.$.sites[n], xz);
    return nearest;
  };
  const blastedAt = nearestIn(blasts);
  /** Prepared columns are valid only for the burn sites and level origins used to generate them */
  const aheadBlasts = root.createUniform(Blasts);
  const ahead = root.createUniform(d.struct({ rects: d.arrayOf(d.vec4i, LEVELS), reads: d.u32 }));
  const aheadAt = nearestIn(aheadBlasts);
  const prepared = root.createBuffer(d.arrayOf(d.u32, PREPARED.words * MAP_CELLS)).$usage('storage');
  const preparing = prepared.as('mutable');
  const ready = prepared.as('readonly');
  /** Use the sparse-refill tile encoding */
  const aheadTiles = root.createUniform(d.arrayOf(d.vec4u, AHEAD / 4));
  const aheadWords = new Uint32Array(AHEAD);
  const prepare = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [MAP_TILE, MAP_TILE],
      in: { thread: d.builtin.globalInvocationId },
    })(({ thread }) => {
      'use gpu';
      const group = std.intdiv(thread.x, MAP_TILE);
      const tile = aheadTiles.$[std.intdiv(group, 4)][group % 4];
      const at = d.vec2i(
        (tile % MAP_TILES) * MAP_TILE + (thread.x % MAP_TILE),
        (std.intdiv(tile, MAP_TILES) % MAP_TILES) * MAP_TILE + thread.y,
      );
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

  /** Burns change materials and trees. Only coarse crown heights change, so the ground and its water stay valid */
  let burning = 0;
  const burnRects = Array.from({ length: LEVELS }, empty);
  const burned = Array.from({ length: LEVELS }, () => d.vec4i());
  /** ends marks the last tile boundary of each level in the preparation queue */
  let coming: { site: Burn; sites: readonly Burn[]; levels: number; tiles: number[]; done: number; ends: number[] } | undefined;
  let using = 0;

  /** Include a one-column border for shaping */
  function columnsOf(level: number, origin: d.v4i, rect: readonly number[]) {
    const cellOf = (along: number, from: number, round: (n: number) => number, out: number) =>
      Math.min(Math.max(round((along - from) / (1 << level)) + out, 0), SPAN);
    return [
      cellOf(rect[0]!, origin.x, Math.floor, -1),
      cellOf(rect[1]!, origin.y, Math.floor, -1),
      cellOf(rect[2]!, origin.x, Math.ceil, 1),
      cellOf(rect[3]!, origin.y, Math.ceil, 1),
    ] as const;
  }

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

  /** Prepare the finest levels first, including the neighbours used by shaping */
  function plan(site: Burn) {
    const sites = [...burnt, site].slice(-BLASTS);
    const world = Array.from({ length: LEVELS }, empty);
    const levels = scorched(changedOf(burnt, sites), world);
    const rects = Array.from({ length: LEVELS }, (): readonly [number, number, number, number] => [0, 0, 0, 0]);
    const [tiles, ends] = [[] as number[], [] as number[]];
    for (let level = 0; level < LEVELS; level++) {
      if ((levels >> level) & 1) {
        const [x0, z0, x1, z1] = columnsOf(level, origins[level]!, world[level]!);
        const [left, back, right, front] = (rects[level] = [
          Math.max(x0 - 1, 0),
          Math.max(z0 - 1, 0),
          Math.min(x1 + 1, SPAN),
          Math.min(z1 + 1, SPAN),
        ]);
        for (let tz = Math.floor(back / MAP_TILE); tz < Math.ceil(front / MAP_TILE); tz++) {
          for (let tx = Math.floor(left / MAP_TILE); tx < Math.ceil(right / MAP_TILE); tx++)
            tiles.push((level * MAP_TILES + tz) * MAP_TILES + tx);
        }
      }
      ends.push(tiles.length);
    }
    aheadBlasts.write({ count: sites.length, sites: sitesOf(sites) });
    ahead.write({ rects, reads: 0 });
    coming = { site, sites, levels, tiles, done: 0, ends };
  }

  function generateAhead(frame: Frame, moved: number) {
    if (!coming || !tileRow.ready) return;
    if (moved & coming.levels) plan(coming.site);
    const count = Math.min(AHEAD, coming!.tiles.length - coming!.done);
    if (count === 0) return;
    for (let n = 0; n < count; n++) aheadWords[n] = coming!.tiles[coming!.done + n]!;
    aheadTiles.write(aheadWords.subarray(0, count));
    const pass = frame.encoder.beginComputePass();
    prepare.with(pass).dispatchWorkgroups(count);
    pass.end();
    coming!.done += count;
  }

  /** Reuse only complete levels prepared for the current set of burn sites */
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

    /** Consume the refill mask for this frame */
    take() {
      const burns = burning;
      burning = 0;
      return burns;
    },

    readAhead(frame: Frame, burns: number, moved: number) {
      // A scroll invalidates prepared column coordinates
      const reads = burns ? readsAhead(burns) & ~moved : 0;
      if (!burns) generateAhead(frame, moved);
      if (reads !== using) ahead.patch({ reads });
      using = reads;
    },

    meetsVolume(x: number, z: number) {
      const scorched = burnRects[0]!;
      return scorched[0]! < x + VOLUME && scorched[2]! > x && scorched[1]! < z + VOLUME && scorched[3]! > z;
    },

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
        touched.set(
          none
            ? [x0, z0, x1, z1]
            : [Math.min(touched[at]!, x0), Math.min(touched[at + 1]!, z0), Math.max(touched[at + 2]!, x1), Math.max(touched[at + 3]!, z1)],
          at,
        );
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
