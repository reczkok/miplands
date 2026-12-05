import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { SIDE, SIDE_SHIFT, tileKey } from '../../world/bricks.ts';
import { HEIGHT_MASK, LEVEL } from '../../world/cells.ts';
import { heightOf, seaOf, stillOf, stillWord, surfaceOf, Water, waterWord } from '../../world/land.ts';
import { WET } from '../../water/fluid.ts';
import { LEVELS, RESTS, SETTLE, SHELVES, SKY, SPAN, UNDER_BAND, WATERS, WETS } from '../terrain.ts';
import { type Pool } from './derive.ts';
import { ASK, type Asked, NOT_ASKED } from './gen.ts';
import { baseOf, COLUMNS, type Context, EDITED, fieldsOf, type Lay, LayJob, LOWERED, mapIndex, onMap, REDUCED, seaAt, seaBand, SHUT, stillTop, WATER_ONLY } from './schema.ts';

/** Places laid over the maps in a frame at most, and the slots of the tiles they read. */
const LAYS = 1 << 13;
const LISTED = 1 << 16;
const JOB = fieldsOf(LayJob);
const JOB_WORDS = d.sizeOf(LayJob) / 4;
/**
 * The columns the land's lays wider than a tile sweep in a frame at most, past their first: a burst
 * of edits lays the far levels, which wait for edits anyway, over the frames after.
 */
const SWEPT = 1 << 15;
/** The most columns a side of a map cell whose wet spaces a lay job reads, evenly apart. */
const SAMPLED = 8;
/** A space under its column's ground counts this much in `wetScan`'s count, over the one every space counts. */
const UNDER = 128;
/** A cave whose water stands this near its roof is full. */
const FULL = 0.05;
/** The most bands of wet spaces a map cell lists. */
const BANDS = 8;
/** How a wider cell takes its edited columns: not at all, whole, sinking to them, or rising to the tallest. */
const NONE = 0;
const WHOLE = 1;
const SINKS = 2;
const RISES = 3;
/** A wider cell that keeps its own column. */
const KEEPS = 0xffffffff;

/**
 * The jobs that lay derived columns over the levels' maps, a workgroup to a tile or to a cell wider
 * than a tile, with the slots of their tiles' columns and water, and the kernel that lays their
 * ground and water. `runs.ts` lays their run lists and looks after it.
 */
export function create(root: TgpuRoot, { where, map, pools, records, store, settled }: Context, { derived, bedOf, generated }: Pool) {
  const jobs = root.createBuffer(d.arrayOf(LayJob, LAYS)).$usage('storage');
  const lists = root.createBuffer(d.arrayOf(d.u32, LISTED)).$usage('storage');
  /** Beside each tile's slot in `lists`, the slot of the water it holds, or `SHUT` where it holds the generator's. */
  const poolLists = root.createBuffer(d.arrayOf(d.u32, LISTED)).$usage('storage');
  /** A bit for each map cell whose word an edit laid this frame, for `lookRuns` to give its look. */
  const relooks = root.createMutable(d.arrayOf(d.atomic(d.u32), (LEVELS * SPAN * SPAN) / 32));
  const laying = jobs.as('readonly');
  const listed = lists.as('readonly');
  const poolListed = poolLists.as('readonly');

  /** Where the derived column `x, z` columns into a lay job's square lies in the pool, from its list of slots `n` tiles a side, or `SHUT`. */
  const pooledIn = (list: number, n: number, x: number, z: number) => {
    'use gpu';
    const slot = listed.$[list + (z >>> SIDE_SHIFT) * n + (x >>> SIDE_SHIFT)];
    return std.select(slot * COLUMNS + (z & (SIDE - 1)) * SIDE + (x & (SIDE - 1)), SHUT, slot === SHUT);
  };
  /** The derived column `x, z` columns into a lay job's square, or 0 where none is. */
  const derivedIn = (list: number, n: number, x: number, z: number) => {
    'use gpu';
    const at = pooledIn(list, n, x, z);
    if (at === SHUT) return d.u32(0);
    return derived.$[at];
  };
  /** The slot of the water of the tile `x, z` columns into a lay job's square, as `derivedIn` finds its columns'. */
  const poolIn = (list: number, n: number, x: number, z: number) => {
    'use gpu';
    return poolListed.$[list + (z >>> SIDE_SHIFT) * n + (x >>> SIDE_SHIFT)];
  };

  /**
   * The water over a derived column, `at` columns into its tile, on its bed: what its tile holds in
   * slot `pool` of the pools, or where it holds none of its own, the generator's still water at its
   * surface over the bed.
   */
  const waterOver = (column: number, bed: number, pool: number, at: number, place: d.v2i) => {
    'use gpu';
    if (pool !== SHUT && pools.$.written[pool] !== 0) return pools.$.depths[pool * COLUMNS + at];
    const top = settled.still(place, stillTop(column));
    return std.select(d.f32(0), std.max(stillOf(top) - bed, 0), top > 0);
  };
  /**
   * Whether water over a column at `surface` draws as the sea, at its own level: the sea's, or
   * still water of a lake the generator filled to the sea's surface that has drained up to
   * `LOWERED` cells under it: it stands in the lake's tiles, its slot's rest in slot `pool`, `at`
   * columns in, stands in that band, as a drained lake's rest does, or the record of the tile of
   * column `place` draws it as the sea.
   */
  const seaOver = (column: number, pool: number, at: number, surface: number, place: d.v2i) => {
    'use gpu';
    if (seaAt(surface)) return true;
    if (surface >= LEVEL || surface < LEVEL - LOWERED) return false;
    // Land carved in the lake's tiles and flooded from it has no rest, but holds the lake's water
    if (settled.member(std.bitShiftRight(place, d.vec2u(SIDE_SHIFT)))) return true;
    // A slot not yet written holds no rest of this tile's
    if (pool === SHUT || pools.$.written[pool] === 0) return false;
    const rest = pools.$.depths[RESTS + pool * COLUMNS + at];
    if (rest <= WET) return false;
    return seaBand(d.f32(baseOf(column)) + rest) || (settled.at(std.bitShiftRight(place, d.vec2u(SIDE_SHIFT))).state & SETTLE.plane) !== 0;
  };
  /** The water word over the derived column at `pooled` in the pool, `at` columns into its tile, whose water is in slot `pool`. */
  const waterAt = (column: number, pooled: number, pool: number, at: number, place: d.v2i) => {
    'use gpu';
    const bed = bedOf(column, pooled);
    const amount = waterOver(column, bed, pool, at, place);
    const surface = bed + amount;
    const kind = std.select(d.u32(Water.dry), std.select(d.u32(Water.pool), d.u32(Water.sea), seaOver(column, pool, at, surface, place)), amount > WET);
    return waterWord(kind, surface);
  };

  /**
   * Of the water standing in spaces other than the grounds' of the columns of a lay job's square
   * from `corner`, `side` a side, as the records of their tiles' water slots hold it, `SAMPLED`
   * columns a side at most, evenly apart: the lowest floor at or over `low` and the lowest ceiling
   * of the spaces from there, `SKY` where none is; and the summed surfaces and the count of the
   * spaces whose floors lie in `band`, from its first up to its second, each under its column's
   * ground counting `UNDER` more. A cave full to its roof counts nowhere.
   */
  const wetScan = (list: number, n: number, corner: d.v2u, side: number, low: number, band: d.v2f) => {
    'use gpu';
    let found = d.vec4f(SKY, SKY, 0, 0);
    const across = std.min(side, d.u32(SAMPLED));
    const step = std.intdiv(side, across);
    for (let i = d.u32(0); i < across * across; i++) {
      const x = corner.x + (i % across) * step;
      const z = corner.y + std.intdiv(i, across) * step;
      const pool = poolIn(list, n, x, z);
      if (pool === SHUT) continue;
      if (pools.$.written[pool] === 0) continue;
      const block = records.blockOf(pool);
      if (block === 0) continue;
      const entry = records.entryOf(block, (z & (SIDE - 1)) * SIDE + (x & (SIDE - 1)));
      // A space under the ground's, such as a cave under a lake's bed, has its floor under the roof
      const roof = records.roofIn(entry.y);
      for (let k = d.u32(0); k < records.countIn(entry.y); k++) {
        const record = records.atRecord(records.firstIn(block, entry.x), k);
        const water = records.valueOf(record, 1);
        const floor = records.floorOf(record);
        // A cave its water fills to the roof shows no surface: it stays unlisted
        if (water <= WET || (floor < roof && floor + water >= records.ceilingOf(record) - FULL)) continue;
        if (floor >= low) found = d.vec4f(std.min(found.x, floor), std.min(found.y, records.ceilingOf(record)), found.z, found.w);
        if (floor >= band.x && floor < band.y) found = d.vec4f(found.x, found.y, found.z + floor + water, found.w + 1 + std.select(d.f32(0), UNDER, floor < roof));
      }
    }
    return found;
  };
  /**
   * Lists the water a map cell over a lay job's square from `corner`, `side` a side, holds in spaces
   * other than its ground's, giving back the list it held. Its columns' wet spaces go in bands from the
   * lowest up, each from the lowest floor over the band below to the lowest ceiling over that floor,
   * listed where half the columns `wetScan` reads hold water in the band, at their mean surface. The last of the
   * `BANDS` it lists runs to the sky, taking every space over the bands under it. Each scan of the
   * square finds the next band and sums the one before it. A band most of whose spaces lie under
   * their columns' grounds, caves, is listed with `UNDER_BAND` set in its floor's word.
   */
  const layWets = (at: number, list: number, n: number, corner: d.v2u, side: number) => {
    'use gpu';
    const bands = d.arrayOf(d.vec2f, BANDS)();
    const under = d.arrayOf(d.bool, BANDS)();
    let listed = d.u32(0);
    let above = d.f32(-1);
    let band = d.vec2f(SKY, SKY);
    for (let scan = 0; scan < SHELVES; scan++) {
      const found = wetScan(list, n, corner, side, above, band);
      const sampled = std.min(side, d.u32(SAMPLED));
      const count = found.w % UNDER;
      if (band.x < SKY && count * 2 >= d.f32(sampled * sampled)) {
        bands[listed] = d.vec2f(band.x, found.z / count);
        under[listed] = ((found.w - count) / UNDER) * 2 > count;
        listed++;
      }
      if (found.x >= SKY || listed >= BANDS) break;
      const high = std.select(found.y, d.f32(SKY), listed === BANDS - 1);
      band = d.vec2f(found.x, high);
      above = std.max(high, found.x + 1);
    }
    let block = d.u32(0);
    if (listed > 0) block = store.take(listed * 2);
    // A list that finds no block keeps the cell's last, counted as the store's refused
    if (listed > 0 && block === 0) return;
    for (let i = d.u32(0); i < listed; i++) {
      map.$[block + 1 + i * 2] = d.u32(bands[i].x) | std.select(d.u32(0), UNDER_BAND, under[i]);
      map.$[block + 2 + i * 2] = std.bitcastF32toU32(bands[i].y);
    }
    store.give(map.$[WETS + at]);
    map.$[WETS + at] = block;
  };

  /**
   * The generated column each cell of a lay job's level stands for, from its least column at its
   * spacing, which its water and a coarse cell's sweep read: `REDUCED` at level 1, fewer above, and
   * none at level 0, whose columns are all derived.
   */
  const asked: Asked = {
    jobs: LAYS,
    per: REDUCED,
    at: (job, i) => {
      'use gpu';
      const level = laying.$[job].level & (WATER_ONLY - 1);
      const across = (d.u32(1) << std.max(d.u32(SIDE_SHIFT), level)) >>> level;
      if (level === 0 || i >= across * across) return NOT_ASKED;
      const side = d.u32(1) << level;
      return d.vec4i(laying.$[job].least + d.vec2i(d.vec2u(i % across, std.intdiv(i, across)) * side), d.i32(side), ASK.burnt);
    },
  };

  const counted = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  const summed = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  const stood = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  const tallest = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  const risen = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  const nearest = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  const targets = tgpu.workgroupVar(d.arrayOf(d.u32, REDUCED));
  const modes = tgpu.workgroupVar(d.arrayOf(d.u32, REDUCED));
  /** Of a wider cell's columns, how many lie in touched tiles. */
  const seen = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  /** Of a wider cell's columns in touched tiles, the one whose height is nearest its laid ground: how far, shifted 16 up, and its place in the cell. */
  const groundColumns = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  /** Each wider cell's ground as it is laid, and the column it takes, `KEEPS` where it keeps its own. */
  const groundsOf = tgpu.workgroupVar(d.arrayOf(d.f32, REDUCED));
  const laidColumns = tgpu.workgroupVar(d.arrayOf(d.u32, REDUCED));

  /**
   * Lays derived columns over a level's map, a workgroup to a tile, or to a cell wider than a tile:
   * level 0 takes each edited column as it is. A wider cell most of whose columns were edited, as a
   * crater's are, takes their mean height whole; one they lowered by half a cell or more on the
   * whole sinks by that much from the height they stood at; one with columns built up rises to the
   * tallest of them; any other is left as it is. Each carries the kind of the edited column nearest
   * its height, the tallest first, then the first by z and x. Its water is the water of the body its
   * ground belongs to: that of its column whose height is nearest the ground it is laid at, the
   * first by z and x, so a cell over a brink or a wall holds the water on its own side of the step,
   * or none.
   */
  const lay = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      const job = LayJob(laying.$[wid.x]);
      const level = job.level & (WATER_ONLY - 1);
      const landed = (job.level & WATER_ONLY) === 0;
      const least = d.vec2i(job.least);
      const list = job.list;
      const side = d.u32(1) << level;
      const shift = std.max(d.u32(SIDE_SHIFT), level);
      const square = d.u32(1) << shift;
      const n = square >>> SIDE_SHIFT;
      const across = square >>> level;
      const origin = where.$.levels[level].xy;
      if (level === 0) {
        const pooled = pooledIn(list, d.u32(1), lid & (SIDE - 1), lid >>> SIDE_SHIFT);
        const column = std.select(derived.$[pooled], d.u32(0), pooled === SHUT);
        const place = least + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
        const cell = place - origin;
        if (column !== 0 && onMap(cell)) {
          const at = mapIndex(0, cell);
          if (landed && (column & EDITED) !== 0) {
            map.$[at] = column & 0xffff;
            std.atomicOr(relooks.$[at >>> 5], d.u32(1) << (at & 31));
          }
          map.$[WATERS + at] = waterAt(column, pooled, poolListed.$[list], lid, place);
          layWets(at, list, d.u32(1), d.vec2u(lid & (SIDE - 1), lid >>> SIDE_SHIFT), d.u32(1));
        }
        return;
      }
      if (lid < across * across) {
        std.atomicStore(counted.$[lid], 0);
        std.atomicStore(summed.$[lid], 0);
        std.atomicStore(stood.$[lid], 0);
        std.atomicStore(tallest.$[lid], 0);
        std.atomicStore(risen.$[lid], 0);
        std.atomicStore(nearest.$[lid], 0xffffffff);
        std.atomicStore(seen.$[lid], 0);
        std.atomicStore(groundColumns.$[lid], 0xffffffff);
      }
      std.workgroupBarrier();
      for (let i = lid; i < square * square; i += COLUMNS) {
        const x = i & (square - 1);
        const z = i >>> shift;
        const pooled = pooledIn(list, n, x, z);
        if (pooled === SHUT || derived.$[pooled] === 0) continue;
        const column = derived.$[pooled];
        const c = (z >>> level) * across + (x >>> level);
        std.atomicAdd(seen.$[c], 1);
        if (!landed || (column & EDITED) === 0) continue;
        const height = column & HEIGHT_MASK;
        const base = baseOf(column);
        const order = (z & (side - 1)) * side + (x & (side - 1));
        std.atomicAdd(counted.$[c], 1);
        std.atomicAdd(summed.$[c], height);
        std.atomicAdd(stood.$[c], base);
        std.atomicMax(tallest.$[c], (height << 14) | order);
        if (height > base) std.atomicMax(risen.$[c], (height << 14) | order);
      }
      std.workgroupBarrier();
      if (lid < across * across) {
        const count = std.atomicLoad(counted.$[lid]);
        const sum = std.atomicLoad(summed.$[lid]);
        const all = side * side;
        const was = std.atomicLoad(stood.$[lid]);
        const sunk = d.i32(was) - d.i32(sum);
        let mode = d.u32(NONE);
        let target = d.u32(0);
        if (count > 0 && count * 2 >= all) {
          mode = WHOLE;
          target = std.intdiv(sum, count) + std.select(d.u32(0), d.u32(1), (sum % count) * 2 >= count);
        } else if (count > 0 && sunk * 2 >= d.i32(all)) {
          // Rounded as the mean height they stood at, less how far they sank on the whole
          const mean = d.i32(std.intdiv(was, count)) - std.intdiv(sunk, d.i32(all));
          const part = d.i32((was % count) * all) - (sunk % d.i32(all)) * d.i32(count);
          mode = SINKS;
          target = d.u32(std.max(0, mean + std.select(0, 1, part * 2 >= d.i32(count * all)) - std.select(0, 1, part * 2 < -d.i32(count * all))));
        } else if (std.atomicLoad(risen.$[lid]) !== 0) mode = RISES;
        modes.$[lid] = mode;
        targets.$[lid] = target;
      }
      std.workgroupBarrier();
      for (let i = lid; i < square * square; i += COLUMNS) {
        const x = i & (square - 1);
        const z = i >>> shift;
        const c = (z >>> level) * across + (x >>> level);
        if (modes.$[c] !== WHOLE && modes.$[c] !== SINKS) continue;
        const column = derivedIn(list, n, x, z);
        if ((column & EDITED) === 0) continue;
        const order = (z & (side - 1)) * side + (x & (side - 1));
        const height = d.i32(column & HEIGHT_MASK);
        const first = std.select(order + 1, d.u32(0), (std.atomicLoad(tallest.$[c]) & 0x3fff) === order);
        std.atomicMin(nearest.$[c], (d.u32(std.abs(height - d.i32(targets.$[c]))) << 15) | first);
      }
      std.workgroupBarrier();
      // Each cell's ground as it is laid, before the column its water comes from
      if (lid < across * across) {
        const corner = d.vec2u(lid % across, std.intdiv(lid, across)) * side;
        const cell = std.bitShiftRight(least + d.vec2i(corner) - origin, d.vec2u(level));
        let ground = d.f32(1e9);
        let column = d.u32(KEEPS);
        if (onMap(cell)) {
          ground = d.f32(heightOf(map.$[mapIndex(level, cell)]));
          const mode = modes.$[lid];
          if (mode !== NONE) {
            let order = std.atomicLoad(risen.$[lid]) & 0x3fff;
            if (mode !== RISES) {
              const first = std.atomicLoad(nearest.$[lid]) & 0x7fff;
              order = std.select(first - 1, std.atomicLoad(tallest.$[lid]) & 0x3fff, first === 0);
            }
            const chosen = derivedIn(list, n, corner.x + (order % side), corner.y + std.intdiv(order, side)) & 0xffff;
            let taken = chosen;
            if (mode !== RISES) taken = (chosen & ~d.u32(HEIGHT_MASK)) | targets.$[lid];
            const height = d.f32(heightOf(taken));
            if (mode === WHOLE || (mode === SINKS && height < ground) || (mode === RISES && height > ground)) {
              column = taken;
              ground = height;
            }
          }
        }
        groundsOf.$[lid] = ground;
        laidColumns.$[lid] = column;
      }
      std.workgroupBarrier();
      for (let i = lid; i < square * square; i += COLUMNS) {
        const x = i & (square - 1);
        const z = i >>> shift;
        const pooled = pooledIn(list, n, x, z);
        if (pooled === SHUT || derived.$[pooled] === 0) continue;
        const c = (z >>> level) * across + (x >>> level);
        const off = std.abs(d.f32(derived.$[pooled] & HEIGHT_MASK) - groundsOf.$[c]);
        const order = (z & (side - 1)) * side + (x & (side - 1));
        std.atomicMin(groundColumns.$[c], (d.u32(std.min(off, 0xffff)) << 16) | order);
      }
      std.workgroupBarrier();
      if (lid >= across * across) return;
      const corner = d.vec2u(lid % across, std.intdiv(lid, across)) * side;
      const cell = std.bitShiftRight(least + d.vec2i(corner) - origin, d.vec2u(level));
      if (!onMap(cell)) return;
      const at = mapIndex(level, cell);
      // The cell's water is its ground column's; its columns in untouched tiles hold the generator's, whose column stands for them
      const place = least + d.vec2i(corner);
      const made = generated(wid.x * REDUCED + lid);
      let word = stillWord(settled.still(place + d.i32(side >>> 1), made.y), d.f32(heightOf(made.x)));
      const key = std.atomicLoad(groundColumns.$[lid]);
      const left = side * side - std.atomicLoad(seen.$[lid]);
      if (key !== 0xffffffff && (left === 0 || d.f32(key >>> 16) <= std.abs(d.f32(heightOf(made.x)) - groundsOf.$[lid]))) {
        const order = key & 0xffff;
        const x = corner.x + (order % side);
        const z = corner.y + std.intdiv(order, side);
        const pooled = pooledIn(list, n, x, z);
        word = waterAt(derived.$[pooled], pooled, poolIn(list, n, x, z), (z & (SIDE - 1)) * SIDE + (x & (SIDE - 1)), least + d.vec2i(d.i32(x), d.i32(z)));
      }
      map.$[WATERS + at] = waterWord(word & 3, std.select(surfaceOf(word), std.min(surfaceOf(word), LEVEL), seaOf(word)));
      layWets(at, list, n, corner, side);
      const column = laidColumns.$[lid];
      if (column !== KEEPS) {
        map.$[at] = column;
        std.atomicOr(relooks.$[at >>> 5], d.u32(1) << (at & 31));
      }
    }),
  });

  const jobWords = new Int32Array(LAYS * JOB_WORDS);
  const listWords = new Uint32Array(LISTED);
  const poolWords = new Uint32Array(LISTED);
  /** The places laid this frame, the slots their lists take, and the columns their wide lays sweep. */
  const laid: Lay[] = [];
  let listing = 0;
  let swept = 0;
  let count = 0;
  let total = 0;

  return {
    laying,
    listed,
    asked,
    relooks,
    pooledIn,

    /** Starts a frame's lays. */
    begin() {
      laid.length = 0;
      listing = 0;
      swept = 0;
      count = 0;
    },

    /**
     * Adds a job laying `place`, with each of its tiles' derived slot from `slotOf`, `SHUT` for
     * none, and its water's slot from `waterOf`; false when the frame has no room left for it or
     * a tile no slot.
     */
    enter(place: Lay, slotOf: (key: number) => number, waterOf: (key: number) => number) {
      const n = Math.max(1, (1 << place.level) / SIDE);
      const sweeps = n > 1 && !place.water ? 1 << (2 * place.level) : 0;
      if (laid.length === LAYS || listing + n * n > LISTED || (sweeps > 0 && swept > 0 && swept + sweeps > SWEPT)) return false;
      const [bx, bz] = [place.x / SIDE, place.z / SIDE];
      for (let tz = 0; tz < n; tz++) {
        for (let tx = 0; tx < n; tx++) {
          const key = tileKey(bx + tx, bz + tz);
          const slot = slotOf(key);
          if (slot === -1) return false;
          listWords[listing + tz * n + tx] = slot;
          poolWords[listing + tz * n + tx] = waterOf(key);
        }
      }
      const at = laid.length * JOB_WORDS;
      jobWords[at + JOB.least] = place.x;
      jobWords[at + JOB.least + 1] = place.z;
      jobWords[at + JOB.level] = place.level | (place.water ? WATER_ONLY : 0);
      jobWords[at + JOB.list] = listing;
      laid.push(place);
      listing += n * n;
      swept += sweeps;
      return true;
    },

    /** Drops the frame's jobs; their places wait for the next frame. */
    drop() {
      laid.length = 0;
    },

    /** Uploads the frame's jobs and their lists. */
    write() {
      count = laid.length;
      total += count;
      if (!count) return;
      root.device.queue.writeBuffer(root.unwrap(jobs), 0, jobWords, 0, count * JOB_WORDS);
      lists.write(listWords.subarray(0, listing), { endOffset: listing * 4 });
      poolLists.write(poolWords.subarray(0, listing), { endOffset: listing * 4 });
    },

    /** The places laid this frame. */
    laid: laid as readonly Lay[],
    /** The jobs this frame, and in all. */
    get count() {
      return count;
    },
    get total() {
      return total;
    },

    record(pass: TgpuComputePass) {
      if (count) lay.with(pass).dispatchWorkgroups(count);
    },

    pipelines: [lay],

    destroy() {
      for (const made of [jobs, lists, poolLists, relooks.buffer]) made.destroy();
    },
  };
}

export type Laying = ReturnType<typeof create>;
