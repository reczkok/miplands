import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { SIDE, SIDE_SHIFT } from '../../world/bricks.ts';
import { CEILING, Kind, KIND_SHIFT } from '../../world/cells.ts';
import { groundColorOf, heightOf, kindOf, lookOf, packLook, packLookColor } from '../../world/land.ts';
import { bottomOf, runOf, topKindOf, topOf, underKindOf } from '../../world/runs.ts';
import { groundKind, HANDLES, SPAN } from '../terrain.ts';
import { type Pool } from './derive.ts';
import { type Laying } from './lay.ts';
import { COLUMNS, type Context, EDITED, LayJob, mapIndex, onMap, REDUCED, SHUT, WATER_ONLY } from './schema.ts';

/**
 * The kernels that lay the derived columns' run lists over the levels' maps for the lay jobs, then
 * the looks of the cells they laid, then clear the marks the lays left.
 */
export function create(root: TgpuRoot, { where, map, looks, store }: Context, { derived, LISTS, generated }: Pool, { laying, listed, relooks, pooledIn }: Laying) {
  /**
   * The `j`th column a lay job's cell `side` columns wide sweeps, in its square `n` tiles a side:
   * tile by tile where the cell covers more than one.
   */
  const sweptAt = (j: number, side: number, n: number) => {
    'use gpu';
    if (n === 1) return d.vec2u(j % side, std.intdiv(j, side));
    const tile = j >>> (2 * SIDE_SHIFT);
    return d.vec2u((tile % n) * SIDE + (j & (SIDE - 1)), std.intdiv(tile, n) * SIDE + ((j >>> SIDE_SHIFT) & (SIDE - 1)));
  };
  /**
   * How many columns the `j`th a lay job sweeps stands for: in a cell over many tiles, the first
   * column of a tile with none derived stands for its every column, all the generated one, and its
   * others for none.
   */
  const sweptWeight = (list: number, n: number, j: number) => {
    'use gpu';
    if (n === 1 || listed.$[list + (j >>> (2 * SIDE_SHIFT))] !== SHUT) return d.u32(1);
    return std.select(d.u32(0), d.u32(COLUMNS), (j & (COLUMNS - 1)) === 0);
  };
  /**
   * The runs of the column `x, z` columns into a lay job's square: its list's block, or 0 and its
   * word, which then is its ground alone. A column of a tile with no derived columns is the column
   * `prior`, and so is any unedited column of a `coarse` cell, one wider than a tile, so it lays
   * alike whichever of its tiles were derived.
   */
  const sourceIn = (list: number, n: number, x: number, z: number, prior: number, coarse: boolean) => {
    'use gpu';
    const at = pooledIn(list, n, x, z);
    if (at === SHUT) return d.vec2u(0, prior);
    const word = derived.$[at];
    if (coarse && (word & EDITED) === 0) return d.vec2u(0, prior);
    return d.vec2u(derived.$[LISTS + at], word);
  };
  /** Whether a column, as `sourceIn` gives it, is solid at `y`, and the next height over `y` where that changes, or `CEILING`. */
  const probe = (source: d.v2u, y: number) => {
    'use gpu';
    if (source.x === 0) {
      const top = heightOf(source.y);
      return d.vec2i(std.select(0, 1, y < top), std.select(CEILING, top, y < top));
    }
    const count = store.runs.$[source.x] & 0xffff;
    for (let i = d.u32(0); i < count; i++) {
      const run = store.runs.$[source.x + 1 + i];
      if (y < bottomOf(run)) return d.vec2i(0, bottomOf(run));
      if (y < topOf(run)) return d.vec2i(1, topOf(run));
    }
    return d.vec2i(0, CEILING);
  };
  /** Of a column's runs that reach into the band from `band.x` up to `band.y`, the lowest's bottom and underside's kind and the highest's top and kind; x is -1 where none does. */
  const reaching = (source: d.v2u, band: d.v2i) => {
    'use gpu';
    if (source.x === 0) {
      const top = heightOf(source.y);
      if (top <= band.x) return d.vec4i(-1, 0, 0, 0);
      return d.vec4i(0, d.i32(groundKind(kindOf(source.y), top - 1)), top, d.i32(kindOf(source.y)));
    }
    let found = d.vec4i(-1, 0, 0, 0);
    const count = store.runs.$[source.x] & 0xffff;
    for (let i = d.u32(0); i < count; i++) {
      const run = store.runs.$[source.x + 1 + i];
      if (bottomOf(run) >= band.y) break;
      if (topOf(run) <= band.x) continue;
      if (found.x < 0) found = d.vec4i(bottomOf(run), d.i32(underKindOf(run)), 0, 0);
      found.z = topOf(run);
      found.w = d.i32(topKindOf(run));
    }
    return found;
  };

  /** A map cell's neighbour by x then z, as `lookOf` takes them. */
  const besideCell = (cell: d.v2i, n: number) => {
    'use gpu';
    return cell + d.vec2i(std.select(d.i32(0), 2 * (n & 1) - 1, n < 2), std.select(2 * (n & 1) - 1, d.i32(0), n < 2));
  };
  /** The heights of a map cell's four neighbours, as `lookOf` takes them. */
  const heightsAround = (level: number, cell: d.v2i) => {
    'use gpu';
    const around = d.vec4i();
    for (let n = 0; n < 4; n++) {
      const near = std.clamp(besideCell(cell, n), d.vec2i(), d.vec2i(SPAN - 1));
      around[n] = heightOf(map.$[mapIndex(level, near)]);
    }
    return around;
  };
  /**
   * Writes the look of a map cell laid with runs or by an edit, as shaping would from its
   * neighbours' heights: its colour from its kind, and the canopy it had, or none where `felled`,
   * as an edit's word holds no trees.
   */
  const lookCell = (level: number, cell: d.v2i, felled: boolean) => {
    'use gpu';
    const at = mapIndex(level, cell);
    const word = map.$[at];
    const spacing = d.i32(1) << level;
    const kind = kindOf(word);
    const xz = d.vec2f(where.$.levels[level].xy + cell * spacing) + d.f32(spacing) * 0.5;
    // A snowfield's look keeps the rock under it, as shaping leaves it
    const bare = groundColorOf(std.select(kind, d.u32(Kind.stone), kind === Kind.snow), d.f32(0), d.f32(0), d.f32(heightOf(word)), xz, d.f32(spacing));
    const first = packLookColor(bare, std.select(std.unpack4x8unorm(looks.$[at].x).w, d.f32(0), felled));
    looks.$[at] = packLook(lookOf(first, kind, heightOf(word), heightsAround(level, cell), d.f32(spacing)));
  };
  /** Turns a map cell's look to its neighbours' heights, keeping its colour and canopy. */
  const tiltCell = (level: number, cell: d.v2i) => {
    'use gpu';
    const at = mapIndex(level, cell);
    const word = map.$[at];
    looks.$[at].y = packLook(lookOf(looks.$[at].x, kindOf(word), heightOf(word), heightsAround(level, cell), d.f32(d.i32(1) << level))).y;
  };
  const relooked = (at: number) => {
    'use gpu';
    return ((std.atomicLoad(relooks.$[at >>> 5]) >>> (at & 31)) & 1) !== 0;
  };

  /** Of each cell a lay job reduces: how many of its columns are solid where its sweep stands, and the next height any of them changes at. */
  const covered = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  const changes = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  /** The height its sweep stands at, or -1 once it is done, and whether any of its columns has a list. */
  const standing = tgpu.workgroupVar(d.arrayOf(d.i32, REDUCED));
  const holding = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  /** How many of its columns a cell wider than a tile takes as generated. */
  const generatedCount = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED));
  /**
   * The band it measures this step, from x up to y between the open stretches from z and from w, or
   * x of -1; the sums of its columns' tops and bottoms there and their count; and the votes of their
   * kinds, its top's in the first 16 words and its underside's in the next, two kinds a word.
   */
  const measured = tgpu.workgroupVar(d.arrayOf(d.vec4i, REDUCED));
  const sums = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED * 3));
  const votes = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), REDUCED * 32));
  /** Whether any cell's sweep goes on, whether any list found no block, and the generated column under a cell wider than a tile. */
  const going = tgpu.workgroupVar(d.atomic(d.u32));
  const short = tgpu.workgroupVar(d.atomic(d.u32));
  const generatedWord = tgpu.workgroupVar(d.u32);

  /** The kind most of a cell's votes from word `first` on went to, the lowest of a tie. */
  const mostVoted = (first: number) => {
    'use gpu';
    let kind = d.u32(Kind.stone);
    let most = d.u32(0);
    for (let k = d.u32(0); k < 32; k++) {
      const votesFor = (std.atomicLoad(votes.$[first + (k >>> 1)]) >>> ((k & 1) * 16)) & 0xffff;
      if (votesFor > most) {
        most = votesFor;
        kind = k;
      }
    }
    return kind;
  };

  /**
   * Lays the derived columns' runs over a level's map, a workgroup to a lay job as `lay` takes it:
   * level 0 copies the list of each column with a gap in it. A wider cell with such a column sweeps up
   * the union of its columns' runs' ends, a generated column standing for those of a tile with none,
   * and keeps a band solid where at least half its columns are. Each band kept stands from the mean
   * bottom to the mean top of the runs reaching into it, the bottom held over the band below and the
   * top over its bottom, with the kinds most of them have. The cell's map word takes the highest
   * band's top and kind. A cell whose columns are each one stretch from the bottom keeps what `lay`
   * gave it, and a job whose lists do not all find room changes nothing.
   */
  const layRuns = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      const job = LayJob(laying.$[wid.x]);
      if ((job.level & WATER_ONLY) !== 0) return;
      const level = job.level;
      const least = d.vec2i(job.least);
      const list = job.list;
      const side = d.u32(1) << level;
      const shift = std.max(d.u32(SIDE_SHIFT), level);
      const square = d.u32(1) << shift;
      const n = square >>> SIDE_SHIFT;
      const across = square >>> level;
      const origin = where.$.levels[level].xy;
      if (level === 0) {
        const x = lid & (SIDE - 1);
        const z = lid >>> SIDE_SHIFT;
        const source = sourceIn(list, d.u32(1), x, z, d.u32(0), false);
        const cell = least + d.vec2i(d.i32(x), d.i32(z)) - origin;
        const inside = onMap(cell);
        const count = std.select(d.u32(0), store.runs.$[source.x] & 0xffff, source.x !== 0);
        let block = d.u32(0);
        if (inside && source.x !== 0) {
          block = store.take(count);
          if (block === 0) std.atomicStore(short.$, 1);
        }
        if (std.workgroupUniformLoad(short.$) !== 0) {
          store.give(block);
          return;
        }
        if (inside) {
          const at = mapIndex(0, cell);
          store.give(store.runs.$[HANDLES + at]);
          store.runs.$[HANDLES + at] = block;
          for (let i = d.u32(1); i <= count; i++) store.runs.$[block + i] = store.runs.$[source.x + i];
        }
        return;
      }
      const cells = across * across;
      const group = std.intdiv(d.u32(COLUMNS), cells);
      const c = std.intdiv(lid, group);
      const m = lid % group;
      const footprint = side * side;
      const corner = d.vec2u(c % across, std.intdiv(c, across)) * side;
      const cell = std.bitShiftRight(least + d.vec2i(corner) - origin, d.vec2u(level));
      const inside = onMap(cell);
      const coarse = level > 4;
      // The generator's pass before the lays gave the job's one cell's column from its least column
      if (lid === 0 && coarse) generatedWord.$ = generated(wid.x * REDUCED).x;
      for (let j = m; j < footprint; j += group) {
        const weight = sweptWeight(list, n, j);
        if (weight === 0) continue;
        const column = corner + sweptAt(j, side, n);
        const at = pooledIn(list, n, column.x, column.y);
        if (at !== SHUT && derived.$[LISTS + at] !== 0) std.atomicOr(holding.$[c], 1);
        if (coarse && (at === SHUT || (derived.$[at] & EDITED) === 0)) std.atomicAdd(generatedCount.$[c], weight);
      }
      std.workgroupBarrier();
      const prior = generatedWord.$;
      // Where most of a cell's columns are the generated one, it alone is solid where the cell is, so
      // the sweep stops only where it changes; the bands kept still measure every column
      const generatedMost = 2 * std.atomicLoad(generatedCount.$[c]) > footprint;
      const lists = inside && std.atomicLoad(holding.$[c]) !== 0;
      let block = d.u32(0);
      let found = d.u32(0);
      let top = d.i32(0);
      let kind = d.u32(Kind.stone);
      // Swept twice: to count the bands kept, then, given a block, to write them. A band is measured
      // once the next one starts, so its runs' tops are held under where the next one begins.
      for (let pass = 0; pass < 2; pass++) {
        const emitting = pass === 1;
        // A leader's: where the band it is in began, the last band ended and the one under that ended, and the top kept under it
        let from = d.i32(-1);
        let ended = d.vec2i(-1);
        let under = d.i32(0);
        let below = d.i32(-1);
        found = 0;
        if (m === 0) standing.$[c] = std.select(-1, 0, lists);
        for (;;) {
          if (m === 0) {
            std.atomicStore(covered.$[c], 0);
            std.atomicStore(changes.$[c], CEILING);
            measured.$[c] = d.vec4i(-1);
            if (emitting) {
              for (let k = d.u32(0); k < 3; k++) std.atomicStore(sums.$[c * 3 + k], 0);
              for (let k = d.u32(0); k < 32; k++) std.atomicStore(votes.$[c * 32 + k], 0);
            }
          }
          std.workgroupBarrier();
          if (lid === 0) std.atomicStore(going.$, 0);
          const at = standing.$[c];
          if (at >= 0) {
            for (let j = m; j < footprint; j += group) {
              const weight = sweptWeight(list, n, j);
              if (weight === 0) continue;
              const column = corner + sweptAt(j, side, n);
              const source = sourceIn(list, n, column.x, column.y, prior, coarse);
              if (generatedMost && (source.x !== 0 || source.y !== prior)) continue;
              const probed = probe(source, at);
              if (probed.x !== 0) std.atomicAdd(covered.$[c], weight);
              std.atomicMin(changes.$[c], d.u32(probed.y));
            }
          }
          std.workgroupBarrier();
          if (m === 0 && at >= 0) {
            const solid = at < CEILING && 2 * std.atomicLoad(covered.$[c]) >= footprint;
            if (solid && from < 0) {
              if (ended.x >= 0) {
                measured.$[c] = d.vec4i(ended, under, at);
                under = ended.y;
                ended = d.vec2i(-1);
              }
              from = at;
            }
            if (!solid && from >= 0) {
              ended = d.vec2i(from, at);
              from = -1;
            }
            if (at >= CEILING && ended.x >= 0) measured.$[c] = d.vec4i(ended, under, CEILING);
            standing.$[c] = std.select(d.i32(std.atomicLoad(changes.$[c])), -1, at >= CEILING);
            std.atomicStore(going.$, 1);
          }
          std.workgroupBarrier();
          const band = measured.$[c];
          if (emitting && band.x >= 0) {
            for (let j = m; j < footprint; j += group) {
              const weight = sweptWeight(list, n, j);
              if (weight === 0) continue;
              const column = corner + sweptAt(j, side, n);
              const reached = reaching(sourceIn(list, n, column.x, column.y, prior, coarse), band.xy);
              if (reached.x < 0) continue;
              std.atomicAdd(sums.$[c * 3], weight * d.u32(std.clamp(reached.z, band.x + 1, band.w)));
              std.atomicAdd(sums.$[c * 3 + 1], weight * d.u32(std.clamp(reached.x, band.z, band.y - 1)));
              std.atomicAdd(sums.$[c * 3 + 2], weight);
              std.atomicAdd(votes.$[c * 32 + (d.u32(reached.w) >>> 1)], weight << ((d.u32(reached.w) & 1) * 16));
              std.atomicAdd(votes.$[c * 32 + 16 + (d.u32(reached.y) >>> 1)], weight << ((d.u32(reached.y) & 1) * 16));
            }
          }
          std.workgroupBarrier();
          if (m === 0 && band.x >= 0) {
            if (emitting) {
              const count = std.max(std.atomicLoad(sums.$[c * 3 + 2]), 1);
              let bottom = d.i32(0);
              if (band.x > 0) bottom = std.max(d.i32(std.intdiv(2 * std.atomicLoad(sums.$[c * 3 + 1]) + count, 2 * count)), below + 1);
              top = std.max(d.i32(std.intdiv(2 * std.atomicLoad(sums.$[c * 3]) + count, 2 * count)), bottom + 1);
              kind = mostVoted(c * 32);
              store.runs.$[block + 1 + found] = runOf(bottom, top, kind, mostVoted(c * 32 + 16));
              below = top;
            }
            found++;
          }
          if (std.workgroupUniformLoad(going.$) === 0) break;
        }
        if (!emitting) {
          if (m === 0 && lists) {
            block = store.take(found);
            if (block === 0) std.atomicStore(short.$, 1);
          }
          if (std.workgroupUniformLoad(short.$) !== 0) {
            if (m === 0) store.give(block);
            return;
          }
        }
      }
      if (m !== 0 || !inside) return;
      const at = mapIndex(level, cell);
      store.give(store.runs.$[HANDLES + at]);
      store.runs.$[HANDLES + at] = block;
      if (block !== 0) map.$[at] = (kind << KIND_SHIFT) | d.u32(top);
    }),
  });

  /** Writes the looks of the cells `layRuns` laid runs over, once every cell of its jobs holds its word. */
  const lookRuns = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      const job = LayJob(laying.$[wid.x]);
      if ((job.level & WATER_ONLY) !== 0) return;
      const level = job.level;
      const across = (d.u32(1) << std.max(d.u32(SIDE_SHIFT), level)) >>> level;
      if (lid >= across * across) return;
      const corner = d.vec2u(lid % across, std.intdiv(lid, across)) * (d.u32(1) << level);
      const cell = std.bitShiftRight(job.least + d.vec2i(corner) - where.$.levels[level].xy, d.vec2u(level));
      if (!onMap(cell)) return;
      const at = mapIndex(level, cell);
      const edited = relooked(at);
      if (store.runs.$[HANDLES + at] !== 0 || edited) lookCell(level, cell, edited);
      if (!edited) return;
      // The neighbours' slopes turn to the edited height, the cells no edit laid alone
      for (let n = 0; n < 4; n++) {
        const near = besideCell(cell, n);
        if (!onMap(near)) continue;
        const there = mapIndex(level, near);
        if (store.runs.$[HANDLES + there] === 0 && !relooked(there)) tiltCell(level, near);
      }
    }),
  });

  /** Clears the marks `lay` left over its jobs' cells, once `lookRuns` read them. */
  const unmark = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      const job = LayJob(laying.$[wid.x]);
      if ((job.level & WATER_ONLY) !== 0) return;
      const level = job.level;
      const across = (d.u32(1) << std.max(d.u32(SIDE_SHIFT), level)) >>> level;
      if (lid >= across * across) return;
      const corner = d.vec2u(lid % across, std.intdiv(lid, across)) * (d.u32(1) << level);
      const cell = std.bitShiftRight(job.least + d.vec2i(corner) - where.$.levels[level].xy, d.vec2u(level));
      if (!onMap(cell)) return;
      const at = mapIndex(level, cell);
      std.atomicAnd(relooks.$[at >>> 5], ~(d.u32(1) << (at & 31)));
    }),
  });

  return {
    /** Lays `count` jobs' runs, then their looks, then clears their marks. */
    record(pass: TgpuComputePass, count: number) {
      if (!count) return;
      layRuns.with(pass).dispatchWorkgroups(count);
      lookRuns.with(pass).dispatchWorkgroups(count);
      unmark.with(pass).dispatchWorkgroups(count);
    },

    pipelines: [layRuns, lookRuns, unmark],
  };
}
