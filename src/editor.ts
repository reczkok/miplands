import { readback } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { type Blocks } from './blocks.ts';
import { applied, type Brick, IDENTITY, LEAVE, placeOf, SIDE, type Tile, tileKey } from './bricks.ts';
import { CEILING, HEIGHT_MASK, Kind, KIND_SHIFT, SEA, STOREYS, VOLUME, woody } from './cells.ts';
import { WET } from './fluid.ts';
import { columnAt, GROVE, heightOf, kindOf, LEVEL, leafy, stillOf, trunkOf, stillWord, Water, waterWord, seaOf, surfaceOf, wetOf } from './land.ts';
import { groundKind, grownFrom, grovesNear, LEVELS, MARGIN, POOLS, RESERVED, RESTS, shapedColumn, SPAN, type Editing, type Editor } from './terrain.ts';

/** Words of voxels the cells set in a frame can patch at once. */
const EDITS = 1 << 17;
/** Words of four voxels along the volume's x. */
const ROW = VOLUME / 4;
/** Words of the GPU's cache of bricks and openings: 16 MiB, four times the most the volume's bricks take. */
const CACHE = 1 << 22;
/** The volume's bricks along x and z, and up. */
const ACROSS = VOLUME / SIDE;
const UP = STOREYS / SIDE;
/** A tile's bricks up to the columns' ceiling. */
const STACK = Math.ceil(CEILING / SIDE);
/** Words of a tile's opening in the cache: two heights a word. */
const OPENING = (SIDE * SIDE) / 2;
/** A column of bricks not opened, and a tile with no derived columns. */
const SHUT = 0xffffffff;
/** Words of a brick's cells a bit each. */
const PLANE = (SIDE * SIDE * SIDE) / 32;
/** Words of a brick of `width` bits a cell in the cache: its cells, then room for a palette that width can index, two rules a word. */
const wordsOf = (width: number) => PLANE * width + (width === 16 ? 0 : 1 << (width - 1));

/** A tile's columns in the pool. */
const COLUMNS = SIDE * SIDE;
/** Tiles of derived columns the GPU keeps: 4 MiB. */
const POOL = 4096;
/** Tiles derived in a frame at most, and the words of each one's job: its place, slot, opening and top, then its bricks. */
const DERIVES = 256;
const DERIVE_WORDS = 8 + STACK * 2;
/** Places laid over the maps in a frame at most, and the slots of the tiles they read. */
const LAYS = 1 << 13;
const LISTED = 1 << 16;
/** Awake tiles bedded in a frame at most. */
const BEDS = 128;
/** The tiles past a tile's four sides, in the order its rims keep them. */
const STEPS: [number, number][] = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
];
/**
 * A derived column's bit set where the edits changed it, where the generated top lies in it, and
 * where the depth of a pond the generator lays over that top does.
 */
const EDITED = 0x80000000;
const BASE_SHIFT = 16;
const POND_SHIFT = 27;
/** Water this near the sea's surface is the sea's. */
const SEA_NEAR = 0.05;
/** Columns of the land around a tile that shaping reads. */
const AROUND = SIDE + 2;

/** Bytes of a word of voxels to keep, and the kinds to put in the others. */
const Edit = d.struct({ word: d.u32, keep: d.u32, kinds: d.u32 });
/**
 * The volume's bricks, x fastest, then z, then up: the rule of a brick of one rule with a width of
 * 0, else its first word in the cache and its width; and each column of bricks' opening's first
 * word in the cache, or `SHUT`.
 */
const Table = d.struct({ bricks: d.arrayOf(d.vec2u, ACROSS * ACROSS * UP), opens: d.arrayOf(d.u32, ACROSS * ACROSS) });
const Jobs = d.struct({ derives: d.u32, lays: d.u32, beds: d.u32 });

/** Where a brick or a tile's opening lies in the cache, as which version, in which of its lives. */
interface Held {
  at: number;
  words: number;
  version: number;
  life: number;
}

/** A place to lay over a level's map: a tile, or a cell wider than a tile, by its least column. */
interface Lay {
  level: number;
  x: number;
  z: number;
}

/** A tile's slot in the pool, and which of its edits its columns there were derived from. */
interface Pooled {
  slot: number;
  edits: number;
}

/**
 * Creates the terrain's editor for `terrain.create`: it lays the bricks' rules over the volume each
 * time it fills, puts the cells set since into it, derives the columns of the tiles the edits
 * touched and lays them over the levels' maps, and mirrors the volume as filled into the blocks,
 * which lay the rules over it themselves.
 *
 * The GPU keeps the bricks the volume and the tiles being derived need in a cache, from which a
 * table for the volume and each derive job read. A brick changed on the CPU is copied again the
 * next time it is needed, its old place freed for one of its size. When a frame's bricks no longer
 * fit, the cache starts a new life: every place is free, and only the bricks the frame needs are
 * copied in again. `size`, the cache's words, must hold the bricks of any one place of the volume.
 *
 * A touched tile's columns are derived once a change, into a slot of a pool: the land's column
 * generated and shaped as the volume takes it, the tile's opening and its bricks' rules over it,
 * and the top of the highest cell left that is not a tree the land grew. A tile dropped from the
 * pool is derived again when a map needs it. The maps take the derived columns after their own
 * fill, where they change and where a level fills them again.
 */
export function create(
  root: TgpuRoot,
  blocks: Blocks,
  editing: Editing,
  size = CACHE,
  pooled = POOL,
): Editor & { readonly cached: Readonly<Record<'lives' | 'copied' | 'words' | 'used' | 'derived' | 'laid' | 'pooled', number>> } {
  const { where, cells, map, water, pools, volume, blastedAt, beds, rims, seas: seaTiles } = editing;
  const edits = root.createBuffer(d.arrayOf(Edit, EDITS)).$usage('storage');
  const cache = root.createBuffer(d.arrayOf(d.u32, size)).$usage('storage');
  const tables = root.createBuffer(Table).$usage('storage');
  const pool = root.createBuffer(d.arrayOf(d.u32, pooled * COLUMNS)).$usage('storage');
  const deriveJobs = root.createBuffer(d.arrayOf(d.u32, DERIVES * DERIVE_WORDS)).$usage('storage');
  const layJobs = root.createBuffer(d.arrayOf(d.vec4i, LAYS)).$usage('storage');
  const lists = root.createBuffer(d.arrayOf(d.u32, LISTED)).$usage('storage');
  /** Beside each tile's slot in `lists`, the slot of the water it holds, or `SHUT` where it holds the generator's. */
  const poolLists = root.createBuffer(d.arrayOf(d.u32, LISTED)).$usage('storage');
  /** Each bed job's tile, awake index and whether it takes the generator's water, then its derived slot and its water's slot. */
  const bedJobs = root.createBuffer(d.arrayOf(d.vec4i, BEDS * 3)).$usage('storage');
  const bedding = bedJobs.as('readonly');
  const jobs = root.createUniform(Jobs);
  const edit = edits.as('readonly');
  const cached = cache.as('readonly');
  const table = tables.as('readonly');
  const derived = pool.as('mutable');
  const deriving = deriveJobs.as('readonly');
  const laying = layJobs.as('readonly');
  const listed = lists.as('readonly');
  const poolListed = poolLists.as('readonly');

  /** The rule a brick holds for a cell, by its place in the brick, from its entry in a table. */
  const ruleIn = (brick: d.v2u, local: d.v3u) => {
    'use gpu';
    let rule = brick.x;
    if (brick.y !== 0) {
      const bit = (local.x + SIDE * (local.z + SIDE * local.y)) * brick.y;
      rule = (cached.$[brick.x + (bit >>> 5)] >>> (bit & 31)) & ((d.u32(1) << brick.y) - 1);
      if (brick.y !== 16) {
        const palette = brick.x + brick.y * PLANE;
        rule = (cached.$[palette + (rule >>> 1)] >>> ((rule & 1) * 16)) & 0xffff;
      }
    }
    return rule;
  };
  /** The height from which a tile's column is open, by its place in the tile, from the opening's first word in the cache. */
  const openFrom = (opening: number, at: number) => {
    'use gpu';
    return (cached.$[opening + (at >>> 1)] >>> ((at & 1) * 16)) & 0xffff;
  };

  const applyEdits = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= where.$.edits) return;
      const change = edit.$[id.x];
      cells.$.voxels[change.word] = (cells.$.voxels[change.word] & change.keep) | change.kinds;
    }),
  });

  /**
   * Lays the bricks' rules over the volume as filled: a thread to each word of four cells, which
   * opens a column to the sky from its opening's height and then takes its cell's rule.
   */
  const applyBricks = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [4, 8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= ROW || id.y >= VOLUME || id.z >= STOREYS) return;
      const column = (id.x >>> 2) + ACROSS * (id.y >>> 4);
      const brick = table.$.bricks[column + ACROSS * ACROSS * (id.z >>> 4)];
      const opening = table.$.opens[column];
      if (brick.y === 0 && brick.x === IDENTITY && opening === SHUT) return;
      const word = id.x + ROW * (id.y + VOLUME * id.z);
      const y = d.u32(where.$.floor + d.i32(id.z));
      let packed = cells.$.voxels[word];
      for (let c = d.u32(0); c < 4; c++) {
        const local = d.vec3u((id.x & 3) * 4 + c, id.z & (SIDE - 1), id.y & (SIDE - 1));
        let kind = (packed >>> (c * 8)) & 0xff;
        if (opening !== SHUT && y >= openFrom(opening, local.x + SIDE * local.z)) kind = Kind.air;
        kind = applied(ruleIn(brick, local), kind);
        packed = (packed & ~(d.u32(0xff) << (c * 8))) | (kind << (c * 8));
      }
      cells.$.voxels[word] = packed;
    }),
  });

  /** The land's column at a cell as generated, before shaping, and the top of its still water. */
  const generated = (cell: d.v2i) => {
    'use gpu';
    const made = columnAt(cell, 1, blastedAt(d.vec2f(cell) + 0.5));
    return d.vec2u(made.column, made.still);
  };
  /** A column at a cell as level 0's map shapes it, from its generated column and its neighbours' by x then z. */
  const shapedFrom = (column: number, beside: d.v4u, cell: d.v2i) => {
    'use gpu';
    const around = d.vec4i(heightOf(beside.x), heightOf(beside.y), heightOf(beside.z), heightOf(beside.w));
    let drop = d.i32(0);
    for (let n = 0; n < 4; n++) if (!leafy(kindOf(beside[n]))) drop = std.max(drop, std.abs(around[n] - heightOf(column)));
    return shapedColumn(column, around, drop, d.vec2f(cell) + 0.5, 1);
  };

  const region = tgpu.workgroupVar(d.arrayOf(d.u32, AROUND * AROUND));
  const stills = tgpu.workgroupVar(d.arrayOf(d.u32, COLUMNS));
  const trunks = tgpu.workgroupVar(d.arrayOf(d.vec2i, 16));
  const unders = tgpu.workgroupVar(d.arrayOf(d.u32, 16));

  /**
   * Derives a tile's columns into its slot of the pool, a workgroup to a tile and a thread to a
   * column: the land generated and shaped around the tile and the trees of the sixteen groves that
   * reach it, then each column walked down from its highest brick or its ground, through its
   * opening and its bricks' rules, to the first cell that is solid and not a tree the land grew.
   * A column keeps its height and kind there, its ground as generated, and whether they differ.
   */
  const derive = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      if (wid.x >= jobs.$.derives) return;
      const job = wid.x * DERIVE_WORDS;
      const corner = d.vec2i(d.i32(deriving.$[job]), d.i32(deriving.$[job + 1])) * SIDE;
      for (let i = lid; i < AROUND * AROUND; i += COLUMNS) {
        const at = d.vec2i(d.i32(i % AROUND) - 1, d.i32(std.intdiv(i, AROUND)) - 1);
        const made = generated(corner + at);
        region.$[i] = made.x;
        if (std.all(std.ge(at, d.vec2i())) && std.all(std.lt(at, d.vec2i(SIDE)))) stills.$[d.u32(at.y * SIDE + at.x)] = made.y;
      }
      const groves = std.bitShiftRight(corner, d.vec2u(3)) - 1;
      if (lid < 16) {
        const trunk = trunkOf((groves + d.vec2i(d.i32(lid & 3), d.i32(lid >>> 2))) * GROVE);
        trunks.$[lid] = d.vec2i(trunk);
        const beside = d.vec4u(generated(trunk - d.vec2i(1, 0)).x, generated(trunk + d.vec2i(1, 0)).x, generated(trunk - d.vec2i(0, 1)).x, generated(trunk + d.vec2i(0, 1)).x);
        unders.$[lid] = shapedFrom(generated(trunk).x, beside, trunk);
      }
      std.workgroupBarrier();
      const local = d.vec2u(lid & (SIDE - 1), lid >>> 4);
      const cell = corner + d.vec2i(local);
      const at = (local.y + 1) * AROUND + local.x + 1;
      const column = shapedFrom(region.$[at], d.vec4u(region.$[at - 1], region.$[at + 1], region.$[at - AROUND], region.$[at + AROUND]), cell);
      const ground = heightOf(column);
      const surface = kindOf(column);
      const still = stills.$[lid];
      const pond = std.select(d.u32(0), still - d.u32(ground), still > d.u32(ground) && still !== SEA);
      const near = grovesNear(corner + d.vec2i(d.i32(local.x & 12), d.i32(local.y)));
      const opening = deriving.$[job + 3];
      let open = d.i32(CEILING);
      if (opening !== SHUT) open = d.i32(openFrom(opening, local.x + SIDE * local.y));
      let top = d.i32(0);
      let kind = d.u32(Kind.stone);
      for (let y = std.max(ground, d.i32(deriving.$[job + 4])) - 1; y >= 0; y--) {
        const entry = job + 8 + d.u32(y >> 4) * 2;
        const brick = d.vec2u(deriving.$[entry], deriving.$[entry + 1]);
        // Over the ground a brick of no rule leaves air
        if (y >= ground && brick.y === 0 && brick.x === IDENTITY) {
          y = std.max(y - (y & (SIDE - 1)), ground);
          continue;
        }
        const rule = ruleIn(brick, d.vec3u(local.x, d.u32(y) & (SIDE - 1), local.y));
        let was = d.u32(Kind.air);
        if (y < ground) was = groundKind(surface, ground - 1 - y);
        else if (((rule ^ (rule >>> 5)) & LEAVE) !== 0) {
          // The trees matter only to a rule that tells them from air
          for (let n = 0; n < 4; n++) {
            const grove = near.xy + d.vec2i(n & 1, n >> 1) * near.zw - groves;
            was = grownFrom(was, cell, y, trunks.$[grove.y * 4 + grove.x], unders.$[grove.y * 4 + grove.x]);
          }
        }
        if (y >= open) was = Kind.air;
        const made = applied(rule, was);
        if (made !== Kind.air && !(woody(made) && ((rule >>> 5) & LEAVE) === LEAVE)) {
          top = y + 1;
          kind = made;
          break;
        }
      }
      const changed = top !== ground || kind !== surface;
      derived.$[deriving.$[job + 2] * COLUMNS + lid] =
        std.select(d.u32(0), d.u32(EDITED), changed) | (pond << POND_SHIFT) | (d.u32(ground) << BASE_SHIFT) | (kind << KIND_SHIFT) | d.u32(top);
    }),
  });

  /** The derived column `x, z` columns into a lay job's square, from its list of slots `n` tiles a side, or 0 where none is. */
  const derivedIn = (list: number, n: number, x: number, z: number) => {
    'use gpu';
    const slot = listed.$[list + (z >>> 4) * n + (x >>> 4)];
    if (slot === SHUT) return d.u32(0);
    return derived.$[slot * COLUMNS + (z & (SIDE - 1)) * SIDE + (x & (SIDE - 1))];
  };

  /** The top of the still water the generator laid over a derived column, as `columnAt` gives it, or 0. */
  const stillTop = (column: number) => {
    'use gpu';
    const base = (column >>> BASE_SHIFT) & HEIGHT_MASK;
    const pond = (column >>> POND_SHIFT) & 0xf;
    return std.select(std.select(d.u32(0), d.u32(SEA), base < SEA), base + pond, pond > 0);
  };
  /**
   * The water over a derived column, `at` columns into its tile: what its tile holds in slot
   * `pool` of the pools, or where it holds none of its own, the generator's still water at its
   * surface over the column.
   */
  const waterOver = (column: number, pool: number, at: number) => {
    'use gpu';
    if (pool !== SHUT) return pools.$[pool * COLUMNS + at];
    const top = stillTop(column);
    return std.select(d.f32(0), std.max(stillOf(top) - d.f32(column & HEIGHT_MASK), 0), top > 0);
  };
  /** The slot of the water of the tile `x, z` columns into a lay job's square, as `derivedIn` finds its columns'. */
  const poolIn = (list: number, n: number, x: number, z: number) => {
    'use gpu';
    return poolListed.$[list + (z >>> 4) * n + (x >>> 4)];
  };
  /** Whether water over a column at `surface` is the sea's. */
  const seaAt = (surface: number) => {
    'use gpu';
    return std.abs(surface - LEVEL) < SEA_NEAR;
  };

  /** A tile's cells at level 1, the most a lay job reduces. */
  const MOST = (SIDE / 2) * (SIDE / 2);
  const counted = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const summed = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const stood = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const lowered = tgpu.workgroupVar(d.arrayOf(d.atomic(d.i32), MOST));
  const tallest = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const risen = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const nearest = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const targets = tgpu.workgroupVar(d.arrayOf(d.u32, MOST));
  /** How a wider cell takes its edited columns: not at all, whole, sinking to them, or rising to the tallest. */
  const NONE = 0;
  const WHOLE = 1;
  const SINKS = 2;
  const RISES = 3;
  const modes = tgpu.workgroupVar(d.arrayOf(d.u32, MOST));
  /** Of a wider cell's columns in touched tiles, how many there are, hold water, hold the sea, and hold other water, its other water's surfaces and all its water summed in sixteenths. */
  const seen = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const wets = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const seas = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const others = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const pooledSum = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const deep = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));

  /**
   * Lays derived columns over a level's map, a workgroup to a tile, or to a cell wider than a tile: level 0 takes each edited column as it is. A wider cell most of whose columns
   * were edited, as a crater's are, takes their mean height whole; one they lowered by half a cell
   * or more on the whole sinks by that much from the height they stood at; one with columns built
   * up rises to the tallest of them; any other is left as it is. Each carries the kind of the
   * edited column nearest its height, the tallest first, then the first by z and x.
   */
  const lay = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      if (wid.x >= jobs.$.lays) return;
      const job = laying.$[wid.x];
      const level = d.u32(job.x);
      const least = job.yz;
      const list = d.u32(job.w);
      const side = d.u32(1) << level;
      const shift = std.max(d.u32(4), level);
      const square = d.u32(1) << shift;
      const n = square >>> 4;
      const across = square >>> level;
      const origin = where.$.levels[level].xy;
      if (level === 0) {
        const column = derivedIn(list, d.u32(1), lid & (SIDE - 1), lid >>> 4);
        const cell = least + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> 4)) - origin;
        if (column !== 0 && std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(SPAN)))) {
          const at = d.u32(cell.y * SPAN + cell.x);
          if ((column & EDITED) !== 0) map.$[at] = column & 0xffff;
          const amount = waterOver(column, poolListed.$[list], lid);
          const surface = d.f32(column & HEIGHT_MASK) + amount;
          const kind = std.select(d.u32(Water.dry), std.select(d.u32(Water.pool), d.u32(Water.sea), seaAt(surface)), amount > WET);
          water.$[at] = waterWord(kind, d.f32(1), surface);
        }
        return;
      }
      if (lid < across * across) {
        std.atomicStore(counted.$[lid], 0);
        std.atomicStore(summed.$[lid], 0);
        std.atomicStore(stood.$[lid], 0);
        std.atomicStore(lowered.$[lid], 0);
        std.atomicStore(tallest.$[lid], 0);
        std.atomicStore(risen.$[lid], 0);
        std.atomicStore(nearest.$[lid], 0xffffffff);
        std.atomicStore(seen.$[lid], 0);
        std.atomicStore(wets.$[lid], 0);
        std.atomicStore(seas.$[lid], 0);
        std.atomicStore(others.$[lid], 0);
        std.atomicStore(pooledSum.$[lid], 0);
        std.atomicStore(deep.$[lid], 0);
      }
      std.workgroupBarrier();
      for (let i = lid; i < square * square; i += COLUMNS) {
        const x = i & (square - 1);
        const z = i >>> shift;
        const column = derivedIn(list, n, x, z);
        if (column === 0) continue;
        const c = (z >>> level) * across + (x >>> level);
        const amount = waterOver(column, poolIn(list, n, x, z), (z & (SIDE - 1)) * SIDE + (x & (SIDE - 1)));
        std.atomicAdd(seen.$[c], 1);
        if (amount > WET) {
          const surface = d.f32(column & HEIGHT_MASK) + amount;
          std.atomicAdd(wets.$[c], 1);
          std.atomicAdd(deep.$[c], d.u32(amount * 16 + 0.5));
          if (seaAt(surface)) std.atomicAdd(seas.$[c], 1);
          else {
            std.atomicAdd(others.$[c], 1);
            std.atomicAdd(pooledSum.$[c], d.u32(surface * 16 + 0.5));
          }
        }
        if ((column & EDITED) === 0) continue;
        const height = column & HEIGHT_MASK;
        const base = (column >>> BASE_SHIFT) & HEIGHT_MASK;
        const order = (z & (side - 1)) * side + (x & (side - 1));
        std.atomicAdd(counted.$[c], 1);
        std.atomicAdd(summed.$[c], height);
        std.atomicAdd(stood.$[c], base);
        std.atomicAdd(lowered.$[c], d.i32(base) - d.i32(height));
        std.atomicMax(tallest.$[c], (height << 14) | order);
        if (height > base) std.atomicMax(risen.$[c], (height << 14) | order);
      }
      std.workgroupBarrier();
      if (lid < across * across) {
        const count = std.atomicLoad(counted.$[lid]);
        const sum = std.atomicLoad(summed.$[lid]);
        const all = side * side;
        const sunk = std.atomicLoad(lowered.$[lid]);
        let mode = d.u32(NONE);
        let target = d.u32(0);
        if (count > 0 && count * 2 >= all) {
          mode = WHOLE;
          target = std.intdiv(sum, count) + std.select(d.u32(0), d.u32(1), (sum % count) * 2 >= count);
        } else if (count > 0 && sunk * 2 >= d.i32(all)) {
          // Rounded as the mean height they stood at, less how far they sank on the whole
          const was = std.atomicLoad(stood.$[lid]);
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
      if (lid >= across * across) return;
      const corner = d.vec2u(lid % across, std.intdiv(lid, across)) * side;
      const cell = std.bitShiftRight(least + d.vec2i(corner) - origin, d.vec2u(level));
      if (std.any(std.lt(cell, d.vec2i())) || std.any(std.ge(cell, d.vec2i(SPAN)))) return;
      const at = d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x);
      // The cell's water: its columns in untouched tiles hold the generator's, as its level fills it
      const all = side * side;
      const place = least + d.vec2i(corner);
      const prior = stillWord(columnAt(place, d.i32(side), blastedAt(d.vec2f(place) + d.f32(side) * 0.5)).still);
      const left = all - std.atomicLoad(seen.$[lid]);
      const wet = std.atomicLoad(wets.$[lid]) + std.select(d.u32(0), left, wetOf(prior));
      const sea = std.atomicLoad(seas.$[lid]) + std.select(d.u32(0), left, seaOf(prior));
      const besides = std.atomicLoad(others.$[lid]) + std.select(d.u32(0), left, wetOf(prior) && !seaOf(prior));
      const sum = d.f32(std.atomicLoad(pooledSum.$[lid])) / 16 + std.select(d.f32(0), d.f32(left) * surfaceOf(prior), wetOf(prior) && !seaOf(prior));
      // A cell less than half wet is dry, unless its water would stand half a cell deep spread over it
      let kind = d.u32(Water.pool);
      if (wet * 2 < all && d.f32(std.atomicLoad(deep.$[lid])) < d.f32(all) * 8) kind = Water.dry;
      else if (sea * 2 >= wet) kind = Water.sea;
      water.$[at] = waterWord(kind, d.f32(wet) / d.f32(all), std.select(sum / d.f32(std.max(besides, 1)), LEVEL, kind === Water.sea));
      const mode = modes.$[lid];
      if (mode === NONE) return;
      let order = std.atomicLoad(risen.$[lid]) & 0x3fff;
      if (mode !== RISES) {
        const first = std.atomicLoad(nearest.$[lid]) & 0x7fff;
        order = std.select(first - 1, std.atomicLoad(tallest.$[lid]) & 0x3fff, first === 0);
      }
      const chosen = derivedIn(list, n, corner.x + order % side, corner.y + std.intdiv(order, side)) & 0xffff;
      let column = chosen;
      if (mode !== RISES) column = (chosen & ~d.u32(HEIGHT_MASK)) | targets.$[lid];
      const height = heightOf(column);
      const sinks = mode === SINKS && height < heightOf(map.$[at]);
      const rises = mode === RISES && height > heightOf(map.$[at]);
      if (mode === WHOLE || sinks || rises) map.$[at] = column;
    }),
  });

  /** Of a bed job's tile's four sides, those whose tile has a column that is not the generator's sea, a bit each. */
  const landSides = tgpu.workgroupVar(d.atomic(d.u32));
  const SIDES = tgpu.const(d.arrayOf(d.vec2i, 4), STEPS.map(([x, z]) => d.vec2i(x, z)));

  /**
   * Lays a derived tile into the beds of its awake index, a workgroup to a tile: each column's
   * height, the generated land just past the tile's sides and its still water into its rims, and
   * which of the four tiles beside it are wholly the generator's sea. The first time, it writes
   * the water the generator left over the land as it was, a column's amount, which an edit leaves,
   * into all 256 depths of the tile's slot; a job with no awake index does only that.
   */
  const bed = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      if (wid.x >= jobs.$.beds) return;
      const job = bedding.$[wid.x * 3];
      const slots = d.vec2u(bedding.$[wid.x * 3 + 1].xy);
      const column = derived.$[slots.x * COLUMNS + lid];
      const local = d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> 4));
      if (job.w !== 0) {
        // The window's rest: the generator's still surface over the shaped land as it was. While the
        // window holds the tile nothing reads this water, neither the far draw, which leaves cells
        // in the window out, nor the wake rule, which reads the window's own columns there; the
        // window's hand-over as the tile leaves writes over it
        const still = generated(job.xy * SIDE + local).y;
        const rest = std.select(d.f32(0), std.max(stillOf(still) - d.f32((column >>> BASE_SHIFT) & HEIGHT_MASK), 0), still > 0);
        pools.$[slots.y * COLUMNS + lid] = rest;
        pools.$[RESTS + slots.y * COLUMNS + lid] = rest;
      }
      if (job.z < 0) return;
      const index = d.u32(job.z);
      beds.$[index * COLUMNS + lid] = d.f32(column & HEIGHT_MASK);
      for (let side = 0; side < 4; side++) {
        const made = generated((job.xy + SIDES.$[side]) * SIDE + local);
        if (made.y !== SEA || heightOf(made.x) >= SEA) std.atomicOr(landSides.$, d.u32(1) << d.u32(side));
      }
      std.workgroupBarrier();
      if (lid === 0) seaTiles.$[index] = ~std.atomicLoad(landSides.$) & 15;
      if (lid >= 4 * SIDE) return;
      const side = lid >>> 4;
      const k = d.i32(lid & (SIDE - 1));
      let past = d.vec2i(SIDE, k);
      if (side === 1) past = d.vec2i(-1, k);
      if (side === 2) past = d.vec2i(k, SIDE);
      if (side === 3) past = d.vec2i(k, -1);
      const cell = job.xy * SIDE + past;
      const made = generated(cell);
      const beside = d.vec4u(generated(cell - d.vec2i(1, 0)).x, generated(cell + d.vec2i(1, 0)).x, generated(cell - d.vec2i(0, 1)).x, generated(cell + d.vec2i(0, 1)).x);
      let height = d.f32(heightOf(shapedFrom(made.x, beside, cell)));
      // An edited tile past the side is judged by its derived bed, awake or asleep
      const near = bedding.$[wid.x * 3 + 2][side];
      if (near >= 0) {
        const there = ((past.y + SIDE) & (SIDE - 1)) * SIDE + ((past.x + SIDE) & (SIDE - 1));
        height = d.f32(derived.$[d.u32(near) * COLUMNS + d.u32(there)] & HEIGHT_MASK);
      }
      rims.$[index * 4 * SIDE + lid] = d.vec2f(height, std.select(height, std.max(stillOf(made.y), height), made.y > 0));
    }),
  });

  const mirror = readback.create(root, volume, {
    bytes: true,
    staging: 2,
    decode: (bytes) => ({
      corner: new Int32Array(bytes, 0, 3).slice(),
      voxels: new Uint8Array(bytes.slice(16)),
    }),
  });
  const editWords = new Uint32Array(EDITS * 3);
  const tableWords = new Uint32Array(ACROSS * ACROSS * UP * 2 + ACROSS * ACROSS);
  const deriveWords = new Uint32Array(DERIVES * DERIVE_WORDS);
  const layWords = new Int32Array(LAYS * 4);
  const listWords = new Uint32Array(LISTED);
  const poolWords = new Uint32Array(LISTED);
  const staged = new Uint32Array(wordsOf(16));

  /** The cache's life, the words its lives have used, and the places freed in this one by their size. */
  const held = new WeakMap<Brick | Tile, Held>();
  let life = 0;
  let used = 0;
  const free = new Map<number, number[]>();
  const stats = { lives: 1, copied: 0, words: 0, derived: 0, laid: 0 };

  /**
   * The first word of a brick or an opening in the cache, copied in with `write` unless it is there
   * as this version already; -1 when the cache has no room left for it.
   */
  function hold(item: Brick | Tile, words: number, version: number, write: (out: Uint32Array) => void) {
    const was = held.get(item);
    if (was?.life === life) {
      if (was.version === version && was.words === words) return was.at;
      if (!free.has(was.words)) free.set(was.words, []);
      free.get(was.words)!.push(was.at);
    }
    let at = free.get(words)?.pop();
    if (at === undefined) {
      if (used + words > size) return -1;
      at = used;
      used += words;
    }
    write(staged);
    cache.write(staged.subarray(0, words), { startOffset: at * 4 });
    held.set(item, { at, words, version, life });
    stats.copied++;
    stats.words += words;
    return at;
  }

  const writeBrick = (brick: Brick) => (out: Uint32Array) => {
    out.set(brick.words);
    const cells = brick.words.length;
    if (brick.width === 16) return;
    out.fill(0, cells, wordsOf(brick.width));
    brick.palette.forEach((rule, n) => (out[cells + (n >> 1)]! |= rule << ((n & 1) * 16)));
  };
  const writeOpening = (open: Uint16Array) => (out: Uint32Array) => out.set(new Uint32Array(open.buffer, open.byteOffset, OPENING));

  /** Writes a brick's entry in a table at `at`: its rule alone, or its first word in the cache and its width; false if the cache is full. */
  function enter(words: Uint32Array, at: number, brick: Brick | undefined) {
    if (!brick || brick.width === 0) {
      words[at] = brick?.palette[0] ?? IDENTITY;
      words[at + 1] = 0;
      return true;
    }
    const first = hold(brick, wordsOf(brick.width), brick.version, writeBrick(brick));
    words[at] = first;
    words[at + 1] = brick.width;
    return first >= 0;
  }
  /** Writes a tile's opening's first word in the cache at `at` of `words`, or `SHUT`; false if the cache is full. */
  function enterOpening(words: Uint32Array, at: number, tile: Tile | undefined) {
    const open = tile?.open;
    const first = open ? hold(tile, OPENING, tile.version, writeOpening(open)) : SHUT;
    words[at] = first;
    return first >= 0;
  }

  /** Writes the table of the volume with its least brick at `bx, by, bz`, copying in what it lacks; false if the cache is full. */
  function tabulate(bx: number, by: number, bz: number) {
    for (let column = 0; column < ACROSS * ACROSS; column++) {
      const tile = blocks.bricks.tile(bx + (column % ACROSS), bz + Math.floor(column / ACROSS));
      if (!enterOpening(tableWords, ACROSS * ACROSS * UP * 2 + column, tile)) return false;
      for (let up = 0; up < UP; up++) if (!enter(tableWords, (column + ACROSS * ACROSS * up) * 2, tile?.bricks[by + up])) return false;
    }
    tables.write(tableWords.buffer);
    return true;
  }

  /** Writes the derive job `n` for `tile` into `slot`, copying in its bricks; false if the cache is full. */
  function enterDerive(n: number, key: number, tile: Tile, slot: number) {
    const at = n * DERIVE_WORDS;
    const [bx, bz] = placeOf(key);
    deriveWords[at] = bx >>> 0;
    deriveWords[at + 1] = bz >>> 0;
    deriveWords[at + 2] = slot;
    if (!enterOpening(deriveWords, at + 3, tile)) return false;
    let top = 0;
    for (let by = 0; by < STACK; by++) {
      if (!enter(deriveWords, at + 8 + by * 2, tile.bricks[by])) return false;
      if (deriveWords[at + 8 + by * 2] !== IDENTITY || deriveWords[at + 9 + by * 2] !== 0) top = (by + 1) * SIDE;
    }
    deriveWords[at + 4] = top;
    return true;
  }

  /** Each tile's slot in the pool, the tile in each slot, the frame each slot was last read in, and the slot to look at next for one to take. */
  const slots = new Map<Tile, Pooled>();
  const owners = Array.from<Tile | undefined>({ length: pooled });
  const read = new Int32Array(pooled).fill(-1);
  let hand = 0;
  let frame = 0;
  /** The tiles kept by chunk of `CHUNK` tiles a side, to find those in a strip without passing over the rest. */
  const CHUNK = 8;
  const chunks = new Map<number, number[]>();
  const chunked = new Set<number>();
  /**
   * Each tile's slot of its own water in the pools, claimed for the session, and the tiles whose
   * slot the GPU has written all the depths of, the only slots anyone reads; the tiles that hold
   * water and no edits; and the tiles whose water was written since the last upload.
   */
  const waterSlots = new Map<number, number>();
  /** Slots given back, and the next slot never claimed. */
  const freeSlots: number[] = [];
  let claimed = 0;
  const filled = new Set<number>();
  const stirred = new Map<number, Tile>();
  const watered = new Set<number>();
  /** Keeps a tile in the chunks `tilesWithin` passes over. */
  function index(key: number) {
    if (chunked.has(key)) return;
    chunked.add(key);
    const [bx, bz] = placeOf(key);
    const chunk = tileKey(Math.floor(bx / CHUNK), Math.floor(bz / CHUNK));
    if (!chunks.has(chunk)) chunks.set(chunk, []);
    chunks.get(chunk)!.push(key);
  }
  /** The awake tiles to bed by index, each one's key; those bedded this frame; the tiles edited. */
  const bedQueue = new Map<number, number>();
  let bedded: [number, number][] = [];
  let edited: number[] = [];
  const bedWords = new Int32Array(BEDS * 12);
  function claim(bx: number, bz: number) {
    const key = tileKey(bx, bz);
    const had = waterSlots.get(key);
    if (had !== undefined) return had;
    if (freeSlots.length === 0 && claimed === POOLS) return -1;
    index(key);
    if (!blocks.bricks.tiles.has(key)) stirred.set(key, { bricks: [], open: undefined, version: 0, edits: 0 });
    const slot = freeSlots.pop() ?? claimed++;
    waterSlots.set(key, slot);
    return slot;
  }
  /** The places to lay that waited for the pool or the job lists last frame. */
  let waiting: Lay[] = [];
  /** The tiles to derive and places to lay this frame. */
  let pending = { derives: 0, lays: 0, beds: 0 };

  /** The tiles kept from `x0, z0` up to `x1, z1` in columns, by key. */
  function tilesWithin(x0: number, z0: number, x1: number, z1: number, visit: (key: number) => void) {
    const reach = CHUNK * SIDE;
    for (let cz = Math.floor(z0 / reach); cz * reach < z1; cz++) {
      for (let cx = Math.floor(x0 / reach); cx * reach < x1; cx++) {
        for (const key of chunks.get(tileKey(cx, cz)) ?? []) {
          const [bx, bz] = placeOf(key);
          if (bx * SIDE < x1 && bz * SIDE < z1 && (bx + 1) * SIDE > x0 && (bz + 1) * SIDE > z0) visit(key);
        }
      }
    }
  }

  /** A slot holding `tile`'s columns as they now are, deriving them into one first if needed: -1 when the frame has no slot or job left. */
  function slotOf(key: number, tile: Tile, derives: [number, Tile, number][]) {
    let entry = slots.get(tile);
    if (entry && entry.edits === tile.edits) {
      read[entry.slot] = frame;
      return entry.slot;
    }
    if (derives.length === DERIVES) return -1;
    if (!entry) {
      let slot = -1;
      for (let n = 0; n < pooled && slot < 0; n++, hand = (hand + 1) % pooled) if (read[hand] !== frame) slot = hand;
      if (slot < 0) return -1;
      const owner = owners[slot];
      if (owner) slots.delete(owner);
      owners[slot] = tile;
      slots.set(tile, (entry = { slot, edits: 0 }));
    }
    entry.edits = tile.edits;
    read[entry.slot] = frame;
    derives.push([key, tile, entry.slot]);
    return entry.slot;
  }

  return {
    take() {
      bedded = [];
      edited = [];
      const taken = mirror.take();
      if (taken) blocks.adopt(taken.voxels, taken.corner[0]!, taken.corner[2]!, taken.corner[1]!);
    },

    changed: () => blocks.changed() || waiting.length > 0 || watered.size > 0 || bedQueue.size > 0,

    upload(origins, kept, redone, floor, moved, shifted, counts) {
      frame++;
      const corner = [origins[0]!.x + MARGIN, floor, origins[0]!.y + MARGIN] as const;
      const landed = blocks.landed();
      counts.refill = shifted || landed;
      counts.landed = landed;

      // The places to lay: those waiting, every tile's over the columns that fill again around the
      // tiles changed, with one more each way for shaping, and those the levels that moved fill again
      const places = new Map<number, Lay>();
      const add = (level: number, bx: number, bz: number) => {
        const side = Math.max(SIDE, 1 << level);
        const [x, z] = [Math.floor((bx * SIDE) / side) * side, Math.floor((bz * SIDE) / side) * side];
        places.set(tileKey(x / SIDE, z / SIDE) * LEVELS + level, { level, x, z });
      };
      for (const place of waiting) places.set(tileKey(place.x / SIDE, place.z / SIDE) * LEVELS + place.level, place);
      const changed = [Infinity, Infinity, -Infinity, -Infinity];
      edited = blocks.bricks.changes();
      for (const key of edited) {
        const [bx, bz] = placeOf(key);
        index(key);
        changed.splice(0, 4, Math.min(changed[0]!, bx * SIDE), Math.min(changed[1]!, bz * SIDE), Math.max(changed[2]!, (bx + 1) * SIDE), Math.max(changed[3]!, (bz + 1) * SIDE));
      }
      let changes = 0;
      for (let level = 0; level < LEVELS; level++) {
        const [origin, redo] = [origins[level]!, redone[level]!];
        const cellOf = (along: number, from: number, round: (n: number) => number, out: number) =>
          Math.min(Math.max(round((along - from) / (1 << level)) + out, 0), SPAN);
        redo.x = cellOf(changed[0]!, origin.x, Math.floor, -1);
        redo.y = cellOf(changed[1]!, origin.y, Math.floor, -1);
        redo.z = cellOf(changed[2]!, origin.x, Math.ceil, 1);
        redo.w = cellOf(changed[3]!, origin.y, Math.ceil, 1);
        if (!(redo.x < redo.z && redo.y < redo.w)) {
          redo.x = redo.y = redo.z = redo.w = 0;
          continue;
        }
        const visit = (key: number) => {
          add(level, ...placeOf(key));
          changes++;
        };
        tilesWithin(origin.x + (redo.x << level), origin.y + (redo.y << level), origin.x + (redo.z << level), origin.y + (redo.w << level), visit);
      }
      // A tile whose water changed lays again over the land as it is
      for (const key of watered) for (let level = 0; level < LEVELS; level++) add(level, ...placeOf(key));
      for (let level = 0; level < LEVELS; level++) {
        if (((moved >> level) & 1) === 0) continue;
        const [origin, keep] = [origins[level]!, kept[level]!];
        const [x0, z0] = [origin.x, origin.y];
        const [x1, z1] = [x0 + (SPAN << level), z0 + (SPAN << level)];
        const visit = (key: number) => add(level, ...placeOf(key));
        if (keep.x >= keep.z) {
          tilesWithin(x0, z0, x1, z1, visit);
          continue;
        }
        // The strips around the columns it keeps
        const [k0, k1] = [x0 + (keep.x << level), x0 + (keep.z << level)];
        const [l0, l1] = [z0 + (keep.y << level), z0 + (keep.w << level)];
        tilesWithin(x0, z0, x1, l0, visit);
        tilesWithin(x0, l1, x1, z1, visit);
        tilesWithin(x0, l0, k0, l1, visit);
        tilesWithin(k1, l0, x1, l1, visit);
      }

      // An edited tile whose water is still the generator's takes it into its slot from the land
      // before the edit, in the bed pass ahead of the lays that lay the edit
      const derives: [number, Tile, number][] = [];
      const bedding: [number, number, number, number[]][] = [];
      const fills: number[] = [];
      for (const key of edited) {
        if (filled.has(key) || bedding.length === BEDS) continue;
        if (claim(...placeOf(key)) < 0) continue;
        const tile = blocks.bricks.tiles.get(key) ?? stirred.get(key);
        const slot = tile ? slotOf(key, tile, derives) : -1;
        if (slot < 0) continue;
        bedding.push([-1, key, slot, [SHUT, SHUT, SHUT, SHUT]]);
        fills.push(key);
        filled.add(key);
      }

      // Each place with its tiles' slots, deriving the tiles that changed or left the pool
      const lays: Lay[] = [];
      let listing = 0;
      waiting = [];
      for (const place of places.values()) {
        const n = Math.max(1, (1 << place.level) / SIDE);
        if (lays.length === LAYS || listing + n * n > LISTED) {
          waiting.push(place);
          continue;
        }
        const [bx, bz] = [place.x / SIDE, place.z / SIDE];
        let fits = true;
        for (let tz = 0; tz < n && fits; tz++) {
          for (let tx = 0; tx < n && fits; tx++) {
            const key = tileKey(bx + tx, bz + tz);
            const tile = blocks.bricks.tiles.get(key) ?? stirred.get(key);
            const slot = tile ? slotOf(key, tile, derives) : SHUT;
            fits = slot !== -1;
            listWords[listing + tz * n + tx] = slot;
            poolWords[listing + tz * n + tx] = filled.has(key) ? waterSlots.get(key)! : SHUT;
          }
        }
        if (!fits) {
          waiting.push(place);
          continue;
        }
        layWords.set([place.level, place.x, place.z, listing], lays.length * 4);
        lays.push(place);
        listing += n * n;
      }

      // The awake tiles to bed, each derived as it now is
      for (const [index, key] of bedQueue) {
        if (bedding.length === BEDS) break;
        if (claim(...placeOf(key)) < 0) {
          bedQueue.delete(index);
          continue;
        }
        const tile = blocks.bricks.tiles.get(key) ?? stirred.get(key);
        const slot = tile ? slotOf(key, tile, derives) : -1;
        if (slot < 0) break;
        const [bx, bz] = placeOf(key);
        const near = STEPS.map(([dx, dz]) => {
          const beside = tileKey(bx + dx, bz + dz);
          const there = blocks.bricks.tiles.get(beside) ?? stirred.get(beside);
          return there ? slotOf(beside, there, derives) : SHUT;
        });
        if (near.includes(-1)) break;
        bedding.push([index, key, slot, near]);
      }

      // The bricks the volume and the derive jobs read, all in one life of the cache
      const enterAll = () => {
        if (counts.refill && !tabulate(...(corner.map((along) => along / SIDE) as [number, number, number]))) return false;
        return derives.every(([key, tile, slot], n) => enterDerive(n, key, tile, slot));
      };
      if (!enterAll()) {
        life++;
        used = 0;
        free.clear();
        stats.lives++;
        // Past what one life holds the jobs wait for the next frame's
        if (!enterAll()) {
          for (const [, tile] of derives) slots.get(tile)!.edits = -1;
          for (const key of fills) filled.delete(key);
          fills.length = 0;
          waiting.push(...lays);
          derives.length = lays.length = bedding.length = 0;
          if (counts.refill) tabulate(...(corner.map((along) => along / SIDE) as [number, number, number]));
        }
      }
      if (derives.length) deriveJobs.write(deriveWords.subarray(0, derives.length * DERIVE_WORDS), { endOffset: derives.length * DERIVE_WORDS * 4 });
      if (lays.length) {
        layJobs.write(layWords.subarray(0, lays.length * 4), { endOffset: lays.length * 16 });
        lists.write(listWords.subarray(0, listing), { endOffset: listing * 4 });
        poolLists.write(poolWords.subarray(0, listing), { endOffset: listing * 4 });
      }
      bedding.forEach(([index, key, slot, near], n) => {
        const [bx, bz] = placeOf(key);
        const fill = index < 0 || !filled.has(key);
        bedWords.set([bx, bz, index, fill ? 1 : 0, slot, waterSlots.get(key)!, 0, 0, ...near], n * 12);
        if (index < 0) return;
        bedQueue.delete(index);
        bedded.push([index, key]);
        if (fill) fills.push(key);
      });
      if (bedding.length) bedJobs.write(bedWords.subarray(0, bedding.length * 12), { endOffset: bedding.length * 48 });
      pending = { derives: derives.length, lays: lays.length, beds: bedding.length };
      jobs.write(pending);
      stats.derived += derives.length;
      stats.laid += lays.length;

      const editCount = blocks.voxelEdits(corner, editWords);
      // Laid again, the bricks hold the cells set since
      counts.edits = counts.refill ? 0 : editCount;
      if (counts.edits) edits.write(editWords.buffer.slice(0, editCount * 12), { endOffset: editCount * 12 });
      counts.patches = changes;
      counts.laid = lays.reduce((bits, lay) => bits | (1 << lay.level), 0);
      watered.clear();
      // Water the generator laid into a tile's slot is the tile's, for the next upload to lay
      for (const key of fills) {
        filled.add(key);
        watered.add(key);
      }
    },

    // The mirror copies the land before the bricks, which the CPU lays over it itself
    copy(frame) {
      mirror.request();
      mirror.capture(frame);
    },

    apply(pass, counts) {
      if (counts.refill) applyBricks.with(pass).dispatchWorkgroups(ROW / 4, VOLUME / 8, STOREYS / 8);
      if (counts.edits) applyEdits.with(pass).dispatchWorkgroups(Math.ceil(counts.edits / 64));
      if (pending.derives) derive.with(pass).dispatchWorkgroups(pending.derives);
      if (pending.beds) bed.with(pass).dispatchWorkgroups(pending.beds);
      if (pending.lays) lay.with(pass).dispatchWorkgroups(pending.lays);
    },

    capture: (frame) => mirror.capture(frame),

    raisedWithin: (x0, z0, x1, z1) => blocks.raisedWithin(x0, z0, x1, z1),

    poolOf: (bx, bz) => {
      const key = tileKey(bx, bz);
      return filled.has(key) ? waterSlots.get(key)! : -1;
    },

    claimedOf: (bx, bz) => waterSlots.get(tileKey(bx, bz)) ?? -1,

    release(bx, bz) {
      const key = tileKey(bx, bz);
      const slot = waterSlots.get(key);
      if (slot === undefined || blocks.bricks.tiles.has(key)) return false;
      waterSlots.delete(key);
      filled.delete(key);
      stirred.delete(key);
      freeSlots.push(slot);
      // Laid again with the generator's water
      watered.add(key);
      return true;
    },

    touched: (bx, bz) => blocks.bricks.tiles.has(tileKey(bx, bz)),

    unbed(bx, bz, index) {
      if (bedQueue.get(index) === tileKey(bx, bz)) bedQueue.delete(index);
    },

    bedding: (index) => bedQueue.has(index),

    get roomy() {
      return waterSlots.size + RESERVED <= POOLS;
    },

    claim,

    bed(bx, bz, index) {
      bedQueue.set(index, tileKey(bx, bz));
    },

    get bedded() {
      return bedded;
    },

    get edited() {
      return edited;
    },

    watered(bx, bz) {
      const key = tileKey(bx, bz);
      filled.add(key);
      watered.add(key);
    },

    regenerated(x0, z0, x1, z1) {
      tilesWithin(x0, z0, x1, z1, (key) => {
        const tile = blocks.bricks.tiles.get(key);
        const entry = tile && slots.get(tile);
        if (entry) entry.edits = -1;
      });
    },

    /** The cache's lives so far, the bricks and openings copied into it and their words, the words in use, the tiles derived and places laid, and the tiles holding their own water. */
    get cached() {
      return { ...stats, used, pooled: waterSlots.size };
    },

    initAsync: () => Promise.all([applyBricks, applyEdits, derive, bed, lay].map((kernel) => kernel.initAsync())),

    destroy() {
      for (const made of [edits, cache, tables, pool, deriveJobs, layJobs, lists, poolLists, bedJobs, mirror]) made.destroy();
    },
  };
}
