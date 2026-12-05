import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { applied, IDENTITY, placeOf, SIDE, SIDE_SHIFT, tellsTrees, type Tile } from '../../world/bricks.ts';
import { barky, BEDROCK, CEILING, HEIGHT_MASK, Kind, KIND_SHIFT, leafy, SEA, TREE_SHIFT } from '../../world/cells.ts';
import { GROVE, heightOf, kindOf, trunkOf } from '../../world/land.ts';
import { openToWater } from '../../water/pools.ts';
import { bottomOf, runOf, topOf } from '../../world/runs.ts';
import { groundKind, grownFrom, grovesNear, shapedColumn } from '../terrain.ts';
import { type Cache } from './cache.ts';
import { type Asked, ASK, NOT_ASKED } from './gen.ts';
import { baseOf, BASE_SHIFT, COLUMNS, type Context, EDITED, fieldsOf, GENERATED, POND_SHIFT, SHUT } from './schema.ts';

/** Tiles of derived columns the GPU keeps: 4 MiB. */
export const POOL = 4096;
/** Tiles derived in a frame at most. */
const DERIVES = 256;
/** A tile's bricks up to the columns' ceiling. */
const STACK = Math.ceil(CEILING / SIDE);
/**
 * A tile to derive into `slot` of the pool, as version `version` of its edits: its opening's first
 * word in the cache or `SHUT`, the top of its highest brick with a rule, whether the slot was just
 * given to it, and its bricks' entries as a table holds them.
 */
const DeriveJob = d.struct({ tile: d.vec2i, slot: d.u32, opening: d.u32, top: d.u32, fresh: d.u32, version: d.u32, bricks: d.arrayOf(d.vec2u, STACK) });
const JOB = fieldsOf(DeriveJob);
const JOB_WORDS = d.sizeOf(DeriveJob) / 4;
/** Columns of the land around a tile that shaping reads. */
const AROUND = SIDE + 2;
/** The steps of `derive`'s loop over its region's columns, a thread's every `COLUMNS`th. */
const REGION_STEPS = Math.ceil((AROUND * AROUND) / COLUMNS);
/**
 * The generated columns a derive job asks for: its region's, then the five of each of the 36
 * groves' trunks round its tile, as `besideAt` places them, up to the generator's next multiple of 64.
 */
const ASKED = 512;
/** A generated cell and its neighbours: its column and still water, and their columns by x then z. */
const Around = d.struct({ made: d.vec2u, beside: d.vec4u });

/**
 * A tile's slot in the pool, which of its edits its columns there were derived from, and whether
 * no derive of it has gone to the GPU since the slot was given, so it may hold another tile's.
 */
interface Pooled {
  slot: number;
  edits: number;
  fresh: boolean;
}

/**
 * The pool of derived columns and the kernel that derives them. A touched tile's columns are
 * derived once a change, into a slot of the pool: the land's column generated and shaped as the
 * volume takes it, the tile's opening and its bricks' rules over it, and the top of the highest
 * cell left that is not a tree the land grew. A tile dropped from the pool is derived again when a
 * map needs it. The pool's slots are handed out round the clock, past those read this frame.
 */
export function create(root: TgpuRoot, { store, recipes, landAt, inBase }: Context, cache: Cache, pooled: number) {
  const pool = root.createBuffer(d.arrayOf(d.u32, pooled * (COLUMNS * 2 + 1) + GENERATED * 2)).$usage('storage');
  /**
   * From here on the pool holds each derived column's run list, or 0 where it is its ground alone,
   * then each slot's version, `SHUT` while its runs found no room, then the columns the generator's
   * last pass gave, a packed column and its still water's top each, which every kernel bound to the
   * pool reads.
   */
  const LISTS = pooled * COLUMNS;
  const VERSIONS = 2 * LISTS;
  const GENERATED_AT = VERSIONS + pooled;
  const jobs = root.createBuffer(d.arrayOf(DeriveJob, DERIVES)).$usage('storage');
  const derived = pool.as('mutable');
  const deriving = jobs.as('readonly');

  /** The `at`th column of the generator's last pass, as `generating` gave it. */
  const generated = (at: number) => {
    'use gpu';
    return d.vec2u(derived.$[GENERATED_AT + at * 2], derived.$[GENERATED_AT + at * 2 + 1]);
  };
  /** Gives the generator's `at`th column, its packed column and its still water's top. */
  const generating = (at: number, made: d.v2u) => {
    'use gpu';
    derived.$[GENERATED_AT + at * 2] = made.x;
    derived.$[GENERATED_AT + at * 2 + 1] = made.y;
  };
  /** The `n`th cell of a cell's neighbourhood: its neighbours by x then z, then the cell itself. */
  const besideAt = (cell: d.v2i, n: number) => {
    'use gpu';
    const side = d.i32(n & 1) * 2 - 1;
    return cell + d.vec2i(std.select(0, side, n < 2), std.select(0, side, n === 2 || n === 3));
  };
  /** `around` with the generated column and still water `found` at its `n`th cell, as `besideAt` places it. */
  const takenInto = (around: d.Infer<typeof Around>, n: number, found: d.v2u) => {
    'use gpu';
    const next = Around(around);
    if (n === 0) next.beside.x = found.x;
    else if (n === 1) next.beside.y = found.x;
    else if (n === 2) next.beside.z = found.x;
    else if (n === 3) next.beside.w = found.x;
    else next.made = d.vec2u(found);
    return next;
  };
  /** A column at a cell as level 0's map shapes it, from its generated column and its neighbours' by x then z. */
  const shapedFrom = (column: number, beside: d.v4u, cell: d.v2i) => {
    'use gpu';
    const around = d.vec4i(heightOf(beside.x), heightOf(beside.y), heightOf(beside.z), heightOf(beside.w));
    let drop = d.i32(0);
    for (let n = 0; n < 4; n++) if (!leafy(kindOf(beside[n]))) drop = std.max(drop, std.abs(around[n] - heightOf(column)));
    return shapedColumn(column, around, drop, d.vec2f(cell) + 0.5, 1);
  };

  /** A derive job's tile's least column, and whether level 0's base holds the land it reads from there. */
  const cornerOf = (job: number) => {
    'use gpu';
    return deriving.$[job].tile * SIDE;
  };
  const basedAt = (corner: d.v2i) => {
    'use gpu';
    // Inside level 0's map the region and the groves' trunks two squares out read its base, shaped
    return inBase(corner - 24, SIDE + 48);
  };
  /** The trunk of the `g`th of the 36 groves about the tile from `corner`, six by six. */
  const trunkNear = (corner: d.v2i, g: number) => {
    'use gpu';
    const groves = std.bitShiftRight(corner, d.vec2u(3)) - 2;
    return trunkOf((groves + d.vec2i(d.i32(g % 6), d.i32(std.intdiv(g, 6)))) * GROVE);
  };
  /**
   * The generated columns a derive job reads, unless level 0's base holds them: its region's, and
   * where a brick's rule reads the trees, the trunks of its groves and their neighbours.
   */
  const asked: Asked = {
    jobs: DERIVES,
    per: ASKED,
    at: (job, i) => {
      'use gpu';
      const corner = cornerOf(job);
      if (basedAt(corner)) return NOT_ASKED;
      if (i < AROUND * AROUND) return d.vec4i(corner + d.vec2i(d.i32(i % AROUND) - 1, d.i32(std.intdiv(i, AROUND)) - 1), 1, ASK.burnt);
      const g = std.intdiv(i - AROUND * AROUND, 5);
      if (g >= 36 || deriving.$[job].top === 0) return NOT_ASKED;
      return d.vec4i(besideAt(d.vec2i(trunkNear(corner, g)), d.i32((i - AROUND * AROUND) % 5)), 1, ASK.burnt);
    },
  };

  const region = tgpu.workgroupVar(d.arrayOf(d.u32, AROUND * AROUND));
  const stills = tgpu.workgroupVar(d.arrayOf(d.u32, COLUMNS));
  /** The groves within two squares of a tile's, six by six, each in its slot by its square modulo six. */
  const trunks = tgpu.workgroupVar(d.arrayOf(d.vec2i, 36));
  const unders = tgpu.workgroupVar(d.arrayOf(d.u32, 36));
  /** A grove's slot in `trunks` and `unders`, from its square. */
  const groveSlot = (square: d.v2i) => {
    'use gpu';
    const at = ((square % 6) + 6) % 6;
    return d.u32(at.y * 6 + at.x);
  };
  const recipeKindsAt = recipes.kindsAtWith((square) => {
    'use gpu';
    const slot = groveSlot(square);
    return recipes.treeAt(trunks.$[slot], unders.$[slot]);
  });
  /** Set where a column of the tile being derived found no block for its runs. */
  const refused = tgpu.workgroupVar(d.atomic(d.u32));

  /**
   * Walks a derived column down from its highest brick or its ground to the bottom, through its
   * opening and its bricks' rules over the ground, and finds its runs: a brick of no rule is all
   * air over the ground and over the opening and all ground under both, and is passed whole. Writes
   * the runs into `block`, `count` of them from the lowest up, unless it is 0; returns how many
   * there are, the highest's top and kind, and the lowest's bottom.
   */
  const walk = (job: number, local: d.v2u, cell: d.v2i, ground: number, surface: number, open: number, near: d.v4i, block: number, count: number) => {
    'use gpu';
    let found = d.u32(0);
    let top = d.i32(0);
    let kind = d.u32(Kind.stone);
    let bottom = d.i32(0);
    // The run being walked down through: its top, its top's kind and its lowest cell's kind so far
    let from = d.i32(-1);
    let fromKind = d.u32(0);
    let lowKind = d.u32(0);
    for (let y = std.max(ground, d.i32(deriving.$[job].top)) - 1; y >= -1; y--) {
      // From `y` down to `low` the cells are all solid or all air, of `upper` kind at the top and
      // `lower` at the bottom; under the bottom, air ends the last run
      let low = y;
      let solid = false;
      let upper = d.u32(0);
      let lower = d.u32(0);
      if (y >= 0) {
        const brick = d.vec2u(deriving.$[job].bricks[y >> SIDE_SHIFT]);
        if (brick.y === 0 && brick.x === IDENTITY) {
          const floor = y - (y & (SIDE - 1));
          if (y >= ground) low = std.max(floor, ground);
          else if (y >= open) low = std.max(floor, open);
          else {
            low = floor;
            solid = true;
            upper = groundKind(surface, ground - 1 - y);
            lower = groundKind(surface, ground - 1 - low);
          }
        } else {
          const rule = cache.ruleIn(brick, d.vec3u(local.x, d.u32(y) & (SIDE - 1), local.y));
          let was = d.u32(Kind.air);
          if (y < BEDROCK) was = Kind.bedrock;
          else if (y < ground) was = groundKind(surface, ground - 1 - y);
          else if (tellsTrees(rule)) {
            for (let n = 0; n < 4; n++) {
              const grove = groveSlot(near.xy + d.vec2i(n & 1, n >> 1) * near.zw);
              // A grove's tree that a world oak stands for grows nothing of its own
              if (!recipes.replaces(unders.$[grove])) was = grownFrom(was, cell, y, trunks.$[grove], unders.$[grove]);
            }
            const grown = recipeKindsAt(d.vec3i(cell.x, y, cell.y)).x;
            if (grown !== 0 && (was === Kind.air || barky(grown))) was = grown;
          }
          if (y >= open) was = Kind.air;
          const made = applied(rule, was);
          solid = !openToWater(made);
          upper = made;
          lower = made;
        }
      }
      if (solid) {
        if (from < 0) {
          from = y + 1;
          fromKind = upper;
        }
        lowKind = lower;
      } else if (from >= 0) {
        if (found === 0) {
          top = from;
          kind = fromKind;
        }
        bottom = y + 1;
        if (block !== 0) store.runs.$[block + count - found] = runOf(bottom, from, fromKind, lowKind);
        found++;
        from = -1;
      }
      y = low;
    }
    return d.vec4i(d.i32(found), top, d.i32(kind), bottom);
  };

  /**
   * Derives a tile's columns into its slot of the pool, a workgroup to a tile and a thread to a
   * column: the land generated and shaped around the tile and the trees of the 36 groves that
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
      const job = wid.x;
      const corner = cornerOf(job);
      // Only a brick's rule reads the trees: a tile of no bricks passes every brick whole
      const grows = lid < 36 && deriving.$[job].top !== 0;
      const based = basedAt(corner);
      const groves = std.bitShiftRight(corner, d.vec2u(3)) - 2;
      const square = groves + d.vec2i(d.i32(lid % 6), d.i32(std.intdiv(lid, 6)));
      const trunk = trunkOf(square * GROVE);
      // The region's columns, a thread's every `COLUMNS`th, then a grove's trunk and its neighbours,
      // as the generator's pass gave them where the base does not hold them
      let around = Around();
      for (let step = d.u32(0); step < REGION_STEPS + 5; step++) {
        const i = lid + step * COLUMNS;
        const regional = step < REGION_STEPS;
        if (regional && i >= AROUND * AROUND) continue;
        if (!regional && !grows) break;
        const n = d.i32(step) - REGION_STEPS;
        const at = d.vec2i(d.i32(i % AROUND) - 1, d.i32(std.intdiv(i, AROUND)) - 1);
        let made = d.vec2u();
        if (based) made = landAt(std.select(besideAt(d.vec2i(trunk), n), corner + at, regional));
        else made = generated(job * ASKED + std.select(AROUND * AROUND + lid * 5 + d.u32(n), i, regional));
        if (regional) {
          region.$[i] = made.x;
          if (std.all(std.ge(at, d.vec2i())) && std.all(std.lt(at, d.vec2i(SIDE)))) stills.$[d.u32(at.y * SIDE + at.x)] = made.y;
        } else around = takenInto(around, n, made);
      }
      if (grows) {
        const slot = groveSlot(square);
        trunks.$[slot] = d.vec2i(trunk);
        // A grove's tree that gives way to a recipe's grows nothing
        let under = around.made.x;
        if (!based) under = shapedFrom(around.made.x, around.beside, trunk);
        if (recipes.clears(trunk)) under = under & ((d.u32(1) << TREE_SHIFT) - 1);
        unders.$[slot] = under;
      }
      std.workgroupBarrier();
      const local = d.vec2u(lid & (SIDE - 1), lid >>> SIDE_SHIFT);
      const cell = corner + d.vec2i(local);
      const at = (local.y + 1) * AROUND + local.x + 1;
      let column = region.$[at];
      if (!based) column = shapedFrom(column, d.vec4u(region.$[at - 1], region.$[at + 1], region.$[at - AROUND], region.$[at + AROUND]), cell);
      const ground = heightOf(column);
      const surface = kindOf(column);
      const still = stills.$[lid];
      const pond = std.select(d.u32(0), still - d.u32(ground), still > d.u32(ground) && still !== SEA);
      const near = grovesNear(corner + d.vec2i(d.i32(local.x & 12), d.i32(local.y)));
      const opening = deriving.$[job].opening;
      let open = d.i32(CEILING);
      if (opening !== SHUT) open = d.i32(cache.openFrom(opening, local.x + SIDE * local.y));
      const slot = deriving.$[job].slot * COLUMNS + lid;
      // The column is walked twice from one call, as phone compilers inline each call: first to
      // count its runs, then, once the workgroup knows they all found room, to write them
      let counted = d.vec4i();
      let block = d.u32(0);
      for (let pass = 0; pass < 2; pass++) {
        const writing = pass === 1;
        const kept = writing && std.atomicLoad(refused.$) === 0;
        if (kept) {
          store.give(derived.$[LISTS + slot]);
          derived.$[LISTS + slot] = block;
        }
        if (!writing || (kept && block !== 0)) {
          const walked = walk(job, local, cell, ground, surface, open, near, block, d.u32(counted.x));
          if (!writing) {
            counted = d.vec4i(walked);
            if (walked.x > 1 || walked.w > 0) {
              block = store.take(d.u32(walked.x));
              if (block === 0) std.atomicStore(refused.$, 1);
            }
          }
        }
        std.workgroupBarrier();
      }
      const top = counted.y;
      const kind = d.u32(counted.z);
      // A column that is its ground alone, as generated and shaped, is unchanged; one that is a single
      // stretch from the bottom keeps no list, its word saying all of it
      const changed = !(counted.x === 1 && counted.w === 0 && top === ground && kind === surface);
      // A tile whose runs do not all find room keeps what its slot held, or in a slot just given to
      // it, which holds another tile's, takes its land as generated
      const available = std.atomicLoad(refused.$) === 0;
      if (lid === 0) derived.$[VERSIONS + deriving.$[job].slot] = std.select(d.u32(SHUT), deriving.$[job].version, available);
      if (!available) {
        store.give(block);
        if (deriving.$[job].fresh !== 0) {
          store.give(derived.$[LISTS + slot]);
          derived.$[LISTS + slot] = 0;
          derived.$[slot] = (pond << POND_SHIFT) | (d.u32(ground) << BASE_SHIFT) | (surface << KIND_SHIFT) | d.u32(ground);
        }
        return;
      }
      derived.$[slot] = std.select(d.u32(0), d.u32(EDITED), changed) | (pond << POND_SHIFT) | (d.u32(ground) << BASE_SHIFT) | (kind << KIND_SHIFT) | d.u32(top);
    }),
  });

  /**
   * What water lies on in a derived column at `at` in the pool: the top of its stretch that holds
   * its generated ground, or the highest top under that ground where it is dug out. A roof or a
   * deck over it is a stretch of its own; a pile built up from the ground is the same stretch.
   */
  const bedOf = (column: number, at: number) => {
    'use gpu';
    const block = derived.$[LISTS + at];
    if (block === 0) return d.f32(column & HEIGHT_MASK);
    const ground = d.i32(baseOf(column));
    let bed = d.i32(0);
    const count = store.runs.$[block] & 0xffff;
    for (let i = d.u32(0); i < count; i++) {
      const run = store.runs.$[block + 1 + i];
      if (bottomOf(run) < ground) bed = topOf(run);
    }
    return d.f32(bed);
  };

  /** Each tile's slot, the tile in each slot, the frame each slot was last read in, and the slot to look at next for one to take. */
  const slots = new Map<number, Pooled>();
  const owners = Array.from({ length: pooled }, (): number | undefined => undefined);
  const read = new Int32Array(pooled).fill(-1);
  let hand = 0;
  let frame = 0;
  /** The tiles to derive this frame, and the words of their jobs. */
  const queued: [key: number, tile: Tile | undefined, slot: number][] = [];
  const jobWords = new Uint32Array(DERIVES * JOB_WORDS);
  let count = 0;
  let total = 0;

  /** Writes the derive job `n` for `tile` into `slot`, copying in its bricks; false if the cache is full. */
  function enter(n: number, key: number, tile: Tile | undefined, slot: number) {
    const at = n * JOB_WORDS;
    const [bx, bz] = placeOf(key);
    jobWords[at + JOB.tile] = bx >>> 0;
    jobWords[at + JOB.tile + 1] = bz >>> 0;
    jobWords[at + JOB.slot] = slot;
    if (!cache.enterOpening(jobWords, at + JOB.opening, tile)) return false;
    let top = 0;
    for (let by = 0; by < STACK; by++) {
      const entry = at + JOB.bricks + by * 2;
      if (!cache.enter(jobWords, entry, tile?.bricks[by])) return false;
      if (jobWords[entry] !== IDENTITY || jobWords[entry + 1] !== 0) top = (by + 1) * SIDE;
    }
    jobWords[at + JOB.top] = top;
    jobWords[at + JOB.fresh] = Number(slots.get(key)!.fresh);
    jobWords[at + JOB.version] = tile?.edits ?? 0;
    return true;
  }

  return {
    derived,
    LISTS,
    VERSIONS,
    bedOf,
    generated,
    generating,
    asked,

    /** Starts a frame's derives. */
    begin() {
      frame++;
      queued.length = 0;
      count = 0;
    },

    /** A slot holding `tile`'s columns as they now are, deriving them into one first if needed: -1 when the frame has no slot or job left. */
    slotOf(key: number, tile: Tile | undefined) {
      let entry = slots.get(key);
      const edits = tile?.edits ?? 0;
      if (entry && entry.edits === edits) {
        read[entry.slot] = frame;
        return entry.slot;
      }
      if (queued.length === DERIVES) return -1;
      if (!entry) {
        let slot = -1;
        for (let n = 0; n < pooled && slot < 0; n++, hand = (hand + 1) % pooled) if (read[hand] !== frame) slot = hand;
        if (slot < 0) return -1;
        const owner = owners[slot];
        if (owner !== undefined) slots.delete(owner);
        owners[slot] = key;
        slots.set(key, (entry = { slot, edits: 0, fresh: true }));
      }
      entry.edits = edits;
      read[entry.slot] = frame;
      queued.push([key, tile, entry.slot]);
      return entry.slot;
    },

    /** Writes the frame's jobs, copying in their bricks; false if the cache is full. */
    enter: () => queued.every(([key, tile, slot], n) => enter(n, key, tile, slot)),

    /** Drops the frame's jobs, whose tiles derive again when next needed. */
    drop() {
      for (const [key] of queued) slots.get(key)!.edits = -1;
      queued.length = 0;
    },

    /** Uploads the frame's jobs. */
    write() {
      count = queued.length;
      total += count;
      if (count) root.device.queue.writeBuffer(root.unwrap(jobs), 0, jobWords, 0, count * JOB_WORDS);
      for (const [key] of queued) slots.get(key)!.fresh = false;
    },

    /** Derives the tile at `key` again when next needed. */
    invalidate(key: number) {
      const entry = slots.get(key);
      if (entry) entry.edits = -1;
    },

    /** The tiles derived this frame, and in all. */
    get count() {
      return count;
    },
    get total() {
      return total;
    },

    record(pass: TgpuComputePass) {
      if (count) derive.with(pass).dispatchWorkgroups(count);
    },

    pipelines: [derive],

    destroy() {
      for (const made of [pool, jobs]) made.destroy();
    },
  };
}

export type Pool = ReturnType<typeof create>;
