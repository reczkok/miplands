import { pipelines, readback } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { type Blocks } from './blocks.ts';
import { applied, type Brick, IDENTITY, placeOf, SIDE, SIDE_OFFSETS, SIDE_SHIFT, SIDES, tellsTrees, type Tile, tileKey } from './bricks.ts';
import { barky, BEDROCK, CEILING, HEIGHT_MASK, Kind, KIND_SHIFT, kindInWord, leafy, LEVEL, SEA, STOREYS, TREE_SHIFT, VOLUME, withKindInWord } from './cells.ts';
import { WET } from './fluid.ts';
import { remapOver } from './interval-remap.ts';
import { BANKED, type Lake, MOST, outsideOf, SEA_STILL, SURVEYED, SURVEYS } from './lakes.ts';
import { BED_DEFERRED, BED_PUBLISHED, openToWater, packFloors, PAGE_RECORDS, seaColumn, WINDOW_TILES } from './pools.ts';
import { columnAt, GROVE, OPEN, openCellOf, UNBLASTED, groundColorOf, heightOf, kindOf, lookOf, packLook, packLookColor, stillOf, trunkOf, stillWord, Water, waterWord, seaOf, settledTop, surfaceOf } from './land.ts';
import { row } from './rows.ts';
import { bottomOf, runOf, topKindOf, topOf, underKindOf } from './runs.ts';
import { AWAKE, groundKind, grownFrom, grovesNear, HANDLES, LAKE_MASKS, LEVELS, MARGIN, MASKS_AT, MEMBERS_AT, POOLS, RESTS, SETTLE, SETTLED_ENTRIES, SETTLED_PROBES, SIDES_SHIFT, settledEntryOf, settledIn, settledKeyOf, shapedColumn, SHELVES, SKY, SPAN, STRIP, TileWater, UNDER_BAND, WATERS, WETS, type Editing, type Editor } from './terrain.ts';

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
/** Tiles derived in a frame at most, and the words of each one's job: its place, slot, opening, top and whether the slot is fresh, then its bricks. */
const DERIVES = 256;
const DERIVE = { x: 0, z: 1, slot: 2, opening: 3, top: 4, fresh: 5, version: 6, bricks: 7 };
const DERIVE_WORDS = DERIVE.bricks + STACK * 2;
/** Places laid over the maps in a frame at most, and the slots of the tiles they read. */
const LAYS = 1 << 13;
/**
 * The first level whose cell covers four tiles: from it, levels lay the edits of a stamp going in
 * over many frames once, as it ends or after `HELD` frames, rather than again each frame.
 */
const COARSE = 5;
const HELD = 30;
/** Marks a lay job's level when only its places' water changed: it lays the water alone and leaves the land as the last lay left it. */
const WATER_ONLY = 1 << 8;
const LISTED = 1 << 16;
/** Awake tiles bedded in a frame at most. */
const BEDS = 128;
/**
 * The columns the land's lays wider than a tile sweep in a frame at most, past their first: a burst
 * of edits lays the far levels, which wait for edits anyway, over the frames after.
 */
const SWEPT = 1 << 15;
const BedJob = d.struct({ tile: d.vec2i, index: d.i32, fill: d.u32, slots: d.vec2u, known: d.u32, generation: d.u32, attempt: d.u32, version: d.u32, neighbours: d.vec4u, grant: d.vec4u });
const BED_WORDS = d.sizeOf(BedJob) / 4;
const BED_SLOTS = d.memoryLayoutOf(BedJob, (job) => job.slots).offset / 4;
const BED_NEIGHBOURS = d.memoryLayoutOf(BedJob, (job) => job.neighbours).offset / 4;
const BED_GENERATION = d.memoryLayoutOf(BedJob, (job) => job.generation).offset / 4;
const BED_ATTEMPT = d.memoryLayoutOf(BedJob, (job) => job.attempt).offset / 4;
const BED_KNOWN = d.memoryLayoutOf(BedJob, (job) => job.known).offset / 4;
const BED_VERSION = d.memoryLayoutOf(BedJob, (job) => job.version).offset / 4;
const BED_GRANT = d.memoryLayoutOf(BedJob, (job) => job.grant).offset / 4;
/**
 * A tile whose water settled to one level, to keep as its record in entry `entry` and give back
 * slot `slot`; `index` is its last awake index, whose beds hold its ground. Where `lake` is set the
 * tile joins the lake's reservoir: its record holds the lake's drawn `level` and its lake word, as
 * `TileWater.lake`, and the water of its lake's columns is banked.
 */
const SettleJob = d.struct({ tile: d.vec2i, slot: d.u32, index: d.u32, entry: d.u32, key: d.u32, level: d.f32, lake: d.u32 });
const SETTLE_WORDS = d.sizeOf(SettleJob) / 4;
/** Tiles settled in a frame at most. */
const SETTLES = 64;
/** A tile a lake's reservoir owns, whose record takes `level`, the lake's level as its front draws it there, and its lake word, as `TileWater.lake`, in entry `entry`. */
const LakeJob = d.struct({ tile: d.vec2i, entry: d.u32, key: d.u32, level: d.f32, sides: d.u32, lake: d.u32 });
/** The most tiles a lake's reservoir owns. */
const LAKE_TILES = MOST;
/**
 * A derived column's bit set where the edits changed it, where the generated top lies in it, and
 * where the depth of a pond the generator lays over that top does.
 */
const EDITED = 0x80000000;
const BASE_SHIFT = 16;
const POND_SHIFT = 27;
/** Water this near the sea's surface is the sea's. */
const SEA_NEAR = 0.05;
/** How far under the sea's surface a drained sea-level lake still draws as the sea. */
const LOWERED = 3;
/** Columns of the land around a tile that shaping reads. */
const AROUND = SIDE + 2;
/** The steps of `derive`'s loop over its region's columns, a thread's every `COLUMNS`th. */
const REGION_STEPS = Math.ceil((AROUND * AROUND) / COLUMNS);

/** Bytes of a word of voxels to keep, and the kinds to put in the others. */
const Edit = d.struct({ word: d.u32, keep: d.u32, kinds: d.u32 });
/** A generated cell and its neighbours: its column and still water, and their columns by x then z. */
const Around = d.struct({ made: d.vec2u, beside: d.vec4u });
/**
 * The volume's bricks, x fastest, then z, then up: the rule of a brick of one rule with a width of
 * 0, else its first word in the cache and its width; and each column of bricks' opening's first
 * word in the cache, or `SHUT`.
 */
const Table = d.struct({ bricks: d.arrayOf(d.vec2u, ACROSS * ACROSS * UP), opens: d.arrayOf(d.u32, ACROSS * ACROSS) });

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
  water: boolean;
}

/**
 * A tile's slot in the pool, which of its edits its columns there were derived from, and whether
 * no derive of it has gone to the GPU since the slot was given, so it may hold another tile's.
 */
interface Pooled {
  slot: number;
  edits: number;
  fresh: boolean;
}

interface EditorOptions {
  /** The brick cache's words. Default 16 MiB of them. */
  readonly size?: number;
  /** How many tiles of derived columns the pool holds at once. Default 4096, 4 MiB. */
  readonly pooled?: number;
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
 * copied in again. The cache's words must hold the bricks of any one place of the volume.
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
  { size = CACHE, pooled = POOL }: EditorOptions = {},
): Editor & { readonly cached: Readonly<Record<'lives' | 'copied' | 'words' | 'used' | 'derived' | 'laid' | 'pooled' | 'refused', number>> } {
  const { where, cells, map, looks, pools, stills: stillMap, records, water, volume, blastedAt, landAt, beds, rims, seas: seaTiles, store, recipes } = editing;
  const settled = settledIn(pools);
  // The map's own fills read whether it grows recipe trees
  const edits = root.createBuffer(d.arrayOf(Edit, EDITS)).$usage('storage');
  const cache = root.createBuffer(d.arrayOf(d.u32, size)).$usage('storage');
  const tables = root.createBuffer(Table).$usage('storage');
  const pool = root.createBuffer(d.arrayOf(d.u32, pooled * (COLUMNS * 2 + 1))).$usage('storage');
  /** From here on the pool holds each derived column's run list, or 0 where it is its ground alone. */
  const LISTS = pooled * COLUMNS;
  const VERSIONS = 2 * LISTS;
  const deriveJobs = root.createBuffer(d.arrayOf(d.u32, DERIVES * DERIVE_WORDS)).$usage('storage');
  const layJobs = root.createBuffer(d.arrayOf(d.vec4i, LAYS)).$usage('storage');
  const lists = root.createBuffer(d.arrayOf(d.u32, LISTED)).$usage('storage');
  /** Beside each tile's slot in `lists`, the slot of the water it holds, or `SHUT` where it holds the generator's. */
  const poolLists = root.createBuffer(d.arrayOf(d.u32, LISTED)).$usage('storage');
  /**
   * Each bed job's tile, awake index and whether it takes the generator's water, then its derived
   * slot and its water's slot, and whether its index was bedded as its tile before.
   */
  const bedJobs = root.createBuffer(d.arrayOf(BedJob, BEDS)).$usage('uniform');
  /**
   * Each awake index's rim cells as generated, as its tile was last bedded: their shaped height
   * and still surface, or -1 for none. The generator never changes them, so a tile bedded again
   * reads them, and its sea sides, rather than generating them again.
   */
  const madeRims = root.createMutable(d.arrayOf(d.vec2f, AWAKE * 4 * SIDE));
  /** A bit for each map cell whose word an edit laid this frame, for `lookRuns` to give its look. */
  const relooks = root.createMutable(d.arrayOf(d.atomic(d.u32), (LEVELS * SPAN * SPAN) / 32));
  const bedding = bedJobs.as('uniform');
  const settleJobs = root.createBuffer(d.arrayOf(SettleJob, SETTLES)).$usage('storage');
  const settleJob = settleJobs.as('readonly');
  const lakeJobs = root.createBuffer(d.arrayOf(LakeJob, LAKE_TILES)).$usage('storage');
  const lakeJob = lakeJobs.as('readonly');
  /** The corners of the blocks of generated columns a survey reads this frame, and what it read. */
  const surveyBlocks = root.createUniform(d.arrayOf(d.vec4i, SURVEYS));
  const surveyed = root.createMutable(d.arrayOf(d.u32, SURVEYS * SURVEYED * SURVEYED));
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
      const column = (id.x >>> 2) + ACROSS * (id.y >>> SIDE_SHIFT);
      const brick = table.$.bricks[column + ACROSS * ACROSS * (id.z >>> SIDE_SHIFT)];
      const opening = table.$.opens[column];
      if (brick.y === 0 && brick.x === IDENTITY && opening === SHUT) return;
      const word = id.x + ROW * (id.y + VOLUME * id.z);
      const y = d.u32(where.$.floor + d.i32(id.z));
      let packed = cells.$.voxels[word];
      for (let c = d.u32(0); c < 4; c++) {
        const local = d.vec3u((id.x & 3) * 4 + c, id.z & (SIDE - 1), id.y & (SIDE - 1));
        let kind = kindInWord(packed, c);
        if (opening !== SHUT && y >= openFrom(opening, local.x + SIDE * local.z)) kind = Kind.air;
        kind = applied(ruleIn(brick, local), kind);
        packed = withKindInWord(packed, c, kind);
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
  /**
   * Whether the columns from `corner`, `size` a side, lie inside level 0's map short of its edge
   * columns, which shape against themselves: there `landAt` holds what the generator and shaping
   * give, and a kernel reads it in place of calling the generator.
   */
  const inBase = (corner: d.v2i, size: number) => {
    'use gpu';
    const at = corner - where.$.levels[0].xy;
    return std.all(std.ge(at, d.vec2i(1))) && std.all(std.lt(at + size, d.vec2i(SPAN - 1)));
  };
  /**
   * The `n`th cell of a cell's neighbourhood: its neighbours by x then z, then the cell itself.
   * A kernel generates every column it needs, the neighbourhood's among them, from one call of
   * the generator in a loop: compilers inline each call, and the generator is the most of a kernel.
   */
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
    for (let y = std.max(ground, d.i32(deriving.$[job + DERIVE.top])) - 1; y >= -1; y--) {
      // From `y` down to `low` the cells are all solid or all air, of `upper` kind at the top and
      // `lower` at the bottom; under the bottom, air ends the last run
      let low = y;
      let solid = false;
      let upper = d.u32(0);
      let lower = d.u32(0);
      if (y >= 0) {
        const entry = job + DERIVE.bricks + d.u32(y >> SIDE_SHIFT) * 2;
        const brick = d.vec2u(deriving.$[entry], deriving.$[entry + 1]);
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
          const rule = ruleIn(brick, d.vec3u(local.x, d.u32(y) & (SIDE - 1), local.y));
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
      const job = wid.x * DERIVE_WORDS;
      const corner = d.vec2i(d.i32(deriving.$[job + DERIVE.x]), d.i32(deriving.$[job + DERIVE.z])) * SIDE;
      const groves = std.bitShiftRight(corner, d.vec2u(3)) - 2;
      // Only a brick's rule reads the trees: a tile of no bricks passes every brick whole
      const grows = lid < 36 && deriving.$[job + DERIVE.top] !== 0;
      // Inside level 0's map the region and the groves' trunks two squares out read its base, shaped
      const based = inBase(corner - 24, SIDE + 48);
      const square = groves + d.vec2i(d.i32(lid % 6), d.i32(std.intdiv(lid, 6)));
      const trunk = trunkOf(square * GROVE);
      // The region's columns, a thread's every `COLUMNS`th, then a grove's trunk and its neighbours
      let around = Around();
      for (let step = d.u32(0); step < REGION_STEPS + 5; step++) {
        const i = lid + step * COLUMNS;
        const regional = step < REGION_STEPS;
        if (regional && i >= AROUND * AROUND) continue;
        if (!regional && !grows) break;
        const n = d.i32(step) - REGION_STEPS;
        const at = d.vec2i(d.i32(i % AROUND) - 1, d.i32(std.intdiv(i, AROUND)) - 1);
        const place = std.select(besideAt(d.vec2i(trunk), n), corner + at, regional);
        let made = d.vec2u();
        if (based) made = landAt(place);
        else made = generated(place);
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
      const opening = deriving.$[job + DERIVE.opening];
      let open = d.i32(CEILING);
      if (opening !== SHUT) open = d.i32(openFrom(opening, local.x + SIDE * local.y));
      const slot = deriving.$[job + DERIVE.slot] * COLUMNS + lid;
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
      if (lid === 0) derived.$[VERSIONS + deriving.$[job + DERIVE.slot]] = std.select(d.u32(SHUT), deriving.$[job + DERIVE.version], available);
      if (!available) {
        store.give(block);
        if (deriving.$[job + DERIVE.fresh] !== 0) {
          store.give(derived.$[LISTS + slot]);
          derived.$[LISTS + slot] = 0;
          derived.$[slot] = (pond << POND_SHIFT) | (d.u32(ground) << BASE_SHIFT) | (surface << KIND_SHIFT) | d.u32(ground);
        }
        return;
      }
      derived.$[slot] = std.select(d.u32(0), d.u32(EDITED), changed) | (pond << POND_SHIFT) | (d.u32(ground) << BASE_SHIFT) | (kind << KIND_SHIFT) | d.u32(top);
    }),
  });

  /** Where the derived column `x, z` columns into a lay job's square lies in the pool, from its list of slots `n` tiles a side, or `SHUT`. */
  const pooledIn = (list: number, n: number, x: number, z: number) => {
    'use gpu';
    const slot = listed.$[list + (z >>> SIDE_SHIFT) * n + (x >>> SIDE_SHIFT)];
    return std.select(slot * COLUMNS + (z & (SIDE - 1)) * SIDE + (x & (SIDE - 1)), SHUT, slot === SHUT);
  };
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
  /** The derived column `x, z` columns into a lay job's square, or 0 where none is. */
  const derivedIn = (list: number, n: number, x: number, z: number) => {
    'use gpu';
    const at = pooledIn(list, n, x, z);
    if (at === SHUT) return d.u32(0);
    return derived.$[at];
  };

  /** The top of the still water the generator laid over a derived column, as `columnAt` gives it, or 0. */
  const stillTop = (column: number) => {
    'use gpu';
    const base = (column >>> BASE_SHIFT) & HEIGHT_MASK;
    const pond = (column >>> POND_SHIFT) & 0xf;
    return std.select(std.select(d.u32(0), d.u32(SEA), base < SEA), base + pond, pond > 0);
  };
  /**
   * What water lies on in a derived column at `at` in the pool: the top of its stretch that holds
   * its generated ground, or the highest top under that ground where it is dug out. A roof or a
   * deck over it is a stretch of its own; a pile built up from the ground is the same stretch.
   */
  const bedOf = (column: number, at: number) => {
    'use gpu';
    const block = derived.$[LISTS + at];
    if (block === 0) return d.f32(column & HEIGHT_MASK);
    const ground = d.i32((column >>> BASE_SHIFT) & HEIGHT_MASK);
    let bed = d.i32(0);
    const count = store.runs.$[block] & 0xffff;
    for (let i = d.u32(0); i < count; i++) {
      const run = store.runs.$[block + 1 + i];
      if (bottomOf(run) < ground) bed = topOf(run);
    }
    return d.f32(bed);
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
  /** The slot of the water of the tile `x, z` columns into a lay job's square, as `derivedIn` finds its columns'. */
  const poolIn = (list: number, n: number, x: number, z: number) => {
    'use gpu';
    return poolListed.$[list + (z >>> SIDE_SHIFT) * n + (x >>> SIDE_SHIFT)];
  };
  /** The most columns a side of a map cell whose wet spaces a lay job reads, evenly apart. */
  const SAMPLED = 8;
  /** A space under its column's ground counts this much in `wetScan`'s count, over the one every space counts. */
  const UNDER = 128;
  /** A cave whose water stands this near its roof is full. */
  const FULL = 0.05;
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
  /** The most bands of wet spaces a map cell lists. */
  const BANDS = 8;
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
        under[listed] = (found.w - count) / UNDER * 2 > count;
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
  /** Whether water over a column at `surface` is the sea's. */
  const seaAt = (surface: number) => {
    'use gpu';
    return std.abs(surface - LEVEL) < SEA_NEAR;
  };
  /** Whether still water at `surface` stands where a sea-level lake's does: at the sea's surface or drained up to `LOWERED` under it. */
  const seaBand = (surface: number) => {
    'use gpu';
    return surface > LEVEL - LOWERED && surface < LEVEL + SEA_NEAR;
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
    return seaBand(d.f32((column >>> BASE_SHIFT) & HEIGHT_MASK) + rest) || (settled.at(std.bitShiftRight(place, d.vec2u(SIDE_SHIFT))).state & SETTLE.plane) !== 0;
  };

  /** A tile's cells at level 1, the most a lay job reduces. */
  const MOST = (SIDE / 2) * (SIDE / 2);
  const counted = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const summed = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const stood = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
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
  /** Of a wider cell's columns, how many lie in touched tiles. */
  const seen = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  /** Of a wider cell's columns in touched tiles, the one whose height is nearest its laid ground: how far, shifted 16 up, and its place in the cell. */
  const groundColumns = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  /** Each wider cell's ground as it is laid, and the column it takes, `KEEPS` where it keeps its own. */
  const KEEPS = 0xffffffff;
  const groundsOf = tgpu.workgroupVar(d.arrayOf(d.f32, MOST));
  const laidColumns = tgpu.workgroupVar(d.arrayOf(d.u32, MOST));
  /**
   * Lays derived columns over a level's map, a workgroup to a tile, or to a cell wider than a tile: level 0 takes each edited column as it is. A wider cell most of whose columns
   * were edited, as a crater's are, takes their mean height whole; one they lowered by half a cell
   * or more on the whole sinks by that much from the height they stood at; one with columns built
   * up rises to the tallest of them; any other is left as it is. Each carries the kind of the
   * edited column nearest its height, the tallest first, then the first by z and x. Its water is
   * the water of the body its ground belongs to: that of its column whose height is nearest the
   * ground it is laid at, the first by z and x, so a cell over a brink or a wall holds the water on
   * its own side of the step, or none.
   */
  const lay = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      const job = laying.$[wid.x];
      const level = d.u32(job.x) & (WATER_ONLY - 1);
      const landed = (d.u32(job.x) & WATER_ONLY) === 0;
      const least = job.yz;
      const list = d.u32(job.w);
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
        if (column !== 0 && std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(SPAN)))) {
          const at = d.u32(cell.y * SPAN + cell.x);
          if (landed && (column & EDITED) !== 0) {
            map.$[at] = column & 0xffff;
            std.atomicOr(relooks.$[at >>> 5], d.u32(1) << (at & 31));
          }
          const bed = bedOf(column, pooled);
          const amount = waterOver(column, bed, poolListed.$[list], lid, place);
          const surface = bed + amount;
          const kind = std.select(d.u32(Water.dry), std.select(d.u32(Water.pool), d.u32(Water.sea), seaOver(column, poolListed.$[list], lid, surface, place)), amount > WET);
          map.$[WATERS + at] = waterWord(kind, surface);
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
        const base = (column >>> BASE_SHIFT) & HEIGHT_MASK;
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
        if (std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(SPAN)))) {
          const at = d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x);
          ground = d.f32(heightOf(map.$[at]));
          const mode = modes.$[lid];
          if (mode !== NONE) {
            let order = std.atomicLoad(risen.$[lid]) & 0x3fff;
            if (mode !== RISES) {
              const first = std.atomicLoad(nearest.$[lid]) & 0x7fff;
              order = std.select(first - 1, std.atomicLoad(tallest.$[lid]) & 0x3fff, first === 0);
            }
            const chosen = derivedIn(list, n, corner.x + order % side, corner.y + std.intdiv(order, side)) & 0xffff;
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
      if (std.any(std.lt(cell, d.vec2i())) || std.any(std.ge(cell, d.vec2i(SPAN)))) return;
      const at = d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x);
      // The cell's water is its ground column's; its columns in untouched tiles hold the generator's, whose column stands for them
      const place = least + d.vec2i(corner);
      const generated = columnAt(place, d.i32(side), blastedAt(d.vec2f(place) + d.f32(side) * 0.5));
      let word = stillWord(settled.still(place + d.i32(side >>> 1), generated.still), d.f32(heightOf(generated.column)));
      const key = std.atomicLoad(groundColumns.$[lid]);
      const left = side * side - std.atomicLoad(seen.$[lid]);
      if (key !== 0xffffffff && (left === 0 || d.f32(key >>> 16) <= std.abs(d.f32(heightOf(generated.column)) - groundsOf.$[lid]))) {
        const order = key & 0xffff;
        const x = corner.x + order % side;
        const z = corner.y + std.intdiv(order, side);
        const pooled = pooledIn(list, n, x, z);
        const column = derived.$[pooled];
        const pool = poolIn(list, n, x, z);
        const inTile = (z & (SIDE - 1)) * SIDE + (x & (SIDE - 1));
        const spot = least + d.vec2i(d.i32(x), d.i32(z));
        const bed = bedOf(column, pooled);
        const amount = waterOver(column, bed, pool, inTile, spot);
        const surface = bed + amount;
        const kind = std.select(d.u32(Water.dry), std.select(d.u32(Water.pool), d.u32(Water.sea), seaOver(column, pool, inTile, surface, spot)), amount > WET);
        word = waterWord(kind, surface);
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

  /** Of a bed job's tile's four sides, those whose tile has a column that is not the generator's sea, a bit each. */
  const landSides = tgpu.workgroupVar(d.atomic(d.u32));
  const bedFloors = tgpu.workgroupVar(d.arrayOf(d.f32, COLUMNS));
  /** How many spaces each of a bed job's columns has besides its ground's, and the block they go into and the one they leave. */
  const spaced = tgpu.workgroupVar(d.arrayOf(d.vec2u, COLUMNS));
  const blocked = tgpu.workgroupVar(d.vec2u);

  /**
   * Of a derived column with a list in `block`, whose generated ground is `ground`: the run its
   * ground's space stands on, -1 for none, and the ceiling over that space.
   */
  const groundRunOf = (block: number, ground: number) => {
    'use gpu';
    const count = store.runs.$[block] & 0xffff;
    let under = d.i32(-1);
    for (let i = d.u32(0); i < count; i++) if (bottomOf(store.runs.$[block + 1 + i]) < ground) under = d.i32(i);
    const next = d.u32(under + 1);
    return d.vec2f(d.f32(under), std.select(d.f32(SKY), d.f32(bottomOf(store.runs.$[block + 1 + next])), next < count));
  };

  const remapBed = remapOver({
    read: (old: d.Infer<typeof records.Column>, k: number) => {
      'use gpu';
      // Grounds are copied separately, from the old bed or the generator's rest.
      if (k === 0) return d.vec2f(-1, 0);
      if (records.windowCopy(records.atRecord(old.first, d.u32(k) - 1))) return d.vec2f(-1, 0);
      const gap = records.read(old, k);
      return d.vec2f(gap.x, gap.z);
    },
    flows: records.flows,
  }, { read: records.read, setDepth: records.setDepth, setFlows: records.setMemory });

  /**
   * Lists the spaces of a bed job's tile's columns other than their grounds' into a block of
   * records its slot keeps, a column's from the lowest up, in place of the slot's old block. Each
   * old record's water goes into the space its floor lies in now, or the lowest over it, or with
   * none, into the ground's; where `fill`, the slot is new to the tile and takes none. Where the
   * store has no room, the slot keeps its old block.
   */
  const listRecords = (slots: d.v2u, column: number, lid: number, fill: boolean, granted: number, version: number) => {
    'use gpu';
    const list = derived.$[LISTS + slots.x * COLUMNS + lid];
    const ground = d.i32((column >>> BASE_SHIFT) & HEIGHT_MASK);
    const runs = std.select(d.u32(0), store.runs.$[list] & 0xffff, list !== 0);
    let floored = d.vec2f(-1, SKY);
    if (list !== 0) floored = groundRunOf(list, ground);
    const own = runs - std.select(d.u32(0), d.u32(1), floored.x >= 0);
    spaced.$[lid] = d.vec2u(own, d.u32(floored.y < SKY));
    std.workgroupBarrier();
    if (lid === 0) {
      let total = d.u32(0);
      let roof = d.u32(0);
      for (let n = d.u32(0); n < COLUMNS; n++) {
        total += spaced.$[n].x;
        roof |= spaced.$[n].y;
      }
      const old = records.blockOf(slots.y);
      let block = d.u32(0);
      const needs = total > 0 || roof !== 0;
      const ready = derived.$[VERSIONS + slots.x] === version;
      if (ready && needs && std.max(d.u32(1), std.intdiv(total + PAGE_RECORDS - 1, PAGE_RECORDS)) <= granted) {
        block = records.store.take(std.max(total, d.u32(1)));
      }
      blocked.$ = d.vec2u(std.select(block, d.u32(SHUT), !ready || (needs && block === 0)), old);
    }
    const blocks = std.workgroupUniformLoad(blocked.$);
    const block = blocks.x;
    const old = blocks.y;
    if (block === SHUT) return false;
    let first = d.u32(0);
    for (let n = d.u32(0); n < lid; n++) first += spaced.$[n].x;
    if (block !== 0) {
      records.setEntry(block, lid, first, own, floored.y);
      let k = d.u32(0);
      for (let i = d.u32(0); i < runs && k < own; i++) {
        if (d.i32(i) === d.i32(floored.x)) continue;
        const floor = d.u32(topOf(store.runs.$[list + 1 + i]));
        const ceiling = std.select(d.u32(0xffff), d.u32(bottomOf(store.runs.$[list + 2 + i])), i + 1 < runs);
        const record = records.atRecord(records.firstIn(block, first), k);
        pools.$.words[record] = floor | (ceiling << 16);
        records.setValue(record, 1, 0);
        records.setValue(record, 2, d.f32(floor));
        records.setValue(record, 3, 1);
        records.setFlows(record, 4, d.vec4f());
        records.setFlows(record, 8, d.vec4f());
        k++;
      }
    }
    if (!fill && old !== 0) {
      const was = records.entryOf(old, lid);
      const entry = records.entryOf(block, lid);
      const depth = slots.y * COLUMNS + lid;
      const floor = bedOf(column, slots.x * COLUMNS + lid);
      remapBed(
        records.Column({ depth, first: records.firstIn(old, was.x), floor, roof: records.roofIn(was.y) }),
        records.countIn(was.y),
        records.Column({ depth, first: records.firstIn(block, entry.x), floor, roof: floored.y }),
        records.countIn(entry.y),
      );
    }
    std.workgroupBarrier();
    if (lid === 0) {
      records.publish(slots.y, block);
      if (old !== block) records.store.give(old);
    }
    return true;
  };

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
      const job = bedding.$[wid.x];
      const slots = job.slots;
      const column = derived.$[slots.x * COLUMNS + lid];
      const fill = job.fill !== 0 || pools.$.written[slots.y] === 0;
      let listing = true;
      if (job.grant.w === 0) listing = listRecords(slots, column, lid, fill, job.grant.z, job.version);
      if (!listing) {
        if (lid === 0) {
          pools.$.reports[job.grant.x] = d.vec2u(job.grant.y, BED_DEFERRED);
          if (job.index >= 0) pools.$.status[job.index].y = job.attempt << 1;
        }
        return;
      }
      const local = d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const side = lid >>> SIDE_SHIFT;
      const k = d.i32(lid & (SIDE - 1));
      let past = d.vec2i(SIDE, k);
      if (side === 1) past = d.vec2i(-1, k);
      if (side === 2) past = d.vec2i(k, SIDE);
      if (side === 3) past = d.vec2i(k, -1);
      const cell = job.tile * SIDE + past;
      // The generated columns it reads, from one call of the generator or from level 0's base: its
      // cell's still water, the cells of the four tiles beside it, and a rim cell's, whose height
      // shaping keeps. Each 32 threads take a side's 32 cells a round, a side a round, and pass over
      // a side found to hold land. Last, a side wholly under the sea is open water, which gives as
      // much as is drawn, only where its ring of `OPEN` points lies under the sea too
      const based = inBase(job.tile * SIDE - SIDE, 3 * SIDE);
      let still = d.u32(0);
      let rimmed = d.vec2u();
      for (let n = 0; n < 7; n++) {
        if (n === 0 && !fill) continue;
        if (n > 0 && (job.index < 0 || job.known !== 0)) break;
        if (n === 5 && lid >= 4 * SIDE) break;
        if (n === 6 && lid >= 4 * OPEN.samples) break;
        const round = d.u32(std.clamp(n - 1, 0, 3));
        const way = std.select(((lid >>> 5) + round) & 3, std.intdiv(lid, OPEN.samples), n === 6);
        if (n > 1 && n !== 5 && ((std.atomicLoad(landSides.$) >>> way) & 1) !== 0) continue;
        const at = (lid & 31) + 32 * ((lid >>> 7) + 2 * round);
        const beside = (job.tile + SIDES.$[way]) * SIDE + d.vec2i(d.i32(at & (SIDE - 1)), d.i32(at >>> SIDE_SHIFT));
        const ring = n === 6;
        const place = std.select(std.select(std.select(cell, beside, n < 5), job.tile * SIDE + local, n === 0), openCellOf(job.tile + SIDES.$[way], lid % OPEN.samples), ring);
        let made = d.vec2u();
        // The tile's own still and its rim cell read level 0's base where it holds them, the sides
        // the generator; either way a settled tile's record stands in for the generator's water
        if (based && (n === 0 || n === 5)) made = landAt(place);
        else {
          const found = columnAt(place, std.select(d.i32(1), d.i32(OPEN.spacing), ring), std.select(blastedAt(d.vec2f(place) + 0.5), UNBLASTED, ring));
          made = d.vec2u(found.column, std.select(settled.still(place, found.still), found.still, ring));
        }
        if (n === 0) still = made.y;
        else if (n !== 5) {
          if (!seaColumn(made.x, made.y)) std.atomicOr(landSides.$, d.u32(1) << way);
        } else rimmed = d.vec2u(made);
      }
      if (fill) {
        // The window's rest: the generator's still surface over the shaped land as it was. While the
        // window holds the tile nothing reads this water, neither the far draw, which leaves cells
        // in the window out, nor the wake rule, which reads the window's own columns there; the
        // window's hand-over as the tile leaves writes over it
        const rest = std.select(d.f32(0), std.max(stillOf(still) - d.f32((column >>> BASE_SHIFT) & HEIGHT_MASK), 0), still > 0);
        pools.$.depths[slots.y * COLUMNS + lid] = rest;
        pools.$.depths[RESTS + slots.y * COLUMNS + lid] = rest;
      }
      const floor = bedOf(column, slots.x * COLUMNS + lid);
      const index = d.u32(job.index);
      bedFloors.$[lid] = floor;
      if (job.index >= 0) beds.$[index * COLUMNS + lid] = floor;
      std.workgroupBarrier();
      if ((lid & 1) === 0) {
        pools.$.floors[(slots.y * COLUMNS + lid) >>> 1] = packFloors(floor, bedFloors.$[lid + 1]);
      }
      if (lid === 0) {
        pools.$.written[slots.y] = 1;
        pools.$.geometry[slots.y] = job.version;
        pools.$.reports[job.grant.x] = d.vec2u(job.grant.y, BED_PUBLISHED);
      }
      if (job.index < 0) return;
      if (lid === 0) {
        if (job.known === 0) seaTiles.$[index] = ~std.atomicLoad(landSides.$) & 15;
        pools.$.status[index] = d.vec2u(job.generation, (job.attempt << 1) | 1);
      }
      if (lid >= 4 * SIDE) return;
      const rim = index * 4 * SIDE + lid;
      if (job.known === 0) {
        madeRims.$[rim] = d.vec2f(d.f32(heightOf(rimmed.x)), std.select(-1, stillOf(rimmed.y), rimmed.y > 0));
      }
      let height = madeRims.$[rim].x;
      // An edited tile past the side is judged by its derived bed, awake or asleep
      const near = job.neighbours[side];
      if (near !== SHUT) {
        const there = ((past.y + SIDE) & (SIDE - 1)) * SIDE + ((past.x + SIDE) & (SIDE - 1));
        const at = d.u32(near) * COLUMNS + d.u32(there);
        height = bedOf(derived.$[at], at);
      }
      rims.$[rim] = d.vec2f(height, std.max(madeRims.$[rim].y, height));
    }),
  });

  /**
   * Of a settling tile's wet columns: their surfaces summed in 64ths, how many there are, their
   * water summed in 64ths, and whether any one's rest stands where a sea-level lake's does; then all its
   * water in `BANKED.joins` units.
   */
  const settledSums = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), 5));
  /**
   * Keeps the record of a tile whose water settled to one level, a workgroup to a tile: the mean
   * surface of its wet columns, over the ground its last awake index's beds hold, and the water it
   * holds. It draws as the sea where its rest, or the record it had, did and it stands within
   * `LOWERED` under the sea's surface. Level 0's still surfaces take the level, for the beds and
   * the window to read.
   */
  const settle = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      const job = SettleJob(settleJob.$[wid.x]);
      const water = pools.$.depths[job.slot * COLUMNS + lid];
      const ground = beds.$[job.index * COLUMNS + lid];
      const place = job.tile * SIDE + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      // Another body's columns stand at the generator's water, which the lake neither banks nor draws
      const other = settled.outsideOf(job.lake, place);
      if (job.lake !== 0 && !other) std.atomicAdd(settledSums.$[4], d.u32(water * BANKED.joins + 0.5));
      if (water > WET) {
        std.atomicAdd(settledSums.$[0], d.u32((ground + water) * 64 + 0.5));
        std.atomicAdd(settledSums.$[1], 1);
        std.atomicAdd(settledSums.$[2], d.u32(water * 64 + 0.5));
        const rest = pools.$.depths[RESTS + job.slot * COLUMNS + lid];
        if (rest > WET && seaBand(ground + rest)) std.atomicOr(settledSums.$[3], 1);
      }
      std.workgroupBarrier();
      const wet = std.atomicLoad(settledSums.$[1]);
      const lake = job.lake !== 0;
      const level = std.select(std.select(d.f32(0), d.f32(std.atomicLoad(settledSums.$[0])) / 64 / d.f32(std.max(wet, 1)), wet > 0), job.level, lake);
      const had = TileWater(pools.$.settled[job.entry]);
      const sea = lake || std.atomicLoad(settledSums.$[3]) !== 0 || (had.key === job.key && (had.state & SETTLE.plane) !== 0);
      const plane = (wet > 0 || lake) && sea && seaBand(level);
      if (lid === 0) {
        pools.$.settled[job.entry] = TileWater({
          key: job.key,
          level,
          volume: d.f32(std.atomicLoad(settledSums.$[2])) / 64,
          state: d.u32(SETTLE.settled) | std.select(d.u32(0), d.u32(SETTLE.plane), plane) | std.select(d.u32(0), d.u32(SETTLE.lake), lake),
          lake: job.lake,
        });
        if (lake) std.atomicAdd(pools.$.banked[1], std.atomicLoad(settledSums.$[4]));
      }
      const at = place - where.$.levels[0].xy;
      if (!other && std.all(std.ge(at, d.vec2i())) && std.all(std.lt(at, d.vec2i(SPAN)))) {
        const cell = d.u32(at.y * SPAN + at.x);
        const top = settledTop(level, plane);
        stillMap.$[cell] = top;
        // Level 0's lays write only edited columns, so its words take the record here, as the fill would
        map.$[WATERS + cell] = stillWord(top, d.f32(heightOf(map.$[cell])));
      }
    }),
  });

  /**
   * Gives the tiles a lake's reservoir owns the levels their jobs give, a workgroup to a tile: their
   * records, for the beds, the window, the lays and the far water to read.
   */
  const drawLake = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      const job = LakeJob(lakeJob.$[wid.x]);
      const level = job.level;
      const plane = seaBand(level);
      if (lid === 0) {
        const had = TileWater(pools.$.settled[job.entry]);
        pools.$.settled[job.entry] = TileWater({
          key: job.key,
          level,
          volume: std.select(d.f32(0), had.volume, had.key === job.key),
          state: d.u32(SETTLE.settled | SETTLE.lake) | std.select(d.u32(0), d.u32(SETTLE.plane), plane) | (job.sides << SIDES_SHIFT),
          lake: job.lake,
        });
      }
    }),
  });
  /**
   * Gives the tiles of `drawLake`'s jobs level 0's still surfaces and water words, a workgroup to a
   * tile, once every record is written: each column's from the records about it, as `settled.still`
   * blends them, so the jobs' neighbours meet them at their edges. Another body's columns keep the
   * generator's water the fill gave them.
   */
  const drawLakeCells = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      const job = LakeJob(lakeJob.$[wid.x]);
      const place = job.tile * SIDE + d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const at = place - where.$.levels[0].xy;
      if (!settled.outsideOf(job.lake, place) && std.all(std.ge(at, d.vec2i())) && std.all(std.lt(at, d.vec2i(SPAN)))) {
        const cell = d.u32(at.y * SPAN + at.x);
        const top = settled.still(place, d.u32(0));
        stillMap.$[cell] = top;
        // Level 0's lays write only edited columns, so its words take the record here, as the fill would
        map.$[WATERS + cell] = stillWord(top, d.f32(heightOf(map.$[cell])));
      }
    }),
  });

  /** Reads the generator's columns over a survey's blocks, a workgroup to 64 columns, for a lake to find its extent. */
  const survey = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= SURVEYS * SURVEYED * SURVEYED) return;
      const n = id.x % (SURVEYED * SURVEYED);
      const place = surveyBlocks.$[std.intdiv(id.x, SURVEYED * SURVEYED)].xy + d.vec2i(d.i32(n % SURVEYED), d.i32(std.intdiv(n, SURVEYED)));
      const made = columnAt(place, 1, blastedAt(d.vec2f(place) + 0.5));
      surveyed.$[id.x] = d.u32(heightOf(made.column)) | std.select(d.u32(0), d.u32(SEA_STILL), made.still === SEA);
    }),
  });

  /** Of each cell a lay job reduces: how many of its columns are solid where its sweep stands, and the next height any of them changes at. */
  const covered = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  const changes = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  /** The height its sweep stands at, or -1 once it is done, and whether any of its columns has a list. */
  const standing = tgpu.workgroupVar(d.arrayOf(d.i32, MOST));
  const holding = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  /** How many of its columns a cell wider than a tile takes as generated. */
  const generatedCount = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST));
  /**
   * The band it measures this step, from x up to y between the open stretches from z and from w, or
   * x of -1; the sums of its columns' tops and bottoms there and their count; and the votes of their
   * kinds, its top's in the first 16 words and its underside's in the next, two kinds a word.
   */
  const measured = tgpu.workgroupVar(d.arrayOf(d.vec4i, MOST));
  const sums = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST * 3));
  const votes = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MOST * 32));
  /** Whether any cell's sweep goes on, whether any list found no block, and the generated column under a cell wider than a tile. */
  const going = tgpu.workgroupVar(d.atomic(d.u32));
  const short = tgpu.workgroupVar(d.atomic(d.u32));
  const generatedWord = tgpu.workgroupVar(d.u32);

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
  /** The heights of a map cell's four neighbours, as `lookOf` takes them. */
  const heightsAround = (level: number, cell: d.v2i) => {
    'use gpu';
    const around = d.vec4i();
    for (let n = 0; n < 4; n++) {
      const side = d.vec2i(std.select(d.i32(0), 2 * (n & 1) - 1, n < 2), std.select(2 * (n & 1) - 1, d.i32(0), n < 2));
      const near = std.clamp(cell + side, d.vec2i(), d.vec2i(SPAN - 1));
      around[n] = heightOf(map.$[d.u32((d.i32(level) * SPAN + near.y) * SPAN + near.x)]);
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
    const at = d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x);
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
    const at = d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x);
    const word = map.$[at];
    looks.$[at].y = packLook(lookOf(looks.$[at].x, kindOf(word), heightOf(word), heightsAround(level, cell), d.f32(d.i32(1) << level))).y;
  };
  const relooked = (at: number) => {
    'use gpu';
    return ((std.atomicLoad(relooks.$[at >>> 5]) >>> (at & 31)) & 1) !== 0;
  };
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
      const job = laying.$[wid.x];
      if ((d.u32(job.x) & WATER_ONLY) !== 0) return;
      const level = d.u32(job.x);
      const least = job.yz;
      const list = d.u32(job.w);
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
        const inside = std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(SPAN)));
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
          const at = d.u32(cell.y * SPAN + cell.x);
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
      const inside = std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(SPAN)));
      if (lid === 0 && level > 4) generatedWord.$ = columnAt(least, d.i32(side), blastedAt(d.vec2f(least) + d.f32(side) * 0.5)).column;
      const coarse = level > 4;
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
      const at = d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x);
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
      const job = laying.$[wid.x];
      if ((d.u32(job.x) & WATER_ONLY) !== 0) return;
      const level = d.u32(job.x);
      const across = (d.u32(1) << std.max(d.u32(SIDE_SHIFT), level)) >>> level;
      if (lid >= across * across) return;
      const corner = d.vec2u(lid % across, std.intdiv(lid, across)) * (d.u32(1) << level);
      const cell = std.bitShiftRight(job.yz + d.vec2i(corner) - where.$.levels[level].xy, d.vec2u(level));
      if (std.any(std.lt(cell, d.vec2i())) || std.any(std.ge(cell, d.vec2i(SPAN)))) return;
      const at = d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x);
      const edited = relooked(at);
      if (store.runs.$[HANDLES + at] !== 0 || edited) lookCell(level, cell, edited);
      if (!edited) return;
      // The neighbours' slopes turn to the edited height, the cells no edit laid alone
      for (let n = 0; n < 4; n++) {
        const near = cell + d.vec2i(std.select(d.i32(0), 2 * (n & 1) - 1, n < 2), std.select(2 * (n & 1) - 1, d.i32(0), n < 2));
        if (std.any(std.lt(near, d.vec2i())) || std.any(std.ge(near, d.vec2i(SPAN)))) continue;
        const there = d.u32((d.i32(level) * SPAN + near.y) * SPAN + near.x);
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
      const job = laying.$[wid.x];
      if ((d.u32(job.x) & WATER_ONLY) !== 0) return;
      const level = d.u32(job.x);
      const across = (d.u32(1) << std.max(d.u32(SIDE_SHIFT), level)) >>> level;
      if (lid >= across * across) return;
      const corner = d.vec2u(lid % across, std.intdiv(lid, across)) * (d.u32(1) << level);
      const cell = std.bitShiftRight(job.yz + d.vec2i(corner) - where.$.levels[level].xy, d.vec2u(level));
      if (std.any(std.lt(cell, d.vec2i())) || std.any(std.ge(cell, d.vec2i(SPAN)))) return;
      const at = d.u32((d.i32(level) * SPAN + cell.y) * SPAN + cell.x);
      std.atomicAnd(relooks.$[at >>> 5], ~(d.u32(1) << (at & 31)));
    }),
  });

  /** The store's counters: run lists that found no block, which keep their last state. */
  const heaped = readback.create(root, store.heap, { bytes: true, hz: 2, decode: (bytes) => new Uint32Array(bytes.slice(0)) });
  /** Surveys asked for and not yet dispatched, the blocks of the one dispatched this frame, and what reads it back. */
  const surveys: { blocks: readonly (readonly [number, number])[]; resolve: (columns: Uint32Array) => void; reject: (error: unknown) => void }[] = [];
  let surveying = 0;
  const surveyReader = readback.create(root, surveyed.buffer, { bytes: true, staging: 1, decode: (bytes) => new Uint32Array(bytes.slice(0)) });
  type Mirror = { corner: Int32Array; voxels: Uint8Array };
  // The adopted volume and the newest completed copy may be different. A late copy can replace neither
  const mirrors: Mirror[] = Array.from({ length: 3 }, () => ({
    corner: new Int32Array(3),
    voxels: new Uint8Array(VOLUME * VOLUME * STOREYS),
  }));
  let adopted: Mirror | undefined;
  const generatedVoxels = new Uint8Array(VOLUME * VOLUME * STOREYS);
  const generatedFrames = new Set<number>();
  const mirror = readback.create(root, volume, {
    bytes: true,
    staging: 2,
    decode(bytes): Mirror {
      const latest = mirror.latest;
      const slot = mirrors.find((copy) => copy !== adopted && copy !== latest)!;
      slot.corner.set(new Int32Array(bytes, 0, 3));
      slot.voxels.set(new Uint8Array(bytes, 16));
      return slot;
    },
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
  /** Starts a new life of the cache, which every brick and job enters anew. */
  function renew() {
    life++;
    used = 0;
    free.clear();
    stats.lives++;
  }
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
  function enterDerive(n: number, key: number, tile: Tile | undefined, slot: number) {
    const at = n * DERIVE_WORDS;
    const [bx, bz] = placeOf(key);
    deriveWords[at + DERIVE.x] = bx >>> 0;
    deriveWords[at + DERIVE.z] = bz >>> 0;
    deriveWords[at + DERIVE.slot] = slot;
    if (!enterOpening(deriveWords, at + DERIVE.opening, tile)) return false;
    let top = 0;
    for (let by = 0; by < STACK; by++) {
      const entry = at + DERIVE.bricks + by * 2;
      if (!enter(deriveWords, entry, tile?.bricks[by])) return false;
      if (deriveWords[entry] !== IDENTITY || deriveWords[entry + 1] !== 0) top = (by + 1) * SIDE;
    }
    deriveWords[at + DERIVE.top] = top;
    deriveWords[at + DERIVE.fresh] = Number(slots.get(key)!.fresh);
    deriveWords[at + DERIVE.version] = tile?.edits ?? 0;
    return true;
  }

  /** Each tile's slot in the pool, the tile in each slot, the frame each slot was last read in, and the slot to look at next for one to take. */
  const slots = new Map<number, Pooled>();
  const owners = new Array<number | undefined>(pooled);
  const read = new Int32Array(pooled).fill(-1);
  let hand = 0;
  let frame = 0;
  /** The tiles kept by chunk of `CHUNK` tiles a side, to find those in a strip without passing over the rest. */
  const CHUNK = 8;
  const chunks = new Map<number, number[]>();
  const chunked = new Set<number>();
  const { leases } = water;
  const watered = new Set<number>();
  /** Each settled tile's entry in the pools' records by key, the entries taken, and the tiles to settle at the next upload and those it uploaded. */
  const settledAt = new Map<number, number>();
  const entryTaken = new Uint8Array(SETTLED_ENTRIES);
  let settles: { slot: number; index: number; entry: number; key: number; bx: number; bz: number; lake: boolean }[] = [];
  let settling: typeof settles = [];
  const settleWords = new Uint32Array(SETTLES * SETTLE_WORDS);
  const settleLevels = new Float32Array(settleWords.buffer);
  const SETTLE_LEVEL = d.memoryLayoutOf(SettleJob, (job) => job.level).offset / 4;
  /** The lake whose reservoir owns tiles, the tiles' jobs and how many the next apply gives the lake's level. */
  let lake: Lake | undefined;
  const LAKE_WORDS = d.sizeOf(LakeJob) / 4;
  const lakeWords = new Int32Array(LAKE_TILES * LAKE_WORDS);
  const lakeLevels = new Float32Array(lakeWords.buffer);
  const LAKE_LEVEL = d.memoryLayoutOf(LakeJob, (job) => job.level).offset / 4;
  const LAKE_SIDES = d.memoryLayoutOf(LakeJob, (job) => job.sides).offset / 4;
  const LAKE_WORD = d.memoryLayoutOf(LakeJob, (job) => job.lake).offset / 4;
  let drawing = 0;
  /** The lake word, as `TileWater.lake`, of each of the lake's tiles that holds another body's water. */
  const masked = new Map<number, number>();
  const lakeWordOf = (key: number) => masked.get(key) ?? 1;
  /** The entry of the tile `bx, bz` in the settled tiles' table, taking one if it has none, or -1 where its probes are full. */
  const entryFor = (bx: number, bz: number) => {
    const record = settledKeyOf(bx, bz) >>> 0;
    let entry = settledAt.get(record);
    if (entry !== undefined) return entry;
    let at = settledEntryOf(bx, bz);
    for (let n = 0; n < SETTLED_PROBES && entryTaken[at]; n++) at = (at + 1) & (SETTLED_ENTRIES - 1);
    if (entryTaken[at]) return -1;
    entryTaken[at] = 1;
    settledAt.set(record, at);
    return at;
  };
  /** Keeps a tile in the chunks `tilesWithin` passes over. */
  function indexTile(key: number) {
    if (chunked.has(key)) return;
    chunked.add(key);
    const [bx, bz] = placeOf(key);
    const chunk = tileKey(Math.floor(bx / CHUNK), Math.floor(bz / CHUNK));
    if (!chunks.has(chunk)) chunks.set(chunk, []);
    chunks.get(chunk)!.push(key);
  }
  /** The awake tiles to bed by index, each one's key; those bedded this frame; the tiles edited. */
  const bedQueue = new Map<number, { key: number; generation: number; attempt: number }>();
  const standalone = new Set<number>();
  const rederive = new Set<number>();
  let bedded: [number, number, number, number][] = [];
  let edited: number[] = [];
  /** Whether any column was ever derived, so blocks may wait to be recycled. */
  let listing = false;
  const bedWords = new Int32Array(BEDS * BED_WORDS);
  function claimWater(key: number) {
    const lease = leases.at(key) ?? (leases.free > WINDOW_TILES ? leases.transition(key, { kind: 'claim', window: false }) : undefined);
    if (lease) indexTile(key);
    return lease;
  }

  const tileOf = (key: number) => blocks.bricks.tiles.get(key);
  water.admissions.setLookup(tileOf);
  /** The places to lay that waited for the pool or the job lists last frame. */
  let waiting: Lay[] = [];
  /** The columns edited since the levels from `COARSE` last laid, and the frame the first was. */
  const unlaid = [Infinity, Infinity, -Infinity, -Infinity];
  let heldSince = Infinity;
  /** The tiles to derive and places to lay this frame. */
  let pending = { derives: 0, lays: 0, beds: 0 };
  /** The kernels that derive, bed and lay, which `later` compiles after the first frames. */
  const editRow = row('edits', { required: true });
  /** Whether uploads before then left bricks' changes for the first upload after. */
  let postponed = false;
  /** The editor's reader of the bricks' journal, and the tiles its deltas changed that the next laying upload takes. */
  const journal = blocks.bricks.reader();
  /** The revision of the bricks every level's map has had laid over it, as of the last upload. */
  let laid = 0;
  const changedTiles = new Set<number>();

  const tileAt: [number, number] = [0, 0];
  /** The tiles kept from `x0, z0` up to `x1, z1` in columns, by key. */
  function tilesWithin(x0: number, z0: number, x1: number, z1: number, visit: (key: number, bx: number, bz: number) => void) {
    const reach = CHUNK * SIDE;
    for (let cz = Math.floor(z0 / reach); cz * reach < z1; cz++) {
      for (let cx = Math.floor(x0 / reach); cx * reach < x1; cx++) {
        const chunk = chunks.get(tileKey(cx, cz));
        if (!chunk) continue;
        for (const key of chunk) {
          placeOf(key, tileAt);
          const bx = tileAt[0];
          const bz = tileAt[1];
          if (bx * SIDE < x1 && bz * SIDE < z1 && (bx + 1) * SIDE > x0 && (bz + 1) * SIDE > z0) visit(key, bx, bz);
        }
      }
    }
  }

  /** A slot holding `tile`'s columns as they now are, deriving them into one first if needed: -1 when the frame has no slot or job left. */
  function slotOf(key: number, tile: Tile | undefined, derives: [number, Tile | undefined, number][]) {
    let entry = slots.get(key);
    const edits = tile?.edits ?? 0;
    if (entry && entry.edits === edits) {
      read[entry.slot] = frame;
      return entry.slot;
    }
    if (derives.length === DERIVES) return -1;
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
    derives.push([key, tile, entry.slot]);
    return entry.slot;
  }

  return {
    get listing() {
      return listing;
    },

    take() {
      bedded = [];
      edited = [];
      water.receiveBeds((key, status) => {
        if (status !== BED_DEFERRED) return;
        const slot = slots.get(key);
        if (slot) slot.edits = -1;
        rederive.add(key);
        if (!leases.awakeAt(key)) standalone.add(key);
      });
      const taken = mirror.take();
      if (taken) {
        if (generatedFrames.has(mirror.latestFrame)) {
          generatedVoxels.set(taken.voxels);
          water.admissions.setVoxels({ x: taken.corner[0]!, y: taken.corner[2]!, z: taken.corner[1]!, voxels: generatedVoxels });
        }
        for (const index of generatedFrames) if (index <= mirror.latestFrame) generatedFrames.delete(index);
        blocks.adopt(taken.voxels, taken.corner[0]!, taken.corner[2]!, taken.corner[1]!);
        adopted = taken;
      }
    },

    get laid() {
      return laid;
    },

    changed: () => journal.pending || (editRow.ready && (postponed || waiting.length > 0 || watered.size > 0 || bedQueue.size > 0 || standalone.size > 0 || water.hasRetired || settles.length > 0 || surveys.length > 0 || lake?.wanted !== undefined)),

    upload(origins, kept, redone, floor, moved, shifted, counts) {
      frame++;
      const corner = [origins[0]!.x + MARGIN, floor, origins[0]!.y + MARGIN] as const;
      const patched = blocks.patches(journal, corner, editWords, changedTiles);
      const landed = patched.landed;
      counts.refill = shifted || landed;
      counts.landed = landed;

      // The places to lay: those waiting, every tile's over the columns that fill again around the
      // tiles changed, with one more each way for shaping, and those the levels that moved fill again
      const places = new Map<number, Lay>();
      const add = (level: number, bx: number, bz: number, water = false) => {
        const side = Math.max(SIDE, 1 << level);
        const [x, z] = [Math.floor((bx * SIDE) / side) * side, Math.floor((bz * SIDE) / side) * side];
        const key = tileKey(x / SIDE, z / SIDE) * LEVELS + level;
        places.set(key, { level, x, z, water: water && (places.get(key)?.water ?? true) });
      };
      for (const key of rederive) for (let level = 0; level < LEVELS; level++) add(level, ...placeOf(key));
      rederive.clear();
      for (const place of waiting) places.set(tileKey(place.x / SIDE, place.z / SIDE) * LEVELS + place.level, place);
      /** Each level that moved fills its map anew, but for the columns it keeps. */
      const addMoved = () => {
        for (let level = 0; level < LEVELS; level++) {
          if (((moved >> level) & 1) === 0) continue;
          const [origin, keep] = [origins[level]!, kept[level]!];
          const [x0, z0] = [origin.x, origin.y];
          const [x1, z1] = [x0 + (SPAN << level), z0 + (SPAN << level)];
          const visit = (_key: number, bx: number, bz: number) => add(level, bx, bz);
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
      };
      const takeEdits = () => {
        const editCount = patched.words;
        counts.edits = counts.refill ? 0 : editCount;
        if (counts.edits) edits.write(editWords.buffer.slice(0, editCount * 12), { endOffset: editCount * 12 });
      };
      // Until the kernels that lay compile, edits go into the volume, and the tiles they change,
      // those to bed and the places the moves fill wait for them
      if (!editRow.ready) {
        // A refill takes the bricks again, in a new life of the cache when this one is full
        const bricks = corner.map((along) => along / SIDE) as [number, number, number];
        if (counts.refill && !tabulate(...bricks)) {
          renew();
          tabulate(...bricks);
        }
        addMoved();
        waiting = [...places.values()];
        for (const redo of redone) redo.x = redo.y = redo.z = redo.w = 0;
        pending = { derives: 0, lays: 0, beds: 0 };
        takeEdits();
        counts.patches = counts.laid = 0;
        counts.strips.fill(0);
        counts.touched.fill(0);
        postponed = true;
        return;
      }
      postponed = false;
      const changed = [Infinity, Infinity, -Infinity, -Infinity];
      edited = [...changedTiles];
      changedTiles.clear();
      for (const key of edited) {
        const [bx, bz] = placeOf(key);
        indexTile(key);
        changed.splice(0, 4, Math.min(changed[0]!, bx * SIDE), Math.min(changed[1]!, bz * SIDE), Math.max(changed[2]!, (bx + 1) * SIDE), Math.max(changed[3]!, (bz + 1) * SIDE));
      }
      let changes = 0;
      if (changed[0]! < changed[2]!) {
        unlaid.splice(0, 4, Math.min(unlaid[0]!, changed[0]!), Math.min(unlaid[1]!, changed[1]!), Math.max(unlaid[2]!, changed[2]!), Math.max(unlaid[3]!, changed[3]!));
        heldSince = Math.min(heldSince, frame);
      }
      const holding = blocks.working && frame - heldSince < HELD;
      const coarse = holding ? [Infinity, Infinity, -Infinity, -Infinity] : unlaid.splice(0, 4, Infinity, Infinity, -Infinity, -Infinity);
      if (!holding) heldSince = Infinity;
      for (let level = 0; level < LEVELS; level++) {
        const [origin, redo] = [origins[level]!, redone[level]!];
        const cellOf = (along: number, from: number, round: (n: number) => number, out: number) =>
          Math.min(Math.max(round((along - from) / (1 << level)) + out, 0), SPAN);
        const rect = level < COARSE ? changed : coarse;
        redo.x = cellOf(rect[0]!, origin.x, Math.floor, -1);
        redo.y = cellOf(rect[1]!, origin.y, Math.floor, -1);
        redo.z = cellOf(rect[2]!, origin.x, Math.ceil, 1);
        redo.w = cellOf(rect[3]!, origin.y, Math.ceil, 1);
        if (!(redo.x < redo.z && redo.y < redo.w)) {
          redo.x = redo.y = redo.z = redo.w = 0;
          continue;
        }
        const visit = (_key: number, bx: number, bz: number) => {
          add(level, bx, bz);
          changes++;
        };
        tilesWithin(origin.x + (redo.x << level), origin.y + (redo.y << level), origin.x + (redo.z << level), origin.y + (redo.w << level), visit);
      }
      // A tile whose water changed lays again over the land as it is
      for (const key of watered) for (let level = 0; level < LEVELS; level++) add(level, ...placeOf(key), true);
      addMoved();

      // An edited tile whose water is still the generator's takes it into its slot from the land
      // before the edit, in the bed pass ahead of the lays that lay the edit; one whose slot holds
      // its own lists its records again
      const derives: [number, Tile | undefined, number][] = [];
      const bedding: [number, number, number, number[], boolean, number, number][] = [];
      const fills: number[] = [];
      for (const key of edited) if (!leases.awakeAt(key)) standalone.add(key);
      if (shifted) {
        const [x, , z] = corner;
        tilesWithin(x, z, x + VOLUME, z + VOLUME, (key) => {
          if (water.sliceVersion(key) && !water.currentLayout(key) && !leases.awakeAt(key)) standalone.add(key);
        });
      }
      for (const key of standalone) {
        if (bedding.length === BEDS) break;
        const [bx, bz] = placeOf(key);
        const x = bx * SIDE;
        const z = bz * SIDE;
        const inWindow = x >= corner[0] && z >= corner[2] && x < corner[0] + VOLUME && z < corner[2] + VOLUME;
        if (leases.awakeAt(key) || (inWindow && water.groundOnly(key))) {
          standalone.delete(key);
          continue;
        }
        const claim = claimWater(key);
        if (!claim) continue;
        const slot = slotOf(key, tileOf(key), derives);
        if (slot < 0) continue;
        const fill = !claim.filled;
        bedding.push([-1, key, slot, [SHUT, SHUT, SHUT, SHUT], fill, 0, 0]);
        if (!fill) continue;
        fills.push(key);
        claim.filled = true;
      }

      // Each place with its tiles' slots, deriving the tiles that changed or left the pool
      const lays: Lay[] = [];
      let listing = 0;
      let swept = 0;
      waiting = [];
      for (const place of places.values()) {
        const n = Math.max(1, (1 << place.level) / SIDE);
        const sweeps = n > 1 && !place.water ? 1 << (2 * place.level) : 0;
        if (lays.length === LAYS || listing + n * n > LISTED || (sweeps > 0 && swept > 0 && swept + sweeps > SWEPT)) {
          waiting.push(place);
          continue;
        }
        const [bx, bz] = [place.x / SIDE, place.z / SIDE];
        let fits = true;
        for (let tz = 0; tz < n && fits; tz++) {
          for (let tx = 0; tx < n && fits; tx++) {
            const key = tileKey(bx + tx, bz + tz);
            const claim = leases.at(key);
            const tile = tileOf(key);
            const slot = tile || claim?.filled ? slotOf(key, tile, derives) : SHUT;
            fits = slot !== -1;
            listWords[listing + tz * n + tx] = slot;
            poolWords[listing + tz * n + tx] = claim?.filled ? claim.slot : SHUT;
          }
        }
        if (!fits) {
          waiting.push(place);
          continue;
        }
        layWords.set([place.level | (place.water ? WATER_ONLY : 0), place.x, place.z, listing], lays.length * 4);
        lays.push(place);
        listing += n * n;
        swept += sweeps;
      }
      // With nothing left to lay, the maps hold every revision taken so far
      if (waiting.length === 0 && !holding) laid = journal.revision;

      // The awake tiles to bed, each derived as it now is
      for (const [index, { key, generation, attempt }] of bedQueue) {
        if (bedding.length === BEDS) break;
        // Two jobs on one slot in a pass would list its records over each other
        if (bedding.some((job) => job[1] === key)) continue;
        const claim = claimWater(key);
        if (!claim) {
          bedQueue.delete(index);
          continue;
        }
        const slot = slotOf(key, tileOf(key), derives);
        if (slot < 0) break;
        const [bx, bz] = placeOf(key);
        const near = SIDE_OFFSETS.map(([dx, dz]) => {
          const beside = tileKey(bx + dx, bz + dz);
          const there = tileOf(beside);
          return there || leases.at(beside) ? slotOf(beside, there, derives) : SHUT;
        });
        if (near.includes(-1)) break;
        bedding.push([index, key, slot, near, !claim.filled, generation, attempt]);
      }

      // The bricks the volume and the derive jobs read, all in one life of the cache
      const enterAll = () => {
        if (counts.refill && !tabulate(...(corner.map((along) => along / SIDE) as [number, number, number]))) return false;
        return derives.every(([key, tile, slot], n) => enterDerive(n, key, tile, slot));
      };
      if (!enterAll()) {
        renew();
        // Past what one life holds the jobs wait for the next frame's
        if (!enterAll()) {
          for (const [key] of derives) slots.get(key)!.edits = -1;
          for (const key of fills) leases.at(key)!.filled = false;
          fills.length = 0;
          waiting.push(...lays);
          derives.length = lays.length = bedding.length = 0;
          if (counts.refill) tabulate(...(corner.map((along) => along / SIDE) as [number, number, number]));
        }
      }
      if (derives.length) deriveJobs.write(deriveWords.subarray(0, derives.length * DERIVE_WORDS), { endOffset: derives.length * DERIVE_WORDS * 4 });
      for (const [key] of derives) slots.get(key)!.fresh = false;
      if (lays.length) {
        layJobs.write(layWords.subarray(0, lays.length * 4), { endOffset: lays.length * 16 });
        lists.write(listWords.subarray(0, listing), { endOffset: listing * 4 });
        poolLists.write(poolWords.subarray(0, listing), { endOffset: listing * 4 });
      }
      let bedCount = 0;
      for (const [index, key, slot, near, fill, generation, attempt] of bedding) {
        const [bx, bz] = placeOf(key);
        const leaseSlot = leases.at(key)!.slot;
        const version = tileOf(key)?.edits ?? 0;
        const x = bx * SIDE;
        const z = bz * SIDE;
        const inWindow = x >= corner[0] && z >= corner[2] && x < corner[0] + VOLUME && z < corner[2] + VOLUME;
        const grant = water.prepareBed(key, leaseSlot, version, inWindow);
        if (!grant) {
          if (index < 0 && fill) leases.at(key)!.filled = false;
          continue;
        }
        const at = bedCount++ * BED_WORDS;
        bedWords.set([bx, bz, index, Number(fill)], at);
        bedWords[at + BED_SLOTS] = slot;
        bedWords[at + BED_SLOTS + 1] = leaseSlot;
        bedWords.set(near, at + BED_NEIGHBOURS);
        bedWords[at + BED_GENERATION] = generation;
        bedWords[at + BED_ATTEMPT] = attempt;
        bedWords[at + BED_VERSION] = version;
        bedWords.set([grant.index, grant.serial, grant.pages, Number(grant.reuse)], at + BED_GRANT);
        const lease = leases.byIndex(index);
        bedWords[at + BED_KNOWN] = Number(lease?.state === 'active' && lease.key === key);
        if (index < 0) {
          standalone.delete(key);
          continue;
        }
        bedQueue.delete(index);
        bedded.push([index, key, generation, attempt]);
        // A tile the lake owned, woken, takes its record's water into its slot from the reservoir
        if (fill) lake?.leave(key);
      }
      if (bedCount) root.device.queue.writeBuffer(root.unwrap(bedJobs), 0, bedWords, 0, bedCount * BED_WORDS);
      if (surveys.length && !surveying) {
        const { blocks } = surveys[0]!;
        surveyBlocks.write(Array.from({ length: SURVEYS }, (_, n) => d.vec4i(blocks[n]?.[0] ?? 0, blocks[n]?.[1] ?? 0, 0, 0)));
        surveying = blocks.length;
      }
      // The lake's tiles take its level before those joining it this frame take theirs
      const drawn: number[] = [];
      drawing = 0;
      const wanted = lake?.wanted;
      if (lake && wanted) {
        const levels = new Map<number, number>();
        for (const [key, level] of wanted) {
          const [bx, bz] = placeOf(key);
          const entry = entryFor(bx, bz);
          if (entry < 0 || drawing === LAKE_TILES) continue;
          lakeWords.set([bx, bz, entry, settledKeyOf(bx, bz)], drawing * LAKE_WORDS);
          lakeWords[drawing * LAKE_WORDS + LAKE_SIDES] = lake.sides(key);
          lakeWords[drawing * LAKE_WORDS + LAKE_WORD] = lakeWordOf(key);
          lakeLevels[drawing++ * LAKE_WORDS + LAKE_LEVEL] = level;
          levels.set(key, level);
          drawn.push(key);
        }
        lake.redrawn(levels);
        if (drawing) root.device.queue.writeBuffer(root.unwrap(lakeJobs), 0, lakeWords, 0, drawing * LAKE_WORDS);
      }
      settling = settles;
      settles = [];
      settling.forEach(({ slot, index, entry, key, bx, bz, lake: joined }, n) => {
        const at = n * SETTLE_WORDS;
        // A tile the window took before its record was kept settles as its own water
        const joins = joined && !!lake?.owns(tileKey(bx, bz));
        settleWords.set([bx, bz, slot, index, entry, key, 0, joins ? lakeWordOf(tileKey(bx, bz)) : 0], at);
        const level = lake?.levelAt(tileKey(bx, bz)) ?? 0;
        settleLevels[at + SETTLE_LEVEL] = level;
        if (joins) lake!.dispatched(tileKey(bx, bz), level);
      });
      if (settling.length) root.device.queue.writeBuffer(root.unwrap(settleJobs), 0, settleWords, 0, settling.length * SETTLE_WORDS);
      pending = { derives: derives.length, lays: lays.length, beds: bedCount };
      stats.derived += derives.length;
      stats.laid += lays.length;

      takeEdits();
      counts.patches = changes;
      counts.laid = lays.reduce((bits, lay) => bits | (1 << lay.level), 0);
      // The rows whose words change, and two more each way, which the far water's lists read about a cell
      const strips = (level: number, from: number, to: number) => {
        const [first, last] = [Math.max(from - 2, 0) / STRIP, Math.min(to + 2, SPAN) / STRIP].map(Math.floor) as [number, number];
        for (let strip = first; strip <= Math.min(last, SPAN / STRIP - 1); strip++) counts.strips[level]! |= 1 << strip;
      };
      counts.strips.fill(0);
      // The cells each lay laid, land and water or water alone, for the faces listed over them
      counts.touched.fill(0);
      for (const lay of lays) {
        if (lay.water) continue;
        const [origin, level] = [origins[lay.level]!, lay.level];
        const across = Math.max(SIDE >> level, 1);
        const [cx, cz] = [Math.floor((lay.x - origin.x) / (1 << level)), Math.floor((lay.z - origin.y) / (1 << level))];
        const at = level * 4;
        const rect = counts.touched;
        const empty = rect[at]! >= rect[at + 2]!;
        rect[at] = empty ? cx : Math.min(rect[at]!, cx);
        rect[at + 1] = empty ? cz : Math.min(rect[at + 1]!, cz);
        rect[at + 2] = empty ? cx + across : Math.max(rect[at + 2]!, cx + across);
        rect[at + 3] = empty ? cz + across : Math.max(rect[at + 3]!, cz + across);
      }
      for (const lay of lays) strips(lay.level, Math.floor((lay.z - origins[lay.level]!.y) / (1 << lay.level)), Math.ceil((lay.z + SIDE - origins[lay.level]!.y) / (1 << lay.level)));
      redone.forEach((redo, level) => {
        if (redo.y < redo.w) strips(level, redo.y, redo.w);
      });
      watered.clear();
      // Water the generator laid into a tile's slot is the tile's, for the next upload to lay; a
      // tile the lake owned takes it from the lake
      for (const key of fills) {
        leases.at(key)!.filled = true;
        watered.add(key);
        lake?.leave(key);
      }
      for (const key of drawn) watered.add(key);
    },

    // The mirror copies the land before the bricks, which the CPU lays over it itself
    copy(frame) {
      generatedFrames.add(frame.index);
      mirror.request();
      mirror.capture(frame);
    },

    apply(pass, counts) {
      // Before any bed or lay reads the records, and before their slots are claimed again
      if (drawing) {
        drawLake.with(pass).dispatchWorkgroups(drawing);
        drawLakeCells.with(pass).dispatchWorkgroups(drawing);
      }
      drawing = 0;
      if (surveying) {
        survey.with(pass).dispatchWorkgroups((surveying * SURVEYED * SURVEYED) / 64);
        const { resolve, reject } = surveys.shift()!;
        const count = surveying * SURVEYED * SURVEYED;
        surveyReader.next().then((columns) => resolve(columns.subarray(0, count)), reject);
        surveying = 0;
      }
      // A settled tile's record is kept before its slot goes back, which `recordReleased` frees below
      if (settling.length) settle.with(pass).dispatchWorkgroups(settling.length);
      for (const { bx, bz } of settling) {
        const key = tileKey(bx, bz);
        if (leases.at(key) && !leases.awakeAt(key)) leases.transition(key, { kind: 'release' });
      }
      settling = [];
      if (counts.refill) applyBricks.with(pass).dispatchWorkgroups(ROW / 4, VOLUME / 8, STOREYS / 8);
      if (counts.edits) applyEdits.with(pass).dispatchWorkgroups(Math.ceil(counts.edits / 64));
      listing ||= pending.derives > 0 || pending.lays > 0;
      if (listing) store.recycle.with(pass).dispatchWorkgroups(1);
      if (pending.derives) derive.with(pass).dispatchWorkgroups(pending.derives);
      const released = water.recordReleased(pass);
      if (released || pending.beds) {
        records.store.recycle.with(pass).dispatchWorkgroups(1);
        water.creditRecycled();
      }
      if (pending.beds) bed.with(pass).dispatchWorkgroups(pending.beds);
      if (pending.lays) {
        lay.with(pass).dispatchWorkgroups(pending.lays);
        layRuns.with(pass).dispatchWorkgroups(pending.lays);
        lookRuns.with(pass).dispatchWorkgroups(pending.lays);
        unmark.with(pass).dispatchWorkgroups(pending.lays);
      }
    },

    capture(frame) {
      mirror.capture(frame);
      water.captureBeds(frame, bedded.length > 0);
      surveyReader.capture(frame);
      if (!listing) return;
      heaped.request();
      heaped.capture(frame);
    },

    raisedWithin: (x0, z0, x1, z1) => blocks.raisedWithin(x0, z0, x1, z1),

    poolOf: (bx, bz) => {
      const claim = leases.at(tileKey(bx, bz));
      return claim?.filled ? claim.slot : -1;
    },

    claimedOf: (bx, bz) => leases.at(tileKey(bx, bz))?.slot ?? -1,

    release(bx, bz, atRecord = false) {
      const key = tileKey(bx, bz);
      const claim = leases.at(key);
      // A tile with a record keeps its slot until it settles again, as its water may be off its rest
      // by less than a release sees, unless its water was found at the record's level
      if (!claim || blocks.bricks.tiles.has(key) || leases.awakeAt(key) || (!atRecord && settledAt.has(settledKeyOf(bx, bz) >>> 0))) return false;
      leases.transition(key, { kind: 'release' });
      if (claim.filled) watered.add(key);
      return true;
    },

    settle(bx, bz, index, joins = false) {
      const key = tileKey(bx, bz);
      const claim = leases.at(key);
      if (!claim?.filled || blocks.bricks.tiles.has(key) || settles.length === SETTLES) return false;
      const entry = entryFor(bx, bz);
      if (entry < 0) return false;
      // The slot stays the tile's until the record is kept, so nothing reads the tile without either
      settles.push({ slot: claim.slot, index, entry, key: settledKeyOf(bx, bz) >>> 0, bx, bz, lake: joins && !!lake });
      // Laid again with its record's water
      watered.add(key);
      return true;
    },

    touched: (bx, bz) => blocks.bricks.tiles.has(tileKey(bx, bz)),

    survey: (blocks) => new Promise((resolve, reject) => surveys.push({ blocks, resolve, reject })),

    recorded: (bx, bz) => settledAt.has(settledKeyOf(bx, bz) >>> 0),

    unbed(bx, bz, index) {
      if (bedQueue.get(index)?.key === tileKey(bx, bz)) bedQueue.delete(index);
    },

    bedding: (index) => bedQueue.has(index),

    edits: editRow,

    claim(bx, bz) {
      const key = tileKey(bx, bz);
      return leases.transition(key, { kind: 'claim', window: true })?.slot ?? -1;
    },

    bed(bx, bz, index, generation, attempt) {
      const key = tileKey(bx, bz);
      bedQueue.set(index, { key, generation, attempt });
      // A tile woken again before its record is kept keeps its slot and its water
      if (settles.length) {
        settles = settles.filter((settled) => {
          const kept = settled.bx !== bx || settled.bz !== bz;
          if (!kept && settled.lake) lake?.cancel(key);
          return kept;
        });
      }
    },

    get bedded() {
      return bedded;
    },

    get edited() {
      return edited;
    },

    get lake() {
      return lake;
    },

    set lake(next) {
      lake = next;
      // Its tiles, and the masks of those that hold another body's water; past `LAKE_MASKS`, a tile draws as its lake's whole
      masked.clear();
      const masks = new Uint32Array(LAKE_MASKS * 8);
      const members = new Uint32Array(SETTLED_ENTRIES / 32);
      for (const [key, heights] of next?.members ?? []) {
        const entry = settledEntryOf(...placeOf(key));
        members[entry >>> 5]! |= 1 << (entry & 31);
        const mask = outsideOf(heights);
        if (!mask || masked.size === LAKE_MASKS) continue;
        masks.set(mask, masked.size * 8);
        masked.set(key, masked.size + 2);
      }
      root.device.queue.writeBuffer(root.unwrap(pools.buffer), MEMBERS_AT, members);
      if (masked.size) root.device.queue.writeBuffer(root.unwrap(pools.buffer), MASKS_AT, masks, 0, masked.size * 8);
    },

    watered(bx, bz) {
      const key = tileKey(bx, bz);
      leases.transition(key, { kind: 'written' });
      indexTile(key);
      watered.add(key);
    },

    relay(level, x0, z0, x1, z1) {
      const side = Math.max(SIDE, 1 << level);
      tilesWithin(x0, z0, x1, z1, (_key, bx, bz) => {
        const [x, z] = [Math.floor((bx * SIDE) / side) * side, Math.floor((bz * SIDE) / side) * side];
        waiting.push({ level, x, z, water: false });
      });
    },

    regenerated(x0, z0, x1, z1) {
      tilesWithin(x0, z0, x1, z1, (key) => {
        const entry = slots.get(key);
        if (entry) entry.edits = -1;
      });
    },

    /**
     * The cache's lives so far, the bricks and openings copied into it and their words, the words
     * in use, the tiles derived and places laid, the tiles holding their own water, and the run
     * lists the store had no room for, which kept their last, as last read.
     */
    get cached() {
      const counters = heaped.latest;
      return { ...stats, used, pooled: leases.size, refused: counters?.[11] ?? 0 };
    },

    initAsync: () => pipelines.compile([applyBricks, applyEdits]),

    later: (also) => editRow.start(() => pipelines.compile([store.recycle, records.store.recycle, water.release, derive, bed, settle, drawLake, drawLakeCells, survey, lay, layRuns, lookRuns, unmark, ...also])),

    destroy() {
      journal.close();
      for (const made of [edits, cache, tables, pool, deriveJobs, layJobs, lists, poolLists, bedJobs, settleJobs, lakeJobs, relooks.buffer, surveyed.buffer, mirror, heaped, surveyReader]) made.destroy();
    },
  };
}
