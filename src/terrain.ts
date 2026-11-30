import { cameras, pipelines, readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuBuffer, type TgpuComputePass, type TgpuMutable, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { SIDE } from './bricks.ts';
import { barky, BEDROCK, DRY_MASK, DRY_SHIFT, HEIGHT_MASK, Kind, KIND_MASK, KIND_SHIFT, SEA, STOREYS, TREE_SHIFT, turfy, VOLUME, woody } from './cells.ts';
import * as perlin from './perlin.ts';
import * as recipesOf from './recipes.ts';
import type { Recipes } from './recipes.ts';
import { VIEW, WATER } from './reach.ts';
import { bottomOf, create as createRuns, heapOf, type Runs, type Store, topOf, wordsFor } from './runs.ts';
import { ALPINE, bareSlopeAt, BURNT_REACH, Cell, GROVE, columnAt, treeColorOf, SNOW, snowLineAt, STEEP, dryOf, groundColorOf, heightOf, kindOf, leafy, lookOf, packLook, packLookColor, stillWord, treeAt, treeOf, trunkOf } from './land.ts';

/** Tiles whose water the GPU keeps: 8 MiB, and as much again for their water at rest. */
export const POOLS = 8192;
/** Where in the pools each slot's water at rest lies, as the generator left it, `RESTS` words past its water. */
export const RESTS = POOLS * 256;
/** The ceiling of a space nothing roofs. */
export const SKY = 1e6;
/** A column's bits a far level keeps under a recipe crown: all but its height and kind. */
const KEPT_UNDER_CROWN = ~(HEIGHT_MASK | (KIND_MASK << KIND_SHIFT)) >>> 0;
/**
 * A slot's records of the spaces of its tile's columns other than the ground's, in a block of the
 * pools' store: its header, then a word a column, its first record, how many it has and the
 * ceiling of its ground's space, then the records, `RECORD` words each.
 */
const RECORDED = { blocks: [0, 0, 0, 0, 0, 0, 0, 1024, 512, 256, 128, 96, 64] };
export const RECORD = 12;
/** The most spaces over its ground's a column's records hold, and so the most a map cell's wet list holds. */
export const SHELVES = 0x3f;
/**
 * The water of the tiles that hold their own: a depth a column, 16 × 16 columns a slot, x
 * fastest, then from `RESTS` on each slot's water at rest; then the store of the slots' records,
 * a slot's block from its first words, and its counters.
 */
const Pools = d.struct({
  depths: d.arrayOf(d.f32, 2 * RESTS),
  heap: heapOf(RECORDED.blocks.length),
  words: d.arrayOf(d.u32, wordsFor(0, POOLS, RECORDED)),
});
/** Slots kept free for the water an edit already made goes on to move: past them, edits are refused. */
export const RESERVED = 512;
/** Tiles past the window whose water runs at once, at most, more with the Water step the page loaded with. */
export const AWAKE = 512 * WATER;
/** Clipmap levels: level `k` holds a column every `2 ** k` cells. */
export const LEVELS = 8;
/** The levels whose columns rise to the crowns of trees, a bit each: those wider than a grove's spacing, as level `k` is `2 ** k` cells wide. */
export const CROWNED = ((1 << LEVELS) - 1) & ~(GROVE * 2 - 1);
/** Cells along a level's side, wider with the reach the page loaded with. */
export const SPAN = 256 * VIEW;
/** Rows of a level's map whose changed words `record` reports together, a bit each. */
export const STRIP = 16 * VIEW;
/** Where the maps buffer holds each map cell's water word, as `land.waterWord` packs it, after the levels' words. */
export const WATERS = LEVELS * SPAN * SPAN;
/**
 * Where the maps buffer holds each map cell's handle to the list of the water in its spaces other
 * than its ground's, after the water words: two words a space, its floor and its surface's bits,
 * from the lowest up.
 */
export const WETS = WATERS + LEVELS * SPAN * SPAN;
/** The bit of a wet list's floor word that marks a band of caves, spaces under their columns' grounds. */
export const UNDER_BAND = 0x80000000;
/** Where the maps buffer holds each map cell's handle to its run list, after the wet lists' handles. */
export const HANDLES = WETS + LEVELS * SPAN * SPAN;
/** Cells of level 0 on each side of the volume. */
export const MARGIN = (SPAN - VOLUME) / 2;
/** A level follows the eye in steps of this many of its cells, so every border stays on a grove. */
export const STEP = 16;
/** Columns along a fill or shape workgroup, and workgroups along a map. */
const MAP_TILE = 8;
const MAP_TILES = SPAN / MAP_TILE;
const TILED_REFILL = tgpu.slot(false);
/** Tiles of a burn generated ahead of it in a frame: 512 tiles of 64 columns. */
const AHEAD = 512;
/** The CPU keeps each level's highest column over tiles of this many of its cells a side. */
const TILE = 16;
const TILES = SPAN / TILE;
/** How far a tree and a cell's rise on it may stand over the column a map holds. */
const TREETOP = 16;
/**
 * A level serves points up to twice this many of its columns from the eye. Its centre strays at
 * most 12 columns from the eye and its side reaches 128, so what it serves lies well inside it
 * wherever it stands, and a point is read from the same level before and after a level moves.
 */
const SERVES = 40 * VIEW;
/** Words of four voxels along the volume's x. */
const ROW = VOLUME / 4;
/** The shelter field's texels: one to every second column, and to every fourth cell up. */
const SHELTER = VOLUME / 2;
const RISE = 4;
const LAYERS = STOREYS / RISE;
/** How far out, in columns, a point's air looks for what hides the sky, in eight directions. */
export const LOOKS = tgpu.const(d.arrayOf(d.f32, 4), [2, 4, 7, 12]);
/**
 * The sky one look `far` columns out hides from air at height `eye`, by the rock there: `cover`'s
 * highest top under the eye, its lowest bottom over it (1e4 for none) and its top. A top hides
 * the cosine-weighted sky under it, the square of its sine; a stretch over the eye, its band.
 */
export const hiddenBy = (cover: d.v3f, eye: number, far: number) => {
  'use gpu';
  const over = std.max(d.vec3f(cover.x, cover.z, cover.y) - eye, d.vec3f());
  const hidden = (over * over) / (over * over + far * far);
  return std.max(hidden.x, std.select(d.f32(0), hidden.y - hidden.z, cover.y < 1e4));
};
/** The sky rock `rise` over the eye hides one way, reaching `reach` columns out that way. */
export const overhead = (reach: number, rise: number) => {
  'use gpu';
  return (reach * reach) / (reach * reach + rise * rise);
};
/**
 * Points this near the eye, by the largest of their three ways, read the field, easing to the
 * land's look over the last 8 cells: the volume's centre strays 12 cells from the eye, so the
 * field's texels there look 12 columns out without reaching its side, and read the same however
 * it moves.
 */
const SHELTERED = VOLUME / 2 - 12 - 12;
/**
 * The volume's floor never rises so far that the highest land under it lies lower than this many
 * cells over its floor, so over the land it stops, holding the land, and flying on fills nothing.
 */
const LID = STOREYS / 4;
/** How much of the sky leaves overhead hide, and rock overhead. */
const LEAVES = 0.5;
const ROOFED = 0.15;

const Where = d.struct({
  /** For each level, the world column of its cell (0, 0) in x and y. */
  levels: d.arrayOf(d.vec4i, LEVELS),
  /**
   * For each level that moved, the columns it keeps, scrolled to their new places, from x and y to
   * z and w; it fills the rest.
   */
  kept: d.arrayOf(d.vec4i, LEVELS),
  /** For each level, the columns that fill again as the edits over them changed, from x and y to z and w. */
  redone: d.arrayOf(d.vec4i, LEVELS),
  /** For each level, the columns that fill again as a burn changed them, from x and y to z and w. */
  burned: d.arrayOf(d.vec4i, LEVELS),
  /** A bit per level whose map fills this frame. */
  moved: d.u32,
  /** The height of the volume's lowest layer. */
  floor: d.i32,
  edits: d.u32,
});
/**
 * How many big blasts' footprints the land keeps burnt. A scene that keeps more drops its oldest,
 * and the land round that crater grows back.
 */
export const BLASTS = 64;
/** A big blast's footprint: its centre column, how far out it burns and the seed of its outline. */
export interface Burn {
  readonly x: number;
  readonly z: number;
  readonly reach: number;
  readonly seed: number;
}
/** The footprints of big blasts, as `Burn` holds each in x, y, z and w. */
const Blasts = d.struct({ count: d.u32, sites: d.arrayOf(d.vec4f, BLASTS) });
/** The volume's cells, x fastest, then z, then up from its floor; `origin` holds its corner column and its floor. */
const Volume = d.struct({ origin: d.vec4i, voxels: d.arrayOf(d.u32, (VOLUME * VOLUME * STOREYS) / 4) });

/**
 * What `create` hands a terrain's editor: its uniform, the volume and the levels' maps to change,
 * and where a point lies in the big blasts' footprints, which the land's columns take.
 */
export interface Editing {
  readonly where: TgpuUniform<typeof Where>;
  readonly cells: TgpuMutable<typeof Volume>;
  readonly map: TgpuMutable<d.WgslArray<d.U32>>;
  /** Each map cell's look, which the editor writes for the cells it lays runs over. */
  readonly looks: TgpuMutable<d.WgslArray<d.Vec2u>>;
  readonly pools: TgpuMutable<typeof Pools>;
  /** The slots' records in the pools. */
  readonly records: Records;
  readonly volume: TgpuBuffer<typeof Volume>;
  readonly blastedAt: (xz: d.v2f) => d.v4f;
  /**
   * Level 0's column at the world's column `xz` as filled and shaped before the edits, and its still
   * water's top, both as this frame fills them: the generator's height and still water, with the
   * kind and tree shaping leaves.
   */
  readonly landAt: (xz: d.v2i) => d.v2u;
  /** Each awake tile's columns' heights by its index, and the land past its four sides: see `Terrain.beds` and `Terrain.rims`. */
  readonly beds: TgpuMutable<d.WgslArray<d.F32>>;
  readonly rims: TgpuMutable<d.WgslArray<d.Vec2f>>;
  readonly seas: TgpuMutable<d.WgslArray<d.U32>>;
  /** The run lists of edited columns, each map cell's from its handle in the store's first words. */
  readonly store: Store;
  /** The recipes' trees, which the land's trees give way to. */
  readonly recipes: Recipes;
}
/** What an editor puts into the volume and maps this frame, for the terrain's `Where`. */
interface Edits {
  edits: number;
  /** How many places of the edited land fill again and are laid again over the maps, as they changed. */
  patches: number;
  /** Whether the volume fills again for the changes to be laid over it whole. */
  refill: boolean;
  /** Whether a shape arrived, which changes the land far out too. */
  landed: boolean;
  /** A bit for each level whose water words the lays that ran this frame laid again, deferred ones included. */
  laid: number;
  /** Of each level, a bit for each `STRIP` rows of its map whose words the edits filled or the lays laid again. */
  strips: Uint32Array;
  /**
   * Of each level, four numbers: the cells the lays that ran this frame laid land over, from x
   * and y to z and w, empty where z ≤ x.
   */
  touched: Int32Array;
}
/**
 * Changes the land after the terrain fills it, called by the terrain's `record` where each step
 * belongs: `take` and `changed` first, `upload` before the uniform's write, `copy` where the pass
 * breaks after the volume fills, `apply` in the pass after the fills, and `capture` once a frame.
 */
export interface Editor {
  /** Takes the volume as filled when last copied into the CPU's world. */
  take(): void;
  /** Whether any land was ever edited, so map cells may hold run lists. */
  readonly listing: boolean;
  /** Whether the land was edited since the last call. */
  changed(): boolean;
  /**
   * Uploads the changes the volume and maps lack, writing what they are into `counts`: for each
   * level that `moved`, its map holds the columns of the rectangle `kept` gives, from x and y to z
   * and w, and fills the rest. Sets each level's rectangle in `redone` to the columns that fill
   * again as the edits over them changed.
   */
  upload(origins: readonly d.v4i[], kept: readonly d.v4i[], redone: d.v4i[], floor: number, moved: number, shifted: boolean, counts: Edits): void;
  /** Copies the volume as filled, before the changes. */
  copy(frame: Frame): void;
  /** Puts the changes into the volume and maps. */
  apply(pass: TgpuComputePass, counts: Edits): void;
  /** Copies the volume when a copy was asked for. */
  capture(frame: Frame): void;
  /** The top of the highest cell changed from `x0, z0` up to `x1, z1`, or 0. */
  raisedWithin(x0: number, z0: number, x1: number, z1: number): number;
  /** Takes the land generated from `x0, z0` up to `x1, z1` to have changed, as a blast burns it. */
  regenerated(x0: number, z0: number, x1: number, z1: number): void;
  /** Lays the edited tiles within the world's cells `x0, z0` to `x1, z1` over `level`'s map again at the next upload, as its columns fill again. */
  relay(level: number, x0: number, z0: number, x1: number, z1: number): void;
  /**
   * The slot in the terrain's pools of the water of the tile at `bx, bz` in tiles, once the GPU
   * has written all its depths, or -1 where it holds the generator's: a slot claimed and not yet
   * written is invisible.
   */
  poolOf(bx: number, bz: number): number;
  /** The slot claimed for the tile at `bx, bz`, written or not, or -1. */
  claimedOf(bx: number, bz: number): number;
  /** Whether the land of the tile at `bx, bz` was ever edited. */
  touched(bx: number, bz: number): boolean;
  /**
   * Gives back the slot of the tile at `bx, bz`, whose water is the generator's again, for another
   * tile to claim: the tile holds the generator's water from the next upload. An edited tile keeps
   * its slot; returns whether it was given back.
   */
  release(bx: number, bz: number): boolean;
  /** Cancels the bed work queued for awake tile `index` if it is still the tile at `bx, bz`'s. */
  unbed(bx: number, bz: number, index: number): void;
  /** Whether bed work is queued for awake tile `index`. */
  bedding(index: number): boolean;
  /**
   * Gives the tile at `bx, bz` a slot of its own water in the pools, for the window to write its
   * water into as it leaves; returns the slot, or -1 when the pools are full.
   */
  claim(bx: number, bz: number): number;
  /** Takes the water the window wrote into the tile's slot as the tile's, for the maps to lay. */
  watered(bx: number, bz: number): void;
  /** Whether the pools have room past `RESERVED` for the water of another edit. */
  readonly roomy: boolean;
  /** Whether what lays edits over the maps has compiled, which `later` does: until then an edit reaches the volume alone. */
  readonly laying: boolean;
  /**
   * Lays the heights of the tile at `bx, bz` into the beds of awake tile `index`, and the land
   * past its sides into its rims, at the next upload; the first time, gives the tile a slot of
   * its own water and lays the generator's into it, over the land as it was.
   */
  bed(bx: number, bz: number, index: number): void;
  /** The awake tiles bedded in this frame's upload, by index and key. */
  readonly bedded: readonly (readonly [number, number])[];
  /** The keys of the tiles edited since the upload before this frame's. */
  readonly edited: readonly number[];
  /** Compiles what puts edits into the volume, which the first frames need. */
  initAsync(): Promise<unknown>;
  /**
   * Compiles what derives, beds and lays tiles, with `also`, which reads what they list: until it
   * has, uploads put edits into the volume and keep what they change, and the levels' moves, waiting.
   */
  later(also: readonly pipelines.Warmable[]): Promise<void>;
  destroy(): void;
}

/**
 * How far an offset from the eye reaches for the levels: square across the land, so each level's
 * band follows its map's square, and straight in height, so under a high eye the finer levels
 * fade before they reach the land. The faces fade by it and the sea and the horizon read by it.
 */
export const levelReach = (off: d.v3f) => {
  'use gpu';
  return std.length(d.vec2f(std.max(off.x, off.z), off.y));
};
/**
 * How many octaves out from level 0 a point lies from the eye: its level is the floor, clamped.
 * Height only takes it coarser, to a larger map, so the level still holds the point.
 */
export const octaveOf = (point: d.v3f) => {
  'use gpu';
  return std.log2(std.max(levelReach(std.abs(point - cameras.current.$.position)), 1) / SERVES);
};

/**
 * The kind of a ground cell `depth` cells under a surface of `surface`: snow lies four cells deep,
 * as a ring's side shows it, so a snowfield's steps are snow to their foot.
 */
export const groundKind = tgpu.fn([d.u32, d.i32], d.u32)((surface, depth) => {
  'use gpu';
  if (depth === 0) return surface;
  if (surface === Kind.ash || surface === Kind.clay || (surface === Kind.snow && depth <= 4)) return surface;
  if (depth > 3 || surface === Kind.stone || surface === Kind.snow) return d.u32(Kind.stone);
  return std.select(d.u32(Kind.soil), d.u32(Kind.sand), surface === Kind.sand);
});

/** The slopes, in cells per cell, over which turf wears to coarse dirt and to gravel, ragged by `ragged` either way. */
const SLOPES = { coarse: 1.7, gravel: 2.6, ragged: 0.8 };

/**
 * A column of a level's map `spacing` wide as shaping leaves it, from its neighbours' heights by x
 * then z and its steepest drop to one that is not a crown: snow over the heights, and rock bared on
 * cliffs and high slopes. A column whose kind changes loses its tree.
 */
export const shapedColumn = (column: number, around: d.v4i, drop: number, xz: d.v2f, spacing: number) => {
  'use gpu';
  const kind = kindOf(column);
  const top = heightOf(column);
  const steep = d.f32(drop) / d.f32(spacing);
  // How far the slope faces the noon sun, towards +z
  const sunward = std.clamp(d.f32(around.z - around.w) / d.f32(spacing), -1, 1);
  const line = snowLineAt(xz, sunward);
  let laid = kind;
  if (turfy(kind) || kind === Kind.gravel || kind === Kind.stone || kind === Kind.snow) {
    laid = std.select(kind, d.u32(Kind.snow), d.f32(top) > line && steep < STEEP * SNOW.holds);
    const scree = d.f32(top) > ALPINE.bare - 140 && steep > STEEP * SNOW.scree;
    if (steep > bareSlopeAt(d.f32(top)) || (scree && laid !== Kind.snow)) laid = Kind.stone;
  }
  // Where the ground varies, open turf on a slope wears to coarse dirt, and steeper to gravel, in
  // patches; a tree on it stands
  if (kind === Kind.grass && laid === kind) {
    const patches = perlin.sample(xz / 19 + 2.7);
    if (steep > SLOPES.coarse + SLOPES.ragged * patches) laid = Kind.coarse;
    if (steep > SLOPES.gravel + SLOPES.ragged * 0.6 * patches) laid = Kind.gravel;
    if (laid !== kind) return (column & ~(d.u32(KIND_MASK) << KIND_SHIFT)) | (laid << KIND_SHIFT);
  }
  if (laid === kind) return column;
  return (column & d.u32(HEIGHT_MASK | (DRY_MASK << DRY_SHIFT))) | (laid << KIND_SHIFT);
};

/**
 * The first of the four groves whose trees can reach a word of four cells from column `at`, and the
 * ways to the other three along x and z: a word's cells share a grove, and a trunk off the lattice
 * reaches across its square's edge, so the nearest three beside it are read too.
 */
export const grovesNear = (at: d.v2i) => {
  'use gpu';
  const square = std.bitShiftRight(at, d.vec2u(3));
  const within = at - square * GROVE;
  return d.vec4i(square, std.select(1, -1, within.x < 4), std.select(1, -1, within.y < 4));
};

/**
 * What a cell over the ground at column `at`, `y` high, holding `have` from the trees before,
 * takes from the tree of the shaped column `under` whose trunk stands at `trunk`: a trunk's wood
 * over any leaves, and leaves only into air, none on burnt ground.
 */
export const grownFrom = (have: number, at: d.v2i, y: number, trunk: d.v2i, under: number) => {
  'use gpu';
  const tree = treeOf(under);
  if (tree.tall === 0) return have;
  const kind = treeAt(d.vec3i(at.x - trunk.x, y - heightOf(under), at.y - trunk.y), tree, trunk);
  const wooden = kind === Kind.wood || kind === Kind.bark || barky(kind);
  if (kind !== 0 && (wooden || kindOf(under) !== Kind.ash) && (have === 0 || wooden)) return kind;
  return have;
};

/** Reads and writes the slots' records in `pool`, which `store` allocates. */
function recordsOver(pool: TgpuMutable<typeof Pools>, store: Runs) {
  /** The block of a slot's records, 0 where it has none. */
  const blockOf = (slot: number) => {
    'use gpu';
    return pool.$.words[slot];
  };
  /** A column's entry in its slot's block of records, `at` columns into its tile: none, its ground's space roofed by nothing, where the slot has no block. */
  const entryOf = (block: number, at: number) => {
    'use gpu';
    if (block === 0) return d.u32(0xfff << 18);
    return pool.$.words[block + 1 + at];
  };
  /** Of a column's entry: the word its first record starts at, how many it has and the ceiling of its ground's space. */
  const firstIn = (block: number, entry: number) => {
    'use gpu';
    return block + 1 + SIDE * SIDE + (entry & 0xfff) * RECORD;
  };
  const countIn = (entry: number) => {
    'use gpu';
    return (entry >>> 12) & SHELVES;
  };
  const roofIn = (entry: number) => {
    'use gpu';
    const ceiling = entry >>> 18;
    return std.select(d.f32(ceiling), d.f32(SKY), ceiling === 0xfff);
  };
  /** Of a record by its first word: its floor and ceiling, and an f32 member by its place, 1 its water, 2 its top as the flows were set, 3 its share of what comes in. */
  const floorOf = (record: number) => {
    'use gpu';
    return d.f32(pool.$.words[record] & 0xffff);
  };
  const ceilingOf = (record: number) => {
    'use gpu';
    const ceiling = pool.$.words[record] >>> 16;
    return std.select(d.f32(ceiling), d.f32(SKY), ceiling === 0xffff);
  };
  const valueOf = (record: number, member: number) => {
    'use gpu';
    return std.bitcastU32toF32(pool.$.words[record + d.u32(member)]);
  };
  const setValue = (record: number, member: number, value: number) => {
    'use gpu';
    pool.$.words[record + d.u32(member)] = std.bitcastF32toU32(d.f32(value));
  };
  /** A record's flows out, as `out` 4 proposes them or `kept` 8 as they crossed. */
  const flowsOf = (record: number, member: number) => {
    'use gpu';
    const at = record + d.u32(member);
    return std.bitcastU32toF32(d.vec4u(pool.$.words[at], pool.$.words[at + 1], pool.$.words[at + 2], pool.$.words[at + 3]));
  };
  const setFlows = (record: number, member: number, flows: d.v4f) => {
    'use gpu';
    const bits = std.bitcastF32toU32(flows);
    const at = record + d.u32(member);
    for (let n = d.u32(0); n < 4; n++) pool.$.words[at + n] = bits[n];
  };
  /** The slots' records: blocks by slot, entries, records' members and the store that allocates them. */

  return { store, blockOf, entryOf, firstIn, countIn, roofIn, floorOf, ceilingOf, valueOf, setValue, flowsOf, setFlows };
}
type Records = ReturnType<typeof recordsOver>;

/**
 * Creates the terrain's data: a map of packed columns per clipmap level and a volume of voxels
 * around the eye, filled by kernels from `land` and patched with the player's edits.
 */
/** Creates the terrain. */
export function create(root: TgpuRoot, edit?: (editing: Editing) => Editor, recipes: Recipes = recipesOf.create(root)) {
  // The maps hold the water words after the levels' words, then the run lists of edited columns,
  // a handle for each map cell first, 0 where the cell is its column alone, so a stage reading
  // them binds one buffer
  const maps = root.createBuffer(d.arrayOf(d.u32, wordsFor(HANDLES, LEVELS * SPAN * SPAN))).$usage('storage');
  /** Each map cell's look, as `land.packLook` packs it. */
  const looks = root.createBuffer(d.arrayOf(d.vec2u, LEVELS * SPAN * SPAN)).$usage('storage');
  /**
   * Level 0's still water as generated, its top as `land.columnAt` gives it, which the window takes
   * where no tile holds water, then from `BASE` its map as filled and shaped, before the edits
   * patch it: the volume fills from that, and the edits go in after, so a patched column's top
   * never fills the air under what was placed. One buffer holds both: the editor's kernels that
   * read them are at the stage's limit of storage buffers.
   */
  const stills = root.createBuffer(d.arrayOf(d.u32, 2 * SPAN * SPAN)).$usage('storage');
  const still = stills.as('mutable');
  const unedited = stills.as('readonly');
  const BASE = SPAN * SPAN;
  const pools = root.createBuffer(Pools).$usage('storage');
  const pool = pools.as('mutable');
  const RECORDS_AT = 2 * RESTS * 4;
  const recordWords = tgpu.mutableAccessor(Pools.propTypes.words, () => pool.$.words);
  const records = createRuns(root, pools, recordWords, 0, POOLS, {
    ...RECORDED,
    counters: {
      get $() {
        return pool.$.heap;
      },
    },
    heap: RECORDS_AT,
    words: RECORDS_AT + (RECORDED.blocks.length + 2) * 4,
  });

  const recorded = recordsOver(pool, records);
  /** Each awake tile's columns' heights, 16 × 16 a tile by its index, x fastest. */
  const beds = root.createBuffer(d.arrayOf(d.f32, AWAKE * SIDE * SIDE)).$usage('storage');
  /**
   * The land just past each awake tile's sides, +x, -x, +z and -z, 16 columns a side along z or x
   * as generated: its height, and the surface of the generator's still water over it, or its height
   * where it is dry.
   */
  const rims = root.createBuffer(d.arrayOf(d.vec2f, AWAKE * 4 * SIDE)).$usage('storage');
  /** For each awake tile, a bit for each side whose tile is wholly the generator's sea, +x first. */
  const seas = root.createBuffer(d.arrayOf(d.u32, AWAKE)).$usage('storage');
  const volume = root.createBuffer(Volume).$usage('storage');
  const where = root.createUniform(Where);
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
  /**
   * A fill's workgroup, 16 cells along x by 8 along z, reads the world's oaks of the grove squares
   * within two of its own once, `OAKS_ACROSS` by `OAKS_DOWN` from `oaksFrom`, by each square's place.
   */
  const [OAKS_ACROSS, OAKS_DOWN] = [7, 6];
  const oaks = tgpu.workgroupVar(d.arrayOf(d.vec4i, OAKS_ACROSS * OAKS_DOWN));
  const oaksFrom = tgpu.workgroupVar(d.vec2i);
  /** The highest cell over the ground any of the workgroup's oaks reaches, from 0 as a workgroup's memory starts. */
  const oaksTop = tgpu.workgroupVar(d.atomic(d.i32));
  const recipeKindsAt = recipes.kindsAtWith((square) => {
    'use gpu';
    const at = square - oaksFrom.$;
    return d.vec4i(oaks.$[d.u32(at.y * OAKS_ACROSS + at.x)]);
  });
  /** Reads the world's oaks that the workgroup `wid` of a fill reaches into `oaks`, one to a thread `lid`, before its threads read them. */
  const gatherOaks = (wid: d.v3u, lid: number) => {
    'use gpu';
    const first = where.$.levels[0].xy + MARGIN + d.vec2i(d.i32(wid.x * 16), d.i32(wid.y * 8));
    const from = std.bitShiftRight(first, d.vec2u(3)) - 2;
    if (lid === 0) oaksFrom.$ = d.vec2i(from);
    if (lid < OAKS_ACROSS * OAKS_DOWN) {
      const trunk = trunkOf((from + d.vec2i(d.i32(lid % OAKS_ACROSS), d.i32(std.intdiv(lid, OAKS_ACROSS)))) * GROVE);
      const oak = recipes.treeAt(trunk, uneditedAt(trunk));
      oaks.$[lid] = d.vec4i(oak);
      if (oak.w !== 0) std.atomicMax(oaksTop.$, oak.y + d.i32(d.u32(oak.w) >>> recipesOf.TOP_SHIFT));
    }
  };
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
  /** Each level's columns as the prepared burn generates them, laid out as the maps: column, look and still, three words each. */
  const prepared = root.createBuffer(d.arrayOf(d.u32, 3 * LEVELS * SPAN * SPAN)).$usage('storage');
  const preparing = prepared.as('mutable');
  const ready = prepared.as('readonly');
  /** The tiles the burn generates ahead this frame, packed as the sparse refill's. */
  const aheadTiles = root.createUniform(d.arrayOf(d.vec4u, AHEAD / 4));
  const aheadWords = new Uint32Array(AHEAD);
  const map = maps.as('mutable');
  const store = createRuns(root, maps, map, HANDLES, LEVELS * SPAN * SPAN);
  const look = looks.as('mutable');
  const cells = volume.as('mutable');
  /**
   * A level's map, looks and base on their way to their scrolled places, as a copy may not overlap
   * itself; then the maps' columns as filled, which shaping reads while it writes the maps.
   */
  const scratch = root.createBuffer(d.arrayOf(d.u32, SPAN * SPAN * LEVELS)).$usage('storage');
  const between = root.unwrap(scratch);
  const filling = scratch.as('mutable');
  const unshaped = scratch.as('readonly');
  // Every level's tiles, or as many as a 64 KiB uniform holds: a scroll that needs more fills whole
  const tileWords = new Uint32Array(Math.min(LEVELS * MAP_TILES * MAP_TILES, 1 << 14));
  const tiles = root.createBuffer(d.arrayOf(d.vec4u, tileWords.length / 4)).$usage('uniform');
  const tileBuffer = root.unwrap(tiles);
  const tileList = tiles.as('uniform');
  /** The sparse dispatch packs its workgroups along X. Each entry names a tile in the maps. */
  const refillAt = (thread: d.v3u) => {
    'use gpu';
    if (!TILED_REFILL.$) return d.vec3u(thread);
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

  const fillMap = {
    compute: tgpu.computeFn({
      workgroupSize: [MAP_TILE, MAP_TILE],
      in: { thread: d.builtin.globalInvocationId },
    })(({ thread }) => {
      'use gpu';
      const id = refillAt(thread);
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
      const word = ((id.z * SPAN + id.y) * SPAN + id.x) * 3;
      const rect = ahead.$.rects[id.z];
      let filled = Cell();
      if (((ahead.$.reads >>> id.z) & 1) !== 0 && std.all(std.ge(d.vec2i(id.xy), rect.xy)) && std.all(std.lt(d.vec2i(id.xy), rect.zw))) {
        filled = Cell({ column: ready.$[word], look: ready.$[word + 1], still: ready.$[word + 2] });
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
      map.$[WATERS + (id.z * SPAN + id.y) * SPAN + id.x] = stillWord(filled.still);
      if (id.z === 0) still.$[id.y * SPAN + id.x] = filled.still;
    }),
  };
  const fillMaps = root.createComputePipeline(fillMap);
  const fillTiles = root.with(TILED_REFILL, true).createComputePipeline(fillMap);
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
      const word = ((level * SPAN + d.u32(at.y)) * SPAN + d.u32(at.x)) * 3;
      preparing.$[word] = filled.column;
      preparing.$[word + 1] = filled.look;
      preparing.$[word + 2] = filled.still;
    }),
  });

  /**
   * Lays snow over the heights and bares grass and snow to rock on a column that drops steeply to
   * a neighbour, so cliffs show stone, and high slopes lie in scree; then finishes each cell's look
   * from its neighbours.
   */
  const shapeMap = {
    compute: tgpu.computeFn({
      workgroupSize: [MAP_TILE, MAP_TILE],
      in: { thread: d.builtin.globalInvocationId },
    })(({ thread }) => {
      'use gpu';
      const id = refillAt(thread);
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
  };
  const shape = root.createComputePipeline(shapeMap);
  const shapeTiles = root.with(TILED_REFILL, true).createComputePipeline(shapeMap);

  /** For each level, how far its cells move along x and y as it scrolls, and whether it does. */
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

  /** How much higher than a column the ground under a recipe tree reaching over it may stand. */
  const REACH_SLOPE = 48;
  /** A word of four cells of the volume as generated: `id` names the word in its row, its row and its storey. */
  const generatedWord = (id: d.v3u) => {
    'use gpu';
    const corner = where.$.levels[0].xy + MARGIN;
    const first = d.vec2i(d.i32(id.x * 4), d.i32(id.y));
    const y = where.$.floor + d.i32(id.z);
    let word = d.u32(0);
    const tops = d.vec4i();
    for (let k = 0; k < 4; k++) {
      const at = first + d.vec2i(k, 0);
      const column = unedited.$[BASE + d.u32((at.y + MARGIN) * SPAN + at.x + MARGIN)];
      const top = heightOf(column);
      tops[k] = std.max(top, BEDROCK);
      // Under every column, a crater's and the sea's too, the world ends in bedrock
      if (y < BEDROCK) word |= d.u32(Kind.bedrock) << d.u32(k * 8);
      else if (y < top) word |= groundKind(kindOf(column), top - 1 - y) << d.u32(k * 8);
    }
    const groves = grovesNear(corner + first);
    for (let n = 0; n < 4; n++) {
      const trunk = trunkOf((groves.xy + d.vec2i(n & 1, n >> 1) * groves.zw) * GROVE) - corner;
      const under = unedited.$[BASE + d.u32((trunk.y + MARGIN) * SPAN + trunk.x + MARGIN)];
      // A grove's tree that a world oak stands for grows nothing of its own
      if (treeOf(under).tall === 0 || recipes.replaces(under)) continue;
      for (let k = 0; k < 4; k++) {
        if (y < tops[k]) continue;
        const kind = grownFrom((word >>> d.u32(k * 8)) & 0xff, first + d.vec2i(k, 0) + corner, y, trunk + corner, under);
        word = (word & ~(d.u32(0xff) << d.u32(k * 8))) | (kind << d.u32(k * 8));
      }
    }
    // The recipes' trees: wood over anything, leaves into air. A word under the ground in all four
    // columns, or far over it, takes none
    const lowest = std.min(std.min(tops.x, tops.y), std.min(tops.z, tops.w));
    let ceiling = std.atomicLoad(oaksTop.$);
    if (recipes.rows.length > 0) {
      const highest = std.max(std.max(tops.x, tops.y), std.max(tops.z, tops.w));
      ceiling = std.max(ceiling, highest + recipes.highest + REACH_SLOPE);
    }
    if (y < lowest || y >= ceiling) return word;
    const grows = recipeKindsAt(d.vec3i(first.x + corner.x, y, first.y + corner.y));
    for (let k = 0; k < 4; k++) {
      if (y < tops[k]) continue;
      const grown = grows[k];
      const have = (word >>> d.u32(k * 8)) & 0xff;
      if (grown === 0 || (have !== 0 && !barky(grown))) continue;
      word = (word & ~(d.u32(0xff) << d.u32(k * 8))) | (grown << d.u32(k * 8));
    }
    return word;
  };

  // The fills dispatch whole workgroups over the volume, so every thread meets the barrier
  const fillVolume = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [4, 8, 8],
      in: { id: d.builtin.globalInvocationId, wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ id, wid, lid }) => {
      'use gpu';
      gatherOaks(wid, lid);
      std.workgroupBarrier();
      if (id.x >= ROW || id.y >= VOLUME || id.z >= STOREYS) return;
      cells.$.voxels[id.x + ROW * (id.y + VOLUME * id.z)] = generatedWord(id);
      if (id.x + id.y + id.z === 0) cells.$.origin = d.vec4i(where.$.levels[0].xy + MARGIN, where.$.floor, 0);
    }),
  });

  /**
   * The volume's cells as last generated, before the bricks, so a move of level 0 or of the floor
   * takes the cells it keeps from here and generates only the slabs it uncovered.
   */
  const generated = root.createBuffer(d.arrayOf(d.u32, (VOLUME * VOLUME * STOREYS) / 4)).$usage('storage');
  const generatedBefore = generated.as('readonly');
  /** How far the volume moved since it was generated, in words along x, rows along z and storeys up. */
  const slide = root.createUniform(d.vec3i);
  const scrollVolume = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [4, 8, 8],
      in: { id: d.builtin.globalInvocationId, wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ id, wid, lid }) => {
      'use gpu';
      // Only a workgroup with words the move uncovered generates any, and reads the oaks for them
      const first = d.vec3i(d.i32(wid.x * 4), d.i32(wid.y * 8), d.i32(wid.z * 8)) + slide.$;
      if (std.any(std.lt(first, d.vec3i())) || first.x + 4 > ROW || first.y + 8 > VOLUME || first.z + 8 > STOREYS) gatherOaks(wid, lid);
      std.workgroupBarrier();
      if (id.x >= ROW || id.y >= VOLUME || id.z >= STOREYS) return;
      const from = d.vec3i(id) + slide.$;
      let word = d.u32(0);
      if (std.all(std.ge(from, d.vec3i())) && from.x < ROW && from.y < VOLUME && from.z < STOREYS) word = generatedBefore.$[d.u32(from.x) + ROW * (d.u32(from.y) + VOLUME * d.u32(from.z))];
      else word = generatedWord(id);
      cells.$.voxels[id.x + ROW * (id.y + VOLUME * id.z)] = word;
      if (id.x + id.y + id.z === 0) cells.$.origin = d.vec4i(where.$.levels[0].xy + MARGIN, where.$.floor, 0);
    }),
  });
  /** Where the volume's corner and floor stood when it was last generated, x, z and floor. */
  const generatedAt = [Number.NaN, Number.NaN, Number.NaN];
  /** Whether the kernels that fill only the moved tiles and slide the volume have compiled, which `later` does. */
  let tiled = false;

  const voxels = volume.as('readonly');
  /** The kind of a cell of the volume, from its corner and floor. */
  const voxelAt = (p: d.v3i) => {
    'use gpu';
    const cell = d.u32(p.x + VOLUME * (p.z + VOLUME * p.y));
    return (voxels.$.voxels[cell >>> 2] >>> ((cell & 3) * 8)) & 0xff;
  };

  /**
   * Each volume column's roof, the top of its highest solid cell, and over it its crown of leaves;
   * a column solid to the volume's top takes its roof from level 0's map.
   */
  const roofs = root.createBuffer(d.arrayOf(d.vec2i, VOLUME * VOLUME)).$usage('storage');
  const roof = roofs.as('mutable');
  /**
   * Each volume column's ground: the top of its highest solid cell that is not a tree's, or level
   * 0's where it lies over or under the volume.
   */
  const grounds = root.createBuffer(d.arrayOf(d.i32, VOLUME * VOLUME)).$usage('storage');
  const grounded = grounds.as('mutable');
  /** How much of the sky the volume's air sees, from 0 deep under rock to 1 in the open. */
  const shelters = root
    .createTexture({ size: [SHELTER, SHELTER, LAYERS], dimension: '3d', format: 'rgba8unorm' })
    .$usage('storage', 'sampled');
  const sheltering = shelters.createView(d.textureStorage3d('rgba8unorm', 'write-only'));
  const sheltered = shelters.createView(d.texture3d(d.f32));
  const blend = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const raise = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      const floor = where.$.floor;
      const column = map.$[(id.y + MARGIN) * SPAN + id.x + MARGIN];
      // The ground is the top of the stretch that holds the generated ground's top cell, or the
      // highest top under that cell where it is dug out: a roof or a deck over it is a stretch of its own
      const generated = std.max(heightOf(unedited.$[BASE + (id.y + MARGIN) * SPAN + id.x + MARGIN]) - 1 - floor, 0);
      let top = d.i32(0);
      let crown = d.i32(0);
      let ground = d.i32(-1);
      let stretch = d.i32(-1);
      for (let y = d.i32(STOREYS - 1); y >= 0; y--) {
        const kind = voxelAt(d.vec3i(d.i32(id.x), y, d.i32(id.y)));
        if (kind !== Kind.air && top === 0 && !leafy(kind)) top = floor + y + 1;
        if (kind !== Kind.air && top === 0 && crown === 0) crown = floor + y + 1;
        if (kind === Kind.air || woody(kind)) {
          stretch = -1;
          continue;
        }
        if (stretch < 0) stretch = y;
        if (y <= generated) {
          ground = floor + stretch + 1;
          break;
        }
      }
      if (ground < 0) ground = std.min(heightOf(column), floor);
      if (ground === floor + STOREYS) {
        ground = std.max(ground, heightOf(column));
        top = std.max(top, heightOf(column));
      }
      roof.$[id.y * VOLUME + id.x] = d.vec2i(top, crown);
      grounded.$[id.y * VOLUME + id.x] = ground;
    }),
  });

  /**
   * The rock a volume column holds against a point of air at height `eye`: the highest top of the
   * stretches that start under the eye, the bottom of the lowest one over it, 1e4 for none, and
   * its roof. A column without stretches is solid to its roof, its trees too.
   */
  const coverAt = (at: d.v2i, eye: number) => {
    'use gpu';
    const listed = map.$[HANDLES + d.u32(at.y + MARGIN) * SPAN + d.u32(at.x + MARGIN)];
    const roofed = d.f32(roof.$[at.y * VOLUME + at.x].x);
    if (listed === 0) return d.vec3f(roofed, 1e4, roofed);
    let wall = d.f32(0);
    let lid = d.f32(1e4);
    const count = map.$[listed] & 0xffff;
    for (let i = d.u32(1); i <= count; i++) {
      const run = map.$[listed + i];
      const bottom = d.f32(bottomOf(run));
      if (bottom < eye) wall = std.max(wall, d.f32(topOf(run)));
      else lid = std.min(lid, bottom);
    }
    return d.vec3f(std.select(wall, roofed, lid >= 1e4), lid, roofed);
  };

  /**
   * Fills the shelter field from the roofs: a texel sees the sky over the horizon each of eight
   * ways, as rock and leaves raise it, less what stands over it. Rock hanging over the texel hides
   * the sky from overhead down to where it ends each way, or the last look it reaches; hanging
   * beside it, the band it spans. A texel inside rock stands for the air over it, so a surface
   * between two texels reads its own air from both.
   */
  const shelter = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [4, 4, 4],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= SHELTER || id.y >= SHELTER || id.z >= LAYERS) return;
      const column = d.vec2i(id.xy * 2);
      let y = d.i32(id.z * RISE);
      for (; y < STOREYS - 1; y++) {
        const kind = voxelAt(d.vec3i(column.x, y, column.y));
        if (kind === Kind.air || leafy(kind)) break;
      }
      const eye = d.f32(where.$.floor + y) + 0.5;
      const own = coverAt(column, eye);
      const hung = own.y < 1e4;
      let open = d.f32(0);
      for (let way = 0; way < 8; way++) {
        const angle = (d.f32(way) * Math.PI) / 4;
        const toward = d.vec2f(std.cos(angle), std.sin(angle));
        let rock = d.f32(0);
        let leaves = d.f32(0);
        let covered = hung;
        let reach = d.f32(1);
        for (let step = 0; step < 4; step++) {
          const far = LOOKS.$[step];
          const at = std.clamp(column + d.vec2i(std.round(toward * far)), d.vec2i(), d.vec2i(VOLUME - 1));
          const cover = coverAt(at, eye);
          rock = std.max(rock, hiddenBy(cover, eye, far));
          const crown = std.max(d.f32(roof.$[at.y * VOLUME + at.x].y) - eye, 0);
          leaves = std.max(leaves, (crown * crown) / (crown * crown + far * far));
          if (covered && cover.y < 1e4) reach = far;
          else covered = false;
        }
        if (hung) rock = std.max(rock, overhead(reach, own.y - eye));
        open += (1 - rock) * (1 - LEAVES * leaves);
      }
      open /= 8;
      const over = roof.$[column.y * VOLUME + column.x];
      if (!hung && d.f32(over.x) > eye) open *= ROOFED;
      else if (d.f32(over.y) > std.max(eye, d.f32(over.x))) open *= 1 - LEAVES;
      std.textureStore(sheltering.$, id, d.vec4f(open, 0, 0, 1));
    }),
  });

  /** How much a point reads the shelter field rather than its own sky, from 1 near the eye to 0. */
  const fieldIn = (point: d.v3f) => {
    'use gpu';
    const off = std.abs(point - cameras.current.$.position);
    return std.saturate((SHELTERED - std.max(std.max(off.x, off.y), off.z)) / 8);
  };

  /** How much of the sky a point near the eye sees, from 0 to 1, easing to `outside` further out. */
  const shelterAt = (point: d.v3f, outside: number) => {
    'use gpu';
    const inside = fieldIn(point);
    if (inside <= 0) return outside;
    const local = point.xz - d.vec2f(where.$.levels[0].xy + MARGIN);
    // A texel stands for the cell at its corner, the first of its two columns and four cells up
    const texel = (d.vec3f(local.x, local.y, point.y - d.f32(where.$.floor)) - 0.5) / d.vec3f(2, 2, RISE);
    const uvw = (texel + 0.5) / d.vec3f(SHELTER, SHELTER, LAYERS);
    return std.mix(outside, std.textureSampleLevel(sheltered.$, blend.$, uvw, 0).x, inside);
  };

  const editor = edit?.({ where, cells, map, looks: look, pools: pool, records: recorded, volume, blastedAt, landAt, beds: beds.as('mutable'), rims: rims.as('mutable'), seas: seas.as('mutable'), store, recipes });
  /** No strips of any level changed. */
  const unchanged = new Uint32Array(LEVELS);
  const counts: Edits = { edits: 0, patches: 0, refill: false, landed: false, laid: 0, strips: new Uint32Array(LEVELS), touched: new Int32Array(LEVELS * 4) };
  const untouched = new Int32Array(LEVELS * 4);

  // Every level's columns, for the CPU to know the lay of the land out to the farthest
  const columnCopies = Array.from({ length: 3 }, () => new Uint32Array(WATERS));
  let farColumns: Uint32Array | undefined;
  const far = readback.create(root, maps, {
    bytes: true,
    size: WATERS * 4,
    decode(bytes): Uint32Array {
      const latest = far.latest;
      const copy = columnCopies.find((columns) => columns !== farColumns && columns !== latest)!;
      copy.set(new Uint32Array(bytes));
      return copy;
    },
  });
  /** Each level's highest column in each tile of `TILE` of its cells a side, worked out as asked. */
  const tileTops = Array.from({ length: LEVELS }, () => new Uint16Array(TILES * TILES));
  const oldTops = new Uint16Array(TILES * TILES);
  /** The levels whose tile tops wait for the columns read last, a bit each. */
  let untiled = 0;
  /** Each level's corner when its tile tops were worked out. */
  const tiledAt = Array.from({ length: LEVELS }, () => [Number.NaN, Number.NaN]);
  /** The levels filled again since the last read was asked for, and since the last one came, a bit each: their every tile works out again. */
  let refilledAsked = 0;
  let refilled = 0;
  /** The columns edits patched in each level's map, in world columns, since the last read was asked for and since the last one came: their tiles work out again. */
  const patchedAsked = Array.from({ length: LEVELS }, () => [Infinity, Infinity, -Infinity, -Infinity]);
  const patched = Array.from({ length: LEVELS }, () => [Infinity, Infinity, -Infinity, -Infinity]);
  /** Each level's corner when its columns were read, and when they were asked for. */
  const farCorners = Array.from({ length: LEVELS }, () => [0, 0]);
  const farAsked = Array.from({ length: LEVELS }, () => [0, 0]);

  /** The centre of each level, in world columns: it moves when the eye strays from it. */
  const centres = Array.from({ length: LEVELS }, () => [Number.NaN, Number.NaN]);
  /** The height of the volume's lowest layer, and the one the eye would put it at. */
  let floor = Number.NaN;
  let aimed = Number.NaN;
  const origins = Array.from({ length: LEVELS }, () => d.vec4i());
  /** Each level's origin when its map was last filled, and the columns it keeps as it moves. */
  const filled = Array.from({ length: LEVELS }, () => [Number.NaN, Number.NaN]);
  const kept = Array.from({ length: LEVELS }, () => d.vec4i());
  const redone = Array.from({ length: LEVELS }, () => d.vec4i());
  const burned = Array.from({ length: LEVELS }, () => d.vec4i());
  /** Levels to fill again at the next frame though the eye kept to them, a bit each. */
  let forced = 0;
  /**
   * Levels a burn fills again at the next frame, a bit each, and of each the world's cells round
   * the footprints that came or went, from x and z to x and z. A burn changes the land's kinds,
   * trees and looks, and the coarse levels' heights where crowns burn off, never the ground or
   * its water, so only those columns fill and only what reads them follows.
   */
  let burning = 0;
  const burnRects = Array.from({ length: LEVELS }, () => [Infinity, Infinity, -Infinity, -Infinity]);
  /**
   * The burn being generated ahead: the site it adds, the sites it burns with, the levels it
   * fills, the tiles to generate in order and how many are done, and
   * where each level's tiles end. `using` holds the levels whose fill read it last frame.
   */
  let coming: { site: Burn; sites: readonly Burn[]; levels: number; tiles: number[]; done: number; ends: number[] } | undefined;
  let using = 0;
  /** How many times the grounds were raised, which the water's spaces follow. */
  let raised = 0;

  /**
   * Works out a level's tile tops from the columns read last, its corner at `left, back` and its
   * tiles `tile` cells a side.
   */
  function retile(level: number, left: number, back: number, tile: number) {
    const columns = farColumns!;
    // A level that moved keeps the tops of its tiles inside its old border, as a fill writes only
    // the columns that came in; one that stayed keeps them all
    const origin = tiledAt[level]!;
    const dx = (left - origin[0]!) / tile;
    const dz = (back - origin[1]!) / tile;
    const kept = Math.abs(dx) < TILES && Math.abs(dz) < TILES && ((refilled >> level) & 1) === 0;
    refilled &= ~(1 << level);
    const edges = patched[level]!;
    const [px0, pz0] = [Math.floor((edges[0]! - left) / tile), Math.floor((edges[1]! - back) / tile)];
    const [px1, pz1] = [Math.floor((edges[2]! - 1 - left) / tile), Math.floor((edges[3]! - 1 - back) / tile)];
    edges.splice(0, 4, Infinity, Infinity, -Infinity, -Infinity);
    if (kept && dx === 0 && dz === 0 && px0 > px1) return;
    const tops = tileTops[level]!;
    if (kept) oldTops.set(tops);
    origin[0] = left;
    origin[1] = back;
    for (let tz = 0; tz < TILES; tz++) {
      for (let tx = 0; tx < TILES; tx++) {
        const ox = tx + dx;
        const oz = tz + dz;
        const fresh = tx >= px0 && tx <= px1 && tz >= pz0 && tz <= pz1;
        if (kept && !fresh && ox > 0 && oz > 0 && ox < TILES - 1 && oz < TILES - 1) {
          tops[tz * TILES + tx] = oldTops[oz * TILES + ox]!;
          continue;
        }
        let top = 0;
        for (let cz = tz * TILE; cz < (tz + 1) * TILE; cz++) {
          const row = (level * SPAN + cz) * SPAN + tx * TILE;
          for (let at = row; at < row + TILE; at++) {
            const height = columns[at]! & HEIGHT_MASK;
            if (height > top) top = height;
          }
        }
        tops[tz * TILES + tx] = top;
      }
    }
  }

  /**
   * The highest land under the volume's columns, by level 2's map, with a tree and a cell's
   * rise on it; unbounded until the levels reach the CPU.
   */
  function landUnder(cornerX: number, cornerZ: number) {
    if (!farColumns) return Number.POSITIVE_INFINITY;
    let highest = 0;
    for (let z = cornerZ; z < cornerZ + VOLUME; z += 4) {
      for (let x = cornerX; x < cornerX + VOLUME; x += 4) {
        const column = packedAt(x, z);
        if (column === undefined) return Number.POSITIVE_INFINITY;
        highest = Math.max(highest, column & HEIGHT_MASK);
      }
    }
    return highest + TREETOP;
  }

  /**
   * Moves the volume's floor where the eye has strayed three quarters of a step from its middle
   * height, in the levels' steps, and holds it under the land's top; returns whether it moved.
   */
  function rise(y: number, cornerX: number, cornerZ: number) {
    const step = STEP;
    if (!(Math.abs(y - (aimed + STOREYS / 2)) <= step * 0.75)) aimed = Math.max(0, Math.round((y - STOREYS / 2) / step) * step);
    const lid = Math.max(0, Math.floor((landUnder(cornerX, cornerZ) - LID) / step) * step);
    const was = floor;
    floor = Math.min(aimed, lid);
    return floor !== was;
  }

  /**
   * Scrolls the maps of the levels that moved by less than their side, so each keeps the columns
   * it still holds, and sets which it keeps; a level in `whole` keeps none. Shaping reads a
   * column's neighbours, clamped at the map's edge, so a level fills again the columns its move
   * uncovered, the old edge beside them, and the new edge across. Level 0's base scrolls with it.
   */
  /**
   * Sets each level's `burned` columns: those round the footprints a burn left in `levels`, a
   * column more each way for shaping, and nothing for the rest; adds them to the cells whose
   * faces list again. Returns a bit for each level whose map holds any.
   */
  function burnColumns(levels: number) {
    if (!editor) counts.touched.fill(0);
    let burnt = 0;
    for (let level = 0; level < LEVELS; level++) {
      const [origin, cells, rect] = [origins[level]!, burned[level]!, burnRects[level]!];
      cells.x = cells.y = cells.z = cells.w = 0;
      if (((levels >> level) & 1) === 0) continue;
      const [x0, z0, x1, z1] = columnsOf(level, origin, rect);
      rect.splice(0, 4, Infinity, Infinity, -Infinity, -Infinity);
      if (x0 >= x1 || z0 >= z1) continue;
      [cells.x, cells.y, cells.z, cells.w] = [x0, z0, x1, z1];
      burnt |= 1 << level;
      const [at, touched] = [level * 4, counts.touched];
      const none = touched[at]! >= touched[at + 2]!;
      touched.set(none ? [x0, z0, x1, z1] : [Math.min(touched[at]!, x0), Math.min(touched[at + 1]!, z0), Math.max(touched[at + 2]!, x1), Math.max(touched[at + 3]!, z1)], at);
    }
    return burnt;
  }

  /** A level's columns round the world's cells `rect`, a column more each way for shaping, clamped to its map. */
  function columnsOf(level: number, origin: d.v4i, rect: readonly number[]) {
    const cellOf = (along: number, from: number, round: (n: number) => number, out: number) => Math.min(Math.max(round((along - from) / (1 << level)) + out, 0), SPAN);
    return [cellOf(rect[0]!, origin.x, Math.floor, -1), cellOf(rect[1]!, origin.y, Math.floor, -1), cellOf(rect[2]!, origin.x, Math.ceil, 1), cellOf(rect[3]!, origin.y, Math.ceil, 1)] as const;
  }

  const same = (a: Burn, b: Burn) => a.x === b.x && a.z === b.z && a.reach === b.reach && a.seed === b.seed;
  /** The footprints that came or went between the sites `was` and `now`, with the world's cells round each, from x and z to x and z. */
  const changedOf = (was: readonly Burn[], now: readonly Burn[]) =>
    [...now.filter((site) => !was.some((old) => same(old, site))), ...was.filter((old) => !now.some((site) => same(old, site)))].map((site) => {
      const reach = Math.ceil(site.reach * BURNT_REACH);
      return [site.x - reach, site.z - reach, site.x + reach, site.z + reach] as const;
    });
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
    const world = Array.from({ length: LEVELS }, () => [Infinity, Infinity, -Infinity, -Infinity]);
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
    ahead.write({ blasts: { count: sites.length, sites: Array.from({ length: BLASTS }, (_, n) => (sites[n] ? d.vec4f(sites[n].x, sites[n].z, sites[n].reach, sites[n].seed) : d.vec4f())) }, rects, reads: 0 });
    coming = { site, sites, levels, tiles, done: 0, ends };
  }

  /** Generates the next tiles of the burn coming, if any are left, at the levels' places this frame. */
  function generateAhead(frame: Frame, moved: number) {
    if (!coming || !tiled) return;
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

  function scroll(frame: Frame, moved: number, whole: number) {
    const raw = root.unwrap(frame.encoder);
    const shifts: [level: number, shift: number][] = [];
    for (let level = 0; level < LEVELS; level++) {
      if (((moved >> level) & 1) === 0) continue;
      const was = filled[level]!;
      const fresh = Number.isNaN(was[0]) || ((whole >> level) & 1) !== 0;
      const dx = fresh ? SPAN : (origins[level]!.x - was[0]!) >> level;
      const dz = fresh ? SPAN : (origins[level]!.y - was[1]!) >> level;
      was[0] = origins[level]!.x;
      was[1] = origins[level]!.y;
      const keep = kept[level]!;
      keep.x = dx > 0 ? 1 : dx < 0 ? 1 - dx : 0;
      keep.z = dx > 0 ? SPAN - 1 - dx : dx < 0 ? SPAN - 1 : SPAN;
      keep.y = dz > 0 ? 1 : dz < 0 ? 1 - dz : 0;
      keep.w = dz > 0 ? SPAN - 1 - dz : dz < 0 ? SPAN - 1 : SPAN;
      if (!(keep.x < keep.z && keep.y < keep.w)) {
        keep.x = keep.y = keep.z = keep.w = 0;
        continue;
      }
      shifts.push([level, dz * SPAN + dx]);
      leavingWords.set([dx, dz, 1, 0], level * 4);
    }
    // The run lists of the cells a move takes off a map go back to the store first
    if (shifts.length && editor?.listing) {
      leaving.write(leavingWords);
      const pass = frame.encoder.beginComputePass();
      release.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
      pass.end();
    }
    leavingWords.fill(0);
    for (const [level, shift] of shifts) {
      // Row-major: one shifted copy moves every column, and those that wrap to the next row lie
      // in the columns filled again
      const count = SPAN * SPAN - Math.abs(shift);
      for (const [buffer, size, at, from] of level === 0 ? SCROLLED_0 : SCROLLED) {
        const start = from + level * SPAN * SPAN * size;
        const gpu = root.unwrap(buffer);
        raw.copyBufferToBuffer(gpu, start, between, at, SPAN * SPAN * size);
        raw.copyBufferToBuffer(between, at + Math.max(shift, 0) * size, gpu, start + Math.max(-shift, 0) * size, count * size);
      }
      // The handles the copy leaves where it did not write still name blocks their columns took along
      if (editor?.listing) {
        for (const handles of [HANDLES, WETS]) raw.clearBuffer(root.unwrap(maps), (handles + level * SPAN * SPAN + (shift > 0 ? count : 0)) * 4, Math.abs(shift) * 4);
      }
    }
  }
  /** What a level's scroll copies: a buffer, its bytes a column, where it waits in the scratch and where level 0 starts; level 0 adds its still water and base. */
  const SCROLLED = [
    [maps, 4, 0, 0],
    [maps, 4, 0, HANDLES * 4],
    [looks, 8, SPAN * SPAN * 4, 0],
    [maps, 4, 0, WATERS * 4],
    [maps, 4, 0, WETS * 4],
  ] as const;
  const SCROLLED_0 = [...SCROLLED, [stills, 4, 0, 0], [stills, 4, 0, BASE * 4]] as const;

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

  /** Moves the levels whose centre the eye has left, and returns a bit for each that moved. */
  function follow(x: number, z: number) {
    let moved = 0;
    for (let level = 0; level < LEVELS; level++) {
      const step = STEP << level;
      const centre = centres[level]!;
      // Three quarters of a step before a level moves, so pacing a border refills nothing
      if (Math.abs(x - centre[0]!) <= step * 0.75 && Math.abs(z - centre[1]!) <= step * 0.75) continue;
      centre[0] = Math.round(x / step) * step;
      centre[1] = Math.round(z / step) * step;
      moved |= 1 << level;
    }
    for (let level = 0; level < LEVELS; level++) {
      const half = (SPAN / 2) << level;
      const origin = origins[level]!;
      origin.x = centres[level]![0]! - half;
      origin.y = centres[level]![1]! - half;
    }
    // The felled trees' bits reach as far as level 3, the farthest that grows them by word
    recipes.centre(centres[3]![0]!, centres[3]![1]!);
    return moved;
  }

  /**
   * The packed column at a point as the finest level that holds it read last, from level 2 out, or
   * undefined before the levels reach the CPU or past the farthest.
   */
  function packedAt(x: number, z: number, finest = 2) {
    if (!farColumns) return undefined;
    for (let level = finest; level < LEVELS; level++) {
      const cx = Math.floor((x - farCorners[level]![0]!) / 2 ** level);
      const cz = Math.floor((z - farCorners[level]![1]!) / 2 ** level);
      if (cx >= 0 && cz >= 0 && cx < SPAN && cz < SPAN) return farColumns[(level * SPAN + cz) * SPAN + cx]!;
    }
    return undefined;
  }

  return {
    maps,
    /** The trees grown from recipes, which the volume, the rings and the twigs read. */
    recipes,
    /** The run lists of edited columns: each map cell's handle in the first words, as `runs.ts` lays them out. */
    looks,
    /** Level 0's still water as generated, in the first `SPAN²` words. */
    stills,
    pools,
    records: recorded,
    beds,
    rims,
    seas,
    volume,
    where,
    origins,
    voxelAt,
    uneditedAt,
    shelterAt,
    fieldIn,
    /** Each volume column's ground under any tree, by its place in the volume. */
    grounds,
    /** How many frames raised the grounds so far: the volume filled again or was edited. */
    get raised() {
      return raised;
    },

    /**
     * Records what this frame changes: maps and voxels for the levels that followed the eye, then
     * the edits over them, those made since the last frame unless the cells were filled again.
     * Returns `stale`, a bit for the volume and one for each level's ring whose faces are now
     * stale, `moved`, a bit for each level that followed the eye, and `wet`, a bit for each level
     * whose water words changed, as rings are numbered, `strips`, of each level that did not move,
     * the strips of its map those words changed in, `edited`, whether edits or a shape that
     * landed changed the land itself, `patched`, whether edits filled any map's columns again,
     * `touched`, the cells of each level the lays laid land over or a burn filled again, as
     * `Edits` has them, and `burnt`, a bit for each level a burn filled columns of again.
     */
    record(frame: Frame, x: number, y: number, z: number) {
      editor?.take();
      const columns = far.take();
      if (columns) {
        farColumns = columns;
        for (let level = 0; level < LEVELS; level++) {
          farCorners[level]![0] = farAsked[level]![0]!;
          farCorners[level]![1] = farAsked[level]![1]!;
        }
        untiled = (1 << LEVELS) - 1;
        refilled |= refilledAsked;
        refilledAsked = 0;
        patchedAsked.forEach((asked, level) => {
          const edges = patched[level]!;
          edges.splice(0, 4, Math.min(edges[0]!, asked[0]!), Math.min(edges[1]!, asked[1]!), Math.max(edges[2]!, asked[2]!), Math.max(edges[3]!, asked[3]!));
          asked.splice(0, 4, Infinity, Infinity, -Infinity, -Infinity);
        });
      }
      const burns = burning;
      burning = 0;
      const whole = forced;
      const moved = follow(x, z) | whole;
      forced = 0;
      // A burn generated ahead fills the levels it generated whole that kept their places
      const reads = burns ? readsAhead(burns) & ~moved : 0;
      if (!burns) generateAhead(frame, moved);
      if (reads !== using) ahead.writePartial({ reads });
      using = reads;
      // The volume fills again as level 0 moves, as its floor does or where a burn meets it
      const [vx, vz] = [origins[0]!.x + MARGIN, origins[0]!.y + MARGIN];
      const scorched = burnRects[0]!;
      const burnsVolume = (burns & 1) !== 0 && scorched[0]! < vx + VOLUME && scorched[2]! > vx && scorched[1]! < vz + VOLUME && scorched[3]! > vz;
      const shifted = rise(y, vx, vz) || (moved & 1) !== 0 || burnsVolume;
      const edited = editor?.changed() ?? false;
      if (moved === 0 && !shifted && !edited && !burns) {
        editor?.capture(frame);
        far.capture(frame);
        return { stale: 0, moved, wet: 0, strips: unchanged, edited: false, patched: false, scrolled: 0, touched: untouched, burnt: 0 };
      }

      if (moved) scroll(frame, moved, whole);
      for (let level = 0; level < LEVELS; level++) if ((burns >> level) & 1) editor?.relay(level, ...(burnRects[level]! as [number, number, number, number]));
      editor?.upload(origins, kept, redone, floor, moved, shifted, counts);
      const burnt = burnColumns(burns);
      where.write({ levels: origins, kept, redone, burned, moved, floor, edits: counts.edits });

      let pass = frame.encoder.beginComputePass();
      if (moved || counts.patches || burnt) {
        const count = !tiled || whole || counts.patches || counts.edits || counts.landed || burnt ? 0 : uploadTiles(moved);
        if (count) {
          fillTiles.with(pass).dispatchWorkgroups(count);
          shapeTiles.with(pass).dispatchWorkgroups(count);
        } else {
          fillMaps.with(pass).dispatchWorkgroups(MAP_TILES, MAP_TILES, LEVELS);
          shape.with(pass).dispatchWorkgroups(MAP_TILES, MAP_TILES, LEVELS);
        }
      }
      if (shifted || counts.refill) {
        // A move that keeps the land as generated slides the cells it keeps
        const [x, z] = [origins[0]!.x + MARGIN, origins[0]!.y + MARGIN];
        const [dx, dz, dy] = [x - generatedAt[0]!, z - generatedAt[1]!, floor - generatedAt[2]!];
        const slid = tiled && (whole & 1) === 0 && !burnsVolume && dx % 4 === 0 && Math.abs(dx) < VOLUME && Math.abs(dz) < VOLUME && Math.abs(dy) < STOREYS;
        if (slid) {
          slide.write(d.vec3i(dx / 4, dz, dy));
          scrollVolume.with(pass).dispatchWorkgroups(VOLUME / 16, VOLUME / 8, STOREYS / 8);
        } else fillVolume.with(pass).dispatchWorkgroups(VOLUME / 16, VOLUME / 8, STOREYS / 8);
        pass.end();
        if (!slid || dx !== 0 || dz !== 0 || dy !== 0) root.unwrap(frame.encoder).copyBufferToBuffer(root.unwrap(volume), 16, root.unwrap(generated), 0, VOLUME * VOLUME * STOREYS);
        generatedAt.splice(0, 3, x, z, floor);
        if (shifted) editor?.copy(frame);
        pass = frame.encoder.beginComputePass();
      }
      editor?.apply(pass, counts);
      if (shifted || counts.edits || counts.refill) {
        raise.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
        raised++;
        shelter.with(pass).dispatchWorkgroups(SHELTER / 4, SHELTER / 4, LAYERS / 4);
      }
      pass.end();
      editor?.capture(frame);
      // The CPU's copy follows the maps as they move and as edits are laid over them
      if (moved || counts.patches || burnt) {
        for (let level = 0; level < LEVELS; level++) {
          const [origin, redo, asked] = [origins[level]!, redone[level]!, patchedAsked[level]!];
          farAsked[level]![0] = origin.x;
          farAsked[level]![1] = origin.y;
          for (const rect of [counts.patches ? redo : undefined, (burnt >> level) & 1 ? burned[level]! : undefined]) {
            if (!rect || rect.x >= rect.z || rect.y >= rect.w) continue;
            const [x0, z0, x1, z1] = [origin.x + (rect.x << level), origin.y + (rect.y << level), origin.x + (rect.z << level), origin.y + (rect.w << level)];
            asked.splice(0, 4, Math.min(asked[0]!, x0), Math.min(asked[1]!, z0), Math.max(asked[2]!, x1), Math.max(asked[3]!, z1));
          }
        }
        refilledAsked |= whole;
        far.request();
      }
      far.capture(frame);

      // A ring is stale when its level moved. A patched map or a shape that landed lists none again
      // whole: the lays that lay the edits over the columns filled again list their rings' tiles
      // again, and the finer rings' tiles under them, which read their parents' tops
      const rings = moved << 1;
      // The levels whose water words changed: those that moved, every one where edits fill the maps
      // again, and those the lays that ran laid
      const wet = (moved << 1) | (counts.patches ? ((1 << LEVELS) - 1) << 1 : 0) | (counts.laid << 1);
      // The volume's faces follow its cells alone, never the water laid over the maps
      // The levels that only scrolled, their maps kept but for the columns that came in or were redone
      let scrolled = counts.landed || counts.patches || counts.edits ? 0 : moved & ~whole;
      for (let level = 0; level < LEVELS; level++) {
        const keep = kept[level]!;
        if (!(keep.x < keep.z && keep.y < keep.w)) scrolled &= ~(1 << level);
      }
      return { stale: rings | (shifted || counts.refill || counts.edits > 0 ? 1 : 0), moved, wet, strips: counts.strips, edited: counts.edits > 0 || counts.landed, patched: counts.patches > 0, scrolled, touched: counts.touched, burnt };
    },

    /**
     * The highest land `level` may draw within `reach` of `x, z` either way, with a tree on it, and
     * the shapes and cells set there; undefined until the levels reach the CPU, or past the
     * columns `level` read last.
     */
    highestWithin(level: number, x: number, z: number, reach: number) {
      if (!farColumns) return undefined;
      const tile = TILE << level;
      const [left, back] = farCorners[level]!;
      const [x0, z0] = [Math.floor((x - reach - left!) / tile), Math.floor((z - reach - back!) / tile)];
      const [x1, z1] = [Math.floor((x + reach - left!) / tile), Math.floor((z + reach - back!) / tile)];
      if (x0 < 0 || z0 < 0 || x1 >= TILES || z1 >= TILES) return undefined;
      if ((untiled >> level) & 1) {
        untiled &= ~(1 << level);
        retile(level, left!, back!, tile);
      }
      let top = 0;
      const tops = tileTops[level]!;
      for (let tz = z0; tz <= z1; tz++) for (let tx = x0; tx <= x1; tx++) top = Math.max(top, tops[tz * TILES + tx]!);
      return Math.max(top + Math.max(TREETOP, recipes.tallest + REACH_SLOPE), editor?.raisedWithin(x - reach, z - reach, x + reach, z + reach) ?? 0);
    },

    poolOf: (bx: number, bz: number) => editor?.poolOf(bx, bz) ?? -1,
    claim: (bx: number, bz: number) => editor?.claim(bx, bz) ?? -1,
    claimedOf: (bx: number, bz: number) => editor?.claimedOf(bx, bz) ?? -1,
    touched: (bx: number, bz: number) => editor?.touched(bx, bz) ?? false,
    release: (bx: number, bz: number) => editor?.release(bx, bz) ?? false,
    unbed: (bx: number, bz: number, index: number) => editor?.unbed(bx, bz, index),
    bedding: (index: number) => editor?.bedding(index) ?? false,
    watered: (bx: number, bz: number) => editor?.watered(bx, bz),
    bed: (bx: number, bz: number, index: number) => editor?.bed(bx, bz, index),
    get bedded() {
      return editor?.bedded ?? [];
    },
    get edited() {
      return editor?.edited ?? [];
    },
    /** Whether the pools have room for the water of another edit; edits are refused once they have not. */
    get roomy() {
      return editor?.roomy ?? true;
    },
    /** Whether edits lay over the maps yet; the player's are refused until they do. */
    get laying() {
      return editor?.laying ?? true;
    },

    /** The height of the volume's lowest layer. */
    get floor() {
      return floor;
    },

    /**
     * Burns big blasts' footprints, up to `BLASTS` of them, into the land: the levels that hold a
     * footprint that came or went since the last burn fill again at the next frame over the
     * footprint's columns, and the volume where it meets the footprint.
     */
    burn(sites: readonly Burn[]) {
      const held = sites.slice(-BLASTS);
      const changed = changedOf(burnt, held);
      for (const [x0, z0, x1, z1] of changed) editor?.regenerated(x0, z0, x1, z1);
      burning |= scorched(changed, burnRects);
      burnt = held;
      blasts.write({ count: held.length, sites: Array.from({ length: BLASTS }, (_, n) => (held[n] ? d.vec4f(held[n].x, held[n].z, held[n].reach, held[n].seed) : d.vec4f())) });
    },

    /**
     * Generates ahead, a few tiles a frame, the columns a burn adding `site` to the footprints
     * burnt now fills, so the frame it burns reads them instead of generating them. A burn of
     * other sites, or levels that moved before it, generates as before.
     */
    prepare(site: Burn) {
      plan(site);
    },

    /**
     * Fells the world's recipe tree whose trunk stands nearest the point `x, z`, in cells: the
     * levels that hold it, and the volume with level 0, fill again without it at the next frame.
     */
    fell(x: number, z: number) {
      recipes.fell(x, z);
      const reach = 24;
      editor?.regenerated(x - reach, z - reach, x + reach, z + reach);
      for (let level = 0; level < LEVELS; level++) {
        const half = (SPAN / 2) << level;
        const [cx, cz] = centres[level]!;
        if (Math.max(Math.abs(x - cx!), Math.abs(z - cz!)) < half + reach) forced |= 1 << level;
      }
    },

    /** Fills the levels `levels` has a bit for again at the next frame, the volume with level 0: for timing. */
    refill(levels: number) {
      forced |= levels;
    },

    /**
     * The surface at a point, the land's or the sea's over water, and the kind of the land's top,
     * to the finest level's cells from level 2 out; undefined until the levels are read back.
     */
    surfaceAt(x: number, z: number): Surface | undefined {
      const column = packedAt(x, z);
      return column === undefined ? undefined : { height: Math.max(column & HEIGHT_MASK, SEA), kind: (column >>> KIND_SHIFT) & KIND_MASK };
    },

    /** Whether a tree stands in the grove at a column, from the level whose cells are groves, or undefined before it is read back. */
    treeAt(x: number, z: number) {
      const column = packedAt(x, z, Math.log2(GROVE));
      return column === undefined ? undefined : column >>> TREE_SHIFT !== 0;
    },

    /** `surfaceAt`'s height alone, with no object made. */
    heightAt(x: number, z: number) {
      const column = packedAt(x, z);
      return column === undefined ? undefined : Math.max(column & HEIGHT_MASK, SEA);
    },

    /** The land's height at a column from the finest level read back, or undefined before any is. */
    landAt(x: number, z: number) {
      const column = packedAt(x, z, 0);
      return column === undefined ? undefined : column & HEIGHT_MASK;
    },

    // Compiled a few at a time, so a loading screen keeps its frames
    initAsync: () => pipelines.compile([fillMaps, shape, fillVolume, raise, shelter, ...(editor ? [editor] : [])]),
    /**
     * Compiles what the first frames do without: the moves that fill only the tiles and slide the
     * volume, which fill all of them until then, and the editor's laying, with what frees its lists.
     */
    later: () =>
      Promise.all([
        pipelines.compile([fillTiles, shapeTiles, scrollVolume, prepare]).then(() => {
          tiled = true;
        }),
        editor?.later([release]),
      ]).then(() => undefined),

    destroy() {
      for (const made of [maps, store.heap, looks, stills, pools, beds, rims, seas, scratch, tiles, volume, generated, roofs, grounds, shelters, far, prepared]) made.destroy();
      editor?.destroy();
    },
  };
}

export type Terrain = ReturnType<typeof create>;
export interface Surface {
  height: number;
  kind: number;
}
