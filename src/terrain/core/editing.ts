import type { Frame, pipelines } from '@typegpu/kit';
import type { d, TgpuBuffer, TgpuComputePass, TgpuMutable, TgpuUniform } from 'typegpu';
import type { Row } from '../../app/rows.ts';
import type { Lake, Survey } from '../../water/lakes.ts';
import type { WaterPools } from '../../water/pools.ts';
import type { Recipes } from '../../world/recipes.ts';
import type { Store } from '../../world/runs.ts';
import type { Volume, Where } from './layout.ts';

/** Reads and writes the slots' records in `pool`, which `store` allocates. */
type Records = WaterPools['records'];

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
  readonly pools: TgpuMutable<WaterPools['pools']['dataType']>;
  /** Level 0's still tops, which the window reads where no tile holds water: see `Terrain.stills`. */
  readonly stills: TgpuMutable<d.WgslArray<d.U32>>;
  /** The slots' records in the pools. */
  readonly records: Records;
  readonly water: WaterPools;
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
  /** Called if the initial volume mirror exhausts its retries without adopting a copy. */
  readonly onMirrorFailure?: (error: unknown) => void;
}

/** What an editor puts into the volume and maps this frame, for the terrain's `Where`. */
export interface Edits {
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
  /** The error that ended the initial volume mirror after retries, if any. */
  readonly error: unknown;
  /** Whether an initial volume mirror retry needs the pure generated volume copied before edits apply. */
  readonly needsCopy: boolean;
  /** Whether any land was ever edited, so map cells may hold run lists. */
  readonly listing: boolean;
  /** Whether the land was edited since the last call. */
  changed(): boolean;
  /** The revision of the bricks every level's map has had laid over it, as of the last upload. */
  readonly laid: number;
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
   * tile to claim: the tile holds the generator's water from the next upload, or its record's. An
   * edited tile keeps its slot, and so does one with a record to settle again, unless `atRecord`
   * says its water stands at the record's level; returns whether it was given back.
   */
  release(bx: number, bz: number, atRecord?: boolean): boolean;
  /**
   * Keeps the water of the tile at `bx, bz`, asleep and last awake as index `index`, as its record
   * of one level and gives back its slot, as `release` does: the tile holds its record's water from
   * the next upload, and the far map, the beds and the window read that in place of the
   * generator's. An edited tile keeps its slot; returns whether it settled.
   */
  settle(bx: number, bz: number, index: number, lake?: boolean): boolean;
  /**
   * The lake whose reservoir owns tiles past the fine water: a settle into it keeps the record at
   * its drawn level and banks the tile's water, a tile it owns given its water leaves it, and the
   * owned tiles' records take the level it wants drawn at the next upload.
   */
  lake: Lake | undefined;
  /** Reads the generator's columns over blocks for a lake to find its extent, as `lakes.Survey` says. */
  survey: Survey;
  /** Whether the tile at `bx, bz` has a record of settled water. */
  recorded(bx: number, bz: number): boolean;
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
  /** Laying edits over the maps, which `later` compiles: until it is ready an edit reaches the volume alone. */
  readonly edits: Row;
  /**
   * Lays the heights of the tile at `bx, bz` into the beds of awake tile `index`, and the land
   * past its sides into its rims, at the next upload; the first time, gives the tile a slot of
   * its own water and lays the generator's into it, over the land as it was.
   */
  bed(bx: number, bz: number, index: number, generation: number, attempt: number): void;
  /** The awake tiles bedded in this frame's upload, by index and key. */
  readonly bedded: readonly (readonly [number, number, number, number])[];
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
