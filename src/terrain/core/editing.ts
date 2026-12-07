import type { Frame, pipelines } from '@typegpu/kit';
import type { d, TgpuBuffer, TgpuComputePass, TgpuMutable, TgpuUniform } from 'typegpu';
import type { Row } from '../../app/rows.ts';
import type { Lake, Survey } from '../../water/lakes.ts';
import type { WaterPools } from '../../water/pools.ts';
import type { Recipes } from '../../world/recipes.ts';
import type { Store } from '../../world/runs.ts';
import type { Volume, Where } from './layout.ts';

type Records = WaterPools['records'];

export interface Editing {
  readonly where: TgpuUniform<typeof Where>;
  readonly volume: TgpuBuffer<typeof Volume>;
  readonly cells: TgpuMutable<typeof Volume>;
  readonly map: TgpuMutable<d.WgslArray<d.U32>>;
  readonly looks: TgpuMutable<d.WgslArray<d.Vec2u>>;

  readonly pools: TgpuMutable<WaterPools['pools']['dataType']>;
  /** Level 0 still-water tops where there is no tile water */
  readonly stills: TgpuMutable<d.WgslArray<d.U32>>;
  readonly records: Records;
  readonly water: WaterPools;

  readonly blastedAt: (xz: d.v2f) => d.v4f;
  /** Level 0's shaped column and still-water top before edits, from this frame's fill */
  readonly landAt: (xz: d.v2i) => d.v2u;

  readonly beds: TgpuMutable<d.WgslArray<d.F32>>;
  readonly rims: TgpuMutable<d.WgslArray<d.Vec2f>>;
  readonly seas: TgpuMutable<d.WgslArray<d.U32>>;
  readonly store: Store;
  readonly recipes: Recipes;
  /** Called after the initial mirror exhausts its retries */
  readonly onMirrorFailure?: (error: unknown) => void;
}

export interface Edits {
  edits: number;
  /** Changed places to refill and lay over the maps */
  patches: number;
  refill: boolean;
  /** A new shape also invalidates the far terrain */
  landed: boolean;

  /** One bit per level whose water words were laid this frame, including deferred work */
  laid: number;
  /** One bit per STRIP rows of each level changed by fills or lays */
  strips: Uint32Array;
  /** Land bounds per level as [x0, z0, x1, z1], empty when x1 <= x0 */
  touched: Int32Array;
}

/**
 * Take the previous volume copy before upload. Upload before writing the terrain uniform,
 * copy after the volume fills, then apply edits. Capture once per frame
 */
export interface Editor {
  take(): void;
  /** Terminal error from the initial mirror */
  readonly error: unknown;
  /** A retry needs a fresh copy of the generated volume before edits */
  readonly needsCopy: boolean;

  /** Once any land has been edited, map cells may hold run lists */
  readonly listing: boolean;
  /** Includes queued water and map work as well as new journal entries */
  changed(): boolean;
  /** Brick revision applied to every map at the last upload */
  readonly laid: number;

  /**
   * Moved levels retain the post-scroll rectangle in kept. Writes counts and the refill bounds
   * for changed edits into redone
   */
  upload(
    origins: readonly d.v4i[],
    kept: readonly d.v4i[],
    redone: d.v4i[],
    floor: number,
    moved: number,
    shifted: boolean,
    counts: Edits,
  ): void;
  copy(frame: Frame): void;
  apply(pass: TgpuComputePass, counts: Edits): void;
  capture(frame: Frame): void;

  /** Top of the highest edited cell in the rectangle, or zero */
  raisedWithin(x0: number, z0: number, x1: number, z1: number): number;
  /** Invalidate generated terrain inside these world bounds */
  regenerated(x0: number, z0: number, x1: number, z1: number): void;
  /** Reapply edits within these world bounds on the next upload */
  relay(level: number, x0: number, z0: number, x1: number, z1: number): void;

  /** Returns -1 until the GPU has written the claimed slot's depths */
  poolOf(bx: number, bz: number): number;
  /** Includes unwritten slots. Returns -1 if unclaimed */
  claimedOf(bx: number, bz: number): number;
  touched(bx: number, bz: number): boolean;
  /**
   * Releases an unedited tile to its generated water or settled record on the next upload.
   * A tile with a record keeps its slot until atRecord confirms its water matches
   */
  release(bx: number, bz: number, atRecord?: boolean): boolean;
  /**
   * Replace a sleeping tile's depth field with one water level on the next upload.
   * Edited tiles keep their slots
   */
  settle(bx: number, bz: number, index: number, lake?: boolean): boolean;

  /** Settling into the lake banks the tile's water. Owned records follow the lake's drawn level */
  lake: Lake | undefined;
  survey: Survey;
  recorded(bx: number, bz: number): boolean;

  /** Cancel queued bed work only if this index still belongs to the tile */
  unbed(bx: number, bz: number, index: number): void;
  bedding(index: number): boolean;
  /** Reserve a slot for departing window water. Returns -1 when the pools are full */
  claim(bx: number, bz: number): number;
  /** Publish depths written by the window for the next map lay */
  watered(bx: number, bz: number): void;

  /** Edits reach only the volume until the map pipelines are ready */
  readonly edits: Row;
  /** Queue beds and rims for the next upload. A new slot starts with generated water over the previous bed */
  bed(bx: number, bz: number, index: number, generation: number, attempt: number): void;
  /** Entries are [awake index, tile key, generation, attempt] */
  readonly bedded: readonly (readonly [number, number, number, number])[];
  /** Tile keys edited since the previous upload */
  readonly edited: readonly number[];

  /** Compile the volume edit pipelines needed at startup */
  initAsync(): Promise<unknown>;
  /** Compile the tile pipelines and their consumers. Map updates and scrolls wait until they are ready */
  later(also: readonly pipelines.Warmable[]): Promise<void>;
  destroy(): void;
}
