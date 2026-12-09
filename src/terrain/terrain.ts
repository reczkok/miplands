import { pipelines, type Frame } from '@typegpu/kit';
import type { TgpuRoot } from 'typegpu';
import { row } from '../app/rows.ts';
import type { Lake, Survey } from '../water/lakes.ts';
import { create as createPools } from '../water/pools.ts';
import * as recipesOf from '../world/recipes.ts';
import type { Recipes } from '../world/recipes.ts';
import * as burnsOf from './core/burns.ts';
import type { Burn } from './core/burns.ts';
import type { Editing, Editor, Edits } from './core/editing.ts';
import * as farOf from './core/far.ts';
import * as giOf from './core/gi.ts';
import { LEVELS, MARGIN, TREE_REACH, Where } from './core/layout.ts';
import * as levelsOf from './core/levels.ts';
import * as mapsOf from './core/maps.ts';
import * as shelterOf from './core/shelter.ts';
import * as volumeOf from './core/volume.ts';

export {
  AWAKE,
  LAKE_MASKS,
  MASKS_AT,
  MEMBERS_AT,
  RESTS,
  SETTLE,
  SETTLED_ENTRIES,
  SETTLED_PROBES,
  settledEntryOf,
  settledKeyOf,
  SIDES_SHIFT,
  SKY,
  TileWater,
} from '../water/pools.ts';
export {
  BLASTS,
  CROWNED,
  HANDLES,
  levelReach,
  LEVELS,
  MARGIN,
  octaveOf,
  SHELVES,
  SPAN,
  spacingOf,
  STEP,
  STRIP,
  UNDER_BAND,
  WATERS,
  WETS,
} from './core/layout.ts';
export { groundKind, grovesNear, grownFrom, shapedColumn } from './core/shaping.ts';
export { hiddenBy, LAYERS as SHELTER_LAYERS, LOOKS, overhead, RISE as SHELTER_RISE, SHELTER } from './core/shelter.ts';
export type { Burn } from './core/burns.ts';
export type { Editing, Editor } from './core/editing.ts';

/** `stale` bitmask: bit 0 is the volume, ring bits start at 1 */
const ringOf = (levels: number) => levels << 1;
const VOLUME_STALE = 1;

export interface TerrainOptions {
  /** Called if the initial volume mirror runs out of retries without adopting a copy */
  readonly onMirrorFailure?: (error: unknown) => void;
  /** Allocates the `128³` ping-pong radiance fields so multi-bounce GI can toggle live */
  readonly giAllocated?: boolean;
}

export function create(root: TgpuRoot, edit?: (editing: Editing) => Editor, given?: Recipes, options?: TerrainOptions) {
  /** Recipes made here are destroyed with the terrain; given ones belong to the caller */
  const recipes = given ?? recipesOf.create(root);
  const water = createPools(root);
  const { pools, beds, rims, seas, records: recorded } = water;
  const pool = pools.as('mutable');
  const where = root.createUniform(Where);
  /** Ready once `later` compiles burn prefetch. Until then moves refill everything instead of only uncovered tiles */
  const tileRow = row('tiles');
  const levels = levelsOf.create(recipes);
  const { origins, kept, redone } = levels;
  const burns = burnsOf.create(root, where, levels, tileRow);
  const placed = { levels: origins, kept, redone, burned: burns.burned, moved: 0, floor: 0, edits: 0 };
  const maps = mapsOf.create(root, { where, levels, burns, recipes, pool });
  const volume = volumeOf.create(root, { where, levels, maps, recipes });
  const shelter = shelterOf.create(root, { where, maps, volume });
  const giFields = giOf.createFields(root, { where, allocated: options?.giAllocated ?? false });
  const { store } = maps;

  const editor = edit?.({
    where,
    cells: volume.cells,
    map: maps.map,
    looks: maps.look,
    pools: pool,
    stills: maps.still,
    records: recorded,
    water,
    volume: volume.volume,
    blastedAt: burns.blastedAt,
    landAt: maps.landAt,
    beds: beds.as('mutable'),
    rims: rims.as('mutable'),
    seas: seas.as('mutable'),
    store,
    recipes,
    onMirrorFailure: options?.onMirrorFailure,
  });
  const far = farOf.create(root, { maps, levels, recipes, editor });
  const unchanged = new Uint32Array(LEVELS);
  const counts: Edits = {
    edits: 0,
    patches: 0,
    refill: false,
    landed: false,
    laid: 0,
    strips: new Uint32Array(LEVELS),
    touched: new Int32Array(LEVELS * 4),
  };
  const untouched = new Int32Array(LEVELS * 4);

  /** Levels to refill next frame even if the eye did not move them */
  let forced = 0;
  /** Rings to relist trees next frame, as `stale` bits */
  let relisted = 0;

  return {
    maps: maps.maps,
    /** Read by the volume, the rings and the twigs */
    recipes,
    /** Packed land looks per map cell, read through `unpackLook` */
    looks: maps.looks,
    /** Level 0's generated still water in the first `SPAN²` words */
    stills: maps.stills,
    pools,
    records: recorded,
    water,
    beds,
    rims,
    seas,
    volume: volume.volume,
    where,
    origins,
    voxelAt: volume.voxelAt,
    clearTo: volume.clearTo,
    clearTintTo: volume.clearTintTo,
    roofs: volume.roofs,
    uneditedAt: maps.uneditedAt,
    shelterAt: shelter.shelterAt,
    shelterInfoAt: shelter.shelterInfoAt,
    /** The field `shelterInfoAt` samples, for a copy taken before an edit changes it */
    shelters: shelter.shelters,
    giFields,
    bounceAt: giFields.bounceAt,
    fieldIn: shelter.fieldIn,
    /** Ground height under any tree, per volume column */
    grounds: volume.grounds,
    get mirrorError() {
      return editor?.error;
    },

    /** Brick revision of the CPU map copy. Later edits may not show in `surfaceAt`, `heightAt` and `landAt` yet */
    get mapsRevision() {
      return far.revision;
    },

    /** Frames that refilled or edited the volume and raised the grounds */
    get raised() {
      return volume.raised;
    },

    /**
     * Regenerates maps and voxels for levels that followed the eye, then lays edits over them.
     * Returns:
     * - `stale`: volume bit plus ring bits whose faces are stale
     * - `moved`: levels that followed the eye
     * - `wet`: rings whose water words changed
     * - `strips`: for unmoved levels, the map strips whose water changed
     * - `edited`: edits or a landed shape changed the land
     * - `patched`: edits refilled map columns
     * - `scrolled`: levels that only scrolled and kept their maps
     * - `touched`: cells per level relaid by edits or refilled by a burn, as in `Edits`
     * - `burnt`: levels where a burn refilled columns
     */
    record(frame: Frame, x: number, y: number, z: number) {
      editor?.take();
      far.take();
      const burning = burns.take();
      const whole = forced;
      const moved = levels.follow(x, z) | whole;
      forced = 0;
      const listed = relisted;
      relisted = 0;
      burns.readAhead(frame, burning, moved);
      // Refill the volume when level 0 or the floor moves, or a burn meets it
      const [vx, vz] = [origins[0]!.x + MARGIN, origins[0]!.y + MARGIN];
      const burnsVolume = (burning & 1) !== 0 && burns.meetsVolume(vx, vz);
      const shifted = volume.rise(y, far.landUnder(vx, vz)) || (moved & 1) !== 0 || burnsVolume;
      const edited = editor?.changed() ?? false;
      const retryCopy = editor?.needsCopy ?? false;
      if (moved === 0 && !shifted && !edited && !burning && !retryCopy) {
        editor?.capture(frame);
        far.capture(frame);
        return {
          stale: listed,
          moved,
          wet: 0,
          strips: unchanged,
          edited: false,
          patched: false,
          scrolled: 0,
          touched: untouched,
          burnt: 0,
        };
      }

      if (moved) maps.scroll(frame, moved, whole, editor?.listing ?? false);
      for (let level = 0; level < LEVELS; level++) if ((burning >> level) & 1) editor?.relay(level, ...burns.cellsOf(level));
      editor?.upload(origins, kept, redone, volume.floor, moved, shifted || retryCopy, counts);
      if (!editor) counts.touched.fill(0);
      const burnt = burns.columns(burning, counts.touched);
      placed.moved = moved;
      placed.floor = volume.floor;
      placed.edits = counts.edits;
      where.write(placed);

      let pass = frame.encoder.beginComputePass();
      if (moved || counts.patches || burnt)
        maps.fill(pass, moved, tileRow.ready && !whole && !counts.patches && !counts.edits && !counts.landed && !burnt);
      if (shifted || counts.refill || retryCopy) {
        const fresh = volume.generate(pass, tileRow.ready && (whole & 1) === 0 && !burnsVolume && !retryCopy);
        pass.end();
        if (fresh) volume.keep(frame);
        if (shifted || retryCopy) editor?.copy(frame);
        pass = frame.encoder.beginComputePass();
      }
      editor?.apply(pass, counts);
      if (shifted || counts.edits || counts.refill) {
        volume.raiseGrounds(pass);
        shelter.fill(pass);
      }
      pass.end();
      editor?.capture(frame);
      // Refresh the CPU copy when maps move or a newer edit revision has been laid
      const laid = editor?.laid ?? 0;
      if (moved || counts.patches || burnt || laid > far.askedRevision) {
        for (let level = 0; level < LEVELS; level++) {
          if (counts.patches) far.patch(level, redone[level]!);
          if ((burnt >> level) & 1) far.patch(level, burns.burned[level]!);
        }
        far.ask(frame, whole, laid);
      }
      far.capture(frame);

      // Only moved levels go stale whole. Patches and landed shapes relist just the laid tiles, and
      // the finer tiles beneath that read their parents' tops
      const rings = ringOf(moved);
      const wet = ringOf(moved) | (counts.patches ? ringOf((1 << LEVELS) - 1) : 0) | ringOf(counts.laid);
      // Volume faces only follow cells, never water. Scrolled levels kept their maps except for new or redone columns
      let scrolled = counts.landed || counts.patches || counts.edits ? 0 : moved & ~whole;
      for (let level = 0; level < LEVELS; level++) if (!levels.keeps(level)) scrolled &= ~(1 << level);
      const stale = rings | listed | (shifted || counts.refill || counts.edits > 0 ? VOLUME_STALE : 0);
      return {
        stale,
        moved,
        wet,
        strips: counts.strips,
        edited: counts.edits > 0 || counts.landed,
        patched: counts.patches > 0,
        scrolled,
        touched: counts.touched,
        burnt,
      };
    },

    highestWithin: far.highestWithin,

    poolOf: (bx: number, bz: number) => editor?.poolOf(bx, bz) ?? -1,
    claim: (bx: number, bz: number) => editor?.claim(bx, bz) ?? -1,
    claimedOf: (bx: number, bz: number) => editor?.claimedOf(bx, bz) ?? -1,
    touched: (bx: number, bz: number) => editor?.touched(bx, bz) ?? false,
    release: (bx: number, bz: number, atRecord?: boolean) => editor?.release(bx, bz, atRecord) ?? false,
    settle: (bx: number, bz: number, index: number, lake?: boolean) => editor?.settle(bx, bz, index, lake) ?? false,
    get lake() {
      return editor?.lake;
    },
    set lake(lake: Lake | undefined) {
      if (editor) editor.lake = lake;
    },
    survey: (blocks: Parameters<Survey>[0]) => editor?.survey(blocks) ?? Promise.reject(new Error('no editor')),
    recorded: (bx: number, bz: number) => editor?.recorded(bx, bz) ?? false,
    unbed: (bx: number, bz: number, index: number) => editor?.unbed(bx, bz, index),
    bedding: (index: number) => editor?.bedding(index) ?? false,
    watered: (bx: number, bz: number) => editor?.watered(bx, bz),
    bed: (bx: number, bz: number, index: number, generation: number, attempt: number) => editor?.bed(bx, bz, index, generation, attempt),
    get bedded() {
      return editor?.bedded ?? [];
    },
    get edited() {
      return editor?.edited ?? [];
    },
    /** Player edits are refused until edit laying is ready */
    get laying() {
      return editor?.edits.ready ?? true;
    },

    get rows() {
      return { tiles: tileRow, edits: editor?.edits };
    },

    get floor() {
      return volume.floor;
    },

    /**
     * Burns up to `BLASTS` blast footprints into the land. Levels where a footprint appeared or went
     * refill its columns next frame, as does the volume where it overlaps
     */
    burn(sites: readonly Burn[]) {
      burns.burn(sites, (x0, z0, x1, z1) => editor?.regenerated(x0, z0, x1, z1));
    },

    /**
     * Pre-generates a few tiles per frame for a burn that adds `site`, so that burn's frame reads them
     * instead of generating. Any other burn, or a level that moves first, generates normally
     */
    prepare(site: Burn) {
      burns.plan(site);
    },

    /**
     * Removes the nearest world tree for the session and relists the rings holding it next frame.
     * Volume cells stay as the removal edits set them until `regenerate` refills them
     */
    fell(x: number, z: number) {
      recipes.fell(x, z);
      for (let level = 0; level < LEVELS; level++) if (levels.holds(level, x, z)) relisted |= ringOf(1 << level);
    },

    /** Refills the levels holding `x, z` next frame, the volume with level 0, and relays edits */
    regenerate(x: number, z: number) {
      editor?.regenerated(x - TREE_REACH, z - TREE_REACH, x + TREE_REACH, z + TREE_REACH);
      for (let level = 0; level < LEVELS; level++) if (levels.holds(level, x, z)) forced |= 1 << level;
    },

    /** Forces a refill of the `levels` bitmask next frame, for timing */
    refill(levels: number) {
      forced |= levels;
    },

    surfaceAt: far.surfaceAt,
    treeAt: far.treeAt,
    heightAt: far.heightAt,
    landAt: far.landAt,

    // Compile a few at a time so a loading screen keeps animating
    initAsync: () =>
      pipelines.compile([maps.fillMaps, maps.shape, volume.fillVolume, volume.raise, shelter.shelter, ...(editor ? [editor] : [])]),
    /** Compiles what the first frames can skip: burn prefetch, which gates partial tile refills, and edit laying */
    later: () =>
      Promise.all([tileRow.start(() => pipelines.compile([burns.prepare])), editor?.later([maps.release])]).then(() => undefined),

    destroy() {
      for (const made of [
        maps.maps,
        store.heap,
        maps.looks,
        maps.stills,
        water,
        maps.scratch,
        maps.tiles,
        volume.volume,
        volume.generated,
        volume.roofs,
        volume.grounds,
        shelter.shelters,
        giFields,
        far.far,
        burns.prepared,
      ])
        made.destroy();
      editor?.destroy();
      if (!given) recipes.destroy();
    },
  };
}

export type Terrain = ReturnType<typeof create>;
