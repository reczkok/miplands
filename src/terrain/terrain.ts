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

export { AWAKE, LAKE_MASKS, MASKS_AT, MEMBERS_AT, POOLS, RECORD, RESTS, SETTLE, SETTLED_ENTRIES, SETTLED_PROBES, SETTLED_SIDE, settledEntryOf, settledIn, settledKeyOf, SIDES_SHIFT, SKY, TileWater } from '../water/pools.ts';
export { BLASTS, CROWNED, HANDLES, levelReach, LEVELS, MARGIN, octaveOf, SHELVES, SPAN, STEP, STRIP, UNDER_BAND, WATERS, WETS } from './core/layout.ts';
export { groundKind, grovesNear, grownFrom, shapedColumn } from './core/shaping.ts';
export { hiddenBy, LOOKS, overhead } from './core/shelter.ts';
export type { Burn } from './core/burns.ts';
export type { Editing, Editor } from './core/editing.ts';
export type { Surface } from './core/far.ts';

/** A level's bit among the rings `record`'s `stale` names, from bit 1; bit 0 is the volume's. */
const ringOf = (levels: number) => levels << 1;
const VOLUME_STALE = 1;

export interface TerrainOptions {
  /** Called if the initial volume mirror exhausts its retries without adopting a copy. */
  readonly onMirrorFailure?: (error: unknown) => void;
  /** Allocates full `128³` ping-pong radiance fields for live-toggleable multi-bounce GI. Default false. */
  readonly giAllocated?: boolean;
}

/** Creates the terrain. */
export function create(root: TgpuRoot, edit?: (editing: Editing) => Editor, recipes: Recipes = recipesOf.create(root), options?: TerrainOptions) {
  const water = createPools(root);
  const { pools, beds, rims, seas, records: recorded } = water;
  const pool = pools.as('mutable');
  const where = root.createUniform(Where);
  /**
   * Whether the moves fill only the tiles they uncover and slide the volume, which the fills'
   * kernels do from the load, once `later` has compiled what generates a burn ahead.
   */
  const tileRow = row('tiles');
  const levels = levelsOf.create(recipes);
  const { origins, kept, redone } = levels;
  const burns = burnsOf.create(root, where, levels, tileRow);
  const maps = mapsOf.create(root, { where, levels, burns, recipes, pool });
  const volume = volumeOf.create(root, { where, levels, maps, recipes });
  const shelter = shelterOf.create(root, { where, maps, volume });
  const giFields = giOf.createFields(root, { where, allocated: options?.giAllocated ?? false });
  const { store } = maps;

  const editor = edit?.({ where, cells: volume.cells, map: maps.map, looks: maps.look, pools: pool, stills: maps.still, records: recorded, water, volume: volume.volume, blastedAt: burns.blastedAt, landAt: maps.landAt, beds: beds.as('mutable'), rims: rims.as('mutable'), seas: seas.as('mutable'), store, recipes, onMirrorFailure: options?.onMirrorFailure });
  const far = farOf.create(root, { maps, levels, recipes, editor });
  /** No strips of any level changed. */
  const unchanged = new Uint32Array(LEVELS);
  const counts: Edits = { edits: 0, patches: 0, refill: false, landed: false, laid: 0, strips: new Uint32Array(LEVELS), touched: new Int32Array(LEVELS * 4) };
  const untouched = new Int32Array(LEVELS * 4);

  /** Levels to fill again at the next frame though the eye kept to them, a bit each. */
  let forced = 0;
  /** Rings to list their trees again at the next frame, a bit each from bit 1, as `record`'s `stale` names them. */
  let relisted = 0;

  return {
    maps: maps.maps,
    /** The trees grown from recipes, which the volume, the rings and the twigs read. */
    recipes,
    /** The run lists of edited columns: each map cell's handle in the first words, as `runs.ts` lays them out. */
    looks: maps.looks,
    /** Level 0's still water as generated, in the first `SPAN²` words. */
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
    giFields,
    bounceAt: giFields.bounceAt,
    fieldIn: shelter.fieldIn,
    /** Each volume column's ground under any tree, by its place in the volume. */
    grounds: volume.grounds,
    /** The error that ended the initial volume mirror after retries, if any. */
    get mirrorError() {
      return editor?.error;
    },

    /** The revision of the bricks the maps the CPU reads were laid over: an edit after it may not show in `surfaceAt`, `heightAt` and `landAt` yet. */
    get mapsRevision() {
      return far.revision;
    },

    /** How many frames raised the grounds so far: the volume filled again or was edited. */
    get raised() {
      return volume.raised;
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
      far.take();
      const burning = burns.take();
      const whole = forced;
      const moved = levels.follow(x, z) | whole;
      forced = 0;
      const listed = relisted;
      relisted = 0;
      burns.readAhead(frame, burning, moved);
      // The volume fills again as level 0 moves, as its floor does or where a burn meets it
      const [vx, vz] = [origins[0]!.x + MARGIN, origins[0]!.y + MARGIN];
      const burnsVolume = (burning & 1) !== 0 && burns.meetsVolume(vx, vz);
      const shifted = volume.rise(y, far.landUnder(vx, vz)) || (moved & 1) !== 0 || burnsVolume;
      const edited = editor?.changed() ?? false;
      const retryCopy = editor?.needsCopy ?? false;
      if (moved === 0 && !shifted && !edited && !burning && !retryCopy) {
        editor?.capture(frame);
        far.capture(frame);
        return { stale: listed, moved, wet: 0, strips: unchanged, edited: false, patched: false, scrolled: 0, touched: untouched, burnt: 0 };
      }

      if (moved) maps.scroll(frame, moved, whole, editor?.listing ?? false);
      for (let level = 0; level < LEVELS; level++) if ((burning >> level) & 1) editor?.relay(level, ...burns.cellsOf(level));
      editor?.upload(origins, kept, redone, volume.floor, moved, shifted || retryCopy, counts);
      if (!editor) counts.touched.fill(0);
      const burnt = burns.columns(burning, counts.touched);
      where.write({ levels: origins, kept, redone, burned: burns.burned, moved, floor: volume.floor, edits: counts.edits });

      let pass = frame.encoder.beginComputePass();
      if (moved || counts.patches || burnt) maps.fill(pass, moved, tileRow.ready && !whole && !counts.patches && !counts.edits && !counts.landed && !burnt);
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
      // The CPU's copy follows the maps as they move and as edits are laid over them
      // and as the edits laid over them come to a revision no read has had
      const laid = editor?.laid ?? 0;
      if (moved || counts.patches || burnt || laid > far.askedRevision) {
        for (let level = 0; level < LEVELS; level++) {
          if (counts.patches) far.patch(level, redone[level]!);
          if ((burnt >> level) & 1) far.patch(level, burns.burned[level]!);
        }
        far.ask(frame, whole, laid);
      }
      far.capture(frame);

      // A ring is stale when its level moved. A patched map or a shape that landed lists none again
      // whole: the lays that lay the edits over the columns filled again list their rings' tiles
      // again, and the finer rings' tiles under them, which read their parents' tops
      const rings = ringOf(moved);
      // The levels whose water words changed: those that moved, every one where edits fill the maps
      // again, and those the lays that ran laid
      const wet = ringOf(moved) | (counts.patches ? ringOf((1 << LEVELS) - 1) : 0) | ringOf(counts.laid);
      // The volume's faces follow its cells alone, never the water laid over the maps
      // The levels that only scrolled, their maps kept but for the columns that came in or were redone
      let scrolled = counts.landed || counts.patches || counts.edits ? 0 : moved & ~whole;
      for (let level = 0; level < LEVELS; level++) if (!levels.keeps(level)) scrolled &= ~(1 << level);
      const stale = rings | listed | (shifted || counts.refill || counts.edits > 0 ? VOLUME_STALE : 0);
      return { stale, moved, wet, strips: counts.strips, edited: counts.edits > 0 || counts.landed, patched: counts.patches > 0, scrolled, touched: counts.touched, burnt };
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
    /** Whether edits lay over the maps yet; the player's are refused until they do. */
    get laying() {
      return editor?.edits.ready ?? true;
    },

    /** The terrain's rows: its tiled moves, and its editor's laying of edits. */
    get rows() {
      return { tiles: tileRow, edits: editor?.edits };
    },

    /** The height of the volume's lowest layer. */
    get floor() {
      return volume.floor;
    },

    /**
     * Burns big blasts' footprints, up to `BLASTS` of them, into the land: the levels that hold a
     * footprint that came or went since the last burn fill again at the next frame over the
     * footprint's columns, and the volume where it meets the footprint.
     */
    burn(sites: readonly Burn[]) {
      burns.burn(sites, (x0, z0, x1, z1) => editor?.regenerated(x0, z0, x1, z1));
    },

    /**
     * Generates ahead, a few tiles a frame, the columns a burn adding `site` to the footprints
     * burnt now fills, so the frame it burns reads them instead of generating them. A burn of
     * other sites, or levels that moved before it, generates as before.
     */
    prepare(site: Burn) {
      burns.plan(site);
    },

    /**
     * Fells the world's tree whose trunk stands nearest the point `x, z`, in cells, for the session:
     * the rings that hold it list their trees again without it at the next frame. The volume keeps
     * the cells it holds, which the edits that took the tree away set, or `regenerate` fills again.
     */
    fell(x: number, z: number) {
      recipes.fell(x, z);
      for (let level = 0; level < LEVELS; level++) if (levels.holds(level, x, z)) relisted |= ringOf(1 << level);
    },

    /** Fills the levels that hold the column `x, z`, and the volume with level 0, again at the next frame as the land generates them, the edits laid over again. */
    regenerate(x: number, z: number) {
      editor?.regenerated(x - TREE_REACH, z - TREE_REACH, x + TREE_REACH, z + TREE_REACH);
      for (let level = 0; level < LEVELS; level++) if (levels.holds(level, x, z)) forced |= 1 << level;
    },

    /** Fills the levels `levels` has a bit for again at the next frame, the volume with level 0: for timing. */
    refill(levels: number) {
      forced |= levels;
    },

    surfaceAt: far.surfaceAt,
    treeAt: far.treeAt,
    heightAt: far.heightAt,
    landAt: far.landAt,

    // Compiled a few at a time, so a loading screen keeps its frames
    initAsync: () => pipelines.compile([maps.fillMaps, maps.shape, volume.fillVolume, volume.raise, shelter.shelter, ...(editor ? [editor] : [])]),
    /**
     * Compiles what the first frames do without: generating a burn ahead, which the moves that
     * fill only the tiles and slide the volume wait for, filling all of them until then, and the
     * editor's laying, with what frees its lists.
     */
    later: () =>
      Promise.all([
        tileRow.start(() => pipelines.compile([burns.prepare])),
        editor?.later([maps.release]),
      ]).then(() => undefined),

    destroy() {
      for (const made of [maps.maps, store.heap, maps.looks, maps.stills, water, maps.scratch, maps.tiles, volume.volume, volume.generated, volume.roofs, volume.grounds, shelter.shelters, giFields, far.far, burns.prepared]) made.destroy();
      editor?.destroy();
    },
  };
}

export type Terrain = ReturnType<typeof create>;
