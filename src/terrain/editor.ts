import { pipelines, readback } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import { type Blocks } from '../world/blocks.ts';
import { placeOf, tileKey } from '../world/bricks.ts';
import { VOLUME } from '../world/cells.ts';
import { BED_DEFERRED } from '../water/pools.ts';
import { row } from '../app/rows.ts';
import * as bedsOf from './editor/beds.ts';
import * as cacheOf from './editor/cache.ts';
import * as deriveOf from './editor/derive.ts';
import * as genOf from './editor/gen.ts';
import * as layOf from './editor/lay.ts';
import * as mirrorOf from './editor/mirror.ts';
import * as placesOf from './editor/places.ts';
import * as runsOf from './editor/runs.ts';
import { contextOf, SHUT } from './editor/schema.ts';
import * as settleOf from './editor/settle.ts';
import { LEVELS, MARGIN, type Editing, type Editor } from './terrain.ts';

interface EditorOptions {
  /** The brick cache's words. Default 16 MiB of them. */
  readonly size?: number;
  /** How many tiles of derived columns the pool holds at once. Default 4096, 4 MiB. */
  readonly pooled?: number;
  /** Called if the initial volume mirror exhausts its retries without adopting a copy. */
  readonly onMirrorFailure?: (error: unknown) => void;
}

/**
 * Creates the terrain's editor for `terrain.create`: it lays the bricks' rules over the volume each
 * time it fills, puts the cells set since into it, derives the columns of the tiles the edits
 * touched and lays them over the levels' maps, and mirrors the volume as filled into the blocks,
 * which lay the rules over it themselves. It beds the awake tiles' water on the derived columns,
 * keeps the records of tiles whose water settled, and draws a lake's reservoir.
 */
export function create(
  root: TgpuRoot,
  blocks: Blocks,
  editing: Editing,
  { size = cacheOf.CACHE, pooled = deriveOf.POOL, onMirrorFailure }: EditorOptions = {},
): Editor & { readonly cached: Readonly<Record<'lives' | 'copied' | 'words' | 'used' | 'derived' | 'laid' | 'pooled' | 'refused', number>> } {
  const context = contextOf(editing);
  const { water, store, records } = context;
  const { leases } = water;
  const tileOf = (key: number) => blocks.bricks.tiles.get(key);
  water.admissions.setLookup(tileOf);

  const cache = cacheOf.create(root, blocks, context, size);
  const pool = deriveOf.create(root, context, cache, pooled);
  const places = placesOf.create();
  const laying = layOf.create(root, context, pool);
  const runs = runsOf.create(root, context, pool, laying);
  const settling = settleOf.create(root, context, pool);
  const bedding = bedsOf.create(root, context, pool, { tileOf, indexTile: places.index, lakeOf: () => settling.lake });
  const gen = genOf.create(root, context, pool, { survey: settling.asked, derive: pool.asked, bed: bedding.asked, sides: bedding.askedSides, lay: laying.asked });
  const mirror = mirrorOf.create(root, blocks, context, { onInitialError: onMirrorFailure ?? editing.onMirrorFailure });
  /** The run lists the store had no room for, which kept their last, as last read. */
  const FAILED = d.memoryLayoutOf(store.heap.dataType, (heap) => heap.failed).offset;
  const refusals = readback.create(root, store.heap, { bytes: true, hz: 2, decode: (bytes) => new DataView(bytes).getUint32(FAILED, true) });

  /** Laying edits over the maps, whose kernels `later` compiles after the first frames. */
  const editRow = row('edits', { required: true });
  /** The editor's reader of the bricks' journal, the tiles its deltas changed that the next laying upload takes, and the revision every level's map has had laid over it as of the last upload. */
  const journal = blocks.bricks.reader();
  const changedTiles = new Set<number>();
  let laid = 0;
  /** Whether uploads before the kernels compiled left bricks' changes for the first upload after. */
  let postponed = false;
  /** Whether any column was ever derived, so blocks may wait to be recycled. */
  let listing = false;
  /** The tiles whose beds the water deferred, to derive and lay again; those whose water changed, to lay again; and those edited. */
  const rederive = new Set<number>();
  const watered = new Set<number>();
  let edited: number[] = [];

  /** The derived slot of a tile with edits or water of its own, `SHUT` for neither, or -1 when the frame has none left. */
  const slotFor = (key: number) => {
    const tile = tileOf(key);
    return tile || leases.at(key)?.filled ? pool.slotOf(key, tile) : SHUT;
  };
  /** The slot of a tile's own water, or `SHUT` where it holds the generator's. */
  const waterOf = (key: number) => {
    const lease = leases.at(key);
    return lease?.filled ? lease.slot : SHUT;
  };

  return {
    get error() {
      return mirror.error;
    },

    get needsCopy() {
      return mirror.needsCopy;
    },

    get listing() {
      return listing;
    },

    take() {
      bedding.take();
      edited = [];
      water.receiveBeds((key, status) => {
        if (status !== BED_DEFERRED) return;
        pool.invalidate(key);
        rederive.add(key);
        bedding.alone(key);
      });
      mirror.take();
    },

    get laid() {
      return laid;
    },

    changed: () => journal.pending || (editRow.ready && (postponed || places.pending || watered.size > 0 || bedding.waiting || water.hasRetired || settling.waiting)),

    upload(origins, kept, redone, floor, moved, shifted, counts) {
      pool.begin();
      laying.begin();
      bedding.begin();
      const corner = [origins[0]!.x + MARGIN, floor, origins[0]!.y + MARGIN] as const;
      const patched = blocks.patches(journal, corner, cache.editWords, changedTiles);
      counts.refill = shifted || patched.landed;
      counts.landed = patched.landed;
      const takeEdits = () => {
        counts.edits = counts.refill ? 0 : patched.words;
        cache.writeEdits(counts.edits);
      };
      // The places to lay: those waiting, every tile's over the columns that fill again around the
      // tiles changed, with one more each way for shaping, and those the levels that moved fill again
      places.begin(rederive);
      rederive.clear();
      // Until the kernels that lay compile, edits go into the volume, and the tiles they change,
      // those to bed and the places the moves fill wait for them
      if (!editRow.ready) {
        // A refill takes the bricks again, in a new life of the cache when this one is full
        if (counts.refill && !cache.tabulate(corner)) {
          cache.renew();
          cache.tabulate(corner);
        }
        places.moved(origins, kept, moved);
        places.defer();
        for (const redo of redone) redo.x = redo.y = redo.z = redo.w = 0;
        takeEdits();
        counts.patches = 0;
        places.report([], origins, redone, counts);
        postponed = true;
        return;
      }
      postponed = false;
      edited = [...changedTiles];
      changedTiles.clear();
      const { changes, holding } = places.redo(edited, origins, redone, blocks.working);
      // A tile whose water changed lays again over the land as it is
      for (const key of watered) for (let level = 0; level < LEVELS; level++) places.add(level, ...placeOf(key), true);
      places.moved(origins, kept, moved);

      // An edited tile whose water is still the generator's takes it into its slot from the land
      // before the edit, in the bed pass ahead of the lays that lay the edit; one whose slot holds
      // its own lists its records again
      for (const key of edited) bedding.alone(key);
      if (shifted) {
        const [x, , z] = corner;
        places.within(x, z, x + VOLUME, z + VOLUME, (key) => {
          if (water.sliceVersion(key) && !water.currentLayout(key)) bedding.alone(key);
        });
      }
      bedding.planAlone(corner);
      // Each place with its tiles' slots, deriving the tiles that changed or left the pool
      places.plan((place) => laying.enter(place, slotFor, waterOf));
      // With nothing left to lay, the maps hold every revision taken so far
      if (!places.pending && !holding) laid = journal.revision;
      bedding.planAwake();

      // The bricks the volume and the derive jobs read, all in one life of the cache
      const enterAll = () => (!counts.refill || cache.tabulate(corner)) && pool.enter();
      if (!enterAll()) {
        cache.renew();
        // Past what one life holds the jobs wait for the next frame's
        if (!enterAll()) {
          pool.drop();
          bedding.drop();
          places.wait(laying.laid);
          laying.drop();
          if (counts.refill) cache.tabulate(corner);
        }
      }
      pool.write();
      laying.write();
      bedding.write(corner);
      const drawn: number[] = [];
      settling.write(drawn);

      takeEdits();
      counts.patches = changes;
      places.report(laying.laid, origins, redone, counts);
      watered.clear();
      // Water the generator laid into a tile's slot is the tile's, for the next upload to lay; a
      // tile the lake owned takes it from the lake
      for (const key of bedding.fills) {
        leases.at(key)!.filled = true;
        watered.add(key);
        settling.lake?.leave(key);
      }
      for (const key of drawn) watered.add(key);
    },

    // The mirror copies the land before the bricks, which the CPU lays over it itself
    copy: (frame) => mirror.copy(frame),

    apply(pass, counts) {
      // The generator's columns go in ahead of each kernel that reads them
      gen.record(pass, 'survey', settling.surveying);
      // Before any bed or lay reads the records, and before their slots are claimed again
      settling.record(pass);
      cache.record(pass, counts);
      listing ||= pool.count > 0 || laying.count > 0;
      if (listing) store.recycle.with(pass).dispatchWorkgroups(1);
      gen.record(pass, 'derive', pool.count);
      pool.record(pass);
      const released = water.recordReleased(pass);
      if (released || bedding.count) {
        records.store.recycle.with(pass).dispatchWorkgroups(1);
        water.creditRecycled();
      }
      if (bedding.count) {
        // The beds' sides past the first round, once it is in, only where it found no land
        gen.record(pass, 'bed', bedding.count);
        gen.record(pass, 'sides', bedding.count);
        bedding.record(pass);
        // Settle any refused bed take before fluid's hand/admit runs in the same frame
        records.store.recycle.with(pass).dispatchWorkgroups(1);
      }
      gen.record(pass, 'lay', laying.count);
      laying.record(pass);
      runs.record(pass, laying.count);
    },

    capture(frame) {
      mirror.capture(frame);
      water.captureBeds(frame, bedding.bedded.length > 0);
      settling.capture(frame);
      if (!listing) return;
      refusals.request();
      refusals.capture(frame);
    },

    raisedWithin: (x0, z0, x1, z1) => blocks.raisedWithin(x0, z0, x1, z1),

    poolOf: (bx, bz) => {
      const lease = leases.at(tileKey(bx, bz));
      return lease?.filled ? lease.slot : -1;
    },

    claimedOf: (bx, bz) => leases.at(tileKey(bx, bz))?.slot ?? -1,

    release(bx, bz, atRecord = false) {
      const key = tileKey(bx, bz);
      const lease = leases.at(key);
      // A tile with a record keeps its slot until it settles again, as its water may be off its rest
      // by less than a release sees, unless its water was found at the record's level
      if (!lease || blocks.bricks.tiles.has(key) || leases.awakeAt(key) || (!atRecord && settling.recorded(bx, bz))) return false;
      leases.transition(key, { kind: 'release' });
      if (lease.filled) watered.add(key);
      return true;
    },

    settle(bx, bz, index, joins = false) {
      const key = tileKey(bx, bz);
      const lease = leases.at(key);
      if (!lease?.filled || blocks.bricks.tiles.has(key) || !settling.queue(lease.slot, index, bx, bz, joins)) return false;
      // Laid again with its record's water
      watered.add(key);
      return true;
    },

    touched: (bx, bz) => blocks.bricks.tiles.has(tileKey(bx, bz)),

    survey: (blocks) => settling.survey(blocks),

    recorded: (bx, bz) => settling.recorded(bx, bz),

    unbed: (bx, bz, index) => bedding.unqueue(index, tileKey(bx, bz)),

    bedding: (index) => bedding.queued(index),

    edits: editRow,

    claim: (bx, bz) => leases.transition(tileKey(bx, bz), { kind: 'claim', window: true })?.slot ?? -1,

    bed(bx, bz, index, generation, attempt) {
      bedding.queue(index, tileKey(bx, bz), generation, attempt);
      // A tile woken again before its record is kept keeps its slot and its water
      settling.cancel(bx, bz);
    },

    get bedded() {
      return bedding.bedded;
    },

    get edited() {
      return edited;
    },

    get lake() {
      return settling.lake;
    },

    set lake(next) {
      settling.lake = next;
    },

    watered(bx, bz) {
      const key = tileKey(bx, bz);
      leases.transition(key, { kind: 'written' });
      places.index(key);
      watered.add(key);
    },

    relay: (level, x0, z0, x1, z1) => places.relay(level, x0, z0, x1, z1),

    regenerated: (x0, z0, x1, z1) => places.within(x0, z0, x1, z1, (key) => pool.invalidate(key)),

    /**
     * The cache's lives so far, the bricks and openings copied into it and their words, the words
     * in use, the tiles derived and places laid, the tiles holding their own water, and the run
     * lists the store had no room for, which kept their last, as last read.
     */
    get cached() {
      return { ...cache.stats, used: cache.used, derived: pool.total, laid: laying.total, pooled: leases.size, refused: refusals.latest ?? 0 };
    },

    initAsync: () => pipelines.compile(cache.pipelines),

    later: (also) => editRow.start(() => pipelines.compile([store.recycle, records.store.recycle, water.release, ...gen.pipelines, ...pool.pipelines, ...bedding.pipelines, ...settling.pipelines, ...laying.pipelines, ...runs.pipelines, ...also])),

    destroy() {
      journal.close();
      for (const made of [cache, pool, laying, bedding, settling, gen, mirror, refusals]) made.destroy();
    },
  };
}
