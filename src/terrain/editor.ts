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
  /** Brick cache capacity in 32-bit words. The default occupies 16 MiB */
  readonly size?: number;
  /** Maximum resident derived tiles */
  readonly pooled?: number;
  /** Called after initial volume readback exhausts its retries */
  readonly onMirrorFailure?: (error: unknown) => void;
}

export function create(
  root: TgpuRoot,
  blocks: Blocks,
  editing: Editing,
  { size = cacheOf.CACHE, pooled = deriveOf.POOL, onMirrorFailure }: EditorOptions = {},
): Editor & {
  readonly cached: Readonly<Record<'lives' | 'copied' | 'words' | 'used' | 'derived' | 'laid' | 'pooled' | 'refused', number>>;
} {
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
  const gen = genOf.create(root, context, pool, {
    survey: settling.asked,
    derive: pool.asked,
    bed: bedding.asked,
    sides: bedding.askedSides,
    lay: laying.asked,
  });
  const mirror = mirrorOf.create(root, blocks, context, { onInitialError: onMirrorFailure ?? editing.onMirrorFailure });

  const FAILED = d.memoryLayoutOf(store.heap.dataType, (heap) => heap.failed).offset;
  const refusals = readback.create(root, store.heap, {
    bytes: true,
    hz: 2,
    decode: (bytes) => new DataView(bytes).getUint32(FAILED, true),
  });

  const editRow = row('edits', { required: true });
  const journal = blocks.bricks.reader();
  const changedTiles = new Set<number>();
  let laid = 0;
  /** Journal changes accumulated while the map kernels were compiling */
  let postponed = false;
  /** After the first derive, the run store can have blocks to recycle */
  let listing = false;

  const rederive = new Set<number>();
  const watered = new Set<number>();
  let edited: number[] = [];

  /** SHUT uses generated terrain. A negative slot means this frame's pool is full */
  const slotFor = (key: number) => {
    const tile = tileOf(key);
    return tile || leases.at(key)?.filled ? pool.slotOf(key, tile) : SHUT;
  };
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

    changed: () =>
      journal.pending ||
      (editRow.ready && (postponed || places.pending || watered.size > 0 || bedding.waiting || water.hasRetired || settling.waiting)),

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

      places.begin(rederive);
      rederive.clear();

      // Volume edits can run while the map kernels compile. Save tile work and scrolls for the first ready frame
      if (!editRow.ready) {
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
      for (const key of watered) for (let level = 0; level < LEVELS; level++) places.add(level, ...placeOf(key), true);
      places.moved(origins, kept, moved);

      // Initialise a tile's water from its bed before the edit changes it
      for (const key of edited) bedding.alone(key);
      if (shifted) {
        const [x, , z] = corner;
        places.within(x, z, x + VOLUME, z + VOLUME, (key) => {
          if (water.sliceVersion(key) && !water.currentLayout(key)) bedding.alone(key);
        });
      }
      bedding.planAlone(corner);

      places.plan((place) => laying.enter(place, slotFor, waterOf));
      if (!places.pending && !holding) laid = journal.revision;
      bedding.planAwake();

      // The volume table and all derive jobs must reference the same cache generation
      const enterAll = () => (!counts.refill || cache.tabulate(corner)) && pool.enter();
      if (!enterAll()) {
        cache.renew();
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

      // The tile owns its newly filled water slot starting with the next upload
      for (const key of bedding.fills) {
        leases.at(key)!.filled = true;
        watered.add(key);
        settling.lake?.leave(key);
      }
      for (const key of drawn) watered.add(key);
    },

    // The CPU applies brick rules itself and needs the pre-edit copy
    copy: (frame) => mirror.copy(frame),

    apply(pass, counts) {
      gen.record(pass, 'survey', settling.surveying);
      // Commit settled records before bed and lay passes read them or their slots are reused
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
        // The second generator pass samples only sides where the first found no land
        gen.record(pass, 'bed', bedding.count);
        gen.record(pass, 'sides', bedding.count);
        bedding.record(pass);
        // Recycle refused bed allocations before fluid admission in the same frame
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
      // Keep a recorded tile's slot until its water returns to the recorded level
      if (!lease || blocks.bricks.tiles.has(key) || leases.awakeAt(key) || (!atRecord && settling.recorded(bx, bz))) return false;
      leases.transition(key, { kind: 'release' });
      if (lease.filled) watered.add(key);
      return true;
    },

    settle(bx, bz, index, joins = false) {
      const key = tileKey(bx, bz);
      const lease = leases.at(key);
      if (!lease?.filled || blocks.bricks.tiles.has(key) || !settling.queue(lease.slot, index, bx, bz, joins)) return false;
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
      // Waking before settlement preserves the tile's existing water slot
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

    get cached() {
      return {
        ...cache.stats,
        used: cache.used,
        derived: pool.total,
        laid: laying.total,
        pooled: leases.size,
        refused: refusals.latest ?? 0,
      };
    },

    initAsync: () => pipelines.compile(cache.pipelines),

    later: (also) =>
      editRow.start(() =>
        pipelines.compile([
          store.recycle,
          records.store.recycle,
          water.release,
          ...gen.pipelines,
          ...pool.pipelines,
          ...bedding.pipelines,
          ...settling.pipelines,
          ...laying.pipelines,
          ...runs.pipelines,
          ...also,
        ]),
      ),

    destroy() {
      journal.close();
      for (const made of [cache, pool, laying, bedding, settling, gen, mirror, refusals]) made.destroy();
    },
  };
}
