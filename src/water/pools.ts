/**
 * The water's pools: one storage buffer holding the awake tiles' depths, each slot's interval
 * records in pages, the settled tiles and the lakes, with the CPU's books over it.
 *
 * - `pools/schema.ts`: the layout, its sizes and small shared helpers.
 * - `pools/settled.ts`: the settled tiles' lookups on the GPU.
 * - `pools/bound.ts`: how many records a tile's layout can need, from its bricks on the CPU.
 * - `pools/store.ts`: the page heap and the interval records on the GPU, and slot release.
 * - `pools/leases.ts`: each tile's slot and awake index, and their directory on the GPU.
 * - `pools/ledger.ts`: the record pages promised to tiles, and edit admission against them.
 * - `pools/residency.ts`: the window, and the beds and departures the GPU confirms.
 */
import { readback, type Frame } from '@typegpu/kit';
import { d, type TgpuRoot } from 'typegpu';
import { SIDE } from '../world/bricks.ts';
import { createPageLedger } from './pools/ledger.ts';
import { createLeases } from './pools/leases.ts';
import { residencyOver } from './pools/residency.ts';
import { AWAKE, COLUMNS, FREE, PoolData, RECORD_PAGES } from './pools/schema.ts';
import { pagesOver, recordsOver, releaserOver } from './pools/store.ts';

export {
  AWAKE, BED_DEFERRED, BED_PUBLISHED, BED_REPORTS, DEPARTED, LAKE_MASKS, MASKS_AT, MEMBERS_AT, openToWater, packFloors,
  PAGE_RECORDS, POOLS, RECORD, RECORD_PAGES, RESTS, SETTLE, SETTLED_ENTRIES, SETTLED_PROBES, SETTLED_SIDE, settledEntryOf,
  settledKeyOf, SIDES_SHIFT, SKY, TileWater, WINDOW_PAGES, WINDOW_SPACES, WINDOW_TILES,
} from './pools/schema.ts';
export { intervalBound } from './pools/bound.ts';
export { createPageLedger } from './pools/ledger.ts';
export { seaColumn, settledIn } from './pools/settled.ts';
export { recordIn } from './pools/store.ts';

export function create(root: TgpuRoot) {
  const pageLedger = createPageLedger();
  const pools = root.createBuffer(PoolData).$usage('storage');
  const pool = pools.as('mutable');
  const raw = root.unwrap(pools);
  root.device.queue.writeBuffer(raw, d.memoryLayoutOf(PoolData, (data) => data.heap.free).offset, new Int32Array([RECORD_PAGES]));
  root.device.queue.writeBuffer(raw, d.memoryLayoutOf(PoolData, (data) => data.heap.cut).offset, new Int32Array([-1]));
  const firstFree = d.memoryLayoutOf(PoolData, (data) => data.words).offset + FREE * 4;
  const pages = Uint32Array.from({ length: RECORD_PAGES }, (_, i) => i + 1);
  root.device.queue.writeBuffer(raw, firstFree, pages);
  const records = recordsOver(pool, pagesOver(root, pool));

  // The readbacks' staging buffers are made here, in this order
  const statuses = readback.create(root, pools, {
    bytes: true,
    offset: d.memoryLayoutOf(PoolData, (data) => data.status).offset,
    size: d.sizeOf(PoolData.propTypes.status) + d.sizeOf(PoolData.propTypes.reports),
    decode: (bytes) => new Uint32Array(bytes.slice(0)),
  });
  // The free count goes below 0 while takes are refused, until the next settle
  const room = readback.create(root, pools, {
    bytes: true,
    offset: d.memoryLayoutOf(PoolData, (data) => data.heap.free).offset,
    size: 4,
    hz: 10,
    decode: (bytes) => Math.max(0, new Int32Array(bytes)[0]!),
  });
  const confirmations = readback.create(root, pools, {
    bytes: true,
    offset: d.memoryLayoutOf(PoolData, (data) => data.confirmed).offset,
    size: d.sizeOf(PoolData.propTypes.confirmed),
    decode: (bytes) => new Uint32Array(bytes.slice(0)),
  });

  const retired = new Map<number, number>();
  const { leases, uploadLeases, leaseAt } = createLeases(root, raw, pool, (slot, key) => retired.set(slot, key));
  const releaser = releaserOver(root, pool, records);
  const residency = residencyOver({ pageLedger, leases, retired, releaser, statuses, confirmations });
  const { admissions } = residency;

  const beds = root.createBuffer(d.arrayOf(d.f32, AWAKE * COLUMNS)).$usage('storage');
  const rims = root.createBuffer(d.arrayOf(d.vec2f, AWAKE * 4 * SIDE)).$usage('storage');
  const seas = root.createBuffer(d.arrayOf(d.u32, AWAKE)).$usage('storage');
  return {
    pools, beds, rims, seas, records, leases, leaseAt, uploadLeases,
    release: releaser.release,
    recordReleased: residency.recordReleased,
    admissions, pageLedger,
    prepareBed: residency.prepareBed,
    receiveBeds: residency.receiveBeds,
    live: residency.live,
    coverWindow: residency.coverWindow,
    currentLayout: residency.currentLayout,
    sliceVersion: residency.sliceVersion,
    groundOnly: residency.groundOnly,
    publishedLayout: residency.publishedLayout,
    get layoutEpoch() { return residency.layoutEpoch; },
    get passiveArrivals() { return residency.passiveArrivals; },
    get heldBeds() { return residency.heldBeds; },
    get hasRetired() { return residency.hasRetired; },
    takeBeds: residency.takeBeds,
    creditRecycled: residency.creditRecycled,
    bedReceipts: residency.bedReceipts,
    get freeRecords() { return room.latest ?? RECORD_PAGES; },
    reserveEdit: admissions.reserveEdit,
    departed: residency.departed,
    receiveDepartures: residency.receiveDepartures,
    captureRoom: (frame: Frame) => room.capture(frame),
    captureConfirmations: residency.captureConfirmations,
    captureBeds: residency.captureBeds,
    destroy() {
      statuses.destroy();
      room.destroy();
      confirmations.destroy();
      for (const buffer of [pools, beds, rims, seas]) buffer.destroy();
      releaser.destroy();
    },
  };
}
export type WaterPools = ReturnType<typeof create>;
