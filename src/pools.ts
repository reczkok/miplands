import { readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuMutable, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { SIDE } from './bricks.ts';
import { CEILING, SEA, VOLUME } from './cells.ts';
import { heightOf } from './land.ts';
import { Flows } from './interval-remap.ts';
import { WATER } from './reach.ts';

export const POOLS = 8192;
export const RESTS = POOLS * SIDE * SIDE;
export const SKY = 1e6;
export const RECORD = 12;
export const AWAKE = 512 * WATER;
export const WINDOW_TILES = (VOLUME / SIDE) ** 2;
export const WINDOW_SPACES = 65536;

const COLUMNS = SIDE * SIDE;
const PAGE_SHIFT = 9;
export const PAGE_RECORDS = 1 << PAGE_SHIFT;
// Column tables and record rounding, plus a possible lava page for each window tile.
export const WINDOW_PAGES = 2 * WINDOW_TILES + Math.ceil(WINDOW_SPACES / PAGE_RECORDS);
const LOGICAL_SHIFT = 18;
const LOGICAL_MASK = (1 << LOGICAL_SHIFT) - 1;
/** A full tile is addressable even if it occupies nearly all of the store. */
const MAX_TILE_PAGES = Math.ceil(COLUMNS * (CEILING / 2) / PAGE_RECORDS);
const LINKS = 1 + 2 * COLUMNS;
const HEADER = LINKS + Math.ceil((MAX_TILE_PAGES - 1) / 2);
const PAGE_WORDS = HEADER + PAGE_RECORDS * RECORD;
/** The previous 15 MiB arena, including the new directories and free lists. */
export const RECORD_PAGES = Math.floor((15 * 1024 * 1024 / 4 - POOLS) / (PAGE_WORDS + 2));
const FREE = POOLS;
const RETIRED = FREE + RECORD_PAGES;
const ARENA = RETIRED + RECORD_PAGES;

const PoolData = d.struct({
  depths: d.arrayOf(d.f32, 2 * RESTS),
  heap: d.struct({ free: d.atomic(d.u32), capped: d.u32, retired: d.atomic(d.u32), refused: d.atomic(d.u32) }),
  /** The resident bed generation and the most recent attempt, with success in its low bit. */
  status: d.arrayOf(d.vec2u, AWAKE),
  written: d.arrayOf(d.u32, POOLS),
  lava: d.arrayOf(d.u32, POOLS),
  confirmed: d.arrayOf(d.vec2u, POOLS),
  words: d.arrayOf(d.u32, ARENA + PAGE_WORDS * RECORD_PAGES),
});
const pageAt = (page: number) => {
  'use gpu';
  return ARENA + (page - 1) * PAGE_WORDS;
};
/**
 * The first page doubles as the column table and page directory. Each logical page after the
 * first needs one dependent read, and every record stays within its physical page.
 */
function pagesOver(root: TgpuRoot, pool: TgpuMutable<typeof PoolData>) {
  const pageOf = (anchor: number, page: number) => {
    'use gpu';
    if (page === 0) return d.u32(anchor);
    const link = page - 1;
    return (pool.$.words[pageAt(anchor) + LINKS + (link >>> 1)] >>> ((link & 1) * 16)) & 0xffff;
  };
  const takeFrom = (count: number, reserve: number) => {
    'use gpu';
    const needed = std.max(d.u32(1), (count + PAGE_RECORDS - 1) >>> PAGE_SHIFT);
    for (;;) {
      const free = std.atomicLoad(pool.$.heap.free);
      if (needed + reserve > free) {
        std.atomicAdd(pool.$.heap.refused, 1);
        return d.u32(0);
      }
      const start = free - needed;
      const reserved = std.atomicCompareExchangeWeak(pool.$.heap.free, free, start);
      if (!reserved.exchanged) continue;
      const anchor = pool.$.words[FREE + start];
      const header = pageAt(anchor);
      pool.$.words[header] = needed;
      for (let n = d.u32(1); n < needed; n += 2) {
        let links = pool.$.words[FREE + start + n];
        if (n + 1 < needed) links |= pool.$.words[FREE + start + n + 1] << 16;
        pool.$.words[header + LINKS + ((n - 1) >>> 1)] = links;
      }
      return anchor;
    }
  };
  const take = (count: number) => {
    'use gpu';
    return takeFrom(count, d.u32(0));
  };
  const takeFar = (count: number) => {
    'use gpu';
    return takeFrom(count, d.u32(WINDOW_PAGES));
  };
  const updateCapacity = () => {
    'use gpu';
    pool.$.heap.capped = d.u32(std.atomicLoad(pool.$.heap.free) < WINDOW_PAGES);
  };
  const give = (anchor: number) => {
    'use gpu';
    if (anchor === 0) return;
    pool.$.words[RETIRED + std.atomicAdd(pool.$.heap.retired, 1)] = anchor;
  };
  // Retire a whole directory before recycling it so concurrent takes never see partial returns.
  const recycle = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [256], in: { lid: d.builtin.localInvocationIndex } })(({ lid }) => {
      'use gpu';
      const retired = std.atomicLoad(pool.$.heap.retired);
      for (let n = lid; n < retired; n += 256) {
        const anchor = pool.$.words[RETIRED + n];
        const needed = pool.$.words[pageAt(anchor)];
        const start = std.atomicAdd(pool.$.heap.free, needed);
        for (let page = d.u32(0); page < needed; page++) pool.$.words[FREE + start + page] = pageOf(anchor, page);
      }
      std.workgroupBarrier();
      if (lid === 0) {
        std.atomicStore(pool.$.heap.retired, 0);
        updateCapacity();
      }
    }),
  });
  return { take, takeFar, give, recycle, pageOf, updateCapacity };
}

export const Lava = d.struct({
  depth: d.f32,
  melt: d.f32,
  melted: d.f32,
  embers: d.f32,
  rock: d.f32,
  built: d.f32,
  heat: d.f32,
  glow: d.f32,
  out: d.vec4f,
  before: d.f32,
  flags: d.u32,
});

const lavaAt = (page: number, lane: number) => {
  'use gpu';
  return pageAt(page) + HEADER + lane * 16;
};

function recordsOver(pool: TgpuMutable<typeof PoolData>, store: ReturnType<typeof pagesOver>) {
  /** The block of a slot's records, 0 where it has none. */
  const blockOf = (slot: number) => {
    'use gpu';
    return pool.$.words[slot];
  };
  /** First logical record, then count and roof in separate 16-bit fields. */
  const entryOf = (block: number, at: number) => {
    'use gpu';
    if (block === 0) return d.vec2u(0, 0xffff0000);
    const entry = pageAt(block) + 1 + at * 2;
    return d.vec2u(pool.$.words[entry], pool.$.words[entry + 1]);
  };
  const setEntry = (block: number, at: number, first: number, count: number, ceiling: number) => {
    'use gpu';
    const entry = pageAt(block) + 1 + at * 2;
    pool.$.words[entry] = first;
    pool.$.words[entry + 1] = count | (std.select(d.u32(ceiling), d.u32(0xffff), ceiling >= SKY) << 16);
  };
  const firstIn = (block: number, first: number) => {
    'use gpu';
    return (block << LOGICAL_SHIFT) | first;
  };
  const atRecord = (first: number, k: number) => {
    'use gpu';
    const logical = (first & LOGICAL_MASK) + k;
    const block = first >>> LOGICAL_SHIFT;
    const page = store.pageOf(block, logical >>> PAGE_SHIFT);
    return pageAt(page) + HEADER + (logical & (PAGE_RECORDS - 1)) * RECORD;
  };
  const countIn = (entry: number) => {
    'use gpu';
    return entry & 0xffff;
  };
  const roofIn = (entry: number) => {
    'use gpu';
    const ceiling = entry >>> 16;
    return std.select(d.f32(ceiling), d.f32(SKY), ceiling === 0xffff);
  };
  const publish = (slot: number, block: number) => {
    'use gpu';
    pool.$.words[slot] = block;
  };
  // A copy serves far draws while the window keeps ownership of the live water.
  const windowCopy = (record: number) => {
    'use gpu';
    return (pool.$.words[record] & 0x8000) !== 0;
  };
  const markCopy = (record: number) => {
    'use gpu';
    pool.$.words[record] |= 0x8000;
  };
  const clearCopy = (record: number) => {
    'use gpu';
    if (!windowCopy(record)) return;
    pool.$.words[record] &= ~d.u32(0x8000);
    pool.$.words[record + 1] = 0;
  };
  /** Floor and ceiling of a physical record, with one flag above the floor's reachable bits. */
  const floorOf = (record: number) => {
    'use gpu';
    return d.f32(pool.$.words[record] & 0x7fff);
  };
  const ceilingOf = (record: number) => {
    'use gpu';
    const ceiling = pool.$.words[record] >>> 16;
    return std.select(d.f32(ceiling), d.f32(SKY), ceiling === 0xffff);
  };
  const valueAt = (record: number, member: number) => {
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
  const Column = d.struct({ depth: d.u32, first: d.u32, floor: d.f32, roof: d.f32 });
  const read = (column: d.Infer<typeof Column>, k: number) => {
    'use gpu';
    if (k === 0) return d.vec4f(column.floor, column.roof, pool.$.depths[column.depth], 0);
    const record = atRecord(column.first, d.u32(k) - 1);
    return d.vec4f(floorOf(record), ceilingOf(record), valueAt(record, 1), 0);
  };
  const flows = (column: d.Infer<typeof Column>, k: number) => {
    'use gpu';
    if (k === 0) return Flows();
    const record = atRecord(column.first, d.u32(k) - 1);
    return Flows({ out: flowsOf(record, 4), kept: flowsOf(record, 8) });
  };
  const setDepth = (column: d.Infer<typeof Column>, k: number, water: number) => {
    'use gpu';
    if (k === 0) pool.$.depths[column.depth] = water;
    else {
      const record = atRecord(column.first, d.u32(k) - 1);
      setValue(record, 1, water);
      setValue(record, 2, floorOf(record) + water);
    }
  };
  const setMemory = (column: d.Infer<typeof Column>, k: number, memory: d.Infer<typeof Flows>) => {
    'use gpu';
    // The awake ground's flows have their own buffer, outside the slot records.
    if (k === 0) return;
    const record = atRecord(column.first, d.u32(k) - 1);
    setFlows(record, 4, memory.out);
    setFlows(record, 8, memory.kept);
  };

  const lavaOf = (page: number, lane: number) => {
    'use gpu';
    const at = lavaAt(page, lane);
    return Lava({
      depth: valueAt(at, 0),
      melt: valueAt(at, 1),
      melted: valueAt(at, 2),
      embers: valueAt(at, 3),
      rock: valueAt(at, 4),
      built: valueAt(at, 5),
      heat: valueAt(at, 6),
      glow: valueAt(at, 7),
      out: flowsOf(at, 8),
      before: valueAt(at, 12),
      flags: pool.$.words[at + 13],
    });
  };
  const setLava = (page: number, lane: number, lava: d.Infer<typeof Lava>) => {
    'use gpu';
    const at = lavaAt(page, lane);
    setFlows(at, 0, d.vec4f(lava.depth, lava.melt, lava.melted, lava.embers));
    setFlows(at, 4, d.vec4f(lava.rock, lava.built, lava.heat, lava.glow));
    setFlows(at, 8, lava.out);
    setValue(at, 12, lava.before);
    pool.$.words[at + 13] = lava.flags;
  };

  return {
    store, blockOf, entryOf, setEntry, firstIn, atRecord, publish, countIn, roofIn, floorOf, ceilingOf, valueOf: valueAt, setValue, flowsOf, setFlows,
    Column, read, flows, setDepth, setMemory, lavaOf, setLava, windowCopy, markCopy, clearCopy,
  };
}

interface SlotLease {
  key: number;
  slot: number;
  filled: boolean;
  generation: number;
  calm: number;
}
interface StoredLease extends SlotLease {
  state: 'window' | 'sleeping';
}
interface AwakeLease extends SlotLease {
  state: 'requested' | 'active';
  index: number;
  bedKey: number;
  attempt: number;
  encoded: boolean;
  handed: boolean;
  quiet: number;
  sinceLaid: number;
}
type Lease = StoredLease | AwakeLease;
type LeaseEvent =
  | { kind: 'claim'; window: boolean }
  | { kind: 'request'; index: number }
  | { kind: 'bed'; attempt: number }
  | { kind: 'encoded'; attempt: number }
  | { kind: 'done'; attempt: number }
  | { kind: 'window' }
  | { kind: 'hand' }
  | { kind: 'sleep' }
  | { kind: 'written' }
  | { kind: 'release' };

const awake = (lease: Lease | undefined): lease is AwakeLease => lease?.state === 'requested' || lease?.state === 'active';

function leasesOver(retire: (slot: number) => void) {
  const rows = new Map<number, Lease>();
  const indices = new Array<AwakeLease | undefined>(AWAKE).fill(undefined);
  const freeSlots: number[] = [];
  const confirming = new Set<number>();
  let nextSlot = 0;
  let generation = 0;
  let stepping = 0;

  function transition(key: number, event: LeaseEvent): Lease | undefined {
    let row = rows.get(key);
    switch (event.kind) {
      case 'claim': {
        if (row || (freeSlots.length === 0 && nextSlot === POOLS)) return row;
        const slot = freeSlots.pop() ?? nextSlot++;
        row = { key, slot, filled: false, generation: ++generation, state: event.window ? 'window' : 'sleeping', calm: 0 };
        break;
      }
      case 'request': {
        row = row ?? transition(key, { kind: 'claim', window: false });
        if (!row || awake(row)) return row;
        confirming.delete(key);
        const bedKey = ++generation;
        row = {
          ...row, state: 'requested', generation, index: event.index, bedKey,
          attempt: 0, encoded: false, handed: false, quiet: 0, sinceLaid: 0,
        };
        indices[event.index] = row;
        stepping++;
        break;
      }
      case 'bed':
        if (!awake(row)) return row;
        row.attempt = event.attempt;
        row.generation = ++generation;
        break;
      case 'encoded':
        if (awake(row) && row.attempt === event.attempt) row.encoded = true;
        break;
      case 'done':
        if (!awake(row) || row.attempt !== event.attempt) return row;
        row.state = 'active';
        row.generation = ++generation;
        row.filled = true;
        row.attempt = 0;
        row.quiet = 0;
        break;
      case 'window':
      case 'sleep':
      case 'hand': {
        if (!row) return row;
        if (awake(row)) {
          indices[row.index] = undefined;
          stepping--;
        }
        if (event.kind === 'hand') confirming.add(key);
        else confirming.delete(key);
        row = {
          key, slot: row.slot, filled: row.filled, generation: ++generation,
          state: event.kind === 'window' ? 'window' : 'sleeping', calm: 0,
        };
        break;
      }
      case 'written':
        if (row) {
          row.filled = true;
          confirming.delete(key);
        }
        break;
      case 'release':
        if (!row || awake(row)) return row;
        retire(row.slot);
        confirming.delete(key);
        rows.delete(key);
        return undefined;
    }
    if (row) rows.set(key, row);
    return row;
  }

  return {
    at: (key: number) => rows.get(key),
    awakeAt: (key: number) => {
      const row = rows.get(key);
      return awake(row) ? row : undefined;
    },
    byIndex: (index: number) => indices[index],
    freeIndex: () => indices.indexOf(undefined),
    confirming,
    packetGenerations: () => Uint32Array.from(indices, (row) => row?.generation ?? 0),
    get size() { return rows.size; },
    get awake() { return stepping; },
    get free() { return POOLS - nextSlot + freeSlots.length; },
    recycle: (slot: number) => freeSlots.push(slot),
    transition,
  };
}

export function create(root: TgpuRoot) {
  const pools = root.createBuffer(PoolData).$usage('storage');
  const pool = pools.as('mutable');
  const raw = root.unwrap(pools);
  root.device.queue.writeBuffer(raw, d.memoryLayoutOf(PoolData, (data) => data.heap.free).offset, new Uint32Array([RECORD_PAGES]));
  const firstFree = d.memoryLayoutOf(PoolData, (data) => data.words).offset + FREE * 4;
  const pages = Uint32Array.from({ length: RECORD_PAGES }, (_, i) => i + 1);
  root.device.queue.writeBuffer(raw, firstFree, pages);
  const records = recordsOver(pool, pagesOver(root, pool));
  const statuses = readback.create(root, pools, {
    bytes: true,
    offset: d.memoryLayoutOf(PoolData, (data) => data.status).offset,
    size: d.sizeOf(PoolData.propTypes.status),
    decode: (bytes) => new Uint32Array(bytes.slice(0)),
  });
  const room = readback.create(root, pools, {
    bytes: true,
    offset: d.memoryLayoutOf(PoolData, (data) => data.heap.free).offset,
    size: 4,
    hz: 10,
    decode: (bytes) => new Uint32Array(bytes)[0]!,
  });
  const confirmations = readback.create(root, pools, {
    bytes: true,
    offset: d.memoryLayoutOf(PoolData, (data) => data.confirmed).offset,
    size: d.sizeOf(PoolData.propTypes.confirmed),
    decode: (bytes) => new Uint32Array(bytes.slice(0)),
  });
  const retired = new Set<number>();
  const leases = leasesOver((slot) => retired.add(slot));
  const releaseJobs = root.createBuffer(d.arrayOf(d.u32, POOLS)).$usage('storage');
  const releases = releaseJobs.as('readonly');
  const releaseCount = root.createUniform(d.u32);
  const release = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= releaseCount.$) return;
      const slot = releases.$[id.x];
      records.store.give(records.blockOf(slot));
      records.store.give(pool.$.lava[slot]);
      records.publish(slot, d.u32(0));
      pool.$.lava[slot] = 0;
      pool.$.written[slot] = 0;
    }),
  });
  function recordReleased(pass: TgpuComputePass) {
    if (!retired.size) return false;
    const count = retired.size;
    root.device.queue.writeBuffer(root.unwrap(releaseJobs), 0, Uint32Array.from(retired));
    releaseCount.write(count);
    release.with(pass).dispatchWorkgroups(Math.ceil(count / 64));
    for (const slot of retired) leases.recycle(slot);
    retired.clear();
    return true;
  }
  const beds = root.createBuffer(d.arrayOf(d.f32, AWAKE * COLUMNS)).$usage('storage');
  const rims = root.createBuffer(d.arrayOf(d.vec2f, AWAKE * 4 * SIDE)).$usage('storage');
  const seas = root.createBuffer(d.arrayOf(d.u32, AWAKE)).$usage('storage');
  return {
    pools, beds, rims, seas, records, leases, release, recordReleased,
    get hasRetired() { return retired.size > 0; },
    takeBeds: () => statuses.take(),
    get freeRecords() { return room.latest ?? RECORD_PAGES; },
    takeConfirmations: () => confirmations.take(),
    captureRoom: (frame: Frame) => room.capture(frame),
    captureConfirmations(frame: Frame, pending: boolean) {
      if (pending) confirmations.request();
      confirmations.capture(frame);
    },
    captureBeds(frame: Frame, changed: boolean) {
      if (changed) statuses.request();
      statuses.capture(frame);
    },
    destroy() {
      statuses.destroy();
      room.destroy();
      confirmations.destroy();
      for (const buffer of [pools, beds, rims, seas, releaseJobs]) buffer.destroy();
    },
  };
}
export type WaterPools = ReturnType<typeof create>;

/** The physical word for a slot's record, for inspecting a captured pool. */
export function recordIn(words: readonly number[], slot: number, column: number, k: number) {
  const anchor = words[slot]!;
  if (!anchor) return undefined;
  const base = ARENA + (anchor - 1) * PAGE_WORDS;
  const entry = base + 1 + column * 2;
  if (k >= (words[entry + 1]! & 0xffff)) return undefined;
  const logical = words[entry]! + k;
  const page = logical >>> PAGE_SHIFT;
  let physical = anchor;
  if (page > 0) {
    const link = page - 1;
    physical = (words[base + LINKS + (link >>> 1)]! >>> ((link & 1) * 16)) & 0xffff;
  }
  return ARENA + (physical - 1) * PAGE_WORDS + HEADER + (logical & (PAGE_RECORDS - 1)) * RECORD;
}


/** The generator's sea covers this entire column to the sea plane. */
export const seaColumn = (column: number, still: number) => {
  'use gpu';
  return still === SEA && heightOf(column) < SEA;
};
