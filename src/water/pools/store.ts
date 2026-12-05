import { d, std, tgpu, type TgpuComputePass, type TgpuMutable, type TgpuRoot } from 'typegpu';
import { Flows } from '../interval-remap.ts';
import {
  ARENA, FREE, HEADER, LINKS, LOGICAL_MASK, LOGICAL_SHIFT, PAGE_RECORDS, PAGE_SHIFT, PAGE_WORDS,
  pageAt, POOLS, type PoolData, RECORD, RETIRED, SKY,
} from './schema.ts';

/**
 * The first page doubles as the column table and page directory. Each logical page after the
 * first needs one dependent read, and every record stays within its physical page.
 */
export function pagesOver(root: TgpuRoot, pool: TgpuMutable<typeof PoolData>) {
  const pageOf = (anchor: number, page: number) => {
    'use gpu';
    if (page === 0) return d.u32(anchor);
    const link = page - 1;
    return (pool.$.words[pageAt(anchor) + LINKS + (link >>> 1)] >>> ((link & 1) * 16)) & 0xffff;
  };
  const take = (count: number) => {
    'use gpu';
    const needed = std.max(d.u32(1), (count + PAGE_RECORDS - 1) >>> PAGE_SHIFT);
    // Safari 27.2 cannot compile a compare-exchange, so a refused take stays subtracted and every
    // later one is refused too: the takes given tile the stack down to the first refused one's
    // top, which `settle` makes the free count again before any return or read
    const top = std.atomicSub(pool.$.heap.free, d.i32(needed));
    if (top < d.i32(needed)) {
      std.atomicMax(pool.$.heap.cut, top);
      std.atomicAdd(pool.$.heap.refused, 1);
      return d.u32(0);
    }
    const start = d.u32(top) - needed;
    const anchor = pool.$.words[FREE + start];
    const header = pageAt(anchor);
    pool.$.words[header] = needed;
    for (let n = d.u32(1); n < needed; n += 2) {
      let links = pool.$.words[FREE + start + n];
      if (n + 1 < needed) links |= pool.$.words[FREE + start + n + 1] << 16;
      pool.$.words[header + LINKS + ((n - 1) >>> 1)] = links;
    }
    return anchor;
  };
  /** Gives the heap back the pages taken past the first refused take, from one thread after the takes. */
  const settle = () => {
    'use gpu';
    const cut = std.atomicExchange(pool.$.heap.cut, -1);
    if (cut >= 0) std.atomicStore(pool.$.heap.free, cut);
  };
  const count = (anchor: number) => {
    'use gpu';
    if (anchor === 0) return d.u32(0);
    return pool.$.words[pageAt(anchor)];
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
      if (lid === 0) settle();
      std.storageBarrier();
      const retired = std.atomicLoad(pool.$.heap.retired);
      for (let n = lid; n < retired; n += 256) {
        const anchor = pool.$.words[RETIRED + n];
        const needed = pool.$.words[pageAt(anchor)];
        const start = d.u32(std.atomicAdd(pool.$.heap.free, d.i32(needed)));
        for (let page = d.u32(0); page < needed; page++) pool.$.words[FREE + start + page] = pageOf(anchor, page);
      }
      std.workgroupBarrier();
      if (lid === 0) std.atomicStore(pool.$.heap.retired, 0);
    }),
  });
  return { take, give, settle, recycle, pageOf, count };
}
export type PageStore = ReturnType<typeof pagesOver>;

/** Each slot's interval records: a column table in its first page, then the records over its pages. */
export function recordsOver(pool: TgpuMutable<typeof PoolData>, store: PageStore) {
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
  /** The interval `k` of a column: its floor, ceiling and depth, `k` 0 the awake ground's. */
  const read = (column: d.Infer<typeof Column>, k: number) => {
    'use gpu';
    if (k === 0) return d.vec3f(column.floor, column.roof, pool.$.depths[column.depth]);
    const record = atRecord(column.first, d.u32(k) - 1);
    return d.vec3f(floorOf(record), ceilingOf(record), valueAt(record, 1));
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

  return {
    store, blockOf, entryOf, setEntry, firstIn, atRecord, publish, countIn, roofIn, floorOf, ceilingOf, valueOf: valueAt, setValue, flowsOf, setFlows,
    Column, read, flows, setDepth, setMemory, windowCopy, markCopy, clearCopy,
  };
}
export type Records = ReturnType<typeof recordsOver>;

/** Frees the records of retired slots on the GPU: returns their pages and clears their block and marks. */
export function releaserOver(root: TgpuRoot, pool: TgpuMutable<typeof PoolData>, records: Records) {
  const releaseJobs = root.createBuffer(d.arrayOf(d.u32, POOLS)).$usage('storage');
  const releases = releaseJobs.as('readonly');
  const releaseCount = root.createUniform(d.u32);
  const release = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= releaseCount.$) return;
      const slot = releases.$[id.x];
      records.store.give(records.blockOf(slot));
      records.publish(slot, d.u32(0));
      pool.$.written[slot] = 0;
      pool.$.geometry[slot] = 0;
    }),
  });
  return {
    release,
    /** Releases `count` slots, listed by `slots`, in `pass`. */
    record(pass: TgpuComputePass, slots: Iterable<number>, count: number) {
      root.device.queue.writeBuffer(root.unwrap(releaseJobs), 0, Uint32Array.from(slots));
      releaseCount.write(count);
      release.with(pass).dispatchWorkgroups(Math.ceil(count / 64));
    },
    destroy: () => releaseJobs.destroy(),
  };
}
export type Releaser = ReturnType<typeof releaserOver>;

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
