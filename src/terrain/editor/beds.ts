import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { placeOf, SIDE, SIDE_OFFSETS, SIDE_SHIFT, SIDES, type Tile, tileKey } from '../../world/bricks.ts';
import { VOLUME } from '../../world/cells.ts';
import { remapOver } from '../../water/interval-remap.ts';
import type { Lake } from '../../water/lakes.ts';
import { BED_DEFERRED, BED_PUBLISHED, packFloors, PAGE_RECORDS, seaColumn, WINDOW_TILES } from '../../water/pools.ts';
import { columnAt, heightOf, OPEN, openCellOf, stillOf, UNBLASTED } from '../../world/land.ts';
import { bottomOf, topOf } from '../../world/runs.ts';
import { AWAKE, RESTS, SKY } from '../terrain.ts';
import { type Pool } from './derive.ts';
import { baseOf, COLUMNS, type Context, fieldsOf, SHUT } from './schema.ts';

/** Awake tiles bedded in a frame at most. */
const BEDS = 128;
/**
 * A tile to bed: its awake index, or -1 for a tile asleep whose slot only takes the generator's
 * water, and whether its slot is new to it and takes that water; its derived slot and its water's
 * slot; whether its index was bedded as its tile before; its index's generation and attempt; the
 * version of its edits; its four neighbours' derived slots, `SHUT` for none; and the water's grant
 * of its records' pages.
 */
const BedJob = d.struct({ tile: d.vec2i, index: d.i32, fill: d.u32, slots: d.vec2u, known: d.u32, generation: d.u32, attempt: d.u32, version: d.u32, neighbours: d.vec4u, grant: d.vec4u });
const JOB = fieldsOf(BedJob);
const JOB_WORDS = d.sizeOf(BedJob) / 4;

/** A bed job as the CPU queues it. */
interface Bedding {
  index: number;
  key: number;
  slot: number;
  near: readonly number[];
  fill: boolean;
  generation: number;
  attempt: number;
}

/**
 * The beds of the awake tiles: the kernel that lays a derived tile into its awake index's beds and
 * rims and lists its records, or for a tile asleep, lays the generator's water into its slot, and
 * the queues of tiles waiting for it.
 */
export function create(root: TgpuRoot, context: Context, { derived, LISTS, VERSIONS, bedOf, slotOf }: Pool, { tileOf, indexTile, lakeOf }: { tileOf: (key: number) => Tile | undefined; indexTile: (key: number) => void; lakeOf: () => Lake | undefined }) {
  const { store, records, pools, water, beds, rims, seas, blastedAt, landAt, settled, inBase } = context;
  const { leases } = water;
  const jobs = root.createBuffer(d.arrayOf(BedJob, BEDS)).$usage('uniform');
  const bedding = jobs.as('uniform');
  /**
   * Each awake index's rim cells as generated, as its tile was last bedded: their shaped height
   * and still surface, or -1 for none. The generator never changes them, so a tile bedded again
   * reads them, and its sea sides, rather than generating them again.
   */
  const madeRims = root.createMutable(d.arrayOf(d.vec2f, AWAKE * 4 * SIDE));

  /** Of a bed job's tile's four sides, those whose tile has a column that is not the generator's sea, a bit each. */
  const landSides = tgpu.workgroupVar(d.atomic(d.u32));
  const bedFloors = tgpu.workgroupVar(d.arrayOf(d.f32, COLUMNS));
  /** How many spaces each of a bed job's columns has besides its ground's, and the block they go into and the one they leave. */
  const spaced = tgpu.workgroupVar(d.arrayOf(d.vec2u, COLUMNS));
  const blocked = tgpu.workgroupVar(d.vec2u);

  /**
   * Of a derived column with a list in `block`, whose generated ground is `ground`: the run its
   * ground's space stands on, -1 for none, and the ceiling over that space.
   */
  const groundRunOf = (block: number, ground: number) => {
    'use gpu';
    const count = store.runs.$[block] & 0xffff;
    let under = d.i32(-1);
    for (let i = d.u32(0); i < count; i++) if (bottomOf(store.runs.$[block + 1 + i]) < ground) under = d.i32(i);
    const next = d.u32(under + 1);
    return d.vec2f(d.f32(under), std.select(d.f32(SKY), d.f32(bottomOf(store.runs.$[block + 1 + next])), next < count));
  };

  const remapBed = remapOver(
    {
      read: (old: d.Infer<typeof records.Column>, k: number) => {
        'use gpu';
        // Grounds are copied separately, from the old bed or the generator's rest
        if (k === 0) return d.vec2f(-1, 0);
        if (records.windowCopy(records.atRecord(old.first, d.u32(k) - 1))) return d.vec2f(-1, 0);
        const gap = records.read(old, k);
        return d.vec2f(gap.x, gap.z);
      },
      flows: records.flows,
    },
    { read: records.read, setDepth: records.setDepth, setFlows: records.setMemory },
  );

  /**
   * Lists the spaces of a bed job's tile's columns other than their grounds' into a block of
   * records its slot keeps, a column's from the lowest up, in place of the slot's old block. Each
   * old record's water goes into the space its floor lies in now, or the lowest over it, or with
   * none, into the ground's; where `fill`, the slot is new to the tile and takes none. Where the
   * store has no room, the slot keeps its old block.
   */
  const listRecords = (slots: d.v2u, column: number, lid: number, fill: boolean, granted: number, version: number) => {
    'use gpu';
    const list = derived.$[LISTS + slots.x * COLUMNS + lid];
    const ground = d.i32(baseOf(column));
    const runs = std.select(d.u32(0), store.runs.$[list] & 0xffff, list !== 0);
    let floored = d.vec2f(-1, SKY);
    if (list !== 0) floored = groundRunOf(list, ground);
    const own = runs - std.select(d.u32(0), d.u32(1), floored.x >= 0);
    spaced.$[lid] = d.vec2u(own, d.u32(floored.y < SKY));
    std.workgroupBarrier();
    if (lid === 0) {
      let total = d.u32(0);
      let roof = d.u32(0);
      for (let n = d.u32(0); n < COLUMNS; n++) {
        total += spaced.$[n].x;
        roof |= spaced.$[n].y;
      }
      const old = records.blockOf(slots.y);
      let block = d.u32(0);
      const needs = total > 0 || roof !== 0;
      const ready = derived.$[VERSIONS + slots.x] === version;
      if (ready && needs && std.max(d.u32(1), std.intdiv(total + PAGE_RECORDS - 1, PAGE_RECORDS)) <= granted) {
        block = records.store.take(std.max(total, d.u32(1)));
      }
      blocked.$ = d.vec2u(std.select(block, d.u32(SHUT), !ready || (needs && block === 0)), old);
    }
    const blocks = std.workgroupUniformLoad(blocked.$);
    const block = blocks.x;
    const old = blocks.y;
    if (block === SHUT) return false;
    let first = d.u32(0);
    for (let n = d.u32(0); n < lid; n++) first += spaced.$[n].x;
    if (block !== 0) {
      records.setEntry(block, lid, first, own, floored.y);
      let k = d.u32(0);
      for (let i = d.u32(0); i < runs && k < own; i++) {
        if (d.i32(i) === d.i32(floored.x)) continue;
        const floor = d.u32(topOf(store.runs.$[list + 1 + i]));
        const ceiling = std.select(d.u32(0xffff), d.u32(bottomOf(store.runs.$[list + 2 + i])), i + 1 < runs);
        const record = records.atRecord(records.firstIn(block, first), k);
        pools.$.words[record] = floor | (ceiling << 16);
        records.setValue(record, 1, 0);
        records.setValue(record, 2, d.f32(floor));
        records.setValue(record, 3, 1);
        records.setFlows(record, 4, d.vec4f());
        records.setFlows(record, 8, d.vec4f());
        k++;
      }
    }
    if (!fill && old !== 0) {
      const was = records.entryOf(old, lid);
      const entry = records.entryOf(block, lid);
      const depth = slots.y * COLUMNS + lid;
      const floor = bedOf(column, slots.x * COLUMNS + lid);
      remapBed(
        records.Column({ depth, first: records.firstIn(old, was.x), floor, roof: records.roofIn(was.y) }),
        records.countIn(was.y),
        records.Column({ depth, first: records.firstIn(block, entry.x), floor, roof: floored.y }),
        records.countIn(entry.y),
      );
    }
    std.workgroupBarrier();
    if (lid === 0) {
      records.publish(slots.y, block);
      if (old !== block) records.store.give(old);
    }
    return true;
  };

  /**
   * Lays a derived tile into the beds of its awake index, a workgroup to a tile: each column's
   * height, the generated land just past the tile's sides and its still water into its rims, and
   * which of the four tiles beside it are wholly the generator's sea. The first time, it writes
   * the water the generator left over the land as it was, a column's amount, which an edit leaves,
   * into all 256 depths of the tile's slot; a job with no awake index does only that.
   */
  const bed = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      const job = bedding.$[wid.x];
      const slots = job.slots;
      const column = derived.$[slots.x * COLUMNS + lid];
      const fill = job.fill !== 0 || pools.$.written[slots.y] === 0;
      let listing = true;
      if (job.grant.w === 0) listing = listRecords(slots, column, lid, fill, job.grant.z, job.version);
      if (!listing) {
        if (lid === 0) {
          pools.$.reports[job.grant.x] = d.vec2u(job.grant.y, BED_DEFERRED);
          if (job.index >= 0) pools.$.status[job.index].y = job.attempt << 1;
        }
        return;
      }
      const local = d.vec2i(d.i32(lid & (SIDE - 1)), d.i32(lid >>> SIDE_SHIFT));
      const side = lid >>> SIDE_SHIFT;
      const k = d.i32(lid & (SIDE - 1));
      let past = d.vec2i(SIDE, k);
      if (side === 1) past = d.vec2i(-1, k);
      if (side === 2) past = d.vec2i(k, SIDE);
      if (side === 3) past = d.vec2i(k, -1);
      const cell = job.tile * SIDE + past;
      // The generated columns it reads, from one call of the generator or from level 0's base: its
      // cell's still water, the cells of the four tiles beside it, and a rim cell's, whose height
      // shaping keeps. Each 32 threads take a side's 32 cells a round, a side a round, and pass over
      // a side found to hold land. Last, a side wholly under the sea is open water, which gives as
      // much as is drawn, only where its ring of `OPEN` points lies under the sea too
      const based = inBase(job.tile * SIDE - SIDE, 3 * SIDE);
      let still = d.u32(0);
      let rimmed = d.vec2u();
      for (let n = 0; n < 7; n++) {
        if (n === 0 && !fill) continue;
        if (n > 0 && (job.index < 0 || job.known !== 0)) break;
        if (n === 5 && lid >= 4 * SIDE) break;
        if (n === 6 && lid >= 4 * OPEN.samples) break;
        const round = d.u32(std.clamp(n - 1, 0, 3));
        const way = std.select(((lid >>> 5) + round) & 3, std.intdiv(lid, OPEN.samples), n === 6);
        if (n > 1 && n !== 5 && ((std.atomicLoad(landSides.$) >>> way) & 1) !== 0) continue;
        const at = (lid & 31) + 32 * ((lid >>> 7) + 2 * round);
        const beside = (job.tile + SIDES.$[way]) * SIDE + d.vec2i(d.i32(at & (SIDE - 1)), d.i32(at >>> SIDE_SHIFT));
        const ring = n === 6;
        const place = std.select(std.select(std.select(cell, beside, n < 5), job.tile * SIDE + local, n === 0), openCellOf(job.tile + SIDES.$[way], lid % OPEN.samples), ring);
        let made = d.vec2u();
        // The tile's own still and its rim cell read level 0's base where it holds them, the sides
        // the generator; either way a settled tile's record stands in for the generator's water
        if (based && (n === 0 || n === 5)) made = landAt(place);
        else {
          const found = columnAt(place, std.select(d.i32(1), d.i32(OPEN.spacing), ring), std.select(blastedAt(d.vec2f(place) + 0.5), UNBLASTED, ring));
          made = d.vec2u(found.column, std.select(settled.still(place, found.still), found.still, ring));
        }
        if (n === 0) still = made.y;
        else if (n !== 5) {
          if (!seaColumn(made.x, made.y)) std.atomicOr(landSides.$, d.u32(1) << way);
        } else rimmed = d.vec2u(made);
      }
      if (fill) {
        // The window's rest: the generator's still surface over the shaped land as it was. While the
        // window holds the tile nothing reads this water, neither the far draw, which leaves cells
        // in the window out, nor the wake rule, which reads the window's own columns there; the
        // window's hand-over as the tile leaves writes over it
        const rest = std.select(d.f32(0), std.max(stillOf(still) - d.f32(baseOf(column)), 0), still > 0);
        pools.$.depths[slots.y * COLUMNS + lid] = rest;
        pools.$.depths[RESTS + slots.y * COLUMNS + lid] = rest;
      }
      const floor = bedOf(column, slots.x * COLUMNS + lid);
      const index = d.u32(job.index);
      bedFloors.$[lid] = floor;
      if (job.index >= 0) beds.$[index * COLUMNS + lid] = floor;
      std.workgroupBarrier();
      if ((lid & 1) === 0) {
        pools.$.floors[(slots.y * COLUMNS + lid) >>> 1] = packFloors(floor, bedFloors.$[lid + 1]);
      }
      if (lid === 0) {
        pools.$.written[slots.y] = 1;
        pools.$.geometry[slots.y] = job.version;
        pools.$.reports[job.grant.x] = d.vec2u(job.grant.y, BED_PUBLISHED);
      }
      if (job.index < 0) return;
      if (lid === 0) {
        if (job.known === 0) seas.$[index] = ~std.atomicLoad(landSides.$) & 15;
        pools.$.status[index] = d.vec2u(job.generation, (job.attempt << 1) | 1);
      }
      if (lid >= 4 * SIDE) return;
      const rim = index * 4 * SIDE + lid;
      if (job.known === 0) {
        madeRims.$[rim] = d.vec2f(d.f32(heightOf(rimmed.x)), std.select(-1, stillOf(rimmed.y), rimmed.y > 0));
      }
      let height = madeRims.$[rim].x;
      // An edited tile past the side is judged by its derived bed, awake or asleep
      const near = job.neighbours[side];
      if (near !== SHUT) {
        const there = ((past.y + SIDE) & (SIDE - 1)) * SIDE + ((past.x + SIDE) & (SIDE - 1));
        const at = d.u32(near) * COLUMNS + d.u32(there);
        height = bedOf(derived.$[at], at);
      }
      rims.$[rim] = d.vec2f(height, std.max(madeRims.$[rim].y, height));
    }),
  });

  /** The awake tiles to bed by index, the tiles asleep whose slots wait for the generator's water, and the awake tiles bedded this frame. */
  const queue = new Map<number, { key: number; generation: number; attempt: number }>();
  const alone = new Set<number>();
  let bedded: [number, number, number, number][] = [];
  /** This frame's jobs, and the tiles asleep whose slots they fill. */
  const planned: Bedding[] = [];
  const fills: number[] = [];
  const jobWords = new Int32Array(BEDS * JOB_WORDS);
  let count = 0;

  /** The tile's water slot, claiming one while the pools keep some for the window. */
  function claim(key: number) {
    const lease = leases.at(key) ?? (leases.free > WINDOW_TILES ? leases.transition(key, { kind: 'claim', window: false }) : undefined);
    if (lease) indexTile(key);
    return lease;
  }
  const inWindow = (key: number, [x0, , z0]: readonly number[]) => {
    const [bx, bz] = placeOf(key);
    const [x, z] = [bx * SIDE, bz * SIDE];
    return x >= x0! && z >= z0! && x < x0! + VOLUME && z < z0! + VOLUME;
  };

  return {
    /** Queues the tile at `key` for bedding as awake index `index`. */
    queue(index: number, key: number, generation: number, attempt: number) {
      queue.set(index, { key, generation, attempt });
    },
    /** Cancels the bed work queued for awake index `index` if it is still the tile at `key`'s. */
    unqueue(index: number, key: number) {
      if (queue.get(index)?.key === key) queue.delete(index);
    },
    queued: (index: number) => queue.has(index),
    /** Queues the tile at `key`, asleep, for its slot to take the generator's water. */
    alone(key: number) {
      if (!leases.awakeAt(key)) alone.add(key);
    },
    get waiting() {
      return queue.size > 0 || alone.size > 0;
    },
    get bedded() {
      return bedded;
    },
    /** The tiles asleep whose slots take the generator's water this frame. */
    fills: fills as readonly number[],

    /** Starts a frame: nothing is bedded yet. */
    take() {
      bedded = [];
    },

    begin() {
      planned.length = 0;
      fills.length = 0;
      count = 0;
    },

    /**
     * Plans the tiles asleep whose slots take the generator's water, or list their records again,
     * before the lays: those in the volume at `corner` whose water the window holds drop out.
     */
    planAlone(corner: readonly number[]) {
      for (const key of alone) {
        if (planned.length === BEDS) break;
        if (leases.awakeAt(key) || (inWindow(key, corner) && water.groundOnly(key))) {
          alone.delete(key);
          continue;
        }
        const lease = claim(key);
        if (!lease) continue;
        const slot = slotOf(key, tileOf(key));
        if (slot < 0) continue;
        const fill = !lease.filled;
        planned.push({ index: -1, key, slot, near: [SHUT, SHUT, SHUT, SHUT], fill, generation: 0, attempt: 0 });
        if (!fill) continue;
        fills.push(key);
        lease.filled = true;
      }
    },

    /** Plans the awake tiles to bed, each derived as it now is, with its neighbours. */
    planAwake() {
      for (const [index, { key, generation, attempt }] of queue) {
        if (planned.length === BEDS) break;
        // Two jobs on one slot in a pass would list its records over each other
        if (planned.some((job) => job.key === key)) continue;
        const lease = claim(key);
        if (!lease) {
          queue.delete(index);
          continue;
        }
        const slot = slotOf(key, tileOf(key));
        if (slot < 0) break;
        const [bx, bz] = placeOf(key);
        const near = SIDE_OFFSETS.map(([dx, dz]) => {
          const beside = tileKey(bx + dx, bz + dz);
          const there = tileOf(beside);
          return there || leases.at(beside) ? slotOf(beside, there) : SHUT;
        });
        if (near.includes(-1)) break;
        planned.push({ index, key, slot, near, fill: !lease.filled, generation, attempt });
      }
    },

    /** Drops the frame's jobs, giving back the fills they took. */
    drop() {
      for (const key of fills) leases.at(key)!.filled = false;
      fills.length = 0;
      planned.length = 0;
    },

    /** Writes the jobs the water grants pages for, with the volume at `corner`. */
    write(corner: readonly number[]) {
      for (const { index, key, slot, near, fill, generation, attempt } of planned) {
        const [bx, bz] = placeOf(key);
        const leaseSlot = leases.at(key)!.slot;
        const version = tileOf(key)?.edits ?? 0;
        const grant = water.prepareBed(key, leaseSlot, version, inWindow(key, corner));
        if (!grant) {
          if (index < 0 && fill) leases.at(key)!.filled = false;
          continue;
        }
        const at = count++ * JOB_WORDS;
        jobWords[at + JOB.tile] = bx;
        jobWords[at + JOB.tile + 1] = bz;
        jobWords[at + JOB.index] = index;
        jobWords[at + JOB.fill] = Number(fill);
        jobWords[at + JOB.slots] = slot;
        jobWords[at + JOB.slots + 1] = leaseSlot;
        jobWords.set(near, at + JOB.neighbours);
        jobWords[at + JOB.generation] = generation;
        jobWords[at + JOB.attempt] = attempt;
        jobWords[at + JOB.version] = version;
        jobWords.set([grant.index, grant.serial, grant.pages, Number(grant.reuse)], at + JOB.grant);
        const lease = leases.byIndex(index);
        jobWords[at + JOB.known] = Number(lease?.state === 'active' && lease.key === key);
        if (index < 0) {
          alone.delete(key);
          continue;
        }
        queue.delete(index);
        bedded.push([index, key, generation, attempt]);
        // A tile the lake owned, woken, takes its record's water into its slot from the reservoir
        if (fill) lakeOf()?.leave(key);
      }
      if (count) root.device.queue.writeBuffer(root.unwrap(jobs), 0, jobWords, 0, count * JOB_WORDS);
    },

    /** The jobs this frame. */
    get count() {
      return count;
    },

    record(pass: TgpuComputePass) {
      if (count) bed.with(pass).dispatchWorkgroups(count);
    },

    pipelines: [bed],

    destroy() {
      for (const made of [jobs, madeRims.buffer]) made.destroy();
    },
  };
}
