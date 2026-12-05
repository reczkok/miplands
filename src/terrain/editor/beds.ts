import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { placeOf, SIDE, SIDE_OFFSETS, SIDE_SHIFT, SIDES, type Tile, tileKey } from '../../world/bricks.ts';
import { VOLUME } from '../../world/cells.ts';
import { remapOver } from '../../water/interval-remap.ts';
import type { Lake } from '../../water/lakes.ts';
import { BED_DEFERRED, BED_PUBLISHED, packFloors, PAGE_RECORDS, seaColumn, WINDOW_TILES } from '../../water/pools.ts';
import { heightOf, OPEN, openCellOf, stillOf } from '../../world/land.ts';
import { bottomOf, topOf } from '../../world/runs.ts';
import { AWAKE, RESTS, SKY } from '../terrain.ts';
import { type Pool } from './derive.ts';
import { ASK, type Asked, NOT_ASKED, SKIP, SKIPPED } from './gen.ts';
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
/**
 * The generated columns a bed job reads, in the order of its rounds: its tile's own, then the four
 * tiles beside it a quarter of each a round, then the cells just past its sides, then the ring of
 * `OPEN` points about each side, up to the generator's next multiple of 64.
 */
const SIDES_AT = SIDE * SIDE;
const RIM_AT = SIDES_AT + 4 * SIDE * SIDE;
const RING_AT = RIM_AT + 4 * SIDE;
const ASKED = Math.ceil((RING_AT + 4 * OPEN.samples) / 64) * 64;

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
export function create(root: TgpuRoot, context: Context, { derived, LISTS, VERSIONS, bedOf, slotOf, generated }: Pool, { tileOf, indexTile, lakeOf }: { tileOf: (key: number) => Tile | undefined; indexTile: (key: number) => void; lakeOf: () => Lake | undefined }) {
  const { store, records, pools, water, beds, rims, seas, landAt, settled, inBase } = context;
  const { leases } = water;
  const jobs = root.createBuffer(d.arrayOf(BedJob, BEDS)).$usage('uniform');
  const bedding = jobs.as('uniform');
  /**
   * Each awake index's rim cells as generated, as its tile was last bedded: their shaped height
   * and still surface, or -1 for none. The generator never changes them, so a tile bedded again
   * reads them, and its sea sides, rather than generating them again.
   */
  const madeRims = root.createMutable(d.arrayOf(d.vec2f, AWAKE * 4 * SIDE));

  /** Whether a bed job's tile and its rim read level 0's base, which holds them, rather than the generator. */
  const basedAt = (tile: d.v2i) => {
    'use gpu';
    return inBase(tile * SIDE - SIDE, 3 * SIDE);
  };
  /** Whether a bed job takes the generator's water into its slot, its tile's columns' still water. */
  const filling = (job: number) => {
    'use gpu';
    return bedding.$[job].fill !== 0 || pools.$.written[bedding.$[job].slots.y] === 0;
  };
  /** Whether a bed job's tile is newly awake, so it reads the tiles beside it and its rims. */
  const freshly = (job: number) => {
    'use gpu';
    return bedding.$[job].index >= 0 && bedding.$[job].known === 0;
  };
  /**
   * A cell of a tile beside a bed job's tile `tile`, which thread `lid` reads in round `round`:
   * each 32 threads take a side's 32 cells, a side a round, a quarter of each side's tile a round.
   */
  const besideOf = (tile: d.v2i, round: number, lid: number) => {
    'use gpu';
    const way = ((lid >>> 5) + round) & 3;
    const at = (lid & 31) + 32 * ((lid >>> 7) + 2 * round);
    return (tile + SIDES.$[way]) * SIDE + d.vec2i(d.i32(at & (SIDE - 1)), d.i32(at >>> SIDE_SHIFT));
  };
  /** Where the cell of rim thread `lid` lies from a tile's corner, just past the side `lid >>> SIDE_SHIFT` names. */
  const pastOf = (lid: number) => {
    'use gpu';
    const side = lid >>> SIDE_SHIFT;
    const k = d.i32(lid & (SIDE - 1));
    let past = d.vec2i(SIDE, k);
    if (side === 1) past = d.vec2i(-1, k);
    if (side === 2) past = d.vec2i(k, SIDE);
    if (side === 3) past = d.vec2i(k, -1);
    return past;
  };
  /** Whether a generated column, as `generated` gives it, is not the generator's sea over `place`, as its tile's record draws it. */
  const landOf = (made: d.v2u, place: d.v2i) => {
    'use gpu';
    return !seaColumn(made.x, settled.still(place, made.y));
  };
  /** Whether the first round found land on the side `way` of bed job `job`'s tile: the generator need not ask past it. */
  const landedFirst = (job: number, way: number) => {
    'use gpu';
    const tile = bedding.$[job].tile;
    for (let k = d.u32(0); k < 64; k++) {
      const lid = (k & 31) + 32 * way + 128 * (k >>> 5);
      if (landOf(generated(job * ASKED + SIDES_AT + lid), besideOf(tile, d.u32(0), lid))) return true;
    }
    return false;
  };
  /**
   * The generated columns a bed job's first pass reads: its tile's own where it fills and the base
   * does not hold them; and newly awake, the first round of the tiles beside it, and its rim's
   * where the base does not hold them.
   */
  const asked: Asked = {
    jobs: BEDS,
    per: ASKED,
    at: (job, i) => {
      'use gpu';
      const tile = bedding.$[job].tile;
      const based = basedAt(tile);
      if (i < SIDES_AT) {
        if (based || !filling(job)) return NOT_ASKED;
        return d.vec4i(tile * SIDE + d.vec2i(d.i32(i & (SIDE - 1)), d.i32(i >>> SIDE_SHIFT)), 1, ASK.burnt);
      }
      if (!freshly(job)) return NOT_ASKED;
      if (i < SIDES_AT + SIDE * SIDE) return d.vec4i(besideOf(tile, d.u32(0), i - SIDES_AT), 1, ASK.burnt);
      if (i >= RIM_AT && i < RING_AT && !based) return d.vec4i(tile * SIDE + pastOf(i - RIM_AT), 1, ASK.burnt);
      return NOT_ASKED;
    },
  };
  /**
   * The generated columns its second pass reads, once the first's are in: the rest of the tiles
   * beside a newly awake tile, and the ring of `OPEN` points about each side, only on a side where
   * the first round found no land, as the bed passes over a side found to hold land.
   */
  const askedSides: Asked = {
    jobs: BEDS,
    per: ASKED,
    at: (job, i) => {
      'use gpu';
      if (!freshly(job) || i < SIDES_AT + SIDE * SIDE || (i >= RIM_AT && i < RING_AT) || i >= RING_AT + 4 * OPEN.samples) return NOT_ASKED;
      const tile = bedding.$[job].tile;
      const ring = i >= RING_AT;
      const lid = std.select((i - SIDES_AT) & (SIDE * SIDE - 1), i - RING_AT, ring);
      const round = (i - SIDES_AT) >>> (2 * SIDE_SHIFT);
      const way = std.select(((lid >>> 5) + round) & 3, std.intdiv(lid, OPEN.samples), ring);
      if (landedFirst(job, way)) return SKIP;
      if (ring) return d.vec4i(openCellOf(tile + SIDES.$[way], lid % OPEN.samples), OPEN.spacing, ASK.unburnt);
      return d.vec4i(besideOf(tile, round, lid), 1, ASK.burnt);
    },
  };

  /** Of a bed job's tile's four sides, those whose tile has a column that is not the generator's sea, a bit each. */
  const landSides = tgpu.workgroupVar(d.atomic(d.u32));
  const bedFloors = tgpu.workgroupVar(d.arrayOf(d.f32, COLUMNS));
  /** How many spaces each of a bed job's columns has besides its ground's, and the block they go into and the one they leave. */
  const spaced = tgpu.workgroupVar(d.arrayOf(d.u32, COLUMNS));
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
   * store has no room, the slot keeps its old block. A roof over a ground's space is a run past it,
   * which lists a space of its own, so a tile needs a block, and `pagesFor` its records' pages,
   * exactly where it lists some space, as the CPU's interval bound counts them.
   */
  const listRecords = (slots: d.v2u, column: number, lid: number, fill: boolean, granted: number, version: number) => {
    'use gpu';
    const list = derived.$[LISTS + slots.x * COLUMNS + lid];
    const ground = d.i32(baseOf(column));
    const runs = std.select(d.u32(0), store.runs.$[list] & 0xffff, list !== 0);
    let floored = d.vec2f(-1, SKY);
    if (list !== 0) floored = groundRunOf(list, ground);
    const own = runs - std.select(d.u32(0), d.u32(1), floored.x >= 0);
    spaced.$[lid] = own;
    std.workgroupBarrier();
    if (lid === 0) {
      let total = d.u32(0);
      for (let n = d.u32(0); n < COLUMNS; n++) total += spaced.$[n];
      const old = records.blockOf(slots.y);
      let block = d.u32(0);
      const needs = total > 0;
      const ready = derived.$[VERSIONS + slots.x] === version;
      if (ready && needs && std.intdiv(total + PAGE_RECORDS - 1, PAGE_RECORDS) <= granted) block = records.store.take(total);
      blocked.$ = d.vec2u(std.select(block, d.u32(SHUT), !ready || (needs && block === 0)), old);
    }
    const blocks = std.workgroupUniformLoad(blocked.$);
    const block = blocks.x;
    const old = blocks.y;
    if (block === SHUT) return false;
    let first = d.u32(0);
    for (let n = d.u32(0); n < lid; n++) first += spaced.$[n];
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
      const past = pastOf(lid);
      // The generated columns it reads, as the generator's passes gave them or from level 0's base:
      // its cell's still water, the cells of the four tiles beside it, and a rim cell's, whose height
      // shaping keeps. Last, a side wholly under the sea is open water, which gives as much as is
      // drawn, only where its ring of `OPEN` points lies under the sea too. The tiles beside it and
      // the rings mark the sides that hold land; the second pass asked for none past a side whose
      // first round found it. The tile's own still and its rim cell read level 0's base where it
      // holds them; either way a settled tile's record stands in for the generator's water
      const based = basedAt(job.tile);
      const asks = wid.x * ASKED;
      let still = d.u32(0);
      let rimmed = d.vec2u();
      if (fill) {
        const place = job.tile * SIDE + local;
        if (based) still = landAt(place).y;
        else still = settled.still(place, generated(asks + lid).y);
      }
      if (job.index >= 0 && job.known === 0) {
        for (let round = d.u32(0); round < 4; round++) {
          const made = generated(asks + SIDES_AT + round * SIDE * SIDE + lid);
          if (made.y !== SKIPPED && landOf(made, besideOf(job.tile, round, lid))) std.atomicOr(landSides.$, d.u32(1) << (((lid >>> 5) + round) & 3));
        }
        if (lid < 4 * SIDE) {
          const cell = job.tile * SIDE + past;
          if (based) rimmed = landAt(cell);
          else {
            const made = generated(asks + RIM_AT + lid);
            rimmed = d.vec2u(made.x, settled.still(cell, made.y));
          }
        }
        if (lid < 4 * OPEN.samples) {
          const made = generated(asks + RING_AT + lid);
          if (made.y !== SKIPPED && !seaColumn(made.x, made.y)) std.atomicOr(landSides.$, d.u32(1) << std.intdiv(lid, OPEN.samples));
        }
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
    asked,
    askedSides,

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
          // A refused fill gives its water back: no job writes the slot, so it stays out of `fills`
          if (index < 0 && fill) {
            leases.at(key)!.filled = false;
            fills.splice(fills.indexOf(key), 1);
          }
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
