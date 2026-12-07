import { type Frame, readback } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { placeOf, SIDE, SIDE_SHIFT, tileKey } from '../../world/bricks.ts';
import { WET } from '../../water/fluid.ts';
import { BANKED, GENERATED, type Lake, MOST, outsideOf, SEA_STILL, SURVEYED, SURVEYS } from '../../water/lakes.ts';
import { heightOf, settledTop, stillWord } from '../../world/land.ts';
import { SEA } from '../../world/cells.ts';
import {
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
  TileWater,
  WATERS,
} from '../terrain.ts';
import { type Pool } from './derive.ts';
import { ASK, type Asked } from './gen.ts';
import { COLUMNS, type Context, fieldsOf, mapIndex, onMap, seaBand } from './schema.ts';

const SettleJob = d.struct({ tile: d.vec2i, slot: d.u32, index: d.u32, entry: d.u32, key: d.u32, level: d.f32, lake: d.u32 });
const SETTLE_JOB = fieldsOf(SettleJob);
const SETTLE_WORDS = d.sizeOf(SettleJob) / 4;
const SETTLES = 64;
const LakeJob = d.struct({ tile: d.vec2i, entry: d.u32, key: d.u32, level: d.f32, sides: d.u32, lake: d.u32 });
const LAKE_JOB = fieldsOf(LakeJob);
const LAKE_WORDS = d.sizeOf(LakeJob) / 4;
const LAKE_TILES = MOST;

interface Queued {
  slot: number;
  index: number;
  key: number;
  bx: number;
  bz: number;
  lake: boolean;
}

interface Settling extends Queued {
  entry: number;
}

export function create(root: TgpuRoot, { where, map, pools, stills, water, beds, settled }: Context, { generated }: Pool) {
  const { leases } = water;
  const settleJobs = root.createBuffer(d.arrayOf(SettleJob, SETTLES)).$usage('storage');
  const settleJob = settleJobs.as('readonly');
  const lakeJobs = root.createBuffer(d.arrayOf(LakeJob, LAKE_TILES)).$usage('storage');
  const lakeJob = lakeJobs.as('readonly');
  const surveyBlocks = root.createUniform(d.arrayOf(d.vec4i, SURVEYS));
  const surveyWords = new Int32Array(SURVEYS * 4);
  const surveyed = root.createMutable(d.arrayOf(d.u32, SURVEYS * SURVEYED * SURVEYED));

  const placeIn = (tile: d.v2i, lid: number) => {
    'use gpu';
    return tile * SIDE + d.vec2i(lid & (SIDE - 1), lid >>> SIDE_SHIFT);
  };
  const baseCell = (place: d.v2i) => {
    'use gpu';
    const at = place - where.$.levels[0].xy;
    return std.select(-1, d.i32(mapIndex(0, at)), onMap(at));
  };
  const keepStill = (cell: number, top: number) => {
    'use gpu';
    stills.$[cell] = top;
    // Level 0 lays only edited columns. Update the water word here for unedited columns
    map.$[WATERS + cell] = stillWord(top, d.f32(heightOf(map.$[cell])));
  };

  /** Accumulate wet surface heights in units of 1/64 cell */
  const settledSums = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), 5));
  // Record the mean surface over wet columns using their last awake beds. Retain the sea plane
  // for a lowered lake within LOWERED of sea level. Publish its surface to level 0
  const settle = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      const job = SettleJob(settleJob.$[wid.x]);
      const depth = pools.$.depths[job.slot * COLUMNS + lid];
      const ground = beds.$[job.index * COLUMNS + lid];
      const place = placeIn(job.tile, lid);
      // The lake accounts only for its own water body within a tile
      const other = settled.outsideOf(job.lake, place);
      if (job.lake !== 0 && !other) std.atomicAdd(settledSums.$[4], d.u32(depth * BANKED.joins + 0.5));
      if (depth > WET) {
        std.atomicAdd(settledSums.$[0], d.u32((ground + depth) * 64 + 0.5));
        std.atomicAdd(settledSums.$[1], 1);
        std.atomicAdd(settledSums.$[2], d.u32(depth * 64 + 0.5));
        const rest = pools.$.depths[RESTS + job.slot * COLUMNS + lid];
        if (rest > WET && seaBand(ground + rest)) std.atomicOr(settledSums.$[3], 1);
      }
      std.workgroupBarrier();
      const wet = std.atomicLoad(settledSums.$[1]);
      const lake = job.lake !== 0;
      const level = std.select(
        std.select(0, d.f32(std.atomicLoad(settledSums.$[0])) / 64 / d.f32(std.max(wet, 1)), wet > 0),
        job.level,
        lake,
      );
      const had = TileWater(pools.$.settled[job.entry]);
      const sea =
        lake || std.atomicLoad(settledSums.$[3]) !== 0 || (had.state !== 0 && had.key === job.key && (had.state & SETTLE.plane) !== 0);
      const plane = (wet > 0 || lake) && sea && seaBand(level);
      std.storageBarrier();
      if (lid === 0) {
        pools.$.settled[job.entry] = TileWater({
          key: job.key,
          level,
          volume: d.f32(std.atomicLoad(settledSums.$[2])) / 64,
          state: d.u32(SETTLE.settled) | std.select(d.u32(0), SETTLE.plane, plane) | std.select(d.u32(0), SETTLE.lake, lake),
          lake: job.lake,
        });
        if (lake) std.atomicAdd(pools.$.banked[1], std.atomicLoad(settledSums.$[4]));
      }
      const cell = baseCell(place);
      if (!other && cell >= 0) keepStill(d.u32(cell), settledTop(level, plane));
    }),
  });

  /** One lane per job writes its tile's settled entry */
  const drawLake = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [1],
      in: { wid: d.builtin.workgroupId },
    })(({ wid }) => {
      'use gpu';
      const job = LakeJob(lakeJob.$[wid.x]);
      const level = job.level;
      const had = TileWater(pools.$.settled[job.entry]);
      pools.$.settled[job.entry] = TileWater({
        key: job.key,
        level,
        volume: std.select(0, had.volume, had.state !== 0 && had.key === job.key),
        state: d.u32(SETTLE.settled | SETTLE.lake) | std.select(d.u32(0), SETTLE.plane, seaBand(level)) | (job.sides << SIDES_SHIFT),
        lake: job.lake,
      });
    }),
  });
  const drawLakeCells = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [COLUMNS],
      in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ wid, lid }) => {
      'use gpu';
      const job = LakeJob(lakeJob.$[wid.x]);
      const place = placeIn(job.tile, lid);
      const cell = baseCell(place);
      if (!settled.outsideOf(job.lake, place) && cell >= 0) keepStill(d.u32(cell), settled.still(place, d.u32(0)));
    }),
  });

  /**
   * The generator's columns a survey reads, each of its blocks' unburnt at a column's spacing, where
   * no burn or tree changes a column's height or still water.
   */
  const asked: Asked = {
    jobs: SURVEYS,
    per: SURVEYED * SURVEYED,
    at: (job, i) => {
      'use gpu';
      return d.vec4i(surveyBlocks.$[job].xy + d.vec2i(i % SURVEYED, std.intdiv(i, SURVEYED)), 1, ASK.unburnt);
    },
  };
  const survey = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= SURVEYS * SURVEYED * SURVEYED) return;
      const made = generated(id.x);
      surveyed.$[id.x] = d.u32(heightOf(made.x)) | std.select(d.u32(0), SEA_STILL, made.y === SEA);
    }),
  });

  const entries = new Map<number, number>();
  const taken = new Uint8Array(SETTLED_ENTRIES);
  let settles: Queued[] = [];
  let settling: Settling[] = [];
  const settleWords = new Uint32Array(SETTLES * SETTLE_WORDS);
  const settleLevels = new Float32Array(settleWords.buffer);

  let lake: Lake | undefined;
  const lakeWords = new Int32Array(LAKE_TILES * LAKE_WORDS);
  const lakeLevels = new Float32Array(lakeWords.buffer);
  let drawing = 0;
  /** The lake word, as `TileWater.lake`, of each of the active lake's tiles that holds another body's water, and persistent mask slots across lakes */
  const masked = new Map<number, number>();
  const keptMasks = new Map<string, number>();
  let usedMasks = 0;
  const lakeWordOf = (key: number) => masked.get(key) ?? 1;

  /** Surveys asked for and not yet dispatched, the blocks of the one dispatched this frame, and what reads it back */
  const surveys: {
    blocks: readonly (readonly [number, number])[];
    resolve: (columns: Uint32Array) => void;
    reject: (error: unknown) => void;
  }[] = [];
  let surveying = 0;
  const surveyReader = readback.create(root, surveyed.buffer, {
    bytes: true,
    staging: 1,
    decode: (bytes) => new Uint32Array(bytes.slice(0)),
  });

  const probe = (bx: number, bz: number, busy: (at: number) => boolean) => {
    const start = settledEntryOf(bx, bz);
    for (let n = 0; n < SETTLED_PROBES; n++) {
      const at = (start + n) & (SETTLED_ENTRIES - 1);
      if (!busy(at)) return at;
    }
    return -1;
  };

  /** Whether `(bx, bz)` fits alongside already-queued settles without reserving a slot ahead of dispatch */
  function canFit(bx: number, bz: number, record: number) {
    if (entries.has(record)) return true;
    const pending = new Set<number>();
    const busy = (at: number) => taken[at] !== 0 || pending.has(at);
    for (const queued of settles) {
      if (entries.has(queued.key)) continue;
      const at = probe(queued.bx, queued.bz, busy);
      if (at >= 0) pending.add(at);
    }
    return probe(bx, bz, busy) >= 0;
  }

  /** Allocate a record entry on first use, returning -1 if the table is full */
  function entryFor(bx: number, bz: number) {
    const record = settledKeyOf(bx, bz) >>> 0;
    const entry = entries.get(record);
    if (entry !== undefined) return entry;
    const at = probe(bx, bz, (slot) => taken[slot] !== 0);
    if (at < 0) return -1;
    taken[at] = 1;
    entries.set(record, at);
    return at;
  }

  function drawLakeTiles(drawn: number[]) {
    drawing = 0;
    const wanted = lake?.wanted;
    if (!lake || !wanted) return;
    const levels = new Map<number, number>();
    for (const [key, level] of wanted) {
      const [bx, bz] = placeOf(key);
      const existed = entries.has(settledKeyOf(bx, bz) >>> 0);
      const entry = entryFor(bx, bz);
      if (entry < 0 || drawing === LAKE_TILES) continue;
      const at = drawing++ * LAKE_WORDS;
      lakeWords.set([bx, bz], at + LAKE_JOB.tile);
      lakeWords[at + LAKE_JOB.entry] = entry;
      lakeWords[at + LAKE_JOB.key] = settledKeyOf(bx, bz);
      lakeLevels[at + LAKE_JOB.level] = level;
      lakeWords[at + LAKE_JOB.sides] = lake.sides(key);
      lakeWords[at + LAKE_JOB.lake] = lakeWordOf(key);
      levels.set(key, level);
      // Newly owned tiles at the generated surface already have the correct map word
      if (existed || Math.abs(level - GENERATED) >= 1 / 1024) drawn.push(key);
    }
    lake.redrawn(levels);
    if (drawing) root.device.queue.writeBuffer(root.unwrap(lakeJobs), 0, lakeWords, 0, drawing * LAKE_WORDS);
  }

  function settleTiles() {
    const queued = settles;
    settles = [];
    settling = [];
    for (const item of queued) {
      const { slot, index, key, bx, bz, lake: joined } = item;
      const entry = entryFor(bx, bz);
      if (entry < 0) {
        if (joined) lake?.cancel(tileKey(bx, bz));
        continue;
      }
      const at = settling.length * SETTLE_WORDS;
      settling.push({ slot, index, entry, key, bx, bz, lake: joined });
      // Recheck ownership because the window can reclaim a tile before settlement
      const joins = joined && !!lake?.owns(tileKey(bx, bz));
      settleWords.set([bx, bz], at + SETTLE_JOB.tile);
      settleWords[at + SETTLE_JOB.slot] = slot;
      settleWords[at + SETTLE_JOB.index] = index;
      settleWords[at + SETTLE_JOB.entry] = entry;
      settleWords[at + SETTLE_JOB.key] = key;
      settleWords[at + SETTLE_JOB.lake] = joins ? lakeWordOf(tileKey(bx, bz)) : 0;
      const level = lake?.levelAt(tileKey(bx, bz)) ?? 0;
      settleLevels[at + SETTLE_JOB.level] = level;
      if (joins) lake!.dispatched(tileKey(bx, bz), level);
    }
    if (settling.length) root.device.queue.writeBuffer(root.unwrap(settleJobs), 0, settleWords, 0, settling.length * SETTLE_WORDS);
  }

  return {
    asked,

    get surveying() {
      return surveying;
    },

    /** Includes both committed and queued records */
    recorded: (bx: number, bz: number) => {
      const key = settledKeyOf(bx, bz) >>> 0;
      return entries.has(key) || settles.some((queued) => queued.key === key);
    },

    /** Queues the tile at `bx, bz`, its water in `slot`, to keep its record; false when the frame's jobs or its probes are full */
    queue(slot: number, index: number, bx: number, bz: number, joins: boolean) {
      const key = settledKeyOf(bx, bz) >>> 0;
      const existing = settles.find((queued) => queued.key === key);
      if (existing) {
        existing.slot = slot;
        existing.index = index;
        existing.lake = joins && !!lake;
        return true;
      }
      if (settles.length === SETTLES) return false;
      if (!canFit(bx, bz, key)) return false;
      // Keep the slot visible until the record can take its place
      settles.push({ slot, index, key, bx, bz, lake: joins && !!lake });
      return true;
    },

    cancel(bx: number, bz: number) {
      if (!settles.length) return;
      settles = settles.filter((queued) => {
        const kept = queued.bx !== bx || queued.bz !== bz;
        if (!kept && queued.lake) lake?.cancel(tileKey(bx, bz));
        return kept;
      });
    },

    get lake() {
      return lake;
    },

    set lake(next) {
      lake = next;
      // Its tiles, and the masks of those that hold another body's water; past `LAKE_MASKS`, a tile draws as its lake's whole.
      // Mask slots are kept monotonically across lake switches so previously settled lakes never have their masks overwritten.
      masked.clear();
      const start = usedMasks;
      const added: Uint32Array[] = [];
      const members = new Uint32Array(SETTLED_ENTRIES);
      for (const [key, heights] of next?.members ?? []) {
        const [bx, bz] = placeOf(key);
        const tag = settledKeyOf(bx, bz) >>> 0 || 1;
        let at = settledEntryOf(bx, bz);
        for (let n = 0; n < SETTLED_PROBES; n++) {
          if (members[at] === 0 || members[at] === tag) {
            members[at] = tag;
            break;
          }
          at = (at + 1) & (SETTLED_ENTRIES - 1);
        }
        const mask = outsideOf(heights);
        if (!mask) continue;
        const sig = mask.join();
        let word = keptMasks.get(sig);
        if (word === undefined) {
          if (usedMasks === LAKE_MASKS) continue;
          word = usedMasks++ + 2;
          keptMasks.set(sig, word);
          added.push(mask);
        }
        masked.set(key, word);
      }
      root.device.queue.writeBuffer(root.unwrap(pools.buffer), MEMBERS_AT, members);
      if (added.length) {
        const masks = new Uint32Array(added.length * 8);
        added.forEach((mask, n) => masks.set(mask, n * 8));
        root.device.queue.writeBuffer(root.unwrap(pools.buffer), MASKS_AT + start * 32, masks);
      }
    },

    survey: (blocks: readonly (readonly [number, number])[]) =>
      new Promise<Uint32Array>((resolve, reject) => surveys.push({ blocks, resolve, reject })),

    get waiting() {
      return settles.length > 0 || surveys.length > 0 || lake?.wanted !== undefined;
    },

    write(drawn: number[]) {
      if (surveys.length && !surveying) {
        const { blocks } = surveys[0]!;
        surveyWords.fill(0);
        for (let n = 0; n < Math.min(blocks.length, SURVEYS); n++) {
          surveyWords[n * 4] = blocks[n]![0];
          surveyWords[n * 4 + 1] = blocks[n]![1];
        }
        surveyBlocks.write(surveyWords);
        surveying = blocks.length;
      }
      // Write the lake's current level before assigning levels to tiles joining this frame
      drawLakeTiles(drawn);
      settleTiles();
    },

    record(pass: TgpuComputePass) {
      // Before any bed or lay reads the records, and before their slots are claimed again
      if (drawing) {
        drawLake.with(pass).dispatchWorkgroups(drawing);
        drawLakeCells.with(pass).dispatchWorkgroups(drawing);
      }
      drawing = 0;
      if (surveying) {
        survey.with(pass).dispatchWorkgroups((surveying * SURVEYED * SURVEYED) / 64);
        const { resolve, reject } = surveys.shift()!;
        const count = surveying * SURVEYED * SURVEYED;
        surveyReader.next().then((columns) => resolve(columns.subarray(0, count)), reject);
        surveying = 0;
      }
      // Commit each record before handing its slot back to the pool
      if (settling.length) settle.with(pass).dispatchWorkgroups(settling.length);
      for (const { bx, bz } of settling) {
        const key = tileKey(bx, bz);
        if (leases.at(key) && !leases.awakeAt(key)) leases.transition(key, { kind: 'release' });
      }
      settling = [];
    },

    capture(frame: Frame) {
      surveyReader.capture(frame);
    },

    pipelines: [settle, drawLake, drawLakeCells, survey],

    destroy() {
      for (const made of [settleJobs, lakeJobs, surveyed.buffer, surveyReader]) made.destroy();
    },
  };
}
