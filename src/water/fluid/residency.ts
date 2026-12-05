import { d, std, tgpu } from 'typegpu';
import { SIDE } from '../../world/bricks.ts';
import { STOREYS, VOLUME } from '../../world/cells.ts';
import { OPEN, openCellOf, shapeAt } from '../../world/land.ts';
import { Flows, remapOver } from '../interval-remap.ts';
import { DEPARTED, DEPARTED_PAGES_SHIFT, openToWater, packFloors, RESTS, seaColumn, SKY, WINDOW_TILES } from '../pools.ts';
import {
  AROUND, ARRIVED, Cell, CHANGED, COLUMNS, countOf, DEPTHS_HEADER, fastestOf, firstOf, FLUX, HAND, LAYS_AT, MOVED, OWNED, RUSHING, shelvesWord, SHUT,
  SLICE_SHIFT, Space, SPACES, Stored, STIRRED, TILES, WATERED, WET,
} from './schema.ts';
import type { State } from './state.ts';

/**
 * The window's tiles coming and going: `hand` confirms what each departing tile leaves in its
 * slot, `admit` gives each slot whose column left the window to the one that came in, `want` and
 * `remap` list the columns' spaces anew from the volume, `store` writes tiles' water into their
 * slots, `differ` marks the tiles off their rest, and `seaRing` finds the open sea about the window.
 */
export function create(state: State) {
  const {
    root, terrain, records, where, cell, held, depth, shelfCount, flowed, activity, tiled, ringSea, pool, cornerOf, slotOf, inTile, laneAt, tileOf,
    poolOf, landGroundAt, restAt, writeDepth, unbacked, readySlice, threadOf,
  } = state;
  const { leaseAt } = terrain.water;
  const storing = root.createUniform(Stored);
  const handing = root.createUniform(Stored);
  const handGenerations = root.createUniform(d.arrayOf(d.vec4u, WINDOW_TILES / 4));
  const handWet = tgpu.workgroupVar(d.atomic(d.u32));
  const handReady = tgpu.workgroupVar(d.u32);
  const marking = tgpu.workgroupVar(d.atomic(d.u32));
  const leased = tgpu.workgroupVar(d.i32);
  const tileKernel = tgpu.computeFn({ workgroupSize: [COLUMNS], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } });
  const columnKernel = tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } });

  /** A column's spaces as they stood: its ground's, those it listed, then its arriving tile's records in the live slice. */
  const Before = d.struct({
    ground: d.vec2f, first: d.u32, count: d.u32, memory: Flows,
    /** The arriving tile's first record in this column, and the live slice's floor. */
    records: d.u32, slice: d.f32,
  });
  const windowBefore = {
    read: (before: d.Infer<typeof Before>, k: number) => {
      'use gpu';
      if (k === 0) return d.vec2f(before.ground);
      if (k <= before.count) {
        const space = cell.$.spaces[before.first + k - 1];
        return d.vec2f(space.floor, space.water);
      }
      const record = records.atRecord(before.records, k - before.count - 1);
      const floor = records.floorOf(record);
      // The tile's other storeys keep their water in the slot
      if (floor < before.slice || floor >= before.slice + STOREYS) return d.vec2f(-1, 0);
      const water = records.valueOf(record, 1);
      records.setValue(record, 1, 0);
      return d.vec2f(floor, water);
    },
    flows: (before: d.Infer<typeof Before>, k: number) => {
      'use gpu';
      if (k === 0) return Flows(before.memory);
      if (k <= before.count) {
        const space = cell.$.spaces[before.first + k - 1];
        return Flows({ out: space.out, kept: space.kept });
      }
      const record = records.atRecord(before.records, k - before.count - 1);
      return Flows({ out: records.flowsOf(record, 4), kept: records.flowsOf(record, 8) });
    },
  };
  /** A column's spaces as listed anew: its slot, its first listed space, and its ground's floor and ceiling. */
  const After = d.struct({ slot: d.u32, first: d.u32, floor: d.f32, ceiling: d.f32 });
  const windowAfter = {
    read: (after: d.Infer<typeof After>, k: number) => {
      'use gpu';
      if (k === 0) return d.vec3f(after.floor, after.ceiling, cell.$.columns[after.slot].water);
      const space = cell.$.spaces[after.first + k - 1];
      return d.vec3f(space.floor, space.ceiling, space.water);
    },
    setDepth: (after: d.Infer<typeof After>, k: number, water: number) => {
      'use gpu';
      if (k === 0) cell.$.columns[after.slot].water = water;
      else {
        const space = cell.$.spaces[after.first + k - 1];
        space.water = water;
        space.top = space.floor + water;
      }
    },
    setFlows: (after: d.Infer<typeof After>, k: number, memory: d.Infer<typeof Flows>) => {
      'use gpu';
      if (k === 0) {
        cell.$.columns[after.slot].waterOut = d.vec4f(memory.out);
        cell.$.columns[after.slot].kept = d.vec4f(memory.kept);
      } else {
        cell.$.spaces[after.first + k - 1].out = d.vec4f(memory.out);
        cell.$.spaces[after.first + k - 1].kept = d.vec4f(memory.kept);
      }
    },
  };
  const remapWindow = remapOver(windowBefore, windowAfter);
  const remapDeparture = remapOver(windowBefore, { read: records.read, setDepth: records.setDepth, setFlows: records.setMemory });

  /** Confirms rest against both the departing columns and the tile's cold intervals. */
  const hand = root.createComputePipeline({
    compute: tileKernel(({ wid, lid }) => {
      'use gpu';
      const job = handing.$[wid.x];
      const slot = d.u32(job.z);
      const column = job.xy * SIDE + laneAt(lid);
      const source = held.$.columns[slotOf(column)];
      if (job.w === 0) {
        const first = job.xy * SIDE;
        if (lid === 0) handReady.$ = d.u32((source.flags >>> SLICE_SHIFT) !== d.u32(where.$.floor) && readySlice(first, first - cornerOf()));
        if (std.workgroupUniformLoad(handReady.$) === 0) return;
      }
      if ((lid & 1) === 0 && pool.$.geometry[slot] === 0) {
        const beside = held.$.columns[slotOf(column + d.vec2i(1, 0))].seen;
        pool.$.floors[(slot * COLUMNS + lid) >>> 1] = packFloors(source.seen, beside);
      }
      if (std.abs(source.water - source.rest) > WET) std.atomicOr(handWet.$, DEPARTED.wet);
      const block = records.blockOf(slot);
      if ((job.w & HAND.discards) !== 0) {
        const entry = records.entryOf(block, lid);
        const start = records.firstIn(block, entry.x);
        for (let k = d.u32(0); k < records.countIn(entry.y); k++) {
          const record = records.atRecord(start, k);
          if (!records.windowCopy(record) && records.valueOf(record, 1) > 0) std.atomicOr(handWet.$, DEPARTED.wet);
        }
        for (let k = d.u32(0); k < countOf(source.shelves); k++) {
          if (held.$.spaces[firstOf(source.shelves) + k].water > 0) std.atomicOr(handWet.$, DEPARTED.wet);
        }
      }
      std.workgroupBarrier();
      const wet = std.atomicLoad(handWet.$);
      if (lid !== 0) return;
      const discarded = block !== 0 && (job.w & HAND.discards) !== 0 && wet === 0;
      if (discarded) {
        records.store.give(block);
        records.publish(slot, d.u32(0));
        pool.$.geometry[slot] = 0;
      }
      if ((job.w & HAND.confirms) !== 0) {
        const pages = records.store.count(std.select(block, d.u32(0), discarded));
        const flags = wet | std.select(d.u32(0), d.u32(DEPARTED.discarded), discarded) | (pages << DEPARTED_PAGES_SHIFT);
        pool.$.confirmed[slot] = d.vec2u(handGenerations.$[wid.x >>> 2][wid.x & 3], flags);
      }
    }),
  });

  /**
   * Takes each slot whose column left the window for the one that came in: the column leaving
   * writes its water into its tile's slot in the pools, if it has one, and the column coming in
   * takes its tile's, or else the generator's still water over the land as it was.
   */
  const admit = root.createComputePipeline({
    compute: columnKernel(({ id }) => {
      'use gpu';
      if (id.x === 0 && id.y === 0) {
        depth.$[DEPTHS_HEADER] = d.vec2u(cornerOf());
        depth.$[DEPTHS_HEADER + 1] = d.vec2u();
      }
      const thread = threadOf(id);
      const slot = id.y * VOLUME + id.x;
      const leaving = Cell(cell.$.columns[slot]);
      const tile = tileOf(thread.xy) - tiled.$.after;
      const n = d.u32(tile.y * TILES + tile.x);
      const same = std.all(std.eq(leaving.owner, thread.xy));
      const floor = d.u32(where.$.floor);
      const reproject = ((tiled.$.reproject[n >>> 5] >>> (n & 31)) & 1) !== 0 &&
        (leaving.flags >>> SLICE_SHIFT) !== floor && readySlice(thread.xy, thread.zw);
      const active = !unbacked(thread.zw);
      if (same && !reproject && active === ((leaving.flags & OWNED) !== 0)) return;
      if ((leaving.flags & OWNED) !== 0) {
        const out = poolOf(leaving.owner, tiled.$.before, 0);
        if (out !== SHUT) {
          const at = inTile(leaving.owner);
          const block = records.blockOf(out);
          const entry = records.entryOf(block, at);
          const first = records.firstIn(block, entry.x);
          const count = countOf(leaving.shelves);
          for (let k = d.u32(0); k < records.countIn(entry.y); k++) records.clearCopy(records.atRecord(first, k));
          const area = records.Column({ depth: out * COLUMNS + at, first, floor: leaving.seen, roof: records.roofIn(entry.y) });
          if (at === 0) pool.$.written[out] = 1;
          records.setDepth(area, d.u32(0), d.f32(0));
          remapDeparture(Before({
            ground: d.vec2f(leaving.seen, leaving.water),
            first: firstOf(leaving.shelves),
            count,
            memory: Flows({ out: leaving.waterOut, kept: leaving.kept }),
            records: 0,
            slice: 0,
          }), count, area, records.countIn(entry.y));
        }
        // The tile it leaves for takes its flows with its depths
        const gone = tileOf(leaving.owner) - tiled.$.before;
        if (std.all(std.ge(gone, d.vec2i())) && std.all(std.lt(gone, d.vec2i(TILES)))) {
          const m = d.u32(gone.y * TILES + gone.x);
          const index = tiled.$.leaving[m >>> 2][m & 3];
          if (index !== SHUT) {
            flowed.$[index * COLUMNS + inTile(leaving.owner)] = d.vec4f(leaving.waterOut);
            flowed.$[MOVED + index * COLUMNS + inTile(leaving.owner)] = d.vec4f(leaving.kept);
          }
        }
      }
      const ground = landGroundAt(thread.zw);
      const into = poolOf(thread.xy, tiled.$.after, 1);
      const rest = restAt(thread.zw);
      let water = rest;
      if (into !== SHUT && pool.$.written[into] !== 0) water = pool.$.depths[into * COLUMNS + inTile(thread.xy)];
      const woke = tiled.$.awake[n >>> 2][n & 3];
      let waterOut = d.vec4f();
      let kept = d.vec4f();
      if (woke !== SHUT) {
        waterOut = d.vec4f(flowed.$[woke * COLUMNS + inTile(thread.xy)]);
        kept = d.vec4f(flowed.$[MOVED + woke * COLUMNS + inTile(thread.xy)]);
      }
      if (same && reproject) {
        waterOut = d.vec4f(leaving.waterOut);
        kept = d.vec4f(leaving.kept);
      }
      writeDepth(slot, water, d.f32(0), ground);
      cell.$.columns[slot] = Cell({
        waterOut,
        kept,
        owner: thread.xy,
        drift: d.vec2f(),
        water,
        before: water,
        seen: ground,
        top: 0,
        churn: 0,
        ceiling: SKY,
        scale: 1,
        rest,
        flags: std.select(d.u32(0), d.u32(OWNED | ARRIVED), active) | (floor << SLICE_SHIFT),
        shelves: 0,
      });
    }),
  });

  /** Whether a cell of the volume, by its place in the window and its storey, is open to water: air or a tree's. */
  const openAt = (local: d.v2i, storey: number) => {
    'use gpu';
    return openToWater(terrain.voxelAt(d.vec3i(local.x, storey, local.y)));
  };
  /** Whether a run of open cells from `start`, a storey or -1 from under the volume's floor, is the ground's space. */
  const isGround = (start: number, floor: number, ground: number) => {
    'use gpu';
    return std.select(d.f32(floor + start) === ground, ground <= d.f32(floor), start < 0);
  };
  /**
   * A column's spaces in the volume, by its place in the window, its ground and the volume's
   * floor: the ceiling of the ground's, `SKY` for none, and how many others it has, each a run of
   * open cells with rock under it in the volume.
   */
  const spacesIn = (local: d.v2i, ground: number, floor: number) => {
    'use gpu';
    let ceiling = d.f32(SKY);
    let count = d.u32(0);
    let start = d.i32(-1);
    let open = false;
    for (let y = d.i32(0); y <= STOREYS; y++) {
      const air = y < STOREYS && openAt(local, y);
      if (air && !open) {
        open = true;
        start = std.select(y, d.i32(-1), y === 0);
      }
      if (air || !open) continue;
      open = false;
      const top = std.select(d.f32(floor + y), d.f32(SKY), y === STOREYS);
      if (isGround(start, floor, ground)) ceiling = top;
      else if (start > 0) count++;
    }
    return d.vec2f(ceiling, d.f32(count));
  };

  /** Counts the spaces every column of the window asks for, before `remap` lists them, and picks the half they go to. */
  const want = root.createComputePipeline({
    compute: columnKernel(({ id }) => {
      'use gpu';
      if (id.x === 0 && id.y === 0) shelfCount.$.toward = SPACES - cell.$.base;
      const thread = threadOf(id);
      if (unbacked(thread.zw)) return;
      const slot = id.y * VOLUME + id.x;
      if (readySlice(thread.xy, thread.zw)) {
        std.atomicAdd(shelfCount.$.wanted, d.u32(spacesIn(thread.zw, landGroundAt(thread.zw), where.$.floor).y));
      } else std.atomicAdd(shelfCount.$.wanted, countOf(cell.$.columns[slot].shelves));
    }),
  });

  /**
   * Lists each column's spaces anew from the volume, after it filled or was edited: the ground's,
   * between `grounds` and the stretch over it, and the others from the lowest, into the half of the
   * spaces the last listing left alone. The water of each space as it was goes into the space its
   * floor lies in now, or where rock fills that, the lowest one over it; a space holding more than
   * it has room for passes the rest up to the next. Where the window asks for more spaces than a
   * half holds, nothing is listed: every column keeps its spaces and their water, and the CPU
   * hears of it to refuse edits until a listing fits.
   */
  const remap = root.createComputePipeline({
    compute: columnKernel(({ id }) => {
      'use gpu';
      const wanted = std.atomicLoad(shelfCount.$.wanted);
      const fits = wanted <= SPACES;
      if (id.x === 0 && id.y === 0) {
        depth.$[DEPTHS_HEADER + 1].x = std.select(d.u32(1), d.u32(0), fits);
        if (fits) {
          cell.$.base = shelfCount.$.toward;
          std.atomicStore(shelfCount.$.instanceCount, wanted);
        }
      }
      if (!fits) return;
      const thread = threadOf(id);
      if (unbacked(thread.zw)) return;
      const slot = id.y * VOLUME + id.x;
      const here = Cell(cell.$.columns[slot]);
      if (!readySlice(thread.xy, thread.zw)) {
        const count = countOf(here.shelves);
        const first = shelfCount.$.toward + std.atomicAdd(shelfCount.$.listed, count);
        for (let k = d.u32(0); k < count; k++) cell.$.spaces[first + k] = Space(cell.$.spaces[firstOf(here.shelves) + k]);
        cell.$.columns[slot].shelves = shelvesWord(first, count);
        return;
      }
      const ground = landGroundAt(thread.zw);
      const floor = where.$.floor;
      const listed = spacesIn(thread.zw, ground, floor);
      const ceiling = listed.x;
      const count = d.u32(listed.y);
      const first = shelfCount.$.toward + std.atomicAdd(shelfCount.$.listed, count);
      let start = d.i32(-1);
      let open = false;
      let k = d.u32(0);
      for (let y = d.i32(0); y <= STOREYS && k < count; y++) {
        const air = y < STOREYS && openAt(thread.zw, y);
        if (air && !open) {
          open = true;
          start = std.select(y, d.i32(-1), y === 0);
        }
        if (air || !open) continue;
        open = false;
        if (isGround(start, floor, ground) || start <= 0) continue;
        const bottom = d.f32(floor + start);
        cell.$.spaces[first + k] = Space({
          out: d.vec4f(),
          kept: d.vec4f(),
          floor: bottom,
          ceiling: std.select(d.f32(floor + y), d.f32(SKY), y === STOREYS),
          water: 0,
          top: bottom,
          scale: 1,
          slot,
        });
        k++;
      }
      const was = countOf(here.shelves);
      let block = d.u32(0);
      if ((here.flags & ARRIVED) !== 0) {
        const pooled = poolOf(thread.xy, tiled.$.after, 1);
        if (pooled !== SHUT && pool.$.written[pooled] !== 0) block = records.blockOf(pooled);
      }
      const entry = records.entryOf(block, inTile(thread.xy));
      cell.$.columns[slot].water = 0;
      cell.$.columns[slot].waterOut = d.vec4f();
      cell.$.columns[slot].kept = d.vec4f();
      remapWindow(Before({
        ground: d.vec2f(here.seen, here.water),
        first: firstOf(here.shelves),
        count: was,
        memory: Flows({ out: here.waterOut, kept: here.kept }),
        records: records.firstIn(block, entry.x),
        slice: d.f32(floor),
      }), was + records.countIn(entry.y), After({ slot, first, floor: ground, ceiling }), count);
      const water = cell.$.columns[slot].water;
      cell.$.columns[slot].before = water;
      cell.$.columns[slot].ceiling = ceiling;
      cell.$.columns[slot].shelves = shelvesWord(first, count);
      cell.$.columns[slot].seen = ground;
      cell.$.columns[slot].flags = (here.flags & OWNED) | (d.u32(floor) << SLICE_SHIFT);
      writeDepth(slot, water, here.churn, ground);
    }),
  });

  /**
   * Writes the water of tiles in the window into their slots, a workgroup to a tile, so what the
   * levels lay from a slot is what the window holds, and its water at rest beside it.
   */
  const store = root.createComputePipeline({
    compute: tileKernel(({ wid, lid }) => {
      'use gpu';
      const tile = storing.$[wid.x];
      const column = tile.xy * SIDE + laneAt(lid);
      const slot = d.u32(tile.z);
      const source = Cell(held.$.columns[slotOf(column)]);
      const block = records.blockOf(slot);
      if (lid === 0) pool.$.written[slot] = 1;
      pool.$.depths[slot * COLUMNS + lid] = source.water;
      pool.$.depths[RESTS + slot * COLUMNS + lid] = source.rest;
      const entry = records.entryOf(block, lid);
      const first = records.firstIn(block, entry.x);
      for (let k = d.u32(0); k < records.countIn(entry.y); k++) {
        const record = records.atRecord(first, k);
        records.clearCopy(record);
        const floor = records.floorOf(record);
        for (let j = d.u32(0); j < countOf(source.shelves); j++) {
          const shelf = held.$.spaces[firstOf(source.shelves) + j];
          if (floor !== shelf.floor) continue;
          records.setValue(record, 1, shelf.water);
          records.setValue(record, 2, shelf.top);
          records.setValue(record, 3, shelf.scale);
          records.setFlows(record, 4, shelf.out);
          records.setFlows(record, 8, shelf.kept);
          records.markCopy(record);
          break;
        }
      }
    }),
  });

  /**
   * Whether a column's spaces stray from its slot's records, `block`, as `store` would write them:
   * a record whose space's water moved more than `LAYS_AT` from it, or that a space holds and was
   * not copied from, or was copied from and no space holds any more.
   */
  const spacesStray = (here: d.Infer<typeof Cell>, block: number, lid: number) => {
    'use gpu';
    const entry = records.entryOf(block, lid);
    const first = records.firstIn(block, entry.x);
    for (let k = d.u32(0); k < records.countIn(entry.y); k++) {
      const record = records.atRecord(first, k);
      const floor = records.floorOf(record);
      let water = d.f32(-1);
      for (let j = d.u32(0); j < countOf(here.shelves); j++) {
        const shelf = held.$.spaces[firstOf(here.shelves) + j];
        if (floor !== shelf.floor) continue;
        water = shelf.water;
        break;
      }
      const matched = water >= 0;
      if (records.windowCopy(record) !== matched || (matched && std.abs(water - records.valueOf(record, 1)) > LAYS_AT)) return true;
    }
    return false;
  };

  /** Of `differ`'s marks: water off its rest by more than a film, water at all, water running fast, and water strayed from its slot's. */
  const MARK = { stirred: 1, wet: 2, rushing: 4, changed: 8 };
  /**
   * Marks each tile of the window whose water is not at rest, each that holds water, each whose
   * water runs fast and each whose water strayed from what its slot holds, a workgroup to a tile.
   */
  const differ = root.createComputePipeline({
    compute: tileKernel(({ wid, lid }) => {
      'use gpu';
      const tile = d.vec2i(d.i32(wid.x % TILES), d.i32(std.intdiv(wid.x, TILES))) * SIDE;
      if (unbacked(tile)) return;
      const column = cornerOf() + tile + laneAt(lid);
      if (lid === 0) leased.$ = leaseAt(tileOf(column)).x;
      const slot = std.workgroupUniformLoad(leased.$);
      const here = held.$.columns[slotOf(column)];
      // A tile without a written slot, or whose ground's or spaces' water strayed from what its slot holds, is to be written
      if (slot < 0 || pool.$.written[slot] === 0) std.atomicOr(marking.$, MARK.changed);
      else if (std.abs(here.water - pool.$.depths[d.u32(slot) * COLUMNS + lid]) > LAYS_AT || spacesStray(here, records.blockOf(d.u32(slot)), lid)) {
        std.atomicOr(marking.$, MARK.changed);
      }
      if (std.abs(here.water - here.rest) > WET) std.atomicOr(marking.$, MARK.stirred);
      if (here.water > WET) std.atomicOr(marking.$, MARK.wet);
      if (fastestOf(here.kept) > FLUX) std.atomicOr(marking.$, MARK.rushing);
      // Water in the column's other spaces is never the generator's
      for (let k = d.u32(0); k < countOf(here.shelves); k++) {
        const space = held.$.spaces[firstOf(here.shelves) + k];
        if (space.water > WET) std.atomicOr(marking.$, d.u32(MARK.stirred | MARK.wet));
        if (fastestOf(space.kept) > FLUX) std.atomicOr(marking.$, MARK.rushing);
      }
      std.workgroupBarrier();
      if (lid !== 0) return;
      const marked = std.atomicLoad(marking.$);
      const word = wid.x >>> 5;
      const bit = d.u32(1) << (wid.x & 31);
      if ((marked & MARK.stirred) !== 0) std.atomicOr(activity.$[STIRRED + word], bit);
      if ((marked & MARK.wet) !== 0) std.atomicOr(activity.$[WATERED + word], bit);
      if ((marked & MARK.rushing) !== 0) std.atomicOr(activity.$[RUSHING + word], bit);
      if ((marked & MARK.changed) !== 0) std.atomicOr(activity.$[CHANGED + word], bit);
    }),
  });

  /** Finds which tiles about the window are wholly the generator's open water, a workgroup to a tile. */
  const seaRing = root.createComputePipeline({
    compute: tileKernel(({ wid, lid }) => {
      'use gpu';
      const tile = d.vec2i(d.i32(wid.x % AROUND), d.i32(std.intdiv(wid.x, AROUND))) - 1;
      if (std.all(std.ge(tile, d.vec2i())) && std.all(std.lt(tile, d.vec2i(TILES)))) return;
      const local = tile * SIDE + laneAt(lid);
      // Its columns, then its ring of `OPEN` points: a lake, narrower than open water, holds only its own
      for (let n = 0; n < 2; n++) {
        if (n === 1 && lid >= OPEN.samples) break;
        const ring = n === 1;
        const place = std.select(cornerOf() + local, openCellOf(tileOf(cornerOf()) + tile, lid), ring);
        // Whether it is the sea reads the shaped land alone, as `columnAt` would tell it
        const made = shapeAt(place, std.select(d.i32(1), d.i32(OPEN.spacing), ring));
        if (!seaColumn(made.x, made.y)) std.atomicOr(marking.$, 1);
      }
      std.workgroupBarrier();
      if (lid === 0) ringSea.$[wid.x] = std.select(d.u32(1), d.u32(0), std.atomicLoad(marking.$) !== 0);
    }),
  });

  return { hand, admit, want, remap, store, differ, seaRing, storing, handing, handGenerations };
}
export type Residency = ReturnType<typeof create>;
