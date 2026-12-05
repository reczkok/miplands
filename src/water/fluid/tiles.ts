import { readback, type Frame } from '@typegpu/kit';
import { d } from 'typegpu';
import { placeOf, SIDE, SIDE_OFFSETS, tileKey } from '../../world/bricks.ts';
import { MARGIN } from '../../terrain/terrain.ts';
import { create as createLake, find as findLake, type Lake } from '../lakes.ts';
import { AWAKE, WINDOW_TILES } from '../pools.ts';
import {
  ACTIVITY, AROUND, Awake, CHANGED, DIFFERS, EDITED, FACE, FACE_SHIFT, faceKind, FLOWING, HAND, LAYS_AT, LEVELLED, LEVELLED_TOP, LISTING,
  MILLIONTHS, Ring, RING_WAKES, RUSHING, SHUT, SPACED, STIRRED, tileFace, Tiles, TILES, WATERED, WET,
} from './schema.ts';
import type { Pace } from './pace.ts';
import { spanOf, sourcedTiles, type Running } from './pours.ts';
import type { Residency } from './residency.ts';
import type { State } from './state.ts';

/** How far apart a tile's wet surfaces may stand for its water to settle at one level. */
const FLAT = 0.05;
/** Quiet packets in a row that put an awake tile to sleep, packets between laying a moving window tile, and the seconds between packets. */
const SLEEPS = 10;
const WINDOW_LAYS = 10;
const PACKET = 0.1;

type Packet = { generations: ReturnType<State['terrain']['water']['leases']['packetGenerations']>; moves: number; frame: number };

/** What a frame's record dispatches, as `update` found it. */
export interface Plan {
  moved: boolean;
  admitting: boolean;
  relisting: boolean;
  /** Tiles handed off, awake tiles stepping, and tiles written to their slots. */
  handingOff: number;
  high: number;
  writing: number;
  priming: boolean;
  packing: boolean;
}

/**
 * The tiles' residency on the CPU: which tiles the window holds and writes to their slots, which
 * past it wake and sleep, the lakes whose reservoirs own tiles, and the tables the GPU's tiles read.
 */
/**
 * `awakens` tells whether tiles past the window may wake: until it does, as while the awake
 * entries are all taken, a wake waits with its faces closed, and the waiting tiles wake once it does.
 */
export function create(state: State, residency: Residency, pace: Pace, awakens: () => boolean) {
  const { root, terrain, tiled, far, ringed, activities, shelfDraws } = state;
  const { storing, handing, handGenerations } = residency;
  const { leases, live, pageLedger } = terrain.water;

  /** The activity as a packet copied it out, then the lake's bank, for the CPU to read back. */
  const packets = root.createBuffer(d.arrayOf(d.u32, ACTIVITY + 2));
  const BANK_AT = d.memoryLayoutOf(terrain.pools.dataType, (pools) => pools.banked).offset;
  const activityReader = readback.create(root, packets, { bytes: true, decode: (bytes) => new Uint32Array(bytes.slice(0)) });

  /** The window's least tile when it last took its columns. */
  let corner: [number, number] | undefined;
  const windowCorner: [number, number] = [0, 0];
  const tileBytes = tiled.buffer.arrayBuffer;
  const tileWords = <T extends Int32ArrayConstructor | Uint32ArrayConstructor>(Kind: T, pick: (tiles: d.Infer<typeof Tiles>) => unknown, length: number) =>
    new Kind(tileBytes, d.memoryLayoutOf(Tiles, pick).offset, length) as InstanceType<T>;
  const tileBefore = tileWords(Int32Array, (tiles) => tiles.before, 2);
  const tileAfter = tileWords(Int32Array, (tiles) => tiles.after, 2);
  const tileVersions = tileWords(Uint32Array, (tiles) => tiles.versions, WINDOW_TILES);
  const tileReproject = tileWords(Uint32Array, (tiles) => tiles.reproject, 2);
  const tileSlots = tileWords(Uint32Array, (tiles) => tiles.slots, 2 * TILES * TILES);
  const tileAwake = tileWords(Uint32Array, (tiles) => tiles.awake, TILES * TILES);
  const tileLeaving = tileWords(Uint32Array, (tiles) => tiles.leaving, TILES * TILES);
  const stats = { claimed: 0, refused: 0, woken: 0, slept: 0, released: 0, settled: 0, awake: 0, stepping: 0, joined: 0, windowCapFrames: 0 };

  /** The lake whose reservoir owns tiles past the fine water, and whether its bank is cleared at the next record. */
  let lake: Lake | undefined;
  let clearing = false;
  /**
   * The lakes found so far, by each of their tiles, the newest of each; whether a find is under
   * way; the tiles whose edits found no lake near, or the sea; and how the last find went.
   */
  const lakes = new Map<number, Lake>();
  let finding = false;
  let findsLakes = true;
  const unlaked = new Set<number>();
  let found = { ms: 0, tiles: 0 };

  /** The tiles to write into their slots this frame, by key, and the list the GPU takes. */
  const writes = new Set<number>();
  const stored = Array.from({ length: WINDOW_TILES }, () => d.vec4i());
  const handedTiles = Array.from({ length: WINDOW_TILES }, () => d.vec4i());
  const handedGenerations = Array.from({ length: WINDOW_TILES / 4 }, () => d.vec4u());
  const footprint = new Set<number>();
  const preceding = new Set<number>();
  /** The window's tiles whose water ran fast at the last packet and at the one before, and those kept stirring. */
  let moving = new Set<number>();
  let rushed = new Set<number>();
  const stirring = new Set<number>();
  let windowPackets = 0;
  let windowCap = false;
  let capacityDirty = true;
  let previousFree = -1;
  let previousRecords = -1;
  let previousLayout = -1;
  const delayedSlices = new Set<number>();
  let previousFloor = Number.NaN;
  let raised = -1;

  let attemptId = 0;
  let bedReports: Uint32Array | undefined;
  const farTiles = Array.from({ length: AWAKE }, () => ({
    tile: d.vec2i(), slot: SHUT, fresh: 0, sides: d.vec4u(FACE.sealed << FACE_SHIFT), slots: d.vec4u(SHUT), edited: 0, generation: 0,
  }));
  /** The awake tiles' and the ring's words, and those the GPU holds, so that only what changed is sent. */
  const farWords = new Uint32Array(far.buffer.arrayBuffer);
  const ringWords = new Uint32Array(ringed.buffer.arrayBuffer);
  const farSent = farWords.slice();
  const ringSent = ringWords.slice();
  const wordOf = (pick: (awake: d.Infer<typeof Awake>) => unknown) => d.memoryLayoutOf(Awake, pick).offset / 4;
  const AT = {
    tile: wordOf((a) => a.tile), slot: wordOf((a) => a.slot), fresh: wordOf((a) => a.fresh), sides: wordOf((a) => a.sides),
    slots: wordOf((a) => a.slots), edited: wordOf((a) => a.edited), generation: wordOf((a) => a.generation),
  };
  const AWAKE_WORDS = d.sizeOf(Awake) / 4;
  const ringWord = (pick: (ring: d.Infer<typeof Ring>) => unknown) => d.memoryLayoutOf(Ring, pick).offset / 4;
  const RING_SLOTTED = ringWord((ring) => ring.slotted);
  const RING_CAPPED = ringWord((ring) => ring.capped);
  const RING_EDITED = ringWord((ring) => ring.edited);
  const CODE_WORDS = RING_EDITED / (AROUND * AROUND);
  /** Sends the words of `buffer` that differ from those the GPU holds, from the first to the last. */
  const sendChanged = (buffer: { write(data: ArrayBuffer, options: { startOffset: number; endOffset: number }): void }, words: Uint32Array, sent: Uint32Array) => {
    let first = 0;
    while (first < words.length && words[first] === sent[first]) first++;
    if (first === words.length) return false;
    let last = words.length - 1;
    while (words[last] === sent[last]) last--;
    sent.set(words.subarray(first, last + 1), first);
    buffer.write(words.buffer as ArrayBuffer, { startOffset: first * 4, endOffset: (last + 1) * 4 });
    return true;
  };
  const past = { code: FACE.sealed << FACE_SHIFT, slot: SHUT, generation: 0 };
  /** Whether the awake tiles changed since the GPU last took them, the indices it steps and the window's moves. */
  let farChanged = false;
  let basinLayout = 0;
  /** The record a tile last settled in, whose slot its neighbours read until the next refreshes them. */
  let recorded = 0;
  let settledAt = -1;
  let high = 0;
  let moves = 0;
  /**
   * The packet the steps add to, and the one copied out and not yet read: the generations and
   * window moves as it began.
   */
  let filling: Packet = { generations: leases.packetGenerations(), moves, frame: 0 };
  let copied: Packet | undefined;
  let packetAt = 0;

  const queue = new Set<number>();
  let serving = false;

  const inWindow = (bx: number, bz: number) => !!corner && bx >= corner[0] && bz >= corner[1] && bx < corner[0] + TILES && bz < corner[1] + TILES;
  const askBed = (bx: number, bz: number, index: number) => {
    const row = leases.byIndex(index)!;
    leases.transition(row.key, { kind: 'bed', attempt: ++attemptId });
    terrain.bed(bx, bz, index, row.bedKey, row.attempt);
  };
  /** Wakes the waiting tiles into the free entries, nearest the eye first. */
  const serve = () => {
    if (!corner || !queue.size || !awakens()) return;
    const [cx, cz] = [corner[0] + TILES / 2, corner[1] + TILES / 2];
    while (leases.freeIndex() >= 0) {
      let [nearest, near] = [-1, Infinity];
      for (const key of queue) {
        if (!leases.at(key) && leases.free <= WINDOW_TILES) continue;
        const [bx, bz] = placeOf(key);
        const away = Math.hypot(bx + 0.5 - cx, bz + 0.5 - cz);
        if (away < near) [nearest, near] = [key, away];
      }
      if (near === Infinity) return;
      queue.delete(nearest);
      serving = true;
      wake(...placeOf(nearest));
      serving = false;
    }
  };
  /**
   * Wakes the tile at `bx, bz` past the window, its bed and water laid at the next upload, and
   * returns its awake index; an awake tile asked again stays awake a second longer.
   */
  const wake = (bx: number, bz: number) => {
    const key = tileKey(bx, bz);
    if (inWindow(bx, bz)) return -1;
    const had = leases.awakeAt(key);
    if (had) {
      had.quiet = 0;
      return had.index;
    }
    if (!awakens()) {
      queue.add(key);
      return -1;
    }
    if (!leases.at(key) && leases.free <= WINDOW_TILES) {
      if (!queue.has(key)) stats.refused++;
      queue.add(key);
      return -1;
    }
    // Past the budget a wake waits, its faces closed, until an entry sleeps; while any waits, a
    // free entry goes to the waiting tile nearest the eye
    const index = leases.freeIndex();
    if (index < 0 || (queue.size > 0 && !serving)) {
      queue.add(key);
      return -1;
    }
    queue.delete(key);
    if (!leases.transition(key, { kind: 'request', index })) {
      stats.refused++;
      return -1;
    }
    askBed(bx, bz, index);
    farChanged = true;
    stats.woken++;
    return index;
  };
  const sleep = (index: number, window = false) => {
    const row = leases.byIndex(index)!;
    const [bx, bz] = placeOf(row.key);
    terrain.unbed(bx, bz, index);
    leases.transition(row.key, { kind: window ? 'window' : 'sleep' });
    farChanged = true;
  };
  /**
   * Gives the tile at `bx, bz` in the window a slot of its own water, written at this frame's store
   * when it is new to the tile, not yet filled, or `write` asks: a kept slot whose water stands as
   * written is left alone, so still water lays no levels.
   */
  const claimFor = (bx: number, bz: number, write = true) => {
    if (!inWindow(bx, bz)) return;
    const key = tileKey(bx, bz);
    const had = terrain.claimedOf(bx, bz);
    if (!live.has(key)) return;
    if (terrain.claim(bx, bz) < 0) {
      stats.refused++;
      return;
    }
    if (had < 0) {
      stats.claimed++;
      capacityDirty = true;
    }
    if (leases.at(key)?.state !== 'window') leases.transition(key, { kind: 'window' });
    if (write || had < 0 || !leases.at(key)?.filled) writes.add(key);
  };
  /** What lies past a tile's side, as `Awake.sides` gives it, and the slot of its water where it is not awake and has one. */
  const readPast = (bx: number, bz: number) => {
    past.slot = SHUT;
    past.generation = 0;
    if (inWindow(bx, bz)) {
      past.code = (live.has(tileKey(bx, bz)) ? FACE.window : FACE.sealed) << FACE_SHIFT;
      return;
    }
    const row = leases.awakeAt(tileKey(bx, bz));
    if (row) {
      past.code = row.encoded ? tileFace(row.index) : FACE.held << FACE_SHIFT;
      if (row.encoded) {
        past.slot = row.slot;
        past.generation = row.bedKey;
      }
      return;
    }
    if (lake?.owns(tileKey(bx, bz))) {
      past.code = FACE.lake << FACE_SHIFT;
      return;
    }
    const slot = terrain.poolOf(bx, bz);
    // The GPU's sea masks tell which of the generator's untouched tiles are wholly sea.
    past.code = (slot >= 0 || terrain.touched(bx, bz) ? FACE.sealed : FACE.sea) << FACE_SHIFT;
    if (slot >= 0) past.slot = slot;
  };

  /** Begins a lake's reservoir, as `startLake` says. */
  const startLake = (members: ReadonlyMap<number, Iterable<number>>, levels?: (key: number) => number | undefined) => {
    const free = (key: number) => {
      const [bx, bz] = placeOf(key);
      // A tile whose record this lake never drew holds water of its own, at a level of its own
      return !inWindow(bx, bz) && terrain.claimedOf(bx, bz) < 0 && !leases.awakeAt(key) && (levels?.(key) !== undefined || !terrain.recorded(bx, bz));
    };
    lake = createLake(members, free, recorded + 1, levels);
    for (const key of members.keys()) lakes.set(key, lake);
    terrain.lake = lake;
    clearing = true;
    farChanged = true;
    return lake;
  };
  /**
   * An edit at the tile `key`: a lake whose tiles lie about it takes the reservoir again, at the
   * levels it drew its tiles at; else, unless the tile found none before, the lake of water at the
   * sea's surface nearest it is found, over the frames its survey takes, and begins one.
   */
  const lakeAt = (key: number) => {
    if (finding || !findsLakes || unlaked.has(key)) return;
    const [bx, bz] = placeOf(key);
    // A lake known already goes on, never begun again: the records its tiles keep are its water
    const resume = (known: Lake) => {
      if (known !== lake) startLake(known.members, (tile) => (known.owns(tile) ? known.levelOf(tile) : undefined));
    };
    for (let n = 0; n < 9; n++) {
      const near = lakes.get(tileKey(bx + (n % 3) - 1, bz + Math.floor(n / 3) - 1));
      if (!near) continue;
      resume(near);
      return;
    }
    finding = true;
    const began = performance.now();
    findLake(terrain.survey, bx * SIDE + SIDE / 2, bz * SIDE + SIDE / 2).then(
      (result) => {
        finding = false;
        found = { ms: performance.now() - began, tiles: result && 'members' in result ? result.members.size : 0 };
        if (result && 'members' in result) {
          const known = [...result.members.keys()].map((tile) => lakes.get(tile)).find((near) => near !== undefined);
          if (known) resume(known);
          else startLake(result.members);
          return;
        }
        unlaked.add(key);
        if (result) for (const tile of result.sea) unlaked.add(tile);
      },
      () => {
        finding = false;
      },
    );
  };

  /**
   * Whether an awake tile's water stood at one level through the packet: its wet surfaces within
   * `FLAT` of each other, no dry column's bed under them and no water in a space over a ground.
   */
  const levelOf = (act: Uint32Array, index: number, marks: number) => {
    if (marks & SPACED) return false;
    const [highest, lowest, dry] = [act[LEVELLED + index * 3]!, act[LEVELLED + index * 3 + 1]!, act[LEVELLED + index * 3 + 2]!];
    if (highest === 0) return true;
    const low = LEVELLED_TOP - lowest / 1024;
    return highest / 1024 - low <= FLAT && (dry === 0 || LEVELLED_TOP - dry / 1024 >= low - WET);
  };
  /**
   * Takes a packet: lays the tiles that moved far enough, wakes what a head asks for, and puts to
   * sleep the tiles quiet for `SLEEPS` packets in a row. An entry that changed since the packet
   * began, and the ring when the window moved, are dropped: a head stands until it is answered,
   * so the next packet asks again.
   */
  const keepAwake = (act: Uint32Array, packet: Packet, sources: readonly Running[]) => {
    farChanged = true;
    // The tiles each pour of water reaches, once a packet rather than once an awake tile
    const spans = sources.filter((pour) => pour.water !== 0).map(spanOf);
    const sourced = (bx: number, bz: number) => spans.some(([x0, z0, x1, z1]) => bx >= x0 && bx <= x1 && bz >= z0 && bz <= z1);
    for (let index = 0; index < high; index++) {
      const row = leases.byIndex(index);
      if (row?.state !== 'active' || row.generation !== packet.generations[index]) continue;
      const [bx, bz] = placeOf(row.key);
      if (inWindow(bx, bz)) continue;
      const moved = act[index * 2]! / MILLIONTHS;
      const marks = act[index * 2 + 1]!;
      // A head at a tile waiting for an entry keeps nothing awake: the tile asked, and the entry
      // it waits for is freed by a sleep
      let heads = marks & 15;
      SIDE_OFFSETS.forEach(([dx, dz], side) => {
        if (queue.has(tileKey(bx + dx, bz + dz))) heads &= ~(1 << side);
      });
      const loud = (marks & FLOWING) !== 0 || heads !== 0 || row.attempt !== 0 || sourced(bx, bz);
      if (row.sinceLaid + moved >= LAYS_AT) {
        terrain.watered(bx, bz);
        row.sinceLaid = 0;
      } else row.sinceLaid += moved;
      SIDE_OFFSETS.forEach(([dx, dz], side) => {
        if (marks & (1 << side)) wake(bx + dx, bz + dz);
      });
      row.quiet = loud ? 0 : row.quiet + 1;
      // A lake's tile settled at one level joins its reservoir, or waits for a free settle
      if (row.quiet >= SLEEPS && lake?.member(row.key) && !terrain.touched(bx, bz) && levelOf(act, index, marks)) {
        if (terrain.settle(bx, bz, index, true)) {
          sleep(index);
          stats.slept++;
          stats.joined++;
          lake.joining(row.key);
          settledAt = recorded;
        } else row.quiet = SLEEPS - 1;
        continue;
      }
      if (row.quiet >= SLEEPS) {
        sleep(index);
        stats.slept++;
        // Back at rest, its slot goes back to the free list; settled at one level, the level
        // stands in for the generator's and the slot goes back too
        if ((marks & DIFFERS) === 0 && terrain.release(bx, bz)) stats.released++;
        else if (levelOf(act, index, marks) && terrain.settle(bx, bz, index)) {
          stats.settled++;
          settledAt = recorded;
        } else terrain.watered(bx, bz);
      }
    }
    if (!corner || packet.moves !== moves) return;
    const ran = rushed;
    rushed = moving;
    moving = ran;
    moving.clear();
    stirring.clear();
    // The window's tiles off their rest take slots, and those beside them that hold water; a
    // tile with a slot at rest, with none beside it off its rest, for `SLEEPS` packets gives it back
    const windowed = (from: number, n: number) => (act[from + (n >>> 5)]! >>> (n & 31)) & 1;
    // The window draws its own water, so moving window tiles only lay over the far maps every
    // `WINDOW_LAYS` packets, and once more as they stop running or fall calm
    const flushWindow = ++windowPackets >= WINDOW_LAYS;
    if (flushWindow) windowPackets = 0;
    const strays = (key: number, n: number) => (flushWindow && windowed(CHANGED, n) !== 0) || (rushed.has(key) && windowed(RUSHING, n) === 0);
    for (let n = 0; n < TILES * TILES; n++) {
      const [tx, tz] = [corner[0] + (n % TILES), corner[1] + Math.floor(n / TILES)];
      const key = tileKey(tx, tz);
      if (windowed(RUSHING, n)) moving.add(key);
      if (!windowed(STIRRED, n)) continue;
      stirring.add(key);
      claimFor(tx, tz, strays(key, n));
      for (const [dx, dz] of SIDE_OFFSETS) {
        const [mx, mz] = [(n % TILES) + dx, Math.floor(n / TILES) + dz];
        if (mx < 0 || mz < 0 || mx >= TILES || mz >= TILES) continue;
        const m = mz * TILES + mx;
        const beside = tileKey(tx + dx, tz + dz);
        stirring.add(beside);
        if (windowed(WATERED, m)) claimFor(tx + dx, tz + dz, strays(beside, m));
      }
    }
    for (let n = 0; n < TILES * TILES; n++) {
      const [tx, tz] = [corner[0] + (n % TILES), corner[1] + Math.floor(n / TILES)];
      const key = tileKey(tx, tz);
      const row = leases.at(key);
      if (!row) continue;
      if (stirring.has(key)) row.calm = 0;
      else {
        if (row.calm++ === 0) writes.add(key);
        if (row.calm >= SLEEPS && terrain.release(tx, tz)) {
          capacityDirty = true;
          stats.released++;
        }
      }
    }
    for (let n = 0; n < AROUND * AROUND; n++) {
      if (windowed(RING_WAKES, n)) wake(corner[0] + (n % AROUND) - 1, corner[1] + Math.floor(n / AROUND) - 1);
    }
  };

  /** Lays the awake tiles and the ring about the window into their words, sending those that changed. */
  const upload = (nowX: number, nowZ: number) => {
    terrain.water.uploadLeases();
    high = 0;
    let stepping = 0;
    for (let index = 0; index < AWAKE; index++) {
      const tile = farTiles[index]!;
      const row = leases.byIndex(index);
      if (!row?.encoded) {
        tile.slot = SHUT;
        continue;
      }
      const [bx, bz] = placeOf(row.key);
      if (inWindow(bx, bz)) {
        tile.slot = SHUT;
        continue;
      }
      high = index + 1;
      if (row.state === 'active') stepping++;
      tile.tile.x = bx;
      tile.tile.y = bz;
      tile.slot = row.slot;
      tile.generation = row.bedKey;
    }
    for (let index = 0; index < high; index++) {
      const tile = farTiles[index]!;
      if (tile.slot === SHUT) continue;
      const { x: bx, y: bz } = tile.tile;
      tile.edited = terrain.touched(bx, bz) ? EDITED : 0;
      SIDE_OFFSETS.forEach(([dx, dz], side) => {
        readPast(bx + dx, bz + dz);
        tile.sides[side] = past.code;
        tile.slots[side] = past.slot;
        if (terrain.touched(bx + dx, bz + dz)) tile.edited |= 1 << side;
      });
    }
    farTiles.forEach((tile, index) => {
      const at = index * AWAKE_WORDS;
      farWords[at + AT.tile] = tile.tile.x;
      farWords[at + AT.tile + 1] = tile.tile.y;
      farWords[at + AT.slot] = tile.slot;
      farWords[at + AT.fresh] = tile.fresh;
      farWords.set(tile.sides, at + AT.sides);
      farWords.set(tile.slots, at + AT.slots);
      farWords[at + AT.edited] = tile.edited;
      farWords[at + AT.generation] = tile.generation;
    });
    if (sendChanged(far.buffer, farWords, farSent)) basinLayout++;
    for (let n = 0; n < AROUND * AROUND; n++) {
      const bx = nowX + (n % AROUND) - 1;
      const bz = nowZ + Math.floor(n / AROUND) - 1;
      readPast(bx, bz);
      ringWords[n * CODE_WORDS] = faceKind(past.code) === FACE.window ? FACE.sealed << FACE_SHIFT : past.code;
      ringWords[n * CODE_WORDS + 1] = past.slot;
      ringWords[n * CODE_WORDS + 2] = terrain.touched(bx, bz) ? 1 : 0;
      ringWords[n * CODE_WORDS + 3] = past.generation;
    }
    ringWords[RING_EDITED] = ringWords[RING_EDITED + 1] = 0;
    for (let n = 0; n < TILES * TILES; n++) {
      if (terrain.touched(nowX + (n % TILES), nowZ + Math.floor(n / TILES))) ringWords[RING_EDITED + (n >>> 5)]! |= 1 << (n & 31);
    }
    if (sendChanged(ringed.buffer, ringWords, ringSent)) basinLayout++;
    stats.awake = leases.awake;
    stats.stepping = stepping;
    farChanged = false;
  };

  /** Adopts the beds the terrain laid and reported, asking again for those refused. */
  const takeBeds = () => {
    for (const [index, key, generation, attempt] of terrain.bedded) {
      const row = leases.byIndex(index);
      if (!row || row.key !== key || row.bedKey !== generation || row.attempt !== attempt) continue;
      leases.transition(key, { kind: 'encoded', attempt });
      farTiles[index]!.fresh = row.state === 'active' || row.handed ? 0 : 1;
      farChanged = true;
    }
    bedReports = terrain.water.takeBeds() ?? bedReports;
    if (!bedReports) return;
    for (let index = 0; index < high; index++) {
      const row = leases.byIndex(index);
      if (!row?.encoded || !row.attempt) continue;
      const report = bedReports[index * 2 + 1]!;
      if (report >>> 1 !== row.attempt) continue;
      const [bx, bz] = placeOf(row.key);
      if ((report & 1) !== 0 && bedReports[index * 2] === row.bedKey) {
        const fresh = row.state === 'requested';
        leases.transition(row.key, { kind: 'done', attempt: row.attempt });
        basinLayout++;
        if (fresh) terrain.watered(bx, bz);
      } else {
        stats.refused++;
        askBed(bx, bz, index);
      }
      farChanged = true;
    }
  };

  /**
   * Lays the tables of the window's tiles as it stood and as it stands: each tile's slot, those
   * leaving handed off to their slots and woken, those coming in taking an awake tile's water.
   */
  const relayTiles = (fromX: number, fromZ: number, nowX: number, nowZ: number, was: boolean, reslice: boolean) => {
    let handingOff = 0;
    let reprojecting = false;
    tileBefore[0] = fromX;
    tileBefore[1] = fromZ;
    tileAfter[0] = nowX;
    tileAfter[1] = nowZ;
    tileReproject.fill(0);
    tileSlots.fill(SHUT, 0, WINDOW_TILES);
    tileAwake.fill(SHUT);
    tileLeaving.fill(SHUT);
    for (let n = 0; n < WINDOW_TILES; n++) {
      const lx = fromX + (n % TILES);
      const lz = fromZ + Math.floor(n / TILES);
      const leaves = lx < nowX || lz < nowZ || lx >= nowX + TILES || lz >= nowZ + TILES;
      const oldKey = tileKey(lx, lz);
      const losing = !live.has(oldKey);
      if (losing) delayedSlices.delete(oldKey);
      else if (reslice && terrain.water.sliceVersion(oldKey) !== 0) delayedSlices.add(oldKey);
      const reproject = delayedSlices.has(oldKey);
      if (reproject) {
        reprojecting = true;
        if (terrain.water.publishedLayout(oldKey)) delayedSlices.delete(oldKey);
      }
      if (!was || !preceding.has(oldKey) || (!losing && !reproject)) continue;
      let old = leases.at(oldKey);
      if (!old) {
        if (terrain.claim(lx, lz) < 0) throw new Error('A departing window tile has no reserved slot');
        stats.claimed++;
        old = leases.at(oldKey)!;
      }
      tileSlots[n] = old.slot;
      if (losing) leases.transition(oldKey, { kind: 'hand' });
      if (reproject) {
        const into = (lz - nowZ) * TILES + lx - nowX;
        tileReproject[into >>> 5]! |= 1 << (into & 31);
      }
      if (leaves && moving.delete(oldKey)) {
        terrain.watered(lx, lz);
        const index = wake(lx, lz);
        if (index >= 0) {
          leases.byIndex(index)!.handed = true;
          tileLeaving[n] = index;
        }
      }
      const generation = leases.at(oldKey)!.generation;
      const job = handedTiles[handingOff]!;
      job.x = lx;
      job.y = lz;
      job.z = old.slot;
      job.w = losing ? HAND.confirms | (leases.awakeAt(oldKey) ? 0 : HAND.discards) : 0;
      if (losing) terrain.water.departed(oldKey, old.slot, generation);
      handedGenerations[handingOff >>> 2]![handingOff & 3] = generation;
      handingOff++;
    }
    for (let n = 0; n < WINDOW_TILES; n++) {
      const bx = nowX + (n % TILES);
      const bz = nowZ + Math.floor(n / TILES);
      const key = tileKey(bx, bz);
      tileVersions[n] = terrain.water.sliceVersion(key);
      if (live.has(key) && !preceding.has(key)) {
        // A lake's tile coming in takes its water from the reservoir
        lakes.get(key)?.leave(key);
        const woke = leases.awakeAt(key);
        if (woke) {
          if (woke.state === 'active') tileAwake[n] = woke.index;
          sleep(woke.index, true);
          if (!woke.filled && !woke.encoded) terrain.release(bx, bz);
        } else if (leases.at(key)?.state === 'sleeping') leases.transition(key, { kind: 'window' });
      }
      const slot = terrain.claimedOf(bx, bz);
      tileSlots[WINDOW_TILES + n] = slot >= 0 ? slot : SHUT;
    }
    tiled.buffer.write(tileBytes);
    return { handingOff, reprojecting };
  };

  return {
    inWindow,
    wake,
    claimFor,
    lakeAt,
    startLake,
    get findsLakes() {
      return findsLakes;
    },
    set findsLakes(finds: boolean) {
      findsLakes = finds;
    },
    get found() {
      return found;
    },
    get lake() {
      return lake;
    },
    get basinLayout() {
      return basinLayout;
    },
    get awakeCount() {
      return high;
    },
    get pooled() {
      return { ...stats, waiting: queue.size, windowCap };
    },
    /** The awake tiles stepping, using captured GPU bed status when supplied. */
    awakeSlots: (status?: readonly d.v2u[]) =>
      farTiles.flatMap((tile, index) => {
        const row = leases.byIndex(index);
        if (tile.slot === SHUT || !row) return [];
        const published = status ? status[index]?.x === row.bedKey : row.state === 'active';
        return published ? [[tile.tile.x, tile.tile.y, tile.slot, index] as const] : [];
      }),

    /**
     * Takes the frame's changes to the tiles before its steps: beds laid, tiles leaving and coming
     * in as the window moves, edits, the last packet's activity, and the tables the GPU reads.
     * `due` steps run this frame over `sources`, the pours running.
     */
    update(frame: Frame, due: number, sources: readonly Running[]): Plan {
      recorded++;
      if (lake) {
        lake.frame = recorded;
        lake.seconds = pace.seconds;
      }
      const raw = root.unwrap(frame.encoder);
      // A lake begun since the last record banks from 0
      if (clearing) {
        raw.clearBuffer(root.unwrap(terrain.pools), BANK_AT, 8);
        clearing = false;
      }
      // A tile a pour reaches stays awake past the window, which may have left it since it began
      if (due > 0) for (const pour of sources) sourcedTiles(pour, wake);
      takeBeds();
      // As the window moves, the tiles leaving give their water and flows to their slots and wake,
      // and those coming in take theirs, and an awake tile's flows; bed work for a tile the window
      // takes is cancelled with its entry
      const origin = terrain.origins[0]!;
      const nowX = (origin.x + MARGIN) / SIDE;
      const nowZ = (origin.y + MARGIN) / SIDE;
      const moved = !corner || corner[0] !== nowX || corner[1] !== nowZ;
      const reslice = terrain.floor !== previousFloor && Number.isFinite(previousFloor);
      previousFloor = terrain.floor;
      terrain.water.receiveDepartures((key, wet) => {
        const [bx, bz] = placeOf(key);
        // Its water at rest stands at the still the window read, a record's where it has one; a
        // lake's tile left at rest goes back to its reservoir
        if (wet === 0 && terrain.release(bx, bz, true)) {
          stats.released++;
          if (lake?.member(key) && !terrain.touched(bx, bz)) lake.rejoin(key);
        } else terrain.watered(bx, bz);
        capacityDirty = true;
        farChanged = true;
      });
      const was = corner !== undefined;
      const fromX = corner?.[0] ?? nowX;
      const fromZ = corner?.[1] ?? nowZ;
      if (moved) {
        windowCorner[0] = nowX;
        windowCorner[1] = nowZ;
        corner = windowCorner;
        footprint.clear();
        for (let n = 0; n < WINDOW_TILES; n++) {
          const key = tileKey(nowX + (n % TILES), nowZ + Math.floor(n / TILES));
          footprint.add(key);
          queue.delete(key);
        }
        moves++;
      }
      let handingOff = 0;
      let admitting = moved || reslice;
      let layoutsChanged = false;
      const layout = terrain.water.layoutEpoch;
      if (capacityDirty || admitting || terrain.edited.length || leases.free !== previousFree || pageLedger.epoch !== previousRecords || layout !== previousLayout) {
        preceding.clear();
        for (const key of live) preceding.add(key);
        admitting = terrain.water.coverWindow(footprint) || admitting;
        layoutsChanged = layout !== previousLayout || terrain.edited.length > 0;
        ringWords[RING_SLOTTED] = ringWords[RING_SLOTTED + 1] = 0;
        for (let n = 0; n < WINDOW_TILES; n++) {
          const key = tileKey(nowX + (n % TILES), nowZ + Math.floor(n / TILES));
          if (live.has(key)) ringWords[RING_SLOTTED + (n >>> 5)]! |= 1 << (n & 31);
        }
        windowCap = live.size < WINDOW_TILES;
        ringWords[RING_CAPPED] = Number(windowCap);
        previousFree = leases.free;
        previousRecords = pageLedger.epoch;
        previousLayout = layout;
        capacityDirty = false;
        farChanged = true;
      }
      if (admitting || layoutsChanged) {
        const relaid = relayTiles(fromX, fromZ, nowX, nowZ, was, reslice);
        handingOff = relaid.handingOff;
        admitting ||= relaid.reprojecting;
      }
      // An edit wakes its tiles past the window and the eight about each, or lays an awake one's bed
      // and rims again
      if (terrain.edited.length) farChanged = true;
      // A settled tile's slot goes back as the terrain records the frame after; its neighbours read its record from then
      if (settledAt >= 0 && recorded > settledAt) {
        farChanged = true;
        settledAt = -1;
      }
      for (const key of terrain.edited) {
        const [bx, bz] = placeOf(key);
        // An edited tile of the window with a slot writes its water there again
        if (live.has(key) && terrain.claimedOf(bx, bz) >= 0) writes.add(key);
        for (let n = 0; n < 9; n++) {
          const [tx, tz] = [bx + (n % 3) - 1, bz + Math.floor(n / 3) - 1];
          const row = leases.awakeAt(tileKey(tx, tz));
          if (row?.state === 'active' || (row?.encoded && row.key === key)) {
            askBed(tx, tz, row.index);
            row.quiet = 0;
          }
          wake(tx, tz);
        }
        lakeAt(key);
      }
      const act = activityReader.take();
      if (act && copied) {
        lake?.banked(act[ACTIVITY]!, act[ACTIVITY + 1]!, copied.frame);
        keepAwake(act, copied, sources);
        copied = undefined;
      }
      serve();
      if (windowCap) stats.windowCapFrames++;
      if (farChanged || moved) upload(nowX, nowZ);

      // Tiles whose water moved, and those given a slot, write all of it there for the levels to lay
      let writing = 0;
      for (const key of writes) {
        const [tx, tz] = placeOf(key);
        const slot = terrain.claimedOf(tx, tz);
        if (slot < 0 || !live.has(key)) continue;
        const tile = stored[writing++]!;
        tile.x = tx;
        tile.y = tz;
        tile.z = slot;
        terrain.watered(tx, tz);
      }
      writes.clear();
      if (writing > 0) storing.write(stored);
      const priming = farTiles.some((tile) => tile.slot !== SHUT && tile.fresh !== 0);
      // A primed tile is fresh no more, sent with the next upload
      if (priming) for (const tile of farTiles) if (tile.slot !== SHUT) tile.fresh = 0;
      const packing = !copied && frame.time - packetAt >= PACKET;
      // The volume filled again or was edited: the spaces are listed anew into the other half
      const relisting = terrain.raised !== raised || admitting || layoutsChanged;
      raised = terrain.raised;
      if (relisting) raw.clearBuffer(root.unwrap(shelfDraws), LISTING.offset, LISTING.size);
      if (handingOff) {
        handing.write(handedTiles);
        handGenerations.write(handedGenerations);
      }
      return { moved, admitting, relisting, handingOff, high, writing, priming, packing };
    },

    /** After the frame's steps: a packet copies the activity out and clears it, with the next read waiting for the last. */
    finish(frame: Frame, plan: Plan) {
      if (plan.packing) {
        const raw = root.unwrap(frame.encoder);
        raw.copyBufferToBuffer(root.unwrap(activities), 0, root.unwrap(packets), 0, ACTIVITY * 4);
        raw.copyBufferToBuffer(root.unwrap(terrain.pools), BANK_AT, root.unwrap(packets), ACTIVITY * 4, 8);
        raw.clearBuffer(root.unwrap(activities));
        copied = { ...filling, frame: recorded };
        filling = { generations: leases.packetGenerations(), moves, frame: 0 };
        packetAt = frame.time;
        activityReader.request();
      }
      activityReader.capture(frame);
    },

    destroy() {
      packets.destroy();
      activityReader.destroy();
    },
  };
}
export type Tiles = ReturnType<typeof create>;
