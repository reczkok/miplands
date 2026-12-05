import { placeOf, tileKey } from '../world/bricks.ts';
import { DRAFT, SEA } from '../world/cells.ts';

/**
 * The water the GPU banks for a lake, in units of a cell, each count wrapping as a u32: what
 * crosses the faces in 2⁻¹⁶, up to 32,768 cells a packet, and what joining tiles hold in 2⁻¹²,
 * up to 524,288 cells a packet.
 */
export const BANKED = { faces: 2 ** 16, joins: 2 ** 12 } as const;
/** The most tiles a lake's reservoir owns; water joining more is the sea's. */
export const MOST = 8192;
/** Columns across a block of the generator's that a survey reads, and the blocks it reads in a frame. */
export const SURVEYED = 64;
export const SURVEYS = 16;
/** Of a surveyed column, set where the generator fills it with water at the sea's surface; the bits under it hold its height. */
export const SEA_STILL = 0x8000;
/**
 * Reads the generator's columns over blocks, each `SURVEYED` across from its corner, at most
 * `SURVEYS` of them: each column as `SEA_STILL` says, x fastest, a block after another.
 */
export type Survey = (blocks: readonly (readonly [number, number])[]) => Promise<Uint32Array>;
const AREA = SURVEYED * SURVEYED;
/**
 * How far a lake's level moves from the level its tiles were last drawn at before they are drawn
 * again, the least move a settled lake still redraws for, and the packets in a row it stands
 * still, within `STILL`, before it does.
 */
const RELAY = 1 / 64;
const REST_RELAY = RELAY / 2;
const STILLS = 10;
const STILL = 1e-4;
/** Steps a settled level takes, as `land.settledTop` packs it. */
const STEPS = 1024;
/** How fast, in cells a second, a change of a lake's level is drawn to travel out from the water that moves. */
export const FRONT = 22;
/** The least time, in seconds, between measuring the fronts' paths again once the tiles the reservoir owns change. */
const REPATH = 0.25;
/**
 * The height `find` gives a member tile's column of another body of water than the lake's, one the
 * lake's level never fills and its water never crosses: past every count of `create`'s histogram.
 */
export const OTHER = 4095;
/** The columns of a member tile's `heights` that are `OTHER`, a bit each, x fastest, in 8 words, or undefined where none is. */
export function outsideOf(heights: Iterable<number>): Uint32Array | undefined {
  const mask = new Uint32Array(8);
  let n = 0;
  for (const h of heights) {
    if (h === OTHER) mask[n >>> 5]! |= 1 << (n & 31);
    n++;
  }
  return mask.some((word) => word !== 0) ? mask : undefined;
}
/** The generator's still surface over lowland water, as the GPU reads it. */
export const GENERATED = Math.fround(SEA - Math.fround(DRAFT));

/**
 * One lake's calm water past the fine water, held as a reservoir: the tiles it owns, which hold no
 * slot and stand at one level, the water they hold and the level it reaches over their columns. The
 * fine water trades with it across the faces of the tiles it owns, the GPU banking what crosses;
 * a tile that falls asleep at one level joins it, its water banked as its record is kept, and a
 * tile woken, edited or taken into the window leaves it with the water its record holds.
 */
export interface Lake {
  /** The level the fine water trades at. */
  readonly head: number;
  /** The level the owned tiles' records hold, for the far map to draw. */
  readonly drawn: number;
  /** The water the owned tiles hold, in cells. */
  readonly water: number;
  /**
   * The owned tiles to draw again and the level for each, or undefined while every one stands
   * where it is drawn: each at the level the head stood at as long ago as a front takes to reach
   * it along the lake's water from the tiles the reservoir does not own, where the water moves,
   * and never at an older one than it was drawn at before.
   */
  readonly wanted: ReadonlyMap<number, number> | undefined;
  /** The level to draw the tile `key` at now, as `wanted` gives it. */
  levelAt(key: number): number;
  /** The sides of the tile `key` the lake's water crosses to tiles it owns and has drawn, a bit each as `joinsOf` gives them. */
  sides(key: number): number;
  /** The tiles the reservoir owns, by key. */
  readonly owned: ReadonlySet<number>;
  /** Water crossing the faces, joining, leaving and given back by the window, in cells, since the lake began. */
  readonly ledger: { faces: number; joined: number; left: number; rejoined: number };
  /** The lake's tiles, each with its columns' generated heights, x fastest, `OTHER` where another body's water stands. */
  readonly members: ReadonlyMap<number, Iterable<number>>;
  /** Whether the tile `key` belongs to the lake. */
  member(key: number): boolean;
  /** The level the record of the tile `key` holds, as the reservoir last drew it or took it back, if it ever owned the tile. */
  levelOf(key: number): number | undefined;
  /** Whether the reservoir owns the tile `key`, or is taking it in. */
  owns(key: number): boolean;
  /** Takes the tile `key`, whose record will be kept at `drawn` with its water banked, as the reservoir's from now. */
  joining(key: number): void;
  /** Gives back a tile whose record was not kept after all. */
  cancel(key: number): void;
  /** The tile `key`'s record was dispatched, at `level`, its water banked from this frame. */
  dispatched(key: number, level: number): void;
  /** Takes in a tile with no slot whose water stands at its record's level, as the window gives it back. */
  rejoin(key: number): void;
  /** The tile `key` took its record's water into a slot, or into the window, and leaves the reservoir; one still joining keeps its slot's water. */
  leave(key: number): void;
  /** The tiles `drawn`, by key, were drawn at the level each gives. */
  redrawn(drawn: ReadonlyMap<number, number>): void;
  /**
   * Reads a packet the fluid copied out in frame `frame`: the water banked across the faces and
   * by joining tiles, as the GPU counted it since the lake began.
   */
  banked(faces: number, joins: number, frame: number): void;
  /** The last frame the fluid recorded, which it counts: the terrain records a frame before the fluid does. */
  frame: number;
  /** The fluid's time in seconds, which the fronts are timed by. */
  seconds: number;
}

const SIDES = [[1, 0], [-1, 0], [0, 1], [0, -1]] as const;

/**
 * Each of the lake's tiles' sides its water crosses, a bit each in `SIDES`' order: where a column
 * on each side of the shared edge lies under the generator's still surface.
 */
export function joinsOf(members: ReadonlyMap<number, ArrayLike<number>>): Map<number, number> {
  const wet = (heights: ArrayLike<number>, x: number, z: number) => heights[z * 16 + x]! < GENERATED;
  const joins = new Map<number, number>();
  for (const [key, here] of members) {
    const [bx, bz] = placeOf(key);
    let bits = 0;
    for (const [side, [dx, dz]] of SIDES.entries()) {
      const there = members.get(tileKey(bx + dx, bz + dz));
      if (!there) continue;
      for (let k = 0; k < 16; k++) {
        const [hx, hz, tx, tz] = dx === 1 ? [15, k, 0, k] : dx === -1 ? [0, k, 15, k] : dz === 1 ? [k, 15, k, 0] : [k, 0, k, 15];
        if (!wet(here, hx, hz) || !wet(there, tx, tz)) continue;
        bits |= 1 << side;
        break;
      }
    }
    joins.set(key, bits);
  }
  return joins;
}

/**
 * The distance in columns to each of the lake's tiles along its water from the edges of the tiles
 * `sources`, as `joinsOf` joins them: 0 for a source and the tiles beside it, then a tile's side a step.
 */
export function pathsFrom(joins: ReadonlyMap<number, number>, sources: Iterable<number>): Map<number, number> {
  const distances = new Map<number, number>();
  let queue: number[] = [];
  for (const key of sources) {
    if (!joins.has(key) || distances.has(key)) continue;
    distances.set(key, -16);
    queue.push(key);
  }
  while (queue.length) {
    const next: number[] = [];
    for (const key of queue) {
      const [bx, bz] = placeOf(key);
      const bits = joins.get(key)!;
      const far = distances.get(key)! + 16;
      for (const [side, [dx, dz]] of SIDES.entries()) {
        const near = tileKey(bx + dx, bz + dz);
        if ((bits & (1 << side)) === 0 || distances.has(near)) continue;
        distances.set(near, far);
        next.push(near);
      }
    }
    queue = next;
  }
  for (const [key, distance] of distances) distances.set(key, Math.max(distance, 0));
  return distances;
}

/**
 * Begins a lake in frame `frame` over the tiles `members`, each by key with its columns' generated
 * heights, x fastest, owning those `free` says hold no water of their own, each at the level
 * `levels` gives its record or else the generator's still level. The GPU's bank starts from 0 in
 * that frame.
 */
export function create(members: ReadonlyMap<number, Iterable<number>>, free: (key: number) => boolean, frame: number, levels: (key: number) => number | undefined = () => undefined): Lake {
  const counts = new Float64Array(OTHER + 1);
  const owned = new Set<number>();
  /** Each owned or left tile's record level, as the GPU last wrote it or the generator left it. */
  const recordAt = new Map<number, number>();
  /** Tiles taken in whose water the bank holds from the frame given, not yet counted in `counts`. */
  const pending = new Map<number, number>();
  /** Tiles taken in whose records are not yet dispatched. */
  const waiting = new Set<number>();
  const ledger = { faces: 0, joined: 0, left: 0, rejoined: 0 };
  let water = 0;
  const last = { faces: 0, joins: 0 };
  let head = GENERATED;
  let drawn = GENERATED;
  let stillHead = GENERATED;
  let changed = true;
  let still = 0;
  /** The head at each packet, seconds then level, back to the oldest time a tile is drawn at. */
  const history: number[] = [];
  /** Each tile's front's delay in seconds, measured again once the owned tiles changed, at most every `REPATH`. */
  let joins: Map<number, number> | undefined;
  let delays = new Map<number, number>();
  let pathed = -Infinity;
  let repath = true;
  /** The time whose head each owned tile is drawn at, which only moves on. */
  const shown = new Map<number, number>();
  /** When the head last moved, and the tiles to draw again with their levels. */
  let moved = 0;
  let wanted: Map<number, number> | undefined;
  /** Tiles whose records were dispatched, or that left, since the last plan, whose neighbours' columns blend them or no more. */
  const joined = new Set<number>();
  const heights = new Map<number, Int16Array>();
  for (const [key, of] of members) heights.set(key, Int16Array.from(of));

  const add = (key: number, sign: number) => {
    for (const h of members.get(key)!) counts[h]! += sign;
  };
  const waterOf = (key: number, level: number) => {
    let sum = 0;
    for (const h of members.get(key)!) sum += Math.max(Math.fround(Math.fround(level) - h), 0);
    return sum;
  };
  /** The level at which the owned tiles' columns hold `water`. */
  const solve = () => {
    let below = 0;
    let held = 0;
    for (let h = 0; h < counts.length - 1; h++) {
      below += counts[h]!;
      if (below > 0 && held + below >= water) {
        head = h + (water - held) / below;
        return;
      }
      held += below;
    }
  };

  for (const key of members.keys()) {
    if (!free(key)) continue;
    const level = levels(key) ?? GENERATED;
    owned.add(key);
    recordAt.set(key, level);
    add(key, 1);
    water += waterOf(key, level);
  }
  solve();
  stillHead = head;

  const quantized = (level: number) => Math.round(level * STEPS) / STEPS;
  /** The head as it stood at the time `at`. */
  const headAt = (at: number) => {
    if (history.length < 4 || at >= history[history.length - 2]!) return head;
    if (at <= history[0]!) return history[1]!;
    // The last sample at or before `at`, by halves
    let [lo, hi] = [0, history.length / 2 - 1];
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (history[mid * 2]! <= at) lo = mid;
      else hi = mid;
    }
    const [t0, t1] = [history[lo * 2]!, history[hi * 2]!];
    return history[lo * 2 + 1]! + ((history[hi * 2 + 1]! - history[lo * 2 + 1]!) * (at - t0)) / Math.max(t1 - t0, 1e-6);
  };
  /** The time whose head the tile `key` is drawn at by `now`: as long ago as its front takes, and never older than before. */
  const shownAt = (key: number, now: number) => Math.max(shown.get(key) ?? -Infinity, now - (delays.get(key) ?? 0));
  const levelAt = (key: number) => quantized(headAt(shownAt(key, history[history.length - 2] ?? 0)));
  /** Finds the owned tiles to draw again: those a front moved a step from their records, those whose front has come to rest, and every one after a change of tiles. */
  const plan = (now: number) => {
    if (repath && now - pathed >= REPATH) {
      joins ??= joinsOf(heights);
      delays = new Map();
      for (const [key, columns] of pathsFrom(joins, [...members.keys()].filter((key) => !owned.has(key)))) delays.set(key, columns / FRONT);
      [pathed, repath] = [now, false];
    }
    const due = new Map<number, number>();
    let oldest = now;
    for (const key of owned) {
      if (waiting.has(key)) continue;
      const at = shownAt(key, now);
      shown.set(key, at);
      oldest = Math.min(oldest, at);
      const level = quantized(headAt(at));
      const record = recordAt.get(key)!;
      const rested = still >= STILLS && at > moved;
      if (changed || Math.abs(level - record) >= RELAY || (rested && Math.abs(level - record) >= REST_RELAY)) due.set(key, level);
    }
    // Only as far back as the oldest time a tile is drawn at
    while (history.length > 4 && history[2]! < oldest - 1) history.splice(0, 2);
    // A tile's columns blend its neighbours' levels, so the neighbours of those drawn again, and of those that joined, are drawn again at their records
    for (const key of [...due.keys(), ...joined]) {
      const [bx, bz] = placeOf(key);
      for (let n = 0; n < 9; n++) {
        const near = tileKey(bx + (n % 3) - 1, bz + Math.floor(n / 3) - 1);
        if (!due.has(near) && owned.has(near) && !waiting.has(near)) due.set(near, recordAt.get(near)!);
      }
    }
    joined.clear();
    wanted = due.size > 0 ? due : undefined;
  };

  return {
    get head() {
      return head;
    },
    get drawn() {
      return drawn;
    },
    get water() {
      return water;
    },
    get wanted() {
      if ((changed || joined.size > 0) && !wanted) plan(this.seconds);
      return wanted;
    },
    levelAt,
    sides(key) {
      // Only toward tiles it owns and has drawn: a woken or waiting tile's record holds a level its water left
      const [bx, bz] = placeOf(key);
      let bits = (joins ??= joinsOf(heights)).get(key) ?? 0;
      for (const [side, [dx, dz]] of SIDES.entries()) {
        const near = tileKey(bx + dx, bz + dz);
        if (!owned.has(near) || waiting.has(near)) bits &= ~(1 << side);
      }
      return bits;
    },
    owned,
    ledger,
    frame,
    seconds: 0,
    members,
    member: (key) => members.has(key),
    levelOf: (key) => recordAt.get(key),
    owns: (key) => owned.has(key),
    joining(key) {
      owned.add(key);
      waiting.add(key);
      repath = true;
    },
    cancel(key) {
      owned.delete(key);
      waiting.delete(key);
      joined.add(key);
      repath = true;
    },
    dispatched(key, level) {
      waiting.delete(key);
      recordAt.set(key, level);
      pending.set(key, this.frame + 1);
      joined.add(key);
    },
    rejoin(key) {
      if (owned.has(key)) return;
      const level = recordAt.get(key) ?? GENERATED;
      const held = waterOf(key, level);
      water += held;
      ledger.rejoined += held;
      owned.add(key);
      recordAt.set(key, level);
      add(key, 1);
      joined.add(key);
      repath = true;
      solve();
    },
    leave(key) {
      if (!owned.delete(key)) return;
      shown.delete(key);
      // Its neighbours blend it no more
      joined.add(key);
      repath = true;
      // Its record not yet dispatched, its water stays in its slot
      if (waiting.delete(key)) return;
      const held = waterOf(key, recordAt.get(key)!);
      water -= held;
      ledger.left += held;
      // Its join not yet counted is not counted at all
      if (!pending.delete(key)) add(key, -1);
      solve();
    },
    redrawn(levels) {
      drawn = quantized(head);
      changed = false;
      for (const [key, level] of levels) if (owned.has(key) && !waiting.has(key)) recordAt.set(key, level);
      wanted = undefined;
    },
    banked(faces, joins, at) {
      // A packet copied before the lake began counts nothing
      if (at < frame) return;
      const crossed = ((faces - last.faces) | 0) / BANKED.faces;
      const joined = ((joins - last.joins) | 0) / BANKED.joins;
      [last.faces, last.joins] = [faces, joins];
      water += crossed + joined;
      ledger.faces += crossed;
      ledger.joined += joined;
      for (const [key, since] of pending) {
        if (since > at) continue;
        pending.delete(key);
        add(key, 1);
      }
      solve();
      if (Math.abs(head - stillHead) < STILL) still++;
      else {
        still = 0;
        stillHead = head;
        moved = this.seconds;
      }
      history.push(this.seconds, head);
      plan(this.seconds);
    },
  };
}

/**
 * Finds the lake of water at the sea's surface nearest the column `x, z`, within a block's width,
 * reading the generator's blocks of columns with `survey` as the lake reaches them, a frame's at a
 * time: its tiles, each with its columns' generated heights, x fastest, as `create` takes them, or
 * undefined where no such water lies near. A column of water at the sea's surface the lake does not
 * reach, another body's in one of its tiles, is `OTHER`. Water that joins more than `MOST` tiles is
 * the sea's, and gives the tiles it reached by then as `sea`.
 */
export async function find(survey: Survey, x: number, z: number): Promise<{ members: Map<number, Int16Array> } | { sea: Set<number> } | undefined> {
  const blocks = new Map<number, Uint32Array>();
  const filled = new Map<number, Uint8Array>();
  /** Columns the lake reaches in blocks not yet read, two numbers each. */
  const waiting = new Map<number, number[]>();
  const read = async (keys: number[]) => {
    const got = await survey(keys.map((key) => placeOf(key).map((along) => along * SURVEYED) as [number, number]));
    keys.forEach((key, n) => {
      blocks.set(key, got.slice(n * AREA, (n + 1) * AREA));
      filled.set(key, new Uint8Array(AREA));
    });
  };
  const blockOf = (gx: number, gz: number) => tileKey(Math.floor(gx / SURVEYED), Math.floor(gz / SURVEYED));
  const indexOf = (gx: number, gz: number) => (gz - Math.floor(gz / SURVEYED) * SURVEYED) * SURVEYED + gx - Math.floor(gx / SURVEYED) * SURVEYED;
  const seaAt = (gx: number, gz: number) => ((blocks.get(blockOf(gx, gz))?.[indexOf(gx, gz)] ?? 0) & SEA_STILL) !== 0;
  const [cx, cz] = [Math.floor(x / SURVEYED), Math.floor(z / SURVEYED)];
  const near: number[] = [];
  for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) near.push(tileKey(cx + dx, cz + dz));
  await read(near);
  // The lake's column nearest the one asked about
  let seed: [number, number] | undefined;
  for (let r = 0; r < SURVEYED && !seed; r++) {
    for (let dz = -r; dz <= r && !seed; dz++) {
      for (let dx = -r; dx <= r; dx++) {
        if (Math.max(Math.abs(dx), Math.abs(dz)) === r && seaAt(x + dx, z + dz)) {
          seed = [x + dx, z + dz];
          break;
        }
      }
    }
  }
  if (!seed) return undefined;
  const tiles = new Set<number>();
  const stack: number[] = [];
  const enter = (gx: number, gz: number) => {
    const key = blockOf(gx, gz);
    const columns = blocks.get(key);
    if (!columns) {
      const list = waiting.get(key);
      if (list) list.push(gx, gz);
      else waiting.set(key, [gx, gz]);
      return;
    }
    const i = indexOf(gx, gz);
    const done = filled.get(key)!;
    if ((columns[i]! & SEA_STILL) === 0 || done[i]) return;
    done[i] = 1;
    tiles.add(tileKey(gx >> 4, gz >> 4));
    stack.push(gx, gz);
  };
  enter(...seed);
  for (;;) {
    while (stack.length) {
      const gz = stack.pop()!;
      const gx = stack.pop()!;
      enter(gx + 1, gz);
      enter(gx - 1, gz);
      enter(gx, gz + 1);
      enter(gx, gz - 1);
    }
    if (tiles.size > MOST) return { sea: tiles };
    if (!waiting.size) break;
    const keys = [...waiting.keys()].slice(0, SURVEYS);
    await read(keys);
    for (const key of keys) {
      const list = waiting.get(key)!;
      waiting.delete(key);
      for (let n = 0; n < list.length; n += 2) enter(list[n]!, list[n + 1]!);
    }
  }
  const members = new Map<number, Int16Array>();
  for (const key of tiles) {
    const [tx, tz] = placeOf(key);
    const columns = blocks.get(blockOf(tx * 16, tz * 16))!;
    const done = filled.get(blockOf(tx * 16, tz * 16))!;
    const heights = new Int16Array(256);
    for (let n = 0; n < 256; n++) {
      const i = indexOf(tx * 16 + (n & 15), tz * 16 + (n >> 4));
      heights[n] = (columns[i]! & SEA_STILL) !== 0 && !done[i] ? OTHER : columns[i]! & (SEA_STILL - 1);
    }
    members.set(key, heights);
  }
  return { members };
}
