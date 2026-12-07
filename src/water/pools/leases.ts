import { d, std, type TgpuMutable, type TgpuRoot } from 'typegpu';
import { placeOf } from '../../world/bricks.ts';
import { AWAKE, LeaseDirectory, POOLS, PoolData, WINDOW_TILES } from './schema.ts';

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

/** Each tile's slot among the `POOLS`, and its awake index while it steps, as a state machine over `LeaseEvent`s */
function leasesOver(retire: (slot: number, key: number) => void, changed: () => void) {
  const rows = new Map<number, Lease>();
  const indices = Array.from({ length: AWAKE }, (): AwakeLease | undefined => undefined);
  const freeSlots: number[] = [];
  let nextSlot = 0;
  let heldSlots = 0;
  let generation = 0;
  let stepping = 0;

  function transition(key: number, event: LeaseEvent): Lease | undefined {
    const before = rows.get(key);
    let row = before;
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
        const bedKey = ++generation;
        row = {
          ...row,
          state: 'requested',
          generation,
          index: event.index,
          bedKey,
          attempt: 0,
          encoded: false,
          handed: false,
          quiet: 0,
          sinceLaid: 0,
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
        row = {
          key,
          slot: row.slot,
          filled: row.filled,
          generation: ++generation,
          state: event.kind === 'window' ? 'window' : 'sleeping',
          calm: 0,
        };
        break;
      }
      case 'written':
        if (row) row.filled = true;
        break;
      case 'release':
        if (!row || awake(row)) return row;
        retire(row.slot, key);
        rows.delete(key);
        changed();
        return undefined;
    }
    if (row) {
      rows.set(key, row);
      const oldIndex = awake(before) ? before.index : -1;
      const index = awake(row) ? row.index : -1;
      if (!before || oldIndex !== index) changed();
    }
    return row;
  }

  const free = () => POOLS - nextSlot + freeSlots.length - heldSlots;
  return {
    at: (key: number) => rows.get(key),
    keys: () => rows.keys(),
    awakeAt: (key: number) => {
      const row = rows.get(key);
      return awake(row) ? row : undefined;
    },
    byIndex: (index: number) => indices[index],
    freeIndex: () => indices.indexOf(undefined),
    packetGenerations: () => Uint32Array.from(indices, (row) => row?.generation ?? 0),
    get size() {
      return rows.size;
    },
    get awake() {
      return stepping;
    },
    get free() {
      return free();
    },
    reserveSlots(keys: Iterable<number>) {
      const missing = [...keys].filter((key) => !rows.has(key));
      if (missing.length > Math.max(0, free() - WINDOW_TILES)) return undefined;
      heldSlots += missing.length;
      return {
        commit(window: ReadonlySet<number>) {
          heldSlots -= missing.length;
          for (const key of missing) transition(key, { kind: 'claim', window: window.has(key) });
        },
        cancel() {
          heldSlots -= missing.length;
        },
      };
    },
    recycle: (slot: number) => freeSlots.push(slot),
    transition,
  };
}
export type Leases = ReturnType<typeof leasesOver>;

/** Upload the tile directory in coordinate order so shaders can binary-search it */
export function createLeases(
  root: TgpuRoot,
  raw: GPUBuffer,
  pool: TgpuMutable<typeof PoolData>,
  retire: (slot: number, key: number) => void,
) {
  let directoryChanged = false;
  const leases = leasesOver(retire, () => {
    directoryChanged = true;
  });
  const directoryOffset = d.memoryLayoutOf(PoolData, (data) => data.directory).offset;
  const directoryHeader = d.memoryLayoutOf(LeaseDirectory, (data) => data.tiles).offset / 4;
  const directoryWords = new Int32Array(d.sizeOf(LeaseDirectory) / 4);
  const place: [number, number] = [0, 0];

  function uploadLeases() {
    if (!directoryChanged) return;
    directoryChanged = false;
    const keys = [...leases.keys()].sort((a, b) => a - b);
    directoryWords[0] = keys.length;
    let at = directoryHeader;
    for (const key of keys) {
      const row = leases.at(key)!;
      const [x, z] = placeOf(key, place);
      directoryWords[at++] = x;
      directoryWords[at++] = z;
      directoryWords[at++] = row.slot;
      directoryWords[at++] = awake(row) ? row.index : -1;
    }
    root.device.queue.writeBuffer(raw, directoryOffset, directoryWords, 0, at);
  }

  const leaseAt = (tile: d.v2i) => {
    'use gpu';
    let first = d.u32(0);
    let last = pool.$.directory.count;
    while (first < last) {
      const mid = (first + last) >>> 1;
      const row = pool.$.directory.tiles[mid];
      if (std.all(std.eq(row.xy, tile))) {
        return d.vec2i(row.zw);
      }
      if (row.x < tile.x || (row.x === tile.x && row.y < tile.y)) {
        first = mid + 1;
      } else {
        last = mid;
      }
    }
    return d.vec2i(-1);
  };
  return { leases, uploadLeases, leaseAt };
}
