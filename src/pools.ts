import { readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuMutable, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { EditAdmission, EditDraft } from './blocks.ts';
import { type Brick, CLOSED, LEAVE, placeOf, SIDE, SIDE_SHIFT, type Tile, tileKey } from './bricks.ts';
import { CEILING, Kind, SEA, STOREYS, VOLUME, woody } from './cells.ts';
import { heightOf, settledTop } from './land.ts';
import { Flows } from './interval-remap.ts';
import { WATER } from './reach.ts';

export const POOLS = 8192;
export const RESTS = POOLS * SIDE * SIDE;
export const SKY = 1e6;
export const RECORD = 12;
export const AWAKE = 512 * WATER;
export const WINDOW_TILES = (VOLUME / SIDE) ** 2;
export const WINDOW_SPACES = 65536;
export const BED_REPORTS = 512;
export const BED_DEFERRED = 1;
export const BED_PUBLISHED = 2;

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

const FULL_BRICK = (1 << SIDE) - 1;
const brickBands = new WeakMap<Brick, { version: number; columns: Uint16Array }>();

export const openToWater = (kind: number) => {
  'use gpu';
  return kind === Kind.air || woody(kind);
};

// The three possible inputs to a brick rule: air, tree and other material.
const kinds = Uint8Array.from({ length: 256 }, (_, kind) => kind === Kind.air ? 0 : openToWater(kind) ? 1 : 2);
const solidAnswers = Uint8Array.from({ length: 1 << 15 }, (_, rule) => {
  let packed = 0;
  for (let input = 0; input < 3; input++) {
    const answer = (rule >>> (5 * input)) & LEAVE;
    if (answer === LEAVE ? input === 2 : kinds[answer] === 2) packed |= 1 << input;
  }
  return packed;
});

/** A solid-cell mask per column, for each of the three possible inputs to the rule. */
function bandsOf(brick: Brick) {
  const cached = brickBands.get(brick);
  if (cached?.version === brick.version) return cached.columns;
  const columns = new Uint16Array(COLUMNS * 3);
  const palette = brick.palette.map((rule) => solidAnswers[rule]!);
  const { width, words } = brick;
  if (width === 0) {
    for (let input = 0; input < 3; input++) if ((palette[0]! >>> input) & 1) columns.fill(FULL_BRICK, input * COLUMNS, (input + 1) * COLUMNS);
  } else {
    const mask = (1 << width) - 1;
    for (let y = 0; y < SIDE; y++) {
      for (let column = 0; column < COLUMNS; column++) {
        const bit = (y * COLUMNS + column) * width;
        const value = (words[bit >>> 5]! >>> (bit & 31)) & mask;
        const packed = width === 16 ? solidAnswers[value]! : palette[value]!;
        columns[column]! |= (packed & 1) << y;
        columns[COLUMNS + column]! |= ((packed >>> 1) & 1) << y;
        columns[2 * COLUMNS + column]! |= (packed >>> 2) << y;
      }
    }
  }
  brickBands.set(brick, { version: brick.version, columns });
  return columns;
}

function edgesIn(bits: number) {
  bits -= (bits >>> 1) & 0x5555;
  bits = (bits & 0x3333) + ((bits >>> 2) & 0x3333);
  bits = (bits + (bits >>> 4)) & 0x0f0f;
  return (bits + (bits >>> 8)) & 31;
}

const plane = VOLUME * VOLUME;
const below = (height: number, within: number) => (1 << Math.max(0, Math.min(height, within))) - 1;
type KnownVoxels = { x: number; y: number; z: number; voxels: Uint8Array };
const voxelBands = new WeakMap<KnownVoxels, Map<number, Uint16Array>>();

/** Store the tree and material masks of each held brick once per volume. */
function knownBands(base: KnownVoxels, x: number, z: number, floor: number, top: number) {
  const first = x + VOLUME * z + plane * (floor - base.y);
  let cache = voxelBands.get(base);
  if (!cache) voxelBands.set(base, cache = new Map());
  const cached = cache.get(first);
  if (cached) return cached;
  const columns = new Uint16Array(COLUMNS * 2);
  for (let y = 0; y < top - floor; y++) for (let dz = 0; dz < SIDE; dz++) for (let dx = 0; dx < SIDE; dx++) {
    const kind = kinds[base.voxels[first + plane * y + VOLUME * dz + dx]!]!;
    if (kind) columns[(kind - 1) * COLUMNS + dz * SIDE + dx]! |= 1 << y;
  }
  cache.set(first, columns);
  return columns;
}

/** Bounds the full-height directory and every slice, using the generated kinds the CPU holds. */
export function intervalBound(tile: Pick<Tile, 'bricks' | 'open'> | undefined, at?: { x: number; z: number; base: KnownVoxels }) {
  const x = at ? at.x - at.base.x : -1;
  const z = at ? at.z - at.base.z : -1;
  const base = x >= 0 && z >= 0 && x + SIDE <= VOLUME && z + SIDE <= VOLUME ? at?.base : undefined;
  const parts: { floor: number; top: number; bands: Uint16Array; known?: Uint16Array }[] = [];
  tile?.bricks.forEach((brick, storey) => {
    const floor = storey * SIDE;
    if (!brick || floor >= CEILING) return;
    const top = Math.min(floor + SIDE, CEILING);
    const known = base && floor >= base.y && top <= base.y + STOREYS ? knownBands(base, x, z, floor, top) : undefined;
    parts.push({ floor, top, bands: bandsOf(brick), known });
  });
  // An opening cut into generated ground without any rules leaves a single ground interval.
  if (parts.length === 0) return 0;
  const first = parts[0]!.floor;
  const last = parts.at(-1)!.top;
  const exact = base && (first > base.y || (first === 0 && base.y === 0)) && (last < base.y + STOREYS || last === CEILING) && parts.every((part) => part.known);
  let bound = 0;
  for (let column = 0; column < COLUMNS; column++) {
    const opening = tile?.open?.[column] ?? CLOSED;
    const lane = x + (column % SIDE) + VOLUME * (z + Math.floor(column / SIDE));
    if (exact) {
      // Untouched land between and outside the edited bricks is monotone, even with an opening.
      const groundAt = (y: number) => y < opening && kinds[base.voxels[lane + plane * (y - base.y)]!] === 2;
      let previous = first > 0 && groundAt(first - 1);
      let groundRun = first > 0 && opening > 0;
      let runs = Number(groundRun && !previous);
      let from = first;
      for (const { floor, top, bands, known } of parts) {
        if (from < floor) {
          const starts = groundAt(from);
          const ends = groundAt(floor - 1);
          runs += Number((previous || starts) && !ends);
          groundRun ||= starts;
          previous = ends;
        }
        const material = known![COLUMNS + column]!;
        const closed = below(opening - floor, top - floor);
        const tree = known![column]! & closed;
        const other = material & closed;
        const filled = ((bands[column]! & ~(tree | other)) | (bands[COLUMNS + column]! & tree) | (bands[2 * COLUMNS + column]! & other)) & below(top - floor, SIDE);
        groundRun ||= (filled & material) !== 0;
        runs += Number(previous && (filled & 1) === 0);
        runs += edgesIn(filled & ~(filled >>> 1) & below(top - floor - 1, SIDE));
        previous = (filled >>> (top - floor - 1)) !== 0;
        from = top;
      }
      const above = last < CEILING && groundAt(last);
      runs += Number(previous || above);
      bound += Math.max(0, runs - Number(groundRun || above));
      continue;
    }
    let from = 0;
    let lowerSolid = 0;
    let upperSolid = 0;
    let edges = 0;
    let changed = false;
    for (const { floor, top, bands, known } of parts) {
      if (from < floor) {
        edges += upperSolid + (from >= opening ? lowerSolid : Number(opening < floor));
        lowerSolid = Number(floor <= opening);
        upperSolid = 0;
      }
      const length = top - floor;
      const full = below(length, SIDE);
      const closed = below(opening - floor, length);
      const opened = full ^ closed;
      const air = bands[column]!;
      const tree = bands[COLUMNS + column]!;
      const material = bands[2 * COLUMNS + column]!;
      let lower = (material & closed) | (air & opened);
      let upper = ((air | tree) & closed) | (air & opened);
      let upperOpen = full ^ (((air & tree) & closed) | (air & opened));
      if (known) {
        const inTree = known[column]! & closed;
        const inGround = known[COLUMNS + column]! & closed;
        lower = ((air & ~(inTree | inGround)) | (tree & inTree) | (material & inGround)) & full;
        upper = lower;
        upperOpen = full ^ lower;
      }
      const lowerOpen = full ^ lower;
      changed ||= lower !== closed || upper !== 0 || upperOpen !== full;
      edges += (lowerSolid & lowerOpen) | (upperSolid & upperOpen);
      edges += edgesIn((lower & (lowerOpen >>> 1)) | (upper & (upperOpen >>> 1)));
      lowerSolid = lower >>> (length - 1);
      upperSolid = upper >>> (length - 1);
      from = top;
    }
    if (changed) {
      if (from < CEILING) edges += from >= opening ? lowerSolid : Number(opening < CEILING);
      // The sky is above the generated ground. The one edge across the ground height is separate.
      bound += edges + upperSolid + 1;
    }
  }
  return bound;
}

type PageOwner = 'window' | 'far';

export function createPageLedger() {
  let assigned = 0;
  let window = 0;
  let epoch = 0;
  let peak = 0;
  const room = (owner: PageOwner) =>
    Math.max(0, RECORD_PAGES - assigned - (owner === 'far' ? Math.max(0, WINDOW_PAGES - window) : 0));

  return {
    room,
    get assigned() { return assigned; },
    get epoch() { return epoch; },
    get peak() { return peak; },
    reserve(pages: number, owner: PageOwner) {
      if (pages > room(owner)) return undefined;
      assigned += pages;
      if (owner === 'window') window += pages;
      if (pages) epoch++;
      peak = Math.max(peak, assigned);
      let held = true;
      return {
        get pages() { return pages; },
        grow(extra: number) {
          if (!held || extra > room(owner)) return false;
          pages += extra;
          assigned += extra;
          if (owner === 'window') window += extra;
          if (extra) epoch++;
          peak = Math.max(peak, assigned);
          return true;
        },
        move(next: PageOwner) {
          if (!held || next === owner) return;
          window += next === 'window' ? pages : -pages;
          owner = next;
          if (pages) epoch++;
        },
        shrink(next: number) {
          if (!held || next >= pages) return;
          const spare = pages - next;
          pages = next;
          assigned -= spare;
          if (owner === 'window') window -= spare;
          epoch++;
        },
        release() {
          if (!held) return;
          held = false;
          assigned -= pages;
          if (owner === 'window') window -= pages;
          if (pages) epoch++;
        },
      };
    },
  };
}
type PageCredit = NonNullable<ReturnType<ReturnType<typeof createPageLedger>['reserve']>>;

type LayoutCredit = { revision: number; bound: number; credit: PageCredit };
const pagesFor = (bound: number) => Math.ceil(bound / PAGE_RECORDS);

function admissionsOver(
  pageLedger: ReturnType<typeof createPageLedger>,
  leases: ReturnType<typeof leasesOver>,
  backingBound: (key: number) => number,
) {
  let tileAt: (key: number) => Tile | undefined = () => undefined;
  const cached = new WeakMap<Tile, { edits: number; bound: number }>();
  const tentative = new Map<number, LayoutCredit>();
  const committed = new Map<number, LayoutCredit>();
  let window: ReadonlySet<number> = new Set();
  let waiting = 0;
  let base: KnownVoxels | undefined;
  const place: [number, number] = [0, 0];

  function boundFor(key: number, tile: Pick<Tile, 'bricks' | 'open'>) {
    if (!base) return intervalBound(tile);
    const [x, z] = placeOf(key, place);
    return intervalBound(tile, { x: x * SIDE, z: z * SIDE, base });
  }

  function boundOf(key: number) {
    const tile = tileAt(key);
    if (!tile) return 0;
    const previous = cached.get(tile);
    if (previous?.edits === tile.edits) return previous.bound;
    const bound = boundFor(key, tile);
    cached.set(tile, { edits: tile.edits, bound });
    return bound;
  }

  async function reserveEdit(draft: EditDraft): Promise<EditAdmission> {
    const tiles = new Map<number, Pick<Tile, 'bricks' | 'open'>>();
    const replace = (key: number) => {
      let candidate = tiles.get(key);
      if (!candidate) {
        const tile = tileAt(key);
        candidate = { bricks: tile?.bricks.slice() ?? [], open: tile?.open };
        tiles.set(key, candidate);
      }
      return candidate;
    };
    for (const [bx, by, bz, brick] of draft.bricks) replace(tileKey(bx, bz)).bricks[by] = brick;
    for (const [bx, bz, open] of draft.openings) replace(tileKey(bx, bz)).open = open;
    const bounds = new Map<number, number>();
    for (const [key, tile] of tiles) bounds.set(key, boundFor(key, tile));
    // Check both images. Once admitted, a live tile keeps its bed while the paid replacement waits.
    let spaces = 0;
    for (const key of window) {
      spaces += Math.max(bounds.get(key) ?? 0, boundOf(key), tentative.get(key)?.bound ?? 0,
        committed.get(key)?.bound ?? 0, backingBound(key));
    }
    if (spaces > WINDOW_SPACES) return { kind: 'refused', reason: 'window-spaces' };
    const slots = leases.reserveSlots(bounds.keys());
    if (!slots) {
      waiting++;
      return { kind: 'waiting', reason: 'records-room' };
    }
    const credits = new Map<number, LayoutCredit>();
    let pages = 0;
    for (const [key, bound] of bounds) {
      const credit = tentative.has(key) ? undefined : pageLedger.reserve(pagesFor(bound), window.has(key) ? 'window' : 'far');
      if (!credit) {
        for (const row of credits.values()) row.credit.release();
        slots.cancel();
        waiting++;
        return { kind: 'waiting', reason: 'records-room' };
      }
      credits.set(key, { revision: draft.revision, bound, credit });
      pages += credit.pages;
    }
    for (const [key, row] of credits) tentative.set(key, row);
    let held = true;
    return {
      kind: 'granted',
      pages,
      commit() {
        if (!held) return;
        held = false;
        slots.commit(window);
        for (const [key, row] of credits) {
          tentative.delete(key);
          committed.get(key)?.credit.release();
          committed.set(key, row);
        }
      },
      cancel() {
        if (!held) return;
        held = false;
        slots.cancel();
        for (const [key, row] of credits) {
          tentative.delete(key);
          row.credit.release();
        }
      },
    };
  }

  return {
    reserveEdit, boundOf,
    setVoxels(next: KnownVoxels) { base = next; },
    setLookup(lookup: (key: number) => Tile | undefined) { tileAt = lookup; },
    rememberBound(key: number, bound: number) {
      const tile = tileAt(key);
      if (tile) cached.set(tile, { edits: tile.edits, bound });
    },
    setWindow(open: ReadonlySet<number>) {
      window = open;
      for (const [key, row] of tentative) row.credit.move(open.has(key) ? 'window' : 'far');
      for (const [key, row] of committed) row.credit.move(open.has(key) ? 'window' : 'far');
    },
    take(key: number) {
      const row = committed.get(key);
      committed.delete(key);
      return row;
    },
    restore(key: number, row: LayoutCredit) {
      if (committed.has(key)) return false;
      committed.set(key, row);
      return true;
    },
    versionOf: (key: number) => tileAt(key)?.edits ?? 0,
    pendingBound: (key: number) => Math.max(committed.get(key)?.bound ?? 0, tentative.get(key)?.bound ?? 0),
    ownsWindow: (key: number) => window.has(key),
    get waiting() { return waiting; },
  };
}

/**
 * A tile's water as it settled, standing in for the generator's still water over the tile once
 * the tile gives back its slot: its surface over every column under it, 0 where it went dry; the
 * water it held, in cells; its `state`, a bit each of `SETTLE`; and, of a lake's tile, `lake`: 1,
 * or 2 and up where some of its columns hold another body's water, the pools' `masks` entry naming
 * them, offset by 2. Kept by the tile's `key`, `settledKeyOf`.
 */
export const TileWater = d.struct({ key: d.u32, level: d.f32, volume: d.f32, state: d.u32, lake: d.u32 });
/**
 * A settled tile's state: it holds water settled at its own level, drawn as a plane where `plane`,
 * and a lake's reservoir owns it where `lake`; then from `SIDES_SHIFT` a bit for each side its
 * lake's water crosses to the tile beside it, toward +x, -x, +z and -z.
 */
export const SETTLE = { settled: 1, plane: 2, lake: 4 } as const;
export const SIDES_SHIFT = 3;
/**
 * The settled tiles' table: each in the entry of its place among `SETTLED_SIDE` × `SETTLED_SIDE`
 * tiles, wrapping, or the next free after it, so a lake up to that many tiles across fills it
 * without two tiles meeting.
 */
export const SETTLED_SIDE = 128;
export const SETTLED_ENTRIES = SETTLED_SIDE * SETTLED_SIDE;
/** The most tiles of a lake that hold another body's water in some of their columns, whose masks the pools keep. */
export const LAKE_MASKS = 512;
/** The most entries a tile's lookup passes before it takes the tile to hold none. */
export const SETTLED_PROBES = 32;
/** The key of the tile `bx, bz` in the settled tiles' table, never 0, which an empty entry holds. */
export const settledKeyOf = (bx: number, bz: number) => (((bx & 0xffff) << 16) | (bz & 0xffff)) ^ 0x80008000;
/** The entry a tile's lookup in the settled tiles' table starts at. */
export const settledEntryOf = (bx: number, bz: number) => ((bx & (SETTLED_SIDE - 1)) * SETTLED_SIDE) | (bz & (SETTLED_SIDE - 1));
const LeaseDirectory = d.struct({
  count: d.u32,
  /** Sorted by tile x then z. Each entry holds those coordinates, the slot and the awake index. */
  tiles: d.arrayOf(d.vec4i, POOLS),
});

const PoolData = d.struct({
  depths: d.arrayOf(d.f32, 2 * RESTS),
  /** The free pages, the retired ones, the takes refused, and the free count a take was first refused at since the last settle, -1 if none. */
  heap: d.struct({ free: d.atomic(d.i32), retired: d.atomic(d.u32), refused: d.atomic(d.u32), cut: d.atomic(d.i32) }),
  /** The resident bed generation and the most recent attempt, with success in its low bit. */
  status: d.arrayOf(d.vec2u, AWAKE),
  reports: d.arrayOf(d.vec2u, BED_REPORTS),
  written: d.arrayOf(d.u32, POOLS),
  geometry: d.arrayOf(d.u32, POOLS),
  lava: d.arrayOf(d.u32, POOLS),
  confirmed: d.arrayOf(d.vec2u, POOLS),
  words: d.arrayOf(d.u32, ARENA + PAGE_WORDS * RECORD_PAGES),
  /** Adjacent ground heights, the even column in the low 16 bits. */
  floors: d.arrayOf(d.u32, RESTS / 2),
  directory: LeaseDirectory,
  settled: d.arrayOf(TileWater, SETTLED_ENTRIES),
  /** A lake's water banked since it began, in `lakes.BANKED` units, wrapping: what crossed its faces into it, then what tiles joining it held. */
  banked: d.arrayOf(d.atomic(d.u32), 2),
  /** Of the lake's tiles that hold another body's water, its columns, a bit each, x fastest, 8 words a tile. */
  masks: d.arrayOf(d.u32, LAKE_MASKS * 8),
  /** The lake's tiles, a bit each at their tile's entry, `settledEntryOf`. */
  members: d.arrayOf(d.u32, SETTLED_ENTRIES / 32),
});
/** The bytes the pools' `masks` and `members` start at. */
export const MASKS_AT = d.memoryLayoutOf(PoolData, (pools) => pools.masks).offset;
export const MEMBERS_AT = d.memoryLayoutOf(PoolData, (pools) => pools.members).offset;
/**
 * The settled tiles' lookups over a view of the pools: the entry of the tile `tile`, its `key` 0
 * where it holds none; whether the tile `tile` is the lake's; whether the column `cell` of a lake's tile whose `lake` word is `lake`
 * holds another body's water; and the still top over `cell`, the generator's `generated` or its
 * tile's settled water's, as `land.settledTop` packs it, the generator's where it holds another body's.
 */
export const settledIn = (pools: TgpuMutable<typeof PoolData>) => {
  const at = (tile: d.v2i) => {
    'use gpu';
    const key = (((d.u32(tile.x) & 0xffff) << 16) | (d.u32(tile.y) & 0xffff)) ^ 0x80008000;
    let entry = ((d.u32(tile.x) & (SETTLED_SIDE - 1)) * SETTLED_SIDE) | (d.u32(tile.y) & (SETTLED_SIDE - 1));
    // Only a matching key's record is read whole
    for (let n = 0; n < SETTLED_PROBES; n++) {
      const held = pools.$.settled[entry].key;
      if (held === key) return TileWater(pools.$.settled[entry]);
      if (held === 0) break;
      entry = (entry + 1) & (SETTLED_ENTRIES - 1);
    }
    return TileWater();
  };
  const member = (tile: d.v2i) => {
    'use gpu';
    const n = ((d.u32(tile.x) & (SETTLED_SIDE - 1)) * SETTLED_SIDE) | (d.u32(tile.y) & (SETTLED_SIDE - 1));
    return ((pools.$.members[n >>> 5] >>> (n & 31)) & 1) !== 0;
  };
  const outsideOf = (lake: number, cell: d.v2i) => {
    'use gpu';
    if (lake < 2) return false;
    const n = (d.u32(cell.y) & (SIDE - 1)) * SIDE + (d.u32(cell.x) & (SIDE - 1));
    return ((pools.$.masks[(lake - 2) * 8 + (n >>> 5)] >>> (n & 31)) & 1) !== 0;
  };
  const still = (cell: d.v2i, generated: number) => {
    'use gpu';
    const own = std.bitShiftRight(cell, d.vec2u(SIDE_SHIFT));
    const found = at(own);
    if ((found.state & SETTLE.lake) !== 0 && outsideOf(found.lake, cell)) return generated;
    let level = found.level;
    // A lake's tiles stand at their fronts' levels: each column blends the middles of the four tiles
    // nearest it, those its lake's water reaches across their sides, so neighbours meet at their edges
    if ((found.state & SETTLE.lake) !== 0) {
      const spot = (d.vec2f(cell) + 0.5 - SIDE / 2) / SIDE;
      const corner = d.vec2i(std.floor(spot));
      const f = spot - std.floor(spot);
      const east = corner.x === own.x;
      const south = corner.y === own.y;
      const step = d.vec2i(std.select(d.i32(-1), d.i32(1), east), std.select(d.i32(-1), d.i32(1), south));
      const toward = d.vec2f(std.select(1 - f.x, f.x, east), std.select(1 - f.y, f.y, south));
      const xSide = std.select(d.u32(2), d.u32(1), east);
      const zSide = std.select(d.u32(8), d.u32(4), south);
      const sides = found.state >>> SIDES_SHIFT;
      let x = level;
      let z = level;
      let both = level;
      let xSides = d.u32(0);
      let zSides = d.u32(0);
      if ((sides & xSide) !== 0) {
        const beside = at(own + d.vec2i(step.x, 0));
        if (beside.key !== 0 && (beside.state & SETTLE.lake) !== 0) {
          x = beside.level;
          xSides = beside.state >>> SIDES_SHIFT;
        }
      }
      if ((sides & zSide) !== 0) {
        const beside = at(own + d.vec2i(0, step.y));
        if (beside.key !== 0 && (beside.state & SETTLE.lake) !== 0) {
          z = beside.level;
          zSides = beside.state >>> SIDES_SHIFT;
        }
      }
      if ((xSides & zSide) !== 0 || (zSides & xSide) !== 0) {
        const beside = at(own + step);
        if (beside.key !== 0 && (beside.state & SETTLE.lake) !== 0) both = beside.level;
      }
      level = std.mix(std.mix(level, x, toward.x), std.mix(z, both, toward.x), toward.y);
    }
    return std.select(generated, settledTop(level, (found.state & SETTLE.plane) !== 0), found.key !== 0);
  };
  return { at, member, outsideOf, still };
};
export const packFloors = (even: number, odd: number) => {
  'use gpu';
  return d.u32(even) | (d.u32(odd) << 16);
};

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

function leasesOver(retire: (slot: number, key: number) => void, changed: () => void) {
  const rows = new Map<number, Lease>();
  const indices = new Array<AwakeLease | undefined>(AWAKE).fill(undefined);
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
        row = {
          key, slot: row.slot, filled: row.filled, generation: ++generation,
          state: event.kind === 'window' ? 'window' : 'sleeping', calm: 0,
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
    get size() { return rows.size; },
    get awake() { return stepping; },
    get free() { return free(); },
    reserveSlots(keys: Iterable<number>) {
      const missing = [...keys].filter((key) => !rows.has(key));
      if (missing.length > Math.max(0, free() - WINDOW_TILES)) return undefined;
      heldSlots += missing.length;
      return {
        commit(window: ReadonlySet<number>) {
          heldSlots -= missing.length;
          for (const key of missing) transition(key, { kind: 'claim', window: window.has(key) });
        },
        cancel() { heldSlots -= missing.length; },
      };
    },
    recycle: (slot: number) => freeSlots.push(slot),
    transition,
  };
}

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
  const statusWords = d.sizeOf(PoolData.propTypes.status) / 4;
  const statuses = readback.create(root, pools, {
    bytes: true,
    offset: d.memoryLayoutOf(PoolData, (data) => data.status).offset,
    size: d.sizeOf(PoolData.propTypes.status) + d.sizeOf(PoolData.propTypes.reports),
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
  const retired = new Map<number, number>();
  let directoryChanged = false;
  const leases = leasesOver((slot, key) => retired.set(slot, key), () => { directoryChanged = true; });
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
  type Image = LayoutCredit & { version: number; retired?: boolean };
  type Bed = { key: number; slot: number; index: number; serial: number; image: Image; reuse: boolean };
  const images = new Map<number, Image>();
  const pendingBeds = new Map<number, Bed>();
  const latestBeds = new Map<number, Bed>();
  const pendingByTile = new Map<number, Set<Bed>>();
  const backingBound = (key: number) => {
    let bound = images.get(key)?.bound ?? 0;
    const pending = pendingByTile.get(key);
    if (pending) for (const bed of pending) bound = Math.max(bound, bed.image.bound);
    return bound;
  };
  const admissions = admissionsOver(pageLedger, leases, backingBound);
  const forgetBed = (bed: Bed) => {
    pendingBeds.delete(bed.index);
    const pending = pendingByTile.get(bed.key)!;
    pending.delete(bed);
    if (pending.size === 0) pendingByTile.delete(bed.key);
  };
  let layoutEpoch = 0;
  const live = new Set<number>();
  const footprint = new Set<number>();
  const lavaCredits = new Map<number, PageCredit>();
  const departures = new Map<number, { slot: number; generation: number; image: Image | undefined }>();
  const freeReports: number[] = [];
  const returned: PageCredit[] = [];
  let nextReport = 0;
  let bedSerial = 0;
  let published = 0;
  let deferred = 0;
  let superseded = 0;
  let passiveArrivals = 0;
  let heldBeds = 0;

  function backingOf(key: number) {
    const lease = leases.at(key);
    const image = (lease && latestBeds.get(lease.slot)?.image) ?? images.get(key);
    return image?.retired ? undefined : image;
  }

  function departed(key: number, slot: number, generation: number) {
    departures.set(key, { slot, generation, image: backingOf(key) });
  }

  function receiveDepartures(done: (key: number, wet: number) => void) {
    const packet = confirmations.take();
    if (!packet) return;
    for (const [key, departure] of departures) {
      if (live.has(key) || leases.at(key)?.slot !== departure.slot) {
        departures.delete(key);
        continue;
      }
      const at = departure.slot * 2;
      if (packet[at] !== departure.generation) continue;
      departures.delete(key);
      const wet = packet[at + 1]!;
      if ((wet & 4) === 0) {
        lavaCredits.get(key)?.release();
        lavaCredits.delete(key);
      }
      if (departure.image && departure.image === backingOf(key)) {
        if ((wet & 8) !== 0) {
          departure.image.retired = true;
          departure.image.credit.release();
          images.delete(key);
        } else departure.image.credit.shrink(wet >>> 4);
      }
      done(key, wet & 5);
    }
  }

  function currentLayout(key: number) {
    const image = backingOf(key);
    const leaving = departures.get(key);
    return image?.version === admissions.versionOf(key) && (!leaving || leaving.image !== image);
  }

  function sliceVersion(key: number) {
    const pages = images.get(key)?.credit.pages ?? 0;
    if (pages || backingOf(key)?.credit.pages || admissions.pendingBound(key) || admissions.boundOf(key)) return admissions.versionOf(key);
    return 0;
  }

  function groundOnly(key: number) {
    if (sliceVersion(key) !== 0) return false;
    admissions.take(key)?.credit.release();
    return true;
  }

  function coverWindow(keys: ReadonlySet<number>) {
    let spaces = 0;
    let unslotted = 0;
    let changed = false;
    const move = (key: number, owner: PageOwner) => {
      const slot = leases.at(key)?.slot;
      if (slot !== undefined) latestBeds.get(slot)?.image.credit.move(owner);
      images.get(key)?.credit.move(owner);
      lavaCredits.get(key)?.move(owner);
    };
    const windowBound = (key: number) => Math.max(admissions.boundOf(key), admissions.pendingBound(key), backingBound(key));
    const open = (key: number) => {
      const slot = leases.at(key);
      const version = sliceVersion(key);
      const bound = windowBound(key);
      if (spaces + bound > WINDOW_SPACES || (!slot && leases.free <= unslotted) || (version !== 0 && !currentLayout(key))) return false;
      // Every live tile already owns its lava page, including lava created after admission.
      if (!lavaCredits.has(key)) {
        const credit = pageLedger.reserve(1, 'window');
        if (!credit) return false;
        lavaCredits.set(key, credit);
      }
      move(key, 'window');
      spaces += bound;
      if (!slot) unslotted++;
      return true;
    };
    for (const key of live) {
      // Retained tiles already own their slots and pages. Edit admission covers both slice bounds.
      if (!leases.at(key)) unslotted++;
      if (keys.has(key)) {
        spaces += windowBound(key);
        continue;
      }
      live.delete(key);
      move(key, 'far');
      changed = true;
    }
    for (const key of keys) {
      if (live.has(key)) continue;
      if (open(key)) {
        live.add(key);
        changed = true;
      } else if (!footprint.has(key)) passiveArrivals++;
    }
    footprint.clear();
    for (const key of keys) footprint.add(key);
    if (changed) for (const bed of pendingBeds.values()) bed.image.credit.move(live.has(bed.key) ? 'window' : 'far');
    admissions.setWindow(live);
    return changed;
  }

  function prepareBed(key: number, slot: number, version: number, window = admissions.ownsWindow(key)) {
    const pending = latestBeds.get(slot);
    const leaving = departures.get(key);
    if (pending && pending.image !== leaving?.image && pending.image.version === version && !pending.image.retired) return undefined;
    if (freeReports.length === 0 && nextReport === BED_REPORTS) return undefined;
    const old = images.get(key);
    const grant = admissions.take(key);
    const bound = grant?.bound ?? admissions.boundOf(key);
    if (grant) admissions.rememberBound(key, bound);
    const reuse = !grant && !pending && old !== leaving?.image && old?.version === version;
    let image = old;
    if (!reuse) {
      const credit = grant?.credit ?? pageLedger.reserve(pagesFor(bound), window ? 'window' : 'far');
      if (!credit) {
        heldBeds++;
        return undefined;
      }
      image = { version, bound, credit, revision: grant?.revision ?? version };
    }
    const index = freeReports.pop() ?? nextReport++;
    const serial = ++bedSerial;
    const bed = { key, slot, index, serial, image: image!, reuse };
    pendingBeds.set(index, bed);
    let sameTile = pendingByTile.get(key);
    if (!sameTile) pendingByTile.set(key, (sameTile = new Set()));
    sameTile.add(bed);
    latestBeds.set(slot, bed);
    if (window && !reuse) layoutEpoch++;
    return { index, serial, reuse, pages: image!.credit.pages };
  }

  function receiveBeds(done: (key: number, status: number) => void) {
    const packet = statuses.take();
    if (!packet) return;
    for (const [index, bed] of pendingBeds) {
      const slot = bed.slot;
      const at = statusWords + bed.index * 2;
      if (packet[at] !== bed.serial) continue;
      const status = packet[at + 1]!;
      forgetBed(bed);
      if (latestBeds.get(slot) === bed) latestBeds.delete(slot);
      freeReports.push(index);
      const row = leases.at(bed.key);
      if (!row || row.slot !== slot) {
        if (!bed.reuse) returned.push(bed.image.credit);
        superseded++;
        continue;
      }
      if (status === BED_PUBLISHED) {
        if (!bed.reuse) {
          const previous = images.get(bed.key);
          if (previous) returned.push(previous.credit);
          if (!bed.image.retired) images.set(bed.key, bed.image);
        }
        published++;
      } else {
        if (!bed.reuse && (admissions.versionOf(bed.key) !== bed.image.version || !admissions.restore(bed.key, bed.image))) {
          bed.image.credit.release();
        }
        if (footprint.has(bed.key)) layoutEpoch++;
        deferred++;
      }
      done(bed.key, status);
    }
  }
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
      pool.$.geometry[slot] = 0;
    }),
  });
  function recordReleased(pass: TgpuComputePass) {
    if (!retired.size) return returned.length > 0;
    const count = retired.size;
    root.device.queue.writeBuffer(root.unwrap(releaseJobs), 0, Uint32Array.from(retired.keys()));
    releaseCount.write(count);
    release.with(pass).dispatchWorkgroups(Math.ceil(count / 64));
    for (const [slot, key] of retired) {
      leases.recycle(slot);
      const image = images.get(key);
      if (image) returned.push(image.credit);
      images.delete(key);
      if (!live.has(key)) {
        const lava = lavaCredits.get(key);
        if (lava) returned.push(lava);
        lavaCredits.delete(key);
      }
      latestBeds.delete(slot);
    }
    for (const [index, pending] of pendingBeds) {
      if (!retired.has(pending.slot)) continue;
      if (!pending.reuse) returned.push(pending.image.credit);
      freeReports.push(index);
      forgetBed(pending);
      superseded++;
    }
    retired.clear();
    return true;
  }
  const beds = root.createBuffer(d.arrayOf(d.f32, AWAKE * COLUMNS)).$usage('storage');
  const rims = root.createBuffer(d.arrayOf(d.vec2f, AWAKE * 4 * SIDE)).$usage('storage');
  const seas = root.createBuffer(d.arrayOf(d.u32, AWAKE)).$usage('storage');
  return {
    pools, beds, rims, seas, records, leases, leaseAt, uploadLeases, release, recordReleased,
    admissions, pageLedger, prepareBed, receiveBeds,
    live: live as ReadonlySet<number>,
    coverWindow, currentLayout, sliceVersion, groundOnly,
    publishedLayout: (key: number) => images.get(key)?.version === admissions.versionOf(key),
    get layoutEpoch() { return layoutEpoch; },
    get passiveArrivals() { return passiveArrivals; },
    get heldBeds() { return heldBeds; },
    get hasRetired() { return retired.size > 0 || returned.length > 0; },
    takeBeds: () => statuses.latest,
    creditRecycled() {
      for (const credit of returned) credit.release();
      returned.length = 0;
    },
    bedReceipts: {
      get published() { return published; },
      get deferred() { return deferred; },
      get superseded() { return superseded; },
      get pending() { return pendingBeds.size; },
    },
    get freeRecords() { return room.latest ?? RECORD_PAGES; },
    reserveEdit: admissions.reserveEdit,
    departed, receiveDepartures,
    captureRoom: (frame: Frame) => room.capture(frame),
    captureConfirmations(frame: Frame) {
      if (departures.size) confirmations.request();
      confirmations.capture(frame);
    },
    captureBeds(frame: Frame, changed: boolean) {
      if (changed || pendingBeds.size > 0) statuses.request();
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
