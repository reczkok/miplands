import { type d } from 'typegpu';
import { placeOf, SIDE, tileKey } from '../../world/bricks.ts';
import { type Editor, LEVELS, SPAN, STRIP } from '../terrain.ts';
import { type Lay } from './schema.ts';

type Counts = Parameters<Editor['upload']>[6];

/** The tiles indexed by chunk of `CHUNK` tiles a side, to find those in a strip without passing over the rest. */
const CHUNK = 8;
/**
 * The first level whose cell covers four tiles: from it, levels lay the edits of a stamp going in
 * over many frames once, as it ends or after `HELD` frames, rather than again each frame.
 */
const COARSE = 5;
const HELD = 30;

const keyOf = (place: Lay) => tileKey(place.x / SIDE, place.z / SIDE) * LEVELS + place.level;
const empty = () => [Infinity, Infinity, -Infinity, -Infinity];

/**
 * Where the editor lays derived columns over the levels' maps, on the CPU: the tiles with edits or
 * water of their own, and each frame's places to lay over them, with those that found no room
 * waiting for the next frame.
 */
export function create() {
  const chunks = new Map<number, number[]>();
  const chunked = new Set<number>();
  const tileAt: [number, number] = [0, 0];
  /** This frame's places by tile and level, and those that wait for the next. */
  const places = new Map<number, Lay>();
  let waiting: Lay[] = [];
  /** The columns edited since the levels from `COARSE` last laid, the frame the first was, and the frame now. */
  const unlaid = empty();
  let heldSince = Infinity;
  let frame = 0;

  /** Indexes a tile for `within`. */
  function index(key: number) {
    if (chunked.has(key)) return;
    chunked.add(key);
    const [bx, bz] = placeOf(key);
    const chunk = tileKey(Math.floor(bx / CHUNK), Math.floor(bz / CHUNK));
    if (!chunks.has(chunk)) chunks.set(chunk, []);
    chunks.get(chunk)!.push(key);
  }
  /** The tiles indexed from `x0, z0` up to `x1, z1` in columns, by key. */
  function within(x0: number, z0: number, x1: number, z1: number, visit: (key: number, bx: number, bz: number) => void) {
    const reach = CHUNK * SIDE;
    for (let cz = Math.floor(z0 / reach); cz * reach < z1; cz++) {
      for (let cx = Math.floor(x0 / reach); cx * reach < x1; cx++) {
        const chunk = chunks.get(tileKey(cx, cz));
        if (!chunk) continue;
        for (const key of chunk) {
          placeOf(key, tileAt);
          const [bx, bz] = tileAt;
          if (bx * SIDE < x1 && bz * SIDE < z1 && (bx + 1) * SIDE > x0 && (bz + 1) * SIDE > z0) visit(key, bx, bz);
        }
      }
    }
  }
  /** Lays the tile at `bx, bz` over `level`'s map, the cell covering it where cells are wider; its water alone where `water`. */
  function add(level: number, bx: number, bz: number, water = false) {
    const side = Math.max(SIDE, 1 << level);
    const [x, z] = [Math.floor((bx * SIDE) / side) * side, Math.floor((bz * SIDE) / side) * side];
    const key = tileKey(x / SIDE, z / SIDE) * LEVELS + level;
    places.set(key, { level, x, z, water: water && (places.get(key)?.water ?? true) });
  }

  return {
    index,
    within,
    add,

    /** Whether places wait for the next frame. */
    get pending() {
      return waiting.length > 0;
    },

    /** Starts a frame's places: every level of the tiles in `keys`, then those that waited. */
    begin(keys: Iterable<number>) {
      frame++;
      places.clear();
      for (const key of keys) for (let level = 0; level < LEVELS; level++) add(level, ...placeOf(key));
      for (const place of waiting) places.set(keyOf(place), place);
    },

    /** Each level that `moved` fills its map anew, but for the columns it keeps. */
    moved(origins: readonly d.v4i[], kept: readonly d.v4i[], moved: number) {
      for (let level = 0; level < LEVELS; level++) {
        if (((moved >> level) & 1) === 0) continue;
        const [origin, keep] = [origins[level]!, kept[level]!];
        const [x0, z0] = [origin.x, origin.y];
        const [x1, z1] = [x0 + (SPAN << level), z0 + (SPAN << level)];
        const visit = (_key: number, bx: number, bz: number) => add(level, bx, bz);
        if (keep.x >= keep.z) {
          within(x0, z0, x1, z1, visit);
          continue;
        }
        // The strips around the columns it keeps
        const [k0, k1] = [x0 + (keep.x << level), x0 + (keep.z << level)];
        const [l0, l1] = [z0 + (keep.y << level), z0 + (keep.w << level)];
        within(x0, z0, x1, l0, visit);
        within(x0, l1, x1, z1, visit);
        within(x0, l0, k0, l1, visit);
        within(k1, l0, x1, l1, visit);
      }
    },

    /**
     * Lays the tiles about the `edited` ones again: each level's over the columns that fill again
     * around them, with one more each way for shaping, which it sets in `redone`. The levels from
     * `COARSE` hold the edits while blocks are `working` on a stamp, up to `HELD` frames. Returns
     * how many places it added, and whether it holds edits back.
     */
    redo(edited: readonly number[], origins: readonly d.v4i[], redone: d.v4i[], working: boolean) {
      const changed = empty();
      for (const key of edited) {
        const [bx, bz] = placeOf(key);
        index(key);
        changed.splice(0, 4, Math.min(changed[0]!, bx * SIDE), Math.min(changed[1]!, bz * SIDE), Math.max(changed[2]!, (bx + 1) * SIDE), Math.max(changed[3]!, (bz + 1) * SIDE));
      }
      if (changed[0]! < changed[2]!) {
        unlaid.splice(0, 4, Math.min(unlaid[0]!, changed[0]!), Math.min(unlaid[1]!, changed[1]!), Math.max(unlaid[2]!, changed[2]!), Math.max(unlaid[3]!, changed[3]!));
        heldSince = Math.min(heldSince, frame);
      }
      const holding = working && frame - heldSince < HELD;
      const coarse = holding ? empty() : unlaid.splice(0, 4, ...empty());
      if (!holding) heldSince = Infinity;
      let changes = 0;
      for (let level = 0; level < LEVELS; level++) {
        const [origin, redo] = [origins[level]!, redone[level]!];
        const cellOf = (along: number, from: number, round: (n: number) => number, out: number) => Math.min(Math.max(round((along - from) / (1 << level)) + out, 0), SPAN);
        const rect = level < COARSE ? changed : coarse;
        redo.x = cellOf(rect[0]!, origin.x, Math.floor, -1);
        redo.y = cellOf(rect[1]!, origin.y, Math.floor, -1);
        redo.z = cellOf(rect[2]!, origin.x, Math.ceil, 1);
        redo.w = cellOf(rect[3]!, origin.y, Math.ceil, 1);
        if (!(redo.x < redo.z && redo.y < redo.w)) {
          redo.x = redo.y = redo.z = redo.w = 0;
          continue;
        }
        within(origin.x + (redo.x << level), origin.y + (redo.y << level), origin.x + (redo.z << level), origin.y + (redo.w << level), (_key, bx, bz) => {
          add(level, bx, bz);
          changes++;
        });
      }
      return { changes, holding };
    },

    /** Leaves every place for the next frame. */
    defer() {
      waiting = [...places.values()];
    },

    /** Hands each place to `enter`, which takes it as a job or refuses it; those refused wait. */
    plan(enter: (place: Lay) => boolean) {
      waiting = [];
      for (const place of places.values()) if (!enter(place)) waiting.push(place);
    },

    /** Leaves `lays` for the next frame. */
    wait(lays: readonly Lay[]) {
      waiting.push(...lays);
    },

    /** Lays the indexed tiles within the world's cells `x0, z0` to `x1, z1` over `level`'s map again at the next upload. */
    relay(level: number, x0: number, z0: number, x1: number, z1: number) {
      const side = Math.max(SIDE, 1 << level);
      within(x0, z0, x1, z1, (_key, bx, bz) => {
        const [x, z] = [Math.floor((bx * SIDE) / side) * side, Math.floor((bz * SIDE) / side) * side];
        waiting.push({ level, x, z, water: false });
      });
    },

    /**
     * Writes into `counts` what `lays` and the levels' `redone` columns changed: the levels laid,
     * each level's strips of rows whose words change, with two more rows each way, which the far
     * water's lists read about a cell, and the cells the land's lays laid, for the faces over them.
     */
    report(lays: readonly Lay[], origins: readonly d.v4i[], redone: readonly d.v4i[], counts: Counts) {
      counts.laid = lays.reduce((bits, lay) => bits | (1 << lay.level), 0);
      const strips = (level: number, from: number, to: number) => {
        const [first, last] = [Math.max(from - 2, 0) / STRIP, Math.min(to + 2, SPAN) / STRIP].map(Math.floor) as [number, number];
        for (let strip = first; strip <= Math.min(last, SPAN / STRIP - 1); strip++) counts.strips[level]! |= 1 << strip;
      };
      counts.strips.fill(0);
      counts.touched.fill(0);
      for (const lay of lays) {
        if (lay.water) continue;
        const [origin, level] = [origins[lay.level]!, lay.level];
        const across = Math.max(SIDE >> level, 1);
        const [cx, cz] = [Math.floor((lay.x - origin.x) / (1 << level)), Math.floor((lay.z - origin.y) / (1 << level))];
        const at = level * 4;
        const rect = counts.touched;
        const none = rect[at]! >= rect[at + 2]!;
        rect[at] = none ? cx : Math.min(rect[at]!, cx);
        rect[at + 1] = none ? cz : Math.min(rect[at + 1]!, cz);
        rect[at + 2] = none ? cx + across : Math.max(rect[at + 2]!, cx + across);
        rect[at + 3] = none ? cz + across : Math.max(rect[at + 3]!, cz + across);
      }
      for (const lay of lays) strips(lay.level, Math.floor((lay.z - origins[lay.level]!.y) / (1 << lay.level)), Math.ceil((lay.z + SIDE - origins[lay.level]!.y) / (1 << lay.level)));
      redone.forEach((redo, level) => {
        if (redo.y < redo.w) strips(level, redo.y, redo.w);
      });
    },
  };
}
