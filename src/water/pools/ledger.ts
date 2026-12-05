import type { EditAdmission, EditDraft } from '../../world/blocks.ts';
import { placeOf, SIDE, type Tile, tileKey } from '../../world/bricks.ts';
import { intervalBound, type KnownVoxels } from './bound.ts';
import type { Leases } from './leases.ts';
import { pagesFor, RECORD_PAGES, WINDOW_PAGES, WINDOW_SPACES } from './schema.ts';

export type PageOwner = 'window' | 'far';

/**
 * The CPU's count of the record pages promised to tiles. The window's tiles may use every page;
 * the rest leave the window's full share free, `WINDOW_PAGES` less what it already holds.
 */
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
export type PageLedger = ReturnType<typeof createPageLedger>;
export type PageCredit = NonNullable<ReturnType<PageLedger['reserve']>>;

/** Pages paid for a tile's layout at an edit's `revision`, sized for its interval `bound`. */
export type LayoutCredit = { revision: number; bound: number; credit: PageCredit };

/**
 * Admits edits against the window's spaces, the free slots and the record pages: an edit is
 * granted only when every tile it changes can hold both its old and new layout until the new one
 * is laid. `backingBound` is the bound of what a tile's slot holds or is being laid with.
 */
export function admissionsOver(pageLedger: PageLedger, leases: Leases, backingBound: (key: number) => number) {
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
export type Admissions = ReturnType<typeof admissionsOver>;
