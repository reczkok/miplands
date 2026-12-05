import { d, tgpu } from 'typegpu';
import { Kind, woody } from './cells.ts';

/** A brick's side in cells, the step the volume moves by, so it always holds whole bricks. */
export const SIDE = 16;
export const SIDE_SHIFT = Math.log2(SIDE);
/** The order of a tile's sides in its flow and bed records. */
export const SIDE_OFFSETS = [[1, 0], [-1, 0], [0, 1], [0, -1]] as const;
export const SIDES = tgpu.const(d.arrayOf(d.vec2i, SIDE_OFFSETS.length), SIDE_OFFSETS.map(([x, z]) => d.vec2i(x, z)));
/** A brick's cells, x fastest, then z, then y. */
export const CELLS = SIDE * SIDE * SIDE;

/**
 * How a shape changes the cells it marks: all of them, only the solid ones, or only the air; or
 * all of them, and every cell over a column it marks at its top, as a crater open to the sky.
 */
export const Mode = { all: 0, coat: 1, fill: 2, open: 3 } as const;

/**
 * A rule says what a cell becomes from what the land put there: three answers of 5 bits, for air,
 * for a tree's kind and for anything else, from the lowest. An answer is a kind, or `LEAVE` for
 * the cell as it was.
 */
export const LEAVE = 31;
const answers = (air: number, wood: number, other: number) => air | (wood << 5) | (other << 10);
export const IDENTITY = answers(LEAVE, LEAVE, LEAVE);
const AIR = answers(Kind.air, Kind.air, Kind.air);

/** The rule a shape of `kind` lays as `mode` says; `open` lays `all` and opens the columns over it. */
export function ruleOf(kind: number, mode: number) {
  if (mode === Mode.coat) return answers(LEAVE, LEAVE, kind);
  if (mode === Mode.fill) return answers(kind, LEAVE, LEAVE);
  return answers(kind, kind, kind);
}

/** A rule's answer at `slot`: 0 for air, 1 for a tree's kind, 2 for anything else. */
const answerAt = (rule: number, slot: number) => {
  'use gpu';
  return (rule >>> (slot * 5)) & LEAVE;
};
const slotOf = (kind: number) => {
  'use gpu';
  if (kind === Kind.air) return d.u32(0);
  if (woody(kind)) return d.u32(1);
  return d.u32(2);
};
/** What a rule makes of a cell of `kind`: a kind, or `LEAVE`. */
export const answerOf = (rule: number, kind: number) => {
  'use gpu';
  return answerAt(rule, slotOf(kind));
};
/** Whether a rule tells a tree's cells from air, so that what grows there matters to it. */
export const tellsTrees = (rule: number) => {
  'use gpu';
  return answerAt(rule, d.u32(0)) !== answerAt(rule, d.u32(1));
};
export const applied = (rule: number, kind: number) => {
  'use gpu';
  const answer = answerOf(rule, kind);
  if (answer === LEAVE) return kind;
  return answer;
};

/** The one rule that does what `first` and then `then` do. */
export function compose(first: number, then: number) {
  let rule = 0;
  for (let c = 0; c < 3; c++) {
    const made = answerAt(first, c);
    const next = made === LEAVE ? answerAt(then, c) : answerOf(then, made);
    rule |= (next === LEAVE ? made : next) << (5 * c);
  }
  return rule;
}

const luts = new Map<number, Uint8Array>();
/** What each kind becomes under a rule, as a table to read a cell's byte through. */
export function lutOf(rule: number) {
  let lut = luts.get(rule);
  if (!lut) {
    lut = new Uint8Array(256);
    for (let kind = 0; kind < 256; kind++) lut[kind] = kind < 32 ? applied(rule, kind) : kind;
    luts.set(rule, lut);
  }
  return lut;
}

/**
 * The rules of a brick's cells. A brick of one rule holds it alone with a width of 0. Otherwise each
 * cell is an index of `width` bits, 1, 2, 4 or 8, into `palette`, packed into `words` with no index
 * across two of them; past 256 rules each cell holds its rule in 16 bits and the palette is empty.
 */
export interface Brick {
  width: number;
  palette: number[];
  words: Uint32Array;
  /** Changes with every write, so a copy kept elsewhere knows it is stale. */
  version: number;
}

/** A column of bricks over 16 × 16 columns at a fixed place, and the heights it is open from. */
export interface Tile {
  bricks: (Brick | undefined)[];
  /** Each column's height from which every cell is air before its bricks' rules, `CLOSED` where none is. */
  open: Uint16Array | undefined;
  /** Changes with every opening. */
  version: number;
  /** Changes with every rule laid in the tile and every opening. */
  edits: number;
}
export const CLOSED = 0xffff;

/** The bits a cell needs to tell `count` rules apart; 16 holds the rules themselves. */
const widthFor = (count: number) => (count <= 1 ? 0 : count <= 2 ? 1 : count <= 4 ? 2 : count <= 16 ? 4 : count <= 256 ? 8 : 16);

const indexAt = (words: Uint32Array, width: number, i: number) => {
  const at = i * width;
  return (words[at >>> 5]! >>> (at & 31)) & ((1 << width) - 1);
};
const indexTo = (words: Uint32Array, width: number, i: number, index: number) => {
  const at = i * width;
  const shift = at & 31;
  words[at >>> 5] = (words[at >>> 5]! & ~(((1 << width) - 1) << shift)) | (index << shift);
};

/** The rule of a brick's cell. */
export function ruleIn(brick: Brick, i: number) {
  if (brick.width === 0) return brick.palette[0]!;
  const index = indexAt(brick.words, brick.width, i);
  return brick.width === 16 ? index : brick.palette[index]!;
}

/** Packs a brick's cells again `width` bits each, through `index`, which maps an old index to a new one. */
function repack(brick: Brick, width: number, index: (old: number) => number) {
  const words = new Uint32Array((CELLS * width) / 32);
  for (let i = 0; i < CELLS; i++) indexTo(words, width, i, index(brick.width === 0 ? 0 : indexAt(brick.words, brick.width, i)));
  brick.words = words;
  brick.width = width;
}

/** Keeps only the rules a brick's cells use, once each, in as few bits a cell as they need. */
function settle(brick: Brick) {
  if (brick.width === 0) return;
  if (brick.width === 16) {
    const rules = new Map<number, number>();
    for (let i = 0; i < CELLS && rules.size <= 256; i++) {
      const rule = indexAt(brick.words, 16, i);
      if (!rules.has(rule)) rules.set(rule, rules.size);
    }
    if (rules.size > 256) return;
    brick.palette = [...rules.keys()];
    if (rules.size === 1) {
      brick.width = 0;
      brick.words = new Uint32Array(0);
    } else repack(brick, widthFor(rules.size), (old) => rules.get(old)!);
    return;
  }
  // Each index as the first with its rule, and how many cells use it
  const first = brick.palette.map((rule) => brick.palette.indexOf(rule));
  const used = new Int32Array(brick.palette.length);
  for (let i = 0; i < CELLS; i++) used[first[indexAt(brick.words, brick.width, i)]!]!++;
  const kept: number[] = [];
  const moved = new Int32Array(brick.palette.length);
  brick.palette.forEach((rule, index) => {
    if (used[index]) moved[index] = kept.push(rule) - 1;
  });
  const width = widthFor(kept.length);
  if (kept.length === brick.palette.length && width === brick.width) return;
  brick.palette = kept;
  if (width === 0) {
    brick.width = 0;
    brick.words = new Uint32Array(0);
  } else repack(brick, width, (old) => moved[first[old]!]!);
}

/** A copy of a brick, which laying never changes, or undefined for none. */
export const copyOf = (brick: Brick | undefined): Brick | undefined =>
  brick && { width: brick.width, palette: [...brick.palette], words: brick.words.slice(), version: 0 };

const REACH = 1 << 16;
/** A tile's key from its place in bricks along x and z. */
export const tileKey = (bx: number, bz: number) => (bx + REACH) * 2 * REACH + bz + REACH;
/** A tile's place in bricks along x and z from its key. */
export function placeOf(key: number, into: [number, number] = [0, 0]): readonly [number, number] {
  into[0] = Math.floor(key / (2 * REACH)) - REACH;
  into[1] = (key % (2 * REACH)) - REACH;
  return into;
}

/** Why the land changed: a command of the player's, or what the world did on its own. */
export type Cause = 'place' | 'dig' | 'tick' | 'charge' | 'reaction' | 'fell' | 'sweep' | 'undo' | 'redo';

/** Who changes the bricks, which every delta of theirs carries: why, the command, and the stroke it is a tick of, 0 for none. */
export interface Source {
  readonly cause: Cause;
  readonly edit: number;
  readonly stroke: number;
}

/**
 * One change to the brick store, at the next world revision: the cells of a brick whose rule
 * changed, by their place in it, with their rules before and after; the rule `lay` laid over them,
 * undefined where `assign` set them; how the change was laid, a cell, a shape or set outright; and
 * for an opening, `by` -1, the tile's open heights before and after.
 */
export interface Delta extends Source {
  readonly revision: number;
  readonly bx: number;
  readonly by: number;
  readonly bz: number;
  readonly op: number | undefined;
  readonly laid: 'cell' | 'shape' | 'assign';
  readonly cells: Uint16Array;
  readonly before: Uint16Array;
  readonly after: Uint16Array;
  readonly opened?: { readonly before: Uint16Array; readonly after: Uint16Array };
}

/** A reader of the journal: each revision once, whole, in order, from the one after it began. */
export interface Cursor {
  /** The revision it has read up to. */
  readonly revision: number;
  /** Whether a revision waits for it. */
  readonly pending: boolean;
  /** Hands `visit` each revision waiting, its deltas in order; one it returns false for stays, with those after it, for the next call. */
  take(visit: (deltas: readonly Delta[]) => boolean | void): void;
  /** Stops reading, so the journal no longer keeps deltas for it. */
  close(): void;
}

/** A world box of cells, from the least corner up to, not including, the greatest. */
export type Box = readonly [x0: number, y0: number, z0: number, x1: number, y1: number, z1: number];

/** The world box a delta changed: its brick, or for an opening its tile's columns from the lowest height opened. */
export function boxOf(delta: Delta): Box {
  const [x0, z0] = [delta.bx * SIDE, delta.bz * SIDE];
  if (!delta.opened) return [x0, delta.by * SIDE, z0, x0 + SIDE, (delta.by + 1) * SIDE, z0 + SIDE];
  let low = CLOSED;
  for (let column = 0; column < SIDE * SIDE; column++) low = Math.min(low, delta.opened.after[column]!);
  return [x0, low, z0, x0 + SIDE, CLOSED, z0 + SIDE];
}

/** Whether two boxes share a cell. */
export const meets = (a: Box, b: Box) => a[0] < b[3] && b[0] < a[3] && a[1] < b[4] && b[1] < a[4] && a[2] < b[5] && b[2] < a[5];

/** A brick an edit would leave at a place, a copy, or undefined where it would hold no rule. */
export type BrickReplacement = readonly [bx: number, by: number, bz: number, next: Brick | undefined];
/** The heights a tile an edit opens would be open from, a copy, as `reopen` sets them. */
export type OpeningReplacement = readonly [bx: number, bz: number, open: Uint16Array];
/** A point-in-time copy of all committed bricks and openings, for device-loss recovery. */
export interface Snapshot {
  readonly bricks: readonly BrickReplacement[];
  readonly openings: readonly OpeningReplacement[];
}

/** A brick's key among the bricks of every tile, for `by` from -1, a tile's opening, up. */
export const brickKey = (bx: number, by: number, bz: number) => (tileKey(bx, bz) * 256 + by + 1);

/**
 * The cells of a brick, by their place in it, as a bit each, whose every rule laid over them the
 * journal hears, even one that leaves them as they are; or undefined for none.
 */
export type KeptCells = (bx: number, by: number, bz: number) => Uint32Array | undefined;

/** Changes made by no one in particular, as tests and tools make them. */
export const NOBODY: Source = { cause: 'place', edit: 0, stroke: 0 };

/**
 * The journal of the brick store's changes: each revision's deltas, kept until every reader has
 * taken them.
 */
function journalOf() {
  let revision = 0;
  /** The revisions kept, oldest first, each one's deltas. */
  const kept: Delta[][] = [];
  const readers = new Set<{ at: number }>();
  /** Drops the revisions every reader took. */
  function trim() {
    let least = revision;
    for (const reader of readers) least = Math.min(least, reader.at);
    const first = kept[0]?.[0]!.revision ?? revision + 1;
    if (least >= first) kept.splice(0, least - first + 1);
  }
  return {
    get revision() {
      return revision;
    },
    /** Publishes changes as the next revision, which they make together. */
    publish(deltas: readonly Omit<Delta, 'revision'>[]) {
      const at = ++revision;
      if (readers.size > 0) kept.push(deltas.map((delta) => ({ ...delta, revision: at })));
    },
    /** A reader that takes the revisions from now on. */
    reader(): Cursor {
      const reader = { at: revision };
      readers.add(reader);
      return {
        get revision() {
          return reader.at;
        },
        get pending() {
          return reader.at < revision;
        },
        take(visit) {
          const first = kept[0]?.[0]!.revision ?? revision + 1;
          for (let n = reader.at + 1 - first; n < kept.length; n++) {
            if (visit(kept[n]!) === false) break;
            reader.at = kept[n]![0]!.revision;
          }
          trim();
        },
        close() {
          readers.delete(reader);
          trim();
        },
      };
    },
  };
}

/**
 * Creates the store of the land's edits: bricks of 16 cells a side at fixed places, whose cells
 * hold rules for what to make of the land generated there, kept by tile.
 */
export function create() {
  const tiles = new Map<number, Tile>();
  const journal = journalOf();
  /** The revision each brick, and each tile's opening, last changed at. */
  const changedAt = new Map<number, number>();
  /** A delta's cells and rules as `lay` and `assign` find them, before they are copied out. */
  const changedCells = new Uint16Array(CELLS);
  const before = new Uint16Array(CELLS);
  const after = new Uint16Array(CELLS);
  let kept: KeptCells | undefined;

  /** The tile at a place, made if it is new, and taken as changed. */
  function touch(bx: number, bz: number) {
    const key = tileKey(bx, bz);
    let tile = tiles.get(key);
    if (!tile) tiles.set(key, (tile = { bricks: [], open: undefined, version: 0, edits: 0 }));
    tile.edits++;
    return tile;
  }

  /** Publishes the first `count` cells `changedCells`, `before` and `after` hold as a delta of a brick, which `changed` says it changed. */
  function publish(source: Source, bx: number, by: number, bz: number, count: number, op: number | undefined, laid: Delta['laid'], changed = true) {
    if (changed) changedAt.set(brickKey(bx, by, bz), journal.revision + 1);
    journal.publish([{ ...source, bx, by, bz, op, laid, cells: changedCells.slice(0, count), before: before.slice(0, count), after: after.slice(0, count) }]);
  }

  /**
   * Lays `rule` over the rules of `count` cells of a brick, listed by their place in it, so each
   * holds the one rule that does what it held and then `rule`.
   */
  function lay(bx: number, by: number, bz: number, cells: Uint16Array, count: number, rule: number, source: Source = NOBODY, laid: Delta['laid'] = 'shape') {
    if (count === 0) return;
    const held = tiles.get(tileKey(bx, bz))?.bricks[by];
    const keeps = kept?.(bx, by, bz);
    // The cells whose rule the laying changes, or which are kept, with their rules before and after
    let [changes, changed] = [0, 0];
    let [was, now] = [-1, -1];
    for (let n = 0; n < count; n++) {
      const cell = cells[n]!;
      const rule0 = held ? ruleIn(held, cell) : IDENTITY;
      if (rule0 !== was) [was, now] = [rule0, compose(rule0, rule)];
      if (now === rule0 && !(keeps && (keeps[cell >> 5]! >>> (cell & 31)) & 1)) continue;
      if (now !== rule0) changed++;
      changedCells[changes] = cell;
      before[changes] = rule0;
      after[changes++] = now;
    }
    if (changes === 0) return;
    if (changed === 0) return publish(source, bx, by, bz, changes, rule, laid, false);
    const tile = touch(bx, bz);
    const brick = tile.bricks[by] ?? { width: 0, palette: [IDENTITY], words: new Uint32Array(0), version: 0 };
    tile.bricks[by] = brick;
    brick.version++;
    if (count === CELLS && brick.width !== 16) {
      brick.palette = brick.palette.map((was) => compose(was, rule));
    } else if (brick.width !== 16) {
      // What each rule held becomes, as an index into the palette grown to hold them
      const palette = [...brick.palette];
      const becomes = brick.palette.map((was) => {
        const now = compose(was, rule);
        const at = palette.indexOf(now);
        return at < 0 ? palette.push(now) - 1 : at;
      });
      const width = Math.max(1, widthFor(palette.length));
      if (width === 16) {
        repack(brick, 16, (old) => brick.palette[old]!);
        brick.palette = [];
      } else {
        if (width !== brick.width) repack(brick, width, (old) => old);
        brick.palette = palette;
        for (let n = 0; n < count; n++) indexTo(brick.words, width, cells[n]!, becomes[indexAt(brick.words, width, cells[n]!)]!);
      }
    }
    if (brick.width === 16) {
      const made = new Map<number, number>();
      for (let n = 0; n < count; n++) {
        const was = indexAt(brick.words, 16, cells[n]!);
        let now = made.get(was);
        if (now === undefined) made.set(was, (now = compose(was, rule)));
        indexTo(brick.words, 16, cells[n]!, now);
      }
    }
    settle(brick);
    if (brick.width === 0 && brick.palette[0] === IDENTITY) delete tile.bricks[by];
    publish(source, bx, by, bz, changes, rule, laid);
  }

  /** Sets `count` cells of a brick, listed by their place in it, to the rules `rules` gives in the same order. */
  function assign(bx: number, by: number, bz: number, cells: Uint16Array, rules: Uint16Array, count: number, source: Source = NOBODY) {
    const held = tiles.get(tileKey(bx, bz))?.bricks[by];
    let changes = 0;
    for (let n = 0; n < count; n++) {
      const rule0 = held ? ruleIn(held, cells[n]!) : IDENTITY;
      if (rule0 === rules[n]) continue;
      changedCells[changes] = cells[n]!;
      before[changes] = rule0;
      after[changes++] = rules[n]!;
    }
    if (changes === 0) return;
    const tile = touch(bx, bz);
    const brick = tile.bricks[by] ?? { width: 0, palette: [IDENTITY], words: new Uint32Array(0), version: 0 };
    tile.bricks[by] = brick;
    brick.version++;
    const palette = brick.palette;
    if (brick.width !== 16) repack(brick, 16, (old) => palette[old]!);
    brick.palette = [];
    for (let n = 0; n < changes; n++) indexTo(brick.words, 16, changedCells[n]!, after[n]!);
    settle(brick);
    if (brick.width === 0 && brick.palette[0] === IDENTITY) delete tile.bricks[by];
    publish(source, bx, by, bz, changes, undefined, 'assign');
  }

  const scratch = new Uint16Array(CELLS);
  const rules = new Uint16Array(CELLS);

  return {
    tiles: tiles as ReadonlyMap<number, Tile>,
    lay,
    assign,
    tile: (bx: number, bz: number) => tiles.get(tileKey(bx, bz)),
    brick: (bx: number, by: number, bz: number) => tiles.get(tileKey(bx, bz))?.bricks[by],
    /** The last revision published. */
    get revision() {
      return journal.revision;
    },
    /** A reader of the deltas published from now on. */
    reader: journal.reader,
    /** The revision a brick, or with `by` -1 a tile's opening, last changed at, 0 for never. */
    changedAt: (bx: number, by: number, bz: number) => changedAt.get(brickKey(bx, by, bz)) ?? 0,

    /** The cells whose every rule laid the journal hears, as `keep` was last given them. */
    get kept() {
      return kept;
    },
    /** Has the journal hear every rule laid over the cells `cells` gives, even one that leaves them as they are, as a history that may take them back needs. */
    keep(cells: KeptCells | undefined) {
      kept = cells;
    },

    /** Puts a copy of a brick and of its tile's opening at a place without a change to the journal, as a draft takes them before laying over them. */
    seed(bx: number, by: number, bz: number, brick: Brick | undefined, open: Uint16Array | undefined) {
      const key = tileKey(bx, bz);
      let tile = tiles.get(key);
      if (!tile) tiles.set(key, (tile = { bricks: [], open: open?.slice(), version: 0, edits: 0 }));
      if (brick) tile.bricks[by] = copyOf(brick);
    },

    /** Puts a copy of `brick` at a place in place of the brick there, or takes that one away. */
    replace(bx: number, by: number, bz: number, brick: Brick | undefined, source: Source = NOBODY) {
      for (let i = 0; i < CELLS; i++) {
        scratch[i] = i;
        rules[i] = brick ? ruleIn(brick, i) : IDENTITY;
      }
      assign(bx, by, bz, scratch, rules, CELLS, source);
    },

    /** The rule a cell's brick holds for it, without the column's opening. */
    ruleAt(x: number, y: number, z: number) {
      const [bx, by, bz] = [Math.floor(x / SIDE), Math.floor(y / SIDE), Math.floor(z / SIDE)];
      const brick = tiles.get(tileKey(bx, bz))?.bricks[by];
      return brick ? ruleIn(brick, x - bx * SIDE + SIDE * (z - bz * SIDE + SIDE * (y - by * SIDE))) : IDENTITY;
    },

    /**
     * Opens a tile's columns to the sky from the heights `from` gives, `CLOSED` for a column left
     * as it was: every cell from there up becomes air before the rules over it, and the rules laid
     * there before take air over them, so only what is laid later stands in the open air.
     */
    open(bx: number, bz: number, from: Uint16Array, source: Source = NOBODY) {
      const was = tiles.get(tileKey(bx, bz))?.open;
      const opened = was ? was.slice() : new Uint16Array(SIDE * SIDE).fill(CLOSED);
      for (let column = 0; column < SIDE * SIDE; column++) opened[column] = Math.min(opened[column]!, from[column]!);
      const tile = touch(bx, bz);
      if (!was || opened.some((height, column) => height !== was[column])) {
        tile.open = opened;
        tile.version++;
        changedAt.set(brickKey(bx, -1, bz), journal.revision + 1);
        journal.publish([{ ...source, bx, by: -1, bz, op: AIR, laid: 'shape', cells: new Uint16Array(0), before: new Uint16Array(0), after: new Uint16Array(0), opened: { before: was ?? new Uint16Array(SIDE * SIDE).fill(CLOSED), after: opened.slice() } }]);
      }
      tile.bricks.forEach((_, by) => {
        let count = 0;
        for (let column = 0; column < SIDE * SIDE; column++) {
          for (let y = Math.max(from[column]!, by * SIDE); y < (by + 1) * SIDE; y++) scratch[count++] = column + SIDE * SIDE * (y - by * SIDE);
        }
        lay(bx, by, bz, scratch, count, AIR, source);
      });
    },

    /**
     * Puts in an edit staged elsewhere whole, as one revision: its bricks in place of those at
     * their places, or none for undefined, and its tiles' openings, which `deltas`, the changes
     * that made them from the bricks here, tell the readers of.
     */
    install(deltas: readonly Delta[], bricks: readonly BrickReplacement[], openings: readonly OpeningReplacement[]) {
      if (deltas.length === 0) return;
      const at = journal.revision + 1;
      for (const [bx, by, bz, brick] of bricks) {
        const tile = touch(bx, bz);
        if (brick) {
          brick.version = (tile.bricks[by]?.version ?? 0) + 1;
          tile.bricks[by] = brick;
        } else delete tile.bricks[by];
        changedAt.set(brickKey(bx, by, bz), at);
      }
      for (const [bx, bz, open] of openings) {
        const tile = touch(bx, bz);
        tile.open = open;
        tile.version++;
        changedAt.set(brickKey(bx, -1, bz), at);
      }
      journal.publish(deltas.map(({ revision: _, ...delta }) => delta));
    },

    /** Opens a tile's columns to exactly the heights `to` gives, as a replay of an opening does. */
    reopen(bx: number, bz: number, to: Uint16Array) {
      const tile = touch(bx, bz);
      tile.open = to.slice();
      tile.version++;
    },

    /** A copy of every committed brick and opening, for replaying edits after a lost GPU device. */
    snapshot(): Snapshot {
      const bricks: BrickReplacement[] = [];
      const openings: OpeningReplacement[] = [];
      for (const [key, tile] of tiles) {
        const [bx, bz] = placeOf(key);
        if (tile.open) openings.push([bx, bz, tile.open.slice()]);
        tile.bricks.forEach((brick, by) => {
          if (brick) bricks.push([bx, by, bz, copyOf(brick)!]);
        });
      }
      return { bricks, openings };
    },

    /** The bricks kept, by kind, and the bytes they take. */
    sizes() {
      const sizes = { tiles: tiles.size, open: 0, one: 0, mixed: 0, palettes: 0, bytes: 0 };
      for (const tile of tiles.values()) {
        if (tile.open) sizes.open++;
        sizes.bytes += tile.open?.byteLength ?? 0;
        for (const brick of tile.bricks) {
          if (!brick) continue;
          if (brick.width === 0) sizes.one++;
          else sizes.mixed++;
          sizes.palettes += brick.width === 0 ? 0 : brick.palette.length;
          sizes.bytes += brick.words.byteLength + brick.palette.length * 2;
        }
      }
      return sizes;
    },
  };
}
