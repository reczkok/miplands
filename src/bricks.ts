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

/** The answers for air, a tree's kind and other kinds start at bits 0, 5 and 10. */
const shiftOf = (kind: number) => {
  'use gpu';
  if (kind === Kind.air) return d.u32(0);
  if (woody(kind)) return d.u32(5);
  return d.u32(10);
};
export const answerOf = (rule: number, kind: number) => {
  'use gpu';
  return (rule >>> shiftOf(kind)) & LEAVE;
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
    const made = (first >>> (5 * c)) & LEAVE;
    const next = made === LEAVE ? (then >>> (5 * c)) & LEAVE : answerOf(then, made);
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
function ruleIn(brick: Brick, i: number) {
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

/**
 * Creates the store of the land's edits: bricks of 16 cells a side at fixed places, whose cells
 * hold rules for what to make of the land generated there, kept by tile.
 */
export function create() {
  const tiles = new Map<number, Tile>();
  /** The tiles changed since the last call to `changes`, by key. */
  const changed = new Set<number>();

  /** The tile at a place, made if it is new, and taken as changed. */
  function touch(bx: number, bz: number) {
    const key = tileKey(bx, bz);
    let tile = tiles.get(key);
    if (!tile) tiles.set(key, (tile = { bricks: [], open: undefined, version: 0, edits: 0 }));
    tile.edits++;
    changed.add(key);
    return tile;
  }

  /**
   * Lays `rule` over the rules of `count` cells of a brick, listed by their place in it, so each
   * holds the one rule that does what it held and then `rule`.
   */
  function lay(bx: number, by: number, bz: number, cells: Uint16Array, count: number, rule: number) {
    if (count === 0) return;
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
  }

  const scratch = new Uint16Array(CELLS);

  return {
    tiles: tiles as ReadonlyMap<number, Tile>,
    lay,
    tile: (bx: number, bz: number) => tiles.get(tileKey(bx, bz)),
    brick: (bx: number, by: number, bz: number) => tiles.get(tileKey(bx, bz))?.bricks[by],

    /** Puts a copy of `brick` at a place in place of the brick there, or takes that one away. */
    replace(bx: number, by: number, bz: number, brick: Brick | undefined) {
      const tile = touch(bx, bz);
      if (brick) tile.bricks[by] = copyOf(brick);
      else delete tile.bricks[by];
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
    open(bx: number, bz: number, from: Uint16Array) {
      const tile = touch(bx, bz);
      tile.open ??= new Uint16Array(SIDE * SIDE).fill(CLOSED);
      for (let column = 0; column < SIDE * SIDE; column++) tile.open[column] = Math.min(tile.open[column]!, from[column]!);
      tile.version++;
      tile.bricks.forEach((_, by) => {
        let count = 0;
        for (let column = 0; column < SIDE * SIDE; column++) {
          for (let y = Math.max(from[column]!, by * SIDE); y < (by + 1) * SIDE; y++) scratch[count++] = column + SIDE * SIDE * (y - by * SIDE);
        }
        lay(bx, by, bz, scratch, count, AIR);
      });
    },

    /** The keys of the tiles changed since the last call. */
    changes() {
      const keys = [...changed];
      changed.clear();
      return keys;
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
