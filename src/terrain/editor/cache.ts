import { d, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { type Blocks } from '../../world/blocks.ts';
import { applied, type Brick, IDENTITY, SIDE, SIDE_SHIFT, type Tile } from '../../world/bricks.ts';
import { Kind, kindInWord, STOREYS, VOLUME, withKindInWord } from '../../world/cells.ts';
import { type Context, SHUT } from './schema.ts';

/** Words of voxels the cells set in a frame can patch at once. */
const EDITS = 1 << 17;
/** Words of four voxels along the volume's x. */
const ROW = VOLUME / 4;
/** Words of the GPU's cache of bricks and openings: 16 MiB, four times the most the volume's bricks take. */
export const CACHE = 1 << 22;
/** The volume's bricks along x and z, and up. */
const ACROSS = VOLUME / SIDE;
const UP = STOREYS / SIDE;
/** Words of a tile's opening in the cache: two heights a word. */
const OPENING = (SIDE * SIDE) / 2;
/** Words of a brick's cells a bit each. */
const PLANE = (SIDE * SIDE * SIDE) / 32;
/** Words of a brick of `width` bits a cell in the cache: its cells, then room for a palette that width can index, two rules a word. */
const wordsOf = (width: number) => PLANE * width + (width === 16 ? 0 : 1 << (width - 1));

/** Bytes of a word of voxels to keep, and the kinds to put in the others. */
const Edit = d.struct({ word: d.u32, keep: d.u32, kinds: d.u32 });
/**
 * The volume's bricks, x fastest, then z, then up: the rule of a brick of one rule with a width of
 * 0, else its first word in the cache and its width; and each column of bricks' opening's first
 * word in the cache, or `SHUT`.
 */
const Table = d.struct({ bricks: d.arrayOf(d.vec2u, ACROSS * ACROSS * UP), opens: d.arrayOf(d.u32, ACROSS * ACROSS) });
const OPENS = d.memoryLayoutOf(Table, (table) => table.opens).offset / 4;

/** Where a brick or a tile's opening lies in the cache, as which version, in which of its lives. */
interface Held {
  at: number;
  words: number;
  version: number;
  life: number;
}

/**
 * The GPU's cache of the bricks the volume and the tiles being derived need, from which a table
 * for the volume and each derive job read, and the kernels that put the bricks and the cells set
 * since into the volume. A brick changed on the CPU is copied again the next time it is needed,
 * its old place freed for one of its size. When a frame's bricks no longer fit, the cache starts a
 * new life: every place is free, and only the bricks the frame needs are copied in again. Its
 * words must hold the bricks of any one place of the volume.
 */
export function create(root: TgpuRoot, blocks: Blocks, { where, cells }: Context, size: number) {
  const edits = root.createBuffer(d.arrayOf(Edit, EDITS)).$usage('storage');
  const cache = root.createBuffer(d.arrayOf(d.u32, size)).$usage('storage');
  const tables = root.createBuffer(Table).$usage('storage');
  const edit = edits.as('readonly');
  const cached = cache.as('readonly');
  const table = tables.as('readonly');

  /** The rule a brick holds for a cell, by its place in the brick, from its entry in a table. */
  const ruleIn = (brick: d.v2u, local: d.v3u) => {
    'use gpu';
    let rule = brick.x;
    if (brick.y !== 0) {
      const bit = (local.x + SIDE * (local.z + SIDE * local.y)) * brick.y;
      rule = (cached.$[brick.x + (bit >>> 5)] >>> (bit & 31)) & ((d.u32(1) << brick.y) - 1);
      if (brick.y !== 16) {
        const palette = brick.x + brick.y * PLANE;
        rule = (cached.$[palette + (rule >>> 1)] >>> ((rule & 1) * 16)) & 0xffff;
      }
    }
    return rule;
  };
  /** The height from which a tile's column is open, by its place in the tile, from the opening's first word in the cache. */
  const openFrom = (opening: number, at: number) => {
    'use gpu';
    return (cached.$[opening + (at >>> 1)] >>> ((at & 1) * 16)) & 0xffff;
  };

  const applyEdits = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= where.$.edits) return;
      const change = edit.$[id.x];
      cells.$.voxels[change.word] = (cells.$.voxels[change.word] & change.keep) | change.kinds;
    }),
  });

  /**
   * Lays the bricks' rules over the volume as filled: a thread to each word of four cells, which
   * opens a column to the sky from its opening's height and then takes its cell's rule.
   */
  const applyBricks = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [4, 8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      const column = (id.x >>> 2) + ACROSS * (id.y >>> SIDE_SHIFT);
      const brick = table.$.bricks[column + ACROSS * ACROSS * (id.z >>> SIDE_SHIFT)];
      const opening = table.$.opens[column];
      if (brick.y === 0 && brick.x === IDENTITY && opening === SHUT) return;
      const word = id.x + ROW * (id.y + VOLUME * id.z);
      const y = d.u32(where.$.floor + d.i32(id.z));
      let packed = cells.$.voxels[word];
      for (let c = d.u32(0); c < 4; c++) {
        const local = d.vec3u((id.x & 3) * 4 + c, id.z & (SIDE - 1), id.y & (SIDE - 1));
        let kind = kindInWord(packed, c);
        if (opening !== SHUT && y >= openFrom(opening, local.x + SIDE * local.z)) kind = Kind.air;
        kind = applied(ruleIn(brick, local), kind);
        packed = withKindInWord(packed, c, kind);
      }
      cells.$.voxels[word] = packed;
    }),
  });

  const editWords = new Uint32Array(EDITS * 3);
  const tableWords = new Uint32Array(d.sizeOf(Table) / 4);
  const staged = new Uint32Array(wordsOf(16));
  /** The cache's life, the words it has used, and the places freed in it by their size. */
  const held = new WeakMap<Brick | Tile, Held>();
  let life = 0;
  let used = 0;
  const free = new Map<number, number[]>();
  const stats = { lives: 1, copied: 0, words: 0 };

  /**
   * The first word of a brick or an opening in the cache, copied in with `write` unless it is there
   * as this version already; -1 when the cache has no room left for it.
   */
  function hold(item: Brick | Tile, words: number, version: number, write: (out: Uint32Array) => void) {
    const was = held.get(item);
    if (was?.life === life) {
      if (was.version === version && was.words === words) return was.at;
      if (!free.has(was.words)) free.set(was.words, []);
      free.get(was.words)!.push(was.at);
    }
    let at = free.get(words)?.pop();
    if (at === undefined) {
      if (used + words > size) return -1;
      at = used;
      used += words;
    }
    write(staged);
    cache.write(staged.subarray(0, words), { startOffset: at * 4 });
    held.set(item, { at, words, version, life });
    stats.copied++;
    stats.words += words;
    return at;
  }

  const writeBrick = (brick: Brick) => (out: Uint32Array) => {
    out.set(brick.words);
    const cells = brick.words.length;
    if (brick.width === 16) return;
    out.fill(0, cells, wordsOf(brick.width));
    brick.palette.forEach((rule, n) => (out[cells + (n >> 1)]! |= rule << ((n & 1) * 16)));
  };
  const writeOpening = (open: Uint16Array) => (out: Uint32Array) => out.set(new Uint32Array(open.buffer, open.byteOffset, OPENING));

  /** Writes a brick's entry at `at` of `words`: its rule alone, or its first word in the cache and its width; false if the cache is full. */
  function enter(words: Uint32Array, at: number, brick: Brick | undefined) {
    if (!brick || brick.width === 0) {
      words[at] = brick?.palette[0] ?? IDENTITY;
      words[at + 1] = 0;
      return true;
    }
    const first = hold(brick, wordsOf(brick.width), brick.version, writeBrick(brick));
    words[at] = first;
    words[at + 1] = brick.width;
    return first >= 0;
  }
  /** Writes a tile's opening's first word in the cache at `at` of `words`, or `SHUT`; false if the cache is full. */
  function enterOpening(words: Uint32Array, at: number, tile: Tile | undefined) {
    const open = tile?.open;
    const first = open ? hold(tile, OPENING, tile.version, writeOpening(open)) : SHUT;
    words[at] = first;
    return first >= 0;
  }

  return {
    ruleIn,
    openFrom,
    enter,
    enterOpening,
    /** The words of the cells set this frame, which `blocks.patches` fills. */
    editWords,
    /** The cache's lives so far, and the bricks and openings copied into it and their words. */
    stats: stats as Readonly<typeof stats>,
    /** The words in use in this life. */
    get used() {
      return used;
    },

    /** Starts a new life of the cache, which every brick and job enters anew. */
    renew() {
      life++;
      used = 0;
      free.clear();
      stats.lives++;
    },

    /** Writes the table of the volume with its least cell at `corner`, x, floor and z, copying in what it lacks; false if the cache is full. */
    tabulate([x, floor, z]: readonly [number, number, number]) {
      const [bx, by, bz] = [x / SIDE, floor / SIDE, z / SIDE];
      for (let column = 0; column < ACROSS * ACROSS; column++) {
        const tile = blocks.bricks.tile(bx + (column % ACROSS), bz + Math.floor(column / ACROSS));
        if (!enterOpening(tableWords, OPENS + column, tile)) return false;
        for (let up = 0; up < UP; up++) if (!enter(tableWords, (column + ACROSS * ACROSS * up) * 2, tile?.bricks[by + up])) return false;
      }
      tables.write(tableWords.buffer);
      return true;
    },

    /** Uploads the first `count` words of `editWords`. */
    writeEdits(count: number) {
      if (count) root.device.queue.writeBuffer(root.unwrap(edits), 0, editWords, 0, count * 3);
    },

    /** Lays the bricks over the volume as it fills again, then the cells set. */
    record(pass: TgpuComputePass, { refill, edits }: { readonly refill: boolean; readonly edits: number }) {
      if (refill) applyBricks.with(pass).dispatchWorkgroups(ROW / 4, VOLUME / 8, STOREYS / 8);
      if (edits) applyEdits.with(pass).dispatchWorkgroups(Math.ceil(edits / 64));
    },

    pipelines: [applyBricks, applyEdits],

    destroy() {
      for (const made of [edits, cache, tables]) made.destroy();
    },
  };
}

export type Cache = ReturnType<typeof create>;
