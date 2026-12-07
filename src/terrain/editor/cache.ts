import { d, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { type Blocks } from '../../world/blocks.ts';
import { applied, type Brick, IDENTITY, SIDE, SIDE_SHIFT, type Tile } from '../../world/bricks.ts';
import { Kind, kindInWord, STOREYS, VOLUME, withKindInWord } from '../../world/cells.ts';
import { type Context, SHUT } from './schema.ts';

/** Maximum packed voxel words patched in one frame */
const EDITS = 1 << 17;
const ROW = VOLUME / 4;
/** Brick cache capacity in words (16 MiB) */
export const CACHE = 1 << 22;

const ACROSS = VOLUME / SIDE;
const UP = STOREYS / SIDE;
/** Two column opening heights per word */
const OPENING = (SIDE * SIDE) / 2;
const PLANE = (SIDE * SIDE * SIDE) / 32;
/** Packed cell indices followed by two palette rules per word. Width 16 stores rules directly */
const wordsOf = (width: number) => PLANE * width + (width === 16 ? 0 : 1 << (width - 1));

const Edit = d.struct({ word: d.u32, keep: d.u32, kinds: d.u32 });
/**
 * Brick entries run along x, then z, then y. A zero width stores a rule inline. Otherwise the
 * entry points into the cache. Opening offsets use SHUT for unopened columns
 */
const Table = d.struct({ bricks: d.arrayOf(d.vec2u, ACROSS * ACROSS * UP), opens: d.arrayOf(d.u32, ACROSS * ACROSS) });
const OPENS = d.memoryLayoutOf(Table, (table) => table.opens).offset / 4;

interface Held {
  at: number;
  words: number;
  version: number;
  life: number;
}

/**
 * The cache must fit any single volume. When a frame runs out of space, renew it and
 * upload only the bricks required by this frame's volume and derive jobs
 */
export function create(root: TgpuRoot, blocks: Blocks, { where, cells }: Context, size: number) {
  const edits = root.createBuffer(d.arrayOf(Edit, EDITS)).$usage('storage');
  const cache = root.createBuffer(d.arrayOf(d.u32, size)).$usage('storage');
  const tables = root.createBuffer(Table).$usage('storage');
  const edit = edits.as('readonly');
  const cached = cache.as('readonly');
  const table = tables.as('readonly');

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

  /** Each thread owns a whole word of four voxels */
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
  const held = new WeakMap<Brick | Tile, Held>();
  let life = 0;
  let used = 0;
  const free = new Map<number, number[]>();
  const stats = { lives: 1, copied: 0, words: 0 };

  /** Reuse unchanged items by version within a cache generation. A negative offset means the cache is full */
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
    root.device.queue.writeBuffer(cache.buffer, at * 4, staged, 0, words);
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

  /** Single-rule bricks fit directly in the table */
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
  /** Only tiles with openings need cache storage */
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
    editWords,
    stats: stats as Readonly<typeof stats>,
    get used() {
      return used;
    },

    /** Invalidate all table offsets together */
    renew() {
      life++;
      used = 0;
      free.clear();
      stats.lives++;
    },

    /** Build the volume's table from resident bricks. Returns false if they do not fit */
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

    writeEdits(count: number) {
      if (count) root.device.queue.writeBuffer(edits.buffer, 0, editWords, 0, count * 3);
    },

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
