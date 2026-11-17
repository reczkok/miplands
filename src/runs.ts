import { d, std, tgpu, type StorageFlag, type TgpuBuffer, type TgpuMutable, type TgpuRoot } from 'typegpu';

/**
 * A run: a stretch of a column's solid cells, from its bottom up to under its top in 11 bits each,
 * then the kind of its top cell and of its bottom cell in 5 bits each. Air between runs is open.
 */
export const runOf = (bottom: number, top: number, kind: number, under: number) => {
  'use gpu';
  return d.u32(bottom) | (d.u32(top) << 11) | (kind << 22) | (under << 27);
};
export const bottomOf = (run: number) => {
  'use gpu';
  return d.i32(run & 0x7ff);
};
export const topOf = (run: number) => {
  'use gpu';
  return d.i32((run >>> 11) & 0x7ff);
};
export const topKindOf = (run: number) => {
  'use gpu';
  return (run >>> 22) & 0x1f;
};
export const underKindOf = (run: number) => {
  'use gpu';
  return run >>> 27;
};

/**
 * A list of runs lives in a block of the arena: a header, its count in 16 bits and its block's
 * class over them, then its runs from the lowest up. A block of class `c` holds `4 << c` words.
 * Each class has its own blocks and a stack of the free ones.
 */
const CLASSES = 10;
const BLOCKS = [1 << 19, 1 << 18, 1 << 16, 1 << 14, 1 << 12, 1 << 10, 1 << 9, 1 << 8, 1 << 7, 1 << 6];
/** Blocks given back, at most, between two recycles. */
const FREEABLE = 1 << 18;
const STACKED = BLOCKS.reduce((sum, n) => sum + n, 0);
const ARENA = BLOCKS.reduce((sum, n, c) => sum + n * (4 << c), 0);

/** The words a store whose `count` handles start at word `at` reaches to in its buffer. */
export const wordsFor = (at: number, count: number) => at + count + STACKED + FREEABLE + ARENA;

/** The tops of the classes' stacks, then blocks given back to recycle, lists that found no block, and blocks given back past `FREEABLE`. */
const Heap = d.struct({
  tops: d.arrayOf(d.atomic(d.i32), CLASSES),
  freed: d.atomic(d.u32),
  failed: d.atomic(d.u32),
  lost: d.atomic(d.u32),
});
export type Heap = typeof Heap;

/**
 * Creates a store of run lists in `buffer` from word `at` on, through its accessor `runs`, so
 * a shader reading both the buffer's first words and the lists binds it once: `count` handles, a
 * list's block or 0, then the classes' stacks, the blocks given back and the arena, `wordsFor`
 * reaching to its end; and the heap's counters beside it. `take` and `give` allocate and free
 * blocks on the GPU; a block given back waits for `recycle`, so a kernel that takes never meets
 * one it gives in the same dispatch.
 */
export function create(root: TgpuRoot, buffer: TgpuBuffer<d.WgslArray<d.U32>> & StorageFlag, runs: TgpuMutable<d.WgslArray<d.U32>>, at: number, count: number) {
  const FREED = at + count + STACKED;
  const stackAt: number[] = [];
  const firsts: number[] = [];
  let words = FREED + FREEABLE;
  let stacks = at + count;
  for (let c = 0; c < CLASSES; c++) {
    stackAt.push(stacks);
    firsts.push(words);
    stacks += BLOCKS[c]!;
    words += BLOCKS[c]! * (4 << c);
  }
  const heap = root.createBuffer(Heap).$usage('storage');
  const stack = new Uint32Array(STACKED);
  for (let c = 0, at = 0; c < CLASSES; c++) for (let n = 0; n < BLOCKS[c]!; n++) stack[at++] = firsts[c]! + n * (4 << c);
  buffer.write(stack, { startOffset: (at + count) * 4 });
  heap.write({ tops: BLOCKS, freed: 0, failed: 0, lost: 0 });
  const STACK_AT = tgpu.const(d.arrayOf(d.u32, CLASSES), stackAt);
  const counters = heap.as('mutable');

  /** A block for a list of `count` runs with its header written, or 0 when every class large enough is empty. */
  const take = (count: number) => {
    'use gpu';
    let c = d.u32(0);
    while (c < CLASSES - 1 && d.u32(4) << c < count + 1) c++;
    for (; c < CLASSES; c++) {
      const at = std.atomicSub(counters.$.tops[c], 1) - 1;
      if (at >= 0) {
        const block = runs.$[STACK_AT.$[c] + d.u32(at)];
        runs.$[block] = count | (c << 16);
        return block;
      }
      std.atomicAdd(counters.$.tops[c], 1);
    }
    std.atomicAdd(counters.$.failed, 1);
    return d.u32(0);
  };
  /** Gives a block back, for the next `recycle` to free; 0 is none. */
  const give = (block: number) => {
    'use gpu';
    if (block === 0) return;
    const at = std.atomicAdd(counters.$.freed, 1);
    if (at < FREEABLE) runs.$[FREED + at] = block;
    else std.atomicAdd(counters.$.lost, 1);
  };

  /** Puts the blocks given back on their classes' stacks, in one workgroup. */
  const recycle = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [256],
      in: { lid: d.builtin.localInvocationIndex },
    })(({ lid }) => {
      'use gpu';
      const given = std.min(std.atomicLoad(counters.$.freed), FREEABLE);
      for (let i = lid; i < given; i += 256) {
        const block = runs.$[FREED + i];
        const c = runs.$[block] >>> 16;
        const at = std.atomicAdd(counters.$.tops[c], 1);
        runs.$[STACK_AT.$[c] + d.u32(at)] = block;
      }
      std.workgroupBarrier();
      if (lid === 0) std.atomicStore(counters.$.freed, 0);
    }),
  });

  return { heap, runs, handles: at, take, give, recycle };
}
export type Store = ReturnType<typeof create>;
