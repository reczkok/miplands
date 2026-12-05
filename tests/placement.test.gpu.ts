import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import { Kind } from '../src/world/cells.ts';
import { GROVE, treeAt, treeOf, trunkOf } from '../src/world/land.ts';

const SQUARES = 12_000;
/** Offsets from a trunk's foot each square's tree is asked for, through a fir's or a birch's box. */
const OFFSETS = 16;

/**
 * The CPU grows a grove's fir or birch as the volume fill does: `land.treeAt` run in `simulate`
 * gives each cell the GPU gives, over squares spread across the land and columns of every tree.
 */
it('grows the groves’ trees on the CPU as the GPU does', async () => {
  const root = await gpuRoot();
  let seed = 0x9e3779b9;
  const next = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0);
  const squares = Array.from({ length: SQUARES }, () => d.vec2i((next() % 8000) - 4000, (next() % 8000) - 4000));
  const columns = Array.from({ length: SQUARES }, () => next());
  const offsets = Array.from({ length: OFFSETS }, () => d.vec3i((next() % 11) - 5, (next() % 24) - 1, (next() % 11) - 5));
  const OFFSET = tgpu.const(d.arrayOf(d.vec3i, OFFSETS), offsets);

  const ins = root.createBuffer(d.arrayOf(d.vec2i, SQUARES), squares).$usage('storage');
  const unders = root.createBuffer(d.arrayOf(d.u32, SQUARES), columns).$usage('storage');
  const trunks = root.createBuffer(d.arrayOf(d.vec2i, SQUARES)).$usage('storage');
  const kinds = root.createBuffer(d.arrayOf(d.u32, SQUARES * OFFSETS)).$usage('storage');
  const [square, under, trunk, kind] = [ins.as('readonly'), unders.as('readonly'), trunks.as('mutable'), kinds.as('mutable')];
  root
    .createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
        'use gpu';
        if (id.x >= SQUARES) return;
        const at = trunkOf(square.$[id.x] * GROVE);
        trunk.$[id.x] = d.vec2i(at);
        const tree = treeOf(under.$[id.x]);
        for (let k = d.u32(0); k < OFFSETS; k++) kind.$[id.x * OFFSETS + k] = treeAt(OFFSET.$[k], tree, at);
      }),
    })
    .dispatchWorkgroups(Math.ceil(SQUARES / 64));
  const [found, grown] = await Promise.all([trunks.read(), kinds.read()]);

  const mismatches: string[] = [];
  const families = new Map<string, number>();
  for (let n = 0; n < SQUARES; n++) {
    const tree = treeOf(columns[n]!);
    if (tree.tall === 0 || tree.leaf === Kind.leaf || tree.leaf === Kind.rust) continue;
    const family = tree.leaf === Kind.fir ? 'fir' : 'birch';
    families.set(family, (families.get(family) ?? 0) + 1);
    const cpu = tgpu['~unstable'].simulate(() => offsets.map((offset) => treeAt(offset, tree, found[n]!))).value;
    for (let k = 0; k < OFFSETS; k++) if (grown[n * OFFSETS + k] !== cpu[k]) mismatches.push(`square ${squares[n]} column ${columns[n]} offset ${offsets[k]}: gpu ${grown[n * OFFSETS + k]} cpu ${cpu[k]} (${family})`);
  }
  process.stdout.write(`families ${JSON.stringify(Object.fromEntries(families))}, mismatches ${mismatches.length}\n${mismatches.slice(0, 20).join('\n')}\n`);
  expect(mismatches).toEqual([]);
  root.destroy();
}, 300_000);
