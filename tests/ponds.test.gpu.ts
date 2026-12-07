import { gpuRoot } from '@typegpu/kit/testing/dawn';
import tgpu, { d, std } from 'typegpu';
import { expect, it, onTestFinished } from 'vitest';
import { DRAFT } from '../src/world/cells.ts';
import { columnAt, heightOf } from '../src/world/land.ts';

const BLOCK = 512;
const AROUND = BLOCK + 2;
const BESIDE = tgpu.const(d.arrayOf(d.vec2i, 4), [d.vec2i(1, 0), d.vec2i(-1, 0), d.vec2i(0, 1), d.vec2i(0, -1)]);

/**
 * Over a lake district and a sea coast, each column the generator gives still water stands at
 * rest with its four neighbours: each holds still water at its surface or land at least that high.
 */
it('lays every column of still water at rest beside its neighbours', async () => {
  const root = await gpuRoot();
  onTestFinished(() => root.destroy());
  const corner = root.createUniform(d.vec2i);
  const columns = root.createMutable(d.arrayOf(d.vec2u, AROUND * AROUND));
  const counts = root.createMutable(d.arrayOf(d.atomic(d.u32), 2));
  const lay = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= AROUND || id.y >= AROUND) return;
      const made = columnAt(corner.$ + d.vec2i(d.i32(id.x), d.i32(id.y)) - 1, 1, d.vec4f(2, 0, 0, 0));
      columns.$[id.y * AROUND + id.x] = d.vec2u(d.u32(heightOf(made.column)), made.still);
    }),
  });
  const check = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= BLOCK || id.y >= BLOCK) return;
      const at = d.vec2i(d.i32(id.x) + 1, d.i32(id.y) + 1);
      const here = columns.$[d.u32(at.y) * AROUND + d.u32(at.x)];
      if (here.y === 0) return;
      std.atomicAdd(counts.$[0], 1);
      for (let n = 0; n < 4; n++) {
        const next = at + BESIDE.$[n];
        const there = columns.$[d.u32(next.y) * AROUND + d.u32(next.x)];
        if (there.y !== here.y && d.f32(there.x) < d.f32(here.y) - DRAFT) {
          std.atomicAdd(counts.$[1], 1);
          return;
        }
      }
    }),
  });
  let [still, unrested] = [0, 0];
  for (const [x0, z0, side] of [
    [-5120, -7168, 4096],
    [2816, -3584, 2048],
  ] as const) {
    for (let z = z0; z < z0 + side; z += BLOCK) {
      for (let x = x0; x < x0 + side; x += BLOCK) {
        corner.write(d.vec2i(x, z));
        counts.write([0, 0]);
        lay.dispatchWorkgroups(Math.ceil(AROUND / 8), Math.ceil(AROUND / 8));
        check.dispatchWorkgroups(BLOCK / 8, BLOCK / 8);
        const [wet, broken] = await counts.read();
        still += wet!;
        unrested += broken!;
      }
    }
  }
  expect(still).toBeGreaterThan(3_000_000);
  expect(unrested).toBe(0);
}, 600_000);
