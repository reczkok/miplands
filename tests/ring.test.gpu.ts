import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, std, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import { Events, NO_ROOM, RING, ringOf } from '../src/fluid.ts';

it('hands each slot of the ring to one take, in one row, under contention past its room', async () => {
  const root = await gpuRoot();
  const events = root.createBuffer(Events).$usage('storage');
  events.patch({ cut: NO_ROOM });
  const heard = root.createUniform(d.u32);
  const told = events.as('mutable');
  const { reserve, settle } = ringOf(told, heard);
  const hits = root.createMutable(d.arrayOf(d.atomic(d.u32), RING));
  const round = root.createUniform(d.u32);
  // Each thread takes one to six slots, stamps them with the round and counts each slot it writes
  const take = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const count = (id.x % 6) + 1;
      const first = reserve(count);
      if (first === NO_ROOM) return;
      for (let k = d.u32(0); k < count; k++) {
        told.$.items[(first + k) % RING] = d.vec4i(d.i32(id.x), d.i32(k), d.i32(round.$), 0);
        std.atomicAdd(hits.$[(first + k) % RING], 1);
      }
    }),
  });
  const give = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      settle();
    }),
  });

  let seen = 0;
  let written = 0;
  let waited = 0;
  /** Runs `steps` steps of `groups` workgroups' takes, gives back, reads the ring as the CPU does and, if `hears`, hears of all of it. */
  const run = async (n: number, groups: number, steps: number, hears = true) => {
    round.write(n);
    hits.write(Array.from({ length: RING }, () => 0));
    for (let step = 0; step < steps; step++) take.dispatchWorkgroups(groups);
    give.dispatchWorkgroups(1);
    const read = await events.read();
    const counts = await hits.read();
    const taken = read.written - seen;
    expect(taken).toBeLessThanOrEqual(RING);
    expect(read.cut).toBe(NO_ROOM);
    // Every slot taken this round is written once, with this round's stamp, and no other slot is
    const fresh = read.written - written;
    for (let k = 0; k < RING; k++) {
      const at = (written + k) % RING;
      expect(counts[at]).toBe(k < fresh ? 1 : 0);
      if (k < fresh) expect(read.items[at]!.z).toBe(n);
    }
    written = read.written;
    const asked = steps * groups * 64;
    const refused = read.waited - waited;
    waited = read.waited;
    if (hears) {
      seen = read.written;
      heard.write(seen);
    }
    return { taken, fresh, refused, asked };
  };

  // Room for all: every take is granted
  const few = await run(1, 4, 1);
  expect(few.refused).toBe(0);
  expect(few.taken).toBe(Array.from({ length: few.asked }, (_, i) => (i % 6) + 1).reduce((a, b) => a + b, 0));
  // Far past the room, over two steps: the ring fills to within one take of full
  const many = await run(2, 64, 2, false);
  expect(many.taken).toBeGreaterThan(RING - 6);
  expect(many.refused).toBeGreaterThan(0);
  // Not heard of, the ring fills its last slots at most and every other take waits
  const full = await run(3, 64, 1);
  expect(full.fresh).toBeLessThan(6);
  expect(full.refused).toBeGreaterThan(full.asked - 6);
  // Heard of, it fills again past the wrapped end
  const again = await run(4, 64, 2);
  expect(again.taken).toBeGreaterThan(RING - 6);
  root.destroy();
});
