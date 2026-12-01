import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import { BRUSHES, columnsOf, finish, type Edit, type Land, planOf, type Tick } from '../src/brushes.ts';
import { Kind } from '../src/cells.ts';
import { cellsOf, ditherAt, meanOf, raised, noiseAt, share, smoothed, spanned } from '../src/rules.ts';
import { seeded } from './brushworld.ts';

/** The column rules' moves on the GPU against the CPU's, which must agree to the part. */
const Case = d.struct({ height: d.i32, du: d.i32, dv: d.i32, ring: d.i32, step: d.i32, rate: d.i32, mean: d.i32, inverse: d.i32, met: d.i32, axis: d.i32 });

it('moves a column the same on the GPU as on the CPU', async () => {
  const root = await gpuRoot();
  const random = seeded(7);
  const pick = <T>(values: readonly T[]) => values[Math.floor(random() * values.length)]!;
  const cases = Array.from({ length: 4096 }, () => {
    const tick: Tick = { brush: 'raise', target: { x: 0, y: 0, z: 0, nx: 0, ny: 1, nz: 0 }, radius: pick([1, 2, 3.5, 4.7, 6, 13.8, 48]), strength: pick([0.1, 0.25, 0.5, 0.75, 1]), inverse: random() < 0.5, kind: Kind.stone, times: pick([1, 2, 4, 0.25, 1 / 3]) };
    const plan = planOf([tick], [0, 0, 0, 0, 0, 0], Math.floor(random() * 3));
    const height = Math.floor((random() * 2 - 0.5) * 300 * 64);
    const reach = Math.ceil(tick.radius);
    return { height, du: Math.floor(random() * (2 * reach + 1)) - reach, dv: Math.floor(random() * (2 * reach + 1)) - reach, ring: plan.ring, step: plan.steps[0]!.step, rate: plan.rate, mean: height + Math.floor((random() - 0.5) * 40 * 64), inverse: plan.inverse, met: Math.floor(height / 64 + (random() - 0.5) * 4100), axis: pick([0, 1, 2]) };
  });
  const inputs = root.createBuffer(d.arrayOf(Case, cases.length), cases).$usage('storage');
  const outputs = root.createBuffer(d.arrayOf(d.vec3i, cases.length)).$usage('storage');
  const [read, written] = [inputs.as('readonly'), outputs.as('mutable')];
  const run = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= cases.length) return;
      const each = read.$[id.x];
      const part = share(each.du, each.dv, each.ring);
      const noise = d.i32(noiseAt(d.u32(each.du), d.u32(each.dv), d.u32(each.height)));
      const rough = smoothed(each.height, meanOf(each.mean * 9, 9), part, each.rate, noise, each.inverse);
      written.$[id.x] = d.vec3i(cellsOf(spanned(raised(each.height, part, each.step, ditherAt(each.du, each.dv, each.height), each.inverse), each.met, each.axis, 1)), rough, cellsOf(spanned(rough, each.met, each.axis, -1)));
    }),
  });
  run.dispatchWorkgroups(cases.length / 64);
  const got = (await outputs.read()).map(({ x, y, z }) => [x, y, z]);
  const want = cases.map((each) => {
    const part = share(each.du, each.dv, each.ring);
    const rough = smoothed(each.height, meanOf(each.mean * 9, 9), part, each.rate, noiseAt(each.du, each.dv, each.height), each.inverse);
    return [cellsOf(spanned(raised(each.height, part, each.step, ditherAt(each.du, each.dv, each.height), each.inverse), each.met, each.axis, 1)), rough, cellsOf(spanned(rough, each.met, each.axis, -1))];
  });
  expect(got.filter((each, n) => each.join() !== want[n]!.join()).length).toBe(0);
}, 60_000);

it('agrees on a weak raise that ends on a half cell', async () => {
  // A column at 100 raised at the centre of a ring of 6 at strength 0.1: the first tick a whole
  // cell, then ten of a twentieth each, which the dither's even spread takes to 101.5, a cell up
  const columns = columnsOf(() => ({ cells: 100, top: Kind.grass, body: Kind.soil }));
  const stroke: Edit = { land: { player: () => [0, 0, 0, 0, 0, 0] } as unknown as Land, columns, before: new Map(), after: undefined, ticks: 0 };
  const raise = BRUSHES.find((brush) => brush.name === 'raise')!;
  const tick: Tick = { brush: 'raise', target: { x: 0, y: 99, z: 0, nx: 0, ny: 1, nz: 0 }, radius: 6, strength: 0.1, inverse: false, kind: Kind.stone };
  const plans = Array.from({ length: 11 }, (_, n) => planOf([tick], [0, 0, 0, 0, 0, 0], n));
  const committed = plans.map(() => {
    finish(raise.shapes(tick, stroke));
    stroke.ticks++;
    return columns.peek(0, 0)!.cells;
  });
  const root = await gpuRoot();
  const steps = root.createBuffer(d.arrayOf(d.i32, 11), plans.map((plan) => plan.steps[0]!.step)).$usage('storage');
  const cells = root.createBuffer(d.arrayOf(d.i32, 11)).$usage('storage');
  const [stepped, written] = [steps.as('readonly'), cells.as('mutable')];
  const ring = plans[0]!.ring;
  const run = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      let height = d.i32(100 * 64);
      for (let n = 0; n < 11; n++) {
        height = raised(height, share(0, 0, ring), stepped.$[n], ditherAt(0, n, 0), 0);
        written.$[n] = cellsOf(height);
      }
    }),
  });
  run.dispatchWorkgroups(1);
  expect(await cells.read()).toEqual(committed);
  expect(committed.at(-1)).toBe(102);
}, 60_000);
