import { d, std, tgpu, type TgpuComputePass } from 'typegpu';
import { SIDES } from '../../world/bricks.ts';
import { VOLUME } from '../../world/cells.ts';
import { Edge, edgeOf } from '../edges.ts';
import type { Shown } from './shown.ts';
import type { State } from './state.ts';

/**
 * Water a fall lands in whitens towards `WHITEST` as the power it spends, in flux times drop,
 * passes `SPENDS`: a one-cell step's landing about two fifths white, a ten-cell plunge nearly all.
 */
const WHITEST = 0.9;
const SPENDS = 24;

/**
 * How hard water falling into each window column spends its power, as it whitens it: the flux
 * falling in over each open side times its drop, then blurred over the columns about it, so the
 * white water where falls land runs on across a stair's steps rather than a cell at a time.
 */
export function create(state: State, shown: Shown) {
  const { root, held, cornerOf, slotOf, within } = state;
  const { columnAt } = shown;
  const energies = root.createBuffer(d.arrayOf(d.f32, VOLUME * VOLUME)).$usage('storage');
  const foams = root.createBuffer(d.arrayOf(d.f32, VOLUME * VOLUME)).$usage('storage');
  const spent = energies.as('mutable');
  const spentRead = energies.as('readonly');
  const foamed = foams.as('mutable');
  const foamRead = foams.as('readonly');
  const columnKernel = tgpu.computeFn({ workgroupSize: [8, 8, 1], in: { id: d.builtin.globalInvocationId } });

  const gather = root.createComputePipeline({
    compute: columnKernel(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      const column = d.vec2i(id.xy) + cornerOf();
      const here = columnAt(column);
      const own = d.vec2f(here.x, here.x + here.y);
      let power = d.f32(0);
      for (let side = 0; side < 4; side++) {
        const from = column + SIDES.$[side];
        if (!within(from - cornerOf())) continue;
        const there = columnAt(from);
        const higher = d.vec2f(there.x, there.x + there.y);
        const edge = edgeOf(higher, own);
        if (edge.kind !== Edge.open || higher.y <= own.y) continue;
        power += held.$.columns[slotOf(from)].kept[side ^ 1] * (edge.lip - edge.foot);
      }
      spent.$[slotOf(column)] = power;
    }),
  });
  const blur = root.createComputePipeline({
    compute: columnKernel(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      const column = d.vec2i(id.xy) + cornerOf();
      const own = columnAt(column);
      let sum = d.f32(0);
      for (let n = 0; n < 9; n++) {
        const at = column + d.vec2i(n % 3 - 1, std.intdiv(n, 3) - 1);
        if (!within(at - cornerOf())) continue;
        // The column's own weighs four, its sides two, its corners one, of sixteen; foam runs on
        // with the water, down and across, so a column takes none from water standing lower
        const there = columnAt(at);
        const lower = std.smoothstep(0.1, 0.5, own.x + own.y - (there.x + there.y));
        const weight = d.f32((2 - std.abs(n % 3 - 1)) * (2 - std.abs(std.intdiv(n, 3) - 1))) * (1 - lower);
        sum += spentRead.$[slotOf(at)] * weight;
      }
      foamed.$[slotOf(column)] = WHITEST * (1 - std.exp(-sum / 16 / SPENDS));
    }),
  });
  /** How white falling water landing about a window column makes it, from 0 to 1; 0 outside the window. */
  const foamAt = (column: d.v2i) => {
    'use gpu';
    if (!within(column - cornerOf())) return d.f32(0);
    return foamRead.$[slotOf(column)];
  };
  /** The white of falling water about a corner where four columns meet, the mean of theirs. */
  const foamAbout = (corner: d.v2i) => {
    'use gpu';
    return (foamAt(corner) + foamAt(corner - d.vec2i(1, 0)) + foamAt(corner - d.vec2i(0, 1)) + foamAt(corner - d.vec2i(1, 1))) * 0.25;
  };

  return {
    /** The power falling water spends in each window column and the white it makes there, by slot, for tests to read. */
    energies,
    foams,
    foamAt,
    foamAbout,
    /** Records how white falling water makes each window column it lands in, for `foamAt`, into a compute pass. */
    record(pass: TgpuComputePass) {
      gather.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
      blur.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
    },
    pipelines: [gather, blur],
    destroy() {
      energies.destroy();
      foams.destroy();
    },
  };
}
