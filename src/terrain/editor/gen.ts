import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { columnAt, UNBLASTED } from '../../world/land.ts';
import { type Pool } from './derive.ts';
import { type Context, GENERATED } from './schema.ts';

/**
 * The generator's columns for the editor's kernels. A kernel that called `columnAt` itself
 * compiled a copy of the whole generator, most of its time on drivers that inline every call,
 * DXC worst: here one kernel holds the one copy, and a pass of it runs before each kernel that
 * reads it. Each pass asks that kernel's jobs which columns they read, and writes each one's packed
 * column and still water into the pool's generated words, where the kernel reads them back.
 */

/** The threads of the generator's workgroup; a job asks for a multiple of them. */
const LANES = 64;
/**
 * How a column asked for burns: in the big blasts' footprints, or unburnt; or that the pass leaves
 * its word as it is, `none`, or `skipped`, gives it no column, its still water `SKIPPED`, which no
 * top takes.
 */
export const ASK = { none: 0, burnt: 1, unburnt: 2, skipped: 3 } as const;
/** A column a pass leaves as it is, and one it gives no column. */
export const NOT_ASKED = d.vec4i(0, 0, 1, ASK.none);
export const SKIP = d.vec4i(0, 0, 1, ASK.skipped);
export const SKIPPED = 0xffffffff;

/**
 * What a kernel asks the generator for: at most `jobs` jobs a pass, each asking for `per` columns,
 * a multiple of `LANES`; and the `i`th column job `job` asks for: its cell in xy, its spacing in z,
 * and in w how it burns, as `ASK` has it.
 */
export interface Asked {
  readonly jobs: number;
  readonly per: number;
  readonly at: (job: number, i: number) => d.v4i;
}

/**
 * The passes the generator runs: before a lake's survey, the derives, the beds, the beds' sides
 * beyond the first rows, which ask only where the first found no land, and the lays.
 */
const PASSES = ['survey', 'derive', 'bed', 'sides', 'lay'] as const;
export type Pass = (typeof PASSES)[number];
/** Each pass's number, which its bind group gives the kernel. */
const NUMBERS = Object.fromEntries(PASSES.map((pass, n) => [pass, n])) as Record<Pass, number>;

const Passing = tgpu.bindGroupLayout({ pass: { uniform: d.u32 } });

export function create(root: TgpuRoot, { blastedAt }: Context, { generating }: Pool, asked: Readonly<Record<Pass, Asked>>) {
  for (const pass of PASSES) {
    const { jobs, per } = asked[pass];
    if (per % LANES !== 0 || jobs * per > GENERATED) throw new Error(`The generator's ${pass} pass asks for ${jobs} jobs of ${per} columns, past its ${GENERATED}`);
  }
  const { survey, derive, bed, sides, lay } = asked;
  const numbers = PASSES.map((pass) => root.createBuffer(d.u32, NUMBERS[pass]).$usage('uniform'));
  const groups = numbers.map((pass) => root.createBindGroup(Passing, { pass }));

  /** The column the `t`th thread of a pass is asked for, from its kernel's jobs. */
  const askedOf = (t: number) => {
    'use gpu';
    const pass = Passing.$.pass;
    let wanted = d.vec4i(NOT_ASKED);
    if (pass === NUMBERS.survey) wanted = survey.at(std.intdiv(t, survey.per), t % survey.per);
    else if (pass === NUMBERS.derive) wanted = derive.at(std.intdiv(t, derive.per), t % derive.per);
    else if (pass === NUMBERS.bed) wanted = bed.at(std.intdiv(t, bed.per), t % bed.per);
    else if (pass === NUMBERS.sides) wanted = sides.at(std.intdiv(t, sides.per), t % sides.per);
    else wanted = lay.at(std.intdiv(t, lay.per), t % lay.per);
    return wanted;
  };

  /** Generates the columns a pass asks for, a thread to a column, from one call of the generator. */
  const gen = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [LANES], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const t = id.x;
      if (t >= GENERATED) return;
      const wanted = askedOf(t);
      if (wanted.w === ASK.none) return;
      let made = d.vec2u(0, SKIPPED);
      if (wanted.w !== ASK.skipped) {
        const centre = d.vec2f(wanted.xy) + d.f32(wanted.z) * 0.5;
        const found = columnAt(wanted.xy, wanted.z, std.select(UNBLASTED, blastedAt(centre), wanted.w === ASK.burnt));
        made = d.vec2u(found.column, found.still);
      }
      generating(t, made);
    }),
  });

  return {
    /** Generates the columns `jobs` jobs of `pass` ask for, for its kernel next in `pass`. */
    record(computePass: TgpuComputePass, pass: Pass, jobs: number) {
      if (jobs) gen.with(groups[NUMBERS[pass]]!).with(computePass).dispatchWorkgroups((jobs * asked[pass].per) / LANES);
    },

    pipelines: [gen],

    destroy() {
      for (const made of numbers) made.destroy();
    },
  };
}

export type Gen = ReturnType<typeof create>;
