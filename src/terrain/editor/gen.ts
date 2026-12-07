import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { columnAt, UNBLASTED } from '../../world/land.ts';
import { type Pool } from './derive.ts';
import { type Context, GENERATED } from './schema.ts';

/** Requests are padded to whole workgroups */
const LANES = 64;
export const ASK = { none: 0, burnt: 1, unburnt: 2, skipped: 3 } as const;
/** NOT_ASKED leaves the output untouched. SKIP writes the SKIPPED sentinel */
export const NOT_ASKED = d.vec4i(0, 0, 1, ASK.none);
export const SKIP = d.vec4i(0, 0, 1, ASK.skipped);
export const SKIPPED = 0xffffffff;

/**
 * per must be a multiple of LANES. at returns the world column in xy, its spacing in z,
 * and the sample mode in w
 */
export interface Asked {
  readonly jobs: number;
  readonly per: number;
  readonly at: (job: number, i: number) => d.v4i;
}

const PASSES = ['survey', 'derive', 'bed', 'sides', 'lay'] as const;
export type Pass = (typeof PASSES)[number];
const NUMBERS = Object.fromEntries(PASSES.map((pass, n) => [pass, n])) as Record<Pass, number>;

const Passing = tgpu.bindGroupLayout({ pass: { uniform: d.u32 } });

export function create(root: TgpuRoot, { blastedAt }: Context, { generating }: Pool, asked: Readonly<Record<Pass, Asked>>) {
  for (const pass of PASSES) {
    const { jobs, per } = asked[pass];
    if (per % LANES !== 0 || jobs * per > GENERATED)
      throw new Error(`The generator's ${pass} pass asks for ${jobs} jobs of ${per} columns, past its ${GENERATED}`);
  }
  const { survey, derive, bed, sides, lay } = asked;
  const numbers = PASSES.map((pass) => root.createUniform(d.u32, NUMBERS[pass]));
  const groups = numbers.map((pass) => root.createBindGroup(Passing, { pass }));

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

  /** Share one terrain evaluation across request types to limit shader inlining */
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
    record(computePass: TgpuComputePass, pass: Pass, jobs: number) {
      if (jobs)
        gen
          .with(groups[NUMBERS[pass]]!)
          .with(computePass)
          .dispatchWorkgroups((jobs * asked[pass].per) / LANES);
    },

    pipelines: [gen],

    destroy() {
      for (const made of numbers) made.buffer.destroy();
    },
  };
}
