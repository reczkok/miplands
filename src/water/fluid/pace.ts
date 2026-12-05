import { clock } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { PHONE, WATER } from '../../app/reach.ts';
import { LEVEL } from '../../world/cells.ts';
import { BANKED } from '../lakes.ts';
import { keepsOf, PULL, STEP } from './schema.ts';

/**
 * The seconds of water a step runs, its share of a `STEP`, how far the frame lies past the last
 * step towards the next, which the drawings blend the last two steps' depths by, and the level of
 * the lake whose reservoir owns tiles past the fine water.
 */
const Pace = d.struct({ step: d.f32, share: d.f32, alpha: d.f32, lake: d.f32 });

/**
 * The most steps a frame catches up on, in 60ths of a second: a phone gives up sooner, so a slow
 * frame's steps cannot make the next slower still.
 */
const CATCHES_UP = PHONE ? 2 : 3;

/**
 * How many steps the water takes in each 60th of a second, and the clock that runs them, which
 * gives a slow frame as many seconds of steps as 60 a second would, up to `CATCHES_UP`; with what
 * the kernels read of it to keep a second of water the same at every setting.
 */
export function create(root: TgpuRoot) {
  let steps: number = WATER;
  let sim = clock.fixedStep({ step: STEP / steps, maxSteps: CATCHES_UP * steps });
  const pace = { step: sim.step, share: 1 / steps, alpha: 0, lake: LEVEL };
  const paced = root.createUniform(Pace, pace);
  /** The water's time in seconds, which a lake's fronts are timed by. */
  let seconds = 0;

  /** What lasts a step of what lasts a `STEP` at a share `keeps`. */
  const lasting = (keeps: number) => {
    'use gpu';
    return std.pow(keeps, paced.$.share);
  };
  /** The flows of a column's ground space from the last step's, the falls across its sides and their depths. */
  const pulled = (kept: d.v4f, falls: d.v4f, deep: d.v4f, open: d.v4f) => {
    'use gpu';
    const keeps = std.pow(d.vec4f(keepsOf(deep.x), keepsOf(deep.y), keepsOf(deep.z), keepsOf(deep.w)), d.vec4f(paced.$.share));
    return (kept * keeps + falls * deep * (paced.$.step * PULL)) * open;
  };
  /** Flows out scaled so they send no more than `water` in a step. */
  const limitedFlow = (out: d.v4f, water: number) => {
    'use gpu';
    return out * std.min(1, water / std.max(std.dot(out, d.vec4f(paced.$.step)), 1e-6));
  };
  /**
   * The water a pour adds to a column in a step: its rate, or with a `top`, toward the top and no
   * further, filling up to it, or with a negative rate drawing down to it.
   */
  const pouredStep = (rate: number, top: number, ground: number, water: number) => {
    'use gpu';
    const step = paced.$.step * rate;
    return std.select(step, std.clamp(std.max(top - ground, 0) - water, std.min(step, 0), std.max(step, 0)), top > 0);
  };
  /** The water `flux` sends to a lake's reservoir across the sides `lake` marks in a step, in `BANKED.faces` units as a u32 that wraps. */
  const bankedOf = (flux: d.v4f, lake: d.v4f) => {
    'use gpu';
    return d.u32(d.i32(std.round(std.dot(flux, lake) * paced.$.step * BANKED.faces)));
  };

  return {
    paced,
    lasting,
    pulled,
    limitedFlow,
    pouredStep,
    bankedOf,
    get steps() {
      return steps;
    },
    set steps(value: number) {
      if (value === steps) return;
      steps = value;
      sim = clock.fixedStep({ step: STEP / steps, maxSteps: CATCHES_UP * steps });
      pace.step = sim.step;
      pace.share = 1 / steps;
    },
    /** The seconds a step runs. */
    get step() {
      return sim.step;
    },
    get seconds() {
      return seconds;
    },
    /** The steps due over `dt` seconds, with the frame's blend and the lake's level sent for them. */
    advance(dt: number, lake: number) {
      const due = sim.update(dt);
      seconds += due * sim.step;
      pace.alpha = sim.alpha;
      pace.lake = lake;
      paced.write(pace);
      return due;
    },
  };
}
export type Pace = ReturnType<typeof create>;
