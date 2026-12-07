import { clock } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { PHONE, WATER } from '../../app/reach.ts';
import { LEVEL } from '../../world/cells.ts';
import { BANKED } from '../lakes.ts';
import { keepsOf, PULL, STEP } from './schema.ts';

/** The renderer interpolates the last two depths by alpha. Share is the fraction of a reference step */
const Pace = d.struct({ step: d.f32, share: d.f32, alpha: d.f32, lake: d.f32 });

/** Limit catch-up work so a slow frame has time to recover */
const CATCHES_UP = PHONE ? 2 : 3;

export function create(root: TgpuRoot) {
  let steps: number = WATER;
  let sim = clock.fixedStep({ step: STEP / steps, maxSteps: CATCHES_UP * steps });
  const pace = { step: sim.step, share: 1 / steps, alpha: 0, lake: LEVEL };
  const paced = root.createUniform(Pace, pace);
  let seconds = 0;

  /** Damping is calibrated per reference step */
  const lasting = (keeps: number) => {
    'use gpu';
    return std.pow(keeps, paced.$.share);
  };

  const pulled = (kept: d.v4f, falls: d.v4f, deep: d.v4f, open: d.v4f) => {
    'use gpu';
    const keeps = std.pow(d.vec4f(keepsOf(deep.x), keepsOf(deep.y), keepsOf(deep.z), keepsOf(deep.w)), d.vec4f(paced.$.share));
    return (kept * keeps + falls * deep * (paced.$.step * PULL)) * open;
  };

  const limitedFlow = (out: d.v4f, water: number) => {
    'use gpu';
    return out * std.min(1, water / std.max(std.dot(out, d.vec4f(paced.$.step)), 1e-6));
  };

  /** A target level caps both filling and draining */
  const pouredStep = (rate: number, top: number, ground: number, water: number) => {
    'use gpu';
    const step = paced.$.step * rate;
    return std.select(step, std.clamp(std.max(top - ground, 0) - water, std.min(step, 0), std.max(step, 0)), top > 0);
  };

  /** Signed reservoir transfers accumulate in a wrapping u32 counter */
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
    get step() {
      return sim.step;
    },
    get seconds() {
      return seconds;
    },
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
