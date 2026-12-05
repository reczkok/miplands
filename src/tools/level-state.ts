import type { Target } from '../sim/player.ts';
import * as padOf from './level.ts';

/**
 * What Level or Grade holds between presses: nothing yet; the height Level sampled where it aimed,
 * which it paints pads at; Grade's start; or both its ends, ready to grade.
 */
export type Hand =
  | { readonly is: 'empty' }
  | { readonly is: 'pinned'; readonly level: number }
  | { readonly is: 'started'; readonly a: padOf.End }
  | { readonly is: 'spanned'; readonly a: padOf.End; readonly b: padOf.End };

/** Where Level stands: nothing aimed at, aiming before a height is sampled, waiting for land work to go in, blocked and why, or ready to apply. */
export type LevelStanding = { readonly is: 'none' | 'aiming' | 'pending' | 'blocked' | 'ready'; readonly reason?: string };

/**
 * Where Grade stands: nothing aimed at; aiming for its start, or for its end with the strip to the
 * aim shown, blocked and why; waiting for land work to go in, blocked and why, or ready to apply.
 */
export type GradeStanding = { readonly is: 'none' | 'start' | 'end' | 'pending' | 'blocked' | 'ready'; readonly reason?: string };

/** The grade a press on both ends fires: its ends and its width as pressed. */
export type Fired = { readonly a: padOf.End; readonly b: padOf.End; readonly width: number };

/** What Level and Grade read of the brushes, live: brush mode, the brush chosen, the aim, the width, and whether land ticks are still queued. */
export interface Brushes {
  readonly on: boolean;
  readonly brush: string;
  readonly target: Readonly<Target & { found: boolean }>;
  readonly radius: number;
  readonly busy: boolean;
}

const EMPTY: Hand = { is: 'empty' };

/** The end of a grade an aim would set: its column and the top of the cell aimed at. */
const endAt = (target: Target): padOf.End => [target.x, target.y + 1, target.z];

/**
 * Level's and Grade's hand and the plan it shows on the shelf, made again only where what it is
 * made from or the land under it changed.
 */
export function create(reads: padOf.Reads, shelf: { show(plan: padOf.Plan | undefined, look: number): void }, adopted: () => number, brushes: Brushes) {
  let hand: Hand = EMPTY;
  let fired: Fired | undefined;
  /** The plan and what it was made from, how many plans were made, and the plan and look the shelf shows. */
  let made: { readonly plan: padOf.Plan; readonly key: string } | undefined;
  let makes = 0;
  let shown = '';

  const startOf = () => (hand.is === 'started' || hand.is === 'spanned' ? hand.a : undefined);
  const levelOf = () => (hand.is === 'pinned' ? hand.level : undefined);

  function levelStanding(): LevelStanding {
    const { target, busy } = brushes;
    if (!target.found) return { is: 'none' };
    if (target.ny < 0) return { is: 'blocked', reason: 'Aim at ground' };
    if (hand.is !== 'pinned') return { is: 'aiming' };
    if (busy || !made || made.plan.waiting) return { is: 'pending' };
    return made.plan.blocked ? { is: 'blocked', reason: made.plan.blocked } : { is: 'ready' };
  }

  function gradeStanding(): GradeStanding {
    const { target, busy } = brushes;
    if (hand.is !== 'spanned') {
      if (!target.found) return { is: 'none' };
      if (target.ny < 0) return { is: 'blocked', reason: 'Aim at ground' };
      return hand.is === 'started' ? { is: 'end', reason: made?.plan.blocked } : { is: 'start' };
    }
    if (busy || fired || !made || made.plan.waiting) return { is: 'pending' };
    return made.plan.blocked ? { is: 'blocked', reason: made.plan.blocked } : { is: 'ready' };
  }

  /**
   * Makes the plan again where what it is made from changed, the land under it too, and shows it
   * as the standing says: Level's pad at the aim; Grade's footprint at the aim before its start,
   * then its strip from the start to the aim or the end set.
   */
  function update() {
    const { on, brush, target, radius } = brushes;
    const fixed = brush === 'grade' && hand.is === 'spanned';
    if (!on || (brush !== 'level' && brush !== 'grade') || !(fixed || (target.found && target.ny >= 0))) made = undefined;
    else {
      const a = startOf();
      const to = hand.is === 'spanned' ? hand.b : endAt(target);
      const aimed = fixed ? [] : [target.x, target.z, target.y];
      const key = [brush, ...aimed, radius, levelOf(), ...(a ?? []), ...to, adopted(), ...reads.player()].join();
      if (!made || made.key !== key || padOf.staleOf(made.plan, reads)) {
        const plan = brush === 'level' || !a ? padOf.planOf(reads, target.x, target.z, target.y, radius, levelOf()) : padOf.gradeOf(reads, a, to, radius);
        made = { plan, key };
        makes++;
      }
    }
    const state = brush === 'grade' ? gradeStanding().is : levelStanding().is;
    const look = state === 'ready' ? 1 : state === 'aiming' || state === 'start' || state === 'end' ? 0.8 : 0.45;
    const showing = made ? `${makes}/${look}` : '';
    if (showing === shown) return;
    shown = showing;
    shelf.show(made?.plan, look);
  }

  return {
    update,
    levelStanding,
    gradeStanding,
    /** The height Level paints pads at, once sampled. */
    get level() {
      return levelOf();
    },
    /** Drops what the hand holds, as taking another brush does. */
    reset() {
      hand = EMPTY;
    },
    /** Samples Level's height at the cell aimed at, the top of it. */
    sample() {
      hand = { is: 'pinned', level: brushes.target.y + 1 };
      update();
    },

    /**
     * Grade's press: sets its start, its end, then fires the grade; `inverse` steps back, from the
     * end set to the start, from the start to nothing. Returns why a press does nothing yet.
     */
    press(inverse: boolean): string | undefined {
      if (inverse) {
        hand = hand.is === 'spanned' ? { is: 'started', a: hand.a } : EMPTY;
        update();
        return undefined;
      }
      const state = gradeStanding();
      if (state.is === 'none') return 'No land in reach';
      if (state.is === 'start' || state.is === 'end') {
        if (state.is === 'end' && state.reason) return state.reason;
        const at = endAt(brushes.target);
        hand = hand.is === 'started' ? { is: 'spanned', a: hand.a, b: at } : { is: 'started', a: at };
        update();
        return undefined;
      }
      if (state.is !== 'ready' || hand.is !== 'spanned') return state.reason ?? 'Wait for the land';
      fired = { a: hand.a, b: hand.b, width: brushes.radius };
      hand = EMPTY;
      return undefined;
    },

    /** The grade a press fired since the last call, handed on once. */
    take() {
      const shot = fired;
      fired = undefined;
      return shot;
    },

    /**
     * Level as the HUD tells it: its standing, the height sampled, the cells it cuts and fills, and
     * whether the level lies under the water over the column aimed at.
     */
    get pad() {
      const plan = made?.plan;
      const level = levelOf();
      const centre = plan ? ((plan.width - 1) >> 1) * (plan.width + 1) : 0;
      const lake = !!plan && level !== undefined && plan.waters[centre]! > plan.tops[centre]! && level < plan.waters[centre]!;
      return { ...levelStanding(), level, cut: plan?.cut ?? 0, fill: plan?.fill ?? 0, lake };
    },

    /** Grade as the HUD tells it, with its ends, the strip's rise over its run and the risers it leaves taller than a jump. */
    get grade() {
      const state = gradeStanding();
      const plan = state.is === 'start' ? undefined : made?.plan;
      const { target } = brushes;
      const start = startOf();
      const end = hand.is === 'spanned' ? hand.b : undefined;
      const b = end ?? (target.found ? endAt(target) : undefined);
      const [rise, run] = start && b ? [b[1] - start[1], Math.round(Math.hypot(b[0] - start[0], b[2] - start[2]))] : [0, 0];
      return { ...state, start, end, rise, run, cut: plan?.cut ?? 0, fill: plan?.fill ?? 0, steep: plan?.steep ?? 0 };
    },
  };
}
