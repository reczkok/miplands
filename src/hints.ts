/**
 * What the HUD teaches and when: a prompt under the crosshair the moment a verb becomes possible,
 * retired after `RETIRED` uses, and a first-minute trail of a few steps shown only while no prompt
 * is up, so the two never say the same thing at once. It keeps how often each verb was used, which
 * the page saves between visits.
 */

/** The verbs the HUD teaches. */
export type Verb = 'walk' | 'dig' | 'place' | 'wings' | 'dive' | 'fly' | 'speed' | 'charge' | 'set' | 'big' | 'heap' | 'spring' | 'hour' | 'brushes';

/** The first minute's path, in order. */
export const TRAIL: readonly Verb[] = ['dig', 'place', 'wings', 'dive', 'charge'];
/** The verbs a phone has no control for. */
const DESK_ONLY: readonly Verb[] = ['speed'];
/** Uses that retire a verb's prompt. */
const RETIRED = 2;
/** Seconds the trail shows a step before it moves on, leaving the step untried. */
const PATIENCE = 90;
/** Seconds a prompt stays after its moment passes, and the trail waits after it. */
const LINGER = 1.5;

/** What the player is doing this frame, as far as prompts care. */
export interface Moment {
  /** Whether the view is in play: the pointer locked or the screen touched. */
  playing: boolean;
  /** Whether a cell is in reach at the crosshair. */
  aiming: boolean;
  /** Falling fast enough for wings to open. */
  falling: boolean;
  gliding: boolean;
  flying: boolean;
  /** Evening, before the night. */
  dusk: boolean;
  /** Played by touch, which has no control for some verbs. */
  touch: boolean;
}

/** The prompt a moment calls for, most pressing first. */
const MOMENTS: readonly [Verb, (moment: Moment) => boolean][] = [
  ['dive', (moment) => moment.gliding],
  ['wings', (moment) => moment.falling],
  ['walk', (moment) => !moment.gliding && !moment.flying],
  ['speed', (moment) => moment.flying],
  ['hour', (moment) => moment.dusk],
  ['dig', (moment) => moment.aiming],
  ['place', (moment) => moment.aiming],
];

/** What a page saves of the hints. */
export interface Saved {
  uses: Partial<Record<Verb, number>>;
  skipped: Verb[];
}

/** Every verb the HUD teaches, in the book's order. */
export const VERBS: readonly Verb[] = ['walk', 'dig', 'place', 'wings', 'dive', 'fly', 'speed', 'heap', 'brushes', 'charge', 'set', 'big', 'spring', 'hour'];

export function create(saved: Saved = { uses: {}, skipped: [] }) {
  const uses: Partial<Record<Verb, number>> = { ...saved.uses };
  const skipped = new Set(saved.skipped);
  let prompt: Verb | undefined;
  /** Seconds since a moment last called for a prompt, and the current trail step has been shown. */
  let quiet = Infinity;
  let shown = 0;
  let showing: Verb | undefined;
  const count = (verb: Verb) => uses[verb] ?? 0;
  const step = () => TRAIL.find((verb) => count(verb) === 0 && !skipped.has(verb));

  return {
    /** Counts a use; true the first time. */
    use(verb: Verb) {
      uses[verb] = count(verb) + 1;
      if (prompt === verb && count(verb) >= RETIRED) prompt = undefined;
      return uses[verb] === 1;
    },
    /** Whether a verb was ever used. */
    tried: (verb: Verb) => count(verb) > 0,
    /** The verbs a player on this platform has not tried yet. */
    untried: (touch: boolean) => VERBS.filter((verb) => count(verb) === 0 && !(touch && DESK_ONLY.includes(verb))),
    /** Whether every step of the trail was taken or passed. */
    get finished() {
      return step() === undefined;
    },
    /** What to save. */
    get saved(): Saved {
      return { uses: { ...uses }, skipped: [...skipped] };
    },

    /** Picks what shows this frame: a prompt, else the trail's current step, else nothing. */
    update(dt: number, moment: Moment) {
      if (!moment.playing) return { prompt: undefined, step: undefined };
      const wanted = MOMENTS.find(([verb, now]) => count(verb) < RETIRED && !(moment.touch && DESK_ONLY.includes(verb)) && now(moment))?.[0];
      if (wanted) {
        prompt = wanted;
        quiet = 0;
      } else {
        quiet += dt;
        if (quiet > LINGER) prompt = undefined;
      }
      let current = prompt === undefined && quiet > LINGER * 2 ? step() : undefined;
      if (current !== showing) shown = 0;
      showing = current;
      if (current) {
        shown += dt;
        if (shown > PATIENCE) {
          skipped.add(current);
          shown = 0;
          current = step();
        }
      }
      return { prompt, step: current };
    },
  };
}
