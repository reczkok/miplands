/**
 * What the HUD teaches and when: a prompt under the crosshair the moment a verb becomes possible,
 * shown once, and a first-visit trail of a few steps shown only while no prompt is up, so the two
 * never say the same thing at once. A prompt retires at the verb's first use, or once it has been up
 * for `TOLD` seconds, and never starts while the player is busy acting. The trail runs only in the
 * first visit and ends once most of its steps are taken. What was taught is saved between visits.
 */

/** The verbs the HUD teaches. */
export type Verb = 'walk' | 'dig' | 'place' | 'wings' | 'dive' | 'fly' | 'speed' | 'charge' | 'set' | 'big' | 'water' | 'hour' | 'brushes';

/** The first visit's path, in order. */
export const TRAIL: readonly Verb[] = ['dig', 'place', 'wings', 'dive', 'charge'];
/** Trail steps taken that end the trail for good. */
const LEARNED = 3;
/** Seconds the trail shows a step before it moves on, leaving the step untried. */
const PATIENCE = 25;
/** Seconds a prompt may stay up in all before it counts as told and never comes back. */
const TOLD = 8;
/** Seconds after a use before a new prompt may start, so prompts never pop up over the action. */
const CALM = 2.5;
/** Seconds a prompt stays after its moment passes, and the trail waits after it. */
const LINGER = 1.5;
/** Seconds of play before the dusk prompt may come while the trail still walks. */
const DUSK_AFTER = 120;

/** What the player is doing this frame, as far as prompts care. */
export interface Moment {
  /** Whether the view is in play: the pointer locked or the screen touched. */
  playing: boolean;
  /** Whether a cell is in reach at the crosshair. */
  aiming: boolean;
  /** Whether a brush is in hand, whose strokes are not digging and placing. */
  editing: boolean;
  /** Falling fast enough for wings to open. */
  falling: boolean;
  gliding: boolean;
  flying: boolean;
  /** Evening, before the night. */
  dusk: boolean;
}

/** Whether digging or placing a block can be done now: blocks in hand, a cell in reach. */
const building = (moment: Moment) => moment.aiming && !moment.editing;

/**
 * The prompt a moment calls for, most pressing first; place only once a dig has gone through, and
 * the hour last, once the trail is done or play has gone on a while.
 */
const MOMENTS: readonly [Verb, (moment: Moment, tried: (verb: Verb) => boolean) => boolean][] = [
  ['dive', (moment) => moment.gliding],
  ['wings', (moment) => moment.falling],
  ['walk', (moment) => !moment.gliding && !moment.flying],
  ['speed', (moment) => moment.flying],
  ['dig', building],
  ['place', (moment, tried) => building(moment) && tried('dig')],
  ['hour', (moment) => moment.dusk],
];
/**
 * The trail's steps that wait for their moment, hidden and their time held until it comes: dig
 * while a brush is in hand, whose words say to look down for a block, and place till one is in reach.
 */
const WAITS: Partial<Record<Verb, (moment: Moment) => boolean>> = { dig: (moment) => !moment.editing, place: building };

/** What a page saves of the hints. */
export interface Saved {
  uses: Partial<Record<Verb, number>>;
  skipped: Verb[];
  /** The prompts that stayed up their whole time unused. */
  told?: Verb[];
  /** The visits begun, of which only the first walks the trail. */
  visits?: number;
}

/** Every verb the HUD teaches, in the book's order. */
export const VERBS: readonly Verb[] = ['walk', 'dig', 'place', 'wings', 'dive', 'fly', 'speed', 'brushes', 'water', 'charge', 'set', 'big', 'hour'];

/** Creates the hints from what was saved, calling `keep` with what to save whenever it changes. */
export function create(saved: Saved = { uses: {}, skipped: [] }, keep: (saved: Saved) => void = () => {}) {
  const uses: Partial<Record<Verb, number>> = { ...saved.uses };
  const skipped = new Set(saved.skipped);
  const told = new Set(saved.told);
  let visits = saved.visits ?? 0;
  /** Whether this visit walks the trail, the first one only, and whether it was counted. */
  const walking = visits === 0;
  let begun = false;
  let prompt: Verb | undefined;
  /** Seconds since a moment last called for a prompt, since the last use, the current trail step has been shown and the prompt has been up. */
  let quiet = Infinity;
  let calm = Infinity;
  let shown = 0;
  let showing: Verb | undefined;
  /** Seconds played this visit. */
  let played = 0;
  const up = new Map<Verb, number>();
  const count = (verb: Verb) => uses[verb] ?? 0;
  const taught = (verb: Verb) => count(verb) > 0 || told.has(verb);
  const learned = () => TRAIL.filter((verb) => count(verb) > 0).length >= LEARNED;
  // Place follows a dig, so a dig left untried takes its place step with it
  const step = () => (walking && !learned() ? TRAIL.find((verb) => count(verb) === 0 && !skipped.has(verb) && (verb !== 'place' || count('dig') > 0)) : undefined);
  const saving = (): Saved => ({ uses: { ...uses }, skipped: [...skipped], told: [...told], visits });

  return {
    /** Counts a use; true the first time. */
    use(verb: Verb) {
      uses[verb] = count(verb) + 1;
      calm = 0;
      if (prompt === verb) prompt = undefined;
      if (uses[verb] === 1) keep(saving());
      return uses[verb] === 1;
    },
    /** Counts this visit as begun, once play starts; the next visit walks no trail. */
    begin() {
      if (begun) return;
      begun = true;
      visits++;
      keep(saving());
    },
    /** Whether a verb was ever used. */
    tried: (verb: Verb) => count(verb) > 0,
    /** The verbs a player on this platform has not tried yet. */
    untried: () => VERBS.filter((verb) => count(verb) === 0),
    /** Whether the trail is over, walked, ended or never begun this visit. */
    get finished() {
      return step() === undefined;
    },
    /** What to save. */
    get saved(): Saved {
      return saving();
    },

    /** Picks what shows this frame: a prompt, else the trail's current step, else nothing. */
    update(dt: number, moment: Moment) {
      calm += dt;
      if (!moment.playing) return { prompt: undefined, step: undefined };
      played += dt;
      const patient = step() === undefined || played > DUSK_AFTER;
      const wanted = MOMENTS.find(([verb, now]) => !taught(verb) && (verb !== 'hour' || patient) && now(moment, (tried) => count(tried) > 0))?.[0];
      // A prompt already up stays through the action; a new one waits for a calm moment
      if (wanted && (wanted === prompt || calm > CALM)) {
        prompt = wanted;
        quiet = 0;
      } else {
        quiet += dt;
        if (quiet > LINGER) prompt = undefined;
      }
      if (prompt) {
        const time = (up.get(prompt) ?? 0) + dt;
        up.set(prompt, time);
        if (time > TOLD) {
          told.add(prompt);
          keep(saving());
          prompt = undefined;
        }
      }
      let current = prompt === undefined && quiet > LINGER * 2 ? step() : undefined;
      // A step waiting for its moment hides and keeps the time it was shown
      const waits = (verb: Verb | undefined) => verb !== undefined && !(WAITS[verb]?.(moment) ?? true);
      if (waits(current)) return { prompt, step: undefined };
      if (current !== showing) shown = 0;
      showing = current;
      if (current) {
        shown += dt;
        if (shown > PATIENCE) {
          skipped.add(current);
          keep(saving());
          shown = 0;
          current = step();
          if (waits(current)) current = undefined;
        }
      }
      return { prompt, step: current };
    },
  };
}
