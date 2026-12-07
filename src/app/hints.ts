export type Verb = 'walk' | 'dig' | 'place' | 'wings' | 'dive' | 'fly' | 'speed' | 'charge' | 'set' | 'big' | 'water' | 'hour' | 'brushes';

export const VERBS: readonly Verb[] = [
  'walk',
  'dig',
  'place',
  'wings',
  'dive',
  'fly',
  'speed',
  'brushes',
  'water',
  'charge',
  'set',
  'big',
  'hour',
];

export const TRAIL: readonly Verb[] = ['dig', 'place', 'wings', 'dive', 'charge'];

const LEARNED = 3;
// Timing thresholds are in seconds of play
const PATIENCE = 25;
const TOLD = 8;
const CALM = 2.5;
const LINGER = 1.5;
const DUSK_AFTER = 120;

export interface Moment {
  playing: boolean;
  aiming: boolean;
  editing: boolean;
  falling: boolean;
  gliding: boolean;
  flying: boolean;
  dusk: boolean;
}

const building = (moment: Moment) => moment.aiming && !moment.editing;

// Earlier entries take priority when several prompts apply
const MOMENTS: readonly [Verb, (moment: Moment, tried: (verb: Verb) => boolean) => boolean][] = [
  ['dive', (moment) => moment.gliding],
  ['wings', (moment) => moment.falling],
  ['walk', (moment) => !moment.gliding && !moment.flying],
  ['speed', (moment) => moment.flying],
  ['dig', building],
  ['place', (moment, tried) => building(moment) && tried('dig')],
  ['hour', (moment) => moment.dusk],
];
// Pause the trail timer until the current step is possible
const WAITS: Partial<Record<Verb, (moment: Moment) => boolean>> = { dig: (moment) => !moment.editing, place: building };

export interface Saved {
  uses: Partial<Record<Verb, number>>;
  skipped: Verb[];
  told?: Verb[];
  visits?: number;
}

export function create(saved: Saved = { uses: {}, skipped: [] }, keep: (saved: Saved) => void = () => {}) {
  const uses: Partial<Record<Verb, number>> = { ...saved.uses };
  const skipped = new Set(saved.skipped);
  const told = new Set(saved.told);
  let visits = saved.visits ?? 0;

  const walking = visits === 0;
  let begun = false;
  let prompt: Verb | undefined;

  let quiet = Infinity;
  let calm = Infinity;
  let shown = 0;
  let showing: Verb | undefined;
  let played = 0;
  const up = new Map<Verb, number>();
  const count = (verb: Verb) => uses[verb] ?? 0;
  const taught = (verb: Verb) => count(verb) > 0 || told.has(verb);
  const learned = () => TRAIL.filter((verb) => count(verb) > 0).length >= LEARNED;

  // Skipping dig must also skip place, which requires a successful dig
  const step = () =>
    walking && !learned()
      ? TRAIL.find((verb) => count(verb) === 0 && !skipped.has(verb) && (verb !== 'place' || count('dig') > 0))
      : undefined;
  const saving = (): Saved => ({ uses: { ...uses }, skipped: [...skipped], told: [...told], visits });

  return {
    use(verb: Verb) {
      uses[verb] = count(verb) + 1;
      calm = 0;
      if (prompt === verb) prompt = undefined;
      if (uses[verb] === 1) keep(saving());
      return uses[verb] === 1;
    },
    begin() {
      if (begun) return;
      begun = true;
      visits++;
      keep(saving());
    },
    tried: (verb: Verb) => count(verb) > 0,
    untried: () => VERBS.filter((verb) => count(verb) === 0),
    get finished() {
      return step() === undefined;
    },
    get saved(): Saved {
      return saving();
    },

    update(dt: number, moment: Moment) {
      calm += dt;
      if (!moment.playing) return { prompt: undefined, step: undefined };
      played += dt;
      const patient = step() === undefined || played > DUSK_AFTER;
      const wanted = MOMENTS.find(
        ([verb, now]) => !taught(verb) && (verb !== 'hour' || patient) && now(moment, (tried) => count(tried) > 0),
      )?.[0];

      // An active prompt can finish during an action. Only a new prompt needs a quiet interval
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
