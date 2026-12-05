import type { Frame } from '@typegpu/kit';
import type { Fluid } from '../water/fluid.ts';
import * as basinOf from './basin.ts';

/**
 * How fast a fill pours or drains the columns it fills from, in cells a second; the most seconds it
 * runs; how near its level, in cells, every column of the basin the CPU knows must stand for it to
 * end; and how often, in seconds, it looks.
 */
const FILL = { rate: 40, seconds: 90, near: 0.05, every: 0.5 };

/** Where a fill aims: the column before the face aimed at and the level it fills to. */
export type FillAt = Omit<basinOf.Aim, 'ticket'>;

type Answer = ReturnType<typeof basinOf.answerOf>;
type Stream = NonNullable<ReturnType<Fluid['stream']>>;
type Running = basinOf.Running & { readonly streams: readonly Stream[] };

/** A search the GPU was asked, with the land's revision and the fills' version it was asked under. */
type Asked = { readonly aim: basinOf.Aim; readonly revision: string; readonly version: number };

/** The search for the basins beside an aim: none yet, asked, or answered. */
type Search = { readonly is: 'none' } | (Asked & { readonly is: 'asked' }) | (Asked & { readonly is: 'answered'; readonly answer: Answer });

/**
 * The look at how near their levels the running fills stand: resting `looked` seconds since the
 * last look began, due, or out to the GPU under `ticket` while the fills stood at `version`.
 */
type Watch =
  | { readonly is: 'resting'; readonly looked: number }
  | { readonly is: 'due' }
  | { readonly is: 'looking'; readonly ticket: number; readonly version: number; readonly looked: number };

function resultOf(state: number) {
  if (state & basinOf.State.open) return 'spills over, aim lower';
  if (state & basinOf.State.beyond) return 'beyond loaded land';
  if (state & basinOf.State.waiting) return 'water backing pending';
  if (state & basinOf.State.cold) return 'outside active water';
  return 'no basin beside aim';
}

/**
 * The fill brush's work on the GPU basin search: the search where it aims, the press waiting for
 * its answer to pour, the fills running, each a pour and a drain held at its level, and the looks
 * that end them once their basins stand full.
 */
export function create(basin: NonNullable<ReturnType<typeof basinOf.create>>, ground: basinOf.Ground, stream: Fluid['stream']) {
  let search: Search = { is: 'none' };
  let watch: Watch = { is: 'resting', looked: 0 };
  /** Where the fill brush aims this frame, while the ghost shows its basins. */
  let aimed: FillAt | undefined;
  /** A press waiting for the search where it aimed to answer before it pours. */
  let pressed: FillAt | undefined;
  const running = new Map<number, Running>();
  /** Moves on whenever a fill starts or ends, which every search and look answers for. */
  let version = 0;
  let tickets = 0;
  /** The revision and level the basins' field was last laid out for: a search elsewhere lays it out again. */
  let layout = '';
  /** Whether the ghost wrote over the basins' faces since they were last painted. */
  let overdrawn = false;
  /** What the last press did, for the readout. */
  let last = '';

  const matches = (at: FillAt, revision: string) =>
    search.is !== 'none' && search.revision === revision && search.version === version && search.aim.x === at.x && search.aim.z === at.z && search.aim.level === at.level;

  function end(slot: number) {
    const fill = running.get(slot);
    if (!fill) return;
    for (const each of fill.streams) each.stop();
    running.delete(slot);
    version++;
  }

  /** Starts a fill for each basin an answer found, in the slots free once those it replaces end, and gives the slots each took. */
  function pour(found: Answer, level: number, corner: readonly [number, number]) {
    for (const slot of running.keys()) if (found.components.some(({ replaces }) => (replaces & (1 << slot)) !== 0)) end(slot);
    const retained: number[] = [];
    for (const { x, z, ground: floor, reach } of found.components) {
      let slot = 0;
      while (slot < basinOf.SLOTS && running.has(slot)) slot++;
      let streams: Stream[] = [];
      if (slot < basinOf.SLOTS) {
        // A pour and a drain together hold the basin at its level, or neither starts
        const pouring = stream(x + 0.5, z + 0.5, { seconds: FILL.seconds, reach, water: FILL.rate, y: floor + 0.5, top: level });
        const draining = pouring ? stream(x + 0.5, z + 0.5, { seconds: FILL.seconds, reach, water: -FILL.rate, y: floor + 0.5, top: level }) : undefined;
        if (pouring && draining) streams = [pouring, draining];
        else pouring?.stop();
      }
      retained.push(streams.length ? slot : basinOf.SLOTS);
      if (streams.length) {
        running.set(slot, { slot, corner, level, streams });
        version++;
      }
    }
    last = retained.some((slot) => slot < basinOf.SLOTS) ? `${found.count} columns` : 'too many pours';
    return retained;
  }

  return {
    initAsync: () => basin.initAsync(),

    /** Reads what the GPU answered, ends the fills that stand full or ran out, and says when to look again. */
    settle(dt: number) {
      const packet = basin.read();
      if (packet) {
        if (search.is !== 'none' && packet[0] === search.aim.ticket) search = { ...search, is: 'answered', answer: basinOf.answerOf(packet) };
        const sample = basinOf.settledOf(packet);
        if (watch.is === 'looking' && sample.ticket === watch.ticket) {
          if (watch.version === version) {
            for (const [slot, fill] of running) {
              if (sample.max[slot]! < FILL.near && !fill.streams.some((each) => each.state.kind === 'blocked')) end(slot);
            }
          }
          watch = { is: 'resting', looked: watch.looked };
        }
      }
      for (const [slot, fill] of running) if (fill.streams.every((each) => each.state.kind === 'ended')) end(slot);
      if (running.size === 0) watch = watch.is === 'looking' ? { ...watch, looked: 0 } : { is: 'resting', looked: 0 };
      else if (watch.is === 'looking') watch = { ...watch, looked: watch.looked + dt };
      else if (watch.is === 'resting') watch = watch.looked + dt >= FILL.every ? { is: 'due' } : { is: 'resting', looked: watch.looked + dt };
    },

    /** Has the next frame pour where a press aimed, once the search there answers. */
    press(at: FillAt) {
      pressed = at;
    },

    /** The ghost drew over the basins' faces, which the next search where the fill aims paints again. */
    overdraw() {
      overdrawn = true;
    },

    /**
     * Records the frame's basin work, `aim` where the fill brush aims while the ghost shows its
     * basins: a press's pour once its search answers, a search where the aim or the land moved, and
     * a look at the running fills when one is due.
     */
    record(frame: Frame, aim: FillAt | undefined) {
      aimed = aim;
      if (!aimed && !pressed && watch.is === 'resting') return;
      const revision = ground.revision();
      let retained: number[] | undefined;
      if (pressed && search.is === 'answered' && matches(pressed, revision)) {
        if (search.answer.state === basinOf.State.closed) retained = pour(search.answer, pressed.level, ground.origin());
        else last = resultOf(search.answer.state);
        pressed = undefined;
      }
      const wanted = pressed ?? aimed;
      const repaint = aimed !== undefined && overdrawn;
      let asked: basinOf.Aim | undefined;
      let cold = false;
      if (wanted && (!matches(wanted, revision) || repaint)) {
        const laid = `${revision}/${wanted.level}`;
        cold = laid !== layout;
        layout = laid;
        asked = { ...wanted, ticket: ++tickets };
        search = { is: 'asked', aim: asked, revision, version };
        overdrawn = false;
      }
      let look = 0;
      if (watch.is === 'due' && running.size > 0) {
        look = ++tickets;
        watch = { is: 'looking', ticket: look, version, looked: 0 };
      }
      if (asked || retained || look) basin.record(frame, asked, cold, [...running.values()], retained, look, repaint);
      else basin.capture(frame);
    },

    /** Whether the frames must still record the basin work: a press waits or fills run. */
    get busy() {
      return pressed !== undefined || running.size > 0;
    },
    /** Whether the ghost shows the basins where the fill aims. */
    get shows() {
      return aimed !== undefined;
    },
    /** How many faces the ghost draws for the basins shown. */
    get faces() {
      return aimed !== undefined && search.is === 'answered' ? 2 * search.answer.count : 0;
    },
    /** Whether the answer where the fill aims or a press waits is still being searched for. */
    get laying() {
      return (aimed !== undefined || pressed !== undefined) && search.is !== 'answered';
    },
    /** How many fills run. */
    get running() {
      return running.size;
    },
    /** What the last press did, for the readout. */
    get last() {
      return last;
    },
    /** The search's answer at `at`, if it was asked there and has answered, with its result in words where it found no columns. */
    answerAt(at: FillAt) {
      if (search.is !== 'answered' || search.aim.x !== at.x || search.aim.z !== at.z || search.aim.level !== at.level) return undefined;
      return { columns: search.answer.count, status: search.answer.count ? '' : resultOf(search.answer.state) };
    },
  };
}

export type Fill = ReturnType<typeof create>;
