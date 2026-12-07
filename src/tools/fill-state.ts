import type { Frame } from '@typegpu/kit';
import type { Fluid } from '../water/fluid.ts';
import * as basinOf from './basin.ts';

const FILL = { rate: 40, seconds: 90, near: 0.05, every: 0.5 };

export type FillAt = Omit<basinOf.Aim, 'ticket'>;

type Answer = ReturnType<typeof basinOf.answerOf>;
type Stream = NonNullable<ReturnType<Fluid['stream']>>;
type Running = basinOf.Running & { readonly streams: readonly Stream[] };

type Asked = { readonly aim: basinOf.Aim; readonly revision: string; readonly version: number };

type Search = { readonly is: 'none' } | (Asked & { readonly is: 'asked' }) | (Asked & { readonly is: 'answered'; readonly answer: Answer });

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

export function create(basin: NonNullable<ReturnType<typeof basinOf.create>>, ground: basinOf.Ground, stream: Fluid['stream']) {
  let search: Search = { is: 'none' };
  let watch: Watch = { is: 'resting', looked: 0 };
  let aimed: FillAt | undefined;
  let pressed: FillAt | undefined;
  const running = new Map<number, Running>();

  // Any change to the set of fills invalidates outstanding GPU results
  let version = 0;
  let tickets = 0;
  let layout = '';
  // Brush and basin previews share a face buffer
  let overdrawn = false;
  let last = '';

  const matches = (at: FillAt, revision: string) =>
    search.is !== 'none' &&
    search.revision === revision &&
    search.version === version &&
    search.aim.x === at.x &&
    search.aim.z === at.z &&
    search.aim.level === at.level;

  function end(slot: number) {
    const fill = running.get(slot);
    if (!fill) return;
    for (const each of fill.streams) each.stop();
    running.delete(slot);
    version++;
  }

  function pour(found: Answer, level: number, corner: readonly [number, number]) {
    for (const slot of running.keys()) if (found.components.some(({ replaces }) => (replaces & (1 << slot)) !== 0)) end(slot);
    const retained: number[] = [];
    for (const { x, z, ground: floor, reach } of found.components) {
      let slot = 0;
      while (slot < basinOf.SLOTS && running.has(slot)) slot++;
      let streams: Stream[] = [];
      if (slot < basinOf.SLOTS) {
        // Start the pour and drain as a pair so the surface can settle from either side
        const pouring = stream(x + 0.5, z + 0.5, { seconds: FILL.seconds, reach, water: FILL.rate, y: floor + 0.5, top: level });
        const draining = pouring
          ? stream(x + 0.5, z + 0.5, { seconds: FILL.seconds, reach, water: -FILL.rate, y: floor + 0.5, top: level })
          : undefined;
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

    settle(dt: number) {
      const packet = basin.read();
      if (packet) {
        if (search.is !== 'none' && packet[0] === search.aim.ticket)
          search = { ...search, is: 'answered', answer: basinOf.answerOf(packet) };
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
      else if (watch.is === 'resting')
        watch = watch.looked + dt >= FILL.every ? { is: 'due' } : { is: 'resting', looked: watch.looked + dt };
    },

    press(at: FillAt) {
      pressed = at;
    },

    overdraw() {
      overdrawn = true;
    },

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

    get busy() {
      return pressed !== undefined || running.size > 0;
    },
    get shows() {
      return aimed !== undefined;
    },
    get faces() {
      return aimed !== undefined && search.is === 'answered' ? 2 * search.answer.count : 0;
    },
    get laying() {
      return (aimed !== undefined || pressed !== undefined) && search.is !== 'answered';
    },
    get running() {
      return running.size;
    },
    get last() {
      return last;
    },

    answerAt(at: FillAt) {
      if (search.is !== 'answered' || search.aim.x !== at.x || search.aim.z !== at.z || search.aim.level !== at.level) return undefined;
      return { columns: search.answer.count, status: search.answer.count ? '' : resultOf(search.answer.state) };
    },
  };
}

export type Fill = ReturnType<typeof create>;
