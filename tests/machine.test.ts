import { expect, it } from 'vitest';
import { type Event, NEGOTIATING, RECOVERIES, type State, transition } from '../src/app/machine.ts';

const run = (events: readonly Event[], from: State = NEGOTIATING) => events.reduce(transition, from);
/** A loss in `generation` and its teardown, the device gone for `reason`. */
const lose = (generation: number, pending?: string, reason = 'unknown'): Event[] => [
  { type: 'loss', generation, ...(pending && { pending }) },
  { type: 'torn', generation, reason },
];

it('recovers a loss in play, and a different loss while the next world warms', () => {
  const recovering = run([{ type: 'adapter' }, { type: 'ready', generation: 1 }, ...lose(1)]);
  expect(recovering).toEqual({
    state: 'recovering',
    generation: 2,
    used: 1,
    cause: { phase: 'playable', reason: 'unknown', pending: 'frames' },
  });
  const again = run([{ type: 'adapter' }, ...lose(2, 'Mushroom')], recovering);
  expect(again).toMatchObject({ state: 'recovering', generation: 3, used: 2, cause: { phase: 'warming', pending: 'Mushroom' } });
});

it('stops on a loss while warming that repeats the one before it', () => {
  const warming = run([{ type: 'adapter' }, ...lose(1, 'derive'), { type: 'adapter' }]);
  expect(run(lose(2, 'derive'), warming)).toMatchObject({ state: 'stopped', why: 'lost', repeated: true });
  expect(run(lose(2, 'faces'), warming)).toMatchObject({ state: 'recovering', generation: 3 });
});

it('drops an older generation’s events', () => {
  const warming = run([{ type: 'adapter' }, ...lose(1), { type: 'adapter' }]);
  expect(run([{ type: 'ready', generation: 1 }, ...lose(1), { type: 'error', generation: 1, error: new Error('late') }], warming)).toBe(
    warming,
  );
});

it('stops once the page has spent its recoveries, which never refill', () => {
  let state = run([{ type: 'adapter' }]);
  for (let generation = 1; generation <= RECOVERIES; generation++)
    state = run([{ type: 'ready', generation }, ...lose(generation), { type: 'adapter' }], state);
  expect(state).toMatchObject({ state: 'warming', generation: RECOVERIES + 1, used: RECOVERIES });
  expect(run([{ type: 'ready', generation: RECOVERIES + 1 }, ...lose(RECOVERIES + 1)], state)).toMatchObject({
    state: 'stopped',
    why: 'lost',
    repeated: false,
  });
});

it('stops on an error that is not a loss, and on an adapter that cannot hold the reach', () => {
  expect(run([{ type: 'adapter' }, { type: 'error', generation: 1, error: 'bad' }])).toEqual({
    state: 'stopped',
    why: 'error',
    error: 'bad',
    phase: 'warming',
  });
  const recovering = run([{ type: 'adapter' }, { type: 'ready', generation: 1 }, ...lose(1)]);
  expect(run([{ type: 'refused', message: 'short' }], recovering)).toEqual({ state: 'stopped', why: 'short', message: 'short' });
  expect(run([{ type: 'refused' }], recovering)).toEqual({ state: 'stopped', why: 'no adapter' });
});
