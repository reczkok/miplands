/**
 * The device session's states, as one transition table: negotiating the adapter, warming a world
 * on a device, playable, lost, recovering on a new device in the same page, and stopped. Each
 * device the session asks for is a generation, and every event names the generation it came
 * from: an event from an older one is dropped. A loss is recovered at most `RECOVERIES` times a
 * page, a budget that never refills, and a loss while warming that repeats the loss that started
 * that generation stops at once. The table is pure: the page runs what each state asks.
 */

/** How many times a page rebuilds its world after a lost device. */
export const RECOVERIES = 2;

export type Phase = 'warming' | 'playable';

/** What a loss is known by: where it struck, the device's reason, and the first compile it found pending. */
export interface Signature {
  readonly phase: Phase;
  readonly reason: string;
  readonly pending: string;
}

/** Why the session stopped. */
export type Stop =
  | { readonly why: 'error'; readonly error: unknown; readonly phase: Phase }
  | { readonly why: 'lost'; readonly signature: Signature; readonly repeated: boolean }
  | { readonly why: 'no adapter' }
  | { readonly why: 'short'; readonly message: string }
  | { readonly why: 'disposed' };

export type State =
  | { readonly state: 'negotiating' }
  | { readonly state: 'warming'; readonly generation: number; readonly used: number; readonly cause?: Signature }
  | { readonly state: 'playable'; readonly generation: number; readonly used: number; readonly cause?: Signature }
  | { readonly state: 'lost'; readonly generation: number; readonly used: number; readonly cause?: Signature; readonly phase: Phase; readonly pending: string }
  | { readonly state: 'recovering'; readonly generation: number; readonly used: number; readonly cause: Signature }
  | ({ readonly state: 'stopped' } & Stop);

export type Event =
  /** An adapter whose limits hold the page's reach, as negotiating or recovering asked. */
  | { readonly type: 'adapter' }
  /** No adapter, or one whose limits fall short of the page's reach. */
  | { readonly type: 'refused'; readonly message?: string }
  /** The world of `generation` compiled and adopted its first volume. */
  | { readonly type: 'ready'; readonly generation: number }
  /** The device of `generation` was lost, with the first compile pending at the loss. */
  | { readonly type: 'loss'; readonly generation: number; readonly pending?: string }
  /** `generation` met an error that is not a loss, or a required capability failed. */
  | { readonly type: 'error'; readonly generation: number; readonly error: unknown }
  /** `generation` is torn down, its device gone for `reason`. */
  | { readonly type: 'torn'; readonly generation: number; readonly reason: string }
  /** The page lets go of the session, as a test does. */
  | { readonly type: 'dispose' };

export const NEGOTIATING: State = { state: 'negotiating' };

const same = (a: Signature, b: Signature) => a.phase === b.phase && a.reason === b.reason && a.pending === b.pending;

/** The state `event` moves `from` to: `from` itself where the event does not apply, as an older generation's. */
export function transition(from: State, event: Event): State {
  if (from.state === 'stopped') return from;
  if (event.type === 'dispose') return { state: 'stopped', why: 'disposed' };
  if ('generation' in event && (!('generation' in from) || event.generation !== from.generation)) return from;
  switch (from.state) {
    case 'negotiating':
    case 'recovering': {
      const generation = from.state === 'negotiating' ? 1 : from.generation;
      const used = from.state === 'negotiating' ? 0 : from.used;
      const cause = from.state === 'negotiating' ? undefined : from.cause;
      if (event.type === 'adapter') return { state: 'warming', generation, used, ...(cause && { cause }) };
      if (event.type === 'refused') return event.message === undefined ? { state: 'stopped', why: 'no adapter' } : { state: 'stopped', why: 'short', message: event.message };
      return from;
    }
    case 'warming':
    case 'playable': {
      const phase = from.state;
      if (event.type === 'ready' && phase === 'warming') return { ...from, state: 'playable' };
      if (event.type === 'loss') return { ...from, state: 'lost', phase, pending: event.pending ?? 'frames' };
      if (event.type === 'error') return { state: 'stopped', why: 'error', error: event.error, phase };
      return from;
    }
    case 'lost': {
      if (event.type !== 'torn') return from;
      const signature: Signature = { phase: from.phase, reason: event.reason, pending: from.pending };
      const repeated = from.phase === 'warming' && from.cause !== undefined && same(signature, from.cause);
      if (repeated || from.used >= RECOVERIES) return { state: 'stopped', why: 'lost', signature, repeated };
      return { state: 'recovering', generation: from.generation + 1, used: from.used + 1, cause: signature };
    }
  }
}
