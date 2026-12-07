// Lifetime budget for one page, including successful recoveries
export const RECOVERIES = 2;

export type Phase = 'warming' | 'playable';

export interface Signature {
  readonly phase: Phase;
  readonly reason: string;
  readonly pending: string;
}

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
  | {
      readonly state: 'lost';
      readonly generation: number;
      readonly used: number;
      readonly cause?: Signature;
      readonly phase: Phase;
      readonly pending: string;
    }
  | { readonly state: 'recovering'; readonly generation: number; readonly used: number; readonly cause: Signature }
  | ({ readonly state: 'stopped' } & Stop);

export type Event =
  | { readonly type: 'adapter' }
  | { readonly type: 'refused'; readonly message?: string }
  // Ready requires compiled pipelines and the first adopted volume
  | { readonly type: 'ready'; readonly generation: number }
  | { readonly type: 'loss'; readonly generation: number; readonly pending?: string }
  | { readonly type: 'error'; readonly generation: number; readonly error: unknown }
  | { readonly type: 'torn'; readonly generation: number; readonly reason: string }
  | { readonly type: 'dispose' };

export const NEGOTIATING: State = { state: 'negotiating' };

const same = (a: Signature, b: Signature) => a.phase === b.phase && a.reason === b.reason && a.pending === b.pending;

// Late events from an earlier device generation must not advance the current session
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
      if (event.type === 'refused')
        return event.message === undefined
          ? { state: 'stopped', why: 'no adapter' }
          : { state: 'stopped', why: 'short', message: event.message };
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
