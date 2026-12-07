// Dawn can cancel a compile before device.lost resolves
const INSTANCE_GONE = 'A valid external Instance reference no longer exists';
export function isGpuLoss(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error);
  if (message.includes(INSTANCE_GONE) || message.includes('device was lost')) return true;
  if (!(error instanceof Error)) return false;
  if (error instanceof AggregateError && error.errors.some(isGpuLoss)) return true;
  return error.cause !== undefined && isGpuLoss(error.cause);
}

export type State =
  | { readonly state: 'waiting' }
  | { readonly state: 'compiling' }
  | { readonly state: 'ready' }
  | { readonly state: 'failed'; readonly error: unknown };

export interface Row {
  readonly name: string;
  readonly required: boolean;
  readonly now: State;
  readonly ready: boolean;
  // Device loss rejects settled. Ordinary compile failures resolve it with the failed state
  readonly settled: Promise<State>;
  // start() reports failure through the row state and never rejects
  start(compile: () => Promise<unknown>): Promise<void>;
}

export function row(name: string, { required = false, ready = false } = {}): Row {
  let now: State = { state: ready ? 'ready' : 'waiting' };
  let settle!: (state: State) => void;
  let lose!: (error: unknown) => void;
  const settled = new Promise<State>((resolve, reject) => ([settle, lose] = [resolve, reject]));
  // A stale row may have no remaining listener when its device is lost
  settled.catch(() => {});
  if (ready) settle(now);
  let started: Promise<void> | undefined;
  return {
    name,
    required,
    get now() {
      return now;
    },
    get ready() {
      return now.state === 'ready';
    },
    settled,
    start(compile) {
      if (now.state !== 'waiting') return started ?? Promise.resolve();
      now = { state: 'compiling' };
      started = Promise.resolve()
        .then(compile)
        .then(
          () => {
            now = { state: 'ready' };
            settle(now);
          },
          (error: unknown) => {
            if (isGpuLoss(error)) return lose(error);
            now = { state: 'failed', error };
            settle(now);
          },
        );
      return started;
    },
  };
}

export interface Rows {
  readonly edits: Row;
  readonly tiles: Row;
  readonly far: Row;
  readonly heavy: Row;
  readonly preview: Row;
  readonly fill: Row;
  readonly leaves: Row;
  readonly gi: Row;
}

// Start these rows at play. Other capabilities compile when enabled
const AT_PLAY = ['edits', 'tiles', 'far', 'heavy', 'preview', 'fill'] as const satisfies readonly (keyof Rows)[];

export const settled = (rows: Rows) => Promise.all(AT_PLAY.map((name) => rows[name].settled)).then(() => undefined);

export function watch(rows: Rows, { stop, lose }: { stop(error: unknown, row: Row): void; lose(error: unknown): void }) {
  for (const row of Object.values(rows) as Row[]) {
    row.settled.then((state) => {
      if (state.state === 'failed' && row.required) stop(state.error, row);
    }, lose);
  }
}
