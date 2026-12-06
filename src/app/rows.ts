/**
 * The game's optional capabilities, each a row with its own state: what the first frames do
 * without and compiles behind them, such as laying edits or a big charge's plume. A row waits,
 * compiles once, and ends ready or failed, and never goes back. What reads a capability reads its
 * row. A lost GPU process never settles a row: it reaches whoever watches the rows as a loss, and
 * the row goes with its session.
 */

/** A lost GPU process, as the page learns of it: from `device.lost`, or first from a compile Dawn cancelled. */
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
  /** Whether the game cannot go on without it, so its failure stops the session. */
  readonly required: boolean;
  readonly now: State;
  readonly ready: boolean;
  /** Resolves with the state the row ends in; rejects with a lost GPU process, which never settles it. */
  readonly settled: Promise<State>;
  /**
   * Compiles what the row needs, the first time it is called. Resolves once that compile has
   * ended, made, failed or lost, and never rejects: read the row after.
   */
  start(compile: () => Promise<unknown>): Promise<void>;
}

/** A row named `name`, waiting, or ready at once for what the load compiled already. */
export function row(name: string, { required = false, ready = false } = {}): Row {
  let now: State = { state: ready ? 'ready' : 'waiting' };
  let settle!: (state: State) => void;
  let lose!: (error: unknown) => void;
  const settled = new Promise<State>((resolve, reject) => ([settle, lose] = [resolve, reject]));
  // Whoever watches the rows hears a loss; a row nobody watches drops it with its session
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

/** The game's rows, each read by what uses its capability. */
export interface Rows {
  /** Laying edits into the maps, without which no edit is taken. */
  readonly edits: Row;
  /** The terrain's moves that fill only the moved tiles and slide the volume, which fill every tile until then. */
  readonly tiles: Row;
  /** Water flowing past the window and its falls, compiled behind the first frames. */
  readonly far: Row;
  /** Big charges' bodies, mushrooms and plumes, and blasts' sorted dust: a charge still carves without them. */
  readonly heavy: Row;
  /** The brushes' ring and ghost: a brush still works without them. */
  readonly preview: Row;
  /** The fill brush's GPU basin search, independent of preview overlays. */
  readonly fill: Row;
  /** Falling leaves a preset asked for that the load left out. */
  readonly leaves: Row;
  /** The plume's look the load did not take, lit at every pixel or each puff once. */
  readonly look: Row;
}

/** The rows that start together as the session becomes playable; the rest start when a setting asks. */
export const AT_PLAY = ['edits', 'tiles', 'far', 'heavy', 'preview', 'fill'] as const satisfies readonly (keyof Rows)[];

/** Resolves once every row that starts at play has settled; rejects with a lost GPU process. */
export const settled = (rows: Rows) => Promise.all(AT_PLAY.map((name) => rows[name].settled)).then(() => undefined);

/** Hears each row as it ends: `stop` for a required row that failed, `lose` for a lost GPU process. */
export function watch(rows: Rows, { stop, lose }: { stop(error: unknown, row: Row): void; lose(error: unknown): void }) {
  for (const row of Object.values(rows) as Row[]) {
    row.settled.then((state) => {
      if (state.state === 'failed' && row.required) stop(state.error, row);
    }, lose);
  }
}
