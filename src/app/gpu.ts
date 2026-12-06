/**
 * The game's device session and its GPU devices, each watched from its creation: its pipeline
 * compiles are recorded, paced on a phone's GPU, one at a time with `?dev&compile=serial` and listed
 * over the loading screen with `?dev&compile=debug`. A lost device builds the world again on a new
 * one in the page, as `machine.ts` allows; a loss past that, or anything else that fails, stops on
 * a message that names the compiles still pending, the adapter, the browser and what the game was
 * doing, so one screenshot tells where it stopped.
 *
 * Each generation of the session keeps its own record of compiles, allocations and frames. What
 * the page holds once, the wrapped pass encoders and the pacer's wake, is taken by the first and
 * kept; importing this file reads, writes and listens to nothing.
 */
import { NAME } from './name.ts';
import { tgpu, type TgpuRoot } from 'typegpu';
import { type Event, NEGOTIATING, RECOVERIES, type State, transition } from './machine.ts';
import { graphicsChosen, holds, loadDefaultGraphics, required } from './reach.ts';
import { dev, flag } from './dev.ts';
import { isGpuLoss } from './rows.ts';
import * as screen from './stop.ts';
import { featuresOf, off } from './suspects.ts';
import { tally, type Tally } from './tally.ts';

/** Phones' GPUs, as Chrome names their vendors and architectures: Adreno, Mali, Xclipse and PowerVR. */
const PHONE_GPU = /^(qualcomm|arm|samsung|img-tec|imagination|mediatek)$|adreno|mali|valhall|bifrost|xclipse|powervr/i;
/** With compiles pending and none settled for this long, the list shows even without `?compile=debug`, or the cover says the load is slow. */
const STALLED = 25_000;
/** With compiles pending and no progress for this long of visible time while warming, treat compilation as hung and trigger loss recovery. */
const WARM_TIMEOUT = 60_000;
/** How many frames apart the GPU's progress is checked. */
const CHECKED = 30;

/** What the game is doing, as short words, for the stop screen. */
export interface Doing {
  /** Where the player is, and how they move: on foot, flying at a pace, gliding or swimming. */
  place?: string;
  moving?: string;
  /** The share of each side the world is drawn at, under dynamic resolution. */
  scale?: string;
  /** The last frames' times. */
  frames?: string;
  /** The levels that last moved or filled again, and the work still going on, as craters carving. */
  streaming?: string;
  busy?: string;
}

interface Pending {
  label: string;
  since: number;
}

/** An out-of-memory GPU error, from `GPUOutOfMemoryError` or an error message naming one. */
export function isOomError(error: unknown): boolean {
  if (typeof GPUOutOfMemoryError !== 'undefined' && error instanceof GPUOutOfMemoryError) return true;
  const message =
    error instanceof Error
      ? error.message
      : typeof error === 'object' && error !== null && 'message' in error
        ? String((error as { message: unknown }).message)
        : String(error);
  if (/out[- ]of[- ]memory/i.test(message)) return true;
  if (!(error instanceof Error)) return false;
  if (error instanceof AggregateError && error.errors.some(isOomError)) return true;
  return error.cause !== undefined && isOomError(error.cause);
}

/** One session's record: its device, its compiles, what it allocated and what its frames did. */
function diagnostics() {
  return {
    began: performance.now(),
    device: undefined as GPUDevice | undefined,
    pending: new Set<Pending>(),
    /** When a compile last settled, or started with none pending: a stall is pending compiles and none settled since. */
    moved: 0,
    finished: [] as { label: string; ms: number; bytes: number }[],
    created: 0,
    /** Each compile that failed, with its error. */
    failed: [] as { label: string; message: string }[],
    /** The compiles as the first one a lost device failed found them. */
    atLoss: undefined as string[] | undefined,
    /** Bytes of the buffers and textures the device holds now, each by its label. */
    held: { buffers: 0, uniforms: 0, textures: 0, by: new Map() } as Tally,
    /** What the device held as a loss tore it down, in megabytes. */
    heldAtLoss: undefined as { buffers: number; textures: number } | undefined,
    /**
     * The frames submitted, the last one the GPU is known to have finished and when, and each
     * pipeline the frames set: in how many, and in which last. A pipeline that few frames set, set
     * lately, is a burst the loss may have come in.
     */
    submits: { made: 0, done: 0, doneAt: 0 },
    set: new Map<string, { frames: number; last: number }>(),
    /** What the game tells of itself, such as its quality, and asks of what it is doing now. */
    told: {} as Record<string, string | number>,
    doing: undefined as (() => Doing) | undefined,
    /** The last verbs the player used, each with its second. */
    verbs: [] as string[],
    stopped: false,
    aborted: false,
    ready: false,
  };
}
type Diagnostics = ReturnType<typeof diagnostics>;

/** The page's side, taken by the first session and kept: what the address asks, the pacer and the wrapped pass encoders. */
interface Page {
  /** `?compile=`. */
  readonly asked: string | null;
  readonly serial: boolean;
  readonly debug: boolean;
  /** Whether the GPU is a phone's, which paces compiles. */
  phone: boolean;
  /** How many compiles may be pending at once. */
  inFlight: number;
  /** The compiles waiting for a turn, each woken to look again. */
  waiting: (() => void)[];
  /** The active warming watchdog's visibility handler, if any. */
  onVisibility?: () => void;
}
let page: Page | undefined;
/** The session the page's wrappers count into, the latest. */
let current: Diagnostics | undefined;
/** What hears of each compile, whichever session it is in. */
const observers = new Set<CompileObserver>();

/**
 * Android's Chrome compiles every pipeline in one GPU process, and a phone's driver, with a
 * hundred and eighty pending at once, is a peak that a driver crash or Android reclaiming a
 * background Chrome's GPU process turns into a lost device: there a compile waits while this many
 * are pending, and while the page is hidden. `?compile=<n>` sets how many anywhere, `all` none.
 * A phone is known by its GPU, as Chrome's desktop mode sends a desktop user agent, or by Android
 * in the user agent where the adapter names no vendor.
 */
function inFlight(asked: string | null, phone: boolean) {
  if (asked === 'serial') return 1;
  if (asked === 'all') return Number.POSITIVE_INFINITY;
  if (Number(asked) >= 1) return Math.floor(Number(asked));
  return phone ? 4 : Number.POSITIVE_INFINITY;
}

/** Takes what the page holds once, the first time a session begins. */
function install(): Page {
  if (page) return page;
  const asked = flag('compile');
  const phone = /Android/i.test(navigator.userAgent);
  page = { asked, serial: asked === 'serial', debug: asked === 'debug' || asked === 'serial', phone, inFlight: inFlight(asked, phone), waiting: [] };
  document.addEventListener('visibilitychange', () => {
    page?.onVisibility?.();
    wake();
  });
  countPipelines();
  return page;
}

type Pass = GPUComputePassEncoder | GPURenderPassEncoder;
type SetPipeline = (this: Pass, pipeline: GPUComputePipeline | GPURenderPipeline) => undefined;
/** Where a pass encoder's own `setPipeline` is kept, so this file loaded again wraps it and never its wrapper. */
const UNWRAPPED = Symbol.for('miplands.gpu.setPipeline');

/** Counts each pass's pipelines once a frame into the session that submits. */
function countPipelines() {
  for (const Pass of [GPUComputePassEncoder, GPURenderPassEncoder] as const) {
    const prototype = Pass.prototype as unknown as { setPipeline: SetPipeline; [UNWRAPPED]?: SetPipeline };
    const setPipeline = (prototype[UNWRAPPED] ??= prototype.setPipeline);
    prototype.setPipeline = function (pipeline) {
      if (current) {
        const { set, submits } = current;
        const label = pipeline.label || 'unnamed';
        const seen = set.get(label);
        if (!seen) set.set(label, { frames: 1, last: submits.made });
        else if (seen.last !== submits.made) {
          seen.frames++;
          seen.last = submits.made;
        }
      }
      return setPipeline.call(this, pipeline);
    };
  }
}

/** Wakes the compiles waiting for a turn, which look again. */
function wake() {
  if (!page) return;
  const woken = page.waiting;
  page.waiting = [];
  for (const resume of woken) resume();
}
/** Resolves once the page shows, its listener gone with it. */
function shown() {
  return new Promise<void>((resolve) => {
    if (!document.hidden) return resolve();
    const heard = new AbortController();
    const look = () => {
      if (document.hidden) return;
      heard.abort();
      resolve();
    };
    document.addEventListener('visibilitychange', look, { signal: heard.signal });
  });
}
/** Waits for a turn and takes it in the step of its last look, so compiles asked together cannot all pass one free slot. */
async function turn(session: Diagnostics, entry: Pending) {
  while (!session.aborted && (session.pending.size >= page!.inFlight || (page!.phone && document.hidden))) {
    await new Promise<void>((resume) => page!.waiting.push(resume));
  }
  if (session.aborted) throw new Error('The GPU device was lost: session aborted');
  entry.since = performance.now();
  if (session.pending.size === 0) session.moved = entry.since;
  session.pending.add(entry);
}

/** What hears of each compile: as it is asked for, as it is granted its turn, and as it ends, made or failed, each by its own entry. */
export interface CompileObserver {
  ask(entry: { readonly label: string }): void;
  start(entry: { readonly label: string }): void;
  settle(entry: { readonly label: string }, ok: boolean): void;
}
/** Tells `observer` of every compile from now on, until the returned function is called. */
export function observeCompiles(observer: CompileObserver) {
  observers.add(observer);
  return () => void observers.delete(observer);
}

/** Runs one compile of the session's device into its record, once it has a turn. */
async function compile<T>(session: Diagnostics, label: string, bytes: number, create: () => Promise<T>) {
  const entry = { label, since: 0 };
  for (const observer of observers) observer.ask(entry);
  try {
    await turn(session, entry);
  } catch (error) {
    for (const observer of observers) observer.settle(entry, false);
    throw error;
  }
  session.created++;
  for (const observer of observers) observer.start(entry);
  let ok = false;
  try {
    const made = await create();
    session.finished.push({ label, ms: performance.now() - entry.since, bytes });
    ok = true;
    return made;
  } catch (error) {
    session.failed.push({ label, message: error instanceof Error ? error.message : String(error) });
    if (isGpuLoss(error)) session.atLoss ??= [label, ...[...session.pending].filter((other) => other !== entry).map(({ label }) => label)];
    throw error;
  } finally {
    session.pending.delete(entry);
    session.moved = performance.now();
    for (const observer of observers) observer.settle(entry, ok);
    wake();
  }
}

/** Records the device's async compiles through `compile`, with the WGSL each reads, its submits and what it allocates. */
function watch(session: Diagnostics, watched: GPUDevice) {
  const bytes = new WeakMap<GPUShaderModule, number>();
  const createShaderModule = watched.createShaderModule.bind(watched);
  watched.createShaderModule = (descriptor) => {
    const module = createShaderModule(descriptor);
    bytes.set(module, descriptor.code.length);
    return module;
  };
  const sizeOf = (stages: (GPUProgrammableStage | undefined)[]) =>
    [...new Set(stages.map((stage) => stage?.module))].reduce((sum, module) => sum + ((module && bytes.get(module)) ?? 0), 0);
  const render = watched.createRenderPipelineAsync.bind(watched);
  watched.createRenderPipelineAsync = (descriptor) =>
    compile(session, descriptor.label ?? 'unnamed', sizeOf([descriptor.vertex, descriptor.fragment]), () => render(descriptor));
  const compute = watched.createComputePipelineAsync.bind(watched);
  watched.createComputePipelineAsync = (descriptor) => compile(session, descriptor.label ?? 'unnamed', sizeOf([descriptor.compute]), () => compute(descriptor));

  const { submits } = session;
  const submit = watched.queue.submit.bind(watched.queue);
  watched.queue.submit = (buffers) => {
    submit(buffers);
    const made = ++submits.made;
    if (made % CHECKED === 0) {
      void watched.queue.onSubmittedWorkDone().then(
        () => {
          submits.done = made;
          submits.doneAt = performance.now();
        },
        () => {},
      );
    }
  };
  session.held = tally(watched);
}

/** The device's buffers and textures in megabytes, and the largest by label. */
export function allocations(top = 24, session = current) {
  const held = session?.held ?? { buffers: 0, textures: 0, by: new Map<string, number>() };
  const mb = (bytes: number) => Math.round(bytes / 1e5) / 10;
  return {
    buffers: mb(held.buffers),
    textures: mb(held.textures),
    largest: [...held.by].filter(([, bytes]) => bytes > 0).sort((a, b) => b[1] - a[1]).slice(0, top).map(([label, bytes]) => [label, mb(bytes)] as const),
  };
}

/** Notes what the game is, such as its quality, for the stop screen. */
export function tell(facts: Record<string, string | number>) {
  if (current) Object.assign(current.told, facts);
}

/** Asks `what` what the game is doing, such as where the player is, when the stop screen is written. */
export function watchGame(what: () => Doing) {
  if (current) current.doing = what;
}

/** Notes a verb the player used, the last few kept for the stop screen. */
export function did(verb: string) {
  if (!current) return;
  const { verbs, began } = current;
  verbs.push(`${verb} ${((performance.now() - began) / 1000).toFixed(1)}`);
  if (verbs.length > 8) verbs.shift();
}

/** The pipelines fewer than half the frames set, set within the last ten seconds or so, latest first. */
function bursts({ submits: { made }, set }: Diagnostics) {
  return [...set]
    .filter(([, { frames, last }]) => frames < made / 2 && made - last < 600)
    .sort((a, b) => b[1].last - a[1].last)
    .slice(0, 8)
    .map(([label, { last }]) => `${label} ${made - last}`);
}

/** A generation of the session: one device and the world built on it. */
export interface Generation {
  /** Counts from 1, and up by one with each world built again after a lost device. */
  readonly number: number;
  /** Whether this generation starts in lower-memory lean mode (from `?gpu=lean` or after a startup failure). */
  readonly lean: boolean;
  /** Aborted immediately when this generation is torn down or left. */
  readonly signal: AbortSignal;
  /** Resolves once the world is playable, which what compiles behind the load waits for. */
  readonly playable: Promise<void>;
  /** Tells the session the world compiled and adopted its first volume. */
  ready(): void;
  /** Hands the session an error the load or the frames met: a lost device builds the world again, anything else stops. */
  fail(error: unknown): void;
}
/** A generation's world as its host holds it, which the session destroys once its device is lost. */
export interface Hosted {
  destroy(): void;
  /** Runs `fn` after the calls sent before it, rejecting once the world is destroyed. */
  run(fn: () => void): Promise<unknown>;
}
/** Builds a generation's world on `root`. */
export type Build = (root: TgpuRoot, generation: Generation) => Hosted | Promise<Hosted>;
/** What the page shows as the session moves: the cover again while the world is built again, a line while compiles stall, and the stop. */
export interface Cover {
  recovering(lean?: boolean): void;
  stalled?(): void;
  stopped(): void;
}

/** A generation alive on its device. */
interface Live {
  readonly number: number;
  readonly session: Diagnostics;
  readonly device: GPUDevice;
  readonly root: TgpuRoot;
  readonly abort: AbortController;
  readonly playable: () => void;
  torn: boolean;
  hosted?: Hosted;
  hosting?: Promise<Hosted | undefined>;
}

/** The labels of the compiles pending now, the longest waited on first. */
const pendingOf = (session: Diagnostics) => [...session.pending].sort((a, b) => a.since - b.since).map(({ label }) => label);

/**
 * Runs the page's device session from `adapter`, which the loading screen negotiated the reach
 * with: each generation asks it for a device with the features the game can use, and builds the
 * world on it. A lost device tears the world down, frees the device, and builds the world again
 * on a new one in the page, as `machine.ts` allows; anything else stops on what stopped it. A View
 * distance past today's asks for the adapter's largest buffers, which the land's list of faces
 * outgrows the default's 128 MiB in; the farthest Water step asks for a storage buffer past the
 * default's 8 a stage.
 */
export function begin(adapter: GPUAdapter, optionalFeatures: readonly GPUFeatureName[], build: Build, cover: Cover) {
  const taken = install();
  if (taken.debug) Object.assign(window, { miplandsGpu: { allocations } });
  let state: State = NEGOTIATING;
  let live: Live | undefined;
  let activeAbort: AbortController | undefined;
  let tearing: Promise<void> | undefined;
  let stopping: Promise<void> | undefined;

  const send = (event: Event) => {
    const from = state;
    state = transition(from, event);
    if (state !== from) {
      const entered = enter(state);
      if (state.state === 'stopped') stopping = entered;
    }
  };

  /** Destroys `target`'s world, its root and its device once; safe when already torn down. */
  async function destroy(target: Live | undefined) {
    if (!target || target.torn) return;
    target.torn = true;
    if (live === target) live = undefined;
    target.session.aborted = true;
    target.abort.abort();
    wake();
    const work = (async () => {
      try {
        if (target.hosted) {
          target.hosted.destroy();
          // Only drain `run()` once scene creation already delivered; while warming, `createScene`
          // may still be hung in a compile and must never block device destruction
          if (target.session.ready) await target.hosted.run(() => {}).catch(() => {});
        }
      } catch {
        // A lost device fails what still reaches it: the world goes with the device all the same
      }
      try {
        target.root.destroy();
      } catch {
        // Root teardown may fail on an already-lost device
      }
      target.device.destroy();
    })();
    tearing = work;
    await work;
  }

  /** Builds the world of generation `number` on a new device from `adapter`. */
  async function warm(number: number, lean: boolean) {
    const session = diagnostics();
    current = session;
    const abort = new AbortController();
    activeAbort = abort;
    const fail = (error: unknown) => {
      if (isGpuLoss(error)) {
        session.atLoss ??= pendingOf(session);
        return send({ type: 'loss', generation: number, ...(session.atLoss?.[0] && { pending: session.atLoss[0] }) });
      }
      if (!lean && isOomError(error)) {
        return send({ type: 'loss', generation: number, pending: 'oom' });
      }
      send({ type: 'error', generation: number, error });
    };
    let playable!: () => void;
    const generation: Generation = {
      number,
      lean,
      signal: abort.signal,
      playable: new Promise<void>((resolve) => (playable = resolve)),
      ready: () => send({ type: 'ready', generation: number }),
      fail,
    };
    try {
      const device = await adapter.requestDevice({ requiredFeatures: featuresOf(optionalFeatures).filter((feature) => adapter.features.has(feature)), requiredLimits: required(adapter.limits) });
      if (state.state !== 'warming' || state.generation !== number) {
        session.aborted = true;
        abort.abort();
        wake();
        device.destroy();
        return;
      }
      const root = tgpu.initFromDevice({ device });
      session.device = device;
      const { vendor, architecture } = device.adapterInfo;
      taken.phone ||= PHONE_GPU.test(vendor) || PHONE_GPU.test(architecture);
      taken.inFlight = inFlight(taken.asked, taken.phone);
      watch(session, device);
      const alive: Live = { number, session, device, root, abort, playable, torn: false };
      live = alive;
      void device.lost.then(({ reason, message }) => {
        if (reason !== 'destroyed') fail(new Error(`The GPU device was lost: ${message}`));
      });
      if (typeof device.addEventListener === 'function') {
        device.addEventListener(
          'uncapturederror',
          (event) => {
            const err = (event as GPUUncapturedErrorEvent).error;
            if (isOomError(err)) fail(err);
          },
          { signal: abort.signal },
        );
      }
      if (taken.debug) show(session);
      stalled(
        session,
        cover,
        () => fail(new Error('The GPU device was lost: startup timed out')),
        abort.signal,
        taken.debug,
      );
      const built = build(root, generation);
      if (built && typeof (built as PromiseLike<Hosted>).then === 'function') {
        const hosting = Promise.resolve(built);
        alive.hosting = hosting;
        void hosting.then(
          (hosted) => {
            alive.hosted = hosted;
            if (alive.torn && hosted) {
              try {
                hosted.destroy();
              } catch {}
            }
          },
          () => {},
        );
        await hosting;
      } else {
        const hosted = built as Hosted;
        alive.hosted = hosted;
        alive.hosting = Promise.resolve(hosted);
        if (alive.torn && hosted) {
          try {
            hosted.destroy();
          } catch {}
        }
      }
    } catch (error) {
      fail(error);
    }
  }

  /** Destroys the lost generation's world, its root and its device, and tells why the device went. */
  async function tear(generation: number) {
    if (!live || live.number !== generation) {
      send({ type: 'torn', generation, reason: 'unknown' });
      return;
    }
    const target = live;
    live = undefined;
    const { buffers, textures } = allocations(0, target.session);
    target.session.heldAtLoss = { buffers, textures };
    await destroy(target);
    const { reason } = await target.device.lost;
    send({ type: 'torn', generation: target.number, reason });
  }

  /** Asks for a new adapter once the page shows, which must hold the reach the page loaded with. */
  async function recover(lean: boolean) {
    cover.recovering(lean);
    await shown();
    if (state.state !== 'recovering') return;
    const next = await navigator.gpu.requestAdapter().catch(() => null);
    if (!next) return send({ type: 'refused' });
    if (!holds(next.limits)) return send({ type: 'refused', message: 'The GPU now offered cannot hold the land’s reach that the page loaded with.' });
    adapter = next;
    send({ type: 'adapter' });
  }

  async function enter(now: State) {
    if (now.state === 'warming') return warm(now.generation, off.has('lean') || now.cause?.phase === 'warming' || now.cause?.pending === 'oom');
    if (now.state === 'playable') {
      live!.session.ready = true;
      live!.playable();
      if (!taken.debug) screen.hide();
      return;
    }
    if (now.state === 'lost') {
      activeAbort?.abort();
      return tear(now.generation);
    }
    if (now.state === 'recovering') return recover(now.cause.phase === 'warming' || now.cause.pending === 'oom');
    if (now.state === 'stopped') {
      activeAbort?.abort();
      const snap = live?.session ?? current;
      if (snap) {
        snap.stopped = true;
        snap.aborted = true;
        wake();
      }
      const target = live;
      live = undefined;
      if (target) await destroy(target);
      else if (now.why === 'disposed' && tearing) await tearing;
      try {
        if (typeof document !== 'undefined' && document.pointerLockElement) document.exitPointerLock?.();
      } catch {}
      if (now.why === 'disposed') return;
      cover.stopped();
      halt(now, snap);
    }
  }

  send({ type: 'adapter' });
  return {
    /** The session's state, as tests read it. */
    get state() {
      return state;
    },
    /** Stops the session and tears down any live device, without showing the stop panel. */
    stop() {
      send({ type: 'dispose' });
      return stopping ?? Promise.resolve();
    },
  };
}

/**
 * Tracks visible warming time until the session becomes playable: warns after `STALLED` of no
 * progress, and invokes `onTimeout` after `WARM_TIMEOUT` (covering both hung compiles and a
 * stalled GPU queue waiting on the first playable frame). Pauses cleanly across suspended tabs.
 */
function stalled(session: Diagnostics, cover: Cover, onTimeout: () => void, signal: AbortSignal, debug = false) {
  let warned = debug;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let lastMoved = session.moved;
  let visibleMs = 0;
  let visibleSince: number | undefined = typeof document !== 'undefined' && document.hidden ? undefined : performance.now();
  const onVisibility = () => {
    const now = performance.now();
    if (document.hidden) {
      if (visibleSince !== undefined) visibleMs += now - visibleSince;
      visibleSince = undefined;
    } else if (visibleSince === undefined) {
      visibleSince = now;
    }
  };
  if (page) page.onVisibility = onVisibility;
  signal.addEventListener(
    'abort',
    () => {
      clearTimeout(timer);
      if (page?.onVisibility === onVisibility) page.onVisibility = undefined;
    },
    { once: true },
  );
  const schedule = () => {
    timer = setTimeout(check, 1000);
  };
  function check() {
    if (session !== current || session.stopped || session.aborted || session.ready) return;
    const now = performance.now();
    const hidden = typeof document !== 'undefined' && document.hidden;
    if (session.moved !== lastMoved) {
      lastMoved = session.moved;
      visibleMs = 0;
      visibleSince = hidden ? undefined : now;
    }
    if (hidden) {
      visibleSince = undefined;
      return schedule();
    }
    if (visibleSince === undefined) visibleSince = now;
    const elapsed = visibleMs + (now - visibleSince);
    if (!warned && elapsed > STALLED) {
      warned = true;
      if (dev()) {
        if (!screen.showing()) show(session);
      } else {
        cover.stalled?.();
      }
    }
    if (elapsed > WARM_TIMEOUT) {
      onTimeout();
      return;
    }
    schedule();
  }
  schedule();
}

/** Stops on the screen with what stopped the session, its record and the keys that load the page again. */
function halt(stopped: Extract<State, { state: 'stopped' }>, session: Diagnostics | undefined) {
  if (session) session.stopped = true;
  const reload: screen.Key = { label: 'Reload', press: () => location.reload() };
  const defaults: screen.Key[] = graphicsChosen() ? [{ label: 'Load with default graphics', press: loadDefaultGraphics }] : [];
  const record = session ? describe(session) : [navigator.userAgent];
  if (stopped.why === 'error') {
    const message = stopped.error instanceof Error ? stopped.error.message : String(stopped.error);
    const failed = session?.failed.flatMap(({ label, message }) => [`${label} failed:`, ...errorLines(message)]) ?? [];
    const warming = stopped.phase === 'warming' ? defaults : [];
    return screen.say(`${NAME} stopped.`, `Something went wrong. Reload to try again${warming.length ? ', or load with the default graphics' : ''}.`, [...(failed.length ? failed : errorLines(message)), ...record], [reload, ...warming]);
  }
  if (stopped.why === 'lost') {
    const warming = stopped.signature.phase === 'warming';
    return screen.say(
      warming ? 'The graphics stopped while building the world.' : 'The graphics stopped.',
      warming && defaults.length ? 'Reload to try again, or load with the default graphics.' : 'Reload to carry on. If it keeps happening, choose a lower Quality in Options.',
      [
        stopped.repeated ? 'It stopped at the same point as the time before.' : `It stopped ${RECOVERIES + 1} times since the page loaded.`,
        'Testing? Open the address with ?dev&compile=serial and send a screenshot of these details.',
        ...record,
      ],
      [reload, ...(warming ? defaults : [])],
    );
  }
  if (stopped.why === 'short') return screen.say(`${NAME} cannot load again here.`, stopped.message, [navigator.userAgent], [reload]);
  if (stopped.why === 'no adapter') return screen.say('The graphics are gone.', 'The browser offers no graphics device now. Reload to try again.', [navigator.userAgent], [reload]);
}

/**
 * What an error says went wrong, short enough for a screenshot. A browser's compile error carries
 * the whole generated shader before what the compiler said, so it shows the compiler's `error:`
 * lines with the source line under each, or else the error's last 400 characters.
 */
function errorLines(message: string) {
  const lines = message.split('\n');
  const errors = lines.flatMap((line, at) => (/: error: /.test(line) ? lines.slice(at, at + 2) : []));
  return errors.length ? errors.slice(0, 8) : [message.length > 400 ? `…${message.slice(-400)}` : message];
}

/** Short lines for a screenshot: the adapter, the compiles, the browser and what the game was doing. */
function describe(session: Diagnostics) {
  const { device, pending, finished, created, failed, atLoss, submits, told, doing, verbs, began } = session;
  const now = performance.now();
  const info = device?.adapterInfo;
  const lines = info ? [`GPU: ${[info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' ') || 'unnamed'}${off.size ? ` · ?gpu=${[...off].join(',')}` : ''}`] : [];
  const inFlight = page?.inFlight ?? Number.POSITIVE_INFINITY;
  lines.push(`${((now - began) / 1000).toFixed(1)} s · compiled ${finished.length}/${created}${failed.length ? `, ${failed.length} failed` : ''}${inFlight === 1 ? ' serially' : Number.isFinite(inFlight) ? `, ${inFlight} at a time` : ''}`);
  const open = atLoss ?? [...pending].sort((a, b) => a.since - b.since).map(({ label, since }) => `${label} ${((now - since) / 1000).toFixed(1)} s`);
  lines.push(`${atLoss ? 'pending at the loss' : 'pending'}: ${open.slice(0, 6).join(', ') || 'none'}${open.length > 6 ? ` +${open.length - 6}` : ''}`);
  const slowest = [...finished].sort((a, b) => b.ms - a.ms).slice(0, 5);
  if (slowest.length) lines.push(`slowest: ${slowest.map(({ label, ms }) => `${label} ${(ms / 1000).toFixed(1)} s`).join(', ')}`);
  const held = session.heldAtLoss ?? allocations(0, session);
  if (device) lines.push(`allocated${session.heldAtLoss ? ' at the loss' : ''}: buffers ${held.buffers} MB, textures ${held.textures} MB`);
  const memory = (performance as { memory?: { usedJSHeapSize: number; jsHeapSizeLimit: number } }).memory;
  const canvas = document.querySelector('canvas');
  const game = doing?.() ?? {};
  lines.push(
    ...[
      [told.quality !== undefined && `quality ${told.quality}`, canvas && `${canvas.width}×${canvas.height}`, memory && `heap ${Math.round(memory.usedJSHeapSize / 1e6)}/${Math.round(memory.jsHeapSizeLimit / 1e6)} MB`],
      [game.place, game.moving, game.scale && `drawn ${game.scale}`],
      [game.frames && `frames ${game.frames} ms`],
      [verbs.length && `verbs ${verbs.join(', ')}`],
      [game.streaming && `streaming ${game.streaming}`, game.busy],
      [device && `submitted ${submits.made}, done ${submits.done}${submits.doneAt ? ` ${((now - submits.doneAt) / 1000).toFixed(1)} s ago` : ''}`],
      [device && bursts(session).length && `bursts ${bursts(session).join(', ')}`],
    ]
      .map((parts) => parts.filter(Boolean).join(' · '))
      .filter(Boolean),
  );
  lines.push(navigator.userAgent);
  return lines;
}

/** The pipeline waited on longest, or the last one finished, as the panel's heading names it. */
function waitedOn({ pending, finished, created }: Diagnostics) {
  const now = performance.now();
  const oldest = [...pending].sort((a, b) => a.since - b.since)[0];
  if (oldest) return `Compiling ${oldest.label} · ${((now - oldest.since) / 1000).toFixed(1)} s (${finished.length}/${created})`;
  return `Compiled ${finished.length}/${created}${finished.length ? ` · last ${finished.at(-1)!.label}` : ''}`;
}

/** Lists the session's compiles over the loading screen, four times a second, until it stops, a later session takes over or a tap hides them. */
function show(session: Diagnostics) {
  const update = () => {
    if (session !== current || session.stopped) return;
    screen.list(waitedOn(session), describe(session));
    setTimeout(() => screen.showing() && update(), 250);
  };
  update();
}

