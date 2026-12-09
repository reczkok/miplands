import { NAME } from './name.ts';
import { tgpu, type TgpuRoot } from 'typegpu';
import { type Event, NEGOTIATING, RECOVERIES, type State, transition } from './machine.ts';
import { graphicsChosen, holds, loadDefaultGraphics, required } from './reach.ts';
import { dev, flag } from './dev.ts';
import { isGpuLoss } from './rows.ts';
import * as screen from './stop.ts';
import { featuresOf, off } from './suspects.ts';
import { tally, type Tally } from './tally.ts';

const PHONE_GPU = /^(qualcomm|arm|samsung|img-tec|imagination|mediatek)$|adreno|mali|valhall|bifrost|xclipse|powervr/i;

// Show the stall warning when compiles are pending and none has settled
const STALLED = 25_000;
// The warming watchdog measures visible time only
const WARM_TIMEOUT = 60_000;
const CHECKED = 30;

export interface Doing {
  place?: string;
  moving?: string;
  scale?: string;
  frames?: string;
  streaming?: string;
  busy?: string;
}

export interface CompileObserver {
  ask(entry: { readonly label: string }): void;
  start(entry: { readonly label: string }): void;
  settle(entry: { readonly label: string }, ok: boolean): void;
}
interface Pending {
  label: string;
  since: number;
}

function diagnostics() {
  return {
    began: performance.now(),
    device: undefined as GPUDevice | undefined,

    pending: new Set<Pending>(),
    // Measure a stall from the first pending compile or the most recent settlement
    moved: 0,
    finished: [] as { label: string; ms: number; bytes: number }[],
    created: 0,
    failed: [] as { label: string; message: string }[],
    // Snapshot the queue on the first compile failure caused by loss
    atLoss: undefined as string[] | undefined,

    held: { buffers: 0, uniforms: 0, textures: 0, by: new Map() } as Tally,
    heldAtLoss: undefined as { buffers: number; textures: number } | undefined,

    // Track frames per pipeline to identify recent, infrequent draws around a loss
    submits: { made: 0, done: 0, doneAt: 0 },
    set: new Map<string, { frames: number; last: number }>(),

    told: {} as Record<string, string | number>,
    doing: undefined as (() => Doing) | undefined,
    verbs: [] as string[],
    stopped: false,
    aborted: false,
    ready: false,
  };
}
type Diagnostics = ReturnType<typeof diagnostics>;

// Install page-wide wrappers once. Their counters follow the current device generation
interface Page {
  readonly asked: string | null;
  readonly serial: boolean;
  readonly debug: boolean;
  phone: boolean;
  inFlight: number;
  waiting: (() => void)[];
  onVisibility?: () => void;
}
let page: Page | undefined;
let current: Diagnostics | undefined;
const observers = new Set<CompileObserver>();

// Pace phone drivers to limit peak memory during compilation. Desktop-mode Android may
// hide its platform in the user agent, so use adapter information when available
function inFlight(asked: string | null, phone: boolean) {
  if (asked === 'serial') return 1;
  if (asked === 'all') return Number.POSITIVE_INFINITY;
  if (Number(asked) >= 1) return Math.floor(Number(asked));
  return phone ? 4 : Number.POSITIVE_INFINITY;
}

function install(): Page {
  if (page) return page;
  const asked = flag('compile');
  const phone = /Android/i.test(navigator.userAgent);
  page = {
    asked,
    serial: asked === 'serial',
    debug: asked === 'debug' || asked === 'serial',
    phone,
    inFlight: inFlight(asked, phone),
    waiting: [],
  };
  document.addEventListener('visibilitychange', () => {
    page?.onVisibility?.();
    wake();
  });
  countPipelines();
  return page;
}

type Pass = GPUComputePassEncoder | GPURenderPassEncoder;
type SetPipeline = (this: Pass, pipeline: GPUComputePipeline | GPURenderPipeline) => undefined;
// Keep the original method across module reloads to avoid nesting wrappers
const UNWRAPPED = Symbol.for('miplands.gpu.setPipeline');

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

function wake() {
  if (!page) return;
  const woken = page.waiting;
  page.waiting = [];
  for (const resume of woken) resume();
}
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

// Claim the slot in the same turn as the availability check
async function turn(session: Diagnostics, entry: Pending) {
  while (!session.aborted && (session.pending.size >= page!.inFlight || (page!.phone && document.hidden))) {
    await new Promise<void>((resume) => page!.waiting.push(resume));
  }
  if (session.aborted) throw new Error('The GPU device was lost: session aborted');
  entry.since = performance.now();
  if (session.pending.size === 0) session.moved = entry.since;
  session.pending.add(entry);
}

export function observeCompiles(observer: CompileObserver) {
  observers.add(observer);
  return () => void observers.delete(observer);
}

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
  watched.createComputePipelineAsync = (descriptor) =>
    compile(session, descriptor.label ?? 'unnamed', sizeOf([descriptor.compute]), () => compute(descriptor));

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

export function allocations(top = 24, session = current) {
  const held = session?.held ?? { buffers: 0, textures: 0, by: new Map<string, number>() };
  const mb = (bytes: number) => Math.round(bytes / 1e5) / 10;
  return {
    buffers: mb(held.buffers),
    textures: mb(held.textures),
    largest: [...held.by]
      .filter(([, bytes]) => bytes > 0)
      .sort((a, b) => b[1] - a[1])
      .slice(0, top)
      .map(([label, bytes]) => [label, mb(bytes)] as const),
  };
}

export function tell(facts: Record<string, string | number>) {
  if (current) Object.assign(current.told, facts);
}

export function watchGame(what: () => Doing) {
  if (current) current.doing = what;
}

export function did(verb: string) {
  if (!current) return;
  const { verbs, began } = current;
  verbs.push(`${verb} ${((performance.now() - began) / 1000).toFixed(1)}`);
  if (verbs.length > 8) verbs.shift();
}

export interface Generation {
  readonly number: number;
  readonly lean: boolean;
  // Aborted as soon as teardown starts
  readonly signal: AbortSignal;
  // Background compiles wait for the first playable frame
  readonly playable: Promise<void>;
  ready(): void;
  fail(error: unknown): void;
}
export interface Hosted {
  destroy(): void;
  run(fn: () => void): Promise<unknown>;
}
export type Build = (root: TgpuRoot, generation: Generation) => Hosted | Promise<Hosted>;
export interface Cover {
  recovering(lean?: boolean): void;
  stalled?(): void;
  stopped(): void;
}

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

const pendingOf = (session: Diagnostics) => [...session.pending].sort((a, b) => a.since - b.since).map(({ label }) => label);

function isOomError(error: unknown): boolean {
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

// A replacement adapter must support the reach used to compile the scene modules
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
          // Draining a scene that is still compiling could block device destruction indefinitely
          if (target.session.ready) await target.hosted.run(() => {}).catch(() => {});
        }
      } catch {
        // A lost device can reject queued work during teardown
      }
      try {
        target.root.destroy();
      } catch {
        // Destroying a root can also fail after device loss
      }
      target.device.destroy();
    })();
    tearing = work;
    await work;
  }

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
      const device = await adapter.requestDevice({
        requiredFeatures: featuresOf(optionalFeatures).filter((feature) => adapter.features.has(feature)),
        requiredLimits: required(adapter.limits),
      });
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
      stalled(session, cover, () => fail(new Error('The GPU device was lost: startup timed out')), abort.signal, taken.debug);

      // A scene built after its generation was torn down is destroyed on arrival
      const adopt = (hosted: Hosted) => {
        alive.hosted = hosted;
        if (alive.torn && hosted) {
          try {
            hosted.destroy();
          } catch {}
        }
      };
      const built = build(root, generation);
      if (built && typeof (built as PromiseLike<Hosted>).then === 'function') {
        const hosting = Promise.resolve(built);
        alive.hosting = hosting;
        void hosting.then(adopt, () => {});
        await hosting;
      } else {
        alive.hosting = Promise.resolve(built as Hosted);
        adopt(built as Hosted);
      }
    } catch (error) {
      fail(error);
    }
  }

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

  async function recover(lean: boolean) {
    cover.recovering(lean);
    await shown();
    if (state.state !== 'recovering') return;
    const next = await navigator.gpu.requestAdapter().catch(() => null);
    if (!next) return send({ type: 'refused' });
    if (!holds(next.limits))
      return send({ type: 'refused', message: 'The GPU now offered cannot hold the land’s reach that the page loaded with.' });
    adapter = next;
    send({ type: 'adapter' });
  }

  async function enter(now: State) {
    if (now.state === 'warming')
      return warm(now.generation, off.has('lean') || now.cause?.phase === 'warming' || now.cause?.pending === 'oom');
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
    get state() {
      return state;
    },
    stop() {
      send({ type: 'dispose' });
      return stopping ?? Promise.resolve();
    },
  };
}

// Watch both pending compiles and the first frame. Hidden tabs accrue no timeout debt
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

function halt(stopped: Extract<State, { state: 'stopped' }>, session: Diagnostics | undefined) {
  if (session) session.stopped = true;
  const phone = page?.phone === true;
  const reload: screen.Key = { label: 'Reload', press: () => location.reload() };
  const defaults: screen.Key[] = graphicsChosen() ? [{ label: 'Load with default graphics', press: loadDefaultGraphics }] : [];
  const record = session ? describe(session) : [navigator.userAgent];
  if (stopped.why === 'error') {
    const message = stopped.error instanceof Error ? stopped.error.message : String(stopped.error);
    const failed = session?.failed.flatMap(({ label, message }) => [`${label} failed:`, ...errorLines(message)]) ?? [];
    const warming = stopped.phase === 'warming' ? defaults : [];
    const orDefault = warming.length ? ', or load with the default graphics' : '';
    const details = [...(failed.length ? failed : errorLines(message)), ...record];
    if (isOomError(stopped.error)) {
      return screen.say(
        'Not enough graphics memory.',
        phone
          ? `${NAME} ran out of graphics memory here. It is built for desktop GPUs and recent flagship phones.`
          : `${NAME} ran out of graphics memory. Close other heavy tabs and reload${orDefault}, or try on a GPU with more VRAM.`,
        details,
        [reload, ...warming],
      );
    }
    if (stopped.phase === 'warming' && failed.length) {
      return screen.say(
        phone ? 'Too heavy for this phone’s GPU.' : 'This GPU could not compile all shaders.',
        phone
          ? `${NAME} compiles over 150 WebGPU pipelines and needs a desktop GPU or a recent flagship phone. Reload to try again${orDefault}.`
          : `The graphics driver rejected a shader or ran out of memory while compiling. Try updating your browser or drivers, or reload${orDefault}.`,
        details,
        [reload, ...warming],
      );
    }
    return screen.say(`${NAME} stopped.`, `Something went wrong. Reload to try again${orDefault}.`, details, [reload, ...warming]);
  }
  if (stopped.why === 'lost') {
    const warming = stopped.signature.phase === 'warming';
    const orDefault = warming && defaults.length ? ', or load with the default graphics' : '';
    const heading = warming
      ? phone
        ? 'Too heavy for this phone’s GPU.'
        : 'The GPU ran out of memory while starting.'
      : 'The graphics driver reset.';
    const sentence = warming
      ? phone
        ? `${NAME} is demanding on mobile GPUs and needs a desktop computer or a recent flagship phone. Reload to try again${orDefault}.`
        : `Your graphics driver reset while compiling shaders or allocating buffers. Close other GPU-heavy tabs and reload${orDefault}.`
      : phone
        ? 'Reload to carry on, or choose a lower Quality in Options. Mobile GPUs can run out of memory on long sessions.'
        : 'Reload to carry on. If it keeps happening, choose a lower Quality in Options.';
    return screen.say(
      heading,
      sentence,
      [
        stopped.repeated ? 'It stopped at the same point as the time before.' : `It stopped ${RECOVERIES + 1} times since the page loaded.`,
        'Testing? Open the address with ?dev&compile=serial and send a screenshot of these details.',
        ...record,
      ],
      [reload, ...(warming ? defaults : [])],
    );
  }
  if (stopped.why === 'short') return screen.say(`${NAME} needs more GPU capacity here.`, stopped.message, [navigator.userAgent], [reload]);
  if (stopped.why === 'no adapter')
    return screen.say(
      phone ? 'This phone ran out of graphics memory.' : 'The graphics device stopped.',
      phone
        ? `${NAME} is demanding on mobile GPUs and needs a desktop computer or a recent flagship phone. You can still reload to try again.`
        : 'The browser stopped offering a WebGPU device after repeated resets, usually from low graphics memory. Close other heavy tabs and reload, or try on a stronger GPU.',
      [navigator.userAgent],
      [reload],
    );
}

// Compiler errors can include the entire generated shader. Keep the error lines and their source context
function errorLines(message: string) {
  const lines = message.split('\n');
  const errors = lines.flatMap((line, at) => (/: error: /.test(line) ? lines.slice(at, at + 2) : []));
  return errors.length ? errors.slice(0, 8) : [message.length > 400 ? `…${message.slice(-400)}` : message];
}

function bursts({ submits: { made }, set }: Diagnostics) {
  return [...set]
    .filter(([, { frames, last }]) => frames < made / 2 && made - last < 600)
    .sort((a, b) => b[1].last - a[1].last)
    .slice(0, 8)
    .map(([label, { last }]) => `${label} ${made - last}`);
}

function describe(session: Diagnostics) {
  const { device, pending, finished, created, failed, atLoss, submits, told, doing, verbs, began } = session;
  const now = performance.now();
  const info = device?.adapterInfo;
  const lines = info
    ? [
        `GPU: ${[info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' ') || 'unnamed'}${off.size ? ` · ?gpu=${[...off].join(',')}` : ''}`,
      ]
    : [];
  const inFlight = page?.inFlight ?? Number.POSITIVE_INFINITY;
  lines.push(
    `${((now - began) / 1000).toFixed(1)} s · compiled ${finished.length}/${created}${failed.length ? `, ${failed.length} failed` : ''}${inFlight === 1 ? ' serially' : Number.isFinite(inFlight) ? `, ${inFlight} at a time` : ''}`,
  );
  const open =
    atLoss ?? [...pending].sort((a, b) => a.since - b.since).map(({ label, since }) => `${label} ${((now - since) / 1000).toFixed(1)} s`);
  lines.push(
    `${atLoss ? 'pending at the loss' : 'pending'}: ${open.slice(0, 6).join(', ') || 'none'}${open.length > 6 ? ` +${open.length - 6}` : ''}`,
  );
  const slowest = [...finished].sort((a, b) => b.ms - a.ms).slice(0, 5);
  if (slowest.length) lines.push(`slowest: ${slowest.map(({ label, ms }) => `${label} ${(ms / 1000).toFixed(1)} s`).join(', ')}`);
  const held = session.heldAtLoss ?? allocations(0, session);
  if (device) lines.push(`allocated${session.heldAtLoss ? ' at the loss' : ''}: buffers ${held.buffers} MB, textures ${held.textures} MB`);
  const memory = (performance as { memory?: { usedJSHeapSize: number; jsHeapSizeLimit: number } }).memory;
  const canvas = document.querySelector('canvas');
  const game = doing?.() ?? {};
  lines.push(
    ...[
      [
        told.quality !== undefined && `quality ${told.quality}`,
        canvas && `${canvas.width}×${canvas.height}`,
        memory && `heap ${Math.round(memory.usedJSHeapSize / 1e6)}/${Math.round(memory.jsHeapSizeLimit / 1e6)} MB`,
      ],
      [game.place, game.moving, game.scale && `drawn ${game.scale}`],
      [game.frames && `frames ${game.frames} ms`],
      [verbs.length && `verbs ${verbs.join(', ')}`],
      [game.streaming && `streaming ${game.streaming}`, game.busy],
      [
        device &&
          `submitted ${submits.made}, done ${submits.done}${submits.doneAt ? ` ${((now - submits.doneAt) / 1000).toFixed(1)} s ago` : ''}`,
      ],
      [device && bursts(session).length && `bursts ${bursts(session).join(', ')}`],
    ]
      .map((parts) => parts.filter(Boolean).join(' · '))
      .filter(Boolean),
  );
  lines.push(navigator.userAgent);
  return lines;
}

function waitedOn({ pending, finished, created }: Diagnostics) {
  const now = performance.now();
  const oldest = [...pending].sort((a, b) => a.since - b.since)[0];
  if (oldest) return `Compiling ${oldest.label} · ${((now - oldest.since) / 1000).toFixed(1)} s (${finished.length}/${created})`;
  return `Compiled ${finished.length}/${created}${finished.length ? ` · last ${finished.at(-1)!.label}` : ''}`;
}

function show(session: Diagnostics) {
  const update = () => {
    if (session !== current || session.stopped) return;
    screen.list(waitedOn(session), describe(session));
    setTimeout(() => screen.showing() && update(), 250);
  };
  update();
}
