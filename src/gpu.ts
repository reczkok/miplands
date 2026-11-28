/**
 * The game's GPU device, watched from its creation: its pipeline compiles are recorded, paced on
 * a phone's GPU, one at a time with `?compile=serial` and listed over the loading screen with
 * `?compile=debug`. A lost GPU process reloads the page once; a second loss, or a load that fails,
 * stops on a message that names the compiles still pending, the adapter and the browser, so one
 * screenshot tells where it stopped. A session that ends badly, by a loss, an error or a tab that
 * dies while it plays, leaves a record the next load names under the loading screen.
 */
import { tgpu, type TgpuRoot } from 'typegpu';
import { LARGEST_BINDING } from './faces.ts';
import { STORAGE_BUFFERS } from './fluid.ts';
import { calmer, graphicsWereReset, keepGraphics, nearer, resetGraphics, VIEW } from './reach.ts';
import { featuresOf, off } from './suspects.ts';

const asked = new URLSearchParams(location.search).get('compile');
/** Each pipeline compiles alone, so a compile that takes the GPU process down is the one left pending. */
const SERIAL = asked === 'serial';
const DEBUG = asked === 'debug' || SERIAL;
/**
 * Android's Chrome compiles every pipeline in one GPU process, and a phone's driver, with a
 * hundred and eighty pending at once, is a peak that a driver crash or Android reclaiming a
 * background Chrome's GPU process turns into a lost device: there a compile waits while this many
 * are pending, and while the page is hidden. `?compile=<n>` sets how many anywhere, `all` none.
 * A phone is known by its GPU, as Chrome's desktop mode sends a desktop user agent, or by Android
 * in the user agent where the adapter names no vendor.
 */
let phone = /Android/i.test(navigator.userAgent);
/** Phones' GPUs, as Chrome names their vendors and architectures: Adreno, Mali, Xclipse and PowerVR. */
const PHONE_GPU = /^(qualcomm|arm|samsung|img-tec|imagination|mediatek)$|adreno|mali|valhall|bifrost|xclipse|powervr/i;
const inFlight = () => (SERIAL ? 1 : asked === 'all' ? Number.POSITIVE_INFINITY : Number(asked) >= 1 ? Math.floor(Number(asked)) : phone ? 4 : Number.POSITIVE_INFINITY);
let IN_FLIGHT = inFlight();
/** With a compile pending this long, the list shows even without `?compile=debug`. */
const STALLED = 25_000;
/** The page reloads once a tab session after a lost GPU process, which a reload serves from a fresh one. */
const RELOADED = 'loam.gpu-reload';
/** How the last session ended badly, and the beat a live session leaves, which a clean exit removes. */
const LAST = 'loam.last-stop';
const ALIVE = 'loam.alive';
const BEAT = 5000;

interface Pending {
  label: string;
  since: number;
}
const began = performance.now();
const pending = new Set<Pending>();
const finished: { label: string; ms: number; bytes: number }[] = [];
let created = 0;
let failed = 0;
let device: GPUDevice | undefined;
/** The compiles as the first one a lost device failed found them. */
let atLoss: string[] | undefined;
let stopped = false;
let ready = false;
/** What the game tells of itself for a record, such as its quality, and what it is doing now. */
const told: Record<string, string | number> = {};
/** What the game is doing, as short words, for a record. */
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
let doing: (() => Doing) | undefined;
/** The last verbs the player used, each with its second. */
const verbs: string[] = [];
/**
 * The frames submitted, the last one the GPU is known to have finished and when, and each
 * pipeline the frames set: in how many, and in which last. A pipeline that few frames set, set
 * lately, is a burst the loss may have come in.
 */
const submits = { made: 0, done: 0, doneAt: 0 };
const set = new Map<string, { frames: number; last: number }>();
const CHECKED = 30;

/** Bytes of the buffers and textures the device holds now, each by its label. */
const held = { buffers: 0, textures: 0, by: new Map<string, number>() };

/** A lost GPU process, as the page learns of it: from `device.lost`, or first from a compile Dawn cancelled. */
const INSTANCE_GONE = 'A valid external Instance reference no longer exists';
export function isGpuLoss(error: unknown): boolean {
  if (typeof GPUPipelineError !== 'undefined' && error instanceof GPUPipelineError) return error.reason === 'internal';
  if (!(error instanceof Error)) return String(error).includes(INSTANCE_GONE);
  if (error.message.includes(INSTANCE_GONE) || error.message.includes('device was lost')) return true;
  if (error instanceof AggregateError && error.errors.some(isGpuLoss)) return true;
  return error.cause !== undefined && isGpuLoss(error.cause);
}

/** Wakes the compiles waiting for a turn, which look again. */
let waiting: (() => void)[] = [];
const wake = () => {
  const woken = waiting;
  waiting = [];
  for (const resume of woken) resume();
};
document.addEventListener('visibilitychange', wake);
const turn = async () => {
  while (pending.size >= IN_FLIGHT || (phone && document.hidden)) await new Promise<void>((resume) => waiting.push(resume));
};

/** Runs one compile of the device into the record, once it has a turn. */
async function compile<T>(label: string, bytes: number, create: () => Promise<T>) {
  await turn();
  const entry = { label, since: performance.now() };
  pending.add(entry);
  created++;
  try {
    const made = await create();
    finished.push({ label, ms: performance.now() - entry.since, bytes });
    return made;
  } catch (error) {
    failed++;
    if (isGpuLoss(error)) atLoss ??= [label, ...[...pending].filter((other) => other !== entry).map(({ label }) => label)];
    throw error;
  } finally {
    pending.delete(entry);
    wake();
  }
}

/** Bytes a texel of a format takes, for the tally: 4 for any format not listed. */
const TEXEL: Partial<Record<GPUTextureFormat, number>> = {
  depth16unorm: 2,
  r8unorm: 1,
  r8uint: 1,
  rg8unorm: 2,
  r16float: 2,
  r16uint: 2,
  rgba16float: 8,
  rgba16uint: 8,
  rg32float: 8,
  rg32uint: 8,
  rgba32float: 16,
  rgba32uint: 16,
  depth32float: 4,
};
const extentOf = (size: GPUExtent3DStrict) => (Symbol.iterator in size ? [...size] : [size.width, size.height ?? 1, size.depthOrArrayLayers ?? 1]);

/** Counts the bytes a buffer or texture holds into the tally until it is destroyed. */
function tally<T extends { destroy(): undefined }>(made: T, kind: 'buffers' | 'textures', label: string, bytes: number) {
  held[kind] += bytes;
  held.by.set(label, (held.by.get(label) ?? 0) + bytes);
  const destroy = made.destroy.bind(made);
  let gone = false;
  made.destroy = () => {
    if (!gone) {
      gone = true;
      held[kind] -= bytes;
      held.by.set(label, (held.by.get(label) ?? 0) - bytes);
    }
    return destroy();
  };
  return made;
}

/** Records the device's async compiles through `compile`, with the WGSL each reads, and what it allocates. */
function watch(watched: GPUDevice) {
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
    compile(descriptor.label ?? 'unnamed', sizeOf([descriptor.vertex, descriptor.fragment]), () => render(descriptor));
  const compute = watched.createComputePipelineAsync.bind(watched);
  watched.createComputePipelineAsync = (descriptor) => compile(descriptor.label ?? 'unnamed', sizeOf([descriptor.compute]), () => compute(descriptor));

  const submit = watched.queue.submit.bind(watched.queue);
  watched.queue.submit = (buffers) => {
    submit(buffers);
    const made = ++submits.made;
    if (made % CHECKED === 0) {
      void watched.queue.onSubmittedWorkDone().then(() => {
        submits.done = made;
        submits.doneAt = performance.now();
      });
    }
  };
  // Each pass's pipelines, counted once a frame
  for (const Pass of [GPUComputePassEncoder, GPURenderPassEncoder] as const) {
    const setPipeline = Pass.prototype.setPipeline as (this: GPUComputePassEncoder | GPURenderPassEncoder, pipeline: never) => undefined;
    Pass.prototype.setPipeline = function (this: GPUComputePassEncoder | GPURenderPassEncoder, pipeline: GPUComputePipeline | GPURenderPipeline) {
      const label = pipeline.label || 'unnamed';
      const seen = set.get(label);
      if (!seen) set.set(label, { frames: 1, last: submits.made });
      else if (seen.last !== submits.made) {
        seen.frames++;
        seen.last = submits.made;
      }
      return setPipeline.call(this, pipeline as never);
    } as never;
  }

  const createBuffer = watched.createBuffer.bind(watched);
  watched.createBuffer = (descriptor) => tally(createBuffer(descriptor), 'buffers', descriptor.label ?? 'buffer', descriptor.size);
  const createTexture = watched.createTexture.bind(watched);
  watched.createTexture = (descriptor) => {
    const [width = 1, height = 1, layers = 1] = extentOf(descriptor.size);
    let texels = 0;
    for (let level = 0; level < (descriptor.mipLevelCount ?? 1); level++) {
      texels += Math.max(1, width >> level) * Math.max(1, height >> level) * (descriptor.dimension === '3d' ? Math.max(1, layers >> level) : layers);
    }
    const size = texels * (TEXEL[descriptor.format] ?? 4) * (descriptor.sampleCount ?? 1);
    return tally(createTexture(descriptor), 'textures', descriptor.label ?? 'texture', size);
  };
}

/** The device's buffers and textures in megabytes, and the largest by label. */
export function allocations(top = 24) {
  const mb = (bytes: number) => Math.round(bytes / 1e5) / 10;
  return {
    buffers: mb(held.buffers),
    textures: mb(held.textures),
    largest: [...held.by].filter(([, bytes]) => bytes > 0).sort((a, b) => b[1] - a[1]).slice(0, top).map(([label, bytes]) => [label, mb(bytes)] as const),
  };
}

/** Notes what the game is, such as its quality, for a record of how a session ended. */
export function tell(facts: Record<string, string | number>) {
  Object.assign(told, facts);
}

/** Asks `what` what the game is doing, such as where the player is, each time a record is written. */
export function watchGame(what: () => Doing) {
  doing = what;
}

/** Notes a verb the player used, the last few kept for a record. */
export function did(verb: string) {
  verbs.push(`${verb} ${((performance.now() - began) / 1000).toFixed(1)}`);
  if (verbs.length > 8) verbs.shift();
}

/** The pipelines fewer than half the frames set, set within the last ten seconds or so, latest first. */
function bursts() {
  const { made } = submits;
  return [...set]
    .filter(([, { frames, last }]) => frames < made / 2 && made - last < 600)
    .sort((a, b) => b[1].last - a[1].last)
    .slice(0, 8)
    .map(([label, { last }]) => `${label} ${made - last}`);
}

const store = {
  read<T>(key: string): T | undefined {
    try {
      const text = localStorage.getItem(key);
      return text === null ? undefined : (JSON.parse(text) as T);
    } catch {
      return undefined;
    }
  },
  write(key: string, value: unknown) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Without storage the next load names nothing
    }
  },
  remove(key: string) {
    try {
      localStorage.removeItem(key);
    } catch {
      // As above
    }
  },
};

/** What a session was doing when it was last seen: for a record, and for the beat. */
function snapshot() {
  const info = device?.adapterInfo;
  const memory = (performance as { memory?: { usedJSHeapSize: number; jsHeapSizeLimit: number } }).memory;
  const canvas = document.querySelector('canvas');
  const now = performance.now();
  const open = [...pending].sort((a, b) => a.since - b.since);
  return {
    at: new Date().toISOString(),
    seconds: Math.round((now - began) / 1000),
    playing: ready,
    visible: !document.hidden,
    gpu: info ? [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' ') : undefined,
    pending: open.map(({ label, since }) => `${label} ${((now - since) / 1000).toFixed(1)} s`).slice(0, 6),
    last: finished.at(-1)?.label,
    compiled: `${finished.length}/${created}`,
    ...told,
    ...doing?.(),
    flags: off.size ? [...off].join(',') : undefined,
    verbs: verbs.length ? verbs.join(', ') : undefined,
    submitted: device ? `${submits.made}, done ${submits.done}${submits.doneAt ? ` ${((now - submits.doneAt) / 1000).toFixed(1)} s ago` : ''}` : undefined,
    bursts: device ? bursts().join(', ') : undefined,
    resolution: canvas ? `${canvas.width}×${canvas.height}` : undefined,
    heap: memory ? `${Math.round(memory.usedJSHeapSize / 1e6)}/${Math.round(memory.jsHeapSizeLimit / 1e6)} MB` : undefined,
    allocated: device ? `buffers ${allocations().buffers} MB, textures ${allocations().textures} MB` : undefined,
  };
}
type Snapshot = ReturnType<typeof snapshot>;
interface Ending extends Partial<Snapshot> {
  /** How it ended: a lost device, an error, or a tab gone while it was last seen. */
  end: 'lost' | 'error' | 'gone';
  quality?: string | number;
  reason?: string;
  message?: string;
}

/** The record the last session left, a beat it left without a clean exit read as a tab that died. */
const last: Ending | undefined = (() => {
  const stopped = store.read<Ending>(LAST);
  const beat = store.read<Snapshot>(ALIVE);
  store.remove(ALIVE);
  if (beat && (!stopped?.at || stopped.at < beat.at)) return { ...beat, end: 'gone' };
  return stopped;
})();
const lastLine = (record: Ending) =>
  record.end === 'gone'
    ? `Last session ended without a word after ${record.seconds} s${record.visible ? ', while it showed' : ', in the background'}`
    : `Last session stopped: ${[record.reason, record.message].filter(Boolean).join(', ').slice(0, 160)}`;
/** The lines of the last session's record, for the panel and the stop screen. */
const lastDetails = (record: Ending) => [
  lastLine(record),
  `  ${record.at ?? ''} · ${record.seconds ?? '?'} s · ${record.playing ? 'playing' : 'loading'} · ${record.compiled ?? ''}${record.last ? ` · last compiled ${record.last}` : ''}`,
  ...(record.pending?.length ? [`  pending: ${record.pending.join(', ')}`] : []),
  `  ${[record.quality && `quality ${record.quality}`, record.resolution, record.heap && `heap ${record.heap}`, record.allocated].filter(Boolean).join(' · ')}`,
  ...(record.gpu ? [`  GPU: ${record.gpu}${record.flags ? ` · ?gpu=${record.flags}` : ''}`] : []),
  ...[
    [record.place, record.moving, record.scale && `drawn ${record.scale}`],
    [record.frames && `frames ${record.frames} ms`],
    [record.verbs && `verbs ${record.verbs}`],
    [record.streaming && `streaming ${record.streaming}`, record.busy],
    [record.submitted && `submitted ${record.submitted}`],
    [record.bursts && `bursts ${record.bursts}`],
  ]
    .map((parts) => parts.filter(Boolean).join(' · '))
    .filter(Boolean)
    .map((line) => `  ${line}`),
];

/** Records how this session ended badly, for the next load. */
let remembered = false;
function remember(end: Ending['end'], reason?: string, message?: string) {
  if (remembered) return;
  remembered = true;
  store.write(LAST, { ...snapshot(), end, reason, message: message?.slice(0, 400) } satisfies Ending);
  store.remove(ALIVE);
}

/** The quiet line under the loading screen's plot that names how the last session ended. */
if (last) {
  const line = document.createElement('p');
  line.className = 'ink';
  line.textContent = lastLine(last);
  line.style.cssText = 'margin:0;max-width:90vw;font-size:12px;line-height:1.3;opacity:.55;text-align:center;overflow-wrap:anywhere';
  document.querySelector('#loading')?.append(line);
}

/**
 * Asks for the device with the features the game can use, watching its loss from now: a loss
 * stops the page and reloads it once. A View distance past today's asks for the adapter's largest
 * buffers, which the land's list of faces outgrows the default's 128 MiB in, and falls back to today's on a
 * GPU without room for them; the farthest Water step asks for a storage buffer past the default's
 * 8 a stage, and falls back to 2× without it.
 */
export async function requestRoot(optionalFeatures: readonly GPUFeatureName[]): Promise<TgpuRoot> {
  const adapter = VIEW > 1 || STORAGE_BUFFERS > 8 ? await navigator.gpu.requestAdapter() : undefined;
  const limits = adapter?.limits;
  if (limits && VIEW > 1 && Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) < LARGEST_BINDING) return nearer();
  if (limits && limits.maxStorageBuffersPerShaderStage < STORAGE_BUFFERS) return calmer();
  const requiredLimits = limits && {
    ...(VIEW > 1 && { maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize, maxBufferSize: limits.maxBufferSize }),
    ...(STORAGE_BUFFERS > 8 && { maxStorageBuffersPerShaderStage: STORAGE_BUFFERS }),
  };
  const root = await tgpu.init({ device: { optionalFeatures: featuresOf(optionalFeatures), ...(requiredLimits && { requiredLimits }) } });
  device = root.device;
  const { vendor, architecture } = device.adapterInfo;
  phone ||= PHONE_GPU.test(vendor) || PHONE_GPU.test(architecture);
  IN_FLIGHT = inFlight();
  watch(device);
  void device.lost.then(({ reason, message }) => {
    if (reason === 'destroyed') return;
    // The loss's own reason, over what a compile it cancelled said first
    remembered = false;
    remember('lost', reason, message);
    stop(new Error(`The GPU device was lost: ${message}`));
  });
  // A beat while the page lives, which a clean exit removes: one left behind is a tab that died
  const beat = () => {
    if (!stopped) store.write(ALIVE, snapshot());
  };
  beat();
  setInterval(beat, BEAT);
  document.addEventListener('visibilitychange', beat);
  addEventListener('pagehide', () => store.remove(ALIVE));
  if (DEBUG) {
    show();
    Object.assign(window, { loamGpu: { allocations, snapshot } });
  } else setTimeout(function stalled() {
    if (stopped || ready || panel.isConnected) return;
    const now = performance.now();
    if ([...pending].some(({ since }) => now - since > STALLED)) show();
    else setTimeout(stalled, 1000);
  }, 1000);
  return root;
}

let markLoaded!: () => void;
/** Resolves once the world has loaded, which what compiles behind it waits for. */
export const whenLoaded = new Promise<void>((resolve) => (markLoaded = resolve));

/** Marks the world loaded: a later loss may reload once again, and the last session's record is read. */
export function loaded() {
  ready = true;
  markLoaded();
  try {
    sessionStorage.removeItem(RELOADED);
  } catch {
    // Without storage a loss stops on its message
  }
  keepGraphics();
  store.remove(LAST);
  if (!DEBUG) panel.remove();
}

/** Reloads the page once a tab session, when it shows, after a lost GPU process; false once it has. */
function reloadOnce() {
  try {
    if (sessionStorage.getItem(RELOADED) !== null) return false;
    sessionStorage.setItem(RELOADED, '1');
  } catch {
    return false;
  }
  const reloadWhenShown = () => {
    if (document.hidden) return;
    document.removeEventListener('visibilitychange', reloadWhenShown);
    location.reload();
  };
  document.addEventListener('visibilitychange', reloadWhenShown);
  reloadWhenShown();
  return true;
}

/**
 * Stops on an error the load or the frames met: a lost GPU process reloads the page once, a load
 * that fails loads it again once with the default graphics, and otherwise the page says what
 * stopped, over the loading screen.
 */
export function stop(error: unknown) {
  if (stopped) return;
  const lost = isGpuLoss(error);
  const message = error instanceof Error ? error.message : String(error);
  remember(lost ? 'lost' : 'error', lost ? 'lost' : error instanceof Error ? error.name : 'error', message);
  stopped = true;
  if (lost && reloadOnce()) {
    say('The graphics device stopped. Reloading…', []);
    return;
  }
  if (!lost && !ready && resetGraphics()) {
    say('Miplands stopped. Reloading with the default graphics…', []);
    return;
  }
  say(lost ? 'The graphics device stopped while building the world.' : 'Miplands stopped.', [
    ...(!lost && !ready && graphicsWereReset() ? ['the graphics settings were reset, and it still stopped'] : []),
    lost ? 'Reload to try again. If it stops again, open the address with ?compile=serial and send a screenshot.' : message.slice(0, 400),
    ...describe(),
  ]);
}

/** Short lines for a screenshot: the adapter, the compiles, the browser and how the last session ended. */
function describe() {
  const now = performance.now();
  const info = device?.adapterInfo;
  const lines = info ? [`GPU: ${[info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' ') || 'unnamed'}${off.size ? ` · ?gpu=${[...off].join(',')}` : ''}`] : [];
  lines.push(`${((now - began) / 1000).toFixed(1)} s · compiled ${finished.length}/${created}${failed ? `, ${failed} failed` : ''}${IN_FLIGHT === 1 ? ' serially' : Number.isFinite(IN_FLIGHT) ? `, ${IN_FLIGHT} at a time` : ''}`);
  const open = atLoss ?? [...pending].sort((a, b) => a.since - b.since).map(({ label, since }) => `${label} ${((now - since) / 1000).toFixed(1)} s`);
  lines.push(`${atLoss ? 'pending at the loss' : 'pending'}: ${open.slice(0, 6).join(', ') || 'none'}${open.length > 6 ? ` +${open.length - 6}` : ''}`);
  const slowest = [...finished].sort((a, b) => b.ms - a.ms).slice(0, 5);
  if (slowest.length) lines.push(`slowest: ${slowest.map(({ label, ms }) => `${label} ${(ms / 1000).toFixed(1)} s`).join(', ')}`);
  if (device) lines.push(`allocated: buffers ${allocations().buffers} MB, textures ${allocations().textures} MB`);
  lines.push(navigator.userAgent);
  if (last) lines.push('', ...lastDetails(last));
  return lines;
}

/** The pipeline waited on longest, or the last one finished, as the panel's heading names it. */
function waitedOn() {
  const now = performance.now();
  const oldest = [...pending].sort((a, b) => a.since - b.since)[0];
  if (oldest) return `Compiling ${oldest.label} · ${((now - oldest.since) / 1000).toFixed(1)} s (${finished.length}/${created})`;
  return `Compiled ${finished.length}/${created}${finished.length ? ` · last ${finished.at(-1)!.label}` : ''}`;
}

/** The panel over the loading screen, small, at its bottom, which a tap hides while it only lists. */
const panel = document.createElement('div');
panel.style.cssText =
  'position:fixed;left:0;right:0;bottom:0;z-index:100;padding:10px 14px calc(10px + env(safe-area-inset-bottom));' +
  'background:rgba(8,10,14,.88);color:#dfe6ee;font:12px/1.45 ui-monospace,Menlo,monospace;white-space:pre-wrap;overflow-wrap:anywhere;pointer-events:auto';
const heading = document.createElement('b');
heading.style.cssText = 'display:block;font:600 16px/1.35 system-ui,sans-serif;margin-bottom:6px;color:#fff';
const body = document.createElement('div');
panel.append(heading, body);
panel.addEventListener('pointerdown', (event) => {
  event.stopPropagation();
  if (!stopped) panel.remove();
});

function show() {
  if (!panel.isConnected) document.body.append(panel);
  const update = () => {
    if (stopped || !panel.isConnected) return;
    heading.textContent = waitedOn();
    body.textContent = describe().join('\n');
    setTimeout(update, 250);
  };
  update();
}

function say(title: string, lines: string[]) {
  heading.textContent = title;
  body.textContent = lines.join('\n');
  // A stop fills the screen, its words in the middle
  panel.style.top = '0';
  panel.style.display = 'flex';
  panel.style.flexDirection = 'column';
  panel.style.justifyContent = 'center';
  panel.style.overflow = 'auto';
  if (!panel.isConnected) document.body.append(panel);
}
