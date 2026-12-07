import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { TgpuRoot } from 'typegpu';

/**
 * Checkpoints for shots that run many frames before the few they save. `FAST=1` turns them on for a
 * shot that names its path with `stage({ checkpoint })`.
 *
 * The first run records: it runs as usual, logs the order in which every GPU promise settled and the
 * bytes every mapped read returned, and at each `mark()` saves every live buffer and texture. A later
 * run of the same tree replays: its CPU code runs in full, but no command buffer submits outside the
 * marked stretches, each GPU promise settles in the recorded order with the recorded bytes, and each
 * `mark()` restores what was saved there before the frames that draw a picture run on the GPU. The
 * pictures are the recording run's, which is a plain run's.
 *
 * A recording is kept under `CHECKPOINTS` (default `shots/generated/checkpoints`) by the shot's name
 * and the hash of every source, and a run of the same sources replays it. `REUSE=1` replays the
 * newest recording of the shot after other changes, as long as the GPU work the replay skips would
 * have done the same: outside the marked stretches, every compute pipeline that runs must have the
 * recording's WGSL and every write to a buffer or texture the recording's bytes. A render pipeline
 * whose WGSL changed may run there only into textures that the marked stretch clears before it loads
 * them and before its picture. Anything else throws, naming the pipeline, write or texture, and asks
 * for a new recording. A texture an unchanged pass draws from a changed one's, such as a history, is
 * restored as the recording saved it; the marked stretch's frames wash it out. A replay whose calls
 * stop matching the log throws.
 */

const BUFFER = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8 };
const TEXTURE = { COPY_SRC: 1, COPY_DST: 2 };
const STAGING = 128 << 20;
/** Bytes per texel of the formats a checkpoint saves and restores. Other formats, depth32float that a copy cannot write and multisampled textures are left to the frames, which draw them anew. */
const TEXEL: Record<string, number> = {
  r8unorm: 1,
  r8snorm: 1,
  r8uint: 1,
  r8sint: 1,
  stencil8: 1,
  rg8unorm: 2,
  rg8snorm: 2,
  rg8uint: 2,
  rg8sint: 2,
  r16float: 2,
  r16uint: 2,
  r16sint: 2,
  depth16unorm: 2,
  rgba8unorm: 4,
  'rgba8unorm-srgb': 4,
  rgba8snorm: 4,
  rgba8uint: 4,
  rgba8sint: 4,
  bgra8unorm: 4,
  'bgra8unorm-srgb': 4,
  r32float: 4,
  r32uint: 4,
  r32sint: 4,
  rg16float: 4,
  rg16uint: 4,
  rg16sint: 4,
  rgb10a2unorm: 4,
  rgb10a2uint: 4,
  rg11b10ufloat: 4,
  rgb9e5ufloat: 4,
  rg32float: 8,
  rg32uint: 8,
  rg32sint: 8,
  rgba16float: 8,
  rgba16uint: 8,
  rgba16sint: 8,
  rgba32float: 16,
  rgba32uint: 16,
  rgba32sint: 16,
};

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const immediate = globalThis.setImmediate;

type Kind = 'done' | 'map' | 'compute' | 'render';
type Settled =
  | { kind: Kind; call: number; ok: boolean; batch?: number; ranges?: [offset: number, size: number, at: number][] }
  | { kind: 'mark'; call: number; batch?: number };
type Tracked = { object: GPUBuffer | GPUTexture; signature: string; live: boolean };
type Attached = { entry: Tracked; clear: boolean };
type Saved = {
  signature: string;
  at: number;
  size: number;
  mips?: { bytesPerRow: number; rows: number; size: [number, number, number]; at: number }[];
};

function sourcesUnder(dir: string, into: string[] = []) {
  for (const name of readdirSync(dir).sort()) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) sourcesUnder(path, into);
    else into.push(path);
  }
  return into;
}

function hashOf(name: string, files: Iterable<string>) {
  const hash = createHash('sha256').update(name);
  const each: Record<string, string> = {};
  for (const file of [...files].sort()) {
    const digest = createHash('sha256').update(readFileSync(file)).digest('hex');
    each[relative(ROOT, file)] = digest;
    hash.update(relative(ROOT, file)).update(digest);
  }
  return { hash: hash.digest('hex'), each };
}

export type Checkpoints = ReturnType<typeof checkpoints>;

/** Tracks what `root` allocates from now on, and records or replays a shot named `name`, whose test is `source`. */
export function checkpoints(root: TgpuRoot, name: string, source: string) {
  const device = root.device;
  const queue = device.queue;
  const slug = name.replace(/[^\w.-]+/g, '_');
  const store = resolve(ROOT, process.env.CHECKPOINTS ?? 'shots/generated/checkpoints');
  const shot = fileURLToPath(source);
  const all = hashOf(name, [
    ...sourcesUnder(join(ROOT, 'src')),
    ...sourcesUnder(join(ROOT, 'tests')).filter((file) => file.endsWith('.ts')),
  ]);
  const own = `${slug}-${all.hash.slice(0, 12)}`;
  // Recordings of this shot that log their pipelines and writes, newest first
  const found = existsSync(store)
    ? readdirSync(store)
        .filter((dir) => dir.startsWith(`${slug}-`) && existsSync(join(store, dir, 'writes.bin')))
        .map((dir) => join(store, dir))
        .sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs)
    : [];
  let replaying = found.find((dir) => dir === join(store, own));
  if (!replaying && process.env.REUSE === '1') {
    replaying = found[0];
    if (!replaying) throw new Error(`REUSE=1: no checkpoint of ${name} to replay; run without REUSE to record one`);
    const before = (JSON.parse(readFileSync(join(replaying, 'meta.json'), 'utf8')) as { each: Record<string, string> }).each;
    const changed = Object.keys({ ...before, ...all.each }).filter((file) => before[file] !== all.each[file]);
    process.stderr.write(`[checkpoint] REUSE ${replaying}, sources changed in ${changed.join(', ') || 'nothing'}\n`);
  }
  const dir = replaying ?? join(store, own);
  /** Whether this replays another tree's recording, whose skipped work it checks. */
  const reusing = replaying !== undefined && replaying !== join(store, own);
  process.stderr.write(`[checkpoint] ${replaying ? 'replay' : 'record'} ${dir}\n`);
  if (!replaying) {
    rmSync(dir, { recursive: true, force: true });
    mkdirSync(dir, { recursive: true });
  }

  const log: Settled[] = replaying ? (JSON.parse(readFileSync(join(dir, 'log.json'), 'utf8')) as Settled[]) : [];
  const requested: Record<Kind, string[]> = replaying
    ? (JSON.parse(readFileSync(join(dir, 'requests.json'), 'utf8')) as Record<Kind, string[]>)
    : { done: [], map: [], compute: [], render: [] };
  const reads = replaying ? readFileSync(join(dir, 'reads.bin')) : undefined;
  const recordedMeta = replaying
    ? (JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8')) as { pipelines: Record<string, string> })
    : undefined;
  // Each pipeline's hash by its kind, label and count among those of that label, and each write's,
  // outside the marked stretches, in order: what the replay checks REUSE against
  const pipelines: Record<string, string> = {};
  const recordedWrites = replaying ? readFileSync(join(dir, 'writes.bin')) : undefined;
  const writes: Buffer[] = [];
  let writeAt = 0;
  const markAt = log.flatMap((event, at) => (event.kind === 'mark' ? [at] : []));
  // While recording: each distinct read once, as many frames read the same bytes
  const recordedReads: Buffer[] = [];
  const readAt = new Map<string, number>();
  let readBytes = 0;
  const counts: Record<Kind, number> = { done: 0, map: 0, compute: 0, render: 0 };
  let marks = 0;
  /** Between a `mark()` and its `release()`, where the GPU draws a saved picture. */
  let marked = false;
  /** While replaying: whether the GPU sits out, outside the marked stretches. */
  let dropping = false;
  /** While replaying: whether maps read the GPU, as a saved picture's do, instead of the log. */
  let reading = false;
  let finished = false;
  // While recording: the promises that settle before any of their continuations ran share a batch
  let batch = 0;
  let batchOpen = false;
  const logged = (event: Settled) => {
    if (!batchOpen) {
      batch++;
      batchOpen = true;
      queueMicrotask(() => (batchOpen = false));
    }
    event.batch = batch;
    log.push(event);
  };

  // The clock and random numbers the CPU read, which a shot that is not seeded reads from the world
  const clock = performance.now;
  const random = Math.random;
  const clocks = replaying ? new Float64Array(readFileSync(join(dir, 'clock.bin')).buffer.slice(0)) : undefined;
  const randoms = replaying ? new Float64Array(readFileSync(join(dir, 'random.bin')).buffer.slice(0)) : undefined;
  const readClocks: number[] = [];
  const readRandoms: number[] = [];
  let clockAt = 0;
  let randomAt = 0;
  performance.now = replaying
    ? () => (clockAt < clocks!.length ? clocks![clockAt++]! : fail(`the clock was read more than the ${clocks!.length} times recorded`))
    : () => {
        const value = clock.call(performance);
        readClocks.push(value);
        return value;
      };
  Math.random = replaying
    ? () => (randomAt < randoms!.length ? randoms![randomAt++]! : fail(`a random number was drawn past the ${randoms!.length} recorded`))
    : () => {
        const value = random();
        readRandoms.push(value);
        return value;
      };

  // Everything the shot allocates, in order, so the same allocation in the replay takes its saved contents
  const tracked: Tracked[] = [];
  const createBuffer = device.createBuffer.bind(device);
  const createTexture = device.createTexture.bind(device);
  const compute = device.createComputePipelineAsync.bind(device);
  const render = device.createRenderPipelineAsync.bind(device);
  const computeNow = device.createComputePipeline.bind(device);
  const renderNow = device.createRenderPipeline.bind(device);
  const shaderModule = device.createShaderModule.bind(device);
  const commandEncoder = device.createCommandEncoder.bind(device);
  const writeBuffer = queue.writeBuffer.bind(queue);
  const writeTexture = queue.writeTexture.bind(queue);
  const submit = queue.submit.bind(queue);
  const workDone = queue.onSubmittedWorkDone.bind(queue);

  // While recording: the map each buffer holds, to keep the bytes the shot reads from it
  const holding = new WeakMap<GPUBuffer, Extract<Settled, { ok: boolean }>>();
  // While replaying: the recorded map a buffer holds instead of a real one
  const faking = new WeakMap<GPUBuffer, { event: Extract<Settled, { ok: boolean }>; next: number; write: boolean }>();

  type Waiting = {
    ready: boolean;
    ok: boolean;
    value?: unknown;
    error?: unknown;
    fake: boolean;
    settle(ok: boolean, value?: unknown, error?: unknown): void;
    buffer?: GPUBuffer;
    write?: boolean;
  };
  const waiting = new Map<string, Waiting>();
  /** While replaying: the first event of the log not yet settled. */
  let cursor = 0;
  let pumping = false;
  let stalled: ReturnType<typeof setTimeout> | undefined;
  /** The replay's first failure, which `finish` throws again in case the shot swallowed it. */
  let failure: Error | undefined;
  const fail = (message: string): never => {
    const error = new Error(`[checkpoint] the replay cannot go on: ${message}; record again without REUSE`);
    failure ??= error;
    for (const entry of waiting.values()) entry.settle(false, undefined, error);
    waiting.clear();
    throw error;
  };

  /**
   * Settles the next batch of logged promises, once the shot has asked for each and the real ones are
   * done, in one turn, so their continuations interleave as they did. Marks are the shot's own calls.
   */
  const pump = () => {
    if (pumping || finished) return;
    pumping = true;
    immediate(() => {
      pumping = false;
      if (finished) return;
      while (log[cursor]?.kind === 'mark') cursor++;
      const first = log[cursor];
      if (!first) return;
      const events: Extract<Settled, { ok: boolean }>[] = [];
      let end = cursor;
      for (; log[end] && log[end]!.batch === first.batch; end++)
        if (log[end]!.kind !== 'mark') events.push(log[end] as (typeof events)[number]);
      for (const event of events) {
        const entry = waiting.get(`${event.kind}#${event.call}`);
        if (!entry?.ready) {
          clearTimeout(stalled);
          stalled = setTimeout(
            () => fail(`waited 30 s for ${event.kind} #${event.call}, event ${cursor} of ${log.length}`),
            30_000,
          ).unref();
          return;
        }
      }
      clearTimeout(stalled);
      // A mark inside the batch is passed once the shot reaches it; the events after it settle with the rest
      cursor = end;
      for (const event of events) {
        const key = `${event.kind}#${event.call}`;
        const entry = waiting.get(key)!;
        waiting.delete(key);
        if (entry.fake) {
          if (event.kind === 'map' && event.ok) faking.set(entry.buffer!, { event, next: 0, write: entry.write! });
          entry.settle(event.ok, undefined, new Error('A recorded GPU promise failed.'));
        } else entry.settle(entry.ok, entry.value, entry.error);
      }
      pump();
    });
  };

  function settleInOrder<T>(kind: Kind, signature: string, real: () => Promise<T>, extra?: Partial<Waiting>): Promise<T> {
    if (finished) return real();
    const call = counts[kind]++;
    if (!replaying) {
      requested[kind].push(signature);
      // The shot awaits the promise itself, so its continuation runs as without a recording, after this one
      const promise = real();
      promise.then(
        () => {
          const event = { kind, call, ok: true };
          logged(event);
          if (kind === 'map') holding.set(extra!.buffer!, event);
        },
        () => logged({ kind, call, ok: false }),
      );
      return promise;
    }
    if (requested[kind][call] !== signature) fail(`${kind} #${call} is ${signature}, recorded as ${requested[kind][call]}`);
    // The CPU sees what the recording saw: only pipelines and a saved picture's reads are real
    const fake = (kind === 'done' || kind === 'map') && !reading;
    return new Promise<T>((resolve, reject) => {
      const entry: Waiting = {
        ready: fake,
        ok: true,
        fake,
        settle: (ok, value, error) => (ok ? resolve(value as T) : reject(error)),
        ...extra,
      };
      waiting.set(`${kind}#${call}`, entry);
      if (!fake) {
        real()
          .then(
            (value) => Object.assign(entry, { ready: true, value }),
            (error: unknown) => Object.assign(entry, { ready: true, ok: false, error }),
          )
          .finally(pump);
      }
      pump();
    });
  }

  // Buffers mapped at creation, with the ranges the shot fills before their first unmap
  const creating = new WeakMap<GPUBuffer, [number, ArrayBuffer][]>();
  function watchBuffer(buffer: GPUBuffer) {
    const mapAsync = buffer.mapAsync.bind(buffer);
    const getMappedRange = buffer.getMappedRange.bind(buffer);
    const unmap = buffer.unmap.bind(buffer);
    buffer.mapAsync = (mode, offset, size) =>
      settleInOrder('map', `${buffer.size}:${mode}:${offset}:${size}`, () => mapAsync(mode, offset, size), {
        buffer,
        write: (mode & 2) !== 0,
      });
    buffer.getMappedRange = (offset = 0, size?: number) => {
      const fake = faking.get(buffer);
      if (fake) {
        const length = size ?? buffer.size - offset;
        if (fake.write) return new ArrayBuffer(length);
        const range = fake.event.ranges?.[fake.next++];
        if (!range || range[0] !== offset || range[1] !== length)
          return fail(`map read ${offset}+${length} of a ${buffer.size}-byte buffer`);
        return new Uint8Array(reads!.subarray(range[2], range[2] + length)).buffer;
      }
      const mapped = getMappedRange(offset, size);
      creating.get(buffer)?.push([offset, mapped]);
      const event = holding.get(buffer);
      if (event && !replaying && !finished) {
        const bytes = Buffer.from(new Uint8Array(mapped).slice());
        const digest = createHash('sha1').update(bytes).digest('hex');
        let at = readAt.get(digest);
        if (at === undefined) {
          at = readBytes;
          readAt.set(digest, at);
          recordedReads.push(bytes);
          readBytes += bytes.length;
        }
        (event.ranges ??= []).push([offset, mapped.byteLength, at]);
      }
      return mapped;
    };
    buffer.unmap = () => {
      const filled = creating.get(buffer);
      if (filled) {
        creating.delete(buffer);
        wrote(`buffer ${buffer.size} ${buffer.label} at creation`, ...filled.flatMap(([at, range]) => [`@${at}`, new Uint8Array(range)]));
      }
      holding.delete(buffer);
      if (faking.delete(buffer)) return;
      unmap();
    };
  }

  function watchDestroy(entry: Tracked) {
    const object = entry.object as { destroy(): void };
    const destroy = object.destroy.bind(object);
    object.destroy = () => {
      entry.live = false;
      destroy();
    };
  }

  device.createBuffer = (descriptor) => {
    const mapped = (descriptor.usage & (BUFFER.MAP_READ | BUFFER.MAP_WRITE)) !== 0;
    const buffer = createBuffer(mapped ? descriptor : { ...descriptor, usage: descriptor.usage | BUFFER.COPY_SRC | BUFFER.COPY_DST });
    watchBuffer(buffer);
    if (descriptor.mappedAtCreation) creating.set(buffer, []);
    if (!mapped) {
      const entry = { object: buffer, signature: `buffer ${descriptor.size} ${descriptor.usage} ${descriptor.label ?? ''}`, live: true };
      tracked.push(entry);
      watchDestroy(entry);
    }
    return buffer;
  };
  const unsaved = new Set<string>();
  device.createTexture = (descriptor) => {
    const saved = TEXEL[descriptor.format] !== undefined && (descriptor.sampleCount ?? 1) === 1;
    const texture = createTexture(saved ? { ...descriptor, usage: descriptor.usage | TEXTURE.COPY_SRC | TEXTURE.COPY_DST } : descriptor);
    if (!saved)
      unsaved.add(
        `${descriptor.format}${(descriptor.sampleCount ?? 1) > 1 ? ` ×${descriptor.sampleCount}` : ''} ${descriptor.label ?? ''}`.trim(),
      );
    else {
      const entry = {
        object: texture,
        signature: `texture ${texture.format} ${texture.width}x${texture.height}x${texture.depthOrArrayLayers} ${texture.mipLevelCount} ${texture.dimension} ${descriptor.usage} ${descriptor.label ?? ''}`,
        live: true,
      };
      tracked.push(entry);
      watchDestroy(entry);
      const createView = texture.createView.bind(texture);
      texture.createView = (view) => {
        const made = createView(view);
        views.set(made, entry);
        return made;
      };
    }
    return texture;
  };
  // Pipelines by what they run: the hash of their shader modules' code and the rest of their descriptor
  const modules = new WeakMap<GPUShaderModule, string>();
  const known = new WeakMap<object, { key: string; kind: 'compute' | 'render'; changed: boolean }>();
  const labels = new Map<string, number>();
  device.createShaderModule = (descriptor) => {
    const module = shaderModule(descriptor);
    modules.set(module, createHash('sha256').update(descriptor.code).digest('hex'));
    return module;
  };
  const describe = (kind: 'compute' | 'render', descriptor: GPUComputePipelineDescriptor | GPURenderPipelineDescriptor) => {
    const label = `${kind} ${descriptor.label ?? ''}`;
    const n = labels.get(label) ?? 0;
    labels.set(label, n + 1);
    const key = `${label}#${n}`;
    const text = JSON.stringify(
      descriptor,
      (field, value: unknown) =>
        (value && typeof value === 'object' && modules.get(value as GPUShaderModule)) ||
        (field === 'layout' && typeof value !== 'string' ? 'layout' : value),
    );
    const hash = createHash('sha256').update(text).digest('hex');
    pipelines[key] = hash;
    return { key, kind, changed: reusing && recordedMeta!.pipelines[key] !== hash };
  };
  const noted = <T extends object>(pipeline: T, about: ReturnType<typeof describe>) => (known.set(pipeline, about), pipeline);
  // The shot awaits the pipeline's own promise, so the note takes a branch of its own
  const noting = <T extends object>(promise: Promise<T>, about: ReturnType<typeof describe>) => {
    promise.then(
      (pipeline) => noted(pipeline, about),
      () => undefined,
    );
    return promise;
  };
  device.createComputePipelineAsync = (descriptor) => {
    const about = describe('compute', descriptor);
    return settleInOrder('compute', descriptor.label ?? '', () => noting(compute(descriptor), about));
  };
  device.createRenderPipelineAsync = (descriptor) => {
    const about = describe('render', descriptor);
    return settleInOrder('render', descriptor.label ?? '', () => noting(render(descriptor), about));
  };
  device.createComputePipeline = (descriptor) => noted(computeNow(descriptor), describe('compute', descriptor));
  device.createRenderPipeline = (descriptor) => noted(renderNow(descriptor), describe('render', descriptor));

  // While replaying with REUSE: textures a changed render pipeline drew into outside the marked
  // stretches, which the marked stretch must clear before it loads them and before its picture
  const views = new WeakMap<GPUTextureView, Tracked>();
  const stale = new Map<Tracked, string>();
  const ran = new Set<string>();
  const used = (pipeline: object, attached: Attached[]) => {
    const about = known.get(pipeline);
    if (!about?.changed) return;
    ran.add(about.key);
    if (marked) return;
    if (about.kind === 'compute') fail(`${about.key} has new WGSL and runs outside the marked frames`);
    for (const { entry } of attached) stale.set(entry, about.key);
  };
  device.createCommandEncoder = (descriptor) => {
    const encoder = commandEncoder(descriptor);
    if (!replaying) return encoder;
    const beginCompute = encoder.beginComputePass.bind(encoder);
    const beginRender = encoder.beginRenderPass.bind(encoder);
    encoder.beginComputePass = (pass) => {
      const encoded = beginCompute(pass);
      const setPipeline = encoded.setPipeline.bind(encoded);
      encoded.setPipeline = (pipeline) => (used(pipeline, []), setPipeline(pipeline));
      return encoded;
    };
    encoder.beginRenderPass = (pass) => {
      const attached: Attached[] = [];
      for (const color of pass.colorAttachments) {
        const entry = color && views.get(color.view as GPUTextureView);
        if (entry) attached.push({ entry, clear: color.loadOp === 'clear' });
      }
      const depth = pass.depthStencilAttachment;
      const entry = depth && views.get(depth.view as GPUTextureView);
      if (entry) attached.push({ entry, clear: depth.depthLoadOp !== 'load' && depth.stencilLoadOp !== 'load' });
      if (marked) {
        for (const { entry, clear } of attached) {
          if (clear) stale.delete(entry);
          else if (stale.has(entry))
            fail(`the marked frames load ${entry.signature}, which ${stale.get(entry)} drew with new WGSL outside them`);
        }
      }
      const encoded = beginRender(pass);
      const setPipeline = encoded.setPipeline.bind(encoded);
      encoded.setPipeline = (pipeline) => (used(pipeline, attached), setPipeline(pipeline));
      return encoded;
    };
    return encoder;
  };

  /** Outside the marked stretches: logs a write's hash, or checks it against the recording's. */
  const wrote = (target: string, ...parts: (Uint8Array | string)[]) => {
    if (marked || finished || (replaying && !reusing)) return;
    const hash = createHash('sha1').update(target);
    for (const part of parts) hash.update(part);
    const digest = hash.digest().subarray(0, 8);
    if (!replaying) return void writes.push(digest);
    const at = writeAt++;
    if (at * 8 >= recordedWrites!.length || !digest.equals(recordedWrites!.subarray(at * 8, at * 8 + 8))) {
      fail(`write #${at} outside the marked frames, to ${target}, differs from the recording's`);
    }
  };
  const bytesOf = (data: ArrayBufferLike | ArrayBufferView, offset = 0, size?: number) => {
    if (ArrayBuffer.isView(data)) {
      const each = 'BYTES_PER_ELEMENT' in data ? (data.BYTES_PER_ELEMENT as number) : 1;
      return new Uint8Array(
        data.buffer,
        data.byteOffset + offset * each,
        size === undefined ? data.byteLength - offset * each : size * each,
      );
    }
    return new Uint8Array(data, offset, size);
  };
  queue.writeBuffer = (buffer, at, data, offset, size) => {
    wrote(`buffer ${buffer.size} ${buffer.label} @${at}`, bytesOf(data, offset, size));
    writeBuffer(buffer, at, data, offset, size);
  };
  queue.writeTexture = ((
    destination: GPUTexelCopyTextureInfo,
    data: GPUAllowSharedBufferSource,
    layout: GPUTexelCopyBufferLayout,
    size: GPUExtent3DStrict,
  ) => {
    const { texture, ...rest } = destination;
    wrote(`texture ${texture.format} ${texture.label} ${JSON.stringify([rest, layout, size])}`, bytesOf(data));
    writeTexture(destination, data, layout, size);
  }) as typeof queue.writeTexture;

  queue.submit = (buffers) => {
    if (!dropping) submit(buffers);
  };
  queue.onSubmittedWorkDone = () => settleInOrder('done', '', () => workDone());

  /**
   * Copies every live allocation into staging buffers behind the work submitted so far, without
   * waiting, so the shot goes on at once; the returned promise writes them to `<file>.bin` and `.json`.
   */
  function capture(file: string) {
    const entries = tracked.filter((entry) => entry.live);
    const chunks: { staging: GPUBuffer; items: Saved[] }[] = [];
    let next = 0;
    while (next < entries.length) {
      const encoder = device.createCommandEncoder();
      const items: Saved[] = [];
      const copies: (() => void)[] = [];
      let used = 0;
      for (; next < entries.length; next++) {
        const { object, signature } = entries[next]!;
        const at = used;
        if ('mapAsync' in object) {
          const size = object.size & ~3;
          if (used > 0 && used + size > STAGING) break;
          items.push({ signature, at, size });
          copies.push(() => encoder.copyBufferToBuffer(object, 0, staging, at, size));
          used += Math.ceil(size / 256) * 256;
        } else {
          const texel = TEXEL[object.format]!;
          const mips: NonNullable<Saved['mips']> = [];
          let size = 0;
          for (let mip = 0; mip < object.mipLevelCount; mip++) {
            const width = Math.max(1, object.width >> mip);
            const height = Math.max(1, object.height >> mip);
            const layers = object.dimension === '3d' ? Math.max(1, object.depthOrArrayLayers >> mip) : object.depthOrArrayLayers;
            const bytesPerRow = Math.ceil((width * texel) / 256) * 256;
            mips.push({ bytesPerRow, rows: height, size: [width, height, layers], at: size });
            size += bytesPerRow * height * layers;
          }
          if (used > 0 && used + size > STAGING) break;
          items.push({ signature, at, size, mips });
          copies.push(() => {
            for (const [mip, layout] of mips.entries()) {
              encoder.copyTextureToBuffer(
                { texture: object, mipLevel: mip },
                { buffer: staging, offset: at + layout.at, bytesPerRow: layout.bytesPerRow, rowsPerImage: layout.rows },
                layout.size,
              );
            }
          });
          used += Math.ceil(size / 256) * 256;
        }
      }
      const staging = createBuffer({ size: Math.max(used, 256), usage: BUFFER.MAP_READ | BUFFER.COPY_DST });
      for (const copy of copies) copy();
      submit([encoder.finish()]);
      chunks.push({ staging, items });
    }
    return (async () => {
      const parts: Buffer[] = [];
      const saved: Saved[] = [];
      let written = 0;
      for (const { staging, items } of chunks) {
        await staging.mapAsync(BUFFER.MAP_READ);
        const bytes = Buffer.from(staging.getMappedRange());
        for (const item of items) {
          parts.push(Buffer.from(bytes.subarray(item.at, item.at + item.size)));
          saved.push({ ...item, at: written });
          written += item.size;
        }
        staging.unmap();
        staging.destroy();
      }
      writeFileSync(join(dir, `${file}.bin`), Buffer.concat(parts));
      writeFileSync(join(dir, `${file}.json`), JSON.stringify(saved));
      process.stderr.write(
        `[checkpoint] ${file}: ${saved.length} allocations, ${(written / 2 ** 20).toFixed(0)} MiB; left to the frames: ${[...unsaved].join(', ')}\n`,
      );
    })();
  }
  const capturing: Promise<void>[] = [];

  /** Writes what mark `n` saved into the live allocations with the same signatures, in order. */
  function restore(n: number) {
    const saved = JSON.parse(readFileSync(join(dir, `gpu-${n}.json`), 'utf8')) as Saved[];
    const bytes = readFileSync(join(dir, `gpu-${n}.bin`));
    const queues = new Map<string, Saved[]>();
    for (const item of saved) {
      const list = queues.get(item.signature) ?? [];
      list.push(item);
      queues.set(item.signature, list);
    }
    let unmatched = 0;
    for (const { object, signature } of tracked.filter((entry) => entry.live)) {
      const item = queues.get(signature)?.shift();
      if (!item) unmatched++;
      else if ('mapAsync' in object) writeBuffer(object, 0, bytes.subarray(item.at, item.at + item.size));
      else {
        for (const [mip, layout] of item.mips!.entries()) {
          writeTexture(
            { texture: object, mipLevel: mip },
            bytes.subarray(item.at + layout.at, item.at + layout.at + layout.bytesPerRow * layout.rows * layout.size[2]),
            { bytesPerRow: layout.bytesPerRow, rowsPerImage: layout.rows },
            layout.size,
          );
        }
      }
    }
    const left = [...queues.values()].reduce((sum, list) => sum + list.length, 0);
    if ((unmatched || left) && process.env.REUSE !== '1')
      fail(`${unmatched} allocations have no saved contents and ${left} saved ones no allocation at mark ${n}`);
    if (unmatched || left)
      process.stderr.write(`[checkpoint] mark ${n}: ${unmatched} new allocations drawn from scratch, ${left} saved ones unused\n`);
  }

  /** Names each allocation whose bytes after the restore at mark `n` differ from the recording's. */
  function verify(n: number) {
    const before = JSON.parse(readFileSync(join(dir, `gpu-${n}.json`), 'utf8')) as Saved[];
    const after = JSON.parse(readFileSync(join(dir, `verify-${n}.json`), 'utf8')) as Saved[];
    const a = readFileSync(join(dir, `gpu-${n}.bin`));
    const b = readFileSync(join(dir, `verify-${n}.bin`));
    const differ = after.filter(
      (item, k) => !a.subarray(before[k]!.at, before[k]!.at + before[k]!.size).equals(b.subarray(item.at, item.at + item.size)),
    );
    process.stderr.write(
      `[checkpoint] verify mark ${n}: ${differ.length} of ${after.length} differ${differ.map((item) => `\n  ${item.signature}`).join('')}\n`,
    );
  }

  return {
    /** From the shot's first frame, the replay runs without the GPU. */
    begin() {
      if (replaying && marks === 0) dropping = true;
    },
    /** Before the frames of a saved picture: saves the GPU's contents, or restores them and lets the GPU run. */
    mark() {
      const n = marks++;
      marked = true;
      if (!replaying) {
        logged({ kind: 'mark', call: n });
        capturing.push(capture(`gpu-${n}`));
        return;
      }
      if (markAt[n] === undefined || cursor < markAt[n]!) fail(`mark ${n} came at event ${cursor}, recorded at ${markAt[n]}`);
      restore(n);
      if (process.env.CHECKPOINT_VERIFY === '1') capturing.push(capture(`verify-${n}`).then(() => verify(n)));
      dropping = false;
    },
    /** After a saved picture is read: the replay goes on without the GPU. */
    release() {
      marked = false;
      if (!replaying) return;
      dropping = true;
      for (const [entry, key] of stale)
        fail(`the marked frames never clear ${entry.signature}, which ${key} drew with new WGSL outside them`);
    },
    /** Runs `read`, whose maps then read the GPU, as reading a saved picture must. */
    real<T>(read: () => Promise<T>) {
      reading = true;
      try {
        return read();
      } finally {
        reading = false;
      }
    },
    /** Keeps the recording once the shot has run to its end. */
    async finish() {
      await Promise.all(capturing);
      finished = true;
      clearTimeout(stalled);
      Object.assign(device, {
        createBuffer,
        createTexture,
        createComputePipelineAsync: compute,
        createRenderPipelineAsync: render,
        createComputePipeline: computeNow,
        createRenderPipeline: renderNow,
        createShaderModule: shaderModule,
        createCommandEncoder: commandEncoder,
      });
      Object.assign(queue, { submit, onSubmittedWorkDone: workDone, writeBuffer, writeTexture });
      performance.now = clock;
      Math.random = random;
      if (replaying) {
        if (failure) throw failure;
        if (reusing && writeAt * 8 !== recordedWrites!.length)
          throw new Error(
            `[checkpoint] the replay wrote ${writeAt} times outside the marked frames, the recording ${recordedWrites!.length / 8}; record again without REUSE`,
          );
        if (ran.size) process.stderr.write(`[checkpoint] new WGSL ran only where the marked frames draw: ${[...ran].join(', ')}\n`);
        return;
      }
      writeFileSync(join(dir, 'clock.bin'), new Float64Array(readClocks));
      writeFileSync(join(dir, 'random.bin'), new Float64Array(readRandoms));
      writeFileSync(join(dir, 'log.json'), JSON.stringify(log));
      writeFileSync(join(dir, 'requests.json'), JSON.stringify(requested));
      writeFileSync(join(dir, 'reads.bin'), Buffer.concat(recordedReads));
      writeFileSync(join(dir, 'writes.bin'), Buffer.concat(writes));
      writeFileSync(
        join(dir, 'meta.json'),
        JSON.stringify({ name, test: relative(ROOT, shot), all: all.hash, each: all.each, marks, pipelines }),
      );
      // The two newest recordings of a shot stay
      const old = readdirSync(store)
        .filter((other) => other.startsWith(`${slug}-`) && join(store, other) !== dir)
        .map((other) => join(store, other))
        .sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs)
        .slice(1);
      for (const path of old) rmSync(path, { recursive: true, force: true });
    },
  };
}
