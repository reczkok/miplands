import { afterEach, beforeEach, expect, it, vi } from 'vitest';

vi.mock('typegpu', async (actual) => {
  const typegpu = await actual<typeof import('typegpu')>();
  const realInit = typegpu.tgpu.initFromDevice.bind(typegpu.tgpu);
  return {
    ...typegpu,
    tgpu: {
      ...typegpu.tgpu,
      initFromDevice: (opts: Parameters<typeof realInit>[0]) =>
        typeof opts.device.createBindGroupLayout === 'function'
          ? realInit(opts)
          : ({ device: opts.device, destroy: vi.fn() } as unknown as ReturnType<typeof realInit>),
    },
  };
});

/** A device the page's wrappers can wrap, which the test loses at will, and which its destroy loses as destroyed. */
function fakeDevice() {
  let lose!: (info: { reason: string; message: string }) => void;
  const device = {
    adapterInfo: { vendor: 'apple', architecture: 'common-3' },
    lost: new Promise((resolve) => (lose = resolve)),
    queue: { submit: vi.fn(), onSubmittedWorkDone: async () => {} },
    createShaderModule: vi.fn(() => ({})),
    createRenderPipelineAsync: vi.fn(async () => ({})),
    createComputePipelineAsync: vi.fn(async () => ({})),
    createBuffer: vi.fn(() => ({ destroy() {} })),
    createTexture: vi.fn(() => ({ destroy() {} })),
    destroy: vi.fn(() => lose({ reason: 'destroyed', message: '' })),
  };
  return {
    device: device as unknown as GPUDevice & { destroy: typeof device.destroy },
    lose: () => lose({ reason: 'unknown', message: 'gone' }),
  };
}

/** An adapter that hands out `device`. */
const adapterOf = (device: GPUDevice) =>
  ({
    features: new Set(),
    limits: { maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 28, maxStorageBuffersPerShaderStage: 8 },
    requestDevice: async () => device,
  }) as unknown as GPUAdapter;

/** Spies on every way the page could keep or hear something: storage, listeners, timers that repeat and the DOM. */
function spies() {
  const storage = () => ({ getItem: vi.fn(() => '1'), setItem: vi.fn(), removeItem: vi.fn() });
  const body = { append: vi.fn() };
  const element = () => ({
    style: {},
    append: vi.fn(),
    replaceChildren: vi.fn(),
    addEventListener: vi.fn(),
    remove: vi.fn(),
    isConnected: false,
  });
  const document = {
    hidden: false,
    body,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    createElement: vi.fn(element),
    querySelector: vi.fn(() => null),
  };
  const page = {
    localStorage: storage(),
    sessionStorage: storage(),
    document,
    addEventListener: vi.fn(),
    setInterval: vi.fn(),
    navigator: { userAgent: 'test', gpu: { requestAdapter: vi.fn() } },
  };
  class Pass {
    setPipeline(_pipeline: unknown) {}
  }
  vi.stubGlobal('GPUComputePassEncoder', class extends Pass {});
  vi.stubGlobal('GPURenderPassEncoder', class extends Pass {});
  for (const [name, value] of Object.entries(page)) vi.stubGlobal(name, value);
  return page;
}

beforeEach(() => {
  vi.resetModules();
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it('reads, writes and listens to nothing as it is imported', async () => {
  const page = spies();
  await import('../src/app/gpu.ts');
  const touched = [page.localStorage, page.sessionStorage]
    .flatMap((storage) => Object.values(storage))
    .filter((spy) => spy.mock.calls.length);
  expect({
    touched,
    listened: page.document.addEventListener.mock.calls.length + page.addEventListener.mock.calls.length,
    made: page.document.createElement.mock.calls.length,
  }).toEqual({ touched: [], listened: 0, made: 0 });
});

it('builds the world again on a new device after each loss, twice a page, then stops on the screen', async () => {
  const page = spies();
  const gpu = await import('../src/app/gpu.ts');
  const devices = [fakeDevice(), fakeDevice(), fakeDevice()];
  page.navigator.gpu.requestAdapter.mockImplementation(async () =>
    adapterOf(devices[page.navigator.gpu.requestAdapter.mock.calls.length]!.device),
  );
  const hosted = devices.map(() => ({ destroy: vi.fn(), run: vi.fn(() => Promise.reject(new Error('destroyed'))) }));
  const built: number[] = [];
  const cover = { recovering: vi.fn(), stopped: vi.fn() };
  const session = gpu.begin(
    adapterOf(devices[0]!.device),
    [],
    (_root, generation) => {
      built.push(generation.number);
      generation.ready();
      return hosted[generation.number - 1]!;
    },
    cover,
  );
  await vi.waitFor(() => expect(session.state.state).toBe('playable'));
  const wrapped = GPURenderPassEncoder.prototype.setPipeline;

  for (const [lost, { lose }] of devices.entries()) {
    lose();
    if (lost < 2) await vi.waitFor(() => expect(session.state).toMatchObject({ state: 'playable', generation: lost + 2 }));
  }
  await vi.waitFor(() => expect(session.state).toMatchObject({ state: 'stopped', why: 'lost' }));
  expect(built).toEqual([1, 2, 3]);
  expect(hosted.map(({ destroy }) => destroy.mock.calls.length)).toEqual([1, 1, 1]);
  expect(devices.map(({ device }) => device.destroy.mock.calls.length)).toEqual([1, 1, 1]);
  expect([cover.recovering.mock.calls.length, cover.stopped.mock.calls.length]).toEqual([2, 1]);
  expect(GPURenderPassEncoder.prototype.setPipeline).toBe(wrapped);
  expect(page.setInterval).not.toHaveBeenCalled();
  expect(page.document.addEventListener.mock.calls.filter(([type]) => type === 'visibilitychange')).toHaveLength(1);
});

it("lists only the latest session's compiles after each loss, leaving no timer of the last", async () => {
  // With `?dev&compile=debug` each session lists its compiles four times a second while the list shows
  const page = spies();
  vi.stubGlobal('location', { search: '?dev&compile=debug' });
  vi.stubGlobal('window', {});
  const listed = vi.fn();
  vi.doMock('../src/app/stop.ts', () => ({ showing: () => true, list: listed, hide: vi.fn(), say: vi.fn() }));
  vi.useFakeTimers();
  try {
    const gpu = await import('../src/app/gpu.ts');
    const devices = [fakeDevice(), fakeDevice(), fakeDevice()];
    page.navigator.gpu.requestAdapter.mockImplementation(async () =>
      adapterOf(devices[page.navigator.gpu.requestAdapter.mock.calls.length]!.device),
    );
    const session = gpu.begin(
      adapterOf(devices[0]!.device),
      [],
      (_root, generation) => {
        generation.ready();
        return { destroy: vi.fn(), run: vi.fn(() => Promise.reject(new Error('destroyed'))) };
      },
      { recovering: vi.fn(), stopped: vi.fn() },
    );
    await vi.waitFor(() => expect(session.state.state).toBe('playable'));
    for (const [lost, { lose }] of devices.slice(0, 2).entries()) {
      lose();
      await vi.waitFor(() => expect(session.state).toMatchObject({ state: 'playable', generation: lost + 2 }));
    }
    await vi.advanceTimersByTimeAsync(1000);
    expect(vi.getTimerCount()).toBe(1);
    listed.mockClear();
    await vi.advanceTimersByTimeAsync(1000);
    expect(listed).toHaveBeenCalledTimes(4);
  } finally {
    vi.useRealTimers();
    vi.doUnmock('../src/stop.ts');
  }
});

it('keeps no more compiles pending than `?compile=` lets, however many are asked at once', async () => {
  spies();
  vi.stubGlobal('location', { search: '?dev&compile=2' });
  const gpu = await import('../src/app/gpu.ts');
  const { device } = fakeDevice();
  let pending = 0;
  let most = 0;
  const made: (() => void)[] = [];
  vi.mocked(device.createRenderPipelineAsync).mockImplementation(
    () =>
      new Promise((resolve) => {
        most = Math.max(most, ++pending);
        made.push(() => (pending--, resolve({} as GPURenderPipeline)));
      }),
  );
  const asked: Promise<unknown>[] = [];
  gpu.begin(
    adapterOf(device),
    [],
    (root) => {
      for (let n = 0; n < 6; n++)
        asked.push(
          (root as unknown as { device: GPUDevice }).device.createRenderPipelineAsync({ label: `${n}` } as GPURenderPipelineDescriptor),
        );
      return { destroy: vi.fn(), run: vi.fn(() => new Promise(() => {})) };
    },
    { recovering: vi.fn(), stopped: vi.fn() },
  );
  await vi.waitFor(() => expect(asked).toHaveLength(6));
  for (let settled = 0; settled < 6; settled++) {
    await vi.waitFor(() => expect(made.length).toBeGreaterThan(settled));
    made[settled]!();
  }
  await Promise.all(asked);
  expect(most).toBe(2);
});

it('lists the compiles once none has settled for 25 s, not while every compile is pending and they settle steadily', async () => {
  /** Loads with forty compiles asked at once, one settling each `every` ms, for a minute: whether the list showed. */
  const listedFor = async (every: number) => {
    vi.resetModules();
    spies();
    const listed = vi.fn();
    vi.doMock('../src/app/stop.ts', () => ({ showing: () => listed.mock.calls.length > 0, list: listed, hide: vi.fn(), say: vi.fn() }));
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] });
    try {
      const gpu = await import('../src/app/gpu.ts');
      const { device } = fakeDevice();
      const made: (() => void)[] = [];
      vi.mocked(device.createRenderPipelineAsync).mockImplementation(
        () => new Promise((resolve) => made.push(() => resolve({} as GPURenderPipeline))),
      );
      gpu.begin(
        adapterOf(device),
        [],
        (root) => {
          for (let n = 0; n < 40; n++)
            void (root as unknown as { device: GPUDevice }).device.createRenderPipelineAsync({
              label: `${n}`,
            } as GPURenderPipelineDescriptor);
          return { destroy: vi.fn(), run: vi.fn(() => new Promise(() => {})) };
        },
        { recovering: vi.fn(), stopped: vi.fn() },
      );
      await vi.waitFor(() => expect(made).toHaveLength(40));
      for (let t = 0; t < 60_000; t += every) {
        await vi.advanceTimersByTimeAsync(every);
        made.shift()?.();
      }
      return listed.mock.calls.length > 0;
    } finally {
      vi.useRealTimers();
      vi.doUnmock('../src/stop.ts');
    }
  };
  expect(await listedFor(1_500)).toBe(false);
  expect(await listedFor(30_000)).toBe(true);
});

it('tears down cleanly without deadlocking when startup build rejects alongside a device loss', async () => {
  const page = spies();
  page.navigator.gpu.requestAdapter.mockImplementation(() => new Promise(() => {}));
  const gpu = await import('../src/app/gpu.ts');
  const { device, lose } = fakeDevice();
  let rootDestroy!: ReturnType<typeof vi.fn>;
  const prepared = Promise.withResolvers<void>();
  prepared.promise.catch(() => {});
  const cover = { recovering: vi.fn(), stopped: vi.fn() };
  let entered!: () => void;
  const building = new Promise<void>((resolve) => (entered = resolve));
  const session = gpu.begin(
    adapterOf(device),
    [],
    async (root) => {
      rootDestroy = root.destroy as ReturnType<typeof vi.fn>;
      entered();
      await prepared.promise;
      return { destroy: vi.fn(), run: vi.fn(() => Promise.reject(new Error('destroyed'))) };
    },
    cover,
  );
  await building;
  lose();
  await vi.waitFor(() => expect(session.state.state).toBe('recovering'));
  expect([rootDestroy.mock.calls.length, device.destroy.mock.calls.length]).toEqual([1, 1]);
  prepared.reject(new Error('blocks.png failed'));
  await session.stop();
  expect(session.state).toEqual({ state: 'stopped', why: 'disposed' });
  expect([rootDestroy.mock.calls.length, device.destroy.mock.calls.length]).toEqual([1, 1]);
  expect(cover.stopped).not.toHaveBeenCalled();
});

it('aborts queued compiles and does not deadlock on hung hosted.run() during startup loss or stop', async () => {
  const page = spies();
  vi.stubGlobal('location', { search: '?dev&compile=1' });
  const gpu = await import('../src/app/gpu.ts');
  const first = fakeDevice();
  const second = fakeDevice();
  page.navigator.gpu.requestAdapter.mockResolvedValueOnce(adapterOf(second.device));
  // First compile hangs forever, second waits in `turn()` behind `?compile=1`
  vi.mocked(first.device.createRenderPipelineAsync).mockImplementation(() => new Promise(() => {}));
  const hosted1 = { destroy: vi.fn(), run: vi.fn(() => new Promise(() => {})) };
  const hosted2 = { destroy: vi.fn(), run: vi.fn(() => new Promise(() => {})) };
  const signals: AbortSignal[] = [];
  const leans: boolean[] = [];
  let queued!: Promise<unknown>;
  const cover = { recovering: vi.fn(), stopped: vi.fn() };
  const session = gpu.begin(
    adapterOf(first.device),
    [],
    (root, generation) => {
      signals.push(generation.signal);
      leans.push(generation.lean);
      if (generation.number === 1) {
        const dev = (root as unknown as { device: GPUDevice }).device;
        void dev.createRenderPipelineAsync({ label: 'hung' } as GPURenderPipelineDescriptor).catch(() => {});
        queued = dev.createRenderPipelineAsync({ label: 'queued' } as GPURenderPipelineDescriptor);
        return hosted1;
      }
      return hosted2;
    },
    cover,
  );

  await vi.waitFor(() => expect(signals).toHaveLength(1));
  first.lose();
  await expect(queued).rejects.toThrow(/session aborted/i);
  expect(signals[0]!.aborted).toBe(true);
  expect(hosted1.destroy).toHaveBeenCalledTimes(1);
  expect(first.device.destroy).toHaveBeenCalledTimes(1);

  await vi.waitFor(() => expect(signals).toHaveLength(2));
  expect(leans).toEqual([false, true]);
  expect(cover.recovering).toHaveBeenCalledWith(true);

  await session.stop();
  expect(session.state).toEqual({ state: 'stopped', why: 'disposed' });
  expect(signals[1]!.aborted).toBe(true);
  expect(hosted2.destroy).toHaveBeenCalledTimes(1);
  expect(second.device.destroy).toHaveBeenCalledTimes(1);
});

it('recovers once into lean mode on startup OOM and stops cleanly on a second OOM in lean mode', async () => {
  const page = spies();
  const gpu = await import('../src/app/gpu.ts');
  const first = fakeDevice();
  const second = fakeDevice();
  page.navigator.gpu.requestAdapter.mockResolvedValueOnce(adapterOf(second.device));
  const seen: { number: number; lean: boolean }[] = [];
  const fails: ((error: unknown) => void)[] = [];
  const cover = { recovering: vi.fn(), stopped: vi.fn() };
  const session = gpu.begin(
    adapterOf(first.device),
    [],
    (_root, generation) => {
      seen.push({ number: generation.number, lean: generation.lean });
      fails.push(generation.fail);
      return { destroy: vi.fn(), run: vi.fn(() => new Promise(() => {})) };
    },
    cover,
  );

  await vi.waitFor(() => expect(seen).toHaveLength(1));
  expect(seen[0]).toEqual({ number: 1, lean: false });

  // Startup OOM on generation 1 recovers once in lean mode
  fails[0]!(new Error('Out of memory allocating shadow map'));
  await vi.waitFor(() => expect(seen).toHaveLength(2));
  expect(seen[1]).toEqual({ number: 2, lean: true });
  expect(cover.recovering).toHaveBeenCalledExactlyOnceWith(true);

  // A second OOM while already lean stops cleanly without retrying
  const secondOom = new Error('Out of memory in lean mode');
  fails[1]!(secondOom);
  await vi.waitFor(() => expect(cover.stopped).toHaveBeenCalledTimes(1));
  expect(session.state).toMatchObject({ state: 'stopped', why: 'error', phase: 'warming' });
  expect(page.navigator.gpu.requestAdapter).toHaveBeenCalledTimes(1);
});

it('destroys hosted, root and device once and releases pointer lock when generation.fail stops a playable session', async () => {
  const page = spies();
  const exitPointerLock = vi.fn();
  Object.assign(page.document, { pointerLockElement: {}, exitPointerLock });
  const gpu = await import('../src/app/gpu.ts');
  const { device } = fakeDevice();
  let rootDestroy!: ReturnType<typeof vi.fn>;
  let fail!: (error: unknown) => void;
  const hosted = { destroy: vi.fn(), run: vi.fn(() => Promise.reject(new Error('destroyed'))) };
  const cover = { recovering: vi.fn(), stopped: vi.fn() };
  const session = gpu.begin(
    adapterOf(device),
    [],
    (root, generation) => {
      rootDestroy = root.destroy as ReturnType<typeof vi.fn>;
      fail = generation.fail;
      generation.ready();
      return hosted;
    },
    cover,
  );
  await vi.waitFor(() => expect(session.state.state).toBe('playable'));

  fail(new Error('derive failed'));
  await vi.waitFor(() => expect(cover.stopped).toHaveBeenCalledTimes(1));
  expect(session.state).toMatchObject({ state: 'stopped', why: 'error', phase: 'playable' });
  expect([hosted.destroy.mock.calls.length, rootDestroy.mock.calls.length, device.destroy.mock.calls.length]).toEqual([1, 1, 1]);
  expect(exitPointerLock).toHaveBeenCalledTimes(1);
});

it('warns once at 25 s, pauses while hidden, and times out hung warming compiles after 60 s of visible time', async () => {
  const page = spies();
  vi.stubGlobal('location', { search: '?dev=0' });
  vi.doMock('../src/app/stop.ts', () => ({ showing: () => false, list: vi.fn(), hide: vi.fn(), say: vi.fn() }));
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] });
  try {
    const gpu = await import('../src/app/gpu.ts');
    const first = fakeDevice();
    const second = fakeDevice();
    page.navigator.gpu.requestAdapter.mockResolvedValueOnce(adapterOf(second.device));
    vi.mocked(first.device.createRenderPipelineAsync).mockImplementation(() => new Promise(() => {}));
    vi.mocked(second.device.createRenderPipelineAsync).mockImplementation(() => new Promise(() => {}));

    const gens: { number: number; lean: boolean }[] = [];
    const cover = { recovering: vi.fn(), stalled: vi.fn(), stopped: vi.fn() };
    const session = gpu.begin(
      adapterOf(first.device),
      [],
      (root, generation) => {
        gens.push({ number: generation.number, lean: generation.lean });
        const dev = (root as unknown as { device: GPUDevice }).device;
        void dev.createRenderPipelineAsync({ label: 'hung-shader' } as GPURenderPipelineDescriptor).catch(() => {});
        return { destroy: vi.fn(), run: vi.fn(() => new Promise(() => {})) };
      },
      cover,
    );

    await vi.waitFor(() => expect(gens).toHaveLength(1));
    expect(session.state).toMatchObject({ state: 'warming', generation: 1 });

    // Background tab pauses stall and timeout tracking
    page.document.hidden = true;
    await vi.advanceTimersByTimeAsync(90_000);
    expect(cover.stalled).not.toHaveBeenCalled();
    expect(session.state).toMatchObject({ state: 'warming', generation: 1 });

    // Visible again: stalled fires once past 25 s and is not spammed
    page.document.hidden = false;
    await vi.advanceTimersByTimeAsync(27_000);
    expect(cover.stalled).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(cover.stalled).toHaveBeenCalledTimes(1);
    expect(session.state).toMatchObject({ state: 'warming', generation: 1 });

    // Past 60 s visible without progress: generation 1 tears down and recovers into lean generation 2
    await vi.advanceTimersByTimeAsync(30_000);
    await vi.waitFor(() => expect(gens).toHaveLength(2));
    expect(gens[1]).toEqual({ number: 2, lean: true });
    expect(first.device.destroy).toHaveBeenCalledTimes(1);
    expect(cover.recovering).toHaveBeenCalledExactlyOnceWith(true);

    // If lean generation 2 also hangs on the same compile past 60 s, machine hits repeated loss and stops cleanly
    await vi.advanceTimersByTimeAsync(65_000);
    await vi.waitFor(() => expect(cover.stopped).toHaveBeenCalledTimes(1));
    expect(session.state).toMatchObject({ state: 'stopped', why: 'lost', repeated: true });
    expect(second.device.destroy).toHaveBeenCalledTimes(1);
  } finally {
    vi.useRealTimers();
    vi.doUnmock('../src/app/stop.ts');
  }
});

it('times out a stalled startup queue with zero pending compiles and ignores a 90 s suspended tab', async () => {
  const page = spies();
  const listeners = new Map<string, Set<() => void>>();
  page.document.addEventListener.mockImplementation((type: string, fn: () => void, opts?: { signal?: AbortSignal }) => {
    const set = listeners.get(type) ?? new Set();
    listeners.set(type, set);
    set.add(fn);
    opts?.signal?.addEventListener('abort', () => set.delete(fn), { once: true });
  });
  const fire = (type: string) => {
    for (const fn of listeners.get(type) ?? []) fn();
  };
  vi.stubGlobal('location', { search: '?dev=0' });
  vi.doMock('../src/app/stop.ts', () => ({ showing: () => false, list: vi.fn(), hide: vi.fn(), say: vi.fn() }));
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance', 'Date'] });
  try {
    const gpu = await import('../src/app/gpu.ts');
    const first = fakeDevice();
    const second = fakeDevice();
    page.navigator.gpu.requestAdapter.mockResolvedValueOnce(adapterOf(second.device));
    const cover = { recovering: vi.fn(), stalled: vi.fn(), stopped: vi.fn() };
    const gens: number[] = [];
    const session = gpu.begin(
      adapterOf(first.device),
      [],
      (_root, generation) => {
        gens.push(generation.number);
        if (generation.number === 2) generation.ready();
        return { destroy: vi.fn(), run: vi.fn(() => Promise.reject(new Error('destroyed'))) };
      },
      cover,
    );
    await vi.waitFor(() => expect(gens).toEqual([1]));

    // Simulate a 90 s suspended background tab (clock jumps without delivering hidden timers)
    page.document.hidden = true;
    fire('visibilitychange');
    vi.setSystemTime(Date.now() + 90_000);
    page.document.hidden = false;
    fire('visibilitychange');
    await vi.advanceTimersByTimeAsync(1_000);
    expect(cover.stalled).not.toHaveBeenCalled();
    expect(session.state).toMatchObject({ state: 'warming', generation: 1 });

    // Stalled GPU queue (no pending compiles, never reaches ready()): recovers after 60 s visible
    await vi.advanceTimersByTimeAsync(62_000);
    await vi.waitFor(() => expect(session.state).toMatchObject({ state: 'playable', generation: 2 }));
    expect(cover.stalled).toHaveBeenCalledTimes(1);
    expect(first.device.destroy).toHaveBeenCalledTimes(1);
    await session.stop();
  } finally {
    vi.useRealTimers();
    vi.doUnmock('../src/app/stop.ts');
  }
});

it('also times out hung warming compiles under ?dev&compile=debug', async () => {
  const page = spies();
  vi.stubGlobal('location', { search: '?dev&compile=debug' });
  vi.stubGlobal('window', {});
  vi.doMock('../src/app/stop.ts', () => ({ showing: () => true, list: vi.fn(), hide: vi.fn(), say: vi.fn() }));
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] });
  try {
    const gpu = await import('../src/app/gpu.ts');
    const first = fakeDevice();
    const second = fakeDevice();
    page.navigator.gpu.requestAdapter.mockResolvedValueOnce(adapterOf(second.device));
    vi.mocked(first.device.createRenderPipelineAsync).mockImplementation(() => new Promise(() => {}));
    const gens: number[] = [];
    const session = gpu.begin(
      adapterOf(first.device),
      [],
      (root, generation) => {
        gens.push(generation.number);
        if (generation.number === 1) {
          void (root as unknown as { device: GPUDevice }).device
            .createRenderPipelineAsync({ label: 'hung-debug' } as GPURenderPipelineDescriptor)
            .catch(() => {});
          return { destroy: vi.fn(), run: vi.fn(() => new Promise(() => {})) };
        }
        generation.ready();
        return { destroy: vi.fn(), run: vi.fn(() => Promise.reject(new Error('destroyed'))) };
      },
      { recovering: vi.fn(), stopped: vi.fn() },
    );
    await vi.waitFor(() => expect(gens).toEqual([1]));
    await vi.advanceTimersByTimeAsync(65_000);
    await vi.waitFor(() => expect(session.state).toMatchObject({ state: 'playable', generation: 2 }));
    await session.stop();
  } finally {
    vi.useRealTimers();
    vi.doUnmock('../src/app/stop.ts');
  }
});

it('recovers once into lean mode on playable OOM and stops fatally on a second OOM in lean mode', async () => {
  const page = spies();
  const gpu = await import('../src/app/gpu.ts');
  const first = fakeDevice();
  const second = fakeDevice();
  page.navigator.gpu.requestAdapter.mockResolvedValueOnce(adapterOf(second.device));
  const seen: { number: number; lean: boolean }[] = [];
  const fails: ((error: unknown) => void)[] = [];
  const cover = { recovering: vi.fn(), stopped: vi.fn() };
  const session = gpu.begin(
    adapterOf(first.device),
    [],
    (_root, generation) => {
      seen.push({ number: generation.number, lean: generation.lean });
      fails.push(generation.fail);
      generation.ready();
      return { destroy: vi.fn(), run: vi.fn(() => Promise.reject(new Error('destroyed'))) };
    },
    cover,
  );

  await vi.waitFor(() => expect(session.state).toMatchObject({ state: 'playable', generation: 1 }));
  expect(seen[0]).toEqual({ number: 1, lean: false });

  // Playable OOM on generation 1 recovers once into lean mode
  fails[0]!(new Error('Out of memory during gameplay'));
  await vi.waitFor(() => expect(session.state).toMatchObject({ state: 'playable', generation: 2 }));
  expect(seen[1]).toEqual({ number: 2, lean: true });
  expect(cover.recovering).toHaveBeenCalledExactlyOnceWith(true);

  // Second OOM while already lean stops fatally without retrying
  fails[1]!(new Error('Out of memory in lean gameplay'));
  await vi.waitFor(() => expect(cover.stopped).toHaveBeenCalledTimes(1));
  expect(session.state).toMatchObject({ state: 'stopped', why: 'error', phase: 'playable' });
  expect(page.navigator.gpu.requestAdapter).toHaveBeenCalledTimes(1);
});

it('attaches rejection handlers to diagnostic onSubmittedWorkDone fences across 30 submits', async () => {
  spies();
  const gpu = await import('../src/app/gpu.ts');
  const { device } = fakeDevice();
  device.queue.onSubmittedWorkDone = vi.fn(() => Promise.reject(new Error('queue lost')));
  const unhandled: unknown[] = [];
  const onUnhandled = (reason: unknown) => unhandled.push(reason);
  process.on('unhandledRejection', onUnhandled);
  try {
    let watchedDevice!: GPUDevice;
    const session = gpu.begin(
      adapterOf(device),
      [],
      (root, generation) => {
        watchedDevice = (root as unknown as { device: GPUDevice }).device;
        generation.ready();
        return { destroy: vi.fn(), run: vi.fn(() => Promise.reject(new Error('destroyed'))) };
      },
      { recovering: vi.fn(), stopped: vi.fn() },
    );
    await vi.waitFor(() => expect(session.state.state).toBe('playable'));
    for (let n = 0; n < 30; n++) watchedDevice.queue.submit([]);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(device.queue.onSubmittedWorkDone).toHaveBeenCalledTimes(1);
    expect(unhandled).toEqual([]);
    await session.stop();
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
});

it('allocates substantially fewer GPU bytes in lean mode, including roughly half the face-list buffer', async () => {
  const { frames } = await import('@typegpu/kit');
  const { offscreenSurface, recordingRoot } = await import('@typegpu/kit/testing');
  const { createScene } = await import('../src/app/scene.ts');
  const measureScene = async (lean: boolean) => {
    const { root } = recordingRoot();
    const device = root.device as GPUDevice;
    const origCreateBuffer = device.createBuffer.bind(device);
    let totalBufferBytes = 0;
    Object.assign(device, {
      createBuffer(descriptor: GPUBufferDescriptor) {
        totalBufferBytes += descriptor.size;
        return origCreateBuffer(descriptor);
      },
    });
    const surface = offscreenSurface(root, { width: 128, height: 72, format: 'bgra8unorm' });
    const scene = await createScene(root, surface, { lean });
    const loop = frames.create(root, (frame) => scene.frame(frame));
    loop.run(1 / 60);
    const faceListBytes = root.unwrap(scene.faces.list).size;
    const poolPages = scene.faces.capacity.pool.pages;
    loop.destroy();
    scene.destroy();
    surface.destroy();
    root.destroy();
    return { totalBufferBytes, faceListBytes, poolPages };
  };

  const normal = await measureScene(false);
  const lean = await measureScene(true);
  expect(lean.poolPages).toBe(Math.floor(normal.poolPages / 2));
  expect(lean.faceListBytes).toBeLessThan(normal.faceListBytes * 0.55);
  expect(lean.totalBufferBytes).toBeLessThan(normal.totalBufferBytes * 0.8);
});
