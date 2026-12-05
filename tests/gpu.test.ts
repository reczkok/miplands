import { afterEach, beforeEach, expect, it, vi } from 'vitest';

vi.mock('typegpu', async (actual) => {
  const typegpu = await actual<typeof import('typegpu')>();
  return { ...typegpu, tgpu: { ...typegpu.tgpu, initFromDevice: ({ device }: { device: GPUDevice }) => ({ device, destroy: vi.fn() }) } };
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
  return { device: device as unknown as GPUDevice & { destroy: typeof device.destroy }, lose: () => lose({ reason: 'unknown', message: 'gone' }) };
}

/** An adapter that hands out `device`. */
const adapterOf = (device: GPUDevice) =>
  ({ features: new Set(), limits: { maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 28, maxStorageBuffersPerShaderStage: 8 }, requestDevice: async () => device }) as unknown as GPUAdapter;

/** Spies on every way the page could keep or hear something: storage, listeners, timers that repeat and the DOM. */
function spies() {
  const storage = () => ({ getItem: vi.fn(() => '1'), setItem: vi.fn(), removeItem: vi.fn() });
  const body = { append: vi.fn() };
  const element = () => ({ style: {}, append: vi.fn(), replaceChildren: vi.fn(), addEventListener: vi.fn(), remove: vi.fn(), isConnected: false });
  const document = { hidden: false, body, addEventListener: vi.fn(), removeEventListener: vi.fn(), createElement: vi.fn(element), querySelector: vi.fn(() => null) };
  const page = { localStorage: storage(), sessionStorage: storage(), document, addEventListener: vi.fn(), setInterval: vi.fn(), navigator: { userAgent: 'test', gpu: { requestAdapter: vi.fn() } } };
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
  vi.unstubAllGlobals();
});

it('reads, writes and listens to nothing as it is imported', async () => {
  const page = spies();
  await import('../src/app/gpu.ts');
  const touched = [page.localStorage, page.sessionStorage].flatMap((storage) => Object.values(storage)).filter((spy) => spy.mock.calls.length);
  expect({ touched, listened: page.document.addEventListener.mock.calls.length + page.addEventListener.mock.calls.length, made: page.document.createElement.mock.calls.length }).toEqual({ touched: [], listened: 0, made: 0 });
});

it('builds the world again on a new device after each loss, twice a page, then stops on the screen', async () => {
  const page = spies();
  const gpu = await import('../src/app/gpu.ts');
  const devices = [fakeDevice(), fakeDevice(), fakeDevice()];
  page.navigator.gpu.requestAdapter.mockImplementation(async () => adapterOf(devices[page.navigator.gpu.requestAdapter.mock.calls.length]!.device));
  const hosted = devices.map(() => ({ destroy: vi.fn(), run: vi.fn(() => Promise.reject(new Error('destroyed'))) }));
  const built: number[] = [];
  const cover = { recovering: vi.fn(), stopped: vi.fn() };
  const session = gpu.begin(adapterOf(devices[0]!.device), [], (_root, generation) => {
    built.push(generation.number);
    generation.ready();
    return hosted[generation.number - 1]!;
  }, cover);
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
    page.navigator.gpu.requestAdapter.mockImplementation(async () => adapterOf(devices[page.navigator.gpu.requestAdapter.mock.calls.length]!.device));
    const session = gpu.begin(adapterOf(devices[0]!.device), [], (_root, generation) => {
      generation.ready();
      return { destroy: vi.fn(), run: vi.fn(() => Promise.reject(new Error('destroyed'))) };
    }, { recovering: vi.fn(), stopped: vi.fn() });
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
  gpu.begin(adapterOf(device), [], (root) => {
    for (let n = 0; n < 6; n++) asked.push((root as unknown as { device: GPUDevice }).device.createRenderPipelineAsync({ label: `${n}` } as GPURenderPipelineDescriptor));
    return { destroy: vi.fn(), run: vi.fn(() => new Promise(() => {})) };
  }, { recovering: vi.fn(), stopped: vi.fn() });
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
      vi.mocked(device.createRenderPipelineAsync).mockImplementation(() => new Promise((resolve) => made.push(() => resolve({} as GPURenderPipeline))));
      gpu.begin(adapterOf(device), [], (root) => {
        for (let n = 0; n < 40; n++) void (root as unknown as { device: GPUDevice }).device.createRenderPipelineAsync({ label: `${n}` } as GPURenderPipelineDescriptor);
        return { destroy: vi.fn(), run: vi.fn(() => new Promise(() => {})) };
      }, { recovering: vi.fn(), stopped: vi.fn() });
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
