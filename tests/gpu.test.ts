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
  await import('../src/gpu.ts');
  const touched = [page.localStorage, page.sessionStorage].flatMap((storage) => Object.values(storage)).filter((spy) => spy.mock.calls.length);
  expect({ touched, listened: page.document.addEventListener.mock.calls.length + page.addEventListener.mock.calls.length, made: page.document.createElement.mock.calls.length }).toEqual({ touched: [], listened: 0, made: 0 });
});

it('builds the world again on a new device after each loss, twice a page, then stops on the screen', async () => {
  const page = spies();
  const gpu = await import('../src/gpu.ts');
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
