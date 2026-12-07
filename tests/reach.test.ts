import { expect, it, vi } from 'vitest';

/** A storage like the page's, holding `items`. */
function storage(items: Record<string, string> = {}) {
  const held = new Map(Object.entries(items));
  return {
    getItem: (key: string) => held.get(key) ?? null,
    setItem: (key: string, value: string) => void held.set(key, value),
    removeItem: (key: string) => void held.delete(key),
  };
}

/** The reach module as a page at `search` loads it, with `saved` settings. */
async function page(search: string, saved: Record<string, unknown>) {
  vi.resetModules();
  const replace = vi.fn();
  const local = storage({ 'miplands.options': JSON.stringify(saved) });
  Object.assign(globalThis, { location: { search, href: `https://miplands.test/${search}`, replace }, localStorage: local });
  const reach = await import('../src/app/reach.ts');
  const setItem = vi.spyOn(local, 'setItem');
  return { reach, replace, setItem, saved: () => JSON.parse(local.getItem('miplands.options')!) as Record<string, unknown> };
}

/** An adapter's limits: WebGPU's defaults, raised by `raised`. */
const limitsOf = (raised: Partial<import('../src/app/reach.ts').Limits> = {}) => ({
  maxStorageBufferBindingSize: 134_217_728,
  maxBufferSize: 268_435_456,
  maxStorageBuffersPerShaderStage: 8,
  ...raised,
});

it('lowers a saved reach to the farthest step the adapter holds, and saves nothing', async () => {
  const { reach, setItem } = await page('', { quality: 'max', view: 2, water: 4 });
  // Room for View 1.5×'s lists but not 2×'s, and the default storage buffers a stage
  expect(reach.decide(limitsOf({ maxStorageBufferBindingSize: 200_000_000, maxBufferSize: 200_000_000 }))).toEqual({
    view: 1.5,
    water: 2,
    lowered: { view: 1.5, water: 2 },
  });
  expect([reach.VIEW, reach.WATER]).toEqual([1.5, 2]);
  expect(setItem).not.toHaveBeenCalled();
});

it('keeps a reach the adapter holds', async () => {
  const { reach } = await page('', { quality: 'max', view: 2, water: 4 });
  expect(
    reach.decide(limitsOf({ maxStorageBufferBindingSize: 1 << 30, maxBufferSize: 1 << 30, maxStorageBuffersPerShaderStage: 10 })),
  ).toEqual({ view: 2, water: 4, lowered: {} });
  // Today's reach fits WebGPU's defaults
  const plain = await page('', {});
  expect(plain.reach.decide(limitsOf())).toEqual({ view: 1, water: plain.reach.WATER_DEFAULT, lowered: {} });
});

it('refuses a step the address asks for that the adapter cannot hold', async () => {
  // Without the developer switch the address's step is no flag at all
  expect((await page('?view=2', {})).reach.decide(limitsOf()).view).toBe(1);
  const view = await page('?dev&view=2', {});
  expect(() => view.reach.decide(limitsOf({ maxStorageBufferBindingSize: 200_000_000, maxBufferSize: 200_000_000 }))).toThrow(
    'This GPU’s limits cannot hold View distance 2×: load without ?view= or with ?view=1.5.',
  );
  const water = await page('?dev&water=4', {});
  expect(() => water.reach.decide(limitsOf())).toThrow('This GPU’s limits cannot hold Water 4×: load without ?water= or with ?water=2.');
});

it('names each step’s needs as the modules sized by it do', async () => {
  for (const view of [1, 1.5, 2] as const) {
    for (const water of [1, 2, 4] as const) {
      const { reach } = await page(`?dev&view=${view}&water=${water}`, {});
      reach.decide();
      const [{ LARGEST_BINDING }, { STORAGE_BUFFERS }] = await Promise.all([
        import('../src/render/faces.ts'),
        import('../src/water/fluid.ts'),
      ]);
      expect([LARGEST_BINDING, STORAGE_BUFFERS], `View ${view}×, Water ${water}×`).toEqual([
        reach.NEEDS.view[view],
        reach.NEEDS.water[water],
      ]);
    }
  }
}, 60_000);

it('loads with the default graphics, forgetting the saved and the address’s, and nothing else', async () => {
  const { reach, replace, saved } = await page('?dev&view=2&water=4&fly', { quality: 'max', view: 2, look: 1.5 });
  expect(reach.graphicsChosen()).toBe(true);
  reach.loadDefaultGraphics();
  expect(saved()).toEqual({ look: 1.5 });
  expect(replace).toHaveBeenCalledExactlyOnceWith(new URL('https://miplands.test/?dev=&fly='));
  // With none chosen, the stop screen offers no such key
  expect((await page('', { look: 1.5 })).reach.graphicsChosen()).toBe(false);
});
