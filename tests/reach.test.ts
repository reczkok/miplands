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

/** The reach module as a page at `search` loads it, with `saved` settings and a fresh tab session. */
async function page(search: string, saved: Record<string, unknown>) {
  vi.resetModules();
  const reload = vi.fn();
  const local = storage({ 'loam.options': JSON.stringify(saved) });
  Object.assign(globalThis, { location: { search, reload }, localStorage: local, sessionStorage: storage() });
  const reach = await import('../src/reach.ts');
  return { reach, reload, saved: () => JSON.parse(local.getItem('loam.options')!) as Record<string, unknown> };
}

it('resets the saved graphics once a tab session after a load that stopped', async () => {
  const { reach, reload, saved } = await page('', { quality: 'max', view: 2, water: 4, look: 1.5 });
  expect(reach.VIEW).toBe(2);
  expect(reach.graphicsWereReset()).toBe(false);

  expect(reach.resetGraphics()).toBe(true);
  expect(reload).toHaveBeenCalledTimes(1);
  expect(saved()).toEqual({ look: 1.5 });
  expect(reach.graphicsWereReset()).toBe(true);

  // The load after it stops too: no second reload, and the page says they were reset
  expect(reach.resetGraphics()).toBe(false);
  expect(reload).toHaveBeenCalledTimes(1);

  // A world that loads lets a later load that stops reset them again
  reach.keepGraphics();
  expect(reach.graphicsWereReset()).toBe(false);
});

it('leaves the settings alone where the address sets one, or none is saved', async () => {
  const asked = await page('?view=2', { quality: 'max', view: 2 });
  expect(asked.reach.resetGraphics()).toBe(false);
  expect(asked.saved()).toEqual({ quality: 'max', view: 2 });

  const plain = await page('', { look: 1.5 });
  expect(plain.reach.resetGraphics()).toBe(false);
  expect(plain.reload).not.toHaveBeenCalled();
});
