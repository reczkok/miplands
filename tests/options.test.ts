import { afterEach, expect, it, vi } from 'vitest';

class FakeElement extends EventTarget {
  className = '';
  innerHTML = '';
  textContent = '';
  type = '';
  disabled = false;
  tabIndex = 0;
  width = 16;
  height = 16;
  offsetParent: unknown = {};
  readonly dataset: Record<string, string> = {};
  readonly attrs = new Map<string, string>();
  readonly classes = new Set<string>();
  readonly style = { setProperty: vi.fn() };
  readonly children: FakeElement[] = [];
  readonly classList = {
    add: (name: string) => this.classes.add(name),
    remove: (name: string) => this.classes.delete(name),
    contains: (name: string) => this.classes.has(name),
  };
  setAttribute(name: string, value: string) {
    this.attrs.set(name, value);
  }
  getAttribute(name: string) {
    return this.attrs.get(name) ?? null;
  }
  append(...nodes: FakeElement[]) {
    this.children.push(...nodes);
  }
  replaceChildren(...nodes: FakeElement[]) {
    this.children.length = 0;
    this.children.push(...nodes);
  }
  focus() {}
  getContext() {
    const data = new Uint8ClampedArray(this.width * this.height * 4);
    return {
      clearRect() {},
      createImageData: (w: number, h: number) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
      getImageData: () => ({ width: this.width, height: this.height, data }),
      putImageData() {},
      drawImage() {},
    };
  }
  private findAll(pred: (el: FakeElement) => boolean, out: FakeElement[] = []): FakeElement[] {
    for (const child of this.children) {
      if (pred(child)) out.push(child);
      child.findAll(pred, out);
    }
    return out;
  }
  querySelector(selector: string): FakeElement | null {
    if (selector.startsWith('.')) {
      const cls = selector.slice(1);
      if (this.className === 'foot' && cls === 'tell') {
        let el = this.children.find((c) => c.className === 'tell');
        if (!el) {
          el = new FakeElement();
          el.className = 'tell';
          this.children.push(el);
        }
        return el;
      }
      if (this.className === 'foot' && cls === 'fps') {
        let el = this.children.find((c) => c.className === 'fps');
        if (!el) {
          el = new FakeElement();
          el.className = 'fps';
          this.children.push(el);
        }
        return el;
      }
      return this.findAll((el) => el.className.split(' ').includes(cls))[0] ?? null;
    }
    const aria = selector.match(/^\[aria-label="(.+)"\]$/);
    if (aria) return this.findAll((el) => el.getAttribute('aria-label') === aria[1])[0] ?? null;
    return null;
  }
  querySelectorAll() {
    return [];
  }
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

async function mountViewOption(loadedView: 1 | 1.5 | 2, maxView: 1 | 1.5 | 2) {
  vi.resetModules();
  vi.stubGlobal('location', { hostname: 'example.com', search: '', href: 'https://example.com/' });
  vi.stubGlobal('localStorage', { getItem: () => null, setItem: vi.fn(), removeItem: vi.fn() });
  vi.stubGlobal('document', { createElement: () => new FakeElement() });
  vi.doMock('../src/app/cubes.ts', () => ({
    draw: vi.fn(),
    lightOf: () => ({ top: [1, 1, 1], left: [1, 1, 1], right: [1, 1, 1] }),
    TALL: 16,
    WIDE: 16,
  }));
  vi.doMock('../src/app/icons.ts', () => ({ paint: vi.fn() }));

  const optionsOf = await import('../src/app/options.ts');
  const page = new FakeElement();
  const values = optionsOf.load({});
  values.view = loadedView;
  const strip = { width: 16, height: 16, data: new Uint8ClampedArray(16 * 16 * 4) } as ImageData;
  optionsOf.create(
    page as unknown as HTMLElement,
    strip,
    values,
    new Set(),
    {},
    { view: loadedView, water: 1 },
    () => {},
    () => {},
    { view: maxView, water: 4 },
  );

  // Locate the View distance line and click Far (index 1)
  const viewGroup = page.querySelector('[aria-label="View distance"]')!;
  const viewLine = page.children.flatMap((rows) => rows.children).find((line) => line.children.includes(viewGroup))!;
  const farSlot = viewGroup.children[1]!;
  viewLine.dispatchEvent(new Event('pointerenter'));
  farSlot.dispatchEvent(new Event('click'));
  const tell = page.querySelector('.tell')!.innerHTML;
  vi.doUnmock('../src/app/cubes.ts');
  vi.doUnmock('../src/app/icons.ts');
  return tell;
}

it('reports GPU capability limits in reach.decide via VIEW_MAX and WATER_MAX', async () => {
  vi.stubGlobal('location', { hostname: 'example.com', search: '', href: 'https://example.com/' });
  vi.stubGlobal('localStorage', { getItem: () => null, setItem: vi.fn(), removeItem: vi.fn() });
  const reach = await import('../src/app/reach.ts');

  reach.decide({ maxStorageBufferBindingSize: 134_217_728, maxBufferSize: 268_435_456, maxStorageBuffersPerShaderStage: 8 });
  expect([reach.VIEW_MAX, reach.WATER_MAX]).toEqual([1, 2]);

  reach.decide({ maxStorageBufferBindingSize: 1 << 30, maxBufferSize: 1 << 30, maxStorageBuffersPerShaderStage: 10 });
  expect([reach.VIEW_MAX, reach.WATER_MAX]).toEqual([2, 4]);
});

it('says "Takes effect on the next load" on a capable card and names the hardware cap on a capped card', async () => {
  const capableTell = await mountViewOption(1, 2);
  expect(capableTell).toContain('Takes effect on the next load');
  expect(capableTell).not.toContain('This graphics card reaches');

  const cappedTell = await mountViewOption(1, 1);
  expect(cappedTell).toContain('This graphics card reaches Near at most, so the game loaded with that');
  expect(cappedTell).not.toContain('Takes effect on the next load');
});

it('gives honest Water messages when capped above loaded and when solver steps update live on a capable card', async () => {
  async function mountWaterOption(loadedWater: 1 | 2 | 4, maxWater: 1 | 2 | 4, pickIdx: 0 | 1 | 2) {
    vi.resetModules();
    vi.stubGlobal('location', { hostname: 'example.com', search: '', href: 'https://example.com/' });
    vi.stubGlobal('localStorage', { getItem: () => null, setItem: vi.fn(), removeItem: vi.fn() });
    vi.stubGlobal('document', { createElement: () => new FakeElement() });
    vi.doMock('../src/app/cubes.ts', () => ({
      draw: vi.fn(),
      lightOf: () => ({ top: [1, 1, 1], left: [1, 1, 1], right: [1, 1, 1] }),
      TALL: 16,
      WIDE: 16,
    }));
    vi.doMock('../src/app/icons.ts', () => ({ paint: vi.fn() }));

    const optionsOf = await import('../src/app/options.ts');
    const page = new FakeElement();
    const values = optionsOf.load({});
    values.water = loadedWater;
    const strip = { width: 16, height: 16, data: new Uint8ClampedArray(16 * 16 * 4) } as ImageData;
    optionsOf.create(
      page as unknown as HTMLElement,
      strip,
      values,
      new Set(),
      {},
      { view: 1, water: loadedWater },
      () => {},
      () => {},
      { view: 2, water: maxWater },
    );

    const waterGroup = page.querySelector('[aria-label="Water"]')!;
    const waterLine = page.children.flatMap((rows) => rows.children).find((line) => line.children.includes(waterGroup))!;
    waterLine.dispatchEvent(new Event('pointerenter'));
    waterGroup.children[pickIdx]!.dispatchEvent(new Event('click'));
    const tell = page.querySelector('.tell')!.innerHTML;
    vi.doUnmock('../src/app/cubes.ts');
    vi.doUnmock('../src/app/icons.ts');
    return tell;
  }

  // loaded=1 (Light), max=2 (Smooth), pick=4 (Smoothest, index 2)
  const cappedAboveLoaded = await mountWaterOption(1, 2, 2);
  expect(cappedAboveLoaded).toContain('Loaded with Light; this graphics card reaches Smooth at most on the next load');
  expect(cappedAboveLoaded).not.toContain('so the game loaded with that');

  // loaded=1 (Light), max=4 (Smoothest), pick=2 (Smooth, index 1)
  const capableWater = await mountWaterOption(1, 4, 1);
  expect(capableWater).toContain('Solver steps updated; far-tile capacity takes effect on the next load');
});
