import { afterEach, expect, it, vi } from 'vitest';
import * as touchOf from '../src/app/touch.ts';

/** Just enough of an element for the thumbs' controls: events, pointer capture, a class list, children and a style. */
class Element extends EventTarget {
  hidden = false;
  className = '';
  innerHTML = '';
  style: Record<string, string> = {};
  parent: Element | undefined;
  readonly kids: Element[] = [];
  readonly classes = new Set<string>();
  readonly classList = {
    add: (name: string) => this.classes.add(name),
    remove: (name: string) => this.classes.delete(name),
    toggle: () => {},
  };
  readonly captured = new Set<number>();
  constructor(
    readonly children: Record<string, Element> = {},
    readonly dataset: Record<string, string> = {},
  ) {
    super();
  }
  querySelector(selector: string) {
    return this.children[selector];
  }
  querySelectorAll() {
    return Object.values(this.children).filter((child) => child.dataset.b);
  }
  append(child: Element) {
    child.parent = this;
    this.kids.push(child);
  }
  remove() {
    this.parent?.kids.splice(this.parent.kids.indexOf(this), 1);
    this.parent = undefined;
  }
  setPointerCapture(id: number) {
    this.captured.add(id);
  }
  hasPointerCapture(id: number) {
    return this.captured.has(id);
  }
  releasePointerCapture(id: number) {
    this.captured.delete(id);
  }
  getBoundingClientRect() {
    return { left: 0, top: 0, right: 800, bottom: 400, width: 800, height: 400 };
  }
}
const pointer = (type: string, pointerId: number) => Object.assign(new Event(type), { pointerId });

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it('stops a held dig repeating and takes More’s panel away once destroyed', () => {
  vi.useFakeTimers();
  vi.stubGlobal('document', { createElement: () => new Element() });
  const buttons = Object.fromEntries(['jump', 'down', 'up', 'dig', 'place', 'more'].map((b) => [b, new Element({}, { b })]));
  const panel = new Element({ b: new Element() });
  const layer = new Element({ '#stick': new Element({ i: new Element() }), '#safe': new Element(), '#panel': panel, ...buttons });
  const use = vi.fn(() => true);
  const thumbs = touchOf.create(layer as never, { move() {}, turn() {}, hold() {}, use, lift() {}, run() {} });

  buttons.dig!.dispatchEvent(pointer('pointerdown', 7));
  expect(buttons.dig!.classes.has('held')).toBe(true);
  expect(panel.kids.length).toBeGreaterThan(0);
  thumbs.destroy();
  vi.advanceTimersByTime(2000);

  expect(use).toHaveBeenCalledTimes(1);
  expect(buttons.dig!.classes.has('held')).toBe(false);
  expect(buttons.dig!.captured.size).toBe(0);
  // Thumbs made again for a rebuilt world draw their own panel, not a second beside this one
  expect(panel.kids).toHaveLength(0);
});

it('takes two fingers tapped together for P, and while the HUD is hidden presses no button under them', () => {
  vi.useFakeTimers();
  vi.stubGlobal('document', { createElement: () => new Element() });
  const buttons = Object.fromEntries(['jump', 'down', 'up', 'dig', 'place', 'more'].map((b) => [b, new Element({}, { b })]));
  const layer = new Element({
    '#stick': new Element({ i: new Element() }),
    '#safe': new Element(),
    '#panel': new Element({ b: new Element() }),
    ...buttons,
  });
  const use = vi.fn(() => true);
  const run = vi.fn();
  const thumbs = touchOf.create(layer as never, { move() {}, turn() {}, hold() {}, use, lift() {}, run });
  /** A finger's event at `ms`, reaching the layer first, as the page's capture does, then a button it is over. */
  const finger = (type: string, id: number, ms: number, button?: Element) => {
    for (const target of button ? [layer, button] : [layer]) {
      const event = Object.assign(new Event(type), { pointerId: id, clientX: 600, clientY: 300 });
      target.dispatchEvent(Object.defineProperty(event, 'timeStamp', { value: ms }));
    }
  };

  finger('pointerdown', 1, 0);
  finger('pointerdown', 2, 40);
  finger('pointerup', 1, 160);
  finger('pointerup', 2, 170);
  expect(run).toHaveBeenCalledWith('KeyP');

  // Hidden, one finger on Dig and one beside it: P again, and no dig
  thumbs.setBare(true);
  finger('pointerdown', 3, 1000, buttons.dig);
  finger('pointerdown', 4, 1030);
  vi.advanceTimersByTime(200);
  finger('pointerup', 3, 1180, buttons.dig);
  finger('pointerup', 4, 1190);
  vi.advanceTimersByTime(200);
  expect(run).toHaveBeenCalledTimes(2);
  expect(use).not.toHaveBeenCalled();

  // Hidden, Dig alone still digs, once its wait shows no second finger
  finger('pointerdown', 5, 2000, buttons.dig);
  vi.advanceTimersByTime(200);
  finger('pointerup', 5, 2200, buttons.dig);
  expect(use).toHaveBeenCalledTimes(1);
  expect(run).toHaveBeenCalledTimes(2);
  thumbs.destroy();
});

interface Rect {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
}
const rect = (left: number, top: number, width: number, height: number): Rect => ({
  left,
  top,
  right: left + width,
  bottom: top + height,
  width,
  height,
});
// Within a millionth of a pixel, for thirds of a pixel on 3x screens
const NEAR = 1e-6;
const apart = (a: Rect, b: Rect) =>
  a.right <= b.left + NEAR || b.right <= a.left + NEAR || a.bottom <= b.top + NEAR || b.bottom <= a.top + NEAR;
const within = (a: Rect, b: Rect) =>
  a.left >= b.left - NEAR && a.right <= b.right + NEAR && a.top >= b.top - NEAR && a.bottom <= b.bottom + NEAR;
const inset = (a: Rect, by: number) => rect(a.left + by, a.top + by, a.width - 2 * by, a.height - 2 * by);

/** A landscape phone with the touch CSS's cluster laid out by hand: viewport, side insets, Buttons scale and device pixels. */
function phone(width: number, height: number, notch: number, scale: number, dpr: number) {
  const snap = (css: number) => Math.round(css * dpr) / dpr;
  const [wall, edge] = [2, 16];
  const [big, low, tile] = [snap(80 * scale), snap(64 * scale), snap(66 * scale)];
  const line = 10 * (Math.floor(1.5 * scale * dpr) / dpr);
  const [side, bottom] = [Math.max(notch, edge), height - edge];
  const safe = rect(notch, 0, width - 2 * notch, height);
  const screen = rect(0, 0, width, height);
  const styled = () =>
    Object.assign(
      Object.create({
        setProperty(this: Record<string, string>, key: string, value: string) {
          this[key] = value;
        },
        removeProperty(this: Record<string, string>, key: string) {
          delete this[key];
        },
      }) as Record<string, string>,
      {},
    );
  class Box extends EventTarget {
    hidden = false;
    className = '';
    innerHTML = '';
    textContent = '';
    style = styled();
    readonly kids: Box[] = [];
    readonly classList = { add() {}, remove() {}, toggle() {} };
    readonly children: Record<string, Box> = {};
    readonly dataset: Record<string, string> = {};
    place: (box: Box) => Rect = () => screen;
    querySelector(selector: string) {
      return this.children[selector];
    }
    querySelectorAll() {
      return Object.values(this.children).filter((child) => child.dataset.b);
    }
    append(child: Box) {
      this.kids.push(child);
      child.place = () => {
        const size = parseFloat(this.style['--tile'] ?? '') || tile;
        return rect(parseFloat(child.style.left!), parseFloat(child.style.top!), size, size);
      };
    }
    remove() {}
    setPointerCapture() {}
    hasPointerCapture() {
      return false;
    }
    releasePointerCapture() {}
    getBoundingClientRect() {
      return this.place(this);
    }
    get offsetWidth() {
      return this.place(this).width;
    }
  }
  const named = new Box();
  const panel = new Box();
  panel.children.b = named;
  const stick = new Box();
  stick.children.i = new Box();
  const safeBox = new Box();
  safeBox.place = () => safe;
  const layer = new Box();
  Object.assign(layer.children, { '#stick': stick, '#safe': safeBox, '#panel': panel });
  let lefty = false;
  // Columns from the cluster's outer edge: Jump and Up, then Dig and Down, then Place and More
  const columns: Record<string, [number, boolean]> = {
    jump: [0, false],
    dig: [1, false],
    place: [2, false],
    up: [0, true],
    down: [1, true],
    more: [2, true],
  };
  for (const [name, [column, upper]] of Object.entries(columns)) {
    const button = new Box();
    button.dataset.b = name;
    button.hidden = name === 'up' || name === 'down';
    button.place = () => {
      const from = side + column * (big - wall);
      const x = lefty ? from : width - from - big;
      return upper ? rect(x, bottom - big + wall - low, big, low) : rect(x, bottom - big, big, big);
    };
    layer.children[name] = button;
  }
  vi.stubGlobal('document', { createElement: () => new Box() });
  vi.stubGlobal('devicePixelRatio', dpr);
  vi.stubGlobal('getComputedStyle', () => ({ borderLeftWidth: `${wall}px`, lineHeight: `${line}px` }));
  const thumbs = touchOf.create(layer as never, { move() {}, turn() {}, hold() {}, use: () => true, lift() {}, run() {} });
  return {
    safe,
    tile,
    panel,
    handed(right: boolean) {
      lefty = !right;
      thumbs.setStickSide(right ? 'left' : 'right');
    },
    open() {
      const more = layer.children.more!;
      more.dispatchEvent(Object.assign(new Event('pointerdown'), { pointerId: 1, clientX: 0, clientY: 0 }));
      const slots = panel.kids.map((cell) => cell.getBoundingClientRect());
      const cluster = Object.keys(columns)
        .filter((name) => !layer.children[name]!.hidden)
        .map((name) => layer.children[name]!.getBoundingClientRect());
      // Close again, so the next open starts fresh
      more.dispatchEvent(Object.assign(new Event('pointerdown'), { pointerId: 1, clientX: 0, clientY: 0 }));
      return { slots, cluster, caption: { ...named.style }, line };
    },
    destroy: () => thumbs.destroy(),
  };
}

const PHONES = [
  [640, 360, 0],
  [667, 375, 0],
  [812, 375, 44],
  [844, 390, 47],
  [932, 430, 59],
  // Narrow for its height, so the caption has no room beside the panel and goes above it
  [480, 420, 0],
] as const;

it('lays More’s panel out clear of itself, the cluster, its caption and the safe area on every phone, scale and hand', () => {
  for (const [width, height, notch] of PHONES)
    for (const scale of [0.85, 1, 1.2, 1.25])
      for (const dpr of [2, 3])
        for (const right of [true, false]) {
          const at = `${width}×${height} notch ${notch}, Buttons ${scale}, ${dpr}x, ${right ? 'right' : 'left'} hand`;
          const shown = phone(width, height, notch, scale, dpr);
          shown.handed(right);
          const { slots, cluster, caption, line } = shown.open();
          const wall = 2;
          expect(slots.length, at).toBe(17);
          for (const [n, slot] of slots.entries()) {
            expect(within(slot, shown.safe), `${at}: slot ${n} inside the safe area`).toBe(true);
            for (const button of cluster) expect(apart(slot, button), `${at}: slot ${n} clear of the cluster`).toBe(true);
            // Neighbours share one wall; anything more is an overlap
            for (const [m, other] of slots.entries())
              if (m > n) expect(apart(inset(slot, wall / 2), inset(other, wall / 2)), `${at}: slots ${n} and ${m}`).toBe(true);
          }
          const span = {
            left: Math.min(...slots.map((s) => s.left)),
            right: Math.max(...slots.map((s) => s.right)),
            top: Math.min(...slots.map((s) => s.top)),
            bottom: Math.max(...slots.map((s) => s.bottom)),
          };
          const reach = parseFloat(caption.maxWidth!);
          const [from, to] = caption.right
            ? [width - parseFloat(caption.right) - reach, width - parseFloat(caption.right)]
            : [parseFloat(caption.left!), parseFloat(caption.left!) + reach];
          const top = parseFloat(caption.top!);
          expect(from >= shown.safe.left && to <= shown.safe.right, `${at}: caption inside the safe area`).toBe(true);
          if (caption.translate === '0 -50%') {
            // Beside: the caption's column misses the panel entirely, and it is centred on it
            expect(reach, `${at}: caption column`).toBeGreaterThanOrEqual(120);
            expect(to <= span.left || from >= span.right, `${at}: caption beside the panel`).toBe(true);
            expect(top > span.top && top < span.bottom, `${at}: caption centred on the panel`).toBe(true);
          } else {
            // Above: two lines fit between the safe top and the panel
            expect(caption.translate, at).toBe('0 -100%');
            expect(top <= span.top, `${at}: caption above the panel`).toBe(true);
            expect(top - 2 * line >= shown.safe.top, `${at}: caption below the safe top`).toBe(true);
          }
          // Big enough phones keep the Buttons size
          if (height >= 390 && scale <= 1) expect(slots[0]!.width, `${at}: slots at full size`).toBe(shown.tile);
          shown.destroy();
        }
});
