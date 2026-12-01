import { afterEach, expect, it, vi } from 'vitest';
import * as touchOf from '../src/touch.ts';

/** Just enough of an element for the thumbs' controls: events, pointer capture, a class list, children and a style. */
class Element extends EventTarget {
  hidden = false;
  className = '';
  innerHTML = '';
  style: Record<string, string> = {};
  parent: Element | undefined;
  readonly kids: Element[] = [];
  readonly classes = new Set<string>();
  readonly classList = { add: (name: string) => this.classes.add(name), remove: (name: string) => this.classes.delete(name), toggle: () => {} };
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

it('stops a held dig repeating and takes the wheel away once destroyed', () => {
  vi.useFakeTimers();
  vi.stubGlobal('document', { createElement: () => new Element() });
  const buttons = Object.fromEntries(['jump', 'down', 'dig', 'place', 'wheel'].map((b) => [b, new Element({}, { b })]));
  const wheel = new Element({ b: new Element() });
  const layer = new Element({ '#stick': new Element({ i: new Element() }), '#safe': new Element(), '#wheel': wheel, ...buttons });
  const use = vi.fn(() => true);
  const thumbs = touchOf.create(layer as never, { move() {}, turn() {}, hold() {}, use, lift() {}, run() {} });

  buttons.dig!.dispatchEvent(pointer('pointerdown', 7));
  expect(buttons.dig!.classes.has('held')).toBe(true);
  expect(wheel.kids.length).toBeGreaterThan(0);
  thumbs.destroy();
  vi.advanceTimersByTime(2000);

  expect(use).toHaveBeenCalledTimes(1);
  expect(buttons.dig!.classes.has('held')).toBe(false);
  expect(buttons.dig!.captured.size).toBe(0);
  // Thumbs made again for a rebuilt world draw their own wheel, not a second beside this one
  expect(wheel.kids).toHaveLength(0);
});
