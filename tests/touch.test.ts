import { afterEach, expect, it, vi } from 'vitest';
import * as touchOf from '../src/touch.ts';

/** Just enough of an element for the thumbs' controls: events, pointer capture, a class list and a style. */
class Element extends EventTarget {
  hidden = false;
  style: Record<string, string> = {};
  readonly classes = new Set<string>();
  readonly classList = { add: (name: string) => this.classes.add(name), remove: (name: string) => this.classes.delete(name) };
  readonly captured = new Set<number>();
  constructor(readonly children: Record<string, Element> = {}) {
    super();
  }
  querySelector(selector: string) {
    return this.children[selector];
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
});

it('stops a held dig repeating once destroyed', () => {
  vi.useFakeTimers();
  const layer = new Element({ '#stick': new Element({ i: new Element() }), '#safe': new Element() });
  const caps = { first: new Element(), second: new Element(), jump: new Element(), down: new Element() };
  const use = vi.fn(() => true);
  const thumbs = touchOf.create(layer as never, { move() {}, turn() {}, hold() {}, use, lift() {} }, caps as never);

  caps.first.dispatchEvent(pointer('pointerdown', 7));
  expect(caps.first.classes.has('held')).toBe(true);
  thumbs.destroy();
  vi.advanceTimersByTime(2000);

  expect(use).toHaveBeenCalledTimes(1);
  expect(caps.first.classes.has('held')).toBe(false);
  expect(caps.first.captured.size).toBe(0);
});
