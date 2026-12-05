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
  const layer = new Element({ '#stick': new Element({ i: new Element() }), '#safe': new Element(), '#panel': new Element({ b: new Element() }), ...buttons });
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
