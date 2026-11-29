import type { Verb } from './hints.ts';
import { paint } from './icons.ts';

/** What the thumbs drive, which the page wires to the same acts as the keys and the mouse. */
export interface Controls {
  /** The stick's push, right and forward, each from -1 to 1. */
  move(right: number, forward: number): void;
  /** Turns the view by a drag, in pixels. */
  turn(dx: number, dy: number): void;
  /** Holds a key down or lets it go, as Space and Shift are held. */
  hold(code: string, down: boolean): void;
  /** Digs, or places with `inverse`; false when a held press should not repeat, as a brush stroke. */
  use(inverse: boolean): boolean;
  /** Ends what a held press started, as a brush stroke. */
  lift(): void;
  /** Does what a key does when pressed. */
  run(code: string): void;
}

/** What the body is doing, which the buttons follow. */
export type Moment = 'foot' | 'fall' | 'wings' | 'flight';

/** The rarer verbs, round the wheel from the top, each with its word under it and its words while picked. */
const WEDGES: readonly { code: string; verb: Verb; icon: string; word: string; words: string }[] = [
  { code: 'KeyG', verb: 'charge', icon: 'charge', word: 'Throw', words: 'throw a charge' },
  { code: 'KeyB', verb: 'set', icon: 'set', word: 'Set', words: 'set a charge' },
  { code: 'KeyM', verb: 'big', icon: 'big', word: 'Big', words: 'big charge' },
  { code: 'KeyQ', verb: 'heap', icon: 'heap', word: 'Heap', words: 'heap' },
  { code: 'Tab', verb: 'brushes', icon: 'brush', word: 'Brush', words: 'brushes' },
  { code: 'KeyR', verb: 'water', icon: 'water', word: 'Water', words: 'water, again fill' },
  { code: 'KeyX', verb: 'brushes', icon: 'brush', word: 'Next', words: 'next brush' },
  { code: 'KeyZ', verb: 'brushes', icon: 'undo', word: 'Undo', words: 'undo a stroke' },
  { code: 'KeyT', verb: 'hour', icon: 'sun', word: 'Hour', words: 'next hour' },
  { code: 'KeyF', verb: 'fly', icon: 'fly', word: 'Fly', words: 'fly' },
];
/** Pixels past a slot's edge a thumb still picks it. */
const SLACK = 6;
/** The share of the screen's width the stick may start in, from its side. */
const STICK_SIDE = 0.45;
/** How far the stick's knob travels, in pixels. */
const STICK = 56;
/** Pixels between the open wheel and More, and the width of the edge the wheel's slots share. */
const GAP = 8;
const EDGE = 2;
/** How much a drag turns the view, against a mouse's movement. */
const LOOK = 2.4;
/** A held dig or place repeats after `FIRST` ms, every `EVERY` ms. */
const FIRST = 400;
const EVERY = 220;
/** A wheel let go this soon after opening stays open for a tap. */
const TAP = 350;

/** The icon and the word each button shows in each moment, and the moments it is the verb that just became possible. */
const ICONS: Record<string, Record<Moment, string>> = {
  jump: { foot: 'jump', fall: 'wings', wings: 'fold', flight: 'fly' },
  dig: { foot: 'dig', fall: 'dig', wings: 'dive', flight: 'dive' },
};
const WORDS: Record<string, Record<Moment, string>> = {
  jump: { foot: 'Jump', fall: 'Wings', wings: 'Fold', flight: 'Up' },
  dig: { foot: 'Dig', fall: 'Dig', wings: 'Dive', flight: 'Down' },
};
const MOMENTS: Record<string, readonly Moment[]> = { jump: ['fall'], dig: ['wings'] };

/**
 * Creates the thumbs' controls over `layer`: a stick that appears under the left thumb, clear of
 * `above`, the HUD's chips on the screen's edge; a drag anywhere else to look; buttons by the right
 * thumb that change with the moment; and a wheel of the rarer verbs beside More, held and slid to a
 * slot to pick one, or tapped open. `setStickSide` swaps the thumbs for the left-handed, the layer's
 * `.lefty` class mirroring the buttons.
 */
export function create(layer: HTMLElement, controls: Controls, above: readonly HTMLElement[] = []) {
  const stick = layer.querySelector<HTMLElement>('#stick')!;
  const knob = stick.querySelector('i')!;
  const wheel = layer.querySelector<HTMLElement>('#wheel')!;
  /** The screen clear of the island and the home bar. */
  const safe = () => layer.querySelector('#safe')!.getBoundingClientRect();
  let side: 'left' | 'right' = 'left';
  const named = wheel.querySelector('b')!;
  const buttons = new Map([...layer.querySelectorAll<HTMLElement>('button[data-b]')].map((button) => [button.dataset.b!, button]));
  const abort = new AbortController();
  const listen = { signal: abort.signal };
  let moment: Moment = 'foot';

  const wedges = WEDGES.map((wedge) => {
    const element = document.createElement('div');
    element.className = 'wedge';
    element.innerHTML = `<i data-i="${wedge.icon}"></i><span>${wedge.word}</span>`;
    wheel.append(element);
    return element;
  });
  paint(wheel);

  // The stick and the look, each followed by its own pointer
  let stickId: number | undefined;
  let lookId: number | undefined;
  const centre = [0, 0];
  const last = [0, 0];
  layer.addEventListener(
    'pointerdown',
    (event) => {
      if (event.target !== layer) return;
      event.preventDefault();
      if (picking) return pickAt(event.clientX, event.clientY, true);
      const clear = safe();
      const left = side === 'left';
      if (stickId === undefined && (left ? event.clientX < clear.left + clear.width * STICK_SIDE : event.clientX > clear.right - clear.width * STICK_SIDE)) {
        stickId = event.pointerId;
        // The ring kept clear of the edges and of the chips over its side, so a thumb by the island still gets the whole stick
        const x = left ? Math.max(clear.left + STICK, event.clientX) : Math.min(clear.right - STICK, event.clientX);
        const roof = Math.max(
          clear.top,
          ...above.map((chip) => chip.getBoundingClientRect()).filter((box) => box.height > 0 && (left ? box.left < x + STICK : box.right > x - STICK)).map((box) => box.bottom),
        );
        const y = Math.min(Math.max(roof + STICK, event.clientY), clear.bottom - STICK);
        centre.splice(0, 2, x, y);
        stick.style.left = `${x}px`;
        stick.style.top = `${y}px`;
        knob.style.translate = '-50% -50%';
        stick.hidden = false;
      } else if (lookId === undefined) {
        lookId = event.pointerId;
        last.splice(0, 2, event.clientX, event.clientY);
      } else return;
      layer.setPointerCapture(event.pointerId);
    },
    listen,
  );
  layer.addEventListener(
    'pointermove',
    (event) => {
      if (event.pointerId === stickId) {
        let [dx, dy] = [event.clientX - centre[0]!, event.clientY - centre[1]!];
        const length = Math.hypot(dx, dy);
        if (length > STICK) [dx, dy] = [(dx / length) * STICK, (dy / length) * STICK];
        knob.style.translate = `calc(-50% + ${dx}px) calc(-50% + ${dy}px)`;
        controls.move(dx / STICK, -dy / STICK);
      } else if (event.pointerId === lookId) {
        controls.turn((event.clientX - last[0]!) * LOOK, (event.clientY - last[1]!) * LOOK);
        last.splice(0, 2, event.clientX, event.clientY);
      }
    },
    listen,
  );
  const up = (event: PointerEvent) => {
    if (event.pointerId === stickId) {
      stickId = undefined;
      stick.hidden = true;
      controls.move(0, 0);
    } else if (event.pointerId === lookId) lookId = undefined;
  };
  layer.addEventListener('pointerup', up, listen);
  layer.addEventListener('pointercancel', up, listen);

  /** Runs `press` while a button is held, and `release` as it is let go, whatever the moment does meanwhile. */
  const hold = (name: string, press: () => (() => void) | void) => {
    const button = buttons.get(name)!;
    let release: (() => void) | void;
    let pointer: number | undefined;
    button.addEventListener(
      'pointerdown',
      (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (pointer !== undefined) return;
        pointer = event.pointerId;
        button.setPointerCapture(pointer);
        button.classList.add('held');
        release = press();
      },
      listen,
    );
    const end = (event: PointerEvent) => {
      if (event.pointerId !== pointer) return;
      pointer = undefined;
      button.classList.remove('held');
      release?.();
      release = undefined;
    };
    button.addEventListener('pointerup', end, listen);
    button.addEventListener('pointercancel', end, listen);
  };
  const key = (code: string) => {
    controls.hold(code, true);
    return () => controls.hold(code, false);
  };
  /** A dig or a place, again and again while held. */
  const repeated = (inverse: boolean) => {
    if (!controls.use(inverse)) return () => controls.lift();
    let timer = setTimeout(function again() {
      controls.use(inverse);
      timer = setTimeout(again, EVERY);
    }, FIRST);
    return () => clearTimeout(timer);
  };
  hold('jump', () => key('Space'));
  hold('dig', () => (moment === 'wings' || moment === 'flight' ? key('ShiftLeft') : repeated(false)));
  hold('place', () => repeated(true));

  // The wheel: held and slid to a wedge, let go to do it; let go at once, it stays for a tap
  let picking = false;
  let opened = 0;
  let hot = -1;
  /** Where each slot stands, on the screen. */
  const spots = WEDGES.map(() => [0, 0] as [number, number]);
  const pickAt = (x: number, y: number, done: boolean) => {
    const reach = wedges[0]!.offsetWidth / 2 + SLACK;
    hot = spots.findIndex(([sx, sy]) => Math.abs(x - sx) < reach && Math.abs(y - sy) < reach);
    wedges.forEach((wedge, n) => wedge.classList.toggle('hot', n === hot));
    named.textContent = hot >= 0 ? WEDGES[hot]!.words : '';
    if (!done) return;
    if (hot >= 0) controls.run(WEDGES[hot]!.code);
    close();
  };
  const close = () => {
    picking = false;
    wheel.hidden = true;
    hot = -1;
  };
  const more = buttons.get('wheel')!;
  more.addEventListener(
    'pointerdown',
    (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (picking) return close();
      wheel.hidden = false;
      open(more.getBoundingClientRect());
      picking = true;
      opened = performance.now();
      pickAt(event.clientX, event.clientY, false);
      more.setPointerCapture(event.pointerId);
    },
    listen,
  );
  /**
   * Two rows of slots on shared edges beside More, level with its foot and clear of the island,
   * More left free to close it, and the picked slot's words over them.
   */
  const open = (box: DOMRect) => {
    const tile = wedges[0]!.offsetWidth;
    const step = tile - EDGE;
    const columns = WEDGES.length / 2;
    const left = side === 'left' ? box.left - GAP - columns * step - EDGE : box.right + GAP;
    const top = Math.max(safe().top, box.bottom - 2 * step - EDGE);
    spots.forEach((spot, n) => {
      spot.splice(0, 2, left + (n % columns) * step + tile / 2, top + Math.floor(n / columns) * step + tile / 2);
      wedges[n]!.style.left = `${spot[0]}px`;
      wedges[n]!.style.top = `${spot[1]}px`;
    });
    named.style.left = `${left + (columns * step + EDGE) / 2}px`;
    named.style.top = `${top - GAP}px`;
  };
  more.addEventListener('pointermove', (event) => picking && more.hasPointerCapture(event.pointerId) && pickAt(event.clientX, event.clientY, false), listen);
  more.addEventListener(
    'pointerup',
    (event) => {
      if (!picking) return;
      if (hot < 0 && performance.now() - opened < TAP) return;
      pickAt(event.clientX, event.clientY, true);
    },
    listen,
  );

  return {
    /** Puts the stick under the left thumb and the buttons under the right, or the other way round. */
    setStickSide(to: 'left' | 'right') {
      side = to;
      layer.classList.toggle('lefty', to === 'right');
    },
    /** Turns the buttons to the moment, and lights the wedges not tried yet. */
    update(now: Moment, untried: readonly Verb[]) {
      if (now !== moment) {
        moment = now;
        for (const [name, icons] of Object.entries(ICONS)) {
          const button = buttons.get(name)!;
          const glyph = button.querySelector<HTMLElement>('i')!;
          if (glyph.dataset.i !== icons[now]) {
            glyph.dataset.i = icons[now];
            paint(button);
          }
          button.querySelector('span')!.textContent = WORDS[name]![now];
          button.classList.toggle('moment', MOMENTS[name]!.includes(now));
        }
      }
      WEDGES.forEach((wedge, n) => wedges[n]!.classList.toggle('untried', untried.includes(wedge.verb)));
    },
    destroy() {
      abort.abort();
      controls.move(0, 0);
    },
  };
}
