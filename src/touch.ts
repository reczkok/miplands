import type { Verb } from './hints.ts';
import { paint } from './icons.ts';
import { shapesLand, type Stroke, toolOf } from './tools.ts';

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
  /** Does what a key does when pressed, with Shift held if `shift`. */
  run(code: string, shift?: boolean): void;
}

/** The tool in hand, which the buttons and More's brush slots follow. */
export interface Hand {
  /** The brush while brushes are on, else undefined for blocks. */
  brush: string | undefined;
  /** Whether a land stroke can be undone, or redone. */
  undo: boolean;
  redo: boolean;
  /** The brush's radius in cells and its strength from 0 to 1, and its widest radius. */
  radius: number;
  strength: number;
  widest?: number;
  /** What the first stroke does now, where it changes as the tool goes on, as Level's Sample becomes Level. */
  first?: Stroke;
}

/** What the body is doing, which the buttons follow. */
export type Moment = 'foot' | 'fall' | 'wings' | 'flight';

/** A slot of More's wheel as the moment and the tool in hand show it: its picture, its word under it, its words while picked, and whether it does anything now. */
interface Shown {
  icon: string;
  word: string;
  words: string;
  can: boolean;
  /** The key it presses in place of its own, as a brush in hand makes it size or strengthen the brush. */
  code?: string;
  shift?: boolean;
}

/** A brush slot: sizing or strengthening the brush in hand, which fill has neither of. */
const sizing = (brush: string, can: boolean, shown: Omit<Shown, 'can'>): Shown => (brush === 'fill' ? { ...shown, words: 'fill has no size or strength', can: false } : { ...shown, can });

/** The rarer verbs, in two rows from the top left, each shown as the moment and the tool in hand say. */
const WEDGES: readonly { code: string; shift?: boolean; verb: Verb; show: (hand: Hand, flying: boolean) => Shown }[] = [
  { code: 'KeyG', verb: 'charge', show: () => ({ icon: 'charge', word: 'Throw', words: 'throw a charge', can: true }) },
  { code: 'KeyB', verb: 'set', show: () => ({ icon: 'set', word: 'Set', words: 'set a charge', can: true }) },
  { code: 'KeyM', verb: 'big', show: () => ({ icon: 'big', word: 'Big', words: 'big charge', can: true }) },
  {
    code: 'KeyQ',
    verb: 'heap',
    show: ({ brush, strength }) =>
      brush === 'level' || brush === 'grade'
        ? { icon: 'gauge', word: 'Strength', words: `${brush} has no strength`, can: false }
        : brush
        ? sizing(brush, true, { icon: 'gauge', word: 'Strength', words: `strength ${Math.round(strength * 100)}%, ${strength > 0.1 ? 'weaker' : 'back to full'}`, code: 'Comma', shift: true })
        : { icon: 'heap', word: 'Heap', words: 'heap', can: true },
  },
  {
    code: 'Tab',
    verb: 'brushes',
    show: ({ brush }) => (brush ? { icon: 'place', word: 'Blocks', words: 'back to blocks', can: true } : { icon: 'brush', word: 'Brush', words: 'brushes', can: true }),
  },
  {
    code: 'KeyR',
    verb: 'water',
    show: ({ brush, radius }) =>
      brush ? sizing(brush, radius > 1, { icon: 'dig', word: 'Smaller', words: `size ${Math.round(radius)}, smaller`, code: 'Comma' }) : { icon: 'water', word: 'Water', words: 'pour and drain water', can: true },
  },
  {
    code: 'KeyX',
    verb: 'brushes',
    show: ({ brush, radius, widest = 48 }) =>
      brush ? sizing(brush, radius < widest, { icon: 'place', word: 'Bigger', words: `size ${Math.round(radius)}, bigger`, code: 'Period' }) : { icon: 'brush', word: 'Next', words: 'brushes are off', can: false },
  },
  {
    code: 'KeyZ',
    verb: 'brushes',
    show: ({ brush, undo }) => ({ icon: 'undo', word: 'Undo', words: undo ? 'undo a land stroke' : 'no land stroke to undo', can: shapesLand(brush) && undo }),
  },
  {
    code: 'KeyZ',
    shift: true,
    verb: 'brushes',
    show: ({ brush, redo }) => ({ icon: 'redo', word: 'Redo', words: redo ? 'redo a land stroke' : 'no land stroke to redo', can: shapesLand(brush) && redo }),
  },
  { code: 'KeyT', verb: 'hour', show: () => ({ icon: 'sun', word: 'Skip', words: 'skip to the next time of day', can: true }) },
  { code: 'KeyF', verb: 'fly', show: (_, flying) => (flying ? { icon: 'fly', word: 'Land', words: 'stop flying', can: true } : { icon: 'fly', word: 'Fly', words: 'fly', can: true }) },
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

/** The icon and the word Jump shows in each moment. */
const JUMP: Record<Moment, Stroke> = { foot: { word: 'Jump', icon: 'jump' }, fall: { word: 'Wings', icon: 'wings' }, wings: { word: 'Fold', icon: 'fold' }, flight: { word: 'Up', icon: 'fly' } };
/** The buttons lit as the verb that just became possible, by the moment. */
const MOMENTS: Record<string, readonly Moment[]> = { jump: ['fall'], dig: ['wings'] };

/**
 * Creates the thumbs' controls over `layer`: a stick that appears under the left thumb, clear of
 * `above`, the HUD's chips on the screen's edge; a drag anywhere else to look; buttons by the right
 * thumb that change with the moment and say what the tool in hand does; and a wheel of the rarer
 * verbs beside More, held and slid to a slot to pick one, or tapped open. In flight Up and Down
 * stand as their own pair beside the tool's two strokes, the layer's `.flying` class placing them.
 * `setStickSide` swaps the thumbs for the left-handed, the layer's `.lefty` class mirroring the
 * buttons. `cancel` lets go of every stick, look, button and wheel at once, as a turn of the phone
 * asks.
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
  let hand: Hand = { brush: undefined, undo: false, redo: false, radius: 0, strength: 0 };
  /** What the buttons and the slots show, as last drawn. */
  let drawn = '';
  /** Each slot as last drawn, which picking reads. */
  let shown: Shown[] = [];

  const wedges = WEDGES.map(() => {
    const element = document.createElement('div');
    element.className = 'wedge';
    element.innerHTML = '<i></i><span></span>';
    wheel.append(element);
    return element;
  });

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
  /** Lets go of the buttons held, each as its own let-go would. */
  const letGo: (() => void)[] = [];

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
    const end = () => {
      if (pointer === undefined) return;
      if (button.hasPointerCapture(pointer)) button.releasePointerCapture(pointer);
      pointer = undefined;
      button.classList.remove('held');
      release?.();
      release = undefined;
    };
    const ended = (event: PointerEvent) => event.pointerId === pointer && end();
    button.addEventListener('pointerup', ended, listen);
    button.addEventListener('pointercancel', ended, listen);
    letGo.push(end);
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
  hold('down', () => key('ShiftLeft'));
  hold('dig', () => (moment === 'wings' ? key('ShiftLeft') : repeated(false)));
  hold('place', () => repeated(true));

  // The wheel: held and slid to a wedge, let go to do it; let go at once, it stays for a tap
  let picking = false;
  let opened = 0;
  let hot = -1;
  /** Where each slot stands, on the screen. */
  const spots = WEDGES.map(() => [0, 0] as [number, number]);
  const pickAt = (x: number, y: number, done: boolean) => {
    const reach = wedges[0]!.offsetWidth / 2 + SLACK;
    const over = spots.findIndex(([sx, sy]) => Math.abs(x - sx) < reach && Math.abs(y - sy) < reach);
    // A slot that does nothing now names why, and is not picked
    hot = shown[over]?.can ? over : -1;
    wedges.forEach((wedge, n) => wedge.classList.toggle('hot', n === hot));
    named.textContent = over >= 0 ? shown[over]!.words : '';
    if (!done) return;
    const slot = shown[hot];
    if (slot) controls.run(slot.code ?? WEDGES[hot]!.code, slot.code ? slot.shift : WEDGES[hot]!.shift);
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
    const columns = Math.ceil(WEDGES.length / 2);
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

  /** Lets go of the stick, the look, every button held and the wheel, as if each finger had lifted. */
  const cancel = () => {
    for (const end of letGo) end();
    for (const id of [stickId, lookId]) if (id !== undefined && layer.hasPointerCapture(id)) layer.releasePointerCapture(id);
    if (stickId !== undefined) controls.move(0, 0);
    stickId = undefined;
    lookId = undefined;
    stick.hidden = true;
    close();
  };

  return {
    /** Puts the stick under the left thumb and the buttons under the right, or the other way round. */
    setStickSide(to: 'left' | 'right') {
      side = to;
      layer.classList.toggle('lefty', to === 'right');
    },
    /**
     * Turns the buttons to the moment and to what the tool in hand does: Dig and Place name its two
     * strokes, Dig dives on wings, and in flight Up and Down stand beside them; More's slots show
     * what each does now, and light those not tried yet.
     */
    update(now: Moment, held: Hand, untried: readonly Verb[]) {
      moment = now;
      hand = held;
      const flying = now === 'flight';
      const tool = toolOf(hand.brush);
      const looks: Record<string, Stroke | undefined> = {
        jump: JUMP[now],
        down: flying ? { word: 'Down', icon: 'dive' } : undefined,
        dig: now === 'wings' ? { word: 'Dive', icon: 'dive' } : (hand.first ?? tool.first),
        place: tool.second,
      };
      const slots = WEDGES.map((wedge) => wedge.show(hand, flying));
      const key = JSON.stringify([looks, slots, untried]);
      if (key === drawn) return;
      drawn = key;
      shown = slots;
      layer.classList.toggle('flying', flying);
      for (const [name, look] of Object.entries(looks)) {
        const button = buttons.get(name)!;
        button.hidden = look === undefined;
        if (!look) continue;
        button.innerHTML = `<i data-i="${look.icon}"></i><span>${look.word}</span>`;
        button.classList.toggle('moment', MOMENTS[name]?.includes(now) ?? false);
      }
      slots.forEach((slot, n) => {
        const wedge = wedges[n]!;
        wedge.innerHTML = `<i data-i="${slot.icon}"></i><span>${slot.word}</span>`;
        wedge.classList.toggle('off', !slot.can);
        wedge.classList.toggle('untried', slot.can && untried.includes(WEDGES[n]!.verb));
      });
      paint(layer);
    },
    cancel,
    /** Lets go of everything held, a button's repeat among them, stops listening and takes the wheel's slots away, which thumbs made again make anew. */
    destroy() {
      cancel();
      abort.abort();
      controls.move(0, 0);
      for (const wedge of wedges) wedge.remove();
    },
  };
}
