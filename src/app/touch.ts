import type { Verb } from './hints.ts';
import { paint } from './icons.ts';
import { sentence, shapesLand, type Stroke, toolOf } from '../tools/tools.ts';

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
export type Moment = 'foot' | 'fall' | 'wings' | 'flight' | 'swim';

/** A slot of More's panel as the moment and the tool in hand show it: its picture, its word under it, its words while picked, and whether it does anything now. */
interface Shown {
  icon: string;
  word: string;
  words: string;
  can: boolean;
  /** The key it presses in place of its own, as a brush in hand makes it size or strengthen the brush. */
  code?: string;
  shift?: boolean;
  /** A number between a pair's two halves, which shows and is never picked. */
  value?: boolean;
  /** Lit as on, as Brush while brushes are. */
  lit?: boolean;
}

const brushed = (brush: string | undefined, can: boolean, shown: Omit<Shown, 'can'>, why: string): Shown => (brush ? { ...shown, can } : { ...shown, words: why, can: false });
const stepped = (brush: string | undefined) => !!brush && brush !== 'fill';
const strong = (brush: string | undefined) => !!brush && !['level', 'grade', 'fill'].includes(brush);
/** More's slots, each meaning one thing in every mode: rows of groups, pairs side by side, a number between a pair's halves. */
const PANEL: readonly (readonly (readonly { code: string; shift?: boolean; verb?: Verb; show: (hand: Hand, flying: boolean) => Shown }[])[])[] = [
  [
    [
      { code: 'KeyG', verb: 'charge', show: () => ({ icon: 'charge', word: 'Throw', words: 'throw a bomb', can: true }) },
      { code: 'KeyB', verb: 'set', show: () => ({ icon: 'set', word: 'Plant', words: 'plant a bomb', can: true }) },
      { code: 'KeyM', verb: 'big', show: () => ({ icon: 'big', word: 'Big', words: 'big bomb', can: true }) },
    ],
    [
      { code: 'KeyT', verb: 'hour', show: () => ({ icon: 'sun', word: 'Skip', words: 'skip to the next time of day', can: true }) },
      { code: 'KeyF', verb: 'fly', show: (_, flying) => (flying ? { icon: 'fly', word: 'Land', words: 'stop flying', can: true } : { icon: 'fly', word: 'Fly', words: 'fly', can: true }) },
      { code: 'KeyP', show: () => ({ icon: 'unseen', word: 'Hide', words: 'hide the HUD; two fingers bring it back', can: true }) },
    ],
  ],
  [
    [
      { code: 'Tab', verb: 'brushes', show: ({ brush }) => ({ icon: 'brush', word: 'Brush', words: brush ? 'back to blocks' : 'brushes', can: true, lit: !!brush }) },
      { code: 'KeyR', verb: 'water', show: () => ({ icon: 'water', word: 'Water', words: 'pour and drain water', can: true }) },
      { code: 'KeyX', verb: 'brushes', show: ({ brush }) => brushed(brush, true, { icon: 'brush', word: 'Next', words: 'the next brush' }, 'brushes are off') },
    ],
    [
      { code: 'KeyZ', verb: 'brushes', show: ({ brush, undo }) => ({ icon: 'undo', word: 'Undo', words: undo ? 'undo a land stroke' : 'no land stroke to undo', can: shapesLand(brush) && undo }) },
      { code: 'KeyZ', shift: true, verb: 'brushes', show: ({ brush, redo }) => ({ icon: 'redo', word: 'Redo', words: redo ? 'redo a land stroke' : 'no land stroke to redo', can: shapesLand(brush) && redo }) },
    ],
  ],
  [
    [
      { code: 'Comma', verb: 'brushes', show: ({ brush, radius }) => brushed(brush, stepped(brush) && radius > 1, { icon: 'minus', word: 'Size', words: `size ${Math.round(radius)}, smaller` }, 'brushes are off') },
      { code: '', verb: 'brushes', show: ({ brush, radius }) => ({ icon: '', word: stepped(brush) ? String(Math.round(radius)) : '–', words: '', can: false, value: true }) },
      { code: 'Period', verb: 'brushes', show: ({ brush, radius, widest = 48 }) => brushed(brush, stepped(brush) && radius < widest, { icon: 'plus', word: 'Size', words: `size ${Math.round(radius)}, bigger` }, 'brushes are off') },
    ],
    [
      { code: 'Comma', shift: true, verb: 'brushes', show: ({ brush, strength }) => brushed(brush, strong(brush) && strength > 0.1, { icon: 'minus', word: 'Power', words: `strength ${Math.round(strength * 100)}%, weaker` }, 'brushes are off') },
      { code: '', verb: 'brushes', show: ({ brush, strength }) => ({ icon: '', word: strong(brush) ? `${Math.round(strength * 100)}%` : '–', words: '', can: false, value: true }) },
      { code: 'Period', shift: true, verb: 'brushes', show: ({ brush, strength }) => brushed(brush, strong(brush) && strength < 1, { icon: 'plus', word: 'Power', words: `strength ${Math.round(strength * 100)}%, stronger` }, 'brushes are off') },
    ],
  ],
];
/** Every slot More holds, in the order its cells are made. */
const SLOTS = PANEL.flat(2);

/** Pixels past a slot's edge a thumb still picks it. */
const SLACK = 6;
/** The share of the screen's width the stick may start in, from its side. */
const STICK_SIDE = 0.45;
/** How far the stick's knob travels, in pixels. */
const STICK = 56;
/** Pixels between the open panel and the cluster, and between the panel's halves. */
const GAP = 8;
/** How much a drag turns the view, against a mouse's movement. */
const LOOK = 2.4;
/** A held dig or place repeats after `FIRST` ms, every `EVERY` ms. */
const FIRST = 400;
const EVERY = 220;
/** More let go this soon after opening leaves its panel open for a tap. */
const TAP = 350;
/** Two fingers landing within `PAIR` ms of each other and lifted within `PAIR_TAP` ms of the first, each within `SLOP` pixels of where it landed, are a two-finger tap. */
const PAIR = 90;
const PAIR_TAP = 350;
const SLOP = 14;
/** How long a press shorter than its wait still holds, so the game sees it. */
const HELD = 50;

/** The air's pair over Jump and Dig, Space's and Shift's verbs in each moment that has them. */
const UP: Partial<Record<Moment, Stroke>> = { fall: { word: 'Wings', icon: 'wings' }, wings: { word: 'Fold', icon: 'fold' }, flight: { word: 'Up', icon: 'fly' }, swim: { word: 'Swim', icon: 'fly' } };
const DOWN: Partial<Record<Moment, Stroke>> = { wings: { word: 'Dive', icon: 'dive' }, flight: { word: 'Down', icon: 'dive' } };
/** The buttons lit as the verb that just became possible, by the moment. */
const LIT: Record<string, readonly Moment[]> = { up: ['fall'], down: ['wings'] };

/**
 * Creates the thumbs' controls over `layer`: a stick that appears under the left thumb, clear of
 * `above`, the HUD's chips on the screen's edge; a drag anywhere else to look; by the right thumb
 * Place, Dig and Jump, which never change with the moment and say what the tool in hand does, over
 * Dig and Jump the air's pair while the body has one, and over Place More, whose panel of the
 * rarer verbs is held and slid to a slot to pick one, or tapped open. A two-finger tap anywhere
 * runs P, which hides the HUD for a recording or shows it again; while `setBare` says it is hidden
 * the cells still take their thumbs unseen, each press waiting `PAIR` ms to know it is no half of a
 * two-finger tap. `setStickSide` swaps the thumbs for the left-handed, the layer's `.lefty` class
 * mirroring the buttons. `cancel` lets go of every stick, look, button and the panel at once, as a
 * turn of the phone asks.
 */
export function create(layer: HTMLElement, controls: Controls, above: readonly HTMLElement[] = []) {
  const stick = layer.querySelector<HTMLElement>('#stick')!;
  const knob = stick.querySelector('i')!;
  const panel = layer.querySelector<HTMLElement>('#panel')!;
  /** The screen clear of the island and the home bar. */
  const safe = () => layer.querySelector('#safe')!.getBoundingClientRect();
  let side: 'left' | 'right' = 'left';
  const named = panel.querySelector('b')!;
  const buttons = new Map([...layer.querySelectorAll<HTMLElement>('button[data-b]')].map((button) => [button.dataset.b!, button]));
  const abort = new AbortController();
  const listen = { signal: abort.signal };
  /** What the buttons and the slots show, as last drawn. */
  let drawn = '';
  /** Each slot as last drawn, which picking reads. */
  let shown: Shown[] = [];

  // Two fingers down together and lifted soon where they landed: P by thumb, which neither looks nor presses a button
  let bare = false;
  /** The fingers down, where each landed; when the first landed and how many have since; whether they are still a two-finger tap. */
  const fingers = new Map<number, readonly [number, number]>();
  let landed = 0;
  let count = 0;
  let pair = false;
  /** The look's turn since the first landed, which a two-finger tap takes back, and the pointers that pressed a button, which no tap has. */
  const turned: [number, number] = [0, 0];
  const pressed = new Set<number>();
  const paired = () => pair && count === 2;
  layer.addEventListener(
    'pointerdown',
    (event) => {
      if (!fingers.size) {
        [landed, count, pair] = [event.timeStamp, 0, true];
        turned.fill(0);
        pressed.clear();
      }
      fingers.set(event.pointerId, [event.clientX, event.clientY]);
      if (++count > 2 || event.timeStamp - landed > PAIR) pair = false;
    },
    { ...listen, capture: true },
  );
  layer.addEventListener(
    'pointermove',
    (event) => {
      const at = fingers.get(event.pointerId);
      if (at && Math.hypot(event.clientX - at[0], event.clientY - at[1]) > SLOP) pair = false;
    },
    { ...listen, capture: true },
  );
  const lifted = (event: PointerEvent) => {
    if (!fingers.delete(event.pointerId)) return;
    if (event.type === 'pointercancel') pair = false;
    if (fingers.size || !paired() || pressed.size || event.timeStamp - landed > PAIR_TAP) return;
    controls.turn(-turned[0], -turned[1]);
    controls.run('KeyP');
  };
  layer.addEventListener('pointerup', lifted, { ...listen, capture: true });
  layer.addEventListener('pointercancel', lifted, { ...listen, capture: true });

  const cells = SLOTS.map(() => {
    const element = document.createElement('div');
    element.className = 'slot';
    element.innerHTML = '<i></i><span></span>';
    panel.append(element);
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
        const [dx, dy] = [(event.clientX - last[0]!) * LOOK, (event.clientY - last[1]!) * LOOK];
        controls.turn(dx, dy);
        turned[0] += dx;
        turned[1] += dy;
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

  /**
   * Runs `press` while a button is held, and `release` as it is let go, whatever the moment does
   * meanwhile. While bare the press waits `PAIR` ms, and none comes for half of a two-finger tap.
   */
  const hold = (name: string, press: () => (() => void) | void) => {
    const button = buttons.get(name)!;
    let release: (() => void) | void;
    let pointer: number | undefined;
    let waiting: ReturnType<typeof setTimeout> | undefined;
    const go = (id: number) => {
      waiting = undefined;
      if (paired()) return;
      pressed.add(id);
      release = press();
    };
    button.addEventListener(
      'pointerdown',
      (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (pointer !== undefined) return;
        const id = (pointer = event.pointerId);
        button.setPointerCapture(pointer);
        button.classList.add('held');
        if (bare) waiting = setTimeout(() => go(id), PAIR);
        else go(id);
      },
      listen,
    );
    /** Lets go; a press still waiting comes now, unless `dropped`, and holds a moment. */
    const end = (dropped: boolean) => {
      if (pointer === undefined) return;
      if (button.hasPointerCapture(pointer)) button.releasePointerCapture(pointer);
      if (waiting !== undefined) {
        clearTimeout(waiting);
        waiting = undefined;
        if (!dropped) go(pointer);
        const late = release;
        if (late) setTimeout(late, HELD);
      } else release?.();
      pointer = undefined;
      button.classList.remove('held');
      release = undefined;
    };
    const ended = (event: PointerEvent) => event.pointerId === pointer && end(event.type === 'pointercancel');
    button.addEventListener('pointerup', ended, listen);
    button.addEventListener('pointercancel', ended, listen);
    letGo.push(() => end(true));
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
  hold('dig', () => repeated(false));
  hold('up', () => key('Space'));
  hold('place', () => repeated(true));

  // More's panel: held and slid to a slot, let go to do it; let go at once, it stays for a tap
  let picking = false;
  let opened = 0;
  let hot = -1;
  /** Where each slot stands, on the screen. */
  const spots = SLOTS.map(() => [0, 0] as [number, number]);
  const pickAt = (x: number, y: number, done: boolean) => {
    const reach = cells[0]!.offsetWidth / 2 + SLACK;
    const over = spots.findIndex(([sx, sy]) => Math.abs(x - sx) < reach && Math.abs(y - sy) < reach);
    // A slot that does nothing now names why, and is not picked
    hot = shown[over]?.can ? over : -1;
    cells.forEach((cell, n) => cell.classList.toggle('hot', n === hot));
    named.textContent = over >= 0 ? sentence(shown[over]!.words) : '';
    if (!done) return;
    const slot = shown[hot];
    if (slot) controls.run(slot.code ?? SLOTS[hot]!.code, slot.code ? slot.shift : SLOTS[hot]!.shift);
    close();
  };
  const close = () => {
    picking = false;
    panel.hidden = true;
    hot = -1;
  };
  const more = buttons.get('more')!;
  more.addEventListener(
    'pointerdown',
    (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (picking) return close();
      pressed.add(event.pointerId);
      panel.hidden = false;
      open();
      picking = true;
      opened = performance.now();
      pickAt(event.clientX, event.clientY, false);
      more.setPointerCapture(event.pointerId);
    },
    listen,
  );
  /**
   * PANEL's rows over the cluster on shared edges, in two halves of three columns, a group to a
   * half, its right edge on the cluster's, or its left for the left-handed; the slot under the
   * thumb's words beside it, toward the middle of the screen.
   */
  const open = () => {
    // Slots a wall apart, their corners on whole device pixels, so each shared wall is one wall
    const dpr = devicePixelRatio;
    const whole = (css: number) => Math.round(css * dpr) / dpr;
    const tile = cells[0]!.getBoundingClientRect().width;
    const wall = parseFloat(getComputedStyle(cells[0]!).borderLeftWidth);
    const step = tile - wall;
    const half = 3 * step + wall;
    const cluster = [...buttons.values()].filter((button) => !button.hidden).map((button) => button.getBoundingClientRect());
    const left = side === 'left' ? whole(Math.max(...cluster.map((b) => b.right))) - 2 * half - GAP : whole(Math.min(...cluster.map((b) => b.left)));
    const bottom = whole(Math.min(...cluster.map((b) => b.top)) - GAP);
    let n = 0;
    PANEL.forEach((row, r) => {
      const y = bottom - (PANEL.length - r) * step - wall;
      row.forEach((group, g) =>
        group.forEach((_, k) => {
          const x = left + g * (half + GAP) + k * step;
          spots[n]!.splice(0, 2, x + tile / 2, y + tile / 2);
          cells[n]!.style.left = `${x}px`;
          cells[n]!.style.top = `${y}px`;
          n++;
        }),
      );
    });
    named.style.left = `${side === 'left' ? left - GAP : left + 2 * half + 2 * GAP}px`;
    named.style.top = `${bottom - (PANEL.length * step + wall) / 2}px`;
    named.style.translate = side === 'left' ? '-100% -50%' : '0 -50%';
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

  /** Lets go of the stick, the look, every button held and the panel, as if each finger had lifted. */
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
    /** Whether the HUD is hidden, as P leaves it: the cells unseen and each press waiting to know it is no half of a two-finger tap. */
    setBare(on: boolean) {
      bare = on;
      close();
    },
    /** Puts the stick under the left thumb and the buttons under the right, or the other way round. */
    setStickSide(to: 'left' | 'right') {
      side = to;
      layer.classList.toggle('lefty', to === 'right');
    },
    /**
     * Turns the buttons to the moment and to what the tool in hand does: Dig and Place name its two
     * strokes, and the air's pair shows what Space and Shift do while the body has them; More's
     * slots show what each does now, and light those not tried yet.
     */
    update(now: Moment, hand: Hand, untried: readonly Verb[]) {
      const tool = toolOf(hand.brush);
      const looks: Record<string, Stroke | undefined> = { jump: { word: 'Jump', icon: 'jump' }, up: UP[now], down: DOWN[now], dig: hand.first ?? tool.first, place: tool.second };
      const slots = SLOTS.map((slot) => slot.show(hand, now === 'flight'));
      const key = JSON.stringify([looks, slots, untried]);
      if (key === drawn) return;
      drawn = key;
      shown = slots;
      for (const [name, look] of Object.entries(looks)) {
        const button = buttons.get(name)!;
        button.hidden = look === undefined;
        if (!look) continue;
        button.innerHTML = `<i data-i="${look.icon}"></i><span>${look.short ?? look.word}</span>`;
        button.classList.toggle('moment', LIT[name]?.includes(now) ?? false);
      }
      slots.forEach((slot, n) => {
        const cell = cells[n]!;
        cell.innerHTML = slot.value ? `<span>${slot.word}</span>` : `<i data-i="${slot.icon}"></i><span>${slot.word}</span>`;
        cell.classList.toggle('off', !slot.can && !slot.value);
        cell.classList.toggle('value', !!slot.value);
        cell.classList.toggle('lit', !!slot.lit);
        const { verb } = SLOTS[n]!;
        cell.classList.toggle('untried', slot.can && verb !== undefined && untried.includes(verb));
      });
      paint(layer);
    },
    cancel,
    /** Lets go of everything held, a button's repeat among them, stops listening and takes the panel's slots away, which thumbs made again make anew. */
    destroy() {
      cancel();
      abort.abort();
      controls.move(0, 0);
      for (const cell of cells) cell.remove();
    },
  };
}
