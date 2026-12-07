import type { Verb } from './hints.ts';
import { paint } from './icons.ts';
import { sentence, shapesLand, type Stroke, toolOf } from '../tools/tools.ts';

export interface Controls {
  // Right and forward, normalized to [-1, 1]
  move(right: number, forward: number): void;
  turn(dx: number, dy: number): void;
  hold(code: string, down: boolean): void;
  // Return false when the tool handles its own held stroke
  use(inverse: boolean): boolean;
  lift(): void;
  run(code: string, shift?: boolean): void;
}

export interface Hand {
  brush: string | undefined;
  undo: boolean;
  redo: boolean;
  radius: number;
  strength: number;
  widest?: number;
  first?: Stroke;
}

export type Moment = 'foot' | 'fall' | 'wings' | 'flight' | 'swim';

interface Shown {
  icon: string;
  word: string;
  words: string;
  can: boolean;
  code?: string;
  shift?: boolean;
  // The value between paired buttons is display-only
  value?: boolean;
  lit?: boolean;
}

const brushed = (brush: string | undefined, can: boolean, shown: Omit<Shown, 'can'>, why: string): Shown =>
  brush ? { ...shown, can } : { ...shown, words: why, can: false };
const stepped = (brush: string | undefined) => !!brush && brush !== 'fill';
const strong = (brush: string | undefined) => !!brush && !['level', 'grade', 'fill'].includes(brush);

const PANEL: readonly (readonly (readonly {
  code: string;
  shift?: boolean;
  verb?: Verb;
  show: (hand: Hand, flying: boolean) => Shown;
}[])[])[] = [
  [
    [
      { code: 'KeyG', verb: 'charge', show: () => ({ icon: 'charge', word: 'Throw', words: 'throw a bomb', can: true }) },
      { code: 'KeyB', verb: 'set', show: () => ({ icon: 'set', word: 'Plant', words: 'plant a bomb', can: true }) },
      { code: 'KeyM', verb: 'big', show: () => ({ icon: 'big', word: 'Big', words: 'big bomb', can: true }) },
    ],
    [
      { code: 'KeyT', verb: 'hour', show: () => ({ icon: 'sun', word: 'Skip', words: 'skip to the next time of day', can: true }) },
      {
        code: 'KeyF',
        verb: 'fly',
        show: (_, flying) =>
          flying ? { icon: 'fly', word: 'Land', words: 'stop flying', can: true } : { icon: 'fly', word: 'Fly', words: 'fly', can: true },
      },
      { code: 'KeyP', show: () => ({ icon: 'unseen', word: 'Hide', words: 'hide the HUD; two fingers bring it back', can: true }) },
    ],
  ],
  [
    [
      {
        code: 'Tab',
        verb: 'brushes',
        show: ({ brush }) => ({ icon: 'brush', word: 'Brush', words: brush ? 'back to blocks' : 'brushes', can: true, lit: !!brush }),
      },
      { code: 'KeyR', verb: 'water', show: () => ({ icon: 'water', word: 'Water', words: 'pour and drain water', can: true }) },
      {
        code: 'KeyX',
        verb: 'brushes',
        show: ({ brush }) => brushed(brush, true, { icon: 'brush', word: 'Next', words: 'the next brush' }, 'brushes are off'),
      },
    ],
    [
      {
        code: 'KeyZ',
        verb: 'brushes',
        show: ({ brush, undo }) => ({
          icon: 'undo',
          word: 'Undo',
          words: undo ? 'undo a land stroke' : 'no land stroke to undo',
          can: shapesLand(brush) && undo,
        }),
      },
      {
        code: 'KeyZ',
        shift: true,
        verb: 'brushes',
        show: ({ brush, redo }) => ({
          icon: 'redo',
          word: 'Redo',
          words: redo ? 'redo a land stroke' : 'no land stroke to redo',
          can: shapesLand(brush) && redo,
        }),
      },
    ],
  ],
  [
    [
      {
        code: 'Comma',
        verb: 'brushes',
        show: ({ brush, radius }) =>
          brushed(
            brush,
            stepped(brush) && radius > 1,
            { icon: 'minus', word: 'Size', words: `size ${Math.round(radius)}, smaller` },
            'brushes are off',
          ),
      },
      {
        code: '',
        verb: 'brushes',
        show: ({ brush, radius }) => ({
          icon: '',
          word: stepped(brush) ? String(Math.round(radius)) : '–',
          words: '',
          can: false,
          value: true,
        }),
      },
      {
        code: 'Period',
        verb: 'brushes',
        show: ({ brush, radius, widest = 48 }) =>
          brushed(
            brush,
            stepped(brush) && radius < widest,
            { icon: 'plus', word: 'Size', words: `size ${Math.round(radius)}, bigger` },
            'brushes are off',
          ),
      },
    ],
    [
      {
        code: 'Comma',
        shift: true,
        verb: 'brushes',
        show: ({ brush, strength }) =>
          brushed(
            brush,
            strong(brush) && strength > 0.1,
            { icon: 'minus', word: 'Power', words: `strength ${Math.round(strength * 100)}%, weaker` },
            'brushes are off',
          ),
      },
      {
        code: '',
        verb: 'brushes',
        show: ({ brush, strength }) => ({
          icon: '',
          word: strong(brush) ? `${Math.round(strength * 100)}%` : '–',
          words: '',
          can: false,
          value: true,
        }),
      },
      {
        code: 'Period',
        shift: true,
        verb: 'brushes',
        show: ({ brush, strength }) =>
          brushed(
            brush,
            strong(brush) && strength < 1,
            { icon: 'plus', word: 'Power', words: `strength ${Math.round(strength * 100)}%, stronger` },
            'brushes are off',
          ),
      },
    ],
  ],
];
const SLOTS = PANEL.flat(2);
// Cells per group column, so a row with a shorter group leaves a gap rather than shifting the next group
const COLUMNS = Array.from({ length: Math.max(...PANEL.map((row) => row.length)) }, (_, g) =>
  Math.max(...PANEL.map((row) => row[g]?.length ?? 0)),
);

const SLACK = 6;
const STICK_SIDE = 0.45;
const STICK = 56;
const GAP = 8;
// Narrowest caption column beside the panel before the caption moves above it
const ASIDE = 120;
const LOOK = 2.4;

// Held block actions use an initial delay followed by a shorter repeat interval
const FIRST = 400;
const EVERY = 220;
const TAP = 350;

// A two-finger tap must meet both timing limits and stay within the movement tolerance
const PAIR = 90;
const PAIR_TAP = 350;
const SLOP = 14;
// Hold short taps long enough for a simulation frame to see them
const HELD = 50;

const UP: Partial<Record<Moment, Stroke>> = {
  fall: { word: 'Wings', icon: 'wings' },
  wings: { word: 'Fold', icon: 'fold' },
  flight: { word: 'Up', icon: 'fly' },
  swim: { word: 'Swim', icon: 'fly' },
};
const DOWN: Partial<Record<Moment, Stroke>> = { wings: { word: 'Dive', icon: 'dive' }, flight: { word: 'Down', icon: 'dive' } };
const LIT: Record<string, readonly Moment[]> = { up: ['fall'], down: ['wings'] };

export function create(layer: HTMLElement, controls: Controls, above: readonly HTMLElement[] = []) {
  const stick = layer.querySelector<HTMLElement>('#stick')!;
  const knob = stick.querySelector('i')!;
  const panel = layer.querySelector<HTMLElement>('#panel')!;
  const named = panel.querySelector('b')!;
  const buttons = new Map([...layer.querySelectorAll<HTMLElement>('button[data-b]')].map((button) => [button.dataset.b!, button]));
  const more = buttons.get('more')!;
  const cells = SLOTS.map(() => {
    const element = document.createElement('div');
    element.className = 'slot';
    element.innerHTML = '<i></i><span></span>';
    panel.append(element);
    return element;
  });
  const safe = () => layer.querySelector('#safe')!.getBoundingClientRect();
  const abort = new AbortController();
  const listen = { signal: abort.signal };
  let side: 'left' | 'right' = 'left';
  let bare = false;
  let drawn = '';
  let shown: Shown[] = [];

  const fingers = new Map<number, readonly [number, number]>();
  let landed = 0;
  let count = 0;
  let pair = false;
  // If two fingers complete a tap, undo the look delta accumulated since the first landed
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

  let picking = false;
  let opened = 0;
  let hot = -1;
  const spots = SLOTS.map(() => [0, 0] as [number, number]);
  const open = () => {
    // Snap shared panel borders to whole device pixels
    const dpr = devicePixelRatio;
    const whole = (css: number) => Math.round(css * dpr) / dpr;
    const floor = (css: number) => Math.floor(css * dpr + 1e-6) / dpr;
    const clear = safe();
    const frame = panel.getBoundingClientRect();
    const cluster = [...buttons.values()].filter((button) => !button.hidden).map((button) => button.getBoundingClientRect());
    const onRight = side === 'left';
    // The panel's outer edge lines up with the cluster's, and it grows away from it
    const outer = onRight ? whole(Math.max(...cluster.map((b) => b.right))) : whole(Math.min(...cluster.map((b) => b.left)));
    const bottom = whole(Math.min(...cluster.map((b) => b.top)) - GAP);

    panel.style.removeProperty('--tile');
    panel.style.removeProperty('--fit');
    const natural = cells[0]!.getBoundingClientRect().width;
    const wall = parseFloat(getComputedStyle(cells[0]!).borderLeftWidth);
    const line = parseFloat(getComputedStyle(named).lineHeight);
    const across = COLUMNS.reduce((sum, n) => sum + n, 0);
    const walls = COLUMNS.length * wall + (COLUMNS.length - 1) * GAP;
    const wide = (onRight ? outer - clear.left : clear.right - outer) - GAP;
    const width = (at: number) => across * at + walls;
    // Room for the caption between the panel and the far side of the safe area
    const room = (at: number) => wide - width(at) - GAP;
    // Largest step that fits the safe area above the cluster, at most the settings' size
    const fit = (reserve: number) =>
      Math.min(natural - wall, floor((wide - walls) / across), floor((bottom - clear.top - GAP - reserve - wall) / PANEL.length));
    let step = fit(0);
    // Too little room beside the panel for its caption: keep two caption lines free above it
    const beside = room(step) >= ASIDE;
    if (!beside) step = fit(2 * line + GAP);
    const tile = step + wall;
    if (tile < natural) {
      panel.style.setProperty('--tile', `${tile}px`);
      panel.style.setProperty('--fit', String(tile / natural));
    }

    const left = onRight ? outer - width(step) : outer;
    const top = bottom - PANEL.length * step - wall;
    const starts = COLUMNS.map((_, g) => left + COLUMNS.slice(0, g).reduce((sum, n) => sum + n * step + wall + GAP, 0));
    let n = 0;
    PANEL.forEach((row, r) => {
      const y = top + r * step;
      row.forEach((group, g) =>
        group.forEach((_, k) => {
          const x = starts[g]! + k * step;
          spots[n]!.splice(0, 2, x + tile / 2, y + tile / 2);
          cells[n]!.style.left = `${x - frame.left}px`;
          cells[n]!.style.top = `${y - frame.top}px`;
          n++;
        }),
      );
    });

    // The caption sits beside the panel, away from the cluster, wrapping in the room there; failing that, across its top
    const edge = beside ? (onRight ? left - GAP : left + width(step) + GAP) : onRight ? left + width(step) : left;
    named.style.left = onRight ? '' : `${edge - frame.left}px`;
    named.style.right = onRight ? `${frame.right - edge}px` : '';
    named.style.top = `${(beside ? (top + bottom) / 2 : top - GAP) - frame.top}px`;
    named.style.translate = beside ? '0 -50%' : '0 -100%';
    named.style.maxWidth = `${beside ? room(step) : width(step)}px`;
    named.style.textAlign = onRight ? 'right' : 'left';
  };
  const close = () => {
    picking = false;
    panel.hidden = true;
    hot = -1;
  };
  const pickAt = (x: number, y: number, done: boolean) => {
    const reach = cells[0]!.offsetWidth / 2 + SLACK;
    const over = spots.findIndex(([sx, sy]) => Math.abs(x - sx) < reach && Math.abs(y - sy) < reach);
    hot = shown[over]?.can ? over : -1;
    cells.forEach((cell, n) => cell.classList.toggle('hot', n === hot));
    named.textContent = over >= 0 ? sentence(shown[over]!.words) : '';
    if (!done) return;
    const slot = shown[hot];
    if (slot) controls.run(slot.code ?? SLOTS[hot]!.code, slot.code ? slot.shift : SLOTS[hot]!.shift);
    close();
  };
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
  more.addEventListener(
    'pointermove',
    (event) => picking && more.hasPointerCapture(event.pointerId) && pickAt(event.clientX, event.clientY, false),
    listen,
  );
  more.addEventListener(
    'pointerup',
    (event) => {
      if (!picking) return;
      if (hot < 0 && performance.now() - opened < TAP) return;
      pickAt(event.clientX, event.clientY, true);
    },
    listen,
  );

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
      if (
        stickId === undefined &&
        (left ? event.clientX < clear.left + clear.width * STICK_SIDE : event.clientX > clear.right - clear.width * STICK_SIDE)
      ) {
        stickId = event.pointerId;
        // Keep the full stick within the safe area and clear of HUD controls
        const x = left ? Math.max(clear.left + STICK, event.clientX) : Math.min(clear.right - STICK, event.clientX);
        const roof = Math.max(
          clear.top,
          ...above
            .map((chip) => chip.getBoundingClientRect())
            .filter((box) => box.height > 0 && (left ? box.left < x + STICK : box.right > x - STICK))
            .map((box) => box.bottom),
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

  const letGo: (() => void)[] = [];
  // While the HUD is hidden, delay the press until it can no longer become a two-finger tap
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
    setBare(on: boolean) {
      bare = on;
      close();
    },
    setStickSide(to: 'left' | 'right') {
      side = to;
      layer.classList.toggle('lefty', to === 'right');
    },
    update(now: Moment, hand: Hand, untried: readonly Verb[]) {
      const tool = toolOf(hand.brush);
      const looks: Record<string, Stroke | undefined> = {
        jump: { word: 'Jump', icon: 'jump' },
        up: UP[now],
        down: DOWN[now],
        dig: hand.first ?? tool.first,
        place: tool.second,
      };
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
    destroy() {
      cancel();
      abort.abort();
      controls.move(0, 0);
      for (const cell of cells) cell.remove();
    },
  };
}
