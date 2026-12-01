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
}

/** What the body is doing, which the buttons follow. */
export type Moment = 'foot' | 'fall' | 'wings' | 'flight';

/** The HUD's keycaps the thumbs hold: the tool's two strokes, Jump and, in flight, Down. */
export interface Caps {
  first: HTMLElement;
  second: HTMLElement;
  jump: HTMLElement;
  down: HTMLElement;
}

/** The share of the screen's width the stick may start in, from its side. */
const STICK_SIDE = 0.45;
/** How far the stick's knob travels, in pixels. */
const STICK = 56;
/** How much a drag turns the view, against a mouse's movement. */
const LOOK = 2.4;
/** A held dig or place repeats after `FIRST` ms, every `EVERY` ms. */
const FIRST = 400;
const EVERY = 220;

/**
 * Creates the thumbs' controls over `layer`: a stick that appears under the left thumb, clear of
 * `above`, the HUD's chips on the screen's edge; a drag anywhere else to look; and the HUD's
 * keycaps held: the strokes repeat while held, Jump and Down hold their keys, and on wings the
 * first stroke dives. `setStickSide` swaps the stick to the right thumb. `cancel` lets go of every
 * stick, look and keycap at once, as a turn of the phone asks.
 */
export function create(layer: HTMLElement, controls: Controls, caps: Caps, above: readonly HTMLElement[] = []) {
  const stick = layer.querySelector<HTMLElement>('#stick')!;
  const knob = stick.querySelector('i')!;
  /** The screen clear of the island and the home bar. */
  const safe = () => layer.querySelector('#safe')!.getBoundingClientRect();
  let side: 'left' | 'right' = 'left';
  const buttons = new Map<string, HTMLElement>([['jump', caps.jump], ['down', caps.down], ['dig', caps.first], ['place', caps.second]]);
  const abort = new AbortController();
  const listen = { signal: abort.signal };
  let moment: Moment = 'foot';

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

  /** Lets go of the stick, the look and every keycap held, as if each finger had lifted. */
  const cancel = () => {
    for (const end of letGo) end();
    for (const id of [stickId, lookId]) if (id !== undefined && layer.hasPointerCapture(id)) layer.releasePointerCapture(id);
    if (stickId !== undefined) controls.move(0, 0);
    stickId = undefined;
    lookId = undefined;
    stick.hidden = true;
  };

  return {
    /** Puts the stick under the left thumb, or the right. */
    setStickSide(to: 'left' | 'right') {
      side = to;
    },
    /** The body's moment, in which the first stroke dives on wings. */
    update(now: Moment) {
      moment = now;
    },
    cancel,
    /** Lets go of everything held, a keycap's repeat among them, and stops listening. */
    destroy() {
      cancel();
      abort.abort();
      controls.move(0, 0);
    },
  };
}
