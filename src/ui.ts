import { cell, credit } from './credit.ts';
import { KINDS, NAMES } from './cubes.ts';
import { TRAIL, type Verb } from './hints.ts';
import { paint } from './icons.ts';
import { PACES, paceAt, paceWords } from './player.ts';
import { texel } from './texel.ts';
import type { Moment } from './touch.ts';
import { BRUSH_NAMES, shapesLand, toolOf } from './tools.ts';

/**
 * The HUD on one texel grid: a texel is `texel()` CSS pixels, 2 up to a 1280 by 720 screen. Verb
 * keycaps are 36 texels square, block and brush targets 22, gaps 6, and every edge 12 in from the
 * safe area, the dock's keys and cubes on one baseline. Words are Bracken Cut, a glyph's pixel a
 * texel. Nothing here writes to the page on a frame where nothing changed.
 */
const KEY = 36;
const TARGET = 22;
/** Seconds of quiet before the digits, the key hints and the names fall away and the verbs dim. */
const REST = 2200;
/** How long a brush's size or strength stays beside the aim after it changes. */
const ADJUSTED = 1200;

/**
 * The phone's fan: every choice on one ring round the held sprite's centre, aimed 15° left of up,
 * on 16° spokes, each owning a drag sector as wide as its spoke and a target's pitch deep.
 */
const RING = 112;
const PITCH = 28;
const SPOKE = 16;
const AIM = -105;
/** Pixels a press slides before it is a drag, not a tap. */
const SLIDE = 6;

/** The art of a block or a brush, by its place in the row. */
const BLOCK_ART = ['soil', 'stone', 'sand', 'grass', 'lamp', 'wood', 'leaf', 'spring', 'drain'] as const;
const BRUSH_ART = ['Sphere', 'Raise', 'Smooth', 'Water', 'Fill'] as const;
const ART = `${import.meta.env.BASE_URL}hud/`;
const capital = (word: string) => word[0]!.toUpperCase() + word.slice(1);

/** A key cap in words: the key a desk presses, drawn as the HUD's hint caps are. */
const key = (label: string) => `<b class="key">${label}</b>`;
/** A thumb's button, by the word on its keycap. */
const button = (word: string) => `<b class="key">${word}</b>`;

/** The book's pages, by their tabs: the ways, then the settings' groups. */
const PAGES = ['ways', 'graphics', 'controls', 'other'] as const;
type Page = (typeof PAGES)[number];

/** Which side the stick stands on, which the thumb's words name. */
type Side = 'left' | 'right';


/** How each verb is done, at a desk and by thumb, and the picture for it. */
const WAYS: Record<Verb, { icon: string; desk: string; thumb: string | ((side: Side) => string) }> = {
  walk: { icon: 'jump', desk: `${key('W')}${key('A')}${key('S')}${key('D')} walk ${key('W')}${key('W')} run ${key('Space')} jump`, thumb: (side) => `${side} thumb walks, to the rim runs` },
  dig: { icon: 'dig', desk: `${key('click')} dig`, thumb: `${button('Dig')} dig` },
  place: { icon: 'place', desk: `${key('right click')} place`, thumb: `${button('Place')} place` },
  wings: { icon: 'wings', desk: `${key('Space')} open wings`, thumb: `${button('Wings')} open wings` },
  dive: { icon: 'dive', desk: `hold ${key('Shift')} dive`, thumb: `hold ${button('Dive')} dive` },
  fly: { icon: 'fly', desk: `${key('F')} fly`, thumb: `${button('More')} Fly` },
  speed: { icon: 'fly', desk: `${key('-')}${key('=')} flight speed, hold ${key('Alt')} faster`, thumb: 'slide flight speed, top left' },
  heap: { icon: 'heap', desk: `${key('Q')} heap`, thumb: `${button('More')} Heap` },
  brushes: { icon: 'brush', desk: `${key('Tab')} brushes`, thumb: `${button('More')} Brush` },
  water: { icon: 'water', desk: `${key('R')} water: ${key('click')} drain, ${key('right click')} pour, ${key('R')} again fill`, thumb: `${button('More')} Water` },
  charge: { icon: 'charge', desk: `${key('G')} throw a charge`, thumb: `${button('More')} Throw` },
  set: { icon: 'set', desk: `${key('B')} set a charge`, thumb: `${button('More')} Set` },
  big: { icon: 'big', desk: `${key('M')} big charge`, thumb: `${button('More')} Big` },
  hour: { icon: 'sun', desk: `${key('T')} skip to the next time of day`, thumb: `${button('More')} Skip` },
};

/** The first minute's steps, in words. */
const STEPS: Partial<Record<Verb, { desk: string; thumb: string }>> = {
  dig: { desk: `dig a block ${key('click')}`, thumb: `dig a block ${button('Dig')}` },
  place: { desk: `place one ${key('right click')}`, thumb: `place one ${button('Place')}` },
  wings: { desk: `jump off a height, ${key('Space')} in the fall`, thumb: `jump off a height, ${button('Wings')} in the fall` },
  dive: { desk: `on wings, hold ${key('Shift')} to dive`, thumb: `on wings, hold ${button('Dive')} to dive` },
  charge: { desk: `throw a charge ${key('G')}`, thumb: `throw a charge from ${button('More')}` },
};

/** More, then an item of it: how a thumb does the rarer verbs. */
const more = (word: string) => `More → ${word}`;
/** A tool's two strokes, as its keycaps name them. */
const strokes = (name: string) => [toolOf(name).first, toolOf(name).second].flatMap((stroke) => stroke?.word ?? []).join(' / ');
/** The book's ways: under each heading a line each, its picture, its name and how it is done. */
const BOOK: readonly [string, readonly { verb?: Verb; icon: string; words: string; desk: string; thumb: string }[]][] = [
  ['Move', [
    { icon: 'jump', words: 'Jump', desk: key('Space'), thumb: 'Jump' },
    { icon: 'jump', words: 'Run, swim fast', desk: `${key('W')}${key('W')} or hold ${key('Shift')}`, thumb: 'stick to the rim' },
    { verb: 'wings', icon: 'wings', words: 'Wings, in a fall', desk: key('Space'), thumb: 'Wings' },
    { verb: 'dive', icon: 'dive', words: 'Dive, on wings', desk: `hold ${key('Shift')}`, thumb: 'hold Dive' },
    { verb: 'fly', icon: 'fly', words: 'Fly', desk: key('F'), thumb: more('Fly') },
    { verb: 'speed', icon: 'fly', words: 'Flight speed', desk: `${key('-')}${key('=')}, faster ${key('Alt')}`, thumb: 'slide it, top left' },
  ]],
  ['Build', [
    { verb: 'dig', icon: 'dig', words: 'Dig', desk: key('click'), thumb: 'Dig' },
    { verb: 'place', icon: 'place', words: 'Place', desk: key('right click'), thumb: 'Place' },
    { icon: 'place', words: 'Pick a block', desk: `${key('1')}–${key('9')} or ${key('wheel')}`, thumb: 'press the block, slide to one' },
    { verb: 'heap', icon: 'heap', words: 'Heap', desk: key('Q'), thumb: more('Heap') },
    { verb: 'brushes', icon: 'brush', words: 'Brushes', desk: `${key('Tab')}, then ${key('1')}–${key(String(BRUSH_NAMES.length))}`, thumb: `${more('Brush')}: ${strokes('sphere')}; press the brush, slide to one` },
    { verb: 'water', icon: 'water', words: 'Pour, drain; fill to a level', desk: `${key('R')}, again ${key('R')}`, thumb: `${more('Water')}: ${strokes('water')}; ${more('Fill')}: ${strokes('fill')}` },
    { icon: 'water', words: 'Spring, drain: blocks that pour', desk: `${key('8')} ${key('9')}`, thumb: 'the last two blocks' },
  ]],
  ['Shape', [
    { verb: 'charge', icon: 'charge', words: 'Throw a charge', desk: key('G'), thumb: more('Throw') },
    { verb: 'set', icon: 'set', words: 'Set a charge', desk: key('B'), thumb: more('Set') },
    { verb: 'big', icon: 'big', words: 'Big charge', desk: key('M'), thumb: more('Big') },
    { verb: 'hour', icon: 'sun', words: 'Skip to dawn, noon, evening, night', desk: key('T'), thumb: more('Skip') },
  ]],
];
const EXTRAS =
  `${key('/')} more · ${key('[')}${key(']')} time speed · ${key('J')} still hour · ${key('N')} still water · ${key('U')} full size · ${key('V')} TAA · ${key('L')} levels · ` +
  `${key('O')} record · ${key('P')} hide all · brushes: ${key('X')} next, ${key('Z')} undo, ${key('Shift')}${key('Z')} redo, wheel or ${key(',')}${key('.')} size, ${key('Shift')} with them strength`;

/** The brush in hand and what the HUD shows of it: its size, its strength, what Fill would do, and whether a land stroke can be undone or redone. */
export interface Brush {
  name: string;
  radius: number;
  strength: number;
  result: string;
  undo: boolean;
  redo: boolean;
}

/** What an item of More does, which rows it shares: building, moving, the charges, and the rest. */
type Kind = 'build' | 'move' | 'charge' | 'rest';

/** An item of More: its word, the key a desk presses for it, its kind, whether it can act now and why not, and whether More stays open for another press. */
interface Item {
  word: string;
  kind: Kind;
  code: string;
  shift?: boolean;
  label: string;
  verb?: Verb;
  can?: boolean;
  why?: string;
  stays?: boolean;
}

/** More's items for the tool in hand and the moment. */
function itemsOf(brush: Brush | undefined, flying: boolean): Item[] {
  const sized = brush && brush.name !== 'fill';
  const land = shapesLand(brush?.name);
  const tool: Item[] = brush
    ? [
        { word: 'Blocks', kind: 'build', code: 'Tab', label: 'Tab', verb: 'brushes' },
        { word: 'Next', kind: 'build', code: 'KeyX', label: 'X' },
        { word: brush.name === 'water' ? 'Fill' : 'Water', kind: 'build', code: 'KeyR', label: 'R', verb: 'water' },
        { word: 'Shrink', kind: 'build', code: 'Comma', label: ',', can: sized && brush.radius > 1, why: sized ? 'The brush is as small as it goes' : 'Fill has no size', stays: true },
        { word: 'Grow', kind: 'build', code: 'Period', label: '.', can: sized && brush.radius < 48, why: sized ? 'The brush is as big as it goes' : 'Fill has no size', stays: true },
        { word: 'Power', kind: 'build', code: 'Comma', shift: true, label: 'Shift ,', can: sized, why: 'Fill has no strength', stays: true },
        { word: 'Undo', kind: 'build', code: 'KeyZ', label: 'Z', can: land && brush.undo, why: land ? 'No land stroke to undo' : 'Water is not undone', stays: true },
        { word: 'Redo', kind: 'build', code: 'KeyZ', shift: true, label: 'Shift Z', can: land && brush.redo, why: land ? 'No land stroke to redo' : 'Water is not redone', stays: true },
      ]
    : [
        { word: 'Brush', kind: 'build', code: 'Tab', label: 'Tab', verb: 'brushes' },
        { word: 'Water', kind: 'build', code: 'KeyR', label: 'R', verb: 'water' },
        { word: 'Heap', kind: 'build', code: 'KeyQ', label: 'Q', verb: 'heap' },
      ];
  return [
    ...tool,
    { word: flying ? 'Land' : 'Fly', kind: 'move', code: 'KeyF', label: 'F', verb: 'fly' },
    { word: 'Throw', kind: 'charge', code: 'KeyG', label: 'G', verb: 'charge' },
    { word: 'Set', kind: 'charge', code: 'KeyB', label: 'B', verb: 'set' },
    { word: 'Big', kind: 'charge', code: 'KeyM', label: 'M', verb: 'big' },
    { word: 'Skip', kind: 'rest', code: 'KeyT', label: 'T', verb: 'hour' },
    { word: 'Help', kind: 'rest', code: 'KeyH', label: 'H' },
    { word: 'Setup', kind: 'rest', code: 'Escape', label: 'Esc' },
  ];
}

/**
 * Where More's items stand in a grid of `columns`, as [row, column]: a kind starts a row unless it
 * fits in what is left of one, and wraps when longer than a row. When that takes more than `rows`,
 * the kinds follow on one after another instead.
 */
function pack(list: readonly Item[], columns: number, rows: number) {
  const place = (byKind: boolean) => {
    let row = 0;
    let column = 0;
    return list.map((item, n) => {
      const kind = list.filter((other) => other.kind === item.kind).length;
      const starts = n > 0 && list[n - 1]!.kind !== item.kind;
      if (column === columns || (byKind && starts && column > 0 && column + kind > columns)) [row, column] = [row + 1, 0];
      return [row, column++] as const;
    });
  };
  const byKind = place(true);
  return byKind.at(-1)![0] < rows ? byKind : place(false);
}

/** Every line a desk shows of how to do a thing: the prompts, the trail, the book and More's items, which a test holds to the keys the page binds. */
export const deskLines = () => [
  ...Object.values(WAYS).map((way) => way.desk),
  ...Object.values(STEPS).map((step) => step!.desk),
  ...BOOK.flatMap(([, cards]) => cards.map((card) => card.desk)),
  EXTRAS,
  ...[undefined, ...BRUSH_NAMES].flatMap((name) => itemsOf(name ? { name, radius: 4, strength: 1, result: '', undo: true, redo: true } : undefined, false).map((item) => item.label.split(' ').map(key).join(''))),
];

/** What the HUD tells the game of: a picked block or brush, a slid pace, More's items, and the book or More opening and closing. */
export interface Heard {
  choose(kind: number): void;
  /** A brush picked, while brushes are on. */
  pick(brush: string): void;
  pace(pace: number): void;
  /** An item of More, as its key would. */
  run(code: string, shift: boolean): void;
  /** The book or More opened, and the game should let go of what it holds. */
  opened(): void;
  /** The book or More closed, by a gesture that may take the pointer back into play if `gesture`. */
  closed(gesture: boolean): void;
}

/** An image of the HUD's art. */
const image = (file: string, name: string) => {
  const element = document.createElement('img');
  element.src = `${ART}${file}.png`;
  element.alt = '';
  element.className = name;
  element.draggable = false;
  return element;
};
/** A word in Bracken Cut, outlined. */
const word = (text: string, name = 'word') => {
  const element = document.createElement('span');
  element.className = name;
  element.textContent = text;
  return element;
};

/**
 * Creates the HUD over the picture: the nine blocks or five brushes, the verbs on keycaps, More,
 * the aim and what is beside it, a prompt under it, the first minute's trail, flight's pace, and
 * the book: everything there is to do, and the settings. At a desk the blocks stand in a row; by
 * thumb the held one fans its choices out. The HUD rests when nothing happens to it, and `heard`
 * hears what it is asked to do.
 */
export function create(heard: Heard) {
  const { choose, pick, pace } = heard;
  const $ = <T extends HTMLElement = HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
  const hud = $('#hud');
  const start = $('#start');
  const book = $('#book');
  const told = $('#told');
  const adjust = $('#adjust');
  const cue = $('#cue');
  const trail = $('#trail');
  const paces = $('#pace');
  const inventory = $('#inventory');
  const verbs = $('#verbs');
  const fan = $('#fan');
  const menu = $('#more');
  const day = menu.querySelector<HTMLElement>('.day')!;
  const items = menu.querySelector<HTMLElement>('.items')!;

  // A resize moves the held sprite the fan opens round, and gives More a new room
  const fit = () => {
    if (picking) closeFan();
    if (!menu.hidden) drawItems();
  };

  // Rest and wake: the HUD wakes as it is touched, hovered, focused or changed, and rests after `REST` of quiet
  let rested: ReturnType<typeof setTimeout> | undefined;
  let hovered = false;
  const rest = () => {
    if (!menu.hidden || picking || hovered || hud.querySelector(':focus-visible')) return;
    hud.classList.add('rest');
  };
  const arm = () => {
    clearTimeout(rested);
    rested = setTimeout(rest, REST);
  };
  const wake = () => {
    hud.classList.remove('rest');
    arm();
  };
  const dock = $('#dock');
  dock.addEventListener('pointerenter', (event) => {
    if (event.pointerType !== 'mouse') return;
    hovered = true;
    wake();
  });
  dock.addEventListener('pointerleave', (event) => {
    if (event.pointerType !== 'mouse') return;
    hovered = false;
    arm();
  });
  for (const part of [dock, fan, menu]) part.addEventListener('pointerdown', wake);
  hud.addEventListener('focusin', wake);
  hud.addEventListener('focusout', arm);

  // What is in hand
  let touch = false;
  let side: Side = 'left';
  let kind: number = KINDS[0];
  let brush: Brush | undefined;
  let moment: Moment = 'foot';
  /** The index of the block or brush in hand, its name and its art. */
  const chosen = () => (brush ? BRUSH_NAMES.indexOf(brush.name) : KINDS.indexOf(kind as (typeof KINDS)[number]));
  const names = () => (brush ? BRUSH_NAMES.map((name) => toolOf(name).name) : NAMES.map(capital));
  const artOf = (n: number) => (brush ? BRUSH_ART[n]! : BLOCK_ART[n]!);
  const take = (n: number) => (brush ? pick(BRUSH_NAMES[n]!) : choose(KINDS[n]!));

  /** The desk's row: a target each, its art lifted and named while in hand, its digit under it. */
  const drawRow = () => {
    const now = chosen();
    inventory.replaceChildren(
      ...names().map((name, n) => {
        const slot = document.createElement('button');
        slot.type = 'button';
        slot.className = 'slot';
        slot.ariaLabel = name;
        slot.setAttribute('aria-pressed', String(n === now));
        slot.append(image(`${n === now ? 'held' : 'small'}-${artOf(n)}`, 'art'), word(String(n + 1), 'digit'));
        if (n === now) slot.append(word(name));
        slot.addEventListener('click', () => take(n));
        return slot;
      }),
    );
  };
  /** The phone's held sprite: a block as the prop in hand, a brush as its silhouette, its name over it. */
  const held = document.createElement('button');
  held.type = 'button';
  held.id = 'held';
  held.setAttribute('aria-controls', 'fan');
  held.setAttribute('aria-expanded', 'false');
  const drawHeld = () => {
    const n = chosen();
    held.classList.toggle('prop', !brush);
    held.ariaLabel = `Choose ${brush ? 'brush' : 'block'}`;
    held.replaceChildren(image(`${brush ? 'held' : 'hand'}-${artOf(n)}`, 'art'), word(names()[n]!));
  };
  const drawInventory = () => {
    if (picking) closeFan();
    if (touch) {
      drawHeld();
      inventory.replaceChildren(held);
    } else drawRow();
  };

  // The verbs: the tool's two strokes, Jump as the moment has it, More, and in flight Down
  const keycap = (name: string) => {
    const cap = document.createElement('button');
    cap.type = 'button';
    cap.className = 'verb';
    cap.dataset.b = name;
    return cap;
  };
  const caps = { first: keycap('dig'), second: keycap('place'), jump: keycap('jump'), down: keycap('down'), more: keycap('more') };
  const hints: Record<keyof typeof caps, string> = { first: 'LMB', second: 'RMB', jump: 'Space', down: '', more: 'more' };
  /** Each keycap's word as last drawn. */
  const drawnCaps = new Map<HTMLElement, string>();
  const face = (name: keyof typeof caps, words: string | undefined) => {
    const cap = caps[name];
    cap.hidden = words === undefined;
    const look = words ?? '';
    if (drawnCaps.get(cap) === look) return;
    drawnCaps.set(cap, look);
    cap.disabled = look === 'None';
    cap.ariaLabel = look === 'None' ? 'No second stroke' : look;
    const file = look.replace(' ', '-');
    cap.replaceChildren(...(look === 'None' ? [image('disabled-None', 'face')] : [image(`key-${file}`, 'face up'), image(`key-${file}-down`, 'face down')]));
    if (hints[name] && look !== 'None') cap.append(image(`hint-${hints[name]}`, 'hint'));
  };
  const drawVerbs = () => {
    const tool = toolOf(brush?.name);
    const jump = { foot: 'Jump', fall: 'Wings', wings: 'Fold', flight: 'Up' }[moment];
    face('first', touch && moment === 'wings' ? 'Dive' : tool.first.word);
    face('second', tool.second?.word ?? 'None');
    face('jump', jump);
    face('down', touch && moment === 'flight' ? 'Down' : undefined);
    face('more', 'More');
    verbs.classList.toggle('flying', touch && moment === 'flight');
  };
  verbs.append(caps.jump, caps.down, caps.more, caps.first, caps.second);
  caps.more.addEventListener('click', () => toggleMore(true));

  // The fan: pressed and slid to a choice, or tapped open for a tap on one
  let picking = false;
  let origin = [0, 0];
  let spokes: { n: number; angle: number }[] = [];
  let preview = -1;
  let press: { id: number; x: number; y: number; moved: boolean; wasOpen: boolean; onHeld: boolean } | undefined;
  const choices: HTMLElement[] = [];
  const aim = () => (side === 'right' ? -180 - AIM : AIM);
  const openFan = () => {
    if (picking) return;
    const t = texel();
    const box = held.querySelector('.art')!.getBoundingClientRect();
    origin = [(box.left + box.width / 2) / t, (box.top + box.height / 2) / t];
    const count = names().length;
    spokes = names().map((_, n) => ({ n, angle: aim() + (n - (count - 1) / 2) * SPOKE }));
    choices.length = 0;
    for (const { n, angle } of spokes) {
      const radians = (angle * Math.PI) / 180;
      const x = Math.round(origin[0]! + RING * Math.cos(radians));
      const y = Math.round(origin[1]! + RING * Math.sin(radians));
      const choice = document.createElement('button');
      choice.type = 'button';
      choice.className = 'slot';
      choice.ariaLabel = names()[n]!;
      choice.setAttribute('aria-current', String(n === chosen()));
      choice.style.left = `${(x - TARGET / 2) * t}px`;
      choice.style.top = `${(y - TARGET / 2) * t}px`;
      choice.append(image(`small-${artOf(n)}`, 'art'));
      // A keyboard's Enter or Space picks; a pointer picks by its sector
      choice.addEventListener('click', (event) => event.detail === 0 && pickFan(n));
      choices.push(choice);
    }
    fan.replaceChildren(...choices);
    fan.hidden = false;
    picking = true;
    hud.classList.add('picking');
    verbs.inert = true;
    held.setAttribute('aria-expanded', 'true');
    preview = -1;
    showPreview(chosen());
    wake();
  };
  const closeFan = () => {
    picking = false;
    press = undefined;
    fan.hidden = true;
    fan.replaceChildren();
    hud.classList.remove('picking');
    verbs.inert = false;
    held.setAttribute('aria-expanded', 'false');
    arm();
  };
  const pickFan = (n: number) => {
    closeFan();
    take(n);
  };
  /** The choice under a point, by its sector: within a pitch of the ring, between its spoke's edges. */
  const sectorAt = (clientX: number, clientY: number) => {
    const t = texel();
    const [dx, dy] = [clientX / t - origin[0]!, clientY / t - origin[1]!];
    const radius = Math.hypot(dx, dy);
    if (radius < RING - PITCH / 2 || radius >= RING + PITCH / 2) return -1;
    const bearing = aim() + ((((Math.atan2(dy, dx) * 180) / Math.PI - aim() + 540) % 360) - 180);
    const first = spokes[0]!.angle - SPOKE / 2;
    const n = Math.floor((bearing - first) / SPOKE);
    return n >= 0 && n < spokes.length ? n : -1;
  };
  /** Lifts the choice under the finger and names it, as the desk's row lifts the block in hand. */
  const showPreview = (n: number) => {
    if (n === preview) return;
    for (const [at, lifted] of [[preview, false], [n, true]] as const) {
      const choice = choices[at];
      if (!choice) continue;
      choice.classList.toggle('lifted', lifted);
      choice.replaceChildren(image(`${lifted ? 'held' : 'small'}-${artOf(at)}`, 'art'), ...(lifted ? [word(names()[at]!)] : []));
    }
    preview = n;
  };
  hud.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || press || !touch) return;
    const onHeld = held.contains(event.target as Node);
    if (!picking && !onHeld) return;
    event.preventDefault();
    event.stopPropagation();
    const wasOpen = picking;
    openFan();
    const n = sectorAt(event.clientX, event.clientY);
    if (n < 0 && !onHeld) return closeFan();
    press = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false, wasOpen, onHeld };
    hud.setPointerCapture(event.pointerId);
    showPreview(n < 0 ? chosen() : n);
  }, { capture: true });
  hud.addEventListener('pointermove', (event) => {
    if (!press || event.pointerId !== press.id) return;
    press.moved ||= Math.hypot(event.clientX - press.x, event.clientY - press.y) >= SLIDE;
    const n = sectorAt(event.clientX, event.clientY);
    showPreview(n < 0 ? chosen() : n);
  });
  hud.addEventListener('pointerup', (event) => {
    if (!press || event.pointerId !== press.id) return;
    const was = press;
    press = undefined;
    const n = sectorAt(event.clientX, event.clientY);
    if (n >= 0) pickFan(n);
    else if (was.moved || was.wasOpen || !was.onHeld) closeFan();
  });
  hud.addEventListener('pointercancel', () => press && closeFan());
  held.addEventListener('click', (event) => event.detail === 0 && (picking ? closeFan() : openFan()));

  // More: the rarer verbs, the book's two pages and the day, on keycaps beside the verbs
  let shownItems: Item[] = [];
  let itemsKey = '';
  let untried: readonly Verb[] = [];
  let clock = '';
  /** How many keycaps across and down More has room for between the verbs and the far edge of the safe area. */
  const room = () => {
    const t = texel();
    const scale = touch ? Number(getComputedStyle(hud).getPropertyValue('--s')) || 1 : 1;
    const safe = document.querySelector('#safe')!.getBoundingClientRect();
    const [left, right, top] = safe.width ? [safe.left, safe.right, safe.top] : [0, innerWidth, 0];
    const beside = verbs.getBoundingClientRect();
    const across = (side === 'right' ? right - beside.right : beside.left - left) - 12 * t;
    // A desk's rows leave room for the key hints over them, and the day stands over the top row
    const gap = touch ? 6 : 24;
    const down = (beside.bottom - top - 12 * t) / (t * scale) - 16 - (touch ? 0 : 18);
    return { columns: Math.max(1, Math.min(6, Math.floor(across / (42 * t * scale)))), rows: Math.max(1, Math.floor((down + gap) / (36 + gap))) };
  };
  const hintOf = (label: string) => label.replace('Shift ', 'shift-').replace(',', 'comma').replace('.', 'period');
  const drawItems = () => {
    const list = itemsOf(brush, moment === 'flight');
    const { columns, rows } = room();
    const look = JSON.stringify([list, untried, touch, columns, rows]);
    if (look === itemsKey) return;
    itemsKey = look;
    shownItems = list;
    const places = pack(list, columns, rows);
    items.replaceChildren(
      ...list.map((item, n) => {
        const element = document.createElement('button');
        element.type = 'button';
        element.className = 'verb item';
        element.disabled = item.can === false;
        element.ariaLabel = item.word;
        element.title = item.can === false ? item.why! : item.word;
        element.classList.toggle('untried', !!item.verb && untried.includes(item.verb));
        const [row, column] = places[n]!;
        element.style.gridArea = `${row + 1} / ${column + 1}`;
        element.append(...(item.can === false ? [image(`key-${item.word}-off`, 'face')] : [image(`key-${item.word}`, 'face up'), image(`key-${item.word}-down`, 'face down')]));
        if (!touch) element.append(image(`hint-${hintOf(item.label)}`, 'hint'));
        element.addEventListener('click', (event) => use(item, event.detail > 0));
        return element;
      }),
    );
  };
  const use = (item: Item, gesture: boolean) => {
    if (item.can === false) return;
    if (item.code === 'KeyH') return extend(true, 'ways');
    if (item.code === 'Escape') return extend(true, 'graphics');
    if (!item.stays) toggleMore(false, gesture);
    heard.run(item.code, item.shift ?? false);
    wake();
  };
  const toggleMore = (open = menu.hidden, gesture = true) => {
    if (open === !menu.hidden) {
      if (open) toggleMore(false, gesture);
      return;
    }
    if (open) {
      if (picking) closeFan();
      heard.opened();
      drawItems();
      day.textContent = clock;
      menu.hidden = false;
      caps.more.setAttribute('aria-expanded', 'true');
      items.querySelector<HTMLElement>('.item:not(:disabled)')?.focus({ preventScroll: true });
    } else {
      if (menu.contains(document.activeElement)) (document.activeElement as HTMLElement).blur();
      menu.hidden = true;
      caps.more.setAttribute('aria-expanded', 'false');
      heard.closed(gesture);
    }
    wake();
  };
  // A completed tap beside More closes it, as beside the book
  document.addEventListener('pointerdown', (event) => {
    if (!menu.hidden && !menu.contains(event.target as Node) && !caps.more.contains(event.target as Node)) toggleMore(false, true);
  }, { capture: true });

  // The size and strength beside the aim while they change, and what Fill would do while it is held
  let adjusted: ReturnType<typeof setTimeout> | undefined;
  let sized = '';
  let shownAdjust = '';
  let adjusting = false;
  const drawAdjust = () => {
    const lines = brush?.name === 'fill' ? [brush.result] : brush && adjusting ? [`Size ${Math.round(brush.radius)}`, `Strength ${Math.round(brush.strength * 100)}%`] : [];
    const look = lines.join('\n');
    if (look === shownAdjust) return;
    shownAdjust = look;
    adjust.replaceChildren(...lines.map((line) => word(line, 'line')));
  };

  // Flight's pace: a step for each, those up to it lit, slid by a thumb along them
  const track = paces.querySelector<HTMLElement>('.track')!;
  track.innerHTML = '<i></i>'.repeat(PACES[1] - PACES[0] + 1);
  const steps = [...track.children] as HTMLElement[];
  const paceValue = paces.querySelector<HTMLElement>('.value')!;
  let shownPace: number | undefined;
  const slide = (event: PointerEvent) => {
    const box = track.getBoundingClientRect();
    pace(paceAt((event.clientX - box.left) / box.width));
  };
  paces.addEventListener('pointerdown', (event) => {
    event.preventDefault();
    event.stopPropagation();
    paces.setPointerCapture(event.pointerId);
    slide(event);
  });
  paces.addEventListener('pointermove', (event) => paces.hasPointerCapture(event.pointerId) && slide(event));

  // The book: its pages, the ways and the settings' groups, the tabs between them and Close, on one board
  book.innerHTML =
    '<div class="board"><nav><div class="tabs">' +
    PAGES.map((page) => `<button type="button" data-page="${page}">${capital(page)}</button>`).join('') +
    '</div><button type="button" class="shut">Close</button></nav><div class="ways"></div><div class="options"></div></div><p class="beside desk">click beside the book to play</p>';
  const ways = book.querySelector<HTMLElement>('.ways')!;
  const options = book.querySelector<HTMLElement>('.options')!;
  const tabs = [...book.querySelectorAll<HTMLButtonElement>('nav .tabs button')];
  let page: Page = 'ways';
  const turn = (to: Page) => {
    page = to;
    ways.hidden = to !== 'ways';
    options.hidden = to === 'ways';
    for (const group of options.querySelectorAll<HTMLElement>('[data-group]')) group.hidden = group.dataset.group !== to;
    tabs.forEach((tab) => tab.setAttribute('aria-pressed', String(tab.dataset.page === to)));
    options.dispatchEvent(new Event('turn'));
  };
  tabs.forEach((tab) => tab.addEventListener('click', () => turn(tab.dataset.page as Page)));
  const tabOf = (at: Page) => tabs[PAGES.indexOf(at)]!;
  book.append(credit(() => cell() * 0.6));
  turn('ways');
  /** The untried verbs the book shows, as last drawn. */
  let drawn = '';
  const drawBook = (untried: readonly Verb[], counted: boolean) => {
    const tries = counted && untried.length ? `<p class="tries">${untried.length === 1 ? '1 move' : `${untried.length} moves`} to try</p>` : '';
    ways.innerHTML =
      tries +
      BOOK.map(
        ([title, cards]) =>
          `<section><h3>${title}</h3><ul>${cards
            .map((card) => `<li class="${card.verb && untried.includes(card.verb) ? 'untried' : ''}"><i data-i="${card.icon}"></i><b>${card.words}</b><span>${touch ? card.thumb : card.desk}</span></li>`)
            .join('')}</ul></section>`,
      ).join('') + `<footer>${EXTRAS}</footer>`;
    paint(ways);
  };
  /**
   * The book's one way open and shut: open, on `to` or the page it shows, it tells the game to let
   * go of what it holds, then shows the page and focuses its tab; shut, it gives the focus back and
   * tells the game, which a `gesture` may take back into play.
   */
  const extend = (open: boolean, to?: Page, gesture = false) => {
    const was = !book.hidden;
    if (open) {
      if (!menu.hidden) {
        menu.hidden = true;
        caps.more.setAttribute('aria-expanded', 'false');
      } else if (!was) heard.opened();
      book.hidden = false;
      turn(to ?? page);
      tabOf(page).focus({ preventScroll: true });
    } else {
      if (book.contains(document.activeElement)) (document.activeElement as HTMLElement).blur();
      book.hidden = true;
    }
    if (was && !open) heard.closed(gesture);
  };
  book.querySelector('.shut')!.addEventListener('click', () => extend(false, undefined, true));
  // A completed tap beside the board closes the book; a drag, or a press that starts on a page, does not
  let downAt: readonly [number, number] | undefined;
  book.addEventListener('pointerdown', (event) => {
    downAt = event.target === book ? [event.clientX, event.clientY] : undefined;
  });
  book.addEventListener('click', (event) => {
    const from = downAt;
    downAt = undefined;
    if (event.target !== book || !from || Math.hypot(event.clientX - from[0], event.clientY - from[1]) > 12) return;
    extend(false, undefined, true);
  });
  /** The focusable controls of what is open in order, those shown, a radio group's chosen alone as the browser's Tab would. */
  const focusable = (within: HTMLElement) => [...within.querySelectorAll<HTMLElement>('button, a[href]')].filter((element) => element.tabIndex >= 0 && element.offsetParent !== null && !(element as HTMLButtonElement).disabled);

  let quiet: ReturnType<typeof setTimeout> | undefined;
  /** What the prompt and the trail show, as last drawn. */
  let said = '';
  let walked = '';
  let hour = Number.NaN;
  fit();
  addEventListener('resize', fit);
  paint(document);
  drawBook([], false);
  drawInventory();
  drawVerbs();
  arm();

  return {
    /** The keycaps the thumbs hold: the strokes, Jump and Down. */
    caps,
    /** Puts the block of `next` in hand at the row or the held sprite. */
    select(next: number) {
      if (next === kind && !brush) return;
      kind = next;
      if (!brush) drawInventory();
      wake();
    },
    /**
     * The brush in hand while brushes are on, its size, strength, result and history, or
     * `undefined` for blocks: the row or the fan turns to the brushes, the verbs to its strokes,
     * and its size and strength show beside the aim as they change.
     */
    tool(next: Brush | undefined) {
      const before = brush;
      brush = next;
      const turned = before?.name !== next?.name;
      const now = next ? `${next.radius}:${next.strength}` : '';
      if (turned) {
        drawInventory();
        drawVerbs();
        wake();
      } else if (next && now !== sized) {
        adjusting = true;
        clearTimeout(adjusted);
        adjusted = setTimeout(() => {
          adjusting = false;
          drawAdjust();
        }, ADJUSTED);
        wake();
      }
      sized = now;
      drawAdjust();
      if (!menu.hidden) drawItems();
    },
    /** The body's moment, which Jump, Dig and Down follow, and Fly and Land in More. */
    moment(now: Moment) {
      if (now === moment) return;
      moment = now;
      drawVerbs();
      if (!menu.hidden) drawItems();
    },
    /** Shows a desk's press on a keycap, as its button or key goes down and up. */
    press(name: 'first' | 'second' | 'jump', down: boolean) {
      caps[name].classList.toggle('pressed', down);
    },
    /** Opens More, or closes it. */
    more: (open?: boolean) => toggleMore(open, false),
    /** Shows a few words in the middle of the screen for a moment, as a day begins or a wisp is caught. */
    tell(words: string) {
      told.textContent = words;
      told.classList.add('shown');
      clearTimeout(quiet);
      quiet = setTimeout(() => told.classList.remove('shown'), 2600);
    },
    /** Hides the words and marks over the picture, as for a recording, or shows them again. */
    bare() {
      hud.hidden = !hud.hidden;
    },
    /** The book's settings pages, for `options.create` to fill. */
    settings: options,
    /** Opens the book on a page, or on the one it shows, or closes it, by a gesture if `gesture`. */
    book: extend,
    /**
     * A key while the book or More is open, which goes to it alone: Esc closes it, H the book too
     * and back into play, slash More, Tab steps round its controls and never out of them, Left and
     * Right turn the book's tabs, and in More an item's own key does it.
     */
    key(event: KeyboardEvent) {
      const at = document.activeElement as HTMLElement | null;
      if (!menu.hidden) {
        if (event.repeat && event.code !== 'Comma' && event.code !== 'Period') return;
        if (event.code === 'Escape' || event.code === 'Slash') return toggleMore(false, false);
        if (event.code === 'Tab') {
          event.preventDefault();
          const all = focusable(menu);
          const n = all.indexOf(at!);
          all[(n + (event.shiftKey ? -1 : 1) + all.length) % all.length]?.focus();
          return;
        }
        const item = shownItems.find((item) => item.code === event.code && !!item.shift === event.shiftKey);
        if (item) {
          event.preventDefault();
          use(item, false);
        }
        return;
      }
      if (event.repeat && (event.code === 'Escape' || event.code === 'KeyH')) return;
      if (event.code === 'Escape') return extend(false);
      if (event.code === 'KeyH') return extend(false, undefined, true);
      if (event.code === 'Tab') {
        event.preventDefault();
        const all = focusable(book);
        const n = all.indexOf(at!);
        const next = n < 0 ? tabOf(page) : all[(n + (event.shiftKey ? -1 : 1) + all.length) % all.length]!;
        next.focus();
        return;
      }
      const step = { ArrowLeft: -1, ArrowRight: 1 }[event.code];
      if (step && at && tabs.includes(at as HTMLButtonElement)) {
        event.preventDefault();
        const to = PAGES[(PAGES.indexOf(page) + step + PAGES.length) % PAGES.length]!;
        turn(to);
        tabOf(to).focus();
        return;
      }
      // Any other key with the focus outside the book brings it to the page's tab
      if (!book.contains(at)) tabOf(page).focus({ preventScroll: true });
    },
    /** Puts the stick's side in the thumbs' words, and the dock and the fan on the other side. */
    hand(to: Side) {
      if (to === side) return;
      side = to;
      said = '';
      hud.classList.toggle('lefty', to === 'right');
      if (picking) closeFan();
    },
    /** Whether the book or More is open, which take the keys from the world. */
    get reading() {
      return !book.hidden || !menu.hidden;
    },
    /** Shows flight's pace, or hides it with `undefined`. */
    pace(now: number | undefined) {
      if (now === shownPace) return;
      shownPace = now;
      paces.hidden = now === undefined;
      if (now === undefined) return;
      steps.forEach((step, n) => {
        step.classList.toggle('lit', PACES[0] + n <= now);
        step.classList.toggle('on', PACES[0] + n === now);
      });
      paceValue.textContent = paceWords(now);
    },
    /** Asks for a click or a touch until play starts. */
    playing(on: boolean) {
      start.classList.toggle('gone', on);
      book.classList.toggle('in-play', on);
    },
    /** Switches the HUD to thumbs: the held sprite and its fan, the touch keycaps, the book's ways by thumb. */
    touched() {
      touch = true;
      document.body.classList.add('touch');
      start.textContent = 'Touch to play';
      drawInventory();
      drawVerbs();
      // The prompt, the trail and the book drawn for a desk are drawn again by thumb
      drawn = '-';
      said = '';
      walked = '';
    },
    /** The hour and the day, which More's head names. */
    hour(now: number, days: number) {
      if (Math.abs(now - hour) < 1 / 60) return;
      hour = now;
      clock = `Day ${days} · ${String(Math.floor(now)).padStart(2, '0')}:${String(Math.floor((now % 1) * 60)).padStart(2, '0')}`;
      if (!menu.hidden && day.textContent !== clock) day.textContent = clock;
    },
    /**
     * Shows this frame's hint: the prompt under the aim, or the trail with its current step, and
     * the untried verbs, counted in the book once the trail is done and marked in More.
     */
    hint(prompt: Verb | undefined, step: Verb | undefined, still: readonly Verb[], finished: boolean) {
      const way = prompt && WAYS[prompt];
      const words = way ? (touch ? (typeof way.thumb === 'function' ? way.thumb(side) : way.thumb) : `<i data-i="${way.icon}"></i>${way.desk}`) : '';
      if (prompt && words !== said) {
        cue.innerHTML = words;
        paint(cue);
      }
      if (prompt) said = words;
      cue.classList.toggle('gone', !prompt);
      const done = TRAIL.filter((verb) => !still.includes(verb));
      const path = step ? `${step}:${done.join()}` : '';
      if (step && path !== walked) {
        walked = path;
        trail.innerHTML = TRAIL.map((verb) => {
          const now = verb === step;
          const state = now ? 'now' : done.includes(verb) ? 'done' : TRAIL.indexOf(verb) < TRAIL.indexOf(step) ? 'skipped' : '';
          const way = STEPS[verb]!;
          return `<li class="${state}"><span>${touch ? way.thumb : way.desk}</span></li>`;
        }).join('');
      }
      trail.classList.toggle('gone', !step);
      const listed = `${finished}:${still.join()}`;
      if (listed !== drawn) {
        drawn = listed;
        untried = still;
        drawBook(still, finished);
        if (!menu.hidden) drawItems();
      }
    },
  };
}
