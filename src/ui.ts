import { Kind } from './cells.ts';
import { cell, credit } from './credit.ts';
import { draw, KINDS, lightOf, NAMES, type Light } from './cubes.ts';
import { TRAIL, type Verb } from './hints.ts';
import { paint, signed } from './icons.ts';
import { PACES, paceAt, paceWords } from './player.ts';

/** The dots on the hour's arc. */
const DOTS = 9;

const key = (label: string) => `<b class="key">${label}</b>`;
const button = (icon: string) => `<b class="key"><i data-i="${icon}"></i></b>`;

/** The book's pages, by their tabs: the ways, then the settings' groups. */
const PAGES = ['ways', 'graphics', 'controls', 'other'] as const;
type Page = (typeof PAGES)[number];

/** How each verb is done, at a desk and by thumb, and the picture for it. */
const WAYS: Record<Verb, { icon: string; desk: string; thumb: string }> = {
  walk: { icon: 'jump', desk: `${key('W')}${key('A')}${key('S')}${key('D')} walk ${key('W')}${key('W')} run ${key('Space')} jump`, thumb: 'left thumb walks, to the rim runs' },
  dig: { icon: 'dig', desk: `${key('click')} dig`, thumb: `${button('dig')} dig` },
  place: { icon: 'place', desk: `${key('right click')} place`, thumb: `${button('place')} place` },
  wings: { icon: 'wings', desk: `${key('Space')} open wings`, thumb: `${button('wings')} open wings` },
  dive: { icon: 'dive', desk: `hold ${key('Shift')} dive`, thumb: `hold ${button('dive')} dive` },
  fly: { icon: 'fly', desk: `${key('F')} fly`, thumb: `${button('more')} fly` },
  speed: { icon: 'fly', desk: `${key('-')}${key('=')} flight speed, hold ${key('Alt')} faster`, thumb: 'slide flight speed, top left' },
  heap: { icon: 'heap', desk: `${key('Q')} heap`, thumb: `${button('more')} heap` },
  brushes: { icon: 'brush', desk: `${key('Tab')} brushes`, thumb: `${button('more')} brushes` },
  water: { icon: 'water', desk: `${key('R')} water: ${key('click')} pour, ${key('right click')} drain, ${key('R')} again fill`, thumb: `${button('more')} water` },
  charge: { icon: 'charge', desk: `${key('G')} throw a charge`, thumb: `${button('more')} throw a charge` },
  set: { icon: 'set', desk: `${key('B')} set a charge`, thumb: `${button('more')} set a charge` },
  big: { icon: 'big', desk: `${key('M')} big charge`, thumb: `${button('more')} big charge` },
  hour: { icon: 'sun', desk: `${key('T')} next hour`, thumb: `${button('more')} next hour` },
};

/** The first minute's steps, in words. */
const STEPS: Partial<Record<Verb, { desk: string; thumb: string }>> = {
  dig: { desk: `dig a block ${key('click')}`, thumb: `dig a block ${button('dig')}` },
  place: { desk: `place one ${key('right click')}`, thumb: `place one ${button('place')}` },
  wings: { desk: `jump off a height, ${key('Space')} in the fall`, thumb: `jump off a height, ${button('jump')} in the fall` },
  dive: { desk: `on wings, hold ${key('Shift')} to dive`, thumb: `on wings, hold ${button('dive')} to dive` },
  charge: { desk: `throw a charge ${key('G')}`, thumb: `throw a charge from ${button('more')}` },
};

/** More, then a slot of its wheel: how a thumb does the rarer verbs. */
const more = (word: string) => `More → ${word}`;
/** The book's ways: under each heading a line each, its picture, its name and how it is done. */
const BOOK: readonly [string, readonly { verb?: Verb; icon: string; words: string; desk: string; thumb: string }[]][] = [
  ['Move', [
    { icon: 'jump', words: 'Jump', desk: key('Space'), thumb: 'Jump button' },
    { icon: 'jump', words: 'Run, swim fast', desk: `${key('W')}${key('W')} or hold ${key('Shift')}`, thumb: 'stick to the rim' },
    { verb: 'wings', icon: 'wings', words: 'Wings, in a fall', desk: key('Space'), thumb: 'Wings button' },
    { verb: 'dive', icon: 'dive', words: 'Dive, on wings', desk: `hold ${key('Shift')}`, thumb: 'hold Dive' },
    { verb: 'fly', icon: 'fly', words: 'Fly', desk: key('F'), thumb: more('Fly') },
    { verb: 'speed', icon: 'fly', words: 'Flight speed', desk: `${key('-')}${key('=')}, faster ${key('Alt')}`, thumb: 'slide it, top left' },
  ]],
  ['Build', [
    { verb: 'dig', icon: 'dig', words: 'Dig', desk: key('click'), thumb: 'Dig button' },
    { verb: 'place', icon: 'place', words: 'Place', desk: key('right click'), thumb: 'Place button' },
    { icon: 'place', words: 'Pick a block', desk: `${key('1')}–${key('9')} or ${key('wheel')}`, thumb: 'tap a cube' },
    { verb: 'heap', icon: 'heap', words: 'Heap', desk: key('Q'), thumb: more('Heap') },
    { verb: 'brushes', icon: 'brush', words: 'Brushes', desk: key('Tab'), thumb: more('Brush') },
    { verb: 'water', icon: 'water', words: 'Pour, drain; fill to a level', desk: `${key('R')}, again ${key('R')}`, thumb: more('Water') },
    { icon: 'water', words: 'Spring, drain: blocks that pour', desk: `${key('8')} ${key('9')}`, thumb: 'the last two cubes' },
  ]],
  ['Shape', [
    { verb: 'charge', icon: 'charge', words: 'Throw a charge', desk: key('G'), thumb: more('Throw') },
    { verb: 'set', icon: 'set', words: 'Set a charge', desk: key('B'), thumb: more('Set') },
    { verb: 'big', icon: 'big', words: 'Big charge', desk: key('M'), thumb: more('Big') },
    { verb: 'hour', icon: 'sun', words: 'Next hour', desk: key('T'), thumb: more('Hour') },
  ]],
];
const TOOLS =
  `${key('[')}${key(']')} pace · ${key('J')} still hour · ${key('N')} still water · ${key('U')} full size · ${key('V')} TAA · ${key('L')} levels · ` +
  `${key('O')} record · ${key('P')} hide all · brushes: ${key('X')} next, ${key('Z')} undo, ${key('Shift')}${key('Z')} redo, wheel size, ${key('Shift')} wheel strength`;

/** Where on the hour's arc a share of the day or night stands, in percent of the box. */
const arc = (t: number) => [50 - Math.cos(Math.PI * t) * 44, 74 - Math.sin(Math.PI * t) * 58] as const;

/**
 * Creates the game's few words and marks over the picture, each in a one-cell black outline: the
 * blocks as pixel cubes lit by the sky, the hour on an arc, a prompt under the
 * crosshair, the first minute's trail, flight's pace, and the book: everything there is to do, and
 * the settings. `choose` is called when a cube is tapped, `closed` when a click or a tap beside the
 * book closes it, and `pace` when a thumb slides flight's pace.
 */
export function create(strip: ImageData, choose: (kind: number) => void, closed: () => void, pace: (pace: number) => void) {
  const $ = <T extends HTMLElement = HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
  const bar = $('#hotbar');
  const start = $('#start');
  const book = $('#book');
  const tab = $<HTMLButtonElement>('#tab');
  const marks = $('#hud');
  const told = $('#told');
  const label = $('#label');
  const cue = $('#cue');
  const trail = $('#trail');
  const sky = $('#sky');
  const paces = $('#pace');
  const body = sky.querySelector<HTMLElement>('.body')!;
  const day = sky.querySelector('b')!;
  const cubes = KINDS.map((kind, n) => {
    const cube = document.createElement('canvas');
    cube.className = 'cube';
    cube.title = NAMES[n]!;
    cube.addEventListener('pointerdown', () => choose(kind));
    bar.append(cube);
    return cube;
  });
  /** The light the cubes were last drawn in, rounded so they redraw only when it changes enough to see. */
  let lit = '';
  const relight = (light: Light) => cubes.forEach((cube, n) => draw(cube, strip, KINDS[n]!, light));
  relight(lightOf([0.4, 0.8, 0.4], 0));

  const dots = Array.from({ length: DOTS }, (_, n) => {
    const dot = document.createElement('i');
    dot.className = 'dot';
    const [x, y] = arc(n / (DOTS - 1));
    dot.style.left = `${x}%`;
    dot.style.top = `${y}%`;
    sky.prepend(dot);
    return dot;
  });

  // Flight's pace: a step for each, those up to it lit, slid by a thumb along them
  const track = paces.querySelector<HTMLElement>('.track')!;
  track.innerHTML = '<i></i>'.repeat(PACES[1] - PACES[0] + 1);
  const steps = [...track.children] as HTMLElement[];
  const paceValue = paces.querySelector<HTMLElement>('.value')!;
  /** The pace as last shown, or undefined while it is hidden. */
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

  let touch = false;
  /** The book's pages, the ways and the settings' groups, and the tabs between them, on one board. */
  // Each part in the outline, not the book, whose shade the outline would darken to black
  book.innerHTML =
    '<div class="board"><nav class="ink">' +
    PAGES.map((page) => `<button type="button" data-page="${page}">${page}</button>`).join('') +
    '</nav><div class="ways"></div><div class="options"></div></div><p class="beside ink desk">click beside the book to play</p>';
  const ways = book.querySelector<HTMLElement>('.ways')!;
  const options = book.querySelector<HTMLElement>('.options')!;
  const tabs = [...book.querySelectorAll<HTMLButtonElement>('nav button')];
  const turn = (to: Page) => {
    ways.hidden = to !== 'ways';
    options.hidden = to === 'ways';
    for (const group of options.querySelectorAll<HTMLElement>('[data-group]')) group.hidden = group.dataset.group !== to;
    tabs.forEach((tab) => tab.setAttribute('aria-pressed', String(tab.dataset.page === to)));
    options.dispatchEvent(new Event('turn'));
  };
  tabs.forEach((tab) => tab.addEventListener('click', () => turn(tab.dataset.page as Page)));
  // The settings' cell grows with the screen past the HUD's, and their blocks' texels land on whole pixels
  const fit = () => {
    const vmin = Math.min(innerWidth, innerHeight);
    const unit = Math.max(Math.min(2, Math.max(1, vmin / 720)), vmin / 450);
    book.style.setProperty('--wide-u', `${unit}px`);
    book.style.setProperty('--wide-c', `${Math.max(1, Math.round(unit * 1.25 * devicePixelRatio)) / devicePixelRatio}px`);
  };
  fit();
  addEventListener('resize', fit);
  book.append(credit(() => cell() * 0.6));
  turn('ways');
  /** The untried verbs the book shows, as last drawn. */
  let drawn = '';
  const drawBook = (untried: readonly Verb[]) => {
    ways.innerHTML =
      BOOK.map(
        ([title, cards]) =>
          `<section><h3>${title}</h3><ul>${cards
            .map((card) => `<li class="${card.verb && untried.includes(card.verb) ? 'untried' : ''}"><i data-i="${card.icon}"></i><b>${card.words}</b><span>${touch ? card.thumb : card.desk}</span></li>`)
            .join('')}</ul></section>`,
      ).join('') + `<footer>${TOOLS}</footer>`;
    paint(ways);
  };
  const extend = (open: boolean, page?: Page) => {
    if (page) turn(page);
    book.hidden = !open;
    tab.setAttribute('aria-expanded', String(open));
    tab.querySelector('.word')!.textContent = open ? 'close' : 'help';
  };
  const toggle = () => extend(book.hidden !== false, 'ways');
  tab.addEventListener('click', () => {
    toggle();
    // The tab keeps no focus, or Space would press it in play
    tab.blur();
  });
  const esc = $<HTMLButtonElement>('#esc');
  esc.addEventListener('click', () => {
    extend(true, 'graphics');
    esc.blur();
  });
  // A press beside the pages closes the book, or anywhere on the ways
  book.addEventListener('pointerdown', (event) => {
    const target = event.target as Element;
    if (target !== book && (ways.hidden || !ways.contains(target))) return;
    extend(false);
    closed();
  });

  let quiet: ReturnType<typeof setTimeout> | undefined;
  let rested: ReturnType<typeof setTimeout> | undefined;
  /** The block placing puts down, and the brush while brushes are on, which the label names instead. */
  let block = '';
  let brush: string | undefined;
  const name = () => {
    label.textContent = brush ? `${brush} brush` : block;
  };
  /** What the prompt and the trail show, as last drawn. */
  let said = '';
  let walked = '';
  let hour = Number.NaN;
  paint(document);
  drawBook([]);

  return {
    /** Marks the cube of the kind that placing puts down, and names it under the bar. */
    select(kind: number) {
      cubes.forEach((cube, n) => cube.classList.toggle('chosen', KINDS[n] === kind));
      block = NAMES[KINDS.indexOf(kind as (typeof KINDS)[number])] ?? '';
      name();
      // The bar shows itself as the choice changes, then steps back
      bar.classList.remove('idle');
      clearTimeout(rested);
      rested = setTimeout(() => bar.classList.add('idle'), 2500);
    },
    /** Names the brush in hand under the bar while brushes are on, or the block again with `undefined`. */
    tool(named: string | undefined) {
      brush = named;
      name();
    },
    /** Shows a few words in the middle of the screen for a moment, as a day begins or a wisp is caught. */
    tell(words: string) {
      told.textContent = words;
      told.classList.add('shown');
      clearTimeout(quiet);
      quiet = setTimeout(() => told.classList.remove('shown'), 2600);
    },
    /** Hides the words and marks over the picture, as for a recording, or shows them again. */
    bare() {
      marks.hidden = !marks.hidden;
    },
    /** Opens the book on the ways, or closes it. */
    keys: toggle,
    /** The book's settings pages, for `options.create` to fill. */
    settings: options,
    /** Opens the book on a page, or closes it. */
    book: extend,
    /** Whether the book is open. */
    get reading() {
      return !book.hidden;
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
      paceValue.innerHTML = signed(paceWords(now));
    },
    /** Asks for a click or a touch until play starts. */
    playing(on: boolean) {
      start.classList.toggle('gone', on);
      book.classList.toggle('in-play', on);
    },
    /** Switches the HUD to thumbs: the touch controls' words, the book's ways by thumb. */
    touched() {
      touch = true;
      document.body.classList.add('touch');
      start.textContent = 'Touch to play';
      drawn = '-';
    },
    /**
     * Lights the cubes as the sky lights the world: `towards` the light, in the world, `yaw` the
     * view's turn, which sides of a cube face it, and `night` from 0 to 1.
     */
    light(towards: readonly number[], yaw: number, night: number) {
      const [x, y, z] = towards as [number, number, number];
      // The light as the view sees it: right, up and back towards the eye
      const seen = [x * Math.cos(yaw) - z * Math.sin(yaw), y, x * Math.sin(yaw) + z * Math.cos(yaw)];
      const key = [...seen, night * 2].map((v) => Math.round(v * 4)).join();
      if (key === lit) return;
      lit = key;
      relight(lightOf(seen, night));
      cubes[KINDS.indexOf(Kind.lamp)]!.classList.toggle('glowing', night > 0.5);
    },
    /** Moves the sun or the moon along the arc. */
    hour(now: number, days: number) {
      if (Math.abs(now - hour) < 0.05) return;
      hour = now;
      const daytime = now >= 6 && now < 18;
      const t = daytime ? (now - 6) / 12 : ((now - 18 + 24) % 24) / 12;
      const [x, y] = arc(t);
      body.style.left = `${x}%`;
      body.style.top = `${y}%`;
      if (body.dataset.i !== (daytime ? 'sun' : 'moon')) {
        body.dataset.i = daytime ? 'sun' : 'moon';
        paint(sky);
      }
      dots.forEach((dot, n) => dot.classList.toggle('ahead', n / (DOTS - 1) > t));
      day.textContent = `Day ${days}`;
    },
    /**
     * Shows this frame's hint: the prompt under the crosshair, or the trail with its current step,
     * and the book's untried verbs, counted on its tab once the trail is done.
     */
    hint(prompt: Verb | undefined, step: Verb | undefined, untried: readonly Verb[], finished: boolean) {
      // By thumb the button's own picture says it already
      const words = prompt ? (touch ? WAYS[prompt].thumb : `<i data-i="${WAYS[prompt].icon}"></i>${WAYS[prompt].desk}`) : '';
      if (prompt && words !== said) {
        cue.innerHTML = words;
        paint(cue);
      }
      if (prompt) said = words;
      cue.classList.toggle('gone', !prompt);
      const done = TRAIL.filter((verb) => !untried.includes(verb));
      const path = step ? `${step}:${done.join()}` : '';
      if (step && path !== walked) {
        walked = path;
        trail.innerHTML = TRAIL.map((verb) => {
          const now = verb === step;
          const state = now ? 'now' : done.includes(verb) ? 'done' : TRAIL.indexOf(verb) < TRAIL.indexOf(step) ? 'skipped' : '';
          const way = STEPS[verb]!;
          return `<li class="${state}">${now ? `<i data-i="${WAYS[verb].icon}"></i>` : ''}<span>${touch ? way.thumb : way.desk}</span></li>`;
        }).join('');
        paint(trail);
      }
      trail.classList.toggle('gone', !step);
      const listed = untried.join();
      if (listed !== drawn) {
        drawn = listed;
        drawBook(untried);
      }
      tab.querySelector('.count')!.textContent = finished && untried.length ? String(untried.length) : '';
    },
  };
}
