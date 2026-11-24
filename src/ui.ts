import { Kind } from './cells.ts';
import { TRAIL, type Verb } from './hints.ts';
import { paint } from './icons.ts';
import { COLORS } from './land.ts';

/** What keys 1 to 7 place, by kind. */
const NAMES = ['soil', 'stone', 'sand', 'moss', 'lamp', 'wood', 'leaf'];
const SIDE = 40;
/** The dots on the hour's arc. */
const DOTS = 9;

const key = (label: string) => `<b class="key">${label}</b>`;
const button = (icon: string) => `<b class="key"><i data-i="${icon}"></i></b>`;

/** How each verb is done, at a desk and by thumb, and the picture for it. */
const WAYS: Record<Verb, { icon: string; desk: string; thumb: string }> = {
  walk: { icon: 'jump', desk: `${key('W')}${key('A')}${key('S')}${key('D')} walk ${key('Space')} jump`, thumb: 'left thumb walks, drag to look' },
  dig: { icon: 'dig', desk: `${key('click')} dig`, thumb: `${button('dig')} dig` },
  place: { icon: 'place', desk: `${key('right click')} place`, thumb: `${button('place')} place` },
  wings: { icon: 'wings', desk: `${key('Space')} open wings`, thumb: `${button('wings')} open wings` },
  dive: { icon: 'dive', desk: `hold ${key('Shift')} dive`, thumb: `hold ${button('dive')} dive` },
  fly: { icon: 'fly', desk: `${key('F')} fly`, thumb: `${button('more')} fly` },
  speed: { icon: 'fly', desk: `${key('wheel')} flight speed, hold ${key('Alt')} faster`, thumb: '' },
  heap: { icon: 'heap', desk: `${key('Q')} heap`, thumb: `${button('more')} heap` },
  brushes: { icon: 'brush', desk: `${key('Tab')} brushes`, thumb: `${button('more')} brushes` },
  charge: { icon: 'charge', desk: `${key('G')} throw a charge`, thumb: `${button('more')} throw a charge` },
  set: { icon: 'set', desk: `${key('B')} set a charge`, thumb: `${button('more')} set a charge` },
  big: { icon: 'big', desk: `${key('M')} big charge`, thumb: `${button('more')} big charge` },
  spring: { icon: 'spring', desk: `${key('R')} spring`, thumb: `${button('more')} spring` },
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

/** The book's pages: each card a picture, its words and how it is done. */
const BOOK: readonly [string, readonly { verb?: Verb; icon: string; words: string; desk: string; thumb: string }[]][] = [
  ['Move', [
    { icon: 'jump', words: 'jump', desk: key('Space'), thumb: button('jump') },
    { verb: 'wings', icon: 'wings', words: 'wings, in a fall', desk: key('Space'), thumb: button('jump') },
    { verb: 'dive', icon: 'dive', words: 'dive, on wings', desk: `hold ${key('Shift')}`, thumb: `hold ${button('dive')}` },
    { verb: 'fly', icon: 'fly', words: 'fly', desk: key('F'), thumb: button('more') },
    { verb: 'speed', icon: 'fly', words: 'flight speed', desk: `${key('wheel')} ${key('Alt')}`, thumb: '' },
  ]],
  ['Build', [
    { verb: 'dig', icon: 'dig', words: 'dig', desk: key('click'), thumb: button('dig') },
    { verb: 'place', icon: 'place', words: 'place', desk: key('right click'), thumb: button('place') },
    { icon: 'place', words: 'block', desk: `${key('1')}–${key('7')}`, thumb: 'tap a cube' },
    { verb: 'heap', icon: 'heap', words: 'heap', desk: key('Q'), thumb: button('more') },
    { verb: 'brushes', icon: 'brush', words: 'brushes', desk: key('Tab'), thumb: button('more') },
  ]],
  ['Shape', [
    { verb: 'charge', icon: 'charge', words: 'throw a charge', desk: key('G'), thumb: button('more') },
    { verb: 'set', icon: 'set', words: 'set a charge', desk: key('B'), thumb: button('more') },
    { verb: 'big', icon: 'big', words: 'big charge', desk: key('M'), thumb: button('more') },
    { verb: 'spring', icon: 'spring', words: 'spring', desk: key('R'), thumb: button('more') },
    { verb: 'hour', icon: 'sun', words: 'next hour', desk: key('T'), thumb: button('more') },
  ]],
];
const TOOLS =
  `${key('[')}${key(']')} pace · ${key('J')} still hour · ${key('N')} still water · ${key('U')} full size · ${key('V')} TAA · ${key('L')} levels · ` +
  `${key('O')} record · ${key('P')} hide all · brushes: ${key('X')} next, ${key('Z')} undo, ${key('Shift')}${key('Z')} redo, wheel size, ${key('Shift')} wheel strength`;

/** A linear colour, brightened as the world's daylight shows it, as a CSS colour. */
function css(kind: number, light: number) {
  const { x, y, z } = COLORS[kind]!;
  const encode = (c: number) => {
    const v = Math.min(1, c * light);
    return Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055));
  };
  return [encode(x), encode(y), encode(z)];
}

/** Where on the hour's arc a share of the day or night stands, in percent of the box. */
const arc = (t: number) => [50 - Math.cos(Math.PI * t) * 44, 74 - Math.sin(Math.PI * t) * 58] as const;

/**
 * Creates the game's few words and marks over the picture, each in a one-cell black outline: the
 * blocks as cubes drawn from the faces' own patterns, the hour on an arc, a prompt under the
 * crosshair, the first minute's trail, and the book of everything there is to do. `choose` is
 * called when a cube is tapped.
 */
export async function create(patterns: readonly ImageBitmap[], choose: (kind: number) => void) {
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
  const body = sky.querySelector<HTMLElement>('.body')!;
  const day = sky.querySelector('b')!;
  const canvas = new OffscreenCanvas(SIDE, SIDE);
  const context = canvas.getContext('2d', { willReadFrequently: true })!;

  const wood = css(Kind.wood, 3);
  const cubes = await Promise.all(
    NAMES.map(async (name, n) => {
      const kind = n + Kind.soil;
      context.drawImage(patterns[kind]!, 0, 0, SIDE, SIDE);
      const image = context.getImageData(0, 0, SIDE, SIDE);
      const tint = css(kind, kind === Kind.lamp ? 1.4 : 3);
      for (let at = 0; at < image.data.length; at += 4) {
        const detail = Math.max(0.35, 1 + ((image.data[at]! / 255) * 2 - 1) * 1.6);
        const glass = kind === Kind.lamp ? image.data[at + 1]! / 255 : 1;
        for (let c = 0; c < 3; c++) {
          image.data[at + c] = (tint[c]! * glass + wood[c]! * (1 - glass)) * detail;
        }
      }
      context.putImageData(image, 0, 0);
      const cube = document.createElement('div');
      cube.className = 'cube';
      cube.title = name;
      cube.style.setProperty('--tile', `url(${URL.createObjectURL(await canvas.convertToBlob())})`);
      cube.innerHTML = '<span class="t"></span><span class="f"></span><span class="r"></span>';
      cube.addEventListener('pointerdown', () => choose(kind));
      bar.append(cube);
      return cube;
    }),
  );

  const dots = Array.from({ length: DOTS }, (_, n) => {
    const dot = document.createElement('i');
    dot.className = 'dot';
    const [x, y] = arc(n / (DOTS - 1));
    dot.style.left = `${x}%`;
    dot.style.top = `${y}%`;
    sky.prepend(dot);
    return dot;
  });

  let touch = false;
  /** The untried verbs the book shows, as last drawn. */
  let drawn = '';
  const drawBook = (untried: readonly Verb[]) => {
    book.innerHTML =
      BOOK.map(
        ([title, cards]) =>
          `<section><h3>${title}</h3>${cards
            .filter((card) => !touch || card.thumb !== '')
            .map((card) => `<figure class="${card.verb && untried.includes(card.verb) ? 'untried' : ''}"><i data-i="${card.icon}"></i>${card.words}<span>${touch ? card.thumb : card.desk}</span></figure>`)
            .join('')}</section>`,
      ).join('') + `<footer>${TOOLS}</footer>`;
    paint(book);
  };
  const extend = (open: boolean) => {
    book.hidden = !open;
    tab.setAttribute('aria-expanded', String(open));
  };
  const toggle = () => extend(book.hidden !== false);
  tab.addEventListener('click', () => {
    toggle();
    // The tab keeps no focus, or Space would press it in play
    tab.blur();
  });
  book.addEventListener('pointerdown', () => extend(false));

  let quiet: ReturnType<typeof setTimeout> | undefined;
  let rested: ReturnType<typeof setTimeout> | undefined;
  let named: ReturnType<typeof setTimeout> | undefined;
  /** What the prompt and the trail show, as last drawn. */
  let said = '';
  let walked = '';
  let hour = Number.NaN;
  paint(document);
  drawBook([]);

  return {
    /** Marks the cube of the kind that placing puts down, and names it for a moment. */
    select(kind: number) {
      cubes.forEach((cube, n) => cube.classList.toggle('chosen', n + Kind.soil === kind));
      label.textContent = NAMES[kind - Kind.soil] ?? '';
      label.classList.remove('gone');
      clearTimeout(named);
      named = setTimeout(() => label.classList.add('gone'), 1500);
      // The bar shows itself as the choice changes, then steps back
      bar.classList.remove('idle');
      clearTimeout(rested);
      rested = setTimeout(() => bar.classList.add('idle'), 2500);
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
    /** Opens the book, or closes it. */
    keys: toggle,
    /** Asks for a click or a touch until play starts. */
    playing(on: boolean) {
      start.classList.toggle('gone', on);
    },
    /** Switches the HUD to thumbs: the touch controls' words, the book's ways by thumb. */
    touched() {
      touch = true;
      document.body.classList.add('touch');
      start.textContent = 'Touch to play';
      drawn = '-';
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
      tab.querySelector('span')!.textContent = finished && untried.length ? String(untried.length) : '';
    },
  };
}
