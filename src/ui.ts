import { Kind } from './cells.ts';
import { cell, credit } from './credit.ts';
import { draw, KINDS, lightOf, NAMES, type Light } from './cubes.ts';
import { TRAIL, type Verb } from './hints.ts';
import { paint, signed } from './icons.ts';
import { PACES, paceAt, paceWords } from './player.ts';
import { BRUSH_NAMES, shapesLand, toolOf } from './tools.ts';

/** The dots on the hour's arc. */
const DOTS = 9;

/**
 * The letters the HUD's font draws like others, Z like 2, S like 5, O like 0 or D, X like H and Q
 * like O, redrawn for key caps on the font's own grid of half pixels, 8 by 10, each row's runs one
 * rectangle of a path.
 */
const GLYPHS: Record<string, string> = Object.fromEntries(
  Object.entries({
    Z: '########/########/.....###/....###./...###../..###.../.###..../###...../########/########',
    S: '.######./########/##....##/###...../.######./.######./.....###/##....##/########/.######.',
    O: '..####../.######./###..###/##....##/##....##/##....##/##....##/###..###/.######./..####..',
    X: '##....##/###..###/.##..##./..####../...##.../...##.../..####../.##..##./###..###/##....##',
    Q: '..####../.######./###..###/##....##/##....##/##....##/##.##.##/###.####/.######./..####.#',
  }).map(([letter, rows]) => {
    const runs = rows.split('/').flatMap((row, y) => [...row.matchAll(/#+/g)].map((run) => `M${run.index} ${y}h${run[0].length}v1h-${run[0].length}z`));
    return [letter, `<svg viewBox="0 0 8 10" aria-hidden="true"><path d="${runs.join('')}"/></svg>`];
  }),
);
const key = (label: string) => (GLYPHS[label] ? `<b class="key" data-key="${label}">${GLYPHS[label]}</b>` : `<b class="key">${label}</b>`);
const button = (icon: string) => `<b class="key"><i data-i="${icon}"></i></b>`;

/** The book's pages, by their tabs: the ways, then the settings' groups. */
const PAGES = ['ways', 'graphics', 'controls', 'other'] as const;
type Page = (typeof PAGES)[number];

/** Which side the stick stands on, which the thumb's words name. */
type Side = 'left' | 'right';

/** How each verb is done, at a desk and by thumb, and the picture for it. */
const WAYS: Record<Verb, { icon: string; desk: string; thumb: string | ((side: Side) => string) }> = {
  walk: { icon: 'jump', desk: `${key('W')}${key('A')}${key('S')}${key('D')} walk ${key('W')}${key('W')} run ${key('Space')} jump`, thumb: (side) => `${side} thumb walks, to the rim runs` },
  dig: { icon: 'dig', desk: `${key('click')} dig`, thumb: `${button('dig')} dig` },
  place: { icon: 'place', desk: `${key('right click')} place`, thumb: `${button('place')} place` },
  wings: { icon: 'wings', desk: `${key('Space')} open wings`, thumb: `${button('wings')} open wings` },
  dive: { icon: 'dive', desk: `hold ${key('Shift')} dive`, thumb: `hold ${button('dive')} dive` },
  fly: { icon: 'fly', desk: `${key('F')} fly`, thumb: `${button('more')} fly` },
  speed: { icon: 'fly', desk: `${key('-')}${key('=')} flight speed, hold ${key('Alt')} faster`, thumb: 'slide flight speed, top left' },
  heap: { icon: 'heap', desk: `${key('Q')} heap`, thumb: `${button('more')} heap` },
  brushes: { icon: 'brush', desk: `${key('Tab')} brushes`, thumb: `${button('more')} brushes` },
  water: { icon: 'water', desk: `${key('R')} water: ${key('click')} drain, ${key('right click')} pour, ${key('R')} again fill`, thumb: `${button('more')} water` },
  charge: { icon: 'charge', desk: `${key('G')} throw a charge`, thumb: `${button('more')} throw a charge` },
  set: { icon: 'set', desk: `${key('B')} set a charge`, thumb: `${button('more')} set a charge` },
  big: { icon: 'big', desk: `${key('M')} big charge`, thumb: `${button('more')} big charge` },
  hour: { icon: 'sun', desk: `${key('T')} skip to the next time of day`, thumb: `${button('more')} skip to the next time of day` },
};

/** The first minute's steps, in words. */
const STEPS: Partial<Record<Verb, { desk: string; thumb: string }>> = {
  dig: { desk: `dig a block ${key('click')}`, thumb: `dig a block ${button('dig')}` },
  place: { desk: `place one ${key('right click')}`, thumb: `place one ${button('place')}` },
  wings: { desk: `jump off a height, ${key('Space')} in the fall`, thumb: `jump off a height, ${button('wings')} in the fall` },
  dive: { desk: `on wings, hold ${key('Shift')} to dive`, thumb: `on wings, hold ${button('dive')} to dive` },
  charge: { desk: `throw a charge ${key('G')}`, thumb: `throw a charge from ${button('more')}` },
};

/** More, then a slot of its wheel: how a thumb does the rarer verbs. */
const more = (word: string) => `More → ${word}`;
/** A tool's two strokes, as its buttons name them. */
const strokes = (name: string) => [toolOf(name).first, toolOf(name).second].flatMap((stroke) => stroke?.word ?? []).join(' / ');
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
    { verb: 'brushes', icon: 'brush', words: 'Brushes', desk: `${key('Tab')}, then ${key('1')}–${key(String(BRUSH_NAMES.length))}`, thumb: `${more('Brush')}: ${strokes('sphere')}; tap a brush; More → Smaller, Bigger, Strength` },
    { verb: 'water', icon: 'water', words: 'Pour, drain; fill to a level', desk: `${key('R')}, again ${key('R')}`, thumb: `${more('Water')}: ${strokes('water')}; ${more('Fill')}: ${strokes('fill')}` },
    { icon: 'water', words: 'Spring, drain: blocks that pour', desk: `${key('8')} ${key('9')}`, thumb: 'the last two cubes' },
  ]],
  ['Shape', [
    { verb: 'charge', icon: 'charge', words: 'Throw a charge', desk: key('G'), thumb: more('Throw') },
    { verb: 'set', icon: 'set', words: 'Set a charge', desk: key('B'), thumb: more('Set') },
    { verb: 'big', icon: 'big', words: 'Big charge', desk: key('M'), thumb: more('Big') },
    { verb: 'hour', icon: 'sun', words: 'Skip to dawn, noon, evening, night', desk: key('T'), thumb: more('Skip') },
  ]],
];
const EXTRAS =
  `${key('[')}${key(']')} time speed · ${key('J')} still hour · ${key('N')} still water · ${key('U')} full size · ${key('V')} TAA · ${key('L')} levels · ` +
  `${key('O')} record · ${key('P')} hide all · brushes: ${key('X')} next, ${key('Z')} undo, ${key('Shift')}${key('Z')} redo, wheel or ${key(',')}${key('.')} size, ${key('Shift')} with them strength`;

/**
 * How a brush's strokes are done, the block a sphere's adding lays, and how to pick another brush
 * or leave them, at a desk or by thumb, as the tool line under its name says.
 */
const howOf = (named: string, touch: boolean, laid = 'the block picked') => {
  const tool = toolOf(named);
  const lays = named === 'sphere' ? ` ${laid.toLowerCase()}` : '';
  if (touch) return [...(lays ? [`Add lays${lays}`] : []), 'tap a brush', named === 'fill' ? 'More → Blocks' : 'More → Smaller, Bigger, Strength, Blocks'].join(' · ');
  const strokes = [tool.first, tool.second].flatMap((stroke, n) => (stroke ? `${key(n ? 'right click' : 'click')} ${stroke.word.toLowerCase()}${n ? lays : ''}` : []));
  const undo = shapesLand(named) ? [`${key('Z')} undo`] : [];
  return [...strokes, ...undo, `${key('1')}–${key(String(BRUSH_NAMES.length))} brush`, `${key('Tab')} blocks`].join(' · ');
};

/** Every line a desk shows of how to do a thing: the prompts, the trail, the book and each brush's tool line, which a test holds to the keys the page binds. */
export const deskLines = () => [
  ...Object.values(WAYS).map((way) => way.desk),
  ...Object.values(STEPS).map((step) => step!.desk),
  ...BOOK.flatMap(([, cards]) => cards.map((card) => card.desk)),
  EXTRAS,
  ...BRUSH_NAMES.map((named) => howOf(named, false)),
];

/** Where on the hour's arc a share of the day or night stands, in percent of the box. */
const arc = (t: number) => [50 - Math.cos(Math.PI * t) * 44, 74 - Math.sin(Math.PI * t) * 58] as const;

/** What the HUD tells the game of: a tapped cube, a slid pace, and the book opening and closing. */
export interface Heard {
  choose(kind: number): void;
  /** A brush's tile picked, while brushes are on. */
  pick(brush: string): void;
  pace(pace: number): void;
  /** The book opened, and the game should let go of what it holds. */
  opened(): void;
  /** The book closed, by a gesture that may take the pointer back into play if `gesture`. */
  closed(gesture: boolean): void;
}

/**
 * Creates the game's few words and marks over the picture, each in a one-cell black outline: the
 * blocks as pixel cubes lit by the sky, the hour on an arc, a prompt under the crosshair, the
 * first minute's trail, flight's pace, the tool in hand and what it does, and the book: everything
 * there is to do, and the settings. The book opens and closes one way, which `heard` hears.
 */
export function create(strip: ImageData, heard: Heard) {
  const { choose, pick, pace } = heard;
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
  // While brushes are on the bar holds a tile for each brush in place of the cubes, numbered for its key
  const tiles = BRUSH_NAMES.map((named, n) => {
    const tile = document.createElement('b');
    tile.className = 'tile';
    tile.title = toolOf(named).name;
    tile.innerHTML = `<i data-i="${toolOf(named).icon}"></i><span>${n + 1}</span>`;
    tile.addEventListener('pointerdown', () => pick(named));
    bar.append(tile);
    return tile;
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
  let side: Side = 'left';
  /** The book's pages, the ways and the settings' groups, the tabs between them and Close, on one board. */
  // Each part in the outline, not the book, whose shade the outline would darken to black
  book.innerHTML =
    '<div class="board"><nav class="ink"><span></span><div class="tabs">' +
    PAGES.map((page) => `<button type="button" data-page="${page}">${page}</button>`).join('') +
    '</div><button type="button" class="shut"><i data-i="cancel"></i>close</button></nav><div class="ways"></div><div class="options"></div></div><p class="beside ink desk">click beside the book to play</p>';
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
   * go of what it holds, then shows the page, so its foot can tell of a line it can see, and
   * focuses its tab; shut, it gives the focus back and tells the game, which a `gesture` may take
   * back into play.
   */
  const extend = (open: boolean, to?: Page, gesture = false) => {
    const was = !book.hidden;
    if (open) {
      if (!was) heard.opened();
      book.hidden = false;
      turn(to ?? page);
      tabOf(page).focus({ preventScroll: true });
    } else {
      if (book.contains(document.activeElement)) (document.activeElement as HTMLElement).blur();
      book.hidden = true;
    }
    tab.setAttribute('aria-expanded', String(open));
    if (was && !open) heard.closed(gesture);
  };
  tab.addEventListener('click', () => {
    extend(book.hidden !== false, 'ways', true);
    // The tab keeps no focus, or Space would press it in play
    if (book.hidden) tab.blur();
  });
  const esc = $<HTMLButtonElement>('#esc');
  esc.addEventListener('click', () => extend(true, 'graphics'));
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
  /** The book's focusable controls in order, those shown, a radio group's chosen alone as the browser's Tab would. */
  const focusable = () => [...book.querySelectorAll<HTMLElement>('button, a[href]')].filter((element) => element.tabIndex >= 0 && element.offsetParent !== null && !(element as HTMLButtonElement).disabled);

  let quiet: ReturnType<typeof setTimeout> | undefined;
  let rested: ReturnType<typeof setTimeout> | undefined;
  /** The block placing puts down, and the brush while brushes are on, which the label names instead. */
  let block = '';
  let brush: string | undefined;
  const name = () => {
    if (brush) label.innerHTML = held;
    else label.textContent = block;
  };
  /** What the prompt and the trail show, as last drawn. */
  let said = '';
  let walked = '';
  let hour = Number.NaN;
  /** The tool line as last drawn. */
  let held = '';
  paint(document);
  drawBook([], false);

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
    /**
     * Names the brush in hand over the bar while brushes are on, with `result`, what it would do
     * where the eye lands, beside it, and under them its two strokes and the way back to blocks;
     * or the block again with `undefined`.
     */
    tool(named: string | undefined, result = '') {
      const tool = named ? toolOf(named) : undefined;
      const html = tool ? `<span class="tool">${tool.name} brush${result ? ` · <span class="result">${result}</span>` : ''}</span><span class="how">${howOf(named!, touch, block)}</span>` : '';
      if (named === brush && html === held) return;
      bar.classList.toggle('brushing', named !== undefined);
      tiles.forEach((tile, n) => tile.classList.toggle('chosen', BRUSH_NAMES[n] === named));
      brush = named;
      held = html;
      name();
    },
    /** Shows a few words in the middle of the screen for a moment, as a day begins. */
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
    /** Whether the words and marks over the picture are hidden. */
    get bared() {
      return marks.hidden;
    },
    /** The book's settings pages, for `options.create` to fill. */
    settings: options,
    /** Opens the book on a page, or on the one it shows, or closes it, by a gesture if `gesture`. */
    book: extend,
    /**
     * A key while the book is open, which goes to the book alone: Esc closes it, H too and back into
     * play, Tab steps round its controls and never out of them, and Left and Right turn its tabs.
     */
    key(event: KeyboardEvent) {
      if (event.repeat && (event.code === 'Escape' || event.code === 'KeyH')) return;
      if (event.code === 'Escape') return extend(false);
      if (event.code === 'KeyH') return extend(false, undefined, true);
      const at = document.activeElement as HTMLElement | null;
      if (event.code === 'Tab') {
        event.preventDefault();
        const all = focusable();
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
    /** Names the stick's side in the thumbs' words. */
    hand(to: Side) {
      if (to === side) return;
      side = to;
      said = '';
    },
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
      // The prompt, the trail and the book drawn for a desk are drawn again by thumb
      drawn = '-';
      said = '';
      walked = '';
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
      const way = prompt && WAYS[prompt];
      const words = way ? (touch ? (typeof way.thumb === 'function' ? way.thumb(side) : way.thumb) : `<i data-i="${way.icon}"></i>${way.desk}`) : '';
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
      // Once the trail is done, the book counts the moves not tried yet
      const listed = `${finished}:${untried.join()}`;
      if (listed !== drawn) {
        drawn = listed;
        drawBook(untried, finished);
      }
    },
  };
}
