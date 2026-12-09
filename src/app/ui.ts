import { METAL_PRESETS, STAIN_PRESETS } from '../world/stain.ts';
import { Kind } from '../world/cells.ts';
import { credit } from './credit.ts';
import { draw, kindName, lightOf, PALETTES, type Light, type PaletteKind } from './cubes.ts';
import { TRAIL, type Verb } from './hints.ts';
import { paint } from './icons.ts';
import { PACES, paceAt, paceWords } from '../sim/player.ts';
import { BRUSH_NAMES, sentence, shapesLand, toolOf } from '../tools/tools.ts';
import { dev } from './dev.ts';

const PAGES = ['ways', 'graphics', 'controls'] as const;
type Page = (typeof PAGES)[number];
const TABS: Record<Page, string> = { ways: 'How to play', graphics: 'Graphics', controls: 'Controls' };
type Side = 'left' | 'right';

const key = (label: string) => `<b class="key">${label}</b>`;
const button = (icon: string) => `<b class="key"><i data-i="${icon}"></i></b>`;
const chip = (icon: string, word: string) => `<b class="key chip"><i data-i="${icon}"></i><span>${word}</span></b>`;
const MICE: Record<string, string> = { click: 'mouse-l', 'right click': 'mouse-r' };

const caps = (root: ParentNode) => {
  for (const cap of root.querySelectorAll<HTMLElement>('.key:not(.chip)')) {
    const label = cap.textContent!;
    const mouse = MICE[label];
    if (!mouse) continue;
    cap.classList.add('glyph');
    cap.setAttribute('role', 'img');
    cap.setAttribute('aria-label', label);
    cap.innerHTML = `<i data-i="${mouse}"></i>`;
  }
};

const WAYS: Record<Verb, { icon: string; desk: string; thumb: string | ((side: Side) => string) }> = {
  walk: {
    icon: 'jump',
    desk: `${key('W')}${key('A')}${key('S')}${key('D')} walk · double-tap ${key('W')} to run · ${key('Space')} jump`,
    thumb: (side) => `Drag on the ${side} to walk · drag far to run`,
  },
  dig: { icon: 'dig', desk: `${key('click')} dig`, thumb: `${button('dig')} dig` },
  place: { icon: 'place', desk: `${key('right click')} place`, thumb: `${button('place')} place` },
  wings: { icon: 'wings', desk: `${key('Space')} to glide`, thumb: `${button('wings')} to glide` },
  dive: { icon: 'dive', desk: `hold ${key('Shift')} dive`, thumb: `hold ${button('dive')} dive` },
  fly: { icon: 'fly', desk: `${key('F')} fly`, thumb: `${button('more')} fly` },
  speed: { icon: 'fly', desk: `${key('-')}${key('=')} flight speed, hold ${key('Alt')} faster`, thumb: 'slide flight speed, top left' },
  brushes: { icon: 'brush', desk: `${key('Tab')} brushes`, thumb: `${button('more')} brushes` },
  water: {
    icon: 'water',
    desk: `${key('R')} water: ${key('click')} drain, ${key('right click')} pour, ${key('R')} again fill`,
    thumb: `${button('more')} water`,
  },
  charge: { icon: 'charge', desk: `${key('G')} throw a bomb`, thumb: `${button('more')} throw a bomb` },
  set: { icon: 'set', desk: `${key('B')} plant a bomb`, thumb: `${button('more')} plant a bomb` },
  big: { icon: 'big', desk: `${key('M')} big bomb`, thumb: `${button('more')} big bomb` },
  hour: { icon: 'sun', desk: `${key('T')} skip to the next time of day`, thumb: `${button('more')} skip to the next time of day` },
};

const STEPS: Partial<Record<Verb, { desk: string; thumb: string }>> = {
  dig: { desk: `look down and ${key('click')} to dig`, thumb: `look down and tap ${button('dig')} to dig` },
  place: { desk: `place one ${key('right click')}`, thumb: `place one ${button('place')}` },
  wings: { desk: `jump off a height, then ${key('Space')} to glide`, thumb: `jump off a height, then ${button('wings')} to glide` },
  dive: { desk: `on wings, hold ${key('Shift')} to dive`, thumb: `on wings, hold ${button('dive')} to dive` },
  charge: { desk: `throw a bomb ${key('G')}`, thumb: `throw a bomb from ${button('more')}` },
};

const more = (word: string) => `${chip('more', 'More')} → ${word}`;
const strokes = (name: string) =>
  [toolOf(name).first, toolOf(name).second].flatMap((stroke) => stroke?.short ?? stroke?.word ?? []).join(' / ');

// Omit the touch binding for desktop-only controls
const BOOK: readonly [
  string,
  readonly { verb?: Verb; icon: string; words: string; desk: string; thumb?: string | ((side: Side) => string) }[],
][] = [
  [
    'Move',
    [
      { icon: 'stick', words: 'Walk', desk: `${key('W')}${key('A')}${key('S')}${key('D')}`, thumb: (side) => `drag on the ${side}` },
      { icon: 'eye', words: 'Look', desk: 'mouse', thumb: (side) => `drag on the ${side === 'left' ? 'right' : 'left'}` },
      { icon: 'jump', words: 'Jump', desk: key('Space'), thumb: chip('jump', 'Jump') },
      { icon: 'run', words: 'Run', desk: `double-tap ${key('W')} or hold ${key('Shift')}`, thumb: 'drag the stick far' },
      {
        verb: 'wings',
        icon: 'wings',
        words: 'Glide / fold wings',
        desk: `${key('Space')} in air`,
        thumb: `jump off a height, then ${chip('wings', 'Wings')}`,
      },
      {
        verb: 'dive',
        icon: 'dive',
        words: 'Dive or airbrake while gliding',
        desk: `hold ${key('Shift')} dive, ${key('S')} flare`,
        thumb: `hold ${chip('dive', 'Dive')}`,
      },
      { verb: 'fly', icon: 'fly', words: 'Fly', desk: key('F'), thumb: more('Fly') },
    ],
  ],
  [
    'Build',
    [
      { verb: 'dig', icon: 'dig', words: 'Dig', desk: key('click'), thumb: chip('dig', 'Dig') },
      { verb: 'place', icon: 'place', words: 'Place', desk: key('right click'), thumb: chip('place', 'Place') },
      {
        icon: 'hand',
        words: 'Choose a block',
        desk: `${key('1')}–${key('9')}, ${key('wheel')}, or ${key('Q')} to pick`,
        thumb: 'tap a cube',
      },
      {
        icon: 'flip',
        words: 'Palette & finishes',
        desk: `${key('C')} palette, ${key('Shift')}${key('C')} tint or metal`,
        thumb: 'tap Land / Studio or a swatch',
      },
    ],
  ],
  [
    'More to try',
    [
      {
        verb: 'speed',
        icon: 'gauge',
        words: 'Flight speed',
        desk: `${key('-')}${key('=')}, hold ${key('Alt')} for a burst`,
        thumb: 'the slider, top left',
      },
      {
        verb: 'brushes',
        icon: 'brush',
        words: 'Shape the land with brushes',
        desk: `${key('Tab')}, then ${key('1')}–${key(String(BRUSH_NAMES.length))}`,
        thumb: `${more('Brush')}, then tap a brush`,
      },
      {
        verb: 'water',
        icon: 'water',
        words: 'Pour and drain water',
        desk: `${key('R')}, then ${key('right click')} pour, ${key('click')} drain`,
        thumb: `${more('Water')}: ${strokes('water')}`,
      },
      { icon: 'level', words: 'Fill a hollow up to a level', desk: `${key('R')} twice`, thumb: `${more('Fill')}: ${strokes('fill')}` },
      {
        icon: 'drop',
        words: 'Springs and drains, blocks that keep pouring or draining',
        desk: `${key('8')} ${key('9')}`,
        thumb: 'the last two cubes',
      },
      { verb: 'charge', icon: 'charge', words: 'Throw a bomb', desk: key('G'), thumb: more('Throw') },
      { verb: 'set', icon: 'set', words: 'Plant a bomb', desk: key('B'), thumb: more('Plant') },
      { verb: 'big', icon: 'big', words: 'Big bomb', desk: key('M'), thumb: more('Big') },
      { verb: 'hour', icon: 'sun', words: 'Skip ahead to dawn, noon, evening or night', desk: key('T'), thumb: more('Skip') },
      { icon: 'unseen', words: 'Hide the HUD', desk: key('P'), thumb: `2-finger tap, or ${more('Hide')}` },
    ],
  ],
];
const EXTRAS =
  `${key('[')}${key(']')} time speed · ${key('J')} still hour · ${key('N')} still water · ${key('U')} full size · ${key('V')} TAA · ${key('L')} levels · ` +
  `${key('O')} record · brushes: ${key('X')} next, ${key(',')}${key('.')} size, ${key('Shift')} with them strength`;

const howOf = (named: string, touch: boolean, laid = 'the block picked') => {
  const tool = toolOf(named);
  const lays = named === 'sphere' ? ` ${laid.toLowerCase()}` : '';
  if (touch)
    return [...(lays ? [`Add lays${lays}`] : []), 'tap a brush', named === 'fill' ? 'More → Block' : 'More → Size, Power, Block'].join(
      ' · ',
    );
  const strokes = [tool.first, tool.second].flatMap((stroke, n) =>
    stroke ? `${key(n ? 'right click' : 'click')} ${stroke.word.toLowerCase()}${n ? lays : ''}` : [],
  );
  const undo = shapesLand(named) ? [`${key('Z')} undo, ${key('Shift')}${key('Z')} redo`] : [];
  return [...strokes, ...undo, `${key('wheel')} size`, `${key('1')}–${key(String(BRUSH_NAMES.length))} brush`, `${key('Tab')} blocks`].join(
    ' · ',
  );
};

export const deskLines = () => [
  ...Object.values(WAYS).map((way) => way.desk),
  ...Object.values(STEPS).map((step) => step!.desk),
  ...BOOK.flatMap(([, cards]) => cards.map((card) => card.desk)),
  EXTRAS,
  ...BRUSH_NAMES.map((named) => howOf(named, false)),
];

const DOTS = 9;
const arc = (t: number) => [50 - Math.cos(Math.PI * t) * 44, 74 - Math.sin(Math.PI * t) * 58] as const;

export interface Heard {
  choose(kind: number): void;
  palette?(index?: number): void;
  stain?(index: number): void;
  metal?(index: number): void;
  pick(brush: string): void;
  pace(pace: number): void;
  opened(): void;
  // A closing gesture can return pointer lock to the canvas
  closed(gesture: boolean): void;
}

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

  let activePalette = 0;
  let activeStain = 0;
  let activeMetal = 0;
  let currentKind: number = PALETTES[0].kinds[0];
  let lastLight: Light = lightOf([0.4, 0.8, 0.4], 0);
  let lastNight = 0;
  const active = () => PALETTES[activePalette]!;
  const blockName = (kind: number) =>
    kind === Kind.stained
      ? `${STAIN_PRESETS[activeStain]!.name.toLowerCase()} stained glass`
      : kind === Kind.gold
        ? `${METAL_PRESETS[activeMetal]!.name.toLowerCase()} block`
        : kindName(kind);
  let block = '';
  let brush: string | undefined;
  let held = '';
  const name = () => {
    if (brush) label.innerHTML = held;
    else label.textContent = sentence(block);
  };
  // The hotbar fades while left alone
  let rested: ReturnType<typeof setTimeout> | undefined;
  const wake = () => {
    bar.classList.remove('idle');
    clearTimeout(rested);
    rested = setTimeout(() => bar.classList.add('idle'), 2500);
  };

  const head = document.createElement('div');
  head.className = 'bar-head';

  const palGroup = document.createElement('div');
  palGroup.className = 'palettes';
  const palButtons = PALETTES.map((p, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = idx === 0 ? 'pal on' : 'pal';
    btn.textContent = p.name;
    btn.addEventListener('pointerdown', (event) => {
      event.preventDefault();
      event.stopPropagation();
      heard.palette?.(idx);
    });
    palGroup.append(btn);
    return btn;
  });

  const palKey = document.createElement('span');
  palKey.className = 'pal-key';
  palKey.textContent = 'C';
  palGroup.append(palKey);
  head.append(palGroup);

  const swatchGroup = document.createElement('div');
  swatchGroup.className = 'swatches';
  swatchGroup.hidden = true;
  const swatchButtons = STAIN_PRESETS.map((preset, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = idx === 0 ? 'swatch on' : 'swatch';
    if (preset.prism) btn.classList.add('prism');
    else btn.style.setProperty('--c', preset.hex);
    btn.title = preset.name;
    btn.setAttribute('aria-label', `${preset.name} stained glass`);
    btn.addEventListener('pointerdown', (event) => {
      event.preventDefault();
      event.stopPropagation();
      heard.stain?.(idx);
    });
    swatchGroup.append(btn);
    return btn;
  });
  head.append(swatchGroup);

  const metalGroup = document.createElement('div');
  metalGroup.className = 'swatches';
  metalGroup.hidden = true;
  const metalButtons = METAL_PRESETS.map((preset, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = idx === 0 ? 'swatch on' : 'swatch';
    btn.style.setProperty('--c', preset.hex);
    btn.title = preset.name;
    btn.setAttribute('aria-label', `${preset.name} metal block`);
    btn.addEventListener('pointerdown', (event) => {
      event.preventDefault();
      event.stopPropagation();
      heard.metal?.(idx);
    });
    metalGroup.append(btn);
    return btn;
  });
  head.append(metalGroup);
  bar.append(head);

  const dock = document.createElement('div');
  dock.className = 'dock';
  const slots = PALETTES[0].kinds.map((_kind, n) => {
    const slot = document.createElement('button');
    slot.type = 'button';
    slot.className = 'slot';
    slot.setAttribute('aria-label', PALETTES[0].names[n]!);
    const cube = document.createElement('canvas');
    cube.className = 'cube';
    cube.setAttribute('role', 'img');
    cube.setAttribute('aria-hidden', 'true');
    const num = document.createElement('span');
    num.className = 'slot-num';
    num.textContent = String(n + 1);
    slot.append(cube, num);
    slot.addEventListener('pointerdown', (event) => {
      event.preventDefault();
      event.stopPropagation();
      choose(active().kinds[n]!);
    });
    dock.append(slot);
    return { slot, cube };
  });
  bar.append(dock);

  const tiles = BRUSH_NAMES.map((named, n) => {
    const tile = document.createElement('b');
    tile.className = 'tile';
    tile.setAttribute('role', 'img');
    tile.setAttribute('aria-label', toolOf(named).name);
    tile.innerHTML = `<i data-i="${toolOf(named).icon}"></i><span>${n + 1}</span>`;
    tile.addEventListener('pointerdown', () => pick(named));
    bar.append(tile);
    return tile;
  });

  // Quantize the lighting key to avoid repainting cubes on every frame
  let lit = '';
  const markGlow = (night: number) => {
    const kinds = active().kinds;
    slots.forEach(({ slot }, n) => {
      const k = kinds[n]!;
      slot.classList.toggle('glowing', night > 0.5 && (k === Kind.lamp || k === Kind.magma));
    });
  };
  const relight = (light: Light) => {
    lastLight = light;
    const { kinds, names } = active();
    const preset = STAIN_PRESETS[activeStain]!;
    const alloy = METAL_PRESETS[activeMetal]!;
    slots.forEach(({ slot, cube }, n) => {
      const k = kinds[n] as PaletteKind;
      slot.setAttribute('aria-label', k === Kind.gold ? alloy.name.toLowerCase() : names[n]!);
      draw(cube, strip, k, light, preset.rgb, preset.prism > 0, alloy.rgb);
    });
  };
  relight(lastLight);

  const dots = Array.from({ length: DOTS }, (_, n) => {
    const dot = document.createElement('i');
    dot.className = 'dot';
    const [x, y] = arc(n / (DOTS - 1));
    dot.style.left = `${x}%`;
    dot.style.top = `${y}%`;
    sky.prepend(dot);
    return dot;
  });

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

  let touch = false;
  let side: Side = 'left';

  book.innerHTML =
    '<div class="sheet"><nav><div class="tabs">' +
    PAGES.map(
      (page) => `<button type="button" data-page="${page}">${TABS[page]}${page === 'ways' ? '<span class="count"></span>' : ''}</button>`,
    ).join('') +
    '</div><button type="button" class="shut"><b class="key desk">Esc</b><i class="thumb" data-i="cancel"></i><span>Close</span></button></nav>' +
    '<div class="board"><div class="ways"></div><div class="options"></div></div></div><div class="colophon"><p class="beside desk">Click beside the book to play</p></div>';
  const ways = book.querySelector<HTMLElement>('.ways')!;
  const options = book.querySelector<HTMLElement>('.options')!;
  const tabs = [...book.querySelectorAll<HTMLButtonElement>('nav .tabs button')];
  const count = book.querySelector<HTMLElement>('nav .count')!;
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
  // Round both texel sizes to whole device pixels so the icons stay sharp at fractional pixel ratios
  let t = 2;
  const fit = () => {
    const dpr = devicePixelRatio;
    t = Math.max(Math.ceil(2 * dpr), Math.floor(Math.min(innerWidth / 640, innerHeight / 360) * dpr)) / dpr;
    book.style.setProperty('--t', `${t}px`);
    book.style.setProperty('--c', `${Math.max(1, Math.floor((t * dpr) / 2)) / dpr}px`);
  };
  fit();
  addEventListener('resize', fit);
  const colophon = book.querySelector<HTMLElement>('.colophon')!;
  const made = credit(() => t / 2);
  colophon.append(made);
  turn('ways');

  let drawn = '';
  const drawBook = (untried: readonly Verb[], counted: boolean) => {
    const left = counted ? untried.length : 0;
    count.textContent = left ? String(left) : '';
    tabOf('ways').setAttribute('aria-label', left ? `${TABS.ways}, ${left === 1 ? '1 move' : `${left} moves`} to try` : TABS.ways);
    const sections = BOOK.map(
      ([title, cards]) =>
        `<section><h3>${title}</h3><ul>${cards
          .filter((card) => !touch || card.thumb !== undefined)
          .map(
            (card) =>
              `<li class="${card.verb && untried.includes(card.verb) ? 'untried' : ''}"><i data-i="${card.icon}"></i><b>${card.words}</b><i class="leader"></i><span>${touch ? (typeof card.thumb === 'function' ? card.thumb(side) : card.thumb) : card.desk}</span></li>`,
          )
          .join('')}</ul></section>`,
    );
    ways.innerHTML =
      `<div class="page">${sections.slice(0, -1).join('')}</div><div class="page">${sections.at(-1)}</div>` +
      (dev() ? `<footer>${EXTRAS}</footer>` : '');
    (touch ? ways : colophon).append(made);
    caps(ways);
    paint(ways);
  };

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
    // Clear focus so Space can jump after the book closes
    if (book.hidden) tab.blur();
  });
  const esc = $<HTMLButtonElement>('#esc');
  esc.addEventListener('click', () => extend(true, 'graphics'));
  book.querySelector('.shut')!.addEventListener('click', () => extend(false, undefined, true));

  // Dismiss on a tap outside the board. A drag can start or end there during scrolling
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

  const focusable = () =>
    [...book.querySelectorAll<HTMLElement>('button, a[href]')].filter(
      (element) => element.tabIndex >= 0 && element.offsetParent !== null && !(element as HTMLButtonElement).disabled,
    );

  let quiet: ReturnType<typeof setTimeout> | undefined;
  let said = '';
  let walked = '';
  let hour = Number.NaN;

  paint(document);
  drawBook([], false);

  return {
    palette(index: number) {
      const next = ((index % PALETTES.length) + PALETTES.length) % PALETTES.length;
      if (next === activePalette) return;
      activePalette = next;
      palButtons.forEach((btn, idx) => btn.classList.toggle('on', idx === activePalette));
      relight(lastLight);
      markGlow(lastNight);
      const kinds = active().kinds;
      slots.forEach(({ slot }, n) => slot.classList.toggle('chosen', kinds[n] === currentKind));
      wake();
    },
    stain(index: number) {
      activeStain = ((index % STAIN_PRESETS.length) + STAIN_PRESETS.length) % STAIN_PRESETS.length;
      swatchButtons.forEach((btn, idx) => btn.classList.toggle('on', idx === activeStain));
      relight(lastLight);
      if (currentKind === Kind.stained) {
        block = blockName(currentKind);
        name();
      }
      wake();
    },
    metal(index: number) {
      activeMetal = ((index % METAL_PRESETS.length) + METAL_PRESETS.length) % METAL_PRESETS.length;
      metalButtons.forEach((btn, idx) => btn.classList.toggle('on', idx === activeMetal));
      relight(lastLight);
      if (currentKind === Kind.gold) {
        block = blockName(currentKind);
        name();
      }
      wake();
    },
    select(kind: number) {
      currentKind = kind;
      const kinds = active().kinds;
      slots.forEach(({ slot }, n) => slot.classList.toggle('chosen', kinds[n] === kind));
      swatchGroup.hidden = kind !== Kind.stained;
      metalGroup.hidden = kind !== Kind.gold;
      block = blockName(kind);
      name();
      wake();
    },
    tool(named: string | undefined, result = '') {
      const tool = named ? toolOf(named) : undefined;
      const html = tool
        ? `<span class="tool">${tool.name} brush${result ? ` · <span class="result">${result}</span>` : ''}</span><span class="how">${sentence(howOf(named!, touch, block))}</span>`
        : '';
      if (named === brush && html === held) return;
      bar.classList.toggle('brushing', named !== undefined);
      tiles.forEach((tile, n) => tile.classList.toggle('chosen', BRUSH_NAMES[n] === named));
      brush = named;
      held = html;
      name();
    },

    tell(words: string) {
      told.textContent = sentence(words);
      told.classList.add('shown');
      clearTimeout(quiet);
      quiet = setTimeout(() => told.classList.remove('shown'), 2600);
    },
    bare() {
      marks.classList.toggle('bare');
    },
    get bared() {
      return marks.classList.contains('bare');
    },

    settings: options,
    book: extend,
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
      if (!book.contains(at)) tabOf(page).focus({ preventScroll: true });
    },
    hand(to: Side) {
      if (to === side) return;
      side = to;
      said = '';
      drawn = '-';
    },
    get reading() {
      return !book.hidden;
    },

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
    playing(on: boolean) {
      start.classList.toggle('gone', on);
      book.classList.toggle('in-play', on);
    },
    touched() {
      touch = true;
      document.body.classList.add('touch');
      start.textContent = 'Touch to play';
      drawn = '-';
      said = '';
      walked = '';
    },

    light(towards: readonly number[], yaw: number, night: number) {
      const [x, y, z] = towards as [number, number, number];
      // Convert world light to view axes for the hotbar cubes
      const seen = [x * Math.cos(yaw) - z * Math.sin(yaw), y, x * Math.sin(yaw) + z * Math.cos(yaw)];
      const key = [...seen, night * 2].map((v) => Math.round(v * 4)).join();
      if (key === lit) return;
      lit = key;
      lastNight = night;
      relight(lightOf(seen, night));
      markGlow(night);
    },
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
    hint(prompt: Verb | undefined, step: Verb | undefined, untried: readonly Verb[], finished: boolean) {
      const way = prompt && WAYS[prompt];
      const words = way
        ? touch
          ? sentence(typeof way.thumb === 'function' ? way.thumb(side) : way.thumb)
          : `<i data-i="${way.icon}"></i>${sentence(way.desk)}`
        : '';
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
        trail.innerHTML =
          `<li class="head">First steps ${done.length}/${TRAIL.length}</li>` +
          TRAIL.map((verb) => {
            const now = verb === step;
            const state = now ? 'now' : done.includes(verb) ? 'done' : TRAIL.indexOf(verb) < TRAIL.indexOf(step) ? 'skipped' : '';
            const way = STEPS[verb]!;
            return `<li class="${state}">${now ? `<i data-i="${WAYS[verb].icon}"></i>` : ''}<span>${sentence(touch ? way.thumb : way.desk)}</span></li>`;
          }).join('');
        paint(trail);
      }
      trail.classList.toggle('gone', !step);
      const listed = `${finished}:${untried.join()}`;
      if (listed !== drawn) {
        drawn = listed;
        drawBook(untried, finished);
      }
    },
  };
}
