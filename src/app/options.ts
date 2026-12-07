import { Kind } from '../world/cells.ts';
import { draw, lightOf, TALL, WIDE, type Light } from './cubes.ts';
import { paint } from './icons.ts';
import { PHONE, SAVED, VIEW_DEFAULT, WATER_DEFAULT } from './reach.ts';

const SETTINGS = {
  quality: {
    label: 'Quality',
    icon: 'tree',
    values: ['low', 'medium', 'high', 'max'],
    words: ['Low', 'Medium', 'High', 'Max'],
    tells: [
      'half resolution, no twigs or falling leaves, and from the next load no clouds: the lightest',
      'two-thirds resolution, no twigs or falling leaves',
      'two-thirds resolution, every twig and falling leaf',
      'three-quarters resolution resolved to full, every twig and falling leaf',
    ],
    stacks: true,
  },
  gi: {
    label: 'Global illumination',
    icon: 'sun',
    values: ['standard', 'multi'],
    words: ['Standard', 'Multi-bounce'],
    tells: [
      'fast single-bounce shelter lighting: lightest on the graphics card',
      'real-time multi-bounce coloured voxel GI for caves, arches, and torchlight (stronger GPUs)',
    ],
  },
  view: {
    label: 'View distance',
    icon: 'far',
    values: [1, 1.5, 2],
    words: ['Near', 'Far', 'Farthest'],
    tells: [
      'the land keeps its detail close by: the lightest',
      'the land keeps its detail half again as far, from the next load',
      'the land keeps its detail twice as far, from the next load',
    ],
  },
  water: {
    label: 'Water',
    icon: 'drop',
    values: [1, 2, 4],
    words: ['Light', 'Smooth', 'Smoothest'],
    tells: [
      'water flows in 60 steps a second and settles a short way past you: the lightest',
      'smoother flow, and from the next load twice as many far tiles stay awake',
      'smoothest flow, and from the next load four times as many far tiles stay awake',
    ],
  },
  fps: {
    label: 'Frame rate',
    icon: 'clock',
    values: [30, 60, 0],
    words: ['30', '60', 'Max'],
    tells: ['thirty frames a second: cooler and quieter', 'sixty frames a second', 'as many frames as the screen shows'],
  },
  world: {
    label: 'Resolution',
    icon: 'grid',
    values: [0.75, 0.9, 1],
    words: ['75%', '90%', '100%'],
    tells: [
      'the world drawn at three quarters and scaled up, for speed',
      'the world drawn at nine tenths and scaled up, for speed',
      'the world drawn at the quality’s full size',
    ],
  },
  budget: {
    label: 'Keep it smooth',
    icon: 'gauge',
    values: [0, 6, 8, 12],
    words: ['Off', 'Strong', 'Medium', 'Light'],
    tells: [
      'no frame-time resolution scaling',
      'lowers the resolution as soon as frames slow: the smoothest',
      'lowers the resolution when frames slow',
      'lowers the resolution only when frames slow a lot',
    ],
  },
  look: {
    label: 'Look speed',
    icon: 'eye',
    values: [0.5, 0.75, 1, 1.5, 2],
    words: ['0.5×', '0.75×', '1×', '1.5×', '2×'],
    tells: [
      'the view turns at half speed',
      'the view turns at three quarters',
      'the view turns as far as the mouse or thumb moves',
      'the view turns half again as fast',
      'the view turns twice as fast',
    ],
  },
  bob: {
    label: 'Head bob',
    icon: 'jump',
    values: [false, true],
    words: ['Off', 'On'],
    tells: ['the view holds still as you walk and swim', 'the view bobs with your steps and strokes'],
  },
  hints: {
    label: 'Hints',
    icon: 'scroll',
    values: [false, true],
    words: ['Off', 'On'],
    tells: ['no prompts and no first steps', 'a prompt once, the first time each move can be done, and a few first steps'],
  },
  invert: {
    label: 'Invert look',
    icon: 'flip',
    values: [false, true],
    words: ['Off', 'On'],
    tells: ['pushing up looks up', 'pushing up looks down, as a plane’s stick does'],
  },
  buttons: {
    label: 'Buttons',
    icon: 'hand',
    values: [0.85, 1, 1.2],
    words: ['Small', 'Medium', 'Large'],
    tells: ['the thumbs’ buttons a size smaller', 'the thumbs’ buttons as made', 'the thumbs’ buttons a size larger'],
    thumb: true,
  },
  stick: {
    label: 'Stick',
    icon: 'stick',
    values: ['left', 'right'],
    words: ['Left', 'Right'],
    tells: ['the stick under the left thumb', 'the stick under the right thumb'],
    thumb: true,
  },
} as const;

type Settings = typeof SETTINGS;
export type Name = keyof Settings;
export type Values = { -readonly [K in Name]: Settings[K]['values'][number] };

const GROUPS: Readonly<Record<string, { readonly lines: readonly Name[]; readonly advanced?: readonly Name[] }>> = {
  graphics: { lines: ['quality', 'gi', 'view', 'water', 'fps'], advanced: ['world', 'budget'] },
  controls: { lines: ['look', 'invert', 'bob', 'hints', 'buttons', 'stick'] },
};

const DEV = /^(localhost|127\.|\[?::1\]?$|0\.0\.0\.0$|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|.*\.local$)/.test(location.hostname);

const DEFAULTS: Values = {
  quality: PHONE ? 'medium' : 'high',
  gi: 'standard',
  view: VIEW_DEFAULT,
  water: WATER_DEFAULT,
  fps: 60,
  world: 1,
  budget: PHONE ? 12 : 0,
  look: 1,
  invert: false,
  bob: true,
  hints: !DEV,
  buttons: 1,
  stick: 'left',
};

// URL overrides win over saved settings, even for values between the UI choices
export function load(fixed: Partial<Record<Name, unknown>>) {
  let saved: Partial<Values> = {};
  try {
    saved = JSON.parse(localStorage.getItem(SAVED) ?? '{}') as Partial<Values>;
  } catch {
    // Use the defaults if storage is unavailable or corrupt
  }

  const values = { ...DEFAULTS } as Values;
  for (const name of Object.keys(SETTINGS) as Name[]) {
    const kept = saved[name];
    if ((SETTINGS[name].values as readonly unknown[]).includes(kept)) (values as Record<Name, unknown>)[name] = kept;
    if (fixed[name] !== undefined) (values as Record<Name, unknown>)[name] = fixed[name];
  }
  return values;
}

export function create(
  page: HTMLElement,
  strip: ImageData,
  values: Values,
  fixed: ReadonlySet<Name>,
  words: Partial<Record<Name, string>>,
  loaded: Partial<Values>,
  apply: (name: Name) => void | Promise<void>,
  hints: () => void,
  max?: Partial<Record<Name, Values[Name]>>,
) {
  const save = () => {
    const kept = Object.fromEntries(Object.entries(values).filter(([name]) => !fixed.has(name as Name)));
    try {
      localStorage.setItem(SAVED, JSON.stringify(kept));
    } catch {
      // An unsaved choice still applies to this visit
    }
  };

  // Use one grid width across tabs to keep the board from resizing
  page.style.setProperty('--slots', String(Math.max(...Object.values(SETTINGS).map((setting) => setting.values.length))));

  const foot = document.createElement('div');
  foot.className = 'foot';
  foot.innerHTML = '<p class="tell" aria-live="polite"></p><span class="fps"></span>';
  const tell = foot.querySelector<HTMLElement>('.tell')!;

  let current: HTMLElement | undefined;
  const tells = new Map<HTMLElement, () => string>();
  const say = (line: HTMLElement) => {
    current?.classList.remove('current');
    current = line;
    line.classList.add('current');
    tell.innerHTML = tells.get(line)!();
  };
  const told = (line: HTMLElement, words: () => string) => {
    tells.set(line, words);
    line.addEventListener('pointerenter', () => say(line));
    line.addEventListener('focusin', () => say(line));
  };
  page.addEventListener('turn', () => {
    const first = [...tells.keys()].find((line) => line.offsetParent !== null);
    if (first) say(first);
  });

  const picks = new Map<Name, (n: number) => void>();
  const labelOf = (label: string, icon: string) => `<label><i data-i="${icon}"></i><span>${label}</span></label>`;

  const line = (name: Name) => {
    const setting = SETTINGS[name];
    const offered = setting.values as readonly Values[Name][];
    const stacks = 'stacks' in setting;
    const chosen = () => offered.indexOf(values[name]);

    const line = document.createElement('div');
    line.className = 'thumb' in setting ? 'line thumb' : 'line';
    line.innerHTML = labelOf(setting.label, setting.icon);
    const choices = document.createElement('div');
    choices.className = stacks ? 'strip stacks' : 'strip';
    choices.setAttribute('role', 'radiogroup');
    choices.setAttribute('aria-label', setting.label);
    const value = document.createElement('span');
    value.className = 'value';
    line.append(choices, value);

    let pointed = -1;
    const of = (n: number) => `<b>${setting.words[n]}:</b> ${setting.tells[n]}`;
    // A GPU limit and a pending reload need different explanations
    const held = offered.indexOf(loaded[name] as Values[Name]);
    const maxIdx = max && max[name] !== undefined ? offered.indexOf(max[name] as Values[Name]) : -1;
    const lowered = () => {
      if (maxIdx >= 0 && chosen() > maxIdx) {
        if (held === maxIdx) return `. This graphics card reaches ${setting.words[maxIdx]} at most, so the game loaded with that`;
        if (held >= 0)
          return `. Loaded with ${setting.words[held]}; this graphics card reaches ${setting.words[maxIdx]} at most on the next load`;
        return `. This graphics card reaches ${setting.words[maxIdx]} at most`;
      }
      if (held >= 0 && held !== chosen()) {
        if (name === 'water') return '. Solver steps updated; far-tile capacity takes effect on the next load';
        return '. Takes effect on the next load';
      }
      return '';
    };
    const byAddress = () => (fixed.has(name) ? '. Set by the address' : '');
    told(
      line,
      () =>
        (pointed >= 0 ? of(pointed) : chosen() >= 0 ? of(chosen()) + byAddress() : `<b>${setting.label}:</b> set by the address`) +
        lowered(),
    );

    const slots = offered.map((_, n) => {
      const slot = document.createElement('button');
      slot.type = 'button';
      slot.className = 'slot';
      slot.setAttribute('role', 'radio');
      slot.setAttribute('aria-label', setting.words[n]!);
      slot.append(pictureOf(strip, stacks ? n + 1 : 0, true), pictureOf(strip, stacks ? n + 1 : 0, false));
      slot.addEventListener('pointerenter', (event) => {
        if (event.pointerType !== 'mouse') return;
        pointed = n;
        say(line);
      });
      slot.addEventListener('pointerleave', (event) => {
        if (event.pointerType !== 'mouse') return;
        pointed = -1;
        say(line);
      });
      // Update the input mode before focusin so the footer follows keyboard focus
      slot.addEventListener('focusin', () => (pointed = n));
      choices.append(slot);
      return slot;
    });
    const show = () => {
      slots.forEach((slot, n) => {
        slot.setAttribute('aria-checked', String(n === chosen()));
        slot.tabIndex = n === Math.max(0, chosen()) ? 0 : -1;
      });
      value.textContent = chosen() >= 0 ? setting.words[chosen()]! : (words[name] ?? String(values[name]));
      if (current === line) say(line);
    };

    if (fixed.has(name)) {
      line.classList.add('fixed');
      slots.forEach((slot) => (slot.disabled = true));
      show();
      return line;
    }

    let applying = 0;
    const pick = (n: number) => {
      if (offered[n] === values[name]) return;
      const previous = values[name];
      (values as Record<Name, unknown>)[name] = offered[n];
      show();
      const done = apply(name);
      if (!done) {
        save();
        return;
      }
      const mine = ++applying;
      value.classList.add('applying');
      done.then(
        () => {
          if (mine !== applying) return;
          save();
          value.classList.remove('applying');
        },
        () => {
          if (mine !== applying) return;
          (values as Record<Name, unknown>)[name] = previous;
          show();
          value.classList.remove('applying');
        },
      );
    };
    picks.set(name, pick);

    slots.forEach((slot, n) => slot.addEventListener('click', () => pick(n)));
    choices.addEventListener('keydown', (event) => {
      if (!(event.target as HTMLElement).classList.contains('slot')) return;
      const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
      if (!step) return;
      event.preventDefault();
      const n = Math.max(0, Math.min(slots.length - 1, chosen() + step));
      pick(n);
      slots[n]!.focus();
    });
    show();
    return line;
  };

  const groups = Object.entries(GROUPS).map(([group, { lines, advanced }]) => {
    const rows = document.createElement('div');
    rows.className = 'rows';
    rows.dataset.group = group;
    rows.append(...lines.map(line));
    if (advanced) {
      const heading = document.createElement('h3');
      heading.className = 'sub';
      heading.textContent = 'Advanced';
      rows.append(heading, ...advanced.map(line));
    }
    return rows;
  });

  const hinted = groups.flatMap((rows) => [...rows.children]).find((line) => line.querySelector('[aria-label="Hints"]'));
  if (hinted) {
    const again = document.createElement('button');
    again.type = 'button';
    again.className = 'press';
    again.textContent = 'Show again';
    again.addEventListener(
      'pointerenter',
      () => (tell.innerHTML = '<b>Show again:</b> every prompt and the first steps start over, and hints turn on'),
    );
    again.addEventListener('click', () => {
      hints();
      picks.get('hints')?.((SETTINGS.hints.values as readonly boolean[]).indexOf(true));
      again.textContent = 'Shown again';
    });
    hinted.querySelector('.strip')!.append(again);
  }
  page.replaceChildren(...groups, foot);
  paint(page);

  return {
    rate(fps: number) {
      foot.querySelector('.fps')!.textContent = `${Math.round(fps)} fps`;
    },
  };
}

function tinted(tint: Light['top']): Light {
  const day = lightOf([0.45, 0.8, 0.4], 0);
  const of = ([r, g, b]: Light['top']): Light['top'] => [r * tint[0], g * tint[1], b * tint[2]];
  return { ...day, top: of(day.top), left: of(day.left), right: of(day.right) };
}

function pictureOf(strip: ImageData, layers: number, chosen: boolean) {
  const canvas = document.createElement('canvas');
  canvas.className = chosen ? 'lit' : 'ghost';
  if (layers === 0) {
    draw(canvas, strip, Kind.stone, tinted(chosen ? [1.45, 1, 0.42] : [0.55, 0.55, 0.55]));
    if (!chosen) ghostOf(canvas);
    return canvas;
  }
  const LAYERS = [Kind.stone, Kind.sand, Kind.grass, Kind.leaf] as const;
  // Restore the relative brightness of materials after the icon lighting normalizes them
  const TRUE: Record<number, number> = { [Kind.stone]: 0.36, [Kind.sand]: 1.1, [Kind.grass]: 0.85, [Kind.leaf]: 0.8 };
  const rise = TALL - WIDE / 2;
  [canvas.width, canvas.height] = [WIDE, (layers - 1) * rise + TALL];

  const context = canvas.getContext('2d')!;
  for (let j = 0; j < layers; j++) {
    const kind = LAYERS[j]!;
    const cube = document.createElement('canvas');
    const by = chosen ? TRUE[kind]! : 0.55;
    draw(cube, strip, kind, tinted(chosen ? [1.16 * by, 1.03 * by, 0.82 * by] : [by, by, by]));
    if (!chosen) ghostOf(cube);
    const ink = cube.getContext('2d')!;
    const image = ink.getImageData(0, 0, WIDE, TALL);
    for (let x = 0; x < WIDE; x++) {
      let y = TALL - 1;
      while (y > 0 && image.data[(y * WIDE + x) * 4 + 3] === 0) y--;
      for (let c = 0; c < 3; c++) image.data[(y * WIDE + x) * 4 + c]! *= 0.72;
    }
    ink.putImageData(image, 0, 0);
    context.drawImage(cube, 0, (layers - 1 - j) * rise);
  }
  return canvas;
}

function ghostOf(canvas: HTMLCanvasElement) {
  const context = canvas.getContext('2d')!;
  const image = context.getImageData(0, 0, canvas.width, canvas.height);
  const { data } = image;
  for (let at = 0; at < data.length; at += 4) {
    const grey = 0.3 * data[at]! + 0.59 * data[at + 1]! + 0.11 * data[at + 2]!;
    const lifted = 72 + grey * 0.32;
    for (let c = 0; c < 3; c++) data[at + c] = lifted + (data[at + c]! - grey) * 0.14 + (c - 1) * 3;
  }
  context.putImageData(image, 0, 0);
}
