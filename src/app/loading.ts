import { NAME } from './name.ts';
import { credit } from './credit.ts';
import { createHarbour } from './harbour.ts';
import { decide } from './reach.ts';
import { say } from './stop.ts';
import { texel } from './texel.ts';

const touch = matchMedia('(pointer: coarse)').matches;
document.body.classList.toggle('touch', touch);
// Safari still zooms on a double tap or pinch unless these gestures are cancelled
for (const kind of ['gesturestart', 'dblclick']) document.addEventListener(kind, (event) => event.preventDefault(), { passive: false });

const fit = () => {
  document.documentElement.style.setProperty('--t', `${texel()}px`);
  document.documentElement.style.setProperty('--dp', `${1 / devicePixelRatio}px`);
};
fit();
addEventListener('resize', fit);

// The previous compile count gives the next visit an initial progress estimate
const KEPT = 'miplands.compiles';
let asked = 0;

function mount(words?: string) {
  let screen = document.querySelector<HTMLElement>('#loading');
  if (!screen) {
    screen = document.createElement('div');
    screen.id = 'loading';
    document.body.append(screen);
  }

  let expected: number | undefined;
  try {
    expected = Number(localStorage.getItem(KEPT)) || undefined;
  } catch {}
  asked = 0;
  const mounted = createHarbour(screen, `${import.meta.env.BASE_URL}harbour/`, texel, expected);
  const heard = new AbortController();
  screen.append(credit(() => texel() / 2, heard.signal));

  const name = document.createElement('h1');
  name.className = 'name';
  const mark = document.createElement('img');
  mark.src = `${import.meta.env.BASE_URL}logo.png`;
  mark.alt = NAME;
  mark.width = 137;
  mark.height = 42;
  name.append(mark);
  screen.append(name);

  if (words !== undefined) {
    const told = document.createElement('p');
    told.className = 'again ink';
    told.textContent = words;
    screen.append(told);
  }
  return Object.assign(mounted, { leave: () => heard.abort() });
}

let cover = mount();

export const loading = {
  ask(job: object) {
    asked++;
    cover.ask(job);
  },
  start: (job: object) => cover.start(job),
  settle: (job: object) => cover.settle(job),
  asked: () => cover.asked(),
  compiled() {
    try {
      localStorage.setItem(KEPT, String(asked));
    } catch {}
    cover.compiled();
  },

  ready(enter: () => void) {
    document.body.classList.remove('loading');
    cover.leave();
    cover.ready();
    enter();
  },
  skip() {
    document.body.classList.remove('loading');
    cover.leave();
    cover.destroy();
  },

  stalled() {
    const screen = document.querySelector('#loading');
    if (!screen || screen.querySelector('.slow')) return;
    const slow = document.createElement('span');
    slow.className = 'slow';
    slow.textContent = 'Still building the world: slower devices take up to a minute.';
    const told = screen.querySelector('.again');
    if (told) return void told.append(document.createElement('br'), slow);
    const line = document.createElement('p');
    line.className = 'again ink';
    line.append(slow);
    screen.append(line);
  },
  stop() {
    cover.leave();
    cover.destroy();
  },

  show(words: string) {
    cover.leave();
    cover.destroy();
    document.body.classList.add('loading');
    cover = mount(words);
  },
};
export type Loading = typeof loading;

async function negotiate(): Promise<{ adapter: GPUAdapter } | { refused: readonly [string, string] }> {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter)
    return { refused: [`${NAME} needs WebGPU.`, 'Open it in Chrome, Edge or Safari 26 on a desktop GPU or a recent flagship phone.'] };
  try {
    decide(adapter.limits);
  } catch (error) {
    return { refused: [`${NAME} needs a stronger GPU.`, error instanceof Error ? error.message : String(error)] };
  }
  return { adapter };
}
const negotiating = negotiate();
negotiating.catch(() => {});
// Paint the cover first. Scene modules capture buffer and shader sizes at import time,
// so decide the reach from the adapter limits before importing them
requestAnimationFrame(() =>
  setTimeout(async () => {
    try {
      const negotiated = await negotiating;
      if ('adapter' in negotiated) return await (await import('../index.ts')).boot(loading, negotiated.adapter);
      loading.stop();
      say(...negotiated.refused, [navigator.userAgent]);
    } catch (error) {
      loading.stop();
      say(
        `${NAME} could not load.`,
        error instanceof Error ? error.message : String(error),
        [navigator.userAgent],
        [{ label: 'Reload', press: () => location.reload() }],
      );
    }
  }),
);
