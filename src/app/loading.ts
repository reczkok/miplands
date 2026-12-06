/**
 * The loading screen: Harbour light's cover over the canvas, a lighthouse built a block for each
 * compile while the world loads, swept off the first frame at Ready. It is the page's script,
 * small and reading only the cover's art. After the cover's first paint it asks for the GPU's
 * adapter, decides the land's reach from the adapter's limits, and only then fetches the world's
 * script, whose modules size their buffers and shaders by that reach.
 */
import { NAME } from './name.ts';
import { credit } from './credit.ts';
import { createHarbour } from './harbour.ts';
import { decide } from './reach.ts';
import { say } from './stop.ts';
import { texel } from './texel.ts';

// What the page holds once, for as long as it stays: whether it is touched, its gestures and the texel
const touch = matchMedia('(pointer: coarse)').matches;
document.body.classList.toggle('touch', touch);
// Safari zooms on a double tap or a pinch whatever touch-action says, unless its gestures are refused
for (const kind of ['gesturestart', 'dblclick']) document.addEventListener(kind, (event) => event.preventDefault(), { passive: false });

// The HUD's texel, which the cover's words and the HUD are drawn in, and one device pixel, which the thumbs' cells and walls are whole numbers of
const fit = () => {
  document.documentElement.style.setProperty('--t', `${texel()}px`);
  document.documentElement.style.setProperty('--dp', `${1 / devicePixelRatio}px`);
};
fit();
addEventListener('resize', fit);

/** Where the count of compiles the last load asked for before its first frames is kept, which the next tower is measured against. */
const KEPT = 'miplands.compiles';
/** The compiles this cover has heard asked for. */
let asked = 0;

/**
 * Mounts a new cover on `#loading`, made again where a cover that went took it: `words` say why the
 * world loads again. What the cover listens to goes as it goes: `leave` ends it, as the cover is
 * swept off or taken away.
 */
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
  // What the game is made with, in a corner while the world loads
  screen.append(credit(() => texel() / 2, heard.signal));
  // The name over the island, which the picture fits under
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

/** The cover's side of the load, which the page tells of each compile and of the world's first frame. */
export const loading = {
  /** A compile was asked for. */
  ask(job: object) {
    asked++;
    cover.ask(job);
  },
  /** A compile was granted its turn. */
  start: (job: object) => cover.start(job),
  /** A compile ended. */
  settle: (job: object) => cover.settle(job),
  /** The load's list has started every compile its first frames need. */
  asked: () => cover.asked(),
  /** Every compile the first frames need has ended. */
  compiled() {
    try {
      localStorage.setItem(KEPT, String(asked));
    } catch {}
    cover.compiled();
  },
  /** Goes in once the world is ready: `enter` hands the world the input as the beam sweeps the cover off. */
  ready(enter: () => void) {
    document.body.classList.remove('loading');
    cover.leave();
    cover.ready();
    enter();
  },
  /** Takes the cover away at once and goes in, as a profile or a recording asks. */
  skip() {
    document.body.classList.remove('loading');
    cover.leave();
    cover.destroy();
  },
  /** Says on the cover that the load is slow, under why it loads again if it does. */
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
  /** Takes the cover away at once, as a stop does, so its message shows over the canvas. */
  stop() {
    cover.leave();
    cover.destroy();
  },
  /** Covers the world again with a new cover, which `words` head, as the page builds the world again on a new device. */
  show(words: string) {
    cover.leave();
    cover.destroy();
    document.body.classList.add('loading');
    cover = mount(words);
  },
};
/** The cover's side of the load, which the world's script tells as it boots. */
export type Loading = typeof loading;

/** Asks for the adapter and decides the reach by its limits: the adapter the world asks for its device, or why it cannot load, as a heading and a sentence. */
async function negotiate(): Promise<{ adapter: GPUAdapter } | { refused: readonly [string, string] }> {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) return { refused: [`${NAME} needs WebGPU.`, 'Open it in Chrome, Edge or Safari 26 on a recent computer or phone.'] };
  try {
    decide(adapter.limits);
  } catch (error) {
    return { refused: [`${NAME} cannot load on this graphics card.`, error instanceof Error ? error.message : String(error)] };
  }
  return { adapter };
}
const negotiating = negotiate();
negotiating.catch(() => {});
// The cover paints before the world's script is fetched and run
requestAnimationFrame(() =>
  setTimeout(async () => {
    try {
      const negotiated = await negotiating;
      if ('adapter' in negotiated) return await (await import('../index.ts')).boot(loading, negotiated.adapter);
      loading.stop();
      say(...negotiated.refused, [navigator.userAgent]);
    } catch (error) {
      loading.stop();
      say(`${NAME} could not load.`, error instanceof Error ? error.message : String(error), [navigator.userAgent], [{ label: 'Reload', press: () => location.reload() }]);
    }
  }),
);
