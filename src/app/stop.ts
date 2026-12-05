/**
 * The panel the page writes its compiles and its stops on: small at the screen's foot while it
 * lists a load's compiles, which a tap hides, and filling the screen once the page stops, with a
 * plain heading and sentence, its keys, and the record under Details for a screenshot. It is made
 * the first time it shows, and reads nothing from the GPU, so the loading screen can stop on it
 * before the game's script is fetched.
 */
let made: { panel: HTMLDivElement; heading: HTMLElement; sentence: HTMLParagraphElement; body: HTMLDivElement; keys: HTMLDivElement } | undefined;
/** Whether the page stopped, which keeps the panel up. */
let stopped = false;

function make() {
  if (made) return made;
  const panel = document.createElement('div');
  panel.style.cssText =
    'position:fixed;left:0;right:0;bottom:0;z-index:100;padding:10px 14px calc(10px + env(safe-area-inset-bottom));' +
    'background:rgba(8,10,14,.88);color:#dfe6ee;font:12px/1.45 ui-monospace,Menlo,monospace;white-space:pre-wrap;overflow-wrap:anywhere;pointer-events:auto';
  // The words in the cover's Bracken Cut, a texel a glyph pixel; the record under Details stays plain monospace
  const words = "font:calc(var(--t) * 10) / calc(var(--t) * 13) 'Bracken Cut',monospace;-webkit-font-smoothing:none;font-weight:normal";
  const heading = document.createElement('b');
  heading.style.cssText = `display:block;${words};margin-bottom:calc(var(--t) * 4);color:#fff`;
  const sentence = document.createElement('p');
  sentence.style.cssText = `margin:0;${words};color:#dfe6ee`;
  const body = document.createElement('div');
  const keys = document.createElement('div');
  keys.style.cssText = "display:flex;flex-wrap:wrap;gap:calc(var(--t) * 6);margin:14px 0;font:calc(var(--t) * 10) / calc(var(--t) * 10) 'Bracken Cut',monospace";
  panel.id = 'halt';
  panel.append(heading, sentence, keys, body);
  panel.addEventListener('pointerdown', (event) => {
    event.stopPropagation();
    if (!stopped) panel.remove();
  });
  return (made = { panel, heading, sentence, body, keys });
}

/** Whether the panel shows now. */
export const showing = () => made?.panel.isConnected === true;

/** Lists `lines` under `heading` at the screen's foot, a tap hiding them. */
export function list(heading: string, lines: readonly string[]) {
  const shown = make();
  shown.heading.textContent = heading;
  shown.body.textContent = lines.join('\n');
  if (!shown.panel.isConnected) document.body.append(shown.panel);
}

/** Takes the list away, unless the page stopped. */
export function hide() {
  if (!stopped) made?.panel.remove();
}

/** A key the stop screen offers, such as Reload. */
export interface Key {
  readonly label: string;
  press(): void;
}

/**
 * Stops on `title` and `sentence`, filling the screen with the words in its middle, `keys` under
 * them, and Details, which shows `details` under the keys.
 */
export function say(title: string, sentence: string, details: readonly string[], keys: readonly Key[] = []) {
  stopped = true;
  const shown = make();
  shown.heading.textContent = title;
  shown.sentence.textContent = sentence;
  shown.body.textContent = details.join('\n');
  shown.body.hidden = true;
  const more: Key = { label: 'Details', press: () => (shown.body.hidden = !shown.body.hidden) };
  shown.keys.replaceChildren(
    ...[...keys, more].map(({ label, press }) => {
      const key = document.createElement('button');
      key.className = 'press';
      key.textContent = label;
      key.addEventListener('click', press);
      return key;
    }),
  );
  const { panel } = shown;
  panel.style.top = '0';
  panel.style.display = 'flex';
  panel.style.flexDirection = 'column';
  panel.style.justifyContent = 'center';
  panel.style.overflow = 'auto';
  if (!panel.isConnected) document.body.append(panel);
}
