/**
 * The line that says what Miplands is made with and by whom: "made with" and the TypeGPU Kit logo
 * (opening the kit's docs), beside "by Konrad Reczko" (opening his X profile), both in new tabs.
 * The logo's pixels stay whole device pixels at any screen's density.
 */

const DOCS = 'https://docs.swmansion.com/typegpu-kit/';
const AUTHOR = 'https://x.com/reczko_konrad';
/** The logo's size in its own pixels, and how high over its foot the middle of its "KIT" stands, the ice under the letters counted. */
const LOGO = [74, 33] as const;
const MIDDLE = 13.5;
/** The HUD's cell in CSS pixels, as `--u` has it: 2 on a 1440-tall screen, never under 1. */
export const cell = () => Math.min(2, Math.max(1, Math.min(innerWidth, innerHeight) / 720));

const linkTo = (href: string) => {
  const link = document.createElement('a');
  link.href = href;
  link.target = '_blank';
  link.rel = 'noopener';
  return link;
};

/**
 * Makes the line, its logo `pixel` CSS pixels a pixel of its own, rounded to whole device pixels,
 * fitted again as the window resizes until `signal` aborts.
 */
export function credit(pixel: () => number, signal?: AbortSignal) {
  const line = document.createElement('span');
  line.className = 'credit ink';
  const kit = linkTo(DOCS);
  kit.innerHTML = `<span>made with</span><img src="${import.meta.env.BASE_URL}kit.svg" alt="TypeGPU Kit">`;
  const by = linkTo(AUTHOR);
  by.textContent = 'by Konrad Reczko';
  line.append(kit, by);
  const logo = kit.querySelector('img')!;
  const words = kit.querySelector('span')!;
  const fit = () => {
    const dpr = devicePixelRatio;
    const whole = Math.max(1, Math.round(pixel() * dpr));
    logo.style.width = `${(LOGO[0] * whole) / dpr}px`;
    logo.style.height = `${(LOGO[1] * whole) / dpr}px`;
    // The logo stands on the words' baseline, raised so its "KIT" centres on their capitals, measured
    // from the glyph itself: the font's line metrics put them too low. A whole device pixel apart, the
    // two round onto the screen's pixels together; a half pixel left over goes up
    const measure = document.createElement('canvas').getContext('2d')!;
    measure.font = getComputedStyle(words).font;
    const capitals = Math.round(measure.measureText('M').actualBoundingBoxAscent * dpr);
    logo.style.verticalAlign = `${Math.ceil(capitals / 2 - MIDDLE * whole) / dpr}px`;
  };
  fit();
  void document.fonts.ready.then(() => signal?.aborted || fit());
  addEventListener('resize', fit, { signal });
  return line;
}
