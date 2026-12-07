const DOCS = 'https://docs.swmansion.com/typegpu-kit/';
const AUTHOR = 'https://x.com/reczko_konrad';

// Artwork dimensions and lettering alignment are in source pixels
const LOGO = [74, 33] as const;
const MIDDLE = 13.5;

export const cell = () => Math.min(2, Math.max(1, Math.min(innerWidth, innerHeight) / 720));

const linkTo = (href: string) => {
  const link = document.createElement('a');
  link.href = href;
  link.target = '_blank';
  link.rel = 'noopener';
  return link;
};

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
    // Align using glyph pixels. The font line metrics place the logo below the capitals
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
