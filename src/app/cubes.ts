import { brackenFaces, unpackBracken } from '../render/bracken.ts';
import { METAL_PRESETS, STAIN_PRESETS } from '../world/stain.ts';
import { Kind } from '../world/cells.ts';

export const KINDS = [Kind.soil, Kind.stone, Kind.sand, Kind.grass, Kind.lamp, Kind.wood, Kind.leaf, Kind.spring, Kind.drain] as const;
export const NAMES = ['soil', 'stone', 'sand', 'moss', 'torch', 'wood', 'leaf', 'spring', 'drain'] as const;
const STUDIO_KINDS = [Kind.glass, Kind.stained, Kind.gold, Kind.magma, Kind.lamp, Kind.basalt, Kind.clay, Kind.snow, Kind.drain] as const;
const STUDIO_NAMES = ['glass', 'stained glass', 'gold', 'magma', 'torch', 'basalt', 'clay', 'snow', 'iron drain'] as const;
export const PALETTES = [
  { name: 'Land', kinds: KINDS, names: NAMES },
  { name: 'Studio', kinds: STUDIO_KINDS, names: STUDIO_NAMES },
] as const;
export type PaletteKind = (typeof KINDS)[number] | (typeof STUDIO_KINDS)[number];
export const ALL_KINDS: readonly PaletteKind[] = [...KINDS, ...STUDIO_KINDS.filter((kind) => !(KINDS as readonly number[]).includes(kind))];
export function kindName(kind: number): string {
  const i = (KINDS as readonly number[]).indexOf(kind);
  if (i >= 0) return NAMES[i]!;
  const j = (STUDIO_KINDS as readonly number[]).indexOf(kind);
  return j >= 0 ? STUDIO_NAMES[j]! : '';
}

type Rgb = readonly [number, number, number];

const TEXELS = 16;
export const WIDE = TEXELS * 2;
export const TALL = TEXELS * 2 + TEXELS / 4;

export interface Light {
  top: Rgb;
  left: Rgb;
  right: Rgb;
  glow: number;
}

let strip: Promise<ImageData> | undefined;
export function patterns() {
  strip ??= (async () => {
    const image = await createImageBitmap(await (await fetch(`${import.meta.env.BASE_URL}blocks.png`)).blob(), {
      colorSpaceConversion: 'none',
      premultiplyAlpha: 'none',
    });
    const context = new OffscreenCanvas(image.width, image.height).getContext('2d', { willReadFrequently: true })!;
    context.drawImage(image, 0, 0);
    const pixels = context.getImageData(0, 0, image.width, image.height);
    image.close();
    const strip = unpackBracken(pixels);
    return new ImageData(strip.data, strip.width, strip.height);
  })();
  return strip;
}

/** Rec. 709 relative luminance, as `tone.luminance` gives it on the GPU */
const lumaOf = (r: number, g: number, b: number) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

const encode = (c: number) => {
  const v = Math.max(0, Math.min(1, c));
  return Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055));
};

type Strip = Pick<ImageData, 'width' | 'data'>;
const swatches = new WeakMap<Strip, Map<number, Float32Array>>();

// Use the same linear pigments and glass mask as the world material
function swatch(strip: Strip, layer: number) {
  let faces = swatches.get(strip);
  if (!faces) {
    faces = new Map();
    swatches.set(strip, faces);
  }
  const cached = faces.get(layer);
  if (cached) return cached;
  const result = new Float32Array(TEXELS * TEXELS * 4);
  const step = strip.width / TEXELS;
  const base = layer * strip.width * strip.width * 4;
  for (let y = 0; y < strip.width; y++) {
    for (let x = 0; x < strip.width; x++) {
      const src = base + (y * strip.width + x) * 4;
      const dst = (Math.floor(y / step) * TEXELS + Math.floor(x / step)) * 4;
      for (let c = 0; c < 4; c++) result[dst + c]! += strip.data[src + c]!;
    }
  }
  for (let i = 0; i < result.length; i++) result[i]! /= step * step * 255;
  faces.set(layer, result);
  return result;
}

function face(
  strip: Strip,
  kind: PaletteKind,
  top: boolean,
  light: Rgb,
  glow: number,
  stain: Rgb = STAIN_PRESETS[0].rgb,
  prism = false,
  metal: Rgb = METAL_PRESETS[0].rgb,
) {
  const paint = swatch(strip, brackenFaces[kind]![top ? 0 : 1]);
  const pixels = new Uint8ClampedArray(TEXELS * TEXELS * 3);
  for (let n = 0; n < TEXELS * TEXELS; n++) {
    const r0 = paint[n * 4]!;
    const g0 = paint[n * 4 + 1]!;
    const b0 = paint[n * 4 + 2]!;
    const aux = paint[n * 4 + 3]!;
    const tx = n % TEXELS;
    const ty = Math.floor(n / TEXELS);
    const onRim = tx === 0 || tx === TEXELS - 1 || ty === 0 || ty === TEXELS - 1;
    if (kind === Kind.glass) {
      const glint = !onRim && (tx + ty === 6 || tx + ty === 7 || tx + ty === 12) && tx > 2 && tx < TEXELS - 3 && ty > 2 && ty < TEXELS - 3;
      const gain = onRim ? 0.24 : glint ? 1.65 : 0.62;
      for (let c = 0; c < 3; c++) pixels[n * 3 + c] = encode(paint[n * 4 + c]! * light[c]! * gain);
      continue;
    }
    if (kind === Kind.stained) {
      const luma = lumaOf(r0, g0, b0);
      const isFrame = onRim || luma < 0.16;
      if (isFrame) {
        for (let c = 0; c < 3; c++) pixels[n * 3 + c] = encode(0.06 * light[c]!);
      } else {
        const glint = (tx + ty === 6 || tx + ty === 7 || tx + ty === 12) && tx > 2 && tx < TEXELS - 3 && ty > 2 && ty < TEXELS - 3;
        const prismIdx = Math.floor(((tx + ty) / (TEXELS * 2)) * 5) % 5;
        const tint: Rgb = prism ? STAIN_PRESETS[prismIdx]!.rgb : stain;
        const boost = 0.28 + 0.22 * glow + (glint ? 0.45 : 0);
        for (let c = 0; c < 3; c++) pixels[n * 3 + c] = encode(tint[c]! * (0.38 + 0.82 * Math.sqrt(luma)) * (light[c]! + boost) * 1.15);
      }
      continue;
    }
    if (kind === Kind.gold) {
      const luma = lumaOf(r0, g0, b0);
      const rel = Math.min(1.65, luma / 0.45);
      for (let c = 0; c < 3; c++) pixels[n * 3 + c] = encode(metal[c]! * rel * light[c]! * 1.42);
      continue;
    }
    const lavaEmit = kind === Kind.magma ? Math.max(0, r0 - b0 * 0.85 - 0.14) * (1.2 + 0.75 * glow) : 0;
    const emission = kind === Kind.lamp ? aux * (glow - 1) : lavaEmit;
    for (let c = 0; c < 3; c++) pixels[n * 3 + c] = encode(paint[n * 4 + c]! * (light[c]! + emission) * 1.55);
  }
  return pixels;
}

const mix = (a: Rgb, b: Rgb, t: number): Rgb => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

function torchPixels(light: Light) {
  const pixels = new Uint8ClampedArray(WIDE * TALL * 4);
  const cx = WIDE / 2;
  const setPx = (x: number, y: number, rgb: Rgb, shade: Rgb, emit = 0, scale = 1.48) => {
    if (x < 0 || x >= WIDE || y < 0 || y >= TALL) return;
    const boost = emit > 0 ? emit * (0.22 + 0.3 * light.glow) : 0;
    const at = (y * WIDE + x) * 4;
    pixels[at] = encode(rgb[0] * (shade[0] * scale + boost));
    pixels[at + 1] = encode(rgb[1] * (shade[1] * scale + boost));
    pixels[at + 2] = encode(rgb[2] * (shade[2] * scale + boost));
    pixels[at + 3] = 255;
  };
  // Use deterministic grain so relighting the torch preserves its texture
  const grain = (x: number, y: number, amp: number) => {
    const h = ((x * 73 + y * 137 + x * y * 19) & 15) / 15 - 0.5;
    return 1 + h * amp;
  };

  const isoPrism = (topCenterY: number, hw: number, h: number, topRgb: Rgb, sideRgb: Rgb, grainAmp: number, verticalBark = false) => {
    const topH = hw / 2;
    const yMin = Math.floor(topCenterY - topH);
    const yMax = Math.ceil(topCenterY + topH + h);
    for (let y = yMin; y <= yMax; y++) {
      for (let x = Math.floor(cx - hw); x < Math.ceil(cx + hw); x++) {
        const dx = x + 0.5 - cx;
        const absDx = Math.abs(dx);
        if (absDx > hw) continue;
        const topEdge = topCenterY - topH + absDx * 0.5;
        const frontEdge = topCenterY + topH - absDx * 0.5;
        const botEdge = frontEdge + h;
        const py = y + 0.5;
        if (py >= topEdge && py <= frontEdge) {
          const g = grain(x, y, grainAmp);
          const rim = py >= frontEdge - 1.0 ? 1.2 : 1;
          setPx(x, y, [topRgb[0] * g, topRgb[1] * g, topRgb[2] * g], light.top, 0, 1.48 * rim);
        } else if (py > frontEdge && py <= botEdge) {
          const left = dx < 0;
          const shade = left ? light.left : light.right;
          const seam = !left && absDx < 1.0 ? 0.82 : 1;
          const g = verticalBark
            ? grain(x, Math.floor(y / 2), grainAmp) * (0.9 + 0.18 * ((x + (left ? 0 : 1)) & 1))
            : grain(x, y, grainAmp);
          setPx(x, y, [sideRgb[0] * g, sideRgb[1] * g, sideRgb[2] * g], shade, 0, 1.45 * seam);
        }
      }
    }
  };

  const ironTop: Rgb = [0.16, 0.16, 0.17];
  const ironSide: Rgb = [0.12, 0.12, 0.13];
  const oakTop: Rgb = [0.28, 0.17, 0.1];
  const oakSide: Rgb = [0.22, 0.13, 0.08];

  // Align the base with the rest of the hotbar
  isoPrism(28.5, 7, 2.5, ironTop, ironSide, 0.24);
  isoPrism(16.5, 3.5, 11.5, oakTop, oakSide, 0.34, true);
  isoPrism(22.5, 4.5, 2.0, ironTop, ironSide, 0.2);
  isoPrism(14.5, 6.0, 3.0, [0.18, 0.08, 0.04], ironSide, 0.26);
  const prong = (px: number, py: number, shade: Rgb) => {
    setPx(px, py, ironSide, shade, 0, 1.55);
    setPx(px, py + 1, ironSide, shade, 0, 1.45);
    setPx(px, py + 2, ironSide, shade, 0, 1.35);
  };
  prong(10, 12, light.left);
  prong(11, 12, light.left);
  prong(20, 12, light.right);
  prong(21, 12, light.right);
  setPx(15, 15, ironSide, light.left, 0, 1.4);
  setPx(16, 15, ironSide, light.right, 0, 1.25);

  const flame = (x: number, y: number, rgb: Rgb, emit: number) => setPx(x, y, rgb, light.top, emit, 1.1);
  const ember: Rgb = [0.56, 0.18, 0.04];
  const outer: Rgb = [0.76, 0.34, 0.07];
  const mid: Rgb = [0.88, 0.56, 0.14];
  const core: Rgb = [0.96, 0.8, 0.36];
  for (let x = 13; x <= 18; x++) flame(x, 14, ember, 0.35);
  for (let x = 12; x <= 19; x++) flame(x, 13, outer, 0.55);
  for (let x = 13; x <= 18; x++) flame(x, 12, outer, 0.6);
  for (let x = 13; x <= 18; x++) flame(x, 11, outer, 0.62);
  for (let x = 14; x <= 18; x++) flame(x, 10, outer, 0.58);
  for (let x = 14; x <= 17; x++) flame(x, 9, outer, 0.55);
  flame(15, 8, ember, 0.45);
  flame(16, 8, outer, 0.5);
  flame(16, 7, ember, 0.4);

  for (let x = 14; x <= 17; x++) flame(x, 13, mid, 0.72);
  for (let x = 14; x <= 17; x++) flame(x, 12, mid, 0.78);
  for (let x = 14; x <= 17; x++) flame(x, 11, mid, 0.75);
  flame(15, 10, mid, 0.7);
  flame(16, 10, mid, 0.7);
  flame(15, 12, core, 0.88);
  flame(16, 12, core, 0.88);
  flame(15, 11, core, 0.84);
  flame(16, 11, core, 0.84);
  return pixels;
}

export function cubePixels(
  strip: Strip,
  kind: PaletteKind,
  light: Light,
  stain: Rgb = STAIN_PRESETS[0].rgb,
  prism = false,
  metal: Rgb = METAL_PRESETS[0].rgb,
) {
  if (kind === Kind.lamp) return torchPixels(light);
  const faces = [
    face(strip, kind, true, light.top, light.glow, stain, prism, metal),
    face(strip, kind, false, light.left, light.glow, stain, prism, metal),
    face(strip, kind, false, light.right, light.glow, stain, prism, metal),
  ];
  const pixels = new Uint8ClampedArray(WIDE * TALL * 4);

  // Face indices are 0 for background, then top, left and right
  const shows = new Uint8Array(WIDE * TALL);
  const half = TEXELS;
  const height = TALL - half;
  const put = (x: number, y: number, which: number, u: number, v: number) => {
    const from = (Math.min(TEXELS - 1, v) * TEXELS + Math.min(TEXELS - 1, u)) * 3;
    const at = (y * WIDE + x) * 4;
    for (let c = 0; c < 3; c++) pixels[at + c] = faces[which]![from + c]!;
    pixels[at + 3] = 255;
    shows[y * WIDE + x] = which + 1;
  };
  for (let y = 0; y < TALL; y++) {
    for (let x = 0; x < WIDE; x++) {
      const [px, py] = [x + 0.5, y + 0.5];
      const a = (px - half) / half + (py - half / 2) / (half / 2);
      const b = -(px - half) / half + (py - half / 2) / (half / 2);
      if (Math.abs(a) <= 1 && Math.abs(b) <= 1) {
        put(x, y, 0, Math.floor(((1 + a) / 2) * TEXELS), Math.floor(((1 - b) / 2) * TEXELS));
        continue;
      }
      const left = px <= half;
      const along = left ? px / half : (px - half) / half;
      const down = (py - (left ? half / 2 + along * (half / 2) : half - along * (half / 2))) / height;
      if (down >= 0 && down < 1) put(x, y, left ? 1 : 2, Math.floor(along * TEXELS), Math.floor(down * TEXELS));
    }
  }
  for (let y = 0; y < TALL - 1; y++) {
    for (let x = 1; x < WIDE; x++) {
      const here = shows[y * WIDE + x];
      const lift = here === 1 && shows[(y + 1) * WIDE + x]! > 1 ? 1.35 : here === 3 && shows[y * WIDE + x - 1] === 2 ? 0.8 : 1;
      for (let c = 0; c < 3; c++) pixels[(y * WIDE + x) * 4 + c] = pixels[(y * WIDE + x) * 4 + c]! * lift;
    }
  }
  return pixels;
}

// The settings panel reads pixels back to shade inactive choices
export function draw(
  canvas: HTMLCanvasElement,
  strip: ImageData,
  kind: PaletteKind,
  light: Light,
  stain: Rgb = STAIN_PRESETS[0].rgb,
  prism = false,
  metal: Rgb = METAL_PRESETS[0].rgb,
) {
  canvas.width = WIDE;
  canvas.height = TALL;
  canvas
    .getContext('2d', { willReadFrequently: true })!
    .putImageData(new ImageData(cubePixels(strip, kind, light, stain, prism, metal), WIDE, TALL), 0, 0);
}

const SUN: Rgb = [1, 0.95, 0.86];
const LOW_SUN: Rgb = [1, 0.72, 0.45];
const MOON: Rgb = [0.32, 0.38, 0.55];
const SKY: Rgb = [0.42, 0.47, 0.58];
const NIGHT_SKY: Rgb = [0.17, 0.2, 0.3];
const LEAST = 0.28;

// Light direction is in view space, with positive z toward the viewer
export function lightOf(towards: readonly number[], night: number): Light {
  const [x, y, z] = towards as [number, number, number];
  const low = Math.max(0, Math.min(1, 1 - y * 3));
  const sun = mix(mix(SUN, LOW_SUN, low), MOON, night);
  const sky = mix(SKY, NIGHT_SKY, night);
  const on = (nx: number, ny: number, nz: number): Rgb => {
    const lit = Math.max(0, nx * x + ny * y + nz * z);
    const channel = (c: number) => Math.max(LEAST, (sky[c]! + sun[c]! * lit) * 0.85);
    return [channel(0), channel(1), channel(2)];
  };
  return { top: on(0, 1, 0), left: on(-Math.SQRT1_2, 0, Math.SQRT1_2), right: on(Math.SQRT1_2, 0, Math.SQRT1_2), glow: 1 + night * 1.2 };
}
