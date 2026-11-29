/**
 * The blocks the HUD shows, as pixel-art cubes drawn from the faces' own patterns, lit by the sky:
 * a 2:1 cube of `TEXELS` texels a face, every texel on whole cells so it scales up crisp. It reads
 * nothing of the world but `public/blocks.png`, so the loading screen draws them before the world
 * is up.
 */
import { Kind } from './cells.ts';

/** What keys 1 to 9 place, in order, and their names. */
export const KINDS = [Kind.soil, Kind.stone, Kind.sand, Kind.grass, Kind.lamp, Kind.wood, Kind.leaf, Kind.spring, Kind.drain] as const;
export const NAMES = ['soil', 'stone', 'sand', 'moss', 'lamp', 'wood', 'leaf', 'spring', 'drain'] as const;

type Rgb = readonly [number, number, number];

/** The kinds' linear colours, as `COLORS` in land.ts has them, which a test holds them to. */
export const TINTS: Readonly<Record<(typeof KINDS)[number], Rgb>> = {
  [Kind.soil]: [0.2, 0.115, 0.065],
  [Kind.stone]: [0.22, 0.2, 0.175],
  [Kind.sand]: [0.46, 0.37, 0.23],
  [Kind.grass]: [0.06, 0.135, 0.03],
  [Kind.lamp]: [1, 0.55, 0.2],
  [Kind.wood]: [0.07, 0.045, 0.03],
  [Kind.leaf]: [0.035, 0.115, 0.025],
  [Kind.spring]: [0.38, 0.44, 0.47],
  [Kind.drain]: [0.09, 0.09, 0.1],
};
/** The pattern layers of a kind's top and sides, as the faces read them: a grass side and a trunk's end have their own. */
const LAYERS: Readonly<Record<number, readonly [top: number, side: number]>> = {
  [Kind.grass]: [Kind.grass, 0],
  [Kind.wood]: [13, Kind.wood],
  [Kind.spring]: [Kind.stone, Kind.stone],
  [Kind.drain]: [Kind.lamp, Kind.lamp],
};
/** Texels along a face's edge, and how much a texel's pattern lifts its colour, more than the faces' as so few texels flatten it. */
const TEXELS = 8;
const DETAIL = 4;
/** A cube's size in texels: twice its edge across, and its top's height and its side's. */
export const WIDE = TEXELS * 2;
export const TALL = TEXELS * 2 + TEXELS / 4;

/** The light on a cube's top and the faces to the left and the right, a colour each where 1 is full. */
export interface Light {
  top: Rgb;
  left: Rgb;
  right: Rgb;
  /** How much brighter a lamp's glass shows, at night. */
  glow: number;
}

/** The patterns' strip, decoded once for every caller. */
let strip: Promise<ImageData> | undefined;
export function patterns(url: string) {
  strip ??= (async () => {
    const image = await createImageBitmap(await (await fetch(url)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const context = new OffscreenCanvas(image.width, image.height).getContext('2d', { willReadFrequently: true })!;
    context.drawImage(image, 0, 0);
    return context.getImageData(0, 0, image.width, image.height);
  })();
  return strip;
}

const encode = (c: number) => {
  const v = Math.max(0, Math.min(1, c));
  return Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055));
};

/**
 * One face's texels: the kind's colour, its pattern's detail lifted, under `light`, each kind
 * brought to the same brightness on a fully lit face, as an icon wants and the world does not.
 * A grass side turns to turf and a lamp to glass where the pattern's mask says, as the faces do.
 */
function face(strip: ImageData, kind: (typeof KINDS)[number], top: boolean, light: Rgb, glow: number) {
  const side = strip.width;
  const layer = (LAYERS[kind] ?? [kind, kind])[top ? 0 : 1];
  const step = side / TEXELS;
  const lift = Math.min(3.5, 0.8 / Math.max(...TINTS[kind]));
  const texels = new Uint8ClampedArray(TEXELS * TEXELS * 3);
  for (let y = 0; y < TEXELS; y++) {
    for (let x = 0; x < TEXELS; x++) {
      let [detail, mask] = [0, 0];
      for (let sy = y * step; sy < (y + 1) * step; sy++) {
        for (let sx = x * step; sx < (x + 1) * step; sx++) {
          const at = ((layer * side + sy) * side + sx) * 4;
          detail += strip.data[at]!;
          mask += strip.data[at + 1]!;
        }
      }
      [detail, mask] = [detail / (step * step * 255), mask / (step * step * 255)];
      let color = TINTS[kind];
      if (kind === Kind.grass && !top) color = mix(TINTS[Kind.soil], TINTS[Kind.grass], mask);
      const lit = kind === Kind.lamp && mask > 0.5 ? glow : 1;
      if (kind === Kind.lamp) color = mix(TINTS[Kind.wood], TINTS[Kind.lamp], mask);
      // A drain's opening is barred every other texel
      if (kind === Kind.drain) color = mix(TINTS[Kind.drain], [0.004, 0.004, 0.004], x % 2 && y % 2 ? mask : 0);
      const shade = Math.max(1 + (detail * 2 - 1) * DETAIL, 0.35) * lift;
      for (let c = 0; c < 3; c++) texels[(y * TEXELS + x) * 3 + c] = encode(color[c]! * shade * Math.max(light[c]!, lit - 1 + light[c]!));
    }
  }
  return texels;
}
const mix = (a: Rgb, b: Rgb, t: number): Rgb => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

/**
 * Draws a kind's cube into `canvas`, `WIDE` by `TALL`: the top a diamond twice as wide as tall,
 * the two sides under it, a lit rim where the top meets them and a dark seam where they meet.
 */
export function draw(canvas: HTMLCanvasElement, strip: ImageData, kind: (typeof KINDS)[number], light: Light) {
  canvas.width = WIDE;
  canvas.height = TALL;
  const faces = [face(strip, kind, true, light.top, light.glow), face(strip, kind, false, light.left, light.glow), face(strip, kind, false, light.right, light.glow)];
  const image = new ImageData(WIDE, TALL);
  /** Which face each pixel shows: 0 none, then the top, the left and the right. */
  const shows = new Uint8Array(WIDE * TALL);
  const half = TEXELS;
  const height = TALL - half;
  const put = (x: number, y: number, which: number, u: number, v: number) => {
    const from = (Math.min(TEXELS - 1, v) * TEXELS + Math.min(TEXELS - 1, u)) * 3;
    const at = (y * WIDE + x) * 4;
    for (let c = 0; c < 3; c++) image.data[at + c] = faces[which]![from + c]!;
    image.data[at + 3] = 255;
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
      for (let c = 0; c < 3; c++) image.data[(y * WIDE + x) * 4 + c] = image.data[(y * WIDE + x) * 4 + c]! * lift;
    }
  }
  canvas.getContext('2d')!.putImageData(image, 0, 0);
}

/** The sun's light and the sky's on a cube, by day and by the moon, at a luminance of 1. */
const SUN: Rgb = [1, 0.95, 0.86];
const LOW_SUN: Rgb = [1, 0.72, 0.45];
const MOON: Rgb = [0.32, 0.38, 0.55];
const SKY: Rgb = [0.42, 0.47, 0.58];
const NIGHT_SKY: Rgb = [0.17, 0.2, 0.3];
/** The least light on a face, so a cube still reads on the darkest night. */
const LEAST = 0.28;

/**
 * The light on a cube from the light's direction `towards` as the view sees it, right, up and
 * towards the eye, and how far the night has come, from 0 to 1.
 */
export function lightOf(towards: readonly number[], night: number): Light {
  const [x, y, z] = towards as [number, number, number];
  const low = Math.max(0, Math.min(1, 1 - y * 3));
  const sun = mix(mix(SUN, LOW_SUN, low), MOON, night);
  const sky = mix(SKY, NIGHT_SKY, night);
  const on = (nx: number, ny: number, nz: number): Rgb => {
    const lit = Math.max(0, nx * x + ny * y + nz * z);
    return [0, 1, 2].map((c) => Math.max(LEAST, (sky[c]! + sun[c]! * lit) * 0.85)) as unknown as Rgb;
  };
  return { top: on(0, 1, 0), left: on(-Math.SQRT1_2, 0, Math.SQRT1_2), right: on(Math.SQRT1_2, 0, Math.SQRT1_2), glow: 1 + night * 1.2 };
}
