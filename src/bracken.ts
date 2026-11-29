import faces from '../art/bracken-faces.json';
import { Kind } from './cells.ts';

const shape: Record<Exclude<keyof typeof Kind, 'air'>, string | string[]> = faces;
export const brackenTiles = [...new Set(Object.values(shape).flat())];
export const brackenFaces: [number, number, number][] = [[0, 0, 0]];
for (const key of Object.keys(shape) as (keyof typeof shape)[]) {
  const face = shape[key];
  const [top, side, base] = typeof face === 'string' ? [face, face, face] : face;
  brackenFaces[Kind[key]] = [brackenTiles.indexOf(top!), brackenTiles.indexOf(side!), brackenTiles.indexOf(base!)];
}

// The PNG holds two opaque 32 by 32 squares per face. Decode once at load, preserving the
// mask under browser canvas premultiplication and the four-pixel plateaus of the approved set.
export function unpackBracken(strip: { width: number; height: number; data: Uint8Array | Uint8ClampedArray }) {
  const side = 32;
  const width = side * 4;
  const height = width * (brackenTiles.length + 1);
  if (strip.width !== side * 2 || strip.height !== height / 4) throw new Error('Incomplete Bracken strip');
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < strip.height; y++) {
    const row = y * 4 * width * 4;
    for (let x = 0; x < side; x++) {
      const src = (y * strip.width + x) * 4;
      const at = row + x * 16;
      for (let i = at; i < at + 16; i += 4) {
        data[i] = strip.data[src]!;
        data[i + 1] = strip.data[src + 1]!;
        data[i + 2] = strip.data[src + 2]!;
        data[i + 3] = strip.data[src + side * 4]!;
      }
    }
    for (let n = 1; n < 4; n++) data.copyWithin(row + n * width * 4, row, row + width * 4);
  }
  return { data, width, height };
}

export function brackenPictures(strip: ImageData) {
  const side = strip.width;
  const size = side * side * 4;
  return Array.from({ length: brackenTiles.length + 1 }, (_, i) => ({
    width: side,
    height: side,
    pixels: new Uint8Array(strip.data.buffer, strip.data.byteOffset + i * size, size),
  }));
}
