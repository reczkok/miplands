import manifest from '../../art/bracken/faces.json';
import { brackenPropTile, flowerInk } from './leaftile.ts';
import { Kind } from '../world/cells.ts';

type FaceNames = Record<Exclude<keyof typeof Kind, 'air'>, string | string[]>;
type Manifest = { faces: FaceNames; families: Record<string, string[]> };

function brackenAtlas({ faces, families }: Manifest) {
  const tiles: string[] = [];
  const ranges = new Map<string, number>();
  const widths: number[] = [];
  // The baker visits each named face once and keeps its interchangeable drawings together.
  for (const name of new Set(Object.values(faces).flat())) {
    const group = families[name] ?? [name];
    if (!group?.length || group.length > 4) throw new Error(`Bad Bracken face family: ${name}`);
    ranges.set(name, tiles.length);
    widths[tiles.length] = group.length;
    tiles.push(...group);
  }
  const slots: [number, number, number][] = [[0, 0, 0]];
  for (const kind of Object.keys(faces) as (keyof FaceNames)[]) {
    const face = faces[kind];
    const [top, side, base] = typeof face === 'string' ? [face, face, face] : face;
    slots[Kind[kind]] = [ranges.get(top!)!, ranges.get(side!)!, ranges.get(base!)!];
  }
  return { tiles, slots, widths };
}

const atlas = brackenAtlas(manifest);
export const { tiles: brackenTiles, slots: brackenFaces, widths: brackenWidths } = atlas;

// Broadleaf faces take their relief from the crown. Their own alpha is free for the flower.
export const flowerLayer = brackenFaces[Kind.leaf]![0];

// The PNG holds two opaque 32 by 32 squares per face. Decode once at load, preserving the
// mask under browser canvas premultiplication and the four-pixel plateaus of the approved set.
export function unpackBracken(strip: { width: number; height: number; data: Uint8Array | Uint8ClampedArray }) {
  const side = 32;
  const width = side * 4;
  const height = width * (brackenTiles.length + 1);
  if (strip.width !== side * 2 || strip.height !== brackenTiles.length * side) throw new Error('Incomplete Bracken strip');
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < brackenTiles.length * side; y++) {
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
  data.set(brackenPropTile(), brackenTiles.length * width * width * 4);
  return { data, width, height };
}

export function brackenPictures(strip: Pick<ImageData, 'width' | 'data'>) {
  const side = strip.width;
  const size = side * side * 4;
  return Array.from({ length: brackenTiles.length + 1 }, (_, i) => {
    const pixels = new Uint8Array(strip.data.buffer, strip.data.byteOffset + i * size, size);
    return { width: side, height: side, pixels: i === flowerLayer ? flowerInk(pixels, side) : pixels };
  });
}
