import { readFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { expect, it } from 'vitest';
import manifest from '../art/bracken/faces.json';
import { brackenFaces, brackenPictures, brackenTiles, brackenWidths, flowerLayer, unpackBracken } from '../src/render/bracken.ts';
import { Kind } from '../src/world/cells.ts';

const read = (path: string) => PNG.sync.read(readFileSync(new URL(path, import.meta.url)));

it('routes each visible kind to contiguous variants on its top, side and bottom', () => {
  expect(Object.keys(manifest.faces).sort()).toEqual(
    Object.keys(Kind)
      .filter((key) => key !== 'air')
      .sort(),
  );
  for (const [kind, face] of Object.entries(manifest.faces)) {
    const names = typeof face === 'string' ? [face, face, face] : face;
    for (const [side, key] of names.entries()) {
      const first = brackenFaces[Kind[kind as keyof typeof Kind]]![side]!;
      const family = key as keyof typeof manifest.families;
      expect(brackenTiles.slice(first, first + brackenWidths[first]!)).toEqual(manifest.families[family] ?? [key]);
    }
  }
});

it('uploads the native Bracken pigment, every relief byte and its per-face masks', () => {
  const disk = read('../public/blocks.png');
  const world = unpackBracken(disk);
  const width = world.width;
  expect([disk.width, disk.height]).toEqual([64, brackenTiles.length * 32]);
  expect(world.height).toBe((brackenTiles.length + 1) * width);
  const linear = Array.from({ length: 256 }, (_, v) => {
    const s = v / 255;
    return Math.round(255 * (s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4));
  });
  for (const [index, tile] of brackenTiles.entries()) {
    const source = read(`../art/bracken/${tile}.png`);
    expect([source.width, source.height]).toEqual([32, 32]);
    const alpha = new Set<number>();
    let exact = true;
    for (let y = 0; y < width; y++) {
      for (let x = 0; x < width; x++) {
        const sx = Math.floor(x / 4),
          sy = Math.floor(y / 4);
        const pixel = ((index * width + y) * width + x) * 4;
        const texel = (sy * 32 + sx) * 4;
        for (let c = 0; c < 3; c++) exact &&= world.data[pixel + c] === linear[source.data[texel + c]!];
        const aux = world.data[pixel + 3]!;
        exact &&= aux === disk.data[((index * 32 + sy) * 64 + sx + 32) * 4];
        alpha.add(aux);
      }
    }
    expect(exact, tile).toBe(true);
    if (tile === 'grass-side' || tile === 'lamp' || tile === 'lamp-cap') expect(alpha, tile).toEqual(new Set([0, 255]));
    else if (tile === 'lamp-base') expect(alpha).toEqual(new Set([0]));
    else expect(alpha.size, tile).toBeGreaterThan(1);
  }
});

it('packs blades, crown openings and stone relief in the shared prop layer', () => {
  const after = unpackBracken(read('../public/blocks.png'));
  const start = brackenTiles.length * 128 * 128 * 4;
  const leaf = read('../art/bracken/props/crown.png');
  const grass = read('../art/bracken/props/blades.png');
  let masks = true;
  const levels = Array.from({ length: 4 }, () => new Set<number>());
  for (let y = 0; y < 128; y++)
    for (let x = 0; x < 128; x++) {
      const at = start + (y * 128 + x) * 4;
      masks &&= (after.data[at + 1] === 0) === (leaf.data[((y >> 1) * 64 + (x >> 1)) * 4 + 3] === 255);
      masks &&= (after.data[at + 2] !== 0) === (grass.data[((y >> 2) * 32 + (x >> 2)) * 4 + 3] === 255);
      levels.forEach((seen, c) => seen.add(after.data[at + c]!));
    }
  expect(masks).toBe(true);
  expect(levels.every((seen) => seen.size >= 4)).toBe(true);
});

it('puts the flower silhouette only in the unused broadleaf alpha at upload', () => {
  const sprite = read('../art/bracken/props/flower.png');
  const strip = unpackBracken(read('../public/blocks.png'));
  const side = strip.width;
  const pictures = brackenPictures(strip);
  expect(flowerLayer).toBe(brackenFaces[Kind.leaf]![0]);
  for (const [layer, picture] of pictures.entries()) {
    if (layer !== flowerLayer) {
      expect(picture.pixels.buffer).toBe(strip.data.buffer);
      continue;
    }
    const base = layer * side * side * 4;
    let matches = true;
    for (let y = 0; y < side; y++)
      for (let x = 0; x < side; x++) {
        const dst = 4 * (y * side + x);
        const src = 4 * (Math.floor((y * sprite.height) / side) * sprite.width + Math.floor((x * sprite.width) / side));
        matches &&= (picture.pixels[dst + 3] !== 0) === (sprite.data[src + 3] !== 0);
        for (let c = 0; c < 3; c++) matches &&= picture.pixels[dst + c] === strip.data[base + dst + c];
      }
    expect(matches).toBe(true);
  }
});
