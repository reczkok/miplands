import { expect, test } from 'vitest';
import { brackenFaces, brackenTiles } from '../src/render/bracken.ts';
import { cubePixels, KINDS, TALL, WIDE } from '../src/app/cubes.ts';

test('the HUD samples the world atlas for every held block', () => {
  const width = 16;
  for (const kind of KINDS) {
    const data = new Uint8ClampedArray(brackenTiles.length * width * width * 4);
    const [top, side] = brackenFaces[kind]!;
    for (const layer of [top, side]) {
      for (let i = 0; i < width * width; i++) data[(layer * width * width + i) * 4] = 255;
    }
    const pixels = cubePixels({ width, data }, kind, { top: [1, 1, 1], left: [1, 1, 1], right: [1, 1, 1], glow: 1 });
    expect(pixels.length).toBe(WIDE * TALL * 4);
    expect(pixels.some((value, i) => i % 4 === 0 && value > 0)).toBe(true);
    expect(pixels.every((value, i) => i % 4 === 0 || i % 4 === 3 || value === 0)).toBe(true);
  }
});
