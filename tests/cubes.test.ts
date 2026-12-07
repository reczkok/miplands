import { expect, test } from 'vitest';
import { Kind } from '../src/world/cells.ts';
import { brackenFaces, brackenTiles } from '../src/render/bracken.ts';
import { cubePixels, KINDS, TALL, WIDE } from '../src/app/cubes.ts';

test('the HUD samples the world atlas for every held block and draws a glowing torch icon', () => {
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
    if (kind !== Kind.lamp) {
      expect(pixels.every((value, i) => i % 4 === 0 || i % 4 === 3 || value === 0)).toBe(true);
    } else {
      const night = cubePixels({ width, data }, kind, { top: [0.3, 0.3, 0.3], left: [0.3, 0.3, 0.3], right: [0.3, 0.3, 0.3], glow: 2.2 });
      expect(night.some((value, i) => i % 4 === 0 && value > 200)).toBe(true);
    }
  }
});
