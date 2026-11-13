import { it } from 'vitest';
import { HEIGHT_MASK, KIND_MASK, KIND_SHIFT, SEA, TREE_SHIFT } from '../src/cells.ts';
import { SPAN } from '../src/terrain.ts';
import { savePng, stage } from './shoot.ts';

const COLORS: Record<number, [number, number, number]> = {
  1: [110, 80, 55],
  2: [125, 125, 140],
  3: [215, 195, 140],
  4: [70, 150, 50],
  7: [35, 100, 40],
  8: [240, 240, 250],
  9: [25, 80, 45],
  10: [80, 120, 40],
  11: [150, 70, 30],
  13: [45, 40, 45],
  14: [175, 85, 50],
  16: [50, 45, 50],
};

/**
 * The amplitude of the land's relief at about `wavelength` cells on a level's map, over mountain
 * columns: the median size of the difference between box means a quarter and a half wavelength
 * wide, scaled so a sine of amplitude A reads A and a lone cliff barely moves it.
 */
function reliefOf(maps: ArrayLike<number>, level: number, wavelength: number) {
  const heights = Float64Array.from({ length: SPAN * SPAN }, (_, at) => maps[level * SPAN * SPAN + at]! & HEIGHT_MASK);
  const sums = new Float64Array((SPAN + 1) * (SPAN + 1));
  for (let z = 0; z < SPAN; z++) {
    for (let x = 0; x < SPAN; x++) {
      sums[(z + 1) * (SPAN + 1) + x + 1] = heights[z * SPAN + x]! + sums[z * (SPAN + 1) + x + 1]! + sums[(z + 1) * (SPAN + 1) + x]! - sums[z * (SPAN + 1) + x]!;
    }
  }
  const mean = (x: number, z: number, r: number) =>
    (sums[(z + r + 1) * (SPAN + 1) + x + r + 1]! - sums[(z - r) * (SPAN + 1) + x + r + 1]! - sums[(z + r + 1) * (SPAN + 1) + x - r]! + sums[(z - r) * (SPAN + 1) + x - r]!) /
    ((2 * r + 1) * (2 * r + 1));
  const near = Math.round(wavelength / 4 / (1 << level));
  const far = 2 * near;
  const bands: number[] = [];
  for (let z = far; z < SPAN - far; z++) {
    for (let x = far; x < SPAN - far; x++) {
      if (heights[z * SPAN + x]! < SEA + 250) continue;
      bands.push(Math.abs(mean(x, z, near) - mean(x, z, far)));
    }
  }
  bands.sort((a, b) => a - b);
  return (bands[bands.length >> 1] ?? 0) / 0.45;
}

/**
 * How many of a level's columns stand as towers: higher than all four beside them by more than
 * the step its rings still smooth, so they draw as a block on a peak rather than its tip.
 */
function towersOf(maps: ArrayLike<number>, level: number) {
  const height = (x: number, z: number) => maps[(level * SPAN + z) * SPAN + x]! & HEIGHT_MASK;
  const step = (level >= 4 ? 4 : 1.5) * (1 << level);
  let towers = 0;
  for (let z = 1; z < SPAN - 1; z++) {
    for (let x = 1; x < SPAN - 1; x++) {
      const most = Math.max(height(x - 1, z), height(x + 1, z), height(x, z - 1), height(x, z + 1));
      if (height(x, z) - most > step) towers++;
    }
  }
  return towers;
}

/**
 * How many columns of a level's map stand as needles: falling more than `STEEPER` cells a cell to
 * the column `REACH` cells off on six of the eight sides, where even a horn's tip joins its ridge
 * on more than two.
 */
function needlesOf(maps: ArrayLike<number>, level: number) {
  const [REACH, STEEPER] = [3, 3];
  const height = (x: number, z: number) => maps[(level * SPAN + z) * SPAN + x]! & HEIGHT_MASK;
  const ways = [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]] as const;
  let needles = 0;
  for (let z = REACH; z < SPAN - REACH; z++) {
    for (let x = REACH; x < SPAN - REACH; x++) {
      const falls = ways.filter(([dx, dz]) => height(x, z) - height(x + dx * REACH, z + dz * REACH) > REACH * STEEPER * (1 << level));
      if (falls.length >= 6) needles++;
    }
  }
  return needles;
}

/** A map of the land from above, one level a picture, north up: for choosing where to stand. `HILL=1` shades it grey in raking light. */
it('maps the land', async () => {
  const shot = await stage(64, 64);
  const { loam } = shot;
  const [cx, cz] = (process.env.AT ?? '0,0').split(',').map(Number) as [number, number];
  loam.player.position.splice(0, 3, cx, 100, cz);
  await shot.run(2);
  const maps = await loam.terrain.maps.read();
  for (const level of [0, 4, 6]) {
    const heights = Array.from(maps.slice(level * SPAN * SPAN, (level + 1) * SPAN * SPAN), (c: number) => c & HEIGHT_MASK).sort((a, b) => a - b);
    console.log(`level ${level}: heights ${[0, 0.5, 0.9, 0.99, 1].map((f) => heights[Math.min(heights.length - 1, Math.floor(f * heights.length))]).join(' / ')}`);
  }
  console.log(`relief over ${SEA + 250}: ${[700, 350, 175, 90].map((wavelength, at) => `±${Math.round(reliefOf(maps, 3 - at, wavelength))} at ${wavelength}`).join(', ')}`);
  console.log(`towers on levels 0 to 5: ${[0, 1, 2, 3, 4, 5].map((level) => towersOf(maps, level)).join(' / ')}`);
  console.log(`needles on levels 0 to 5: ${[0, 1, 2, 3, 4, 5].map((level) => needlesOf(maps, level)).join(' / ')}`);
  for (const level of (process.env.LEVELS ?? '6,4,2').split(',').map(Number)) {
    const scale = 3;
    const pixels = new Uint8Array(SPAN * SPAN * scale * scale * 4);
    for (let z = 0; z < SPAN; z++) {
      for (let x = 0; x < SPAN; x++) {
        const at = (level * SPAN + z) * SPAN + x;
        const column = maps[at]!;
        const height = column & HEIGHT_MASK;
        const west = maps[at - (x > 0 ? 1 : 0)]! & HEIGHT_MASK;
        const north = maps[at - (z > 0 ? SPAN : 0)]! & HEIGHT_MASK;
        let [r, g, b] = COLORS[(column >> KIND_SHIFT) & KIND_MASK] ?? [255, 0, 255];
        if ((column >>> TREE_SHIFT) & 7) [r, g, b] = [30, 90, 40];
        let shade = 0.45 + height / 1800 + ((height - west) + (height - north)) * (0.12 / (1 << level)) * 4;
        if (height < SEA) {
          [r, g, b] = [40, 110, 150];
          shade = 0.5 + height / 80;
        } else if (process.env.HILL) {
          // Raking light from the north-west, over grey land, for reading its drainage
          [r, g, b] = [200, 200, 200];
          const [sx, sz] = [(height - west) / (1 << level), (height - north) / (1 << level)];
          shade = Math.max(0.08, (sx + sz + 0.8) / Math.sqrt(sx * sx + sz * sz + 1) / Math.sqrt(2.64)) * 1.2;
        }
        for (let sy = 0; sy < scale; sy++) {
          for (let sx = 0; sx < scale; sx++) {
            const to = ((z * scale + sy) * SPAN * scale + x * scale + sx) * 4;
            pixels[to] = Math.min(255, r * shade);
            pixels[to + 1] = Math.min(255, g * shade);
            pixels[to + 2] = Math.min(255, b * shade);
            pixels[to + 3] = 255;
          }
        }
      }
    }
    savePng(`map-${level}`, SPAN * scale, SPAN * scale, pixels);
  }
  shot.destroy();
});
