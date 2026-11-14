import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { FAR, FOV, nearFor } from '../src/scene.ts';
import { FROXELS, SLICES } from '../src/sky.ts';
import { depthsOf, halvesOf, stage } from './shoot.ts';
import { VIEWS } from '../src/views.ts';
import { place } from './shoot.ts';

const [WIDTH, HEIGHT] = [1280, 720];
const VIEW = VIEWS.find(({ name }) => name === 'dusk-lakes')!;
/** The columns of the picture each fit of the haze takes, and the bins of a slice's length. */
const BLOCK = 64;
const BINS = 16;
const DEGREE = 5;

/** The least-squares polynomial of `DEGREE` through the points, by its normal equations. */
function fit(xs: number[], ys: number[]) {
  const n = DEGREE + 1;
  const matrix = Array.from({ length: n }, () => new Float64Array(n + 1));
  xs.forEach((x, at) => {
    const powers = Array.from({ length: n }, (_, k) => x ** k);
    for (let row = 0; row < n; row++) {
      for (let column = 0; column < n; column++) matrix[row]![column]! += powers[row]! * powers[column]!;
      matrix[row]![n]! += powers[row]! * ys[at]!;
    }
  });
  for (let pivot = 0; pivot < n; pivot++) {
    for (let row = pivot + 1; row < n; row++) {
      const scale = matrix[row]![pivot]! / matrix[pivot]![pivot]!;
      for (let column = pivot; column <= n; column++) matrix[row]![column]! -= scale * matrix[pivot]![column]!;
    }
  }
  const terms = new Float64Array(n);
  for (let row = n - 1; row >= 0; row--) {
    let sum = matrix[row]![n]!;
    for (let column = row + 1; column < n; column++) sum -= matrix[row]![column]! * terms[column]!;
    terms[row] = sum / matrix[row]![row]!;
  }
  return (x: number) => terms.reduce((sum, term, k) => sum + term * x ** k, 0);
}

/**
 * How much the picture's light steps with the air's slices: over each block of columns, ln of the
 * luminance against ln of the distance, less a smooth fit, averaged by where in its slice each
 * pixel lies, from the highest bin to the lowest, in percent of the light.
 */
async function bandOf(referenceAir: boolean) {
  const shot = await stage(WIDTH, HEIGHT, { referenceAir });
  await place(shot, VIEW);
  const { root, loam } = shot;
  const colors = await halvesOf(root, root.unwrap(loam.screen.textures.hdr)!);
  const depths = await depthsOf(root, root.unwrap(loam.screen.textures.depth)!);
  shot.destroy();
  const near = nearFor(VIEW.lift!);
  const [tall, wide] = [Math.tan(FOV / 2), (Math.tan(FOV / 2) * WIDTH) / HEIGHT];
  const sums = new Float64Array(BINS);
  const counts = new Float64Array(BINS);
  for (let left = 0; left < WIDTH; left += BLOCK) {
    const [xs, ys, phases]: number[][] = [[], [], []];
    for (let y = 0; y < HEIGHT; y++) {
      for (let x = left; x < left + BLOCK; x++) {
        const at = y * WIDTH + x;
        const depth = depths[at]!;
        const light = 0.2126 * colors[at * 4]! + 0.7152 * colors[at * 4 + 1]! + 0.0722 * colors[at * 4 + 2]!;
        const across = (((x + 0.5) / WIDTH) * 2 - 1) * wide;
        const down = (1 - ((y + 0.5) / HEIGHT) * 2) * tall;
        const distance = ((FAR * near) / (FAR - depth * (FAR - near))) * Math.hypot(1, across, down);
        if (depth >= 0.99999 || distance < 50 || distance > SLICES[1] || light <= 0) continue;
        xs.push(Math.log(distance));
        ys.push(Math.log(light));
        const slice = (Math.log(Math.max(distance, SLICES[0]) / SLICES[0]) / Math.log(SLICES[1] / SLICES[0])) * (FROXELS[2] - 1);
        phases.push(slice - Math.floor(slice));
      }
    }
    if (xs.length < 50) continue;
    // Centred and scaled, so the powers stay well conditioned
    const middle = xs.reduce((a, b) => a + b) / xs.length;
    const spread = Math.max(...xs.map((x) => Math.abs(x - middle)), 1e-6);
    const scaled = xs.map((x) => (x - middle) / spread);
    const smooth = fit(scaled, ys);
    scaled.forEach((x, at) => {
      const bin = Math.min(Math.floor(phases[at]! * BINS), BINS - 1);
      sums[bin] += ys[at]! - smooth(x);
      counts[bin]++;
    });
  }
  const means = Array.from(sums, (sum, bin) => sum / Math.max(counts[bin]!, 1));
  return (Math.max(...means) - Math.min(...means)) * 100;
}

/**
 * The air's bands over the lakes at dusk: how far the picture's light steps with the volume's
 * slices, beside the same measure over the air filled analytically, which has no slices, the
 * floor the land's own texture sets. 128 slices from 32 cells held it at the floor, about 1.5%.
 */
it('measures the air banding with its slices', async () => {
  const [sliced, floor] = [await bandOf(false), await bandOf(true)];
  writeFileSync('shots/bands.txt', `dusk-lakes: band ${sliced.toFixed(2)}% with the volume, ${floor.toFixed(2)}% analytic\n`);
}, 600_000);
