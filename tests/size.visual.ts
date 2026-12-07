import { expect, it } from 'vitest';
import { UPSCALE } from '../src/app/scene.ts';
import { VIEWS } from '../src/app/views.ts';
import { place, stage } from './shoot.ts';

const [WIDTH, HEIGHT] = [2560, 1440];
/** The tiles the picture's tone is compared in, 16 by 16 of them. */
const [TILE_W, TILE_H] = [160, 90];
/**
 * How far any tile's mean luma may move from factor 1's when the world is drawn smaller. Keyed on
 * the drawn pixel, the land's look moved hero-noon's tiles by up to 12.6% at 1.25 and 22.5% at 1.5
 * while the whole view's mean moved by 0.03%; keyed on the shown pixel, by 1.3 and 2.2%.
 */
const LIMIT = 0.03;

/** Each tile's mean luma. */
function tilesOf(pixels: Uint8Array) {
  const tiles = new Float64Array((WIDTH / TILE_W) * (HEIGHT / TILE_H));
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const at = (y * WIDTH + x) * 4;
      tiles[Math.floor(y / TILE_H) * (WIDTH / TILE_W) + Math.floor(x / TILE_W)]! +=
        0.2126 * pixels[at]! + 0.7152 * pixels[at + 1]! + 0.0722 * pixels[at + 2]!;
    }
  }
  return tiles.map((sum) => sum / (TILE_W * TILE_H));
}

it("keeps the picture's tone when the world is drawn 1.5 times smaller", async () => {
  for (const name of ['hero-noon', 'shore', 'wood-floor']) {
    let reference: Float64Array | undefined;
    for (const upscale of [1, UPSCALE]) {
      const shot = await stage(WIDTH, HEIGHT, { upscale });
      await place(
        shot,
        VIEWS.find((view) => view.name === name)!,
      );
      await shot.run(96, 0);
      const tiles = tilesOf(await shot.pixels());
      shot.destroy();
      if (!reference) {
        reference = tiles;
        continue;
      }
      const worst = Math.max(...tiles.map((tile, n) => Math.abs(tile / Math.max(reference![n]!, 1) - 1)));
      expect(worst, `${name} at ${upscale}: worst tile`).toBeLessThanOrEqual(LIMIT);
    }
  }
}, 1_800_000);
