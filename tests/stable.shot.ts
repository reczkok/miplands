import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { changeOf, marked, savePng, stage } from './shoot.ts';
import { hover } from '../src/views.ts';

const [WIDTH, HEIGHT] = [1280, 720];

/** The mean distance of a pixel's brightness from its eight neighbours' mean, over the pixels `marks` has red in. */
function grainOf(pixels: Uint8Array, marks: Uint8Array) {
  const bright = (x: number, y: number) => {
    const at = (y * WIDTH + x) * 4;
    return (pixels[at]! + pixels[at + 1]! + pixels[at + 2]!) / 3;
  };
  let sum = 0;
  let count = 0;
  for (let y = 1; y < HEIGHT - 1; y++) {
    for (let x = 1; x < WIDTH - 1; x++) {
      if (!marks[(y * WIDTH + x) * 4]) continue;
      let around = 0;
      for (const [dx, dy] of [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]] as const) around += bright(x + dx, y + dy);
      sum += Math.abs(bright(x, y) - around / 8);
      count++;
    }
  }
  return sum / Math.max(count, 1);
}

/**
 * The stability measure: with the camera and time held still, the share of pixels that change
 * between frames, on the ground, from a height, at the far shore and from high above; and the
 * grain where two levels trade pixels. `DIFF=1` saves where they change, `ONLY=shore` takes some.
 */
it('measures flicker', async () => {
  const notes: string[] = [];
  const views = [
    ['ground', -0.15, 1.7, 17, 0],
    ['height', -0.05, 40, 17, 0],
    // The far shore across the lake, low over the water, and shores seen from high above
    ['shore', -0.015, 1.7, 17, 0],
    ['altitude', -0.3, 320, 17, 0],
    // Gentle slopes in shade at middle distance, where steps' risers draw contour lines
    ['contours', -0.2, 40, 17.6, 0.55],
    // Standing in the grass, looking straight down and half way down, at noon and a low sun
    ['down-noon', -1.55, 1.7, 12, 0],
    ['down-golden', -1.55, 1.7, 17.6, 0],
    ['slant-noon', -0.79, 1.7, 12, 0],
    ['slant-golden', -0.79, 1.7, 17.6, 0],
  ] as const;
  for (const [name, pitch, lift, hour, turn] of views.filter(([name]) => !process.env.ONLY || process.env.ONLY.split(',').includes(name))) {
    const shot = await stage(WIDTH, HEIGHT);
    const { loam } = shot;
    const { player } = loam;
    loam.day.hour = hour;
    const [x, z] = [Math.floor(player.position[0]), Math.floor(player.position[2])];
    player.toggleFlying();
    player.face(player.yaw + turn, pitch);
    for (let n = 0; n < 40 && !(loam.blocks.ready && loam.blocks.ground(x, z) > 0); n++) await shot.run(1);
    // The scene sets the player on the ground in the frame after the land arrives
    await shot.run(1);
    hover(player, loam.blocks.ground(x, z), lift);
    await shot.run(6, 1 / 30);
    loam.settle();
    await shot.run(60, 0);
    let last = await shot.pixels();
    const shares: number[] = [];
    const changed = new Uint8Array(last.length);
    for (let frame = 0; frame < 8; frame++) {
      await shot.run(1, 0);
      const now = await shot.pixels();
      shares.push(changeOf(last, now, changed).share);
      last = now;
    }
    const mean = shares.reduce((a, b) => a + b) / shares.length;
    let note = `${name}: ${(mean * 100).toFixed(3)}% of pixels change a frame (worst ${(Math.max(...shares) * 100).toFixed(3)}%)`;
    // The grain where levels trade pixels, in the views that reach them: how far a pixel there
    // stands from its neighbours' mean, against the same with either level alone
    if (pitch > -0.5) {
      loam.showBands('finer');
      await shot.run(40, 0);
      const finer = await shot.pixels();
      loam.showBands('coarser');
      await shot.run(40, 0);
      const coarser = await shot.pixels();
      loam.showBands();
      await shot.run(40, 0);
      const both = await shot.pixels();
      const band = new Uint8Array(finer.length);
      changeOf(finer, coarser, band);
      const grain = [both, finer, coarser].map((pixels) => grainOf(pixels, band).toFixed(2));
      note += `; band grain ${grain[0]} (finer ${grain[1]}, coarser ${grain[2]})`;
    }
    notes.push(note);
    if (process.env.DIFF) {
      savePng(`flicker-${name}`, WIDTH, HEIGHT, marked(last, changed));
    }
    shot.destroy();
  }
  writeFileSync('shots/flicker.txt', `${notes.join('\n')}\n`);
});
