import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { savePng, stage } from './shoot.ts';
import { GOLDEN, VIEWS, type View } from '../src/views.ts';
import { place } from './shoot.ts';

const WIDTH = Number(process.env.WIDTH ?? 2560);
const HEIGHT = (WIDTH * 9) / 16;
/** The size of a frame on the contact sheet, and of a crop at 1:1. */
const FRAME = [760, 428] as const;

/** The corner of the `FRAME` window with the most contrast between neighbouring pixels. */
function busiest(pixels: Uint8Array) {
  const step = 8;
  const [columns, rows] = [Math.floor(WIDTH / step), Math.floor(HEIGHT / step)];
  const busy = new Float64Array((columns + 1) * (rows + 1));
  const light = (x: number, y: number) => pixels[(y * WIDTH + x) * 4]! + pixels[(y * WIDTH + x) * 4 + 1]!;
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      let sum = 0;
      for (let y = row * step; y < row * step + step - 1; y++) {
        for (let x = column * step; x < column * step + step - 1; x++) {
          sum += Math.abs(light(x, y) - light(x + 1, y)) + Math.abs(light(x, y) - light(x, y + 1));
        }
      }
      // A summed table, so any window's total is four reads
      const at = (row + 1) * (columns + 1) + column + 1;
      busy[at] = sum + busy[at - 1]! + busy[at - columns - 1]! - busy[at - columns - 2]!;
    }
  }
  const [wide, tall] = [FRAME[0] / step, Math.floor(FRAME[1] / step)];
  let best = [0, 0, -1];
  for (let row = 0; row + tall <= rows; row++) {
    for (let column = 0; column + wide <= columns; column++) {
      const corner = (r: number, c: number) => busy[r * (columns + 1) + c]!;
      const total =
        corner(row + tall, column + wide) - corner(row, column + wide) - corner(row + tall, column) + corner(row, column);
      if (total > best[2]!) best = [column * step, row * step, total];
    }
  }
  return best as [x: number, y: number, total: number];
}

function crop(pixels: Uint8Array, x: number, y: number) {
  const out = new Uint8Array(FRAME[0] * FRAME[1] * 4);
  for (let row = 0; row < FRAME[1]; row++) {
    const from = ((y + row) * WIDTH + x) * 4;
    out.set(pixels.subarray(from, from + FRAME[0] * 4), row * FRAME[0] * 4);
  }
  return out;
}

/** The picture at the size of a contact sheet's frame, each pixel the mean of those it covers. */
function shrink(pixels: Uint8Array) {
  const out = new Uint8Array(FRAME[0] * FRAME[1] * 4);
  for (let y = 0; y < FRAME[1]; y++) {
    for (let x = 0; x < FRAME[0]; x++) {
      const [x0, x1] = [Math.floor((x * WIDTH) / FRAME[0]), Math.ceil(((x + 1) * WIDTH) / FRAME[0])];
      const [y0, y1] = [Math.floor((y * HEIGHT) / FRAME[1]), Math.ceil(((y + 1) * HEIGHT) / FRAME[1])];
      for (let channel = 0; channel < 4; channel++) {
        let sum = 0;
        for (let sy = y0; sy < y1; sy++) for (let sx = x0; sx < x1; sx++) sum += pixels[(sy * WIDTH + sx) * 4 + channel]!;
        out[(y * FRAME[0] + x) * 4 + channel] = sum / ((x1 - x0) * (y1 - y0));
      }
    }
  }
  return out;
}

/**
 * The look checkpoint: a still of every view under `shots/`, beside each a 1:1 crop of its busiest
 * region, and a contact sheet of them all. `ONLY=vista,pit` takes some, `WIDTH=1280` smaller ones,
 * and `SPOTS='x,z,yaw,pitch,lift,hour;…'` other places; those write their sheet and notes as `-some`.
 */
it('takes the stills', async () => {
  const only = process.env.ONLY?.split(',');
  const spots = (process.env.SPOTS?.split(';') ?? []).map((spot): View => {
    const [x, z, yaw, pitch, lift, hour] = spot.split(',').map(Number);
    return { name: `spot-${x}-${z}`, hour: hour ?? GOLDEN, at: [x!, z!], yaw, pitch, lift };
  });
  const views = spots.length ? spots : VIEWS.filter((view) => !only || only.includes(view.name));
  const frames: Uint8Array[] = [];
  const notes: string[] = [];

  for (const view of views) {
    const shot = await stage(WIDTH, HEIGHT);
    const { loam } = shot;
    await place(shot, view);
    const pixels = await shot.pixels();
    savePng(view.name, WIDTH, HEIGHT, pixels);
    notes.push(`${view.name}: ${JSON.stringify(loam.stats())} at ${loam.player.position.map(Math.round).join(',')}`);
    if (WIDTH >= 1600) {
      const [cx, cy] = view.crop
        ? [Math.round(view.crop[0] * WIDTH - FRAME[0] / 2), Math.round(view.crop[1] * HEIGHT - FRAME[1] / 2)]
        : busiest(pixels);
      const detail = crop(pixels, cx, cy);
      savePng(`${view.name}-crop`, FRAME[0], FRAME[1], detail);
      frames.push(shrink(pixels), detail);
    } else {
      frames.push(shrink(pixels));
    }
    shot.destroy();
  }

  const columns = Math.min(frames.length, 4);
  const rows = Math.ceil(frames.length / columns);
  const sheet = new Uint8Array(columns * FRAME[0] * rows * FRAME[1] * 4).fill(255);
  frames.forEach((frame, n) => {
    const [left, top] = [(n % columns) * FRAME[0], Math.floor(n / columns) * FRAME[1]];
    for (let row = 0; row < FRAME[1]; row++) {
      const line = frame.subarray(row * FRAME[0] * 4, (row + 1) * FRAME[0] * 4);
      sheet.set(line, ((top + row) * columns * FRAME[0] + left) * 4);
    }
  });
  const some = only || spots.length ? '-some' : '';
  savePng(`sheet${some}`, columns * FRAME[0], rows * FRAME[1], sheet);
  writeFileSync(`shots/look${some}.txt`, notes.join('\n'));
}, 1_800_000);
