import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { QUALITY } from '../../src/app/scene.ts';
import { GOLDEN } from '../../src/app/views.ts';
import { DEFAULT_GALLERY, GALLERY_VIEWS, type GalleryView } from '../fixtures/gallery.ts';
import { outputPath, place, savePng, stage } from '../shoot.ts';

const WIDTH = Number(process.env.WIDTH ?? 2560);
const HEIGHT = (WIDTH * 9) / 16;
/** The size of a frame on the contact sheet, and of a crop at 1:1. */
const FRAME = [760, 428] as const;
/** The folder under shots/generated the stills go to: `DIR`, or gallery. */
const DIR = process.env.DIR ?? 'gallery';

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
      const total = corner(row + tall, column + wide) - corner(row, column + wide) - corner(row + tall, column) + corner(row, column);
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

function selectedViews() {
  const spots = process.env.SPOTS;
  if (spots)
    return spots.split(';').map((spot): GalleryView => {
      const values = spot.split(',').map(Number);
      if (values.length < 2 || values.length > 6 || !values.every(Number.isFinite)) {
        throw new Error(`Expected x,z[,yaw,pitch,lift,hour] in SPOTS, got "${spot}"`);
      }
      const [x, z, yaw, pitch, lift, hour] = values;
      return { name: `spot-${x}-${z}`, hour: hour ?? GOLDEN, at: [x!, z!], yaw, pitch, lift };
    });
  const only = process.env.ONLY;
  if (!only) return DEFAULT_GALLERY;
  return only.split(',').map((name) => {
    const view = GALLERY_VIEWS.find((view) => view.name === name);
    if (!view) throw new Error(`Unknown gallery view "${name}"`);
    return view;
  });
}

it('captures the gallery', async () => {
  if (!(Number.isInteger(WIDTH) && Number.isInteger(HEIGHT) && HEIGHT > 0)) {
    throw new Error('WIDTH must give positive integer dimensions at 16:9');
  }
  const quality = QUALITY[process.env.QUALITY as keyof typeof QUALITY];
  const frames: Uint8Array[] = [];
  const notes: string[] = [];
  for (const view of selectedViews()) {
    const shot = await stage(WIDTH, HEIGHT, { ...quality, ...view.options, aim: false });
    const capture = async (name: string, framing?: GalleryView['crop']) => {
      const pixels = await shot.pixels();
      savePng(`${DIR}/${name}`, WIDTH, HEIGHT, pixels);
      notes.push(`${name}: ${JSON.stringify(shot.scene.stats())} at ${shot.scene.player.position.map(Math.round).join(',')}`);
      frames.push(shrink(pixels));
      if (WIDTH < 1600) return;
      const [cx, cy] = framing
        ? [
            Math.max(0, Math.min(WIDTH - FRAME[0], Math.round(framing[0] * WIDTH - FRAME[0] / 2))),
            Math.max(0, Math.min(HEIGHT - FRAME[1], Math.round(framing[1] * HEIGHT - FRAME[1] / 2))),
          ]
        : busiest(pixels);
      const detail = crop(pixels, cx, cy);
      savePng(`${DIR}/${name}-crop`, FRAME[0], FRAME[1], detail);
      frames.push(detail);
    };
    try {
      await place(shot, view);
      await capture(view.name, view.crop);
      for (const follow of view.followUps ?? []) {
        await follow.run(shot);
        await capture(follow.name);
      }
    } finally {
      shot.destroy();
    }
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
  const some = process.env.ONLY || process.env.SPOTS ? '-some' : '';
  savePng(`${DIR}/sheet${some}`, columns * FRAME[0], rows * FRAME[1], sheet);
  writeFileSync(outputPath(`${DIR}/views${some}.txt`), notes.join('\n'));
}, 1_800_000);
