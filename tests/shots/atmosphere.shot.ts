import { it } from 'vitest';
import { SPAWN } from '../../src/app/scene.ts';
import { HOURS, towards } from '../../src/render/sky.ts';
import type { View } from '../../src/app/views.ts';
import { place, savePng, stage } from '../shoot.ts';

/**
 * The air at 2560×1440 with the hour held: towards a low sun through the trees behind the start and in a wood, across the lake at dawn, over a valley at golden hour, over far
 * ranges at noon, in a wood towards the moon and over open land at night. Saves each picture
 * halved, into shots/generated/atmosphere/`<view>-<TAG>.png`, and its 1:1 crops, `-crop-<n>`.
 * `VIEWS` picks some.
 */
const [DAWN, NOON, GOLDEN, NIGHT] = HOURS;
const TAG = process.env.TAG ?? 'air';
const [WIDTH, HEIGHT] = [2560, 1440];
const CROP = [760, 428] as const;

const heading = (hour: number) => {
  const to = towards(hour);
  return { yaw: Math.atan2(-to.x, -to.z), pitch: Math.asin(to.y) };
};
const SUN = heading(GOLDEN);
const MOON = heading(NIGHT);
const RISEN = heading(DAWN + 0.4);
/** A wood in the north. */
const WOOD = [-20, -4004] as const;

const LOOKS: (View & { crops: (readonly [number, number])[] })[] = [
  {
    name: 'edge-sun',
    hour: GOLDEN,
    lift: 1,
    yaw: SUN.yaw,
    pitch: SUN.pitch * 0.7,
    wait: 0.5,
    crops: [
      [0.5, 0.4],
      [0.3, 0.6],
    ],
  },
  { name: 'wood-sun', hour: GOLDEN, at: WOOD, lift: 1, yaw: SUN.yaw, pitch: SUN.pitch * 0.7, wait: 0.5, crops: [[0.5, 0.4]] },
  { name: 'dawn-lake', hour: DAWN + 0.4, lift: 28, yaw: RISEN.yaw + 0.5, pitch: -0.15, crops: [[0.5, 0.45]] },
  { name: 'valley-golden', hour: GOLDEN, lift: 120, yaw: 2.6, pitch: -0.3, crops: [[0.5, 0.35]] },
  { name: 'noon-ranges', hour: NOON, at: [3900, -3300], lift: 350, yaw: 2.2, pitch: -0.2, crops: [[0.5, 0.4]] },
  {
    name: 'night-woods',
    hour: NIGHT,
    at: WOOD,
    lift: 1,
    yaw: MOON.yaw,
    pitch: Math.min(MOON.pitch * 0.7, 0.5),
    wait: 0.5,
    crops: [
      [0.5, 0.3],
      [0.5, 0.75],
    ],
  },
  {
    name: 'night-open',
    hour: NIGHT,
    lift: 28,
    yaw: SPAWN.yaw + 0.35,
    pitch: -0.12,
    crops: [
      [0.5, 0.15],
      [0.5, 0.6],
    ],
  },
];

function halved(pixels: Uint8Array) {
  const [w, h] = [WIDTH / 2, HEIGHT / 2];
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < 4; c++) {
        const at = (dy: number, dx: number) => pixels[((y * 2 + dy) * WIDTH + x * 2 + dx) * 4 + c]!;
        out[(y * w + x) * 4 + c] = (at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1)) / 4;
      }
    }
  }
  return out;
}

function crop(pixels: Uint8Array, [cx, cy]: readonly [number, number]) {
  const x = Math.max(0, Math.min(WIDTH - CROP[0], Math.round(cx * WIDTH - CROP[0] / 2)));
  const y = Math.max(0, Math.min(HEIGHT - CROP[1], Math.round(cy * HEIGHT - CROP[1] / 2)));
  const out = new Uint8Array(CROP[0] * CROP[1] * 4);
  for (let row = 0; row < CROP[1]; row++) {
    const from = ((y + row) * WIDTH + x) * 4;
    out.set(pixels.subarray(from, from + CROP[0] * 4), row * CROP[0] * 4);
  }
  return out;
}

it('shoots the air at its hours', async () => {
  const only = process.env.VIEWS?.split(',');
  for (const look of LOOKS.filter(({ name }) => !only || only.includes(name))) {
    const shot = await stage(WIDTH, HEIGHT, { aim: false });
    try {
      shot.scene.freezeHour();
      await place(shot, look);
      const pixels = await shot.pixels();
      savePng(`atmosphere/${look.name}-${TAG}`, WIDTH / 2, HEIGHT / 2, halved(pixels));
      look.crops.forEach((at, n) => savePng(`atmosphere/${look.name}-${TAG}-crop-${n}`, CROP[0], CROP[1], crop(pixels, at)));
    } finally {
      shot.destroy();
    }
  }
}, 1_800_000);
