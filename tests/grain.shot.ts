import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { SPAWN, UPSCALE } from '../src/scene.ts';
import { facing } from '../src/player.ts';
import { SEA } from '../src/cells.ts';
import { towards } from '../src/sky.ts';
import type { View } from '../src/views.ts';
import { place, stage } from './shoot.ts';

/**
 * The water's grain as the game shows it, TAA on and the world drawn `UPSCALE` smaller: per view,
 * over a crop of water, how far a pixel's brightness stands from its neighbours' (spatial grain)
 * and how far it moves from one frame to the next with the eye held (shimmer), in 255ths.
 * `LABEL` names the control the run's source carries, `OUT` the folder; `MOVE=1` flies the eye
 * over the water at 45 cells a second and reports the spatial grain alone.
 */
const [WIDTH, HEIGHT] = [1280, 720];
const CROP = 192;
const FRAMES = 60;
const OUT = process.env.OUT ?? 'shots/grain';
const LABEL = process.env.LABEL ?? 'base';
const ONLY = process.env.VIEWS?.split(',');
const LAKE = [3900, -3300] as const;

interface Spot extends View {
  /** The crop's centre, as shares of the picture. */
  crop: readonly [number, number];
}

const [AHEAD_X, , AHEAD_Z] = facing(SPAWN.yaw, 0);
/** Well out over the water ahead of the start. */
const OUTSIDE = [SPAWN.position[0] + AHEAD_X * 60, SPAWN.position[2] + AHEAD_Z * 60] as const;
const SUN = towards(17.3);
const SUNWARD = Math.atan2(-SUN.x, -SUN.z);

const SPOTS: Spot[] = [
  { name: 'near-day', hour: 13, at: OUTSIDE, height: SEA + 4, yaw: SPAWN.yaw, pitch: -0.4, crop: [0.5, 0.7] },
  { name: 'near-golden', hour: 17.3, at: OUTSIDE, height: SEA + 4, yaw: SPAWN.yaw, pitch: -0.4, crop: [0.5, 0.7] },
  { name: 'far-day', hour: 13, lift: 30, yaw: SPAWN.yaw, pitch: -0.08, crop: [0.5, 0.6] },
  { name: 'far-golden', hour: 17.3, lift: 30, yaw: SPAWN.yaw, pitch: -0.08, crop: [0.5, 0.6] },
  { name: 'sunward-golden', hour: 17.3, at: OUTSIDE, height: SEA + 12, yaw: SUNWARD, pitch: -0.2, crop: [0.5, 0.7] },
  { name: 'shade-golden', hour: 17.3, at: [3670, -2894], lift: 8, yaw: 0.85, pitch: -0.5, crop: [0.5, 0.6] },
  { name: 'shade-day', hour: 13, at: [3670, -2894], lift: 8, yaw: 0.85, pitch: -0.5, crop: [0.5, 0.6] },
  { name: 'lakes-golden', hour: 17.3, at: LAKE, lift: 60, yaw: SPAWN.yaw, pitch: -0.35, crop: [0.5, 0.6] },
];

/** Brightness of a pixel, 0–255. */
const luma = (p: Uint8Array, at: number) => 0.2126 * p[at]! + 0.7152 * p[at + 1]! + 0.0722 * p[at + 2]!;

function cropOf(pixels: Uint8Array, [cx, cy]: readonly [number, number]) {
  const x0 = Math.round(cx * WIDTH - CROP / 2);
  const y0 = Math.round(cy * HEIGHT - CROP / 2);
  const out = new Uint8Array(CROP * CROP * 4);
  for (let y = 0; y < CROP; y++) out.set(pixels.subarray(((y0 + y) * WIDTH + x0) * 4, ((y0 + y) * WIDTH + x0 + CROP) * 4), y * CROP * 4);
  return out;
}

/** The mean distance of each pixel's brightness from its eight neighbours' mean. */
function grainOf(crop: Uint8Array) {
  let sum = 0;
  for (let y = 1; y < CROP - 1; y++) {
    for (let x = 1; x < CROP - 1; x++) {
      let around = 0;
      for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) if (ox || oy) around += luma(crop, ((y + oy) * CROP + x + ox) * 4);
      sum += Math.abs(luma(crop, (y * CROP + x) * 4) - around / 8);
    }
  }
  return sum / (CROP - 2) ** 2;
}

function shimmerOf(a: Uint8Array, b: Uint8Array) {
  let sum = 0;
  for (let at = 0; at < a.length; at += 4) sum += Math.abs(luma(a, at) - luma(b, at));
  return sum / (a.length / 4);
}

it('measures the water grain', async () => {
  mkdirSync(OUT, { recursive: true });
  const shot = await stage(WIDTH, HEIGHT, { smooth: !process.env.NOTAA, upscale: UPSCALE });
  const { loam } = shot;
  const lines: string[] = [];
  for (const spot of SPOTS) {
    if (ONLY && !ONLY.includes(spot.name)) continue;
    await place(shot, spot);
    const start = [...loam.player.position];
    const [dx, , dz] = facing(spot.yaw ?? SPAWN.yaw, 0);
    let grain = 0;
    let shimmer = 0;
    let last: Uint8Array | undefined;
    let crop = new Uint8Array();
    let full = new Uint8Array();
    const moved = new Float32Array(WIDTH * HEIGHT);
    let before: Uint8Array | undefined;
    for (let n = 0; n < FRAMES; n++) {
      if (process.env.MOVE) loam.player.position.splice(0, 3, start[0]! + dx * 45 * (n / 60), start[1]!, start[2]! + dz * 45 * (n / 60));
      else loam.player.position.splice(0, 3, ...start);
      await shot.run(1, 1 / 60);
      full = await shot.pixels();
      crop = cropOf(full, spot.crop);
      if (before) for (let at = 0; at < moved.length; at++) moved[at]! += Math.abs(luma(full, at * 4) - luma(before, at * 4));
      before = full;
      grain += grainOf(crop);
      if (last) shimmer += shimmerOf(last, crop);
      last = crop;
    }
    const name = `${spot.name}${process.env.MOVE ? '-moving' : ''}-${LABEL}`;
    const png = new PNG({ width: CROP, height: CROP });
    png.data.set(crop);
    writeFileSync(`${OUT}/${name}.png`, PNG.sync.write(png));
    if (process.env.FULL) {
      const whole = new PNG({ width: WIDTH, height: HEIGHT });
      whole.data.set(full);
      writeFileSync(`${OUT}/${name}-full.png`, PNG.sync.write(whole));
      // How far each pixel moved a frame, eight times over, in red over the picture darkened
      const map = new PNG({ width: WIDTH, height: HEIGHT });
      for (let at = 0; at < moved.length; at++) {
        map.data[at * 4] = Math.min(255, (moved[at]! / (FRAMES - 1)) * 32);
        map.data[at * 4 + 1] = full[at * 4 + 1]! >> 2;
        map.data[at * 4 + 2] = full[at * 4 + 2]! >> 2;
        map.data[at * 4 + 3] = 255;
      }
      writeFileSync(`${OUT}/${name}-shimmer.png`, PNG.sync.write(map));
    }
    lines.push(`${name}: grain ${(grain / FRAMES).toFixed(2)}${process.env.MOVE ? '' : `, shimmer ${(shimmer / (FRAMES - 1)).toFixed(2)}`}`);
  }
  shot.destroy();
  appendFileSync(`${OUT}/grain.txt`, `${lines.join('\n')}\n`);
});
