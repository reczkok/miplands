import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { SEA } from '../../src/world/cells.ts';
import { QUALITY } from '../../src/app/scene.ts';
import { flickerShare, outputPath, place, savePng, stage } from '../shoot.ts';

/**
 * A low flight across the far bands as the game draws it, TAA on, for judging far land in motion
 * at 1:1: the eye flies `SPEED` cells a second from `START` along `HEADING`, `LIFT` over the
 * ground where it starts, looking `PITCH` down, at `HOUR`. Saves every `EVERY`th frame whole and
 * a 1:1 crop of the band `BAND` (top and height, in pixels) into `OUT`, and per saved frame the
 * share of the band that flickers back and forth over three frames, in `flicker.txt`. With
 * `CROP=x,y,w,h` it also saves that window 1:1 on every frame as `crop-NNN`, and in `change.txt` the
 * mean change of each crop from the one before, in 8-bit steps. `SHOW=levels` tints each level,
 * `SHOW=finer` or `SHOW=coarser` lets one level alone fill each band two levels trade pixels in.
 */
const [WIDTH, HEIGHT] = [2560, 1440];
const START = (process.env.START ?? '3550,-2700').split(',').map(Number) as [number, number];
const HEADING = Number(process.env.HEADING ?? 1.2);
const SPEED = Number(process.env.SPEED ?? 60);
const LIFT = Number(process.env.LIFT ?? 30);
const PITCH = Number(process.env.PITCH ?? -0.12);
const HOUR = Number(process.env.HOUR ?? 16);
const SECONDS = Number(process.env.SECONDS ?? 3);
const EVERY = Number(process.env.EVERY ?? 30);
const [TOP, TALL] = (process.env.BAND ?? '380,420').split(',').map(Number) as [number, number];
const OUT = process.env.OUT ?? 'farflight';
const SHOW = process.env.SHOW;
const CROP = process.env.CROP?.split(',').map(Number) as [number, number, number, number] | undefined;

const bandOf = (pixels: Uint8Array) => pixels.slice(TOP * WIDTH * 4, (TOP + TALL) * WIDTH * 4);
const cropOf = (pixels: Uint8Array, [x, y, w, h]: [number, number, number, number]) => {
  const out = new Uint8Array(w * h * 4);
  for (let row = 0; row < h; row++) out.set(pixels.subarray(((y + row) * WIDTH + x) * 4, ((y + row) * WIDTH + x + w) * 4), row * w * 4);
  return out;
};

it('films a low flight across the far bands', async () => {
  const quality = QUALITY[(process.env.QUALITY ?? 'high') as keyof typeof QUALITY];
  const shot = await stage(WIDTH, HEIGHT, { ...quality, aim: false });
  const lines: string[] = [];
  const changes: string[] = [];
  let before: Uint8Array | undefined;
  try {
    const { scene } = shot;
    const { player } = scene;
    await place(shot, { name: 'start', hour: HOUR, at: START, yaw: HEADING, pitch: PITCH, lift: LIFT });
    if (SHOW === 'levels') scene.toggleLevels();
    else if (SHOW === 'finer' || SHOW === 'coarser') scene.showBands(SHOW);
    const height = player.position[1];
    const [dx, dz] = [-Math.sin(HEADING), -Math.cos(HEADING)];
    const frames = Math.round(SECONDS * 60);
    let last: Uint8Array[] = [];
    for (let n = 0; n <= frames; n++) {
      const [x, z] = [START[0] + 0.5 + (dx * SPEED * n) / 60, START[1] + 0.5 + (dz * SPEED * n) / 60];
      // Never under the land or the sea it crosses
      const ground = Math.max(scene.terrain.heightAt(x, z) ?? 0, SEA);
      player.position.splice(0, 3, x, Math.max(height, ground + LIFT), z);
      player.velocity.fill(0);
      player.face(HEADING, PITCH);
      await shot.run(1);
      if (CROP) {
        const crop = cropOf(await shot.pixels(), CROP);
        const name = String(n).padStart(3, '0');
        savePng(`${OUT}/crop-${name}`, CROP[2], CROP[3], crop);
        if (before) {
          let sum = 0;
          for (let i = 0; i < crop.length; i += 4)
            sum += Math.abs(crop[i]! - before[i]!) + Math.abs(crop[i + 1]! - before[i + 1]!) + Math.abs(crop[i + 2]! - before[i + 2]!);
          const [fx, , fz] = player.position;
          changes.push(`${name} at ${fx!.toFixed(0)},${fz!.toFixed(0)}: ${(sum / (crop.length / 4) / 3).toFixed(2)}`);
        }
        before = crop;
      }
      // The two frames before each saved one too, for its flicker
      if ((n + 2) % EVERY <= 2 || n >= frames - 2) {
        const pixels = await shot.pixels();
        last = [...last.slice(-2), bandOf(pixels)];
        if (n % EVERY === 0 || n === frames) {
          const name = String(n).padStart(3, '0');
          savePng(`${OUT}/frame-${name}`, WIDTH, HEIGHT, pixels);
          savePng(`${OUT}/band-${name}`, WIDTH, TALL, last.at(-1)!);
          if (last.length === 3) lines.push(`${name}: flicker ${(flickerShare(last[0]!, last[1]!, last[2]!) * 100).toFixed(2)}%`);
        }
      }
    }
  } finally {
    shot.destroy();
  }
  writeFileSync(outputPath(`${OUT}/flicker.txt`), lines.join('\n'));
  if (CROP) writeFileSync(outputPath(`${OUT}/change.txt`), changes.join('\n'));
}, 1_800_000);
