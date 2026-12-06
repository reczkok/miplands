import { appendFileSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { facing } from '../../src/sim/player.ts';
import { QUALITY, type Preset } from '../../src/app/scene.ts';
import { HOURS, towards } from '../../src/render/sky.ts';
import { outputPath, place, stage } from '../shoot.ts';

/**
 * The ground's crisp texels on a grassy terraced slope with coarse and gravel risers, looking 45
 * degrees down at 2560×1440, as the game draws it at `QUALITY` (high by default), per view:
 * - `slope`: 25 cells over the slope, facing up it, at golden hour;
 * - `far`: the same 55 cells over it;
 * - `sun`: another slope 30 cells over it at 18:00, the low sun behind the eye on its risers.
 * Saves each view's whole picture and a 1:1 crop with three of a slow pan's, and reports the
 * crop's grain, how far a pixel's brightness stands from its eight neighbours' in 255ths, and its
 * shimmer from one held frame to the next. `VIEWS` picks some views, `LABEL` names the run, `OUT`
 * the folder; `SHARPEN` sets TAA's sharpening, `FULL=1` draws at full size as U does, and
 * `MOVE=<cells a second>` flies the eye sideways in place of the pan.
 * `COST=1` instead times the `sun` view's frames back to back, the GPU kept busy, at the preset
 * and with `SHARPEN`, 0.4 by default, in turns in one process.
 */
const [WIDTH, HEIGHT] = [2560, 1440];
const CROP = 640;
const LABEL = process.env.LABEL ?? 'base';
const OUT = process.env.OUT ?? 'terrain-grain';
const preset: Preset = QUALITY[(process.env.QUALITY ?? 'high') as keyof typeof QUALITY];

interface Slope {
  name: string;
  at: readonly [number, number];
  hour: number;
  lift: number;
  /** The way the eye faces: up the slope, or away from the sun. */
  facing: 'up' | 'away';
}

const SLOPES: Slope[] = [
  { name: 'slope', at: [3995, -2495], hour: HOURS[2], lift: 25, facing: 'up' },
  { name: 'far', at: [3995, -2495], hour: HOURS[2], lift: 55, facing: 'up' },
  { name: 'sun', at: [3971, -2153], hour: 18, lift: 30, facing: 'away' },
];

const luma = (p: Uint8Array, at: number) => 0.2126 * p[at]! + 0.7152 * p[at + 1]! + 0.0722 * p[at + 2]!;

function cropOf(pixels: Uint8Array) {
  const [x0, y0] = [Math.round(0.5 * WIDTH - CROP / 2), Math.round(0.55 * HEIGHT - CROP / 2)];
  const out = new Uint8Array(CROP * CROP * 4);
  for (let y = 0; y < CROP; y++) out.set(pixels.subarray(((y0 + y) * WIDTH + x0) * 4, ((y0 + y) * WIDTH + x0 + CROP) * 4), y * CROP * 4);
  return out;
}

/** The mean distance of a pixel's brightness from its eight neighbours' mean. */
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

function save(name: string, pixels: Uint8Array, width: number, height: number) {
  const png = new PNG({ width, height });
  png.data.set(pixels);
  writeFileSync(outputPath(`${OUT}/${name}.png`), PNG.sync.write(png));
}

it('shows the ground on a terraced slope', { timeout: 900_000 }, async () => {
  const sharpen = process.env.SHARPEN === undefined ? undefined : Number(process.env.SHARPEN);
  const chosen: Preset = {
    ...preset,
    ...(sharpen === undefined || process.env.COST ? {} : { sharpen }),
    ...(process.env.FULL === '1' ? { upscale: 1, share: 1, sharpen: 0, reactive: 0 } : {}),
  };
  const shot = await stage(WIDTH, HEIGHT, { seeded: true, ...chosen });
  const { scene } = shot;
  const { blocks, player } = scene;
  const views = process.env.COST ? ['sun'] : process.env.VIEWS?.split(',');
  try {
    for (const slope of SLOPES.filter(({ name }) => !views || views.includes(name))) {
      const [sx, sz] = slope.at;
      await place(shot, { name: 'near', hour: slope.hour, at: slope.at, lift: 30, pitch: -0.7 });
      const sun = towards(slope.hour);
      const [ux, uz] = [blocks.ground(sx + 8, sz) - blocks.ground(sx - 8, sz), blocks.ground(sx, sz + 8) - blocks.ground(sx, sz - 8)];
      const yaw = slope.facing === 'away' ? Math.atan2(sun.x, sun.z) : Math.atan2(-ux, -uz);
      const pitch = -Math.PI / 4;
      const [fx, , fz] = facing(yaw, 0);
      // The eye stands back from the slope so it looks at it 45 degrees down
      const at = [sx - fx * slope.lift, sz - fz * slope.lift] as const;
      await place(shot, { name: slope.name, hour: slope.hour, at, height: blocks.ground(sx, sz) + slope.lift, yaw, pitch });
      scene.day.hour = slope.hour;
      await shot.run(90);

      if (process.env.COST) {
        const turns = { base: [] as number[], fix: [] as number[] };
        for (let round = 0; round < 6; round++) {
          for (const turn of round % 2 ? (['fix', 'base'] as const) : (['base', 'fix'] as const)) {
            await scene.setQuality(turn === 'base' ? { ...preset, sharpen: sharpen ?? 0.4 } : preset);
            scene.day.hour = slope.hour;
            await shot.run(30);
            turns[turn].push(await shot.busy(120));
          }
        }
        const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1]!;
        const line = `${LABEL} cost ${process.env.QUALITY ?? 'high'} base(sharpen ${sharpen ?? 0.4}) ${median(turns.base).toFixed(3)} ms fix ${median(turns.fix).toFixed(3)} ms; base ${turns.base.map((t) => t.toFixed(2)).join(' ')} fix ${turns.fix.map((t) => t.toFixed(2)).join(' ')}\n`;
        appendFileSync(outputPath(`${OUT}/cost.txt`), line);
        process.stdout.write(line);
        continue;
      }

      const name = `${LABEL}-${slope.name}`;
      const first = await shot.pixels();
      await shot.run(1);
      const second = await shot.pixels();
      save(`${name}-full`, first, WIDTH, HEIGHT);
      const [crop, held] = [cropOf(first), cropOf(second)];
      save(`${name}-crop`, crop, CROP, CROP);
      let shimmer = 0;
      for (let i = 0; i < crop.length; i += 4) shimmer += Math.abs(luma(crop, i) - luma(held, i));
      shimmer /= CROP * CROP;
      // A slow pan, 12 degrees a second, or a flight sideways, the crop saved every 15 frames
      const pans: number[] = [];
      for (let n = 1; n <= 3; n++) {
        for (let f = 0; f < 15; f++) {
          if (process.env.MOVE) {
            const step = Number(process.env.MOVE) / 60;
            player.velocity.fill(0);
            player.position[0] += -fz * step;
            player.position[2] += fx * step;
          } else player.face(player.yaw + (12 * Math.PI) / 180 / 60, pitch);
          await shot.run(1);
        }
        const panned = cropOf(await shot.pixels());
        pans.push(grainOf(panned));
        save(`${name}-pan${n}`, panned, CROP, CROP);
      }
      const line = `${name} grain ${grainOf(crop).toFixed(2)} shimmer ${shimmer.toFixed(2)} pan-grain ${pans.map((g) => g.toFixed(2)).join(' ')} preset ${JSON.stringify(chosen)}\n`;
      appendFileSync(outputPath(`${OUT}/grain.txt`), line);
      process.stdout.write(line);
    }
  } finally {
    shot.destroy();
  }
});
