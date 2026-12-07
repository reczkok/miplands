import { execFileSync } from 'node:child_process';
import { it } from 'vitest';
import { facing } from '../../src/sim/player.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { HOURS } from '../../src/render/sky.ts';
import { flickerShare, outputPath, place, savePng, stage } from '../shoot.ts';

/**
 * Gate 2 of the cloud field: the field in motion at 2560×1440, saved as 1:1 crops of the middle of
 * the picture into shots/generated/clouds-motion/`<run>`/, with an mp4 of each beside them:
 * streaming in ahead of a fast flight over the field, drifting on the wind before a still eye,
 * flying on into a heap, a still view for TAA's own settling, and the sun sweeping from golden
 * hour to noon over the land's shadows from high above. Prints the share of pixels that flicker
 * over each three frames, and for the flight how much each frame changes, so a frame where the
 * window scrolls stands out if it pops. `RUNS` picks some.
 */
const [, NOON, GOLDEN] = HOURS;
const [WIDTH, HEIGHT] = [2560, 1440];
const CROP = [1280, 720] as const;
const [ex, , ez] = SPAWN.position;
const [ax, , az] = facing(SPAWN.yaw, 0);
const ahead = (cells: number, height: number) => [ex + ax * cells, height, ez + az * cells] as const;
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

interface Run {
  name: string;
  frames: number;
  hour: (t: number) => number;
  /** The eye at a share of the run. */
  eye: (t: number) => readonly [number, number, number];
  pitch: number;
}

const RUNS: Run[] = [
  // Over the field at 150 cells a second for 1,500 cells, the window scrolling on every 256
  { name: 'stream', frames: 300, hour: () => GOLDEN, eye: (t) => ahead(mix(-200, 1300, t), 900), pitch: -0.12 },
  // A still eye: the field drifts on the wind
  { name: 'drift', frames: 300, hour: () => GOLDEN, eye: () => ahead(0, 760), pitch: 0.05 },
  // On at cloud height until heaps close round the eye
  { name: 'into', frames: 240, hour: () => GOLDEN, eye: (t) => ahead(mix(300, 1500, t), 690), pitch: 0 },
  // Nothing moves but the wind
  { name: 'still', frames: 30, hour: () => GOLDEN, eye: () => ahead(0, 760), pitch: 0.05 },
  // The sun from golden hour to noon from high above
  { name: 'sweep', frames: 240, hour: (t) => mix(GOLDEN, NOON, t), eye: () => ahead(-600, 1700), pitch: -0.75 },
];

function crop(pixels: Uint8Array) {
  const [x, y] = [(WIDTH - CROP[0]) / 2, (HEIGHT - CROP[1]) / 2];
  const out = new Uint8Array(CROP[0] * CROP[1] * 4);
  for (let row = 0; row < CROP[1]; row++) {
    const from = ((y + row) * WIDTH + x) * 4;
    out.set(pixels.subarray(from, from + CROP[0] * 4), row * CROP[0] * 4);
  }
  return out;
}

/** The share of pixels that change by more than `threshold` between two frames. */
function changed(a: Uint8Array, b: Uint8Array, threshold = 24) {
  let count = 0;
  for (let at = 0; at < a.length; at += 4) {
    if (Math.max(Math.abs(a[at]! - b[at]!), Math.abs(a[at + 1]! - b[at + 1]!), Math.abs(a[at + 2]! - b[at + 2]!)) > threshold) count++;
  }
  return count / (a.length / 4);
}

it('films the cloud field in motion', async () => {
  const only = process.env.RUNS?.split(',');
  for (const run of RUNS.filter(({ name }) => !only || only.includes(name))) {
    const shot = await stage(WIDTH, HEIGHT, { aim: false, clouds: true });
    try {
      shot.scene.freezeHour();
      const [x, y, z] = run.eye(0);
      await place(shot, { name: run.name, hour: run.hour(0), at: [x, z], height: y, yaw: SPAWN.yaw, pitch: run.pitch });
      const { player, day } = shot.scene;
      const frames: Uint8Array[] = [];
      const flickers: number[] = [];
      const changes: number[] = [];
      let veiled = 0;
      for (let n = 0; n < run.frames; n++) {
        const t = n / (run.frames - 1);
        day.hour = run.hour(t);
        player.velocity.fill(0);
        player.position.splice(0, 3, ...run.eye(t));
        player.face(SPAWN.yaw, run.pitch);
        await shot.run(1, 1 / 30);
        const pixels = crop(await shot.pixels());
        savePng(`clouds-motion/${run.name}/${String(n).padStart(4, '0')}`, CROP[0], CROP[1], pixels);
        if (frames.length > 0) changes.push(changed(frames[frames.length - 1]!, pixels));
        frames.push(pixels);
        if (frames.length > 3) frames.shift();
        if (frames.length === 3) flickers.push(flickerShare(frames[0]!, frames[1]!, frames[2]!, 12));
        veiled = Math.max(veiled, shot.scene.banks!.veiled);
      }
      const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;
      const spikes = changes
        .map((change, n) => ({ n: n + 1, change, over: change - mean(changes.slice(Math.max(0, n - 4), n + 5)) }))
        .sort((a, b) => b.over - a.over)
        .slice(0, 3);
      process.stderr.write(
        `\n${run.name}: flicker mean ${(mean(flickers) * 100).toFixed(3)}% max ${(Math.max(...flickers) * 100).toFixed(3)}%, change a frame mean ${(mean(changes) * 100).toFixed(2)}%, ` +
          `largest over its neighbours ${spikes.map(({ n, change, over }) => `#${n} ${(change * 100).toFixed(2)}% (+${(over * 100).toFixed(2)})`).join(', ')}, most veiled ${veiled.toFixed(2)}\n`,
      );
      const folder = outputPath(`clouds-motion/${run.name}`);
      execFileSync('ffmpeg', [
        '-y',
        '-loglevel',
        'error',
        '-framerate',
        '30',
        '-i',
        `${folder}/%04d.png`,
        '-c:v',
        'libx264',
        '-crf',
        '14',
        '-pix_fmt',
        'yuv420p',
        outputPath(`clouds-motion/${run.name}.mp4`),
      ]);
    } finally {
      shot.destroy();
    }
  }
}, 3_600_000);
