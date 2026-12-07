import { appendFileSync, readFileSync } from 'node:fs';
import { instrument, type GpuCommand } from '@typegpu/kit/debug/recording';
import { it, onTestFinished } from 'vitest';
import { SEA } from '../../src/world/cells.ts';
import { facing } from '../../src/sim/player.ts';
import type { Session } from '../../src/app/session.ts';
import { SPAWN, UPSCALE } from '../../src/app/scene.ts';
import { HOURS, towards } from '../../src/render/sky.ts';
import { DAWN, GOLDEN, VIEWS, type View } from '../../src/app/views.ts';
import { replay, rowsOf } from '../replay.ts';
import { flickerShare, outputPath, place, savePng, stage } from '../shoot.ts';

/**
 * Frame-to-frame change with the eye held still, as the game draws it: per view and per third of
 * the picture from the top, the mean and 99th percentile of each pixel's change in brightness, in
 * 255ths, and the share that flickers back and forth over three frames, with the hour running
 * unless `HELD=1`.
 * `SESSION=<file>` replays a recording (`SCALE` shrinks its page) and holds its last eye; else
 * the views below, `VIEWS` some of them, at `WIDTH`×`HEIGHT`. `MOVE=turn|fly` turns or flies the
 * eye instead, `NOTAA=1` turns TAA off at a recording's end and `COST=1` times its hold in place
 * of measuring it. `LABEL` names what the run's source carries and `OUT` the folder. Saves a pair
 * of frames, their change amplified 16 times and the mean change over the run, in red.
 */
const FRAMES = Number(process.env.FRAMES ?? 40);
const OUT = process.env.OUT ?? 'flicker';
const LABEL = process.env.LABEL ?? 'base';
const MOVE = process.env.MOVE;

const [AHEAD_X, , AHEAD_Z] = facing(SPAWN.yaw, 0);
/** Well out over the water ahead of the start. */
const OUTSIDE = [SPAWN.position[0] + AHEAD_X * 60, SPAWN.position[2] + AHEAD_Z * 60] as const;
const SUN = towards(GOLDEN);
const RISEN = towards(DAWN + 0.4);
const SUNRISE = Math.atan2(-RISEN.x, -RISEN.z);
const MOON = towards(HOURS[3]);

const VIEWED: View[] = [
  {
    name: 'woods-golden',
    hour: GOLDEN,
    at: [-20, -4004],
    lift: 1,
    yaw: Math.atan2(-SUN.x, -SUN.z),
    pitch: Math.asin(SUN.y) * 0.7,
    wait: 0.5,
  },
  {
    name: 'woods-night',
    hour: HOURS[3],
    at: [-20, -4004],
    lift: 1,
    yaw: Math.atan2(-MOON.x, -MOON.z),
    pitch: Math.min(Math.asin(MOON.y) * 0.7, 0.5),
    wait: 0.5,
  },
  ...VIEWS.filter(({ name }) => ['vista', 'valley-shadow'].includes(name)),
  { name: 'water-dawn', hour: DAWN + 0.6, at: OUTSIDE, height: SEA + 6, yaw: SPAWN.yaw, pitch: -0.3 },
  { name: 'water-day', hour: 13, at: OUTSIDE, height: SEA + 4, yaw: SPAWN.yaw, pitch: -0.4 },
  { name: 'water-sunrise', hour: DAWN + 0.4, at: OUTSIDE, height: SEA + 3, yaw: SUNRISE, pitch: -0.12 },
];

const luma = (p: Uint8Array, at: number) => 0.2126 * p[at]! + 0.7152 * p[at + 1]! + 0.0722 * p[at + 2]!;

function percentile(values: Float32Array, share: number) {
  const sorted = values.slice().sort();
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * share))]!;
}

type Shot = Awaited<ReturnType<typeof stage>>;

/** Collects the commands each frame submits, their timestamps filled in as they arrive; start it before the stage. */
function passTimer() {
  const instrumentation = instrument({ frames: 'animate' });
  const timer = { frame: [] as GpuCommand[], all: [] as GpuCommand[] };
  instrumentation.start({
    capturing: () => false,
    splitComputePasses: () => false,
    deviceRequested() {},
    frameStarted() {},
    callbackTimed() {},
    submitted(commands) {
      timer.frame.push(...commands);
      timer.all.push(...commands);
    },
    timed() {},
  });
  onTestFinished(() => instrumentation[Symbol.dispose]());
  return timer;
}

/**
 * The hold's cost: each frame's GPU time from its first pass's start to its last's end, and the
 * pass that fills the air, as medians over `frames` frames; then the mean wall time a frame takes
 * with the GPU kept busy, which also counts the copies the timestamps miss.
 */
async function cost(shot: Shot, timer: ReturnType<typeof passTimer>, name: string, pose: (n: number) => void, frames = 240) {
  const sampled: GpuCommand[][] = [];
  for (let n = 0; n < frames + 60; n++) {
    pose(0);
    timer.frame = [];
    await shot.timed();
    if (n >= 60) sampled.push(timer.frame);
  }
  for (let n = 0; n < 200 && timer.all.some((pass) => pass.timestamps === 'written' && pass.end === undefined); n++)
    await new Promise((done) => setTimeout(done, 10));
  const ms = (pass: GpuCommand) => (pass.end !== undefined && pass.start !== undefined ? Number(pass.end - pass.start) / 1e6 : 0);
  const median = (xs: number[]) => xs.sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
  const gpu = sampled.map((frame) => {
    const timed = frame.filter((pass) => pass.start !== undefined && pass.end !== undefined);
    return timed.length ? Number(timed.at(-1)!.end! - timed[0]!.start!) / 1e6 : 0;
  });
  const filled = sampled.map((frame) =>
    frame.filter((pass) => (pass.label ?? pass.pipelines.join(' ')).includes('fillAir')).reduce((sum, pass) => sum + ms(pass), 0),
  );
  let busy = 0;
  for (let round = 0; round < 3; round++) busy += (await shot.busy(120)) / 3;
  return `${name}: gpu span ${median(gpu).toFixed(3)} ms, fill ${median(filled).toFixed(3)} ms (medians of ${frames}), busy frame ${busy.toFixed(3)} ms`;
}

/** Runs `FRAMES` frames, `pose` placing the eye before each, and says how much they change. */
async function measure(shot: Shot, name: string, pose: (n: number) => void) {
  const { width, height } = shot.surface;
  const pixels = width * height;
  const bands = [0, 1, 2].map(() => ({ changes: [] as Float32Array[], flicker: 0 }));
  const meanChange = new Float32Array(pixels);
  const seen: Uint8Array[] = [];
  let pair: [Uint8Array, Uint8Array] | undefined;
  const series: string[] = [];
  const rowsOfBand = (band: number) => [Math.floor((band * height) / 3), Math.floor(((band + 1) * height) / 3)] as const;
  for (let n = 0; n < FRAMES; n++) {
    pose(n);
    await shot.run(1, 1 / 60);
    const now = await shot.pixels();
    if (MOVE && n % 10 === 0) savePng(`${OUT}/${name}-${n}`, width, height, now);
    const [before, last] = [seen.at(-2), seen.at(-1)];
    if (last) {
      if (!pair && n >= FRAMES / 2) pair = [last, now];
      let sum = 0;
      for (let at = 0; at < pixels; at++) sum += Math.abs(luma(now, at * 4) - luma(last, at * 4));
      series.push((sum / pixels).toFixed(2));
      for (let band = 0; band < 3; band++) {
        const [y0, y1] = rowsOfBand(band);
        const change = new Float32Array((y1 - y0) * width);
        for (let at = y0 * width; at < y1 * width; at++) {
          const delta = Math.abs(luma(now, at * 4) - luma(last, at * 4));
          change[at - y0 * width] = delta;
          meanChange[at]! += delta / (FRAMES - 1);
        }
        bands[band]!.changes.push(change);
        if (before) {
          const slice = (p: Uint8Array) => p.subarray(y0 * width * 4, y1 * width * 4);
          bands[band]!.flicker += flickerShare(slice(before), slice(last), slice(now), 6) / (FRAMES - 2);
        }
      }
    }
    seen.push(now);
    if (seen.length > 2) seen.shift();
  }
  if (!MOVE && pair) {
    const [a, b] = pair;
    const amplified = new Uint8Array(a.length);
    const mean = new Uint8Array(a.length);
    for (let at = 0; at < pixels; at++) {
      const delta = Math.abs(luma(b, at * 4) - luma(a, at * 4));
      amplified.set([Math.min(255, delta * 16), a[at * 4 + 1]! >> 3, a[at * 4 + 2]! >> 3, 255], at * 4);
      mean.set([Math.min(255, meanChange[at]! * 16), a[at * 4 + 1]! >> 3, a[at * 4 + 2]! >> 3, 255], at * 4);
    }
    savePng(`${OUT}/${name}-pair-a`, width, height, a);
    savePng(`${OUT}/${name}-pair-b`, width, height, b);
    savePng(`${OUT}/${name}-diff16`, width, height, amplified);
    savePng(`${OUT}/${name}-mean16`, width, height, mean);
  }
  const parts = bands.map(({ changes, flicker }, band) => {
    const all = new Float32Array(changes.reduce((sum, c) => sum + c.length, 0));
    let offset = 0;
    for (const c of changes) all.set(c, (offset += c.length) - c.length);
    const mean = all.reduce((sum, v) => sum + v, 0) / all.length;
    return `${['top', 'mid', 'low'][band]} mean ${mean.toFixed(2)} p99 ${percentile(all, 0.99).toFixed(1)} flicker ${(flicker * 100).toFixed(2)}%`;
  });
  return `${name}: ${parts.join(' | ')}${process.env.SERIES ? `\n  per frame: ${series.join(' ')}` : ''}`;
}

/** Holds the eye where `place` or the replay left it, or turns or flies it on from there. */
function poser(shot: Shot) {
  const { player } = shot.scene;
  const home = [...player.position];
  const [yaw, pitch] = [player.yaw, player.pitch];
  const [ax, , az] = facing(yaw, 0);
  return (n: number) => {
    const along = MOVE === 'fly' ? (20 * n) / 60 : 0;
    player.position.splice(0, 3, home[0]! + ax * along, home[1]!, home[2]! + az * along);
    player.velocity.fill(0);
    player.face(yaw + (MOVE === 'turn' ? (0.6 * n) / 60 : 0), pitch);
  };
}

it('measures flicker with the eye held', async () => {
  const lines: string[] = [];
  const suffix = `${MOVE ? `-${MOVE}` : ''}-${LABEL}`;
  if (process.env.SESSION) {
    const session = JSON.parse(readFileSync(process.env.SESSION, 'utf8')) as Session;
    const { width, height, devicePixelRatio, upscale } = session.start.state.page;
    const scale = Number(process.env.SCALE ?? 0.5);
    const timer = process.env.COST ? passTimer() : undefined;
    const shot = await stage(Math.round(width * devicePixelRatio * scale), Math.round(height * devicePixelRatio * scale), { upscale });
    for (let n = 0; n < 300 && !shot.scene.blocks.ready; n++) await shot.run(1);
    await replay({ scene: shot.scene, run: (dt) => shot.run(1, dt) }, session);
    const last = rowsOf(session).at(-1)!;
    if (!!last.flying !== shot.scene.player.flying) shot.scene.player.toggleFlying();
    if (process.env.HELD) shot.scene.freezeHour();
    if (process.env.NOTAA) shot.scene.toggleSmooth();
    const name = `${process.env.TAG ?? 'session'}${suffix}`;
    lines.push(timer ? await cost(shot, timer, name, poser(shot)) : await measure(shot, name, poser(shot)));
    shot.destroy();
  } else {
    const only = process.env.VIEWS?.split(',');
    for (const view of VIEWED.filter(({ name }) => !only || only.includes(name))) {
      const shot = await stage(Number(process.env.WIDTH ?? 1280), Number(process.env.HEIGHT ?? 720), { upscale: UPSCALE });
      await place(shot, view);
      const pose = poser(shot);
      for (let n = 0; n < 60; n++) {
        pose(0);
        await shot.run(1, 1 / 60);
      }
      lines.push(await measure(shot, `${view.name}${suffix}`, pose));
      shot.destroy();
    }
  }
  appendFileSync(outputPath(`${OUT}/${process.env.COST ? 'cost' : 'flicker'}.txt`), `${lines.join('\n')}\n`);
}, 3_600_000);
