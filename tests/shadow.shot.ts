import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { SPAWN, type Loam } from '../src/scene.ts';
import { changedShare, flickerShare, marked, savePng, stage } from './shoot.ts';

const [WIDTH, HEIGHT] = [1280, 720];
/** Frames each measure steps through. */
const STEPS = 24;

type Ray = Parameters<Loam['view']['ray']>[2];

/**
 * The shadow measure, at golden hour above the start where long shadows lie near and far, with
 * TAA off, whose jitter would hide it: the share of pixels that change from frame to frame while only the shadow changes.
 * `walk` and `turn` move the eye the cascades fit while the picture's camera stays put, `sun`
 * moves the sun at the day's pace, and each level moves under a still eye and back.
 */
it('measures shadow pop and shimmer', async () => {
  const notes: string[] = [];
  const shot = await stage(WIDTH, HEIGHT, { smooth: false });
  const { loam } = shot;
  const { player, blocks, view } = loam;
  const [x, z] = [Math.floor(SPAWN.position[0]), Math.floor(SPAWN.position[2])];
  loam.day.hour = 17.3;
  player.toggleFlying();
  player.face(SPAWN.yaw + 0.6, -0.22);
  for (let n = 0; n < 150 && !(blocks.ready && blocks.ground(x, z) > 0); n++) await shot.run(1);
  await shot.run(1);
  player.position[1] = blocks.ground(x, z) + 9;
  await shot.run(30, 1 / 30);
  loam.day.hour = 17.3;
  await shot.run(4, 0);

  /**
   * The mean and worst share of pixels that change between frames as `step` changes the shadow,
   * and the mean share that flicker, changing and changing back.
   */
  async function measure(name: string, step: (n: number) => void) {
    let last = await shot.pixels();
    let before = last;
    const shares: number[] = [];
    const flickers: number[] = [];
    const changes = new Uint8Array(last.length);
    for (let n = 1; n <= STEPS; n++) {
      step(n);
      await shot.run(1, 0);
      const now = await shot.pixels();
      shares.push(changedShare(last, now, 6, changes));
      if (n > 1) flickers.push(flickerShare(before, last, now));
      before = last;
      last = now;
    }
    if (process.env.DIFF) savePng(`shadow-${name}`, WIDTH, HEIGHT, marked(last, changes));
    step(0);
    await shot.run(2, 0);
    const mean = (values: number[]) => ((values.reduce((a, b) => a + b) / values.length) * 100).toFixed(3);
    notes.push(
      `${name}: ${mean(shares)}% of pixels change a frame (worst ${(Math.max(...shares) * 100).toFixed(3)}%), ${mean(flickers)}% flicker`,
    );
  }

  // The cascades fit an eye that walks a cell a frame, or turns 0.03 rad a frame, from where
  // the camera stands
  const ray = view.ray.bind(view);
  let shift = (_out: Ray) => {};
  view.ray = (rx, ry, out) => {
    ray(rx, ry, out);
    shift(out);
  };
  const [dx, , dz] = [Math.sin(-player.yaw), 0, -Math.cos(player.yaw)];
  await measure('walk', (n) => {
    shift = (out) => {
      (out.origin as number[])[0] += dx * n;
      (out.origin as number[])[2] += dz * n;
    };
  });
  await measure('turn', (n) => {
    const [c, s] = [Math.cos(n * 0.03), Math.sin(n * 0.03)];
    shift = (out) => {
      const d = out.direction as number[];
      [d[0], d[2]] = [d[0]! * c - d[2]! * s, d[0]! * s + d[2]! * c];
    };
  });
  shift = () => {};
  // A frame of the day at 60 frames a second: 24 hours in 720 seconds
  await measure('sun', (n) => {
    loam.day.hour = 17.3 + (n * 24) / 720 / 60;
  });
  loam.day.hour = 17.3;
  await shot.run(4, 0);
  // Each level steps past its threshold and back under the eye, as `pop.shot.ts` moves them
  for (let level = 0; level < 6; level++) {
    const step = 16 * 2 ** level;
    const still = Math.round(x / step) * step + 0.45 * step;
    player.position[0] = still;
    await shot.run(3, 0);
    const before = await shot.pixels();
    player.position[0] = still + 0.35 * step;
    await shot.run(1, 0);
    player.position[0] = still;
    await shot.run(2, 0);
    const after = await shot.pixels();
    const changes = new Uint8Array(after.length);
    notes.push(`level ${level}: ${(changedShare(before, after, 6, changes) * 100).toFixed(3)}% of pixels change`);
    if (process.env.DIFF) savePng(`shadow-level${level}`, WIDTH, HEIGHT, marked(after, changes));
  }
  shot.destroy();
  writeFileSync('shots/shadow.txt', `${notes.join('\n')}\n`);
});
