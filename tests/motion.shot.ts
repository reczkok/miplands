import { writeFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { facing } from '../src/player.ts';
import { FAR, FOV, nearFor, UPSCALE } from '../src/scene.ts';
import { changeOf, depthsOf, flickerShare, marked, savePng, stage } from './shoot.ts';
import { VIEWS } from '../src/views.ts';
import { place } from './shoot.ts';

const [WIDTH, HEIGHT] = [1280, 720];
/** Pixels whose land lies farther than this, in cells, are the far ones the measure reads. */
const FAR_LAND = 1000;
/** Frames TAA takes to settle after a move, with the world held still. */
const SETTLE = 40;
/**
 * The far views, and the small moves of the camera each one takes: along its right, in cells, or
 * a turn, in degrees.
 */
const NAMES = ['ridges', 'range', 'summit', 'glide', 'far-horizon', 'vista', 'long-shadow'];
const MOVES = [
  ['1 cm', 0.01, 0],
  ['10 cm', 0.1, 0],
  ['1 m', 1, 0],
  ['turn 0.01°', 0, 0.01],
  ['turn 0.05°', 0, 0.05],
] as const;
/** With `MOVING=1` the world's time runs, the hour held, so the clouds and their shadows drift. */
const MOVING = Boolean(process.env.MOVING);
/** The frames held still that the far land at rest is read over, and the longest gap read. */
const [REST, GAPS] = [72, 36] as const;
/**
 * At each factor TAA offers, the most far land at rest may change: vista within this many times
 * factor 1's, glide at most this share.
 */
const [VISTA, GLIDE_REST] = [1.25, 0.001] as const;
/** The slow glide: cells a frame along the view, and frames. */
const GLIDE = [0.25, 36] as const;

/** Which pixels show land farther than `FAR_LAND`, from the depth buffer's drawn region, `stride` texels a row, and the near plane. */
function farMask(depths: Float32Array, stride: number, size: readonly [number, number], near: number) {
  const mask = new Uint8Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const depth = depths[Math.floor((y * size[1]) / HEIGHT) * stride + Math.floor((x * size[0]) / WIDTH)]!;
      const distance = (near * FAR) / ((FAR - near) * depth + near);
      mask[y * WIDTH + x] = depth > 0 && distance > FAR_LAND ? 1 : 0;
    }
  }
  return mask;
}

/**
 * The reference as a camera turned by `turn` radians of yaw from `yaw` and `pitch` would see it,
 * each pixel sampled bilinearly through the turn's homography, and the masked pixels that land
 * inside it: a turn moves nothing in the world, so what still differs moved on screen.
 */
function turned(reference: Uint8Array, mask: Uint8Array, yaw: number, pitch: number, turn: number) {
  const basis = (yaw: number) => {
    const ahead = facing(yaw, pitch);
    const across = Math.hypot(ahead[0], ahead[2]);
    const right = [-ahead[2] / across, 0, ahead[0] / across];
    const up = [-ahead[0] * ahead[1], ahead[0] * ahead[0] + ahead[2] * ahead[2], -ahead[2] * ahead[1]].map((v) => v / across);
    return [ahead, right, up] as const;
  };
  const [from, to] = [basis(yaw), basis(yaw + turn)];
  const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
  const tall = Math.tan(FOV / 2);
  const wide = (tall * WIDTH) / HEIGHT;
  const image = new Uint8Array(reference.length);
  const inside = new Uint8Array(mask.length);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const [sx, sy] = [((2 * (x + 0.5)) / WIDTH - 1) * wide, (1 - (2 * (y + 0.5)) / HEIGHT) * tall];
      const ray = [0, 1, 2].map((c) => to[0][c]! + to[1][c]! * sx + to[2][c]! * sy);
      const ahead = dot(ray, from[0]);
      const u = ((dot(ray, from[1]) / ahead / wide + 1) * WIDTH) / 2 - 0.5;
      const v = ((1 - dot(ray, from[2]) / ahead / tall) * HEIGHT) / 2 - 0.5;
      const [x0, y0] = [Math.floor(u), Math.floor(v)];
      if (x0 < 0 || y0 < 0 || x0 >= WIDTH - 1 || y0 >= HEIGHT - 1) continue;
      const at = y0 * WIDTH + x0;
      if (!(mask[at]! & mask[at + 1]! & mask[at + WIDTH]! & mask[at + WIDTH + 1]!)) continue;
      inside[y * WIDTH + x] = 1;
      const [fx, fy] = [u - x0, v - y0];
      for (let c = 0; c < 4; c++) {
        const top = reference[at * 4 + c]! * (1 - fx) + reference[(at + 1) * 4 + c]! * fx;
        const bottom = reference[(at + WIDTH) * 4 + c]! * (1 - fx) + reference[(at + WIDTH + 1) * 4 + c]! * fx;
        image[(y * WIDTH + x) * 4 + c] = Math.round(top * (1 - fy) + bottom * fy);
      }
    }
  }
  return { image, inside };
}

const percent = (share: number) => `${(share * 100).toFixed(2)}%`;

/**
 * The motion measure, over each far view: with the world held still, how much of the land past
 * `FAR_LAND` changes from frame to frame, after small moves and turns once TAA settles, and how much
 * crawls back and forth on a slow glide. A turn also compares against the reference reprojected
 * by the turn, which leaves only what moved on screen, beside the change resampling there and
 * back alone leaves. A steady far land barely changes under a
 * centimetre and never crawls. `ONLY=range` takes some, `DIFF=1` saves the changes marked over each view,
 * and `MOVING=1` lets the clouds drift.
 */
/**
 * A far view staged at `factor` and settled: a nudge there and back, so what redraws only once
 * the eye moves, such as the shadow's cascades, is drawn over the land as it now stands; then
 * which pixels show far land, and a step that holds the hour.
 */
async function settled(view: (typeof VIEWS)[number], factor = 1) {
  const shot = await stage(WIDTH, HEIGHT, { upscale: factor });
  const { loam } = shot;
  const { player } = loam;
  await place(shot, view);
  const hour = loam.day.hour;
  const step = async (count: number, dt = MOVING ? 1 / 60 : 0) => {
    for (let frame = 0; frame < count; frame++) {
      loam.day.hour = hour;
      await shot.run(1, dt);
    }
  };
  const home = [...player.position];
  player.position[1] = home[1]! + 1;
  await step(1);
  player.position.splice(0, 3, ...home);
  await step(SETTLE);
  const eye = player.eye;
  const near = nearFor(eye[1] - (loam.terrain.surfaceAt(eye[0], eye[2])?.height ?? eye[1]));
  const depth = shot.root.unwrap(loam.screen.textures.depth);
  const { width, height } = loam.screen.regions.depth;
  const mask = farMask(await depthsOf(shot.root, depth), depth.width, [width, height], near);
  return { shot, step, home, mask };
}

/**
 * The far land at rest: over `REST` frames with the world held still, the share of it that changes
 * between two frames, averaged over every gap from 1 to `GAPS` frames. One gap alone reads
 * whichever phase of TAA's jitter cycle and the dither's the two frames fall on: 40 frames are 5
 * cycles of factor 1's 8 phases but not of 1.25's 13, and at factor 1 a gap of 52 read 0.29%
 * where 40 read 0.08%.
 */
async function restOf(pixels: () => Promise<Uint8Array>, step: (count: number, dt?: number) => Promise<void>, mask: Uint8Array) {
  const frames: Uint8Array[] = [];
  for (let frame = 0; frame < REST; frame++) {
    await step(1, 0);
    frames.push(await pixels());
  }
  let share = 0;
  for (let gap = 1; gap <= GAPS; gap++) {
    let [sum, count] = [0, 0];
    for (let t = 0; t + gap < REST; t += 3) {
      sum += changeOf(frames[t]!, frames[t + gap]!, undefined, mask).share;
      count++;
    }
    share += sum / count / GAPS;
  }
  return share;
}

it('measures the far land in motion', async () => {
  const only = process.env.ONLY?.split(',');
  const notes: string[] = [];
  for (const view of VIEWS.filter(({ name }) => NAMES.includes(name) && (!only || only.includes(name)))) {
    const { shot, step, home, mask } = await settled(view);
    const { loam } = shot;
    const { player } = loam;
    const hour = loam.day.hour;
    const far = mask.reduce((sum, v) => sum + v, 0) / mask.length;
    const rest = await restOf(() => shot.pixels(), step, mask);
    const reference = await shot.pixels();
    const marks = new Uint8Array(reference.length);

    /** The share of the far land that changes a frame over eight frames, with time running or held. */
    const stillShare = async (dt: number) => {
      let share = 0;
      let last = await shot.pixels();
      for (let frame = 0; frame < 8; frame++) {
        loam.day.hour = hour;
        await shot.run(1, dt);
        const now = await shot.pixels();
        share += changeOf(last, now, undefined, mask).share / 8;
        last = now;
      }
      return share;
    };
    const still = await stillShare(MOVING ? 1 / 60 : 0);
    // With the clouds drifting, the same frames with the drift held: what changes then is not the
    // clouds' motion but what shimmers
    const held = MOVING ? ` (${percent(await stillShare(0))} with the drift held)` : '';

    const [yaw, pitch] = [player.yaw, player.pitch];
    const [ax, , az] = facing(yaw, 0);
    const moved: string[] = [];
    for (const [name, along, turn] of MOVES) {
      player.position.splice(0, 3, home[0]! - az * along, home[1]!, home[2]! + ax * along);
      player.face(yaw + (turn * Math.PI) / 180, pitch);
      await step(SETTLE);
      const now = await shot.pixels();
      const { share, mean } = changeOf(reference, now, name === '1 cm' ? marks : undefined, mask);
      let note = `${name} ${percent(share)} by ${mean.toFixed(2)}`;
      if (turn) {
        // Sampling between pixels blurs; there and back again bounds what that alone changes
        const radians = (turn * Math.PI) / 180;
        const { image, inside } = turned(reference, mask, yaw, pitch, radians);
        const back = turned(image, inside, yaw + radians, pitch, -radians);
        const kept = changeOf(image, now, undefined, inside);
        note += ` (${percent(kept.share)} by ${kept.mean.toFixed(2)} reprojected, sampling ${percent(changeOf(back.image, reference, undefined, back.inside).share)})`;
      }
      moved.push(note);
      player.position.splice(0, 3, ...home);
      player.face(yaw, pitch);
      await step(SETTLE);
    }

    const [dx, dy, dz] = facing(yaw, pitch);
    const pictures: Uint8Array[] = [];
    let flicker = 0;
    let steps = 0;
    for (let frame = 0; frame < GLIDE[1]; frame++) {
      player.position.splice(0, 3, player.position[0]! + dx * GLIDE[0], player.position[1]! + dy * GLIDE[0], player.position[2]! + dz * GLIDE[0]);
      await step(1);
      pictures.push(await shot.pixels());
      if (pictures.length < 3) continue;
      const [first, second, third] = pictures.slice(-3) as [Uint8Array, Uint8Array, Uint8Array];
      // More than 6 in the mean channel each way
      flicker += flickerShare(first, second, third, 18, mask, marks);
      steps++;
      pictures.shift();
    }

    notes.push(
      `${view.name}: far land ${percent(far)} of the frame; still ${percent(still)} change a frame${held}; at rest ${percent(rest)} over gaps of 1 to ${GAPS} frames; ` +
        `${moved.join(', ')}; glide crawls ${percent(flicker / steps)} a frame`,
    );
    if (process.env.DIFF) {
      savePng(`motion-${view.name}`, WIDTH, HEIGHT, reference);
      savePng(`motion-${view.name}-marks`, WIDTH, HEIGHT, marked(reference, marks));
    }
    shot.destroy();
  }
  writeFileSync(MOVING ? 'shots/motion-moving.txt' : 'shots/motion.txt', `${notes.join('\n')}\n`);
});

/**
 * The far land at rest at full size and drawn `UPSCALE` times smaller: vista 0.20 and 0.20%, glide
 * 0.046 and 0.067% when the limits were set.
 */
it('keeps the far land still at every factor', async () => {
  for (const name of ['vista', 'glide']) {
    let first = 0;
    for (const factor of [1, UPSCALE]) {
      const { shot, step, mask } = await settled(VIEWS.find((view) => view.name === name)!, factor);
      const rest = await restOf(() => shot.pixels(), step, mask);
      shot.destroy();
      if (factor === 1) first = rest;
      if (name === 'vista') expect(rest, `vista at ${factor}`).toBeLessThanOrEqual(first * VISTA);
      else expect(rest, `glide at ${factor}`).toBeLessThanOrEqual(GLIDE_REST);
    }
  }
}, 1_800_000);
