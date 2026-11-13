import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { facing } from '../src/player.ts';
import { FAR, FOV, nearFor } from '../src/scene.ts';
import { depthsOf, savePng, stage } from './shoot.ts';
import { place, VIEWS } from './views.ts';

const [WIDTH, HEIGHT] = [1280, 720];
/** Pixels whose land lies farther than this, in cells, are the far ones the measure reads. */
const FAR_LAND = 1000;
/** Frames TAA takes to settle after a move, with the world held still. */
const SETTLE = 40;
/**
 * The far views, and the small moves of the camera each one takes: along its right, in cells, or
 * a turn, in degrees; the first moves nowhere, for the change settling alone leaves.
 */
const NAMES = ['ridges', 'range', 'summit', 'glide', 'far-horizon', 'vista', 'long-shadow'];
const MOVES = [
  ['none', 0, 0],
  ['1 cm', 0.01, 0],
  ['10 cm', 0.1, 0],
  ['1 m', 1, 0],
  ['turn 0.01°', 0, 0.01],
  ['turn 0.05°', 0, 0.05],
] as const;
/** The slow glide: cells a frame along the view, and frames. */
const GLIDE = [0.25, 36] as const;

/** Which pixels show land farther than `FAR_LAND`, from the depth buffer and the near plane. */
function farMask(depths: Float32Array, size: readonly [number, number], near: number) {
  const mask = new Uint8Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const depth = depths[Math.floor((y * size[1]) / HEIGHT) * size[0] + Math.floor((x * size[0]) / WIDTH)]!;
      const distance = near / (1 - (depth * (FAR - near)) / FAR);
      mask[y * WIDTH + x] = depth < 1 && distance > FAR_LAND ? 1 : 0;
    }
  }
  return mask;
}

/** Over the masked pixels: the share whose brightest channel changes by more than 6, and the mean change of their mean channel. */
function change(before: Uint8Array, after: Uint8Array, mask: Uint8Array, marks?: Uint8Array) {
  let [changed, sum, count] = [0, 0, 0];
  for (let at = 0; at < mask.length; at++) {
    if (!mask[at]) continue;
    const deltas = [0, 1, 2].map((c) => Math.abs(before[at * 4 + c]! - after[at * 4 + c]!));
    if (Math.max(...deltas) > 6) {
      changed++;
      if (marks) marks[at * 4] = 255;
    }
    sum += (deltas[0]! + deltas[1]! + deltas[2]!) / 3;
    count++;
  }
  return { share: changed / Math.max(count, 1), mean: sum / Math.max(count, 1) };
}

/** Over the masked pixels, the share that turn brighter then darker, or darker then brighter, by more than 6 each time. */
function reversals(first: Uint8Array, second: Uint8Array, third: Uint8Array, mask: Uint8Array, marks?: Uint8Array) {
  let [flickered, count] = [0, 0];
  for (let at = 0; at < mask.length; at++) {
    if (!mask[at]) continue;
    const [a, b, c] = [first, second, third].map((p) => (p[at * 4]! + p[at * 4 + 1]! + p[at * 4 + 2]!) / 3) as [number, number, number];
    if ((b - a > 6 && b - c > 6) || (a - b > 6 && c - b > 6)) {
      flickered++;
      if (marks) marks[at * 4 + 1] = 255;
    }
    count++;
  }
  return flickered / Math.max(count, 1);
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
 * centimetre and never crawls. `ONLY=range` takes some, `DIFF=1` saves the changes marked over each view.
 */
it('measures the far land in motion', async () => {
  const only = process.env.ONLY?.split(',');
  const notes: string[] = [];
  for (const view of VIEWS.filter(({ name }) => NAMES.includes(name) && (!only || only.includes(name)))) {
    const shot = await stage(WIDTH, HEIGHT);
    const { loam } = shot;
    const { player } = loam;
    await place(shot, view);
    // Particles near the eye, such as the rush of a wisp caught on arrival, die out first: they
    // are not the land, and frozen they swing across the picture under the smallest move
    const placed = [...player.position];
    await shot.run(SETTLE * 3, 1 / 60);
    player.position.splice(0, 3, ...placed);
    // A nudge there and back, so what redraws only once the eye moves, such as the shadow's
    // cascades, is drawn over the land as it now stands before the reference
    const home = [...player.position];
    player.position[1] = home[1]! + 1;
    await shot.run(1, 0);
    player.position.splice(0, 3, ...home);
    await shot.run(SETTLE, 0);
    const eye = player.eye;
    const near = nearFor(eye[1] - (loam.terrain.surfaceAt(eye[0], eye[2])?.height ?? eye[1]));
    const depth = shot.root.unwrap(loam.screen.textures.depth);
    const mask = farMask(await depthsOf(shot.root, depth), [depth.width, depth.height], near);
    const far = mask.reduce((sum, v) => sum + v, 0) / mask.length;
    const reference = await shot.pixels();
    const marks = new Uint8Array(reference.length);

    let still = 0;
    let last = reference;
    for (let frame = 0; frame < 8; frame++) {
      await shot.run(1, 0);
      const now = await shot.pixels();
      still += change(last, now, mask).share / 8;
      last = now;
    }

    const [yaw, pitch] = [player.yaw, player.pitch];
    const [ax, , az] = facing(yaw, 0);
    const moved: string[] = [];
    for (const [name, along, turn] of MOVES) {
      player.position.splice(0, 3, home[0]! - az * along, home[1]!, home[2]! + ax * along);
      player.face(yaw + (turn * Math.PI) / 180, pitch);
      await shot.run(SETTLE, 0);
      const now = await shot.pixels();
      const { share, mean } = change(reference, now, mask, name === '1 cm' ? marks : undefined);
      let note = `${name} ${percent(share)} by ${mean.toFixed(2)}`;
      if (turn) {
        // Sampling between pixels blurs; there and back again bounds what that alone changes
        const radians = (turn * Math.PI) / 180;
        const { image, inside } = turned(reference, mask, yaw, pitch, radians);
        const back = turned(image, inside, yaw + radians, pitch, -radians);
        const kept = change(image, now, inside);
        note += ` (${percent(kept.share)} by ${kept.mean.toFixed(2)} reprojected, sampling ${percent(change(back.image, reference, back.inside).share)})`;
      }
      moved.push(note);
      player.position.splice(0, 3, ...home);
      player.face(yaw, pitch);
      await shot.run(SETTLE, 0);
    }

    const [dx, dy, dz] = facing(yaw, pitch);
    const pictures: Uint8Array[] = [];
    let flicker = 0;
    let steps = 0;
    for (let frame = 0; frame < GLIDE[1]; frame++) {
      player.position.splice(0, 3, player.position[0]! + dx * GLIDE[0], player.position[1]! + dy * GLIDE[0], player.position[2]! + dz * GLIDE[0]);
      await shot.run(1, 0);
      pictures.push(await shot.pixels());
      if (pictures.length < 3) continue;
      const [first, second, third] = pictures.slice(-3) as [Uint8Array, Uint8Array, Uint8Array];
      flicker += reversals(first, second, third, mask, marks);
      steps++;
      pictures.shift();
    }

    notes.push(
      `${view.name}: far land ${percent(far)} of the frame; still ${percent(still)} change a frame; ` +
        `${moved.join(', ')}; glide crawls ${percent(flicker / steps)} a frame`,
    );
    if (process.env.DIFF) {
      savePng(`motion-${view.name}`, WIDTH, HEIGHT, reference);
      savePng(`motion-${view.name}-marks`, WIDTH, HEIGHT, reference.map((v, at) => (at % 4 === 3 ? 255 : Math.max(marks[at]!, v >> 2))));
    }
    shot.destroy();
  }
  writeFileSync('shots/motion.txt', `${notes.join('\n')}\n`);
});
