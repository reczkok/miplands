import { FAR, nearFor } from '../../src/app/scene.ts';
import type { View } from '../../src/app/views.ts';
import { changeOf, depthsOf, place, stage } from '../shoot.ts';

export const [WIDTH, HEIGHT] = [1280, 720];
/** Pixels whose land lies farther than this, in cells, are the far ones the measure reads. */
const FAR_LAND = 1000;
/** Frames TAA takes to settle after a move, with the world held still. */
export const SETTLE = 40;
/** The frames held still that the far land at rest is read over, and the longest gap read. */
const REST = 72;
export const GAPS = 36;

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
 * A far view staged at `factor` and settled: a nudge there and back, so what redraws only once
 * the eye moves, such as the shadow's cascades, is drawn over the land as it now stands; then
 * which pixels show far land, and a step that holds the hour.
 */
export async function settled(view: View, factor = 1, stepSeconds = 0) {
  const shot = await stage(WIDTH, HEIGHT, { upscale: factor });
  const { scene } = shot;
  const { player } = scene;
  await place(shot, view);
  const hour = scene.day.hour;
  const step = async (count: number, dt = stepSeconds) => {
    for (let frame = 0; frame < count; frame++) {
      scene.day.hour = hour;
      await shot.run(1, dt);
    }
  };
  const home = [...player.position];
  player.position[1] = home[1]! + 1;
  await step(1);
  player.position.splice(0, 3, ...home);
  await step(SETTLE);
  const eye = player.eye;
  const near = nearFor(eye[1] - (scene.terrain.surfaceAt(eye[0], eye[2])?.height ?? eye[1]));
  const depth = shot.root.unwrap(scene.screen.textures.depth);
  const { width, height } = scene.screen.regions.depth;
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
export async function restOf(pixels: () => Promise<Uint8Array>, step: (count: number, dt?: number) => Promise<void>, mask: Uint8Array) {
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
