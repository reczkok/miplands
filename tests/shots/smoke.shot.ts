import { spawn } from 'node:child_process';
import { it } from 'vitest';
import { SEA } from '../../src/world/cells.ts';
import { QUALITY, SPAWN } from '../../src/app/scene.ts';
import { outputPath, pixelsOf, savePng, stage } from '../shoot.ts';

/**
 * Films blasts' smoke from a low eye on dawn.node into shots/generated/smoke/: four small charges
 * landing 3 to 6 cells in front of an eye on the rim of their craters, looking a little down into
 * them; four three cells apart set off within a second, from 20 cells back and 3 above the ground; and a big
 * charge on the turf by spawn and on the steepest slope near it, from 60 cells back, each for six
 * seconds. `TAG=` names the clips and stills; `CLIPS=` picks them.
 */
const TAG = process.env.TAG ?? 'base';
const [WIDTH, HEIGHT] = [1600, 900];
const CLIPS = (process.env.CLIPS ?? 'rim,small,turf,slope').split(',');

it('films the smoke of a big charge near the ground', { timeout: 1_800_000 }, async () => {
  const shot = await stage(WIDTH, HEIGHT, { ...QUALITY.medium, aim: false });
  const { player, blocks, terrain, day } = shot.scene;
  const groundAt = (x: number, z: number) =>
    blocks.holds(Math.floor(x), Math.floor(z)) ? blocks.ground(Math.floor(x), Math.floor(z)) : (terrain.heightAt(x, z) ?? 0);
  const pin = (eye: readonly number[]) => player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
  const lookAt = (target: readonly number[]) => {
    const eye = player.eye;
    const [dx, dy, dz] = [target[0]! - eye[0], target[1]! - eye[1], target[2]! - eye[2]];
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
  };
  const hold = async (eye: readonly number[]) => {
    pin(eye);
    for (let n = 0; n < 400 && !(blocks.ready && blocks.holds(Math.floor(eye[0]!), Math.floor(eye[2]!))); n++) await shot.run(1, 1 / 30);
    await shot.run(30, 1 / 30);
  };
  player.toggleFlying();
  day.hour = 10;
  const [sx, , sz] = SPAWN.position;
  await hold([sx, groundAt(sx, sz) + 30, sz]);

  /** The steepest rise over 16 cells within 60 of spawn, and the way it climbs. */
  let slope: { at: number[]; up: readonly number[]; rise: number } = { at: [sx, sz], up: [1, 0], rise: -1 };
  for (let r = 16; r <= 60; r += 4) {
    for (let a = 0; a < 32; a++) {
      const [x, z] = [Math.round(sx + Math.cos((a / 32) * Math.PI * 2) * r), Math.round(sz + Math.sin((a / 32) * Math.PI * 2) * r)];
      for (const [ux, uz] of [
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, -1],
      ] as const) {
        const rise = groundAt(x + ux * 8, z + uz * 8) - groundAt(x - ux * 8, z - uz * 8);
        if (rise > slope.rise && groundAt(x, z) > 2) slope = { at: [x, z], up: [ux, uz], rise };
      }
    }
  }

  const dry = (x: number, z: number) => (terrain.landAt(x, z) ?? 0) >= SEA;
  /** Films six seconds after `act` sets charges off around `at`, from `distance` back along `back`, looking `lift` above it. */
  const film = async (
    name: string,
    at: readonly number[],
    back: readonly number[],
    distance: number,
    lift: number,
    act: (target: readonly number[], frame: () => Promise<Uint8Array>) => Promise<void>,
  ) => {
    const target = [at[0]! + 0.5, groundAt(at[0]!, at[1]!), at[1]! + 0.5];
    let [ex, ez] = [target[0]! + back[0]! * distance, target[2]! + back[1]! * distance];
    for (let n = 0; n < 20 && !dry(ex, ez); n++) [ex, ez] = [ex - back[0]! * 2, ez - back[1]! * 2];
    const eye = [ex, groundAt(ex, ez) + (distance < 10 ? 2 : 3), ez];
    await hold(eye);
    lookAt([target[0]!, target[1]! + lift, target[2]!]);
    await shot.run(20, 1 / 30);
    const recording = spawn('ffmpeg', [
      '-y',
      '-loglevel',
      'error',
      '-f',
      'rawvideo',
      '-pix_fmt',
      'rgba',
      '-s',
      `${WIDTH}x${HEIGHT}`,
      '-r',
      '30',
      '-i',
      '-',
      '-c:v',
      'libx264',
      '-crf',
      '16',
      '-preset',
      'slow',
      '-pix_fmt',
      'yuv420p',
      outputPath(`smoke/${name}-${TAG}.mp4`),
    ]);
    const frame = async () => {
      pin(eye);
      lookAt([target[0]!, target[1]! + lift, target[2]!]);
      await shot.run(1, 1 / 30);
      const pixels = await pixelsOf(shot.root, shot.surface.texture);
      recording.stdin!.write(pixels);
      return pixels;
    };
    await act(target, frame);
    pin(eye);
    for (let n = 1; n <= 180; n++) {
      const pixels = await frame();
      if (n % 30 === 0 || n === 76 || n === 77) savePng(`smoke/${name}-${TAG}-${String(n).padStart(3, '0')}`, WIDTH, HEIGHT, pixels);
    }
    recording.stdin!.end();
    await new Promise((resolve) => recording.on('close', resolve));
  };

  /** Throws a charge straight down from `high` over a point. */
  const drop = (x: number, z: number, high: number, big: boolean) => {
    pin([x, groundAt(x, z) + high, z]);
    player.face(player.yaw, -Math.PI / 2 + 0.01);
    if (big) shot.scene.use('big');
    else shot.scene.use('throw');
  };
  const turf = [Math.floor(sx) + 12, Math.floor(sz) + 6];
  if (CLIPS.includes('rim')) {
    await film('rim', turf, [-0.8, -0.6], 5, 1, async (target, frame) => {
      // Ahead of the eye and to each side, one every quarter second
      for (const [side, ahead] of [
        [-1.5, -1],
        [1.5, 0],
        [-0.5, 1],
        [1, -0.5],
      ] as const) {
        drop(target[0]! + 0.6 * side + 0.8 * ahead, target[2]! - 0.8 * side + 0.6 * ahead, 5, false);
        for (let n = 0; n < 8; n++) await frame();
      }
    });
  }
  if (CLIPS.includes('small')) {
    await film('small', turf, [-0.8, -0.6], 20, 2, async (target, frame) => {
      // Across the view, one every quarter second
      for (const offset of [-4.5, -1.5, 1.5, 4.5]) {
        drop(target[0]! + 0.6 * offset, target[2]! - 0.8 * offset, 5, false);
        for (let n = 0; n < 8; n++) await frame();
      }
    });
  }
  // From high enough to burst as it lands
  if (CLIPS.includes('turf')) await film('turf', turf, [-0.8, -0.6], 60, 10, async (target) => drop(target[0]!, target[2]!, 45, true));
  // Seen from below, with the slope rising behind the burst
  if (CLIPS.includes('slope'))
    await film('slope', slope.at, [-slope.up[0]!, -slope.up[1]!], 60, 10, async (target) => drop(target[0]!, target[2]!, 45, true));
  shot.destroy();
});
