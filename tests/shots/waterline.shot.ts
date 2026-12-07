import { spawn } from 'node:child_process';
import { it } from 'vitest';
import { LEVEL, SEA } from '../../src/world/cells.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { landed, outputPath, pixelsOf, savePng } from '../shoot.ts';

/**
 * Films the eye bobbing through the sea's surface on dawn.node into shots/generated/waterline/:
 * in calm shallows looking at the shore, and beside a pour that sets the water rocking, each for
 * eight seconds, the eye rising and sinking `BOB` cells about the surface every three. `TAG=`
 * names the clips.
 */
const TAG = process.env.TAG ?? 'base';
const [WIDTH, HEIGHT] = [1280, 720];
const BOB = 0.35;

it('films the eye passing through the surface', { timeout: 900_000 }, async () => {
  const shot = await landed(WIDTH, HEIGHT);
  const { scene } = shot;
  const { player, blocks, terrain, day, fluid } = scene;
  if (!scene.frozen.hour) scene.freezeHour();
  day.hour = 11;
  const land = (x: number, z: number) => terrain.landAt(x, z) ?? SEA;
  const [sx, , sz] = SPAWN.position;
  /** Shallows 3 to 5 deep with a shore 8 to 16 cells one way, and the way to it. */
  let shallow: { at: readonly [number, number]; way: readonly [number, number] } | undefined;
  for (let r = 0; r <= 600 && !shallow; r += 3) {
    for (let a = 0; a < 96 && !shallow; a++) {
      const [x, z] = [Math.round(sx + Math.cos((a / 96) * Math.PI * 2) * r), Math.round(sz + Math.sin((a / 96) * Math.PI * 2) * r)];
      if (land(x, z) > SEA - 3 || land(x, z) < SEA - 5) continue;
      for (const way of [
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, -1],
      ] as const) {
        if ([8, 12, 16].some((d) => land(x + way[0] * d, z + way[1] * d) >= SEA + 1) && land(x - way[0] * 6, z - way[1] * 6) <= SEA - 2)
          shallow = { at: [x, z], way };
      }
    }
  }
  if (!shallow) throw new Error('No shallows near spawn');
  const [x, z] = [shallow.at[0] + 0.5, shallow.at[1] + 0.5];
  player.toggleFlying();
  const pin = (y: number) => player.position.splice(0, 3, x, y - player.eyeHeight, z);
  pin(LEVEL);
  player.face(Math.atan2(-shallow.way[0], -shallow.way[1]), 0.05);
  for (let n = 0; n < 400 && !(blocks.ready && blocks.holds(Math.floor(x), Math.floor(z))); n++) await shot.run(1, 1 / 30);
  await shot.run(60, 1 / 30);

  /** The water's surface at the eye's column as the CPU last read it, eased so the eye bobs about its mean. */
  let mean = LEVEL;
  const surface = () => {
    const depths = fluid.depthsAt(x, z);
    const there = depths ? (depths.ground ?? blocks.ground(Math.floor(x), Math.floor(z))) + depths.water : LEVEL;
    mean += (there - mean) * 0.05;
    return mean;
  };
  const film = async (name: string) => {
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
      '18',
      '-preset',
      'slow',
      '-pix_fmt',
      'yuv420p',
      outputPath(`waterline/${name}-${TAG}.mp4`),
    ]);
    for (let n = 0; n < 240; n++) {
      pin(surface() + BOB * Math.sin((n / 30) * ((Math.PI * 2) / 3)));
      await shot.run(1, 1 / 30);
      const pixels = await pixelsOf(shot.root, shot.surface.texture);
      recording.stdin!.write(pixels);
      if (n % 15 === 0) savePng(`waterline/${name}-${TAG}-${String(n).padStart(3, '0')}`, WIDTH, HEIGHT, pixels);
    }
    recording.stdin!.end();
    await new Promise((resolve) => recording.on('close', resolve));
  };
  await film('calm');
  // A pour three cells ahead sets the water rocking about the eye
  fluid.pour(x - shallow.way[0] * -3, z - shallow.way[1] * -3, { water: 6, reach: 1.5, seconds: 1e6 });
  for (let n = 0; n < 90; n++) {
    surface();
    await shot.run(1, 1 / 30);
  }
  await film('waves');
  shot.destroy();
});
