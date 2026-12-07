import { spawn } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { Kind, SEA } from '../../src/world/cells.ts';
import { QUALITY, SPAWN } from '../../src/app/scene.ts';
import { landed, outputPath, pixelsOf, savePng } from '../shoot.ts';

/**
 * Films a swim out of the sea on dawn.node into shots/generated/swim/: the body starts under the
 * water 5 cells off a stone bank built `HIGH` cells over the sea (1 by default), swims up
 * with Space, floats, then walks at the bank with W held, and Space too with `SPACE=1`. Writes the
 * clip, stills every second and the feet's height a frame in `trace-*.txt`.
 */
const TAG = process.env.TAG ?? 'base';
const HIGH = Number(process.env.HIGH ?? 1);
const SPACE = process.env.SPACE === '1';
const [WIDTH, HEIGHT] = [1280, 720];

it('films a swim out of the sea onto a bank', { timeout: 900_000 }, async () => {
  const shot = await landed(WIDTH, HEIGHT, { ...QUALITY.medium, aim: false });
  const { player, blocks, terrain, day } = shot.scene;
  day.hour = 10;
  shot.scene.freezeHour();
  const [sx, , sz] = SPAWN.position;
  // The nearest stretch of sea by spawn 10 cells from its shore all round, by the land's maps
  const deep = (x: number, z: number) => (terrain.landAt(x, z) ?? SEA) < SEA - 3;
  let sea: [number, number] | undefined;
  for (let r = 0; r <= 400 && !sea; r += 4) {
    for (let a = 0; a < 64 && !sea; a++) {
      const [x, z] = [Math.round(sx + Math.cos((a / 64) * Math.PI * 2) * r), Math.round(sz + Math.sin((a / 64) * Math.PI * 2) * r)];
      if (
        [
          [0, 0],
          [10, 0],
          [-10, 0],
          [0, 10],
          [0, -10],
        ].every(([dx, dz]) => deep(x + dx!, z + dz!))
      )
        sea = [x, z];
    }
  }
  if (!sea) throw new Error('No sea near spawn');
  const [x, z] = sea;
  player.toggleFlying();
  player.position.splice(0, 3, x + 0.5, SEA + 20, z + 0.5);
  for (let n = 0; n < 400 && !(blocks.ready && blocks.holds(x - 8, z - 8) && blocks.holds(x + 8, z + 8)); n++) await shot.run(1, 1 / 30);
  await shot.run(20, 1 / 30);
  // A stone bank `HIGH` over the sea, its edge along x, the sea west of it
  const bank: [number, number, number, number][] = [];
  for (let dz = -5; dz <= 5; dz++) {
    for (let dx = 0; dx < 6; dx++) {
      for (let y = blocks.ground(x + dx, z + dz); y < SEA + HIGH; y++) bank.push([x + dx, y, z + dz, Kind.stone]);
    }
  }
  blocks.place(bank);
  player.toggleFlying();
  const out = [-1, 0] as const;
  const [startX, startZ] = [x + 0.5 + out[0] * 5, z + 0.5];
  player.position.splice(0, 3, startX, SEA - 2.5, startZ);
  player.face(Math.atan2(out[0], out[1]), -0.12);
  await shot.run(30, 1 / 30);
  player.position.splice(0, 3, startX, SEA - 2.5, startZ);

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
    outputPath(`swim/out-${HIGH}-${TAG}.mp4`),
  ]);
  const trace: string[] = [];
  let n = 0;
  const frames = async (count: number) => {
    for (let left = 0; left < count; left++, n++) {
      await shot.run(1, 1 / 30);
      const pixels = await pixelsOf(shot.root, shot.surface.texture);
      recording.stdin!.write(pixels);
      if (n % 30 === 0) savePng(`swim/out-${HIGH}-${TAG}-${String(n).padStart(3, '0')}`, WIDTH, HEIGHT, pixels);
      const [px, py, pz] = player.position;
      trace.push(
        `${(n / 30).toFixed(2)} feet ${py!.toFixed(3)} along ${((px! - x - 0.5) * out[0] + (pz! - z - 0.5) * out[1]).toFixed(2)} swimming ${player.swimming} grounded ${player.grounded}`,
      );
    }
  };
  player.keys.add('Space');
  await frames(60);
  player.keys.delete('Space');
  await frames(45);
  player.keys.add('KeyW');
  if (SPACE) player.keys.add('Space');
  // On until it stands two cells onto the bank, or gives up
  for (let left = 0; left < 150 && !(player.grounded && player.position[0] > x + 2); left++) await frames(1);
  player.keys.clear();
  await frames(30);
  recording.stdin!.end();
  await new Promise((resolve) => recording.on('close', resolve));
  writeFileSync(outputPath(`swim/trace-${HIGH}-${TAG}.txt`), `${trace.join('\n')}\n`);
  shot.destroy();
});
