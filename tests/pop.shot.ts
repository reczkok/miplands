import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { changedShare, marked, savePng, stage } from './shoot.ts';

const [WIDTH, HEIGHT] = [1280, 720];

/**
 * The pop measure: from one still eye, the share of pixels that change when a level moves under
 * it. The eye steps past the level's threshold and back; the level keeps its new place, so any
 * change is pop. `DIFF=1` saves where, and `TINT=1` tints each level in those pictures.
 */
it('measures pop as levels move', async () => {
  const notes: string[] = [];
  const shot = await stage(WIDTH, HEIGHT, { smooth: false });
  const { loam } = shot;
  const { player } = loam;
  loam.day.hour = 12;
  player.toggleFlying();
  // Beside a cliff some fifty cells off, at the volume's edge, where the skirts meet the sides
  const home = [4672.5, 75, -2895.5] as const;
  player.position.splice(0, 3, ...home);
  player.face(1.6, -0.12);
  for (let n = 0; n < 150 && !(loam.blocks.ready && loam.blocks.ground(4672, -2896) > 0); n++) await shot.run(1);
  // Over the ground, which the ranges raised past the eye's old height
  player.position[1] = loam.blocks.ground(4672, -2896) + 14;
  // The sky's light bakes around the eye on a clock, and the exposure adapts; let both settle
  await shot.run(30, 1 / 30);
  loam.settle();
  if (process.env.TINT) loam.toggleLevels();
  await shot.run(4, 0);
  for (let level = 0; level < 5; level++) {
    // Nearly half a step from the level's centre; a further third of a step moves it, and back
    // where it was the eye is still near enough to its new centre to keep it there
    const step = 16 * 2 ** level;
    const still = Math.round(home[0] / step) * step + 0.45 * step;
    const ground = (x: number) => loam.terrain.surfaceAt(x, home[2])?.height ?? 0;
    // Over the higher ground of the two places, which the eye keeps between them
    player.position[1] = Math.max(ground(still), ground(still + 0.35 * step)) + 14;
    player.position[0] = still;
    await shot.run(3, 0);
    const before = await shot.pixels();
    player.position[0] = still + 0.35 * step;
    await shot.run(1, 0);
    // The frame that rebuilt the level against the same view once everything has settled
    const rebuilt = await shot.pixels();
    await shot.run(2, 0);
    const settled = await shot.pixels();
    const staleMarks = new Uint8Array(rebuilt.length);
    const stale = changedShare(rebuilt, settled, 6, staleMarks);
    if (process.env.DIFF) {
      savePng(`stale-${level}`, WIDTH, HEIGHT, marked(rebuilt, staleMarks));
      savePng(`rebuilt-${level}`, WIDTH, HEIGHT, rebuilt);
      savePng(`settled-${level}`, WIDTH, HEIGHT, settled);
    }
    player.position[0] = still;
    await shot.run(2, 0);
    const after = await shot.pixels();
    const popMarks = new Uint8Array(after.length);
    const changed = changedShare(before, after, 6, popMarks);
    const share = (value: number) => `${(value * 100).toFixed(3)}%`;
    notes.push(`level ${level}: ${share(changed)} of pixels change; the rebuilding frame differs from the settled one in ${share(stale)}`);
    if (process.env.DIFF) {
      savePng(`pop-${level}`, WIDTH, HEIGHT, marked(after, popMarks));
      savePng(`before-${level}`, WIDTH, HEIGHT, before);
      savePng(`after-${level}`, WIDTH, HEIGHT, after);
    }
  }

  /** Takes the picture, runs `trip`, puts the eye back and compares: what differs is pop. */
  async function back(name: string, trip: () => Promise<void>) {
    const start = [...player.position];
    const [yaw, pitch] = [player.yaw, player.pitch];
    await shot.run(3, 0);
    const before = await shot.pixels();
    await trip();
    player.position.splice(0, 3, ...start);
    player.face(yaw, pitch);
    await shot.run(3, 0);
    const after = await shot.pixels();
    const marks = new Uint8Array(after.length);
    notes.push(`${name}: ${(changedShare(before, after, 6, marks) * 100).toFixed(3)}% of pixels change`);
    if (process.env.DIFF) savePng(`pop-${name}`, WIDTH, HEIGHT, marked(after, marks));
  }
  // A glide of 240 cells at 50 cells a second and back, over the land
  await back('glide', async () => {
    const [x, y] = [player.position[0], player.position[1]];
    for (let n = 1; n <= 480; n++) {
      const along = 50 * (n <= 240 ? n : 480 - n) / 60;
      player.position[0] = x + along;
      player.position[1] = Math.max(y, (loam.terrain.surfaceAt(x + along, home[2])?.height ?? 0) + 14);
      await shot.run(1, 0);
    }
  });
  // A full turn in two seconds
  await back('turn', async () => {
    const [yaw, pitch] = [player.yaw, player.pitch];
    for (let n = 1; n <= 120; n++) {
      player.face(yaw + (n / 120) * Math.PI * 2, pitch);
      await shot.run(1, 0);
    }
  });
  shot.destroy();
  writeFileSync('shots/pop.txt', `${notes.join('\n')}\n`);
});
