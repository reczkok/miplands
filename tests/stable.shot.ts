import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { changedShare, hover, marked, savePng, stage } from './shoot.ts';

const [WIDTH, HEIGHT] = [1280, 720];

/**
 * The stability measure: with the camera and time held still, the share of pixels that change
 * between frames, on the ground, from a height, at the far shore and from high above. `DIFF=1`
 * saves where they change, `ONLY=shore` takes some.
 */
it('measures flicker', async () => {
  const notes: string[] = [];
  const views = [
    ['ground', -0.15, 1.7],
    ['height', -0.05, 40],
    // The far shore across the lake, low over the water, and shores seen from high above
    ['shore', -0.015, 1.7],
    ['altitude', -0.3, 320],
  ] as const;
  for (const [name, pitch, lift] of views.filter(([name]) => !process.env.ONLY || process.env.ONLY.split(',').includes(name))) {
    const shot = await stage(WIDTH, HEIGHT);
    const { loam } = shot;
    const { player } = loam;
    loam.day.hour = 17;
    const [x, z] = [Math.floor(player.position[0]), Math.floor(player.position[2])];
    player.toggleFlying();
    player.face(player.yaw, pitch);
    for (let n = 0; n < 40 && !(loam.blocks.ready && loam.blocks.ground(x, z) > 0); n++) await shot.run(1);
    // The scene sets the player on the ground in the frame after the land arrives
    await shot.run(1);
    hover(player, loam.blocks.ground(x, z), lift);
    await shot.run(6, 1 / 30);
    loam.settle();
    await shot.run(60, 0);
    let last = await shot.pixels();
    const shares: number[] = [];
    const changed = new Uint8Array(last.length);
    for (let frame = 0; frame < 8; frame++) {
      await shot.run(1, 0);
      const now = await shot.pixels();
      shares.push(changedShare(last, now, 6, changed));
      last = now;
    }
    const mean = shares.reduce((a, b) => a + b) / shares.length;
    notes.push(`${name}: ${(mean * 100).toFixed(3)}% of pixels change a frame (worst ${(Math.max(...shares) * 100).toFixed(3)}%)`);
    if (process.env.DIFF) {
      savePng(`flicker-${name}`, WIDTH, HEIGHT, marked(last, changed));
    }
    shot.destroy();
  }
  writeFileSync('shots/flicker.txt', `${notes.join('\n')}\n`);
});
