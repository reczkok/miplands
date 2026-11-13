import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { facing } from '../src/player.ts';
import { changeOf, halvesOf, stage } from './shoot.ts';
import { place, VIEWS } from './views.ts';

const [WIDTH, HEIGHT] = [1280, 720];
/** Frames TAA takes to settle, with the world held still. */
const SETTLE = 40;
/** Frames of each move, and its speed: degrees of yaw a frame for the turn, cells a frame for the glide. */
const FRAMES = 20;
const MOVES = [
  ['turn', 0.5, 0],
  ['glide', 0, 1],
] as const;
/** The cloud views, and those where cloud lies over far land. */
const NAMES = ['above-clouds', 'under-cloud', 'in-cloud', 'ridges', 'far-horizon'];

/** Which pixels the cloud layer covers by more than a tenth, from its quarter-size march. */
async function cloudMask(shot: Awaited<ReturnType<typeof stage>>) {
  const texture = shot.root.unwrap(shot.loam.screen.textures.cloud);
  const values = await halvesOf(shot.root, texture);
  const low = shot.loam.screen.regions.cloud;
  const mask = new Uint8Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const [lx, ly] = [Math.floor((x * low.width) / WIDTH), Math.floor((y * low.height) / HEIGHT)];
      mask[y * WIDTH + x] = values[(ly * texture.width + lx) * 4 + 3]! < 0.9 ? 1 : 0;
    }
  }
  return mask;
}

const percent = (share: number) => `${(share * 100).toFixed(2)}%`;

/**
 * The cloud layer's ghosting: after a steady turn and a glide, how far the moving frame differs
 * from the same pose once TAA settles, over the pixels the clouds cover and over the rest. The
 * clouds march afresh each frame, so what lags is the history the picture keeps.
 */
it('measures the clouds ghosting', async () => {
  const notes: string[] = [];
  for (const view of VIEWS.filter(({ name }) => NAMES.includes(name))) {
    const shot = await stage(WIDTH, HEIGHT);
    const { player } = shot.loam;
    await place(shot, view);
    const [home, yaw, pitch] = [[...player.position], player.yaw, player.pitch];
    const results: string[] = [];
    // What changes from one settled frame to the next, the march's jitter left after TAA
    await shot.run(SETTLE, 0);
    const before = await shot.pixels();
    await shot.run(1, 0);
    const still = changeOf(before, await shot.pixels(), undefined, await cloudMask(shot));
    results.push(`still: cloud ${percent(still.share)} by ${still.mean.toFixed(2)}`);
    for (const [name, turn, glide] of MOVES) {
      player.position.splice(0, 3, ...home);
      player.face(yaw, pitch);
      await shot.run(SETTLE, 0);
      const [dx, dy, dz] = facing(yaw, pitch);
      for (let frame = 1; frame <= FRAMES; frame++) {
        player.face(yaw + (turn * frame * Math.PI) / 180, pitch);
        player.position.splice(0, 3, home[0]! + dx * glide * frame, home[1]! + dy * glide * frame, home[2]! + dz * glide * frame);
        await shot.run(1, 0);
      }
      const moving = await shot.pixels();
      await shot.run(SETTLE, 0);
      const settled = await shot.pixels();
      const cloud = await cloudMask(shot);
      const clear = cloud.map((v) => 1 - v);
      const [over, rest] = [changeOf(settled, moving, undefined, cloud), changeOf(settled, moving, undefined, clear)];
      const covered = cloud.reduce((sum, v) => sum + v, 0) / cloud.length;
      results.push(`${name}: cloud ${percent(over.share)} by ${over.mean.toFixed(2)}, rest ${percent(rest.share)} by ${rest.mean.toFixed(2)}`);
      if (name === 'turn') results.unshift(`cloud covers ${percent(covered)}`);
    }
    notes.push(`${view.name}: ${results.join('; ')}`);
    shot.destroy();
  }
  writeFileSync('shots/ghost.txt', `${notes.join('\n')}\n`);
});
