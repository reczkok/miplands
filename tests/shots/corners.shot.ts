import { it, vi } from 'vitest';
import * as falls from '../../src/water/falls.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { cornersBench } from '../bench.ts';
import { stage } from '../shoot.ts';

/**
 * The corners' bench at noon, seeded, a still from each view under
 * `shots/generated/corners/<LABEL>/`; VIEWS, comma-separated, picks some. FRAMES, a count, also
 * saves that many frames a 30th of a second apart of the first view, for a video. NOFALLS=1 lists
 * no falls, to tell their sheets from the water's.
 */
const LABEL = process.env.LABEL ?? 'base';
const PICK = process.env.VIEWS?.split(',');
const FRAMES = Number(process.env.FRAMES ?? 0);

it('shoots the corners bench', async () => {
  if (process.env.NOFALLS === '1') {
    const create = falls.create;
    vi.spyOn(falls, 'create').mockImplementationOnce((...args) => ({ ...create(...args), record() {} }));
  }
  const shot = await stage(1280, 720, { upscale: 1, smooth: false, seeded: true });
  try {
    const { scene } = shot;
    const { player, blocks } = scene;
    scene.day.hour = Number(process.env.HOUR ?? 12);
    const [sx, , sz] = SPAWN.position;
    player.toggleFlying();
    player.position.splice(0, 3, sx, 120, sz);
    for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
    const bench = cornersBench(blocks, scene.fluid, Math.floor(sx) - 22, Math.floor(sz) - 40);
    for (let n = 0; n < 40; n++) await shot.run(30);
    const views = Object.entries(bench.views).filter(([name]) => !PICK || PICK.includes(name));
    for (const [name, { at, eye }] of views) {
      const [dx, dy, dz] = [eye[0] - at[0], eye[1] - at[1], eye[2] - at[2]];
      player.velocity.fill(0);
      player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
      player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]!), eye[2]);
      await shot.run(30);
      await shot.shoot(`corners/${LABEL}/${name}`);
      if (name === views[0]![0]) {
        for (let n = 0; n < FRAMES; n++) {
          await shot.run(2);
          await shot.shoot(`corners/${LABEL}/frames/${String(n).padStart(3, '0')}`);
        }
      }
    }
  } finally {
    shot.destroy();
  }
}, 600_000);
