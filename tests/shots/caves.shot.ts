import { it } from 'vitest';
import { SPAWN } from '../../src/app/scene.ts';
import { cavesBench } from '../bench.ts';
import { stage } from '../shoot.ts';

/**
 * The caves' bench at noon, seeded, a still from each view under `shots/generated/caves/<LABEL>/`;
 * VIEWS, comma-separated, picks some. Pick the same views to compare two builds, since each view
 * runs the clock on.
 */
const LABEL = process.env.LABEL ?? 'base';
const PICK = process.env.VIEWS?.split(',');

it('shoots the caves bench', async () => {
  const shot = await stage(1280, 720, { upscale: 1, smooth: false, seeded: true });
  try {
    const { scene } = shot;
    const { player, blocks } = scene;
    scene.day.hour = Number(process.env.HOUR ?? 12);
    const [sx, , sz] = SPAWN.position;
    player.toggleFlying();
    player.position.splice(0, 3, sx, 120, sz);
    for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
    const bench = cavesBench(blocks, scene.fluid, Math.floor(sx) - 22, Math.floor(sz) - 40);
    for (let n = 0; n < 40; n++) await shot.run(30);
    for (const [name, { at, eye }] of Object.entries(bench.views).filter(([name]) => !PICK || PICK.includes(name))) {
      const [dx, dy, dz] = [eye[0] - at[0], eye[1] - at[1], eye[2] - at[2]];
      player.velocity.fill(0);
      player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
      player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]!), eye[2]);
      await shot.run(30);
      await shot.shoot(`caves/${LABEL}/${name}`);
    }
  } finally {
    shot.destroy();
  }
}, 600_000);
