import { it } from 'vitest';
import { SPAWN } from '../../src/app/scene.ts';
import { tallBench } from '../bench.ts';
import { stage } from '../shoot.ts';

/**
 * The tall fall's bench at noon, seeded: its water starts as a trickle, swells twice and stops, a
 * frame a 15th of a second under `shots/generated/growth/<LABEL>/`.
 */
const LABEL = process.env.LABEL ?? 'base';
/** Each step's pour, in water a second, and how long it runs, in seconds; then how long to watch it stop. */
const STEPS = [
  [0.3, 4],
  [2, 3],
  [8, 3],
] as const;
const AFTER = 6;

it('shoots the tall fall growing and stopping', async () => {
  const shot = await stage(1280, 720, { upscale: 1, smooth: false, seeded: true });
  try {
    const { scene } = shot;
    const { player, blocks } = scene;
    scene.day.hour = 12;
    const [sx, , sz] = SPAWN.position;
    player.toggleFlying();
    player.position.splice(0, 3, sx, 120, sz);
    for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
    const bench = tallBench(blocks, Math.floor(sx) - 9, Math.floor(sz) - 13);
    const { at, eye } = bench.view;
    const [dx, dy, dz] = [eye[0] - at[0], eye[1] - at[1], eye[2] - at[2]];
    // Held at the eye every frame, so it never falls out of the view
    const stand = () => {
      player.velocity.fill(0);
      player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
      player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]!), eye[2]);
    };
    stand();
    for (let n = 0; n < 10; n++) await shot.run(30);
    let frame = 0;
    const watch = async (seconds: number) => {
      for (let n = 0; n < seconds * 15; n++) {
        stand();
        await shot.run(4);
        await shot.shoot(`growth/${LABEL}/${String(frame++).padStart(3, '0')}`);
      }
    };
    await watch(0.5);
    for (const [water, seconds] of STEPS) {
      scene.fluid.pour(bench.pour[0], bench.pour[2], { water, reach: 1.5, seconds, y: bench.pour[1] });
      await watch(seconds);
    }
    await watch(AFTER);
  } finally {
    shot.destroy();
  }
}, 600_000);
