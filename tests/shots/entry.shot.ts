import { it } from 'vitest';
import { SPAWN } from '../../src/app/scene.ts';
import { tallBench } from '../bench.ts';
import { stage } from '../shoot.ts';

/**
 * The tall fall's bench at noon, seeded, its water running: the eye flies off along the bench's
 * view until the fall leaves the fluid's window, then comes back, a frame every other one under
 * `shots/generated/entry/<LABEL>/`, the fall in view all the way.
 */
const LABEL = process.env.LABEL ?? 'base';
/** How far the eye goes from the fall, how near it comes back, and how fast, in cells and cells a second. */
const AWAY = 140;
const NEAR = 30;
const SPEED = 30;

it('shoots the tall fall as its column comes back into the window', async () => {
  const shot = await stage(960, 540, { upscale: 1, smooth: false, seeded: true });
  try {
    const { scene } = shot;
    const { player, blocks } = scene;
    scene.day.hour = 12;
    const [sx, , sz] = SPAWN.position;
    player.toggleFlying();
    player.position.splice(0, 3, sx, 120, sz);
    for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
    const bench = tallBench(blocks, Math.floor(sx) - 9, Math.floor(sz) - 13);
    const { at, eye: seen } = bench.view;
    const way = [seen[0] - at[0], seen[1] - at[1], seen[2] - at[2]];
    const length = Math.hypot(way[0]!, way[1]!, way[2]!);
    // Along the bench's own view of the fall, `away` cells from what it looks at
    const standAt = (away: number) => {
      const eye = way.map((v, axis) => at[axis]! + (v / length) * away);
      const [dx, dy, dz] = [eye[0]! - at[0], eye[1]! - at[1], eye[2]! - at[2]];
      player.velocity.fill(0);
      player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
      player.position.splice(0, 3, ...eye);
    };
    scene.fluid.pour(bench.pour[0], bench.pour[2], { water: 4, reach: 1.5, seconds: 1e6, y: bench.pour[1] });
    standAt(NEAR);
    for (let n = 0; n < 20; n++) {
      standAt(NEAR);
      await shot.run(30);
    }
    for (let away = NEAR; away < AWAY; away += SPEED / 60) {
      standAt(away);
      await shot.run(1);
    }
    for (let n = 0; n < 240; n++) {
      standAt(AWAY);
      await shot.run(1);
    }
    let frame = 0;
    for (let away = AWAY; away > NEAR; away -= SPEED / 60) {
      standAt(away);
      await shot.run(1);
      if (Math.round((away * 60) / SPEED) % 2 === 0) await shot.shoot(`entry/${LABEL}/${String(frame++).padStart(3, '0')}`);
    }
    for (let n = 0; n < 60; n++) {
      standAt(NEAR);
      await shot.run(1);
      if (n % 2 === 0) await shot.shoot(`entry/${LABEL}/${String(frame++).padStart(3, '0')}`);
    }
  } finally {
    shot.destroy();
  }
}, 900_000);
