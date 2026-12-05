import { expect, it } from 'vitest';
import { SPAWN } from '../src/app/scene.ts';
import { fallsBench } from './bench.ts';
import { stage } from './shoot.ts';

it('lists every fall it finds over an open edge or counts it lost', async () => {
  const shot = await stage(320, 180, { smooth: false, seeded: true });
  const { scene } = shot;
  const { player, blocks } = scene;
  const [sx, , sz] = SPAWN.position;
  player.toggleFlying();
  player.position.splice(0, 3, sx, 120, sz);
  for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
  fallsBench(blocks, scene.fluid, Math.floor(sx) - 16, Math.floor(sz) - 40);
  // The water finds its way down the bench
  for (let n = 0; n < 20; n++) await shot.run(30);
  const { falls } = scene.stats().capacity;
  shot.destroy();

  expect(falls.open).toBeGreaterThan(0);
  expect(falls.listed + falls.lost).toBe(falls.open);
}, 180_000);
