import { mkdirSync } from 'node:fs';
import { it } from 'vitest';
import { stage } from './shoot.ts';

// Leaves falling from the world's oak wood: the eye stands at its edge, the oaks' crowns over it,
// and after the leaves have had `WARM` seconds to fall, shoots `STILLS` stills a second apart,
// saved as shots/bench/falling-*. AT moves the eye as "x,z,lift,yaw,pitch".
const [W, H] = [1280, 720];
const WARM = Number(process.env.WARM ?? 8);
const STILLS = Number(process.env.STILLS ?? 5);
const [x, z, lift, yaw, pitch] = (process.env.AT ?? '3684,-2836,0,2.19,0.18').split(',').map(Number) as [number, number, number, number, number];

it('shoots leaves falling', async () => {
  mkdirSync('shots/bench', { recursive: true });
  const shot = await stage(W, H, { aim: false });
  const { loam } = shot;
  const { leaves } = loam;
  if (!leaves) throw new Error('Falling leaves must be enabled');
  const { player, blocks } = loam;
  player.toggleFlying();
  player.position.splice(0, 3, x, 120, z);
  for (let n = 0; n < 600 && !(blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0); n++) await shot.run(1);
  const ground = blocks.ground(Math.floor(x), Math.floor(z)) + 1;
  loam.day.hour = 12;
  const hold = async (seconds: number) => {
    for (let n = 0; n < seconds * 60; n++) {
      player.position.splice(0, 3, x, ground + lift, z);
      player.face(yaw, pitch);
      await shot.run(1);
    }
  };
  await hold(WARM);
  for (let n = 0; n < STILLS; n++) {
    await shot.shoot(`bench/falling-${n}`);
    console.log(`falling-${n}: ${await leaves.count()} leaves`);
    await hold(1);
  }
  shot.destroy();
}, 600_000);
