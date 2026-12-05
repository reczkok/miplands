import { expect, it } from 'vitest';
import { facing } from '../src/sim/player.ts';
import { badPixels, halvesOf, place, stage } from './shoot.ts';
import { VIEWS } from '../src/app/views.ts';

/** The pitches of the sweep through the horizon, a hundredth of a radian apart, and the yaws it is taken at. */
const PITCHES = Array.from({ length: 61 }, (_, n) => (n - 30) / 100);
const YAWS = [0, 1.7, 3.4, 5.1];

/** The pixels of the composite that are black in every channel, as it turns what is not finite. */
async function blackPixels(root: Parameters<typeof halvesOf>[0], texture: GPUTexture) {
  const values = await halvesOf(root, texture);
  let black = 0;
  for (let at = 0; at < values.length; at += 4) if (values[at] === 0 && values[at + 1] === 0 && values[at + 2] === 0) black++;
  return black;
}

/**
 * One NaN in the picture lives on in TAA's history and spreads through bloom's levels; a ray a
 * hair over the horizon once made a row of them, which the composite turned black. Every view, a
 * sweep of the pitch through the horizon from the shore, and a banked glide keep the scene's
 * target finite and the composite's free of black.
 */
it('keeps every target finite through the views, the horizon and a roll', async () => {
  const shot = await stage(640, 360);
  const { scene, root } = shot;
  const { player } = scene;
  const [hdr, lit] = [scene.screen.textures.hdr, scene.screen.textures.lit].map((texture) => root.unwrap(texture));
  const broken: string[] = [];
  const check = async (where: string, composite = true) => {
    const found = (await badPixels(root, hdr!, Number.POSITIVE_INFINITY)).broken;
    const black = composite ? await blackPixels(root, lit!) : 0;
    if (found || black) broken.push(`${where}: ${found} not finite, ${black} black`);
  };

  player.toggleFlying();
  for (const hour of [22, 19]) {
    scene.day.hour = hour;
    player.position.splice(0, 3, 4672.5, 70, -2895.5);
    for (let n = 0; n < 30 && !scene.blocks.ready; n++) await shot.run(1);
    for (let turn = 0; turn < 24; turn++) {
      player.face(turn * 0.27, -0.6 + (turn % 5) * 0.3);
      await shot.run(1);
      await check(`water and grass at ${hour}: turn ${turn}`, false);
    }
    for (let n = 0; n < 8; n++) {
      player.position[0] += 37;
      player.position[1] = 40 + n * 6;
      player.face(1.2, -0.3);
      await shot.run(1);
      await check(`water and grass at ${hour}: scroll ${n}`, false);
    }
  }

  // `place` takes off from the ground
  const go = async (view: (typeof VIEWS)[number]) => {
    if (player.flying) player.toggleFlying();
    await place(shot, view);
  };
  for (const view of VIEWS) {
    await go(view);
    await check(view.name);
  }
  await go(VIEWS.find(({ name }) => name === 'shore')!);
  for (const yaw of YAWS) {
    for (const pitch of PITCHES) {
      player.face(yaw, pitch);
      await shot.run(1);
      await check(`shore ${yaw} ${pitch}`);
    }
  }
  // Turning as it glides banks the camera
  const [dx, , dz] = facing(player.yaw, 0);
  player.openWings([dx * 30, 0, dz * 30]);
  for (let frame = 0; frame < 40; frame++) {
    player.face(player.yaw + 0.04, Math.sin(frame / 6) * 0.1);
    await shot.run(1);
    await check(`roll ${frame}`);
  }
  shot.destroy();
  if (process.env.BROKEN) console.log(broken.join('\n'));
  expect(broken).toEqual([]);
}, 600_000);
