import { expect, it } from 'vitest';
import { Kind, SEA } from '../src/world/cells.ts';
import { facing } from '../src/sim/player.ts';
import { landed, pixelsOf } from './shoot.ts';

type Shot = Awaited<ReturnType<typeof landed>>;

/** A column of the lake at least four deep ahead of the player, along the view, and the view's way. */
function lakeAhead(scene: Shot['scene']) {
  const [dx, , dz] = facing(scene.player.yaw, 0);
  const [x0, , z0] = scene.player.position;
  for (let ahead = 4; ahead < 80; ahead++) {
    const [x, z] = [Math.floor(x0! + dx * ahead), Math.floor(z0! + dz * ahead)];
    if (scene.blocks.ground(x, z) <= SEA - 4) return { x, z };
  }
  throw new Error('no lake ahead');
}

/** The picture's mean blue over its mean red. */
async function blueness(shot: Shot) {
  const pixels = await pixelsOf(shot.root, shot.surface.texture);
  let [red, blue] = [0, 0];
  for (let at = 0; at < pixels.length; at += 4) {
    red += pixels[at]!;
    blue += pixels[at + 2]!;
  }
  return blue / Math.max(red, 1);
}

it('floods a tunnel dug under the lake from a shaft: the body swims in it and the eye sees the water', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const { player, blocks } = scene;
  const { x, z } = lakeAhead(scene);
  const bed = blocks.ground(x, z);
  const dig = (x0: number, x1: number, y0: number, y1: number, cz: number) => {
    for (let cx = x0; cx < x1; cx++) for (let y = y0; y < y1; y++) scene.put(cx, y, cz, Kind.air);
  };
  // A shaft eight down through the bed, and a tunnel two tall eight along x from its foot under
  // six cells of rock; beside it, a tunnel the same but sealed, which stays dry
  dig(x, x + 1, bed - 8, bed, z);
  dig(x + 1, x + 9, bed - 8, bed - 6, z);
  dig(x + 1, x + 9, bed - 8, bed - 6, z + 3);
  await shot.run(600);
  for (let cx = x + 1; cx < x + 9; cx++) expect(blocks.ground(cx, z)).toBeGreaterThan(bed - 6);

  const look = async (cz: number) => {
    player.position.splice(0, 3, x + 7.5, bed - 8, cz + 0.5);
    player.face(Math.PI / 2, 0);
    await shot.run(30);
    return { swimming: player.swimming, blue: await blueness(shot) };
  };
  const flooded = await look(z);
  const dry = await look(z + 3);
  expect(flooded.swimming, 'swimming in the flooded tunnel').toBe(true);
  expect(dry.swimming, 'dry in the sealed one').toBe(false);
  expect(flooded.blue, 'the flooded tunnel seen from under its water').toBeGreaterThan(dry.blue * 1.3);
  shot.destroy();
}, 300_000);

it('swims in a tunnel blasted down through the lake floor with small charges, then sideways', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const { player, blocks } = scene;
  const { x, z } = lakeAhead(scene);
  const bed = blocks.ground(x, z);
  // Charges set on the floor under the feet, each burst lowering it, then along x at the foot
  for (let n = 0; n < 3; n++) {
    player.position.splice(0, 3, x + 0.5, blocks.ground(x, z) + 0.2, z + 0.5);
    player.face(0, -1.55);
    await shot.run(2);
    scene.use('set');
    await shot.run(200);
  }
  const foot = blocks.ground(x, z);
  expect(foot).toBeLessThan(bed - 3);
  for (let n = 0; n < 3; n++) {
    let along = x;
    while (along < x + 12 && !blocks.solid(along + 1, foot, z)) along++;
    player.position.splice(0, 3, along + 0.5, foot + 0.1, z + 0.5);
    player.face(-Math.PI / 2, -0.2);
    await shot.run(2);
    scene.use('set');
    await shot.run(200);
  }
  await shot.run(300);
  // A cell of the side tunnel with the lake's floor still over it
  let at: number | undefined;
  for (let cx = x + 12; cx > x + 1 && at === undefined; cx--) {
    if (!blocks.solid(cx, foot, z) && !blocks.solid(cx, foot + 1, z) && blocks.ground(cx, z) > foot + 3) at = cx;
  }
  expect(at, 'a side tunnel under the floor').toBeDefined();
  player.position.splice(0, 3, at! + 0.5, foot, z + 0.5);
  await shot.run(30);
  expect(player.swimming).toBe(true);
  shot.destroy();
}, 300_000);
