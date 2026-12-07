import { it } from 'vitest';
import { Kind } from '../../src/world/cells.ts';
import { landed } from '../shoot.ts';

it('shoots a spring and a drain block, dry and pouring', async () => {
  const shot = await landed(960, 540);
  const { scene } = shot;
  const { player } = scene;
  const [x, z] = [Math.floor(player.position[0]), Math.floor(player.position[2]) + 6];
  const ground = scene.blocks.ground(x, z);
  // A spring on a pedestal and a drain set in the ground beside it, a stone ring around the drain
  scene.put(x, ground, z, Kind.stone);
  scene.put(x, ground + 1, z, Kind.spring);
  for (let dz = -1; dz <= 1; dz++)
    for (let dx = 2; dx <= 4; dx++) scene.put(x + dx, ground - 1, z + dz, dx === 3 && dz === 0 ? Kind.drain : Kind.stone);
  for (let dz = -1; dz <= 1; dz++) for (let dx = 2; dx <= 4; dx++) scene.put(x + dx, ground, z + dz, Kind.air);
  if (!player.flying) player.toggleFlying();
  player.position.splice(0, 3, x + 1.5, ground + 2, z - 4);
  player.velocity.fill(0);
  // Straight ahead along z, a little down onto them
  const [dy, dz] = [ground + 0.5 - player.eye[1]!, z + 0.5 - player.eye[2]!];
  player.face(Math.atan2(0, -dz), Math.atan2(dy, Math.abs(dz)));
  await shot.run(4);
  await shot.shoot('wells/dry');
  await shot.run(60 * 8);
  await shot.shoot('wells/pouring');
  console.log('churning on the pedestal', JSON.stringify(scene.fluid.churning()));
  // The same spring on flat grass, its water stepping down one cell
  scene.put(x, ground + 1, z, Kind.air);
  scene.put(x, ground, z, Kind.spring);
  await shot.run(60 * 12);
  console.log('churning on the grass', JSON.stringify(scene.fluid.churning()));
  await shot.shoot('wells/flat');
  shot.destroy();
}, 300_000);
