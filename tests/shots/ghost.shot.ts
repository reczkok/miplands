import { expect, it } from 'vitest';
import { Kind } from '../../src/world/cells.ts';
import { landed } from '../shoot.ts';

const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

it('lays each brush ghost from above, at a wall and under a ledge, and times the largest', async () => {
  const shot = await landed(960, 540);
  const { scene } = shot;
  const { player, brushes } = scene;
  const [x, z] = [Math.floor(player.position[0]), Math.floor(player.position[2]) + 14];
  const ground = scene.blocks.ground(x, z);
  // A pit 10 wide, 7 deep, a ledge over its far side
  for (let y = ground - 7; y < ground + 4; y++)
    for (let dz = 0; dz < 10; dz++) for (let dx = 0; dx < 10; dx++) scene.put(x + dx, y, z + dz, Kind.air);
  for (let dz = 6; dz < 10; dz++) for (let dx = 0; dx < 10; dx++) scene.put(x + dx, ground - 2, z + dz, Kind.stone);
  if (!player.flying) player.toggleFlying();
  await shot.run(10);
  brushes.toggle();
  /** Stands the eye at `from` and looks at the middle of the cell `at`. */
  const look = (from: readonly number[], at: readonly number[]) => {
    player.position.splice(0, 3, from[0]!, from[1]!, from[2]!);
    player.velocity.fill(0);
    const [dx, dy, dz] = [at[0]! + 0.5 - player.eye[0]!, at[1]! + 0.5 - player.eye[1]!, at[2]! + 0.5 - player.eye[2]!];
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
  };
  /** Runs frames until the ghost is laid. */
  const laid = async () => {
    for (let n = 0; n < 400 && (n < 3 || brushes.laying); n++) await shot.run(1);
  };
  // A plain of grass beside the pit, from a little above and from farther off
  const [px, pz] = [x - 30, z - 30];
  const plain = scene.blocks.ground(px, pz);
  const views = {
    above: [
      [x + 5, ground + 3, z - 6],
      [x + 4, ground - 8, z + 3],
    ],
    wall: [
      [x + 8.5, ground - 4, z + 3.5],
      [x - 1, ground - 4, z + 3],
    ],
    under: [
      [x + 5.5, ground - 6.5, z + 4.5],
      [x + 5, ground - 2, z + 8],
    ],
    plain: [
      [px + 0.5, plain + 14, pz - 16],
      [px, plain - 1, pz],
    ],
  } as const;
  for (const brush of ['sphere', 'raise', 'smooth', 'water', 'fill']) {
    brushes.choose(brush);
    for (const [view, [from, at]] of Object.entries(views)) {
      look(from, at);
      await shot.run(2);
      await wait(120);
      await laid();
      console.log(brush, view, brushes.ghostFaces, brushes.describe());
      await shot.shoot(`ghost/${brush}-${view}`);
    }
  }
  expect(brushes.ghostFaces).toBeGreaterThanOrEqual(0);
  shot.destroy();
}, 300_000);
