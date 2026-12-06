import { it } from 'vitest';
import { Kind } from '../../src/world/cells.ts';
import { place, stage } from '../shoot.ts';

/** Blocks placed on the lawn by the start and a dug top, at noon, to shots/generated/lawn/. */
it('places blocks on the lawn', { timeout: 900_000 }, async () => {
  const shot = await stage(960, 540, { seeded: true });
  const { scene } = shot;
  const { blocks, player } = scene;
  try {
    const [x, z] = [3800, -2740];
    await place(shot, { name: 'lawn', hour: 12, at: [x, z], lift: 4, pitch: -0.3 });
    const top = blocks.ground(x, z);
    [Kind.soil, Kind.stone, Kind.sand, Kind.grass].forEach((kind, n) => scene.put(x + n * 2, top, z, kind));
    scene.put(x + 8, top - 1, z, Kind.air);
    const eye = [x + 4.5, top + 4, z + 5];
    player.velocity.fill(0);
    player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
    player.face(0, -0.55);
    await shot.run(60);
    await shot.shoot(`lawn/${process.env.TAG ?? 'now'}`);
  } finally {
    shot.destroy();
  }
});
