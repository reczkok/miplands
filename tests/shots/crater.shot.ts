import { expect, it } from 'vitest';
import { place, stage } from '../shoot.ts';

// A big throw goes into the bricks over many frames, so the land the editor lays over the finest
// map must end as the cells do in every column of its crater, not only in a small blast's
it('lays a big crater as its cells', async () => {
  const REACH = 60;
  const shot = await stage(640, 360, { seeded: false });
  const { scene } = shot;
  const [x, z] = [-3486, -5506];
  await place(shot, { name: 'crater', hour: 12, at: [x, z], height: 60, yaw: 0, pitch: -0.3 });
  const { player } = scene;
  const pin = (eye: readonly number[]) => player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]!), eye[2]!);
  const ground = scene.terrain.landAt(x, z)!;
  // Held over it, so the volume holds the whole crater whatever the blast shoves
  const over = [x, ground + 70, z];
  for (let n = 0; n < 300 && !scene.blocks.holds(x - REACH, z - REACH); n++) {
    pin(over);
    await shot.run(1);
  }
  const before = new Map<number, number>();
  for (let dz = -REACH; dz <= REACH; dz++)
    for (let dx = -REACH; dx <= REACH; dx++) before.set(dz * 1000 + dx, scene.blocks.ground(x + dx, z + dz));
  pin([x, ground + 45, z]);
  player.face(player.yaw, -Math.PI / 2 + 0.01);
  scene.use('big');
  for (let n = 0; n < 400; n++) {
    pin(over);
    await shot.run(1);
  }
  let seen = 0;
  let deeper = 0;
  const differ: string[] = [];
  for (let dz = -REACH; dz <= REACH; dz++) {
    for (let dx = -REACH; dx <= REACH; dx++) {
      const [cx, cz] = [x + dx, z + dz];
      const laid = scene.terrain.landAt(cx, cz);
      if (laid === undefined || !scene.blocks.holds(cx, cz)) continue;
      seen++;
      const cells = scene.blocks.ground(cx, cz);
      if (cells <= before.get(dz * 1000 + dx)! - 10) deeper++;
      if (laid !== cells) differ.push(`${cx},${cz}: laid ${laid}, cells ${cells}`);
    }
  }
  expect(seen).toBe((2 * REACH + 1) ** 2);
  // The throw carved a crater there
  expect(deeper).toBeGreaterThan(1000);
  expect(differ.slice(0, 8)).toEqual([]);
}, 600_000);
