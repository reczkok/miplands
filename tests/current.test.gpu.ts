import { expect, it } from 'vitest';
import { Kind, SEA, VOLUME } from '../src/world/cells.ts';
import { facing } from '../src/sim/player.ts';
import { landed } from './shoot.ts';

/** The first column along the view from the player whose ground lies under the sea, and the view's way. */
function shoreAhead(scene: Awaited<ReturnType<typeof landed>>['scene']) {
  const [dx, , dz] = facing(scene.player.yaw, 0);
  const [x, , z] = scene.player.position;
  for (let ahead = 4; ahead < 60; ahead++) {
    if (scene.blocks.ground(Math.floor(x! + dx * ahead), Math.floor(z! + dz * ahead)) < SEA - 1) return { ahead, dx, dz };
  }
  throw new Error('no water ahead');
}

it('reads back the drift about the player as the cells hold it, and carries the body inland down a breached trench', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const { player, fluid } = scene;
  const { ahead, dx, dz } = shoreAhead(scene);
  const [x, , z] = player.position;
  const at = (along: number, side = 0) => [Math.floor(x! + dx * along - dz * side), Math.floor(z! + dz * along + dx * side)] as const;
  // A trench three wide from the sea back past the player, under the sea's level
  for (let along = ahead - 24; along < ahead + 1; along++) {
    for (let side = -1; side <= 1; side++) {
      const [cx, cz] = at(along, side);
      for (let y = SEA - 3; y < SEA + 12; y++) scene.put(cx, y, cz, Kind.air);
    }
  }
  const [startX, startZ] = at(ahead - 6);
  player.position.splice(0, 3, startX + 0.5, SEA - 3, startZ + 0.5);
  let fastest = 0;
  for (let frame = 0; frame < 600; frame++) {
    await shot.run(1);
    const drift = fluid.driftAt(player.position[0], player.position[2]);
    if (drift) fastest = Math.max(fastest, Math.hypot(drift[0], drift[1]));
    if (frame !== 90) continue;
    // Mid-flood, the water stopped: the probe's drift is the cells' own
    scene.freezeWater();
    await shot.run(4);
    const cells = (await fluid.cells.read()).columns;
    const [px, pz] = [Math.floor(player.position[0]), Math.floor(player.position[2])];
    let running = 0;
    let compared = 0;
    for (let cz = pz - 3; cz <= pz + 3; cz++) {
      for (let cx = px - 3; cx <= px + 3; cx++) {
        const { drift } = cells[(((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME)]!;
        const read = fluid.driftAt(cx, cz);
        if (!read) continue;
        expect([read[0], read[1]]).toEqual([drift.x, drift.y]);
        compared++;
        running = Math.max(running, Math.hypot(drift.x, drift.y));
      }
    }
    expect(compared).toBeGreaterThan(30);
    expect(running).toBeGreaterThan(0.5);
    scene.freezeWater();
  }
  // Inland is against the view, away from the sea
  const inland = -((player.position[0] - startX - 0.5) * dx + (player.position[2] - startZ - 0.5) * dz);
  expect(fastest).toBeGreaterThan(1);
  expect(inland).toBeGreaterThan(3);
  shot.destroy();
}, 300_000);
