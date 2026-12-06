import { expect, it } from 'vitest';
import { Kind, SEA, VOLUME } from '../../src/world/cells.ts';
import { facing } from '../../src/sim/player.ts';
import { SPAN, UNDER_BAND, WETS } from '../../src/terrain/terrain.ts';
import { landed } from '../shoot.ts';

/**
 * A straight tunnel 120 cells long from the spawn lake inland, 2 under to 2 over the sea, lit by
 * lamps and filled from the lake while the window holds all of it. Then the eye stands 20 cells in,
 * looking inland, so the tunnel past 84 lies past the window and its water comes from level 0's
 * wet lists, which must list it as a cave. Saves `<LABEL>-filled.png`, seen from 60 in, and
 * `<LABEL>-tunnel.png`.
 */
it('keeps a flooded tunnel drawn past the window', async () => {
  const shot = await landed(Number(process.env.W ?? 1280), Number(process.env.H ?? 720));
  try {
    const { scene } = shot;
    const { player, blocks, terrain } = scene;
    const label = process.env.LABEL ?? 'cave';
    const [dx, , dz] = facing(player.yaw, 0);
    const [x0, , z0] = player.position;
    let at: [number, number] | undefined;
    for (let ahead = 4; ahead < 80 && !at; ahead++) {
      const [x, z] = [Math.floor(x0! + dx * ahead), Math.floor(z0! + dz * ahead)];
      if (blocks.ground(x, z) <= SEA - 4) at = [x, z];
    }
    if (!at) throw new Error('no lake ahead');
    const [x, z] = at;
    // Along the axis nearest the way back from the lake, so the eye sees down it
    const [ux, uz] = Math.abs(dx) > Math.abs(dz) ? [-Math.sign(dx), 0] : [0, -Math.sign(dz)];
    const cellAt = (t: number, b: number) => [x + ux * t - uz * b, z + uz * t + ux * b] as const;
    if (!player.flying) player.toggleFlying();
    const [cx, cz] = cellAt(60, 0);
    const held = () => {
      const [ox, oz] = [terrain.origins[0]!.x + (SPAN - VOLUME) / 2, terrain.origins[0]!.y + (SPAN - VOLUME) / 2];
      return blocks.ready && blocks.holds(ox, oz) && blocks.holds(ox + VOLUME - 1, oz + VOLUME - 1) && blocks.holds(cx, cz);
    };
    for (let n = 0; n < 120 && !held(); n++) {
      player.velocity.fill(0);
      player.position.splice(0, 3, cx + 0.5, SEA + 20, cz + 0.5);
      await shot.run(1);
    }
    for (let t = 0; t < 120; t++) {
      for (let b = -2; b <= 2; b++) {
        const [px, pz] = cellAt(t, b);
        for (let y = SEA - 2; y < SEA + 2; y++) scene.put(px, y, pz, Kind.air);
      }
      if (t >= 44 && t % 8 === 4) scene.put(...(([px, pz]) => [px, SEA + 1, pz] as const)(cellAt(t, 3)), Kind.lamp);
    }
    await shot.run(Number(process.env.FILL ?? 2400));
    const look = async (t: number, frames: number) => {
      const [fx, fz] = cellAt(t, 0);
      player.face(Math.atan2(-ux, -uz), -0.04);
      scene.day.hour = 12;
      for (let n = 0; n < frames; n++) {
        player.position.splice(0, 3, fx + 0.5, SEA + 0.3, fz + 0.5);
        player.velocity.fill(0);
        await shot.run(1);
      }
    };
    await look(60, 120);
    await shot.shoot(`${label}-filled`);
    await look(20, 240);
    await shot.shoot(`${label}-tunnel`);
    // Level 0's wet list in each cell of the covered tunnel past the window holds a cave
    const maps = await terrain.maps.read();
    const origin = terrain.origins[0]!;
    const caves = Array.from({ length: 21 }, (_, k) => {
      const [px, pz] = cellAt(90 + k, 0);
      const block = maps[WETS + (pz - origin.y) * SPAN + px - origin.x]!;
      const count = block ? (maps[block]! & 0xffff) >>> 1 : 0;
      return Array.from({ length: count }, (_, i) => maps[block + 1 + i * 2]!).some((floor) => (floor & UNDER_BAND) !== 0);
    });
    expect(caves.every(Boolean)).toBe(true);
    expect((await scene.sea.runs()).lost).toBe(0);
  } finally {
    shot.destroy();
  }
}, 900_000);
