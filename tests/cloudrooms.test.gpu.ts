import { expect, it } from 'vitest';
import { landed } from './shoot.ts';

it("reports what the clouds' lists lose past their rooms", async () => {
  // Rooms far under what the sky over the spawn lists, cubes and both far levels' columns
  const rooms = { cubes: 256, fine: 256, coarse: 256 };
  const shot = await landed(320, 180, { clouds: true, cloudRooms: rooms });
  await shot.run(60);
  const { clouds } = shot.scene.stats().capacity;
  shot.destroy();

  for (const [list, room] of Object.entries(rooms) as [keyof typeof rooms, number][]) {
    expect(clouds![list].room, list).toBe(room);
    expect(clouds![list].lost, list).toBeGreaterThan(0);
    expect(clouds![list].wanted - clouds![list].lost, list).toBe(room);
  }
}, 120_000);
