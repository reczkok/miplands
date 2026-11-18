import { appendFileSync, writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { VOLUME } from '../src/cells.ts';
import { facing } from '../src/player.ts';
import { SPAWN } from '../src/scene.ts';
import { stage } from './shoot.ts';

const NOTES = 'shots/pit.txt';
const note = (line: string) => appendFileSync(NOTES, `${line}\n`);

type Shot = Awaited<ReturnType<typeof stage>>;

/** The water the window holds within `reach` of a point, on its side towards `ahead` and away from it. */
async function waterNear(shot: Shot, at: readonly [number, number], reach: number, ahead: readonly number[]) {
  const cells = (await shot.loam.fluid.cells.read()).columns;
  let [front, back] = [0, 0];
  for (let z = Math.floor(at[1] - reach); z <= at[1] + reach; z++) {
    for (let x = Math.floor(at[0] - reach); x <= at[0] + reach; x++) {
      const cell = cells[(((z % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((x % VOLUME) + VOLUME) % VOLUME)]!;
      if (cell.owner.x !== x || cell.owner.y !== z || Math.hypot(x + 0.5 - at[0], z + 0.5 - at[1]) > reach) continue;
      if ((x + 0.5 - at[0]) * ahead[0]! + (z + 0.5 - at[1]) * ahead[2]! > 0) front += cell.water;
      else back += cell.water;
    }
  }
  return `ahead ${front.toFixed(1)}, behind ${back.toFixed(1)}`;
}

/**
 * A pit blasted below the sea's level out of dry land by the lake while the eye is 300 cells off,
 * seen from there and on arrival; then a crater blasted in the lake's floor beside the eye, seen as
 * the lake runs into it and from 300 cells off once it left the window.
 */
it('pits by the sea, seen from afar and on arrival', async () => {
  writeFileSync(NOTES, '');
  const [hx, , hz] = SPAWN.position;
  const ahead = facing(SPAWN.yaw, 0);
  const along = (from: readonly [number, number], away: number) => [from[0] - ahead[0]! * away, from[1] - ahead[2]! * away] as const;
  const groundAt = (shot: Shot, x: number, z: number) => Math.max(shot.loam.blocks.ground(Math.floor(x), Math.floor(z)), 40);
  const fly = async (shot: Shot, x: number, z: number, lift: number) => {
    const { blocks, player } = shot.loam;
    player.position.splice(0, 3, x, 200, z);
    for (let n = 0; n < 200 && !(blocks.ready && blocks.ground(Math.floor(x), Math.floor(z)) > 0); n++) await shot.run(1);
    player.position[1] = groundAt(shot, x, z) + lift;
    await shot.run(30);
  };

  {
    const shot = await stage(1280, 720);
    const { loam } = shot;
    loam.day.hour = 12;
    loam.player.toggleFlying();
    const pit = [hx + ahead[0]! * 4, hz + ahead[2]! * 4] as const;
    const [fx, fz] = along(pit, 300);
    await fly(shot, fx, fz, 60);
    loam.blast([pit[0], loam.terrain.surfaceAt(pit[0], pit[1])?.height ?? 42, pit[1]], 10);
    // Long enough for the blast's dust to clear
    await shot.run(600);
    loam.player.face(SPAWN.yaw, -Math.atan2(loam.player.position[1]! - 38, 300));
    await shot.run(4);
    await shot.shoot('pit-dry-far');
    // The glide in, 270 cells at 45 a second, then ten seconds on
    for (let n = 0; n <= 360; n++) {
      const [x, z] = along(pit, 300 - (270 * n) / 360);
      loam.player.position[0] = x;
      loam.player.position[2] = z;
      await shot.run(1);
      if (n % 60 === 0 && n >= 240) note(`dry pit, ${(300 - (270 * n) / 360).toFixed(0)} cells off: ${await waterNear(shot, pit, 11, ahead)}`);
    }
    await shot.run(600);
    note(`dry pit, 10 s after: ${await waterNear(shot, pit, 11, ahead)}; tiles with their own water ${loam.fluid.pooled.claimed}`);
    const [nx, nz] = along(pit, 22);
    loam.player.position.splice(0, 3, nx, groundAt(shot, nx, nz) + 16, nz);
    loam.player.face(SPAWN.yaw, -Math.atan2(loam.player.position[1]! - 37, 22));
    await shot.run(30);
    await shot.shoot('pit-dry-near');
    shot.destroy();
  }

  {
    const shot = await stage(1280, 720);
    const { loam } = shot;
    loam.day.hour = 12;
    loam.player.toggleFlying();
    const crater = [hx + ahead[0]! * 40, hz + ahead[2]! * 40] as const;
    const [nx, nz] = along(crater, 34);
    await fly(shot, nx, nz, 18);
    loam.blast([crater[0], loam.blocks.ground(Math.floor(crater[0]), Math.floor(crater[1])), crater[1]], 12);
    for (const seconds of [1, 3]) {
      await shot.run(seconds === 1 ? 60 : 120);
      note(`sea-floor crater, ${seconds} s after: ${await waterNear(shot, crater, 13, ahead)}`);
    }
    // The blast throws the eye; back above the shore, looking down into the lake
    loam.player.position.splice(0, 3, nx, 58, nz);
    loam.player.face(SPAWN.yaw, -Math.atan2(58 - 36, 34));
    await shot.run(4);
    await shot.shoot('crater-near');
    // Away 300 cells at once, and a look back once the dust is gone
    const [fx, fz] = along(crater, 300);
    await fly(shot, fx, fz, 60);
    note(`sea-floor crater, left the window: tiles with their own water ${loam.fluid.pooled.claimed}, refused ${loam.fluid.pooled.refused}`);
    await shot.run(300);
    loam.player.face(SPAWN.yaw, -Math.atan2(loam.player.position[1]! - 38, 300));
    await shot.run(4);
    await shot.shoot('crater-far');
    // Back again, where the window takes what it left
    await fly(shot, nx, nz, 18);
    note(`sea-floor crater, back: ${await waterNear(shot, crater, 13, ahead)}`);
    shot.destroy();
  }
}, 600_000);
