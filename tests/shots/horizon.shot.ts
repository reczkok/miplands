import { appendFileSync } from 'node:fs';
import { it } from 'vitest';
import { LEVEL, SEA } from '../../src/world/cells.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { sunHeightAt } from '../../src/render/sky.ts';
import { landed, outputPath } from '../shoot.ts';

/**
 * The sea's far edge on dawn.node, looking across open water at land far over it, at noon and as
 * the sun sets, with the eye floating a hand over the water and standing a cell and a half over it,
 * into shots/generated/horizon/`<noon|sunset>-<float|stand>-<TAG>.png`: where the far water meets
 * the far land's shore, which must stay one clean line.
 */
const TAG = process.env.TAG ?? 'base';

it('shows the far shore across the sea', { timeout: 900_000 }, async () => {
  const shot = await landed(1600, 900);
  const { scene } = shot;
  const { player, blocks, terrain, day } = scene;
  if (!scene.frozen.hour) scene.freezeHour();
  const land = (x: number, z: number) => terrain.landAt(x, z) ?? SEA;
  const [sx, , sz] = SPAWN.position;
  /** Open water 6 deep, with sea 200 cells on along a way and land standing over it within 600. */
  let found: { at: readonly [number, number]; way: number } | undefined;
  for (let r = 0; r <= 900 && !found; r += 8) {
    for (let a = 0; a < 64 && !found; a++) {
      const [x, z] = [Math.round(sx + Math.cos((a / 64) * Math.PI * 2) * r), Math.round(sz + Math.sin((a / 64) * Math.PI * 2) * r)];
      if (land(x, z) > SEA - 6) continue;
      for (let w = 0; w < 32 && !found; w++) {
        const [dx, dz] = [Math.cos((w / 32) * Math.PI * 2), Math.sin((w / 32) * Math.PI * 2)];
        const along = (d: number) => land(Math.round(x + dx * d), Math.round(z + dz * d));
        let open = true;
        for (let d = 4; d <= 200 && open; d += 4) open = along(d) <= SEA - 2;
        let shore = false;
        if (open) for (let d = 200; d <= 600 && !shore; d += 8) shore = along(d) >= SEA + 6;
        if (open && shore) found = { at: [x, z], way: Math.atan2(-dx, -dz) };
      }
    }
  }
  if (!found) throw new Error('No open sea facing land near spawn');
  appendFileSync(outputPath('horizon/places.txt'), `${found.at} facing ${found.way.toFixed(3)}\n`);
  const [x, z] = [found.at[0] + 0.5, found.at[1] + 0.5];
  let sunset = 12;
  while (sunHeightAt(sunset) > 0.05) sunset += 0.05;
  player.toggleFlying();
  for (const [name, hour] of [
    ['noon', 12],
    ['sunset', sunset],
  ] as const) {
    for (const [held, over] of [
      ['float', 0.2],
      ['stand', 1.5],
    ] as const) {
      day.hour = hour;
      for (let n = 0; n < 400 && !(blocks.ready && blocks.holds(Math.floor(x), Math.floor(z))); n++) await shot.run(1, 1 / 30);
      for (let n = 0; n < 120; n++) {
        player.position.splice(0, 3, x, LEVEL + over - player.eyeHeight, z);
        player.face(found.way, -0.02);
        await shot.run(1, 1 / 30);
      }
      await shot.shoot(`horizon/${name}-${held}-${TAG}`);
    }
  }
  shot.destroy();
});
