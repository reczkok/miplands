import { appendFileSync } from 'node:fs';
import { it } from 'vitest';
import { QUALITY } from '../../src/app/scene.ts';
import { stage } from '../shoot.ts';

/**
 * How full the clouds' lists run: the cubes facing the air and the far levels' columns at eyes
 * spread over the world, against the capacities the culls dispatch over. OUT names the file.
 */
it('counts the clouds listed over the world', async () => {
  const shot = await stage(640, 360, { ...QUALITY.medium, clouds: true, seeded: false });
  const { scene } = shot;
  const out = process.env.OUT ?? '/dev/stderr';
  await shot.run(60);
  const rows: [number, number, number][] = [];
  const step = Number(process.env.STEP ?? 6000);
  const reach = Number(process.env.REACH ?? 30000);
  for (let z = -reach; z <= reach; z += step) {
    for (let x = -reach; x <= reach; x += step) {
      if (!scene.player.flying) scene.player.toggleFlying();
      for (let n = 0; n < 50; n++) {
        scene.player.velocity.fill(0);
        scene.player.position.splice(0, 3, x, 400, z);
        await shot.run(1);
      }
      const [fine, coarse] = scene.banks!.farCount;
      rows.push([scene.banks!.count, fine, coarse]);
      appendFileSync(out, `${x} ${z}: cubes ${scene.banks!.count} fine ${fine} coarse ${coarse}\n`);
    }
  }
  const most = [0, 1, 2].map((k) => Math.max(...rows.map((row) => row[k]!)));
  const mean = [0, 1, 2].map((k) => Math.round(rows.reduce((sum, row) => sum + row[k]!, 0) / rows.length));
  appendFileSync(out, `most ${most.join(' ')}, mean ${mean.join(' ')} over ${rows.length} eyes\n`);
  shot.destroy();
}, 3_600_000);
