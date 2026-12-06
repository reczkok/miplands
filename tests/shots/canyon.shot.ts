import { mkdirSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { VOLUME } from '../../src/world/cells.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { canyonBench } from '../bench.ts';
import { stage } from '../shoot.ts';

/**
 * The owner's 0:09 canyon stair, rebuilt from the replay's ground, noon, seeded: a still of each
 * view under `OUT/<LABEL>/`, as the replay's world positions and yaw, pitch. `ONLY` names views.
 */
const OUT = process.env.OUT ?? new URL('../../shots/canyon/', import.meta.url).pathname;
const LABEL = process.env.LABEL ?? 'base';
const ONLY = process.env.ONLY?.split(',');
const [WIDTH, HEIGHT] = [Number(process.env.WIDTH ?? 1280), Number(process.env.HEIGHT ?? 720)];

/** Poses in the replay's world: the flight's row 540, then nearer the left of the lip. */
const VIEWS = [
  { name: 'flight', at: [3948.093, 154.292, -2413.43], yaw: -3.088, pitch: 0.006 },
  { name: 'lip', at: [3946, 155, -2402], yaw: -3.0, pitch: -0.15 },
  { name: 'above', at: [3950, 162, -2404], yaw: -3.1, pitch: -0.55 },
] as const;

it('shoots the canyon stair', async () => {
  const dir = `${OUT}/${LABEL}/`;
  mkdirSync(dir, { recursive: true });
  const shot = await stage(WIDTH, HEIGHT, { upscale: 1, smooth: process.env.SMOOTH === '1', seeded: true });
  const { scene } = shot;
  const { player, blocks } = scene;
  scene.day.hour = 12;
  const [sx, , sz] = SPAWN.position;
  player.toggleFlying();
  player.position.splice(0, 3, sx, 120, sz);
  for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
  const canyon = canyonBench(blocks, scene.fluid, Math.floor(sx) - 25, Math.floor(sz) - 20);
  const stand = (view: (typeof VIEWS)[number]) => {
    player.velocity.fill(0);
    player.face(view.yaw, view.pitch);
    player.position.splice(0, 3, ...canyon.at(view.at[0], view.at[1], view.at[2]));
  };
  stand(VIEWS[0]);
  for (let n = 0; n < Number(process.env.SETTLE ?? 60); n++) {
    stand(VIEWS[0]);
    await shot.run(30);
  }
  try {
    for (const view of VIEWS) {
      if (ONLY && !ONLY.includes(view.name)) continue;
      for (let n = 0; n < 30; n++) {
        stand(view);
        await shot.run(1);
      }
      const png = new PNG({ width: WIDTH, height: HEIGHT });
      png.data.set(await shot.pixels());
      writeFileSync(`${dir}${view.name}.png`, PNG.sync.write(png));
    }
    if (process.env.DUMP) {
      const { columns } = await scene.fluid.cells.read();
      const lines = ['x z top water'];
      for (let z = -2397; z <= -2386; z++) {
        for (let x = 3940; x <= 3957; x++) {
          const [bx, by, bz] = canyon.at(x, 0, z).map(Math.floor) as [number, number, number];
          const cell = columns[(((bz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((bx % VOLUME) + VOLUME) % VOLUME)]!;
          if (cell.owner.x !== bx || cell.owner.y !== bz) continue;
          lines.push([x, z, (blocks.ground(bx, bz) + cell.water - by).toFixed(2), cell.water.toFixed(2)].join(' '));
        }
      }
      writeFileSync(`${dir}columns.txt`, lines.join('\n'));
    }
  } finally {
    shot.destroy();
  }
}, 900_000);
