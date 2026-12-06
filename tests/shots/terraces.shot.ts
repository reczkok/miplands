import { mkdirSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { SPAWN } from '../../src/app/scene.ts';
import { fallsBench, terracesBench } from '../bench.ts';
import { stage } from '../shoot.ts';

/**
 * The terraced slope beside the falls' bench, noon, seeded: stills of each view under
 * `OUT/<LABEL>/`, and with `CLIP=<frames>` that many frames of the first view as `clip-<n>.png`.
 * `ONLY` names the views to shoot, comma-separated. `TIME=<frames>` times each view instead, that
 * many frames back to back in three rounds, and writes the medians to `OUT/<LABEL>/timing.txt`.
 */
const OUT = process.env.OUT ?? new URL('../../shots/terraces/', import.meta.url).pathname;
const LABEL = process.env.LABEL ?? 'base';
const CLIP = Number(process.env.CLIP ?? 0);
const TIME = Number(process.env.TIME ?? 0);
const ONLY = process.env.ONLY?.split(',');
const [WIDTH, HEIGHT] = [Number(process.env.WIDTH ?? 1280), Number(process.env.HEIGHT ?? 720)];

/** Eye offsets from the terraces' stand, or the falls bench's for `bench: true`, with yaw and pitch. */
const VIEWS = [
  { name: 'slope', dx: 0, up: 10, dz: -6, yaw: 0, pitch: -0.3 },
  { name: 'low', dx: -4, up: 5, dz: 4, yaw: 0.1, pitch: -0.15 },
  { name: 'steps', dx: 6, up: 9, dz: 10, yaw: -0.2, pitch: -0.55 },
  { name: 'side', dx: -14, up: 10, dz: 12, yaw: -0.9, pitch: -0.35 },
  { name: 'foot', dx: 0, up: 9, dz: 22, yaw: 0, pitch: -0.15 },
  { name: 'bench', dx: 0, up: 2, dz: 0, yaw: 0, pitch: 0.12, bench: true },
  { name: 'trickle', dx: 1.5, up: 4, dz: 8, yaw: -0.35, pitch: -0.75, bench: true },
  { name: 'stairs', dx: -2, up: 5, dz: 7, yaw: 0, pitch: -0.7, bench: true },
  { name: 'strong', dx: -9.5, up: 2.5, dz: 10.5, yaw: 0, pitch: 0.15, bench: true },
];

it('shoots the terraced slope', async () => {
  const dir = `${OUT}/${LABEL}/`;
  mkdirSync(dir, { recursive: true });
  const shot = await stage(WIDTH, HEIGHT, { upscale: 1, smooth: false, seeded: true });
  const { scene } = shot;
  const { player, blocks } = scene;
  scene.day.hour = 12;
  const [sx, , sz] = SPAWN.position;
  player.toggleFlying();
  player.position.splice(0, 3, sx, 120, sz);
  for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
  const bench = fallsBench(blocks, scene.fluid, Math.floor(sx) - 16, Math.floor(sz) - 40);
  const terraces = terracesBench(blocks, scene.fluid, Math.floor(sx) + 24, Math.floor(sz) - 44);
  for (let n = 0; n < Number(process.env.SETTLE ?? 80); n++) await shot.run(30);
  const save = async (name: string) => {
    const png = new PNG({ width: WIDTH, height: HEIGHT });
    png.data.set(await shot.pixels());
    writeFileSync(`${dir}${name}.png`, PNG.sync.write(png));
  };
  const timings: string[] = [];
  const stand = (view: (typeof VIEWS)[number]) => {
    const from = view.bench ? bench : terraces;
    player.velocity.fill(0);
    player.face(from.yaw + view.yaw, view.pitch);
    player.position.splice(0, 3, from.stand[0] + view.dx, from.stand[1] + view.up, from.stand[2] + view.dz);
  };
  try {
    for (const view of VIEWS) {
      if (ONLY && !ONLY.includes(view.name)) continue;
      for (let n = 0; n < 30; n++) {
        stand(view);
        await shot.run(1);
      }
      if (TIME > 0) {
        const rounds: number[] = [];
        for (let round = 0; round < 3; round++) {
          stand(view);
          rounds.push(await shot.busy(TIME));
        }
        timings.push(`${LABEL} ${view.name}: ${rounds.map((ms) => ms.toFixed(2)).join(' ')} ms a frame, ${WIDTH}×${HEIGHT}`);
        continue;
      }
      await save(view.name);
      if (CLIP > 0 && view === VIEWS.find((v) => !ONLY || ONLY.includes(v.name))) {
        for (let n = 0; n < CLIP; n++) {
          stand(view);
          await shot.run(1);
          await save(`clip-${String(n).padStart(4, '0')}`);
        }
      }
    }
    if (TIME > 0) writeFileSync(`${dir}timing.txt`, timings.join('\n'));
  } finally {
    shot.destroy();
  }
}, 900_000);
