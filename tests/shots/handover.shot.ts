import { mkdirSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { d } from 'typegpu';
import { it } from 'vitest';
import { VOLUME } from '../../src/world/cells.ts';
import { edgeOf } from '../../src/water/edges.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { handOverBench } from '../bench.ts';
import { stage } from '../shoot.ts';

/**
 * The hand-over bench filling, noon, seeded: from when the basin's top comes within `FROM` cells
 * of the shelf's ground until it stands `PAST` over it, a still every `EVERY` frames under
 * `OUT/<LABEL>/`, and `edges.txt`: each still's shelf and basin tops, the side between them and the falls listed.
 */
const OUT = process.env.OUT ?? new URL('../../shots/handover/', import.meta.url).pathname;
const LABEL = process.env.LABEL ?? 'base';
const [WIDTH, HEIGHT] = [Number(process.env.WIDTH ?? 960), Number(process.env.HEIGHT ?? 540)];
const [FROM, PAST, EVERY] = [Number(process.env.FROM ?? 0.6), Number(process.env.PAST ?? 0.3), Number(process.env.EVERY ?? 3)];

it('shoots the hand-over as a basin fills past a step', async () => {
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
  const bench = handOverBench(blocks, scene.fluid, Math.floor(sx) - 7, Math.floor(sz) - 30);
  const stand = () => {
    player.velocity.fill(0);
    player.face(0, -0.35);
    player.position.splice(0, 3, bench.upper[0] + 0.5, bench.floor + 6, bench.lower[1] + 9);
  };
  const tops = async () => {
    const { columns } = await scene.fluid.cells.read();
    return [bench.upper, bench.lower].map(([x, z]) => {
      const cell = columns[(((z % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((x % VOLUME) + VOLUME) % VOLUME)]!;
      return [blocks.ground(x, z), blocks.ground(x, z) + cell.water] as const;
    });
  };
  const lines = ['frame shelf basin under kind foot joined falls'];
  try {
    let frame = 0;
    for (; frame < 60 * 240; frame += 30) {
      stand();
      await shot.run(30);
      const [upper, lower] = await tops();
      if (lower![1] >= upper![0] - FROM) break;
    }
    for (let k = 0; ; k++) {
      stand();
      await shot.run(EVERY);
      frame += EVERY;
      const [upper, lower] = await tops();
      const edge = edgeOf(d.vec2f(...upper!), d.vec2f(...lower!));
      lines.push(
        [
          frame,
          upper![1].toFixed(3),
          lower![1].toFixed(3),
          (upper![0] - lower![1]).toFixed(3),
          edge.kind,
          edge.foot.toFixed(3),
          edge.joined.toFixed(3),
          scene.stats().falls.listed,
        ].join(' '),
      );
      const png = new PNG({ width: WIDTH, height: HEIGHT });
      png.data.set(await shot.pixels());
      writeFileSync(`${dir}${String(k).padStart(3, '0')}.png`, PNG.sync.write(png));
      if (lower![1] >= upper![0] + PAST || k >= 150) break;
    }
  } finally {
    writeFileSync(`${dir}edges.txt`, lines.join('\n'));
    shot.destroy();
  }
}, 900_000);
