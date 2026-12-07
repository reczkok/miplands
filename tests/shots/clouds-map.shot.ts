import { it } from 'vitest';
import { SPAWN } from '../../src/app/scene.ts';
import { HOURS } from '../../src/render/sky.ts';
import { place, savePng, stage } from '../shoot.ts';

/**
 * The cloud field from straight above, a pixel a column of the window round the start: grey by how
 * high a column's top stands, tinted by the layer its cloud rests on, black for clear sky. Saves
 * shots/generated/clouds-field/map`<TAG>`.png.
 */
const TAG = process.env.TAG ? `-${process.env.TAG}` : '';

it('maps the cloud field', async () => {
  const shot = await stage(256, 144, { aim: false, clouds: true });
  try {
    await place(shot, { name: 'map', hour: HOURS[2], at: [SPAWN.position[0], SPAWN.position[2]], height: 700 });
    const masks = await shot.scene.banks!.columns.read();
    const size = Math.sqrt(masks.length);
    const out = new Uint8Array(size * size * 4);
    let filled = 0;
    for (let at = 0; at < masks.length; at++) {
      const mask = masks[at]!;
      if (mask === 0) {
        out.set([0, 0, 0, 255], at * 4);
        continue;
      }
      filled++;
      const floor = 31 - Math.clz32(mask & -mask);
      const top = 32 - Math.clz32(mask);
      const grey = 60 + (top - floor) * 16;
      out.set([Math.min(255, grey + (floor - 2) * 30), grey, Math.min(255, grey - (floor - 2) * 30), 255], at * 4);
    }
    savePng(`clouds-field/map${TAG}`, size, size, out);
    process.stderr.write(
      `\n${((filled / masks.length) * 100).toFixed(1)}% of columns hold cloud, ${shot.scene.banks!.count} cubes face the air\n`,
    );
  } finally {
    shot.destroy();
  }
}, 600_000);
