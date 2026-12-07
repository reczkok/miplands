import { it } from 'vitest';
import type { Tick } from '../../src/tools/brushes.ts';
import { Kind } from '../../src/world/cells.ts';
import { landed } from '../shoot.ts';

const at = (values: number[], share: number) =>
  [...values].sort((a, b) => a - b)[Math.min(values.length - 1, Math.floor(share * values.length))]!;
const summary = (values: number[]) => `median ${at(values, 0.5).toFixed(2)}, p95 ${at(values, 0.95).toFixed(2)} ms`;

/**
 * Frame cost of the water tools at 2560×1440, record to the GPU's finish: brush mode off; on, with
 * an r16 sphere's ghost laid; a held water stroke pouring; eight springs and drains pouring; and
 * off again, all from one eye.
 */
it('times the water tools', async () => {
  let last = 0;
  const shot = await landed(2560, 1440, { frameTiming: (began, _recorded, completed) => (last = completed - began) });
  const { scene } = shot;
  const { player, brushes } = scene;
  scene.freezeHour();
  const eye = [...player.position];
  const [yaw, pitch] = [player.yaw, -0.35];
  const [x, z] = [Math.floor(eye[0]!), Math.floor(eye[2]!) - 14];
  const ground = scene.blocks.ground(x, z);
  const frames = async (count: number, each?: () => void) => {
    const times: number[] = [];
    for (let n = 0; n < count; n++) {
      player.velocity.fill(0);
      player.position.splice(0, 3, ...eye);
      player.face(yaw, pitch);
      each?.();
      await shot.run(1);
      times.push(last);
    }
    return times;
  };
  const rows: string[] = [];
  await frames(60);
  rows.push(`off: ${summary(await frames(180))}`);
  brushes.toggle();
  brushes.choose('sphere');
  brushes.setRadius(5);
  await frames(60);
  rows.push(`ghost: ${summary(await frames(180))}, ${brushes.ghostFaces} faces`);
  brushes.choose('water');
  const tick: Tick = {
    brush: 'water',
    target: { x, y: ground - 1, z, nx: 0, ny: 1, nz: 0 },
    radius: 5,
    strength: 0.5,
    inverse: false,
    kind: Kind.stone,
  };
  let n = 0;
  rows.push(`pouring: ${summary(await frames(180, () => n++ % 3 === 0 && brushes.apply(tick)))}`);
  brushes.lift();
  brushes.toggle();
  for (let k = 0; k < 8; k++)
    scene.put(x - 12 + k * 3, scene.blocks.ground(x - 12 + k * 3, z + 6), z + 6, k % 2 ? Kind.drain : Kind.spring);
  await frames(120);
  rows.push(`wells: ${summary(await frames(180))}, ${JSON.stringify(scene.wells)}`);
  for (let k = 0; k < 8; k++) scene.put(x - 12 + k * 3, scene.blocks.ground(x - 12 + k * 3, z + 6) - 1, z + 6, Kind.air);
  await frames(120);
  rows.push(`off again: ${summary(await frames(180))}`);
  process.stderr.write(`\n${rows.join('\n')}\n`);
  shot.destroy();
}, 600_000);
