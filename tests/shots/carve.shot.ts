import { mkdirSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import type { Tick } from '../../src/tools/brushes.ts';
import { Kind } from '../../src/world/cells.ts';
import { place, stage } from '../shoot.ts';

/**
 * A radius-48 sphere carve, the right button, at the spawn lake's waterline, seen from above in
 * daylight: stills at 0, 1, 2, 4, 8 and 15 s after it, under `shots/carve/<LABEL>/`. EYE, as
 * `dx,dy,dz`, moves the eye from the carve's centre and LOOK, the same way, what it looks at; AT,
 * as `x,y,z`, moves the carve.
 */
const LABEL = process.env.LABEL ?? 'base';
const [WIDTH, HEIGHT] = [Number(process.env.WIDTH ?? 1600), Number(process.env.HEIGHT ?? 900)];
const AT = (process.env.AT ?? '3840,39,-2762').split(',').map(Number) as [number, number, number];
const EYE = (process.env.EYE ?? '0,75,62').split(',').map(Number) as [number, number, number];
const LOOK = (process.env.LOOK ?? '0,0,0').split(',').map(Number) as [number, number, number];
const TIMES = (process.env.TIMES ?? '0,1,2,4,8,15').split(',').map(Number);
const RADIUS = Number(process.env.RADIUS ?? 48);
/** Seconds between frames, as 0.0017 for a fast desk's. */
const DT = Number(process.env.DT ?? 1 / 60);
const DIR = new URL(`../../shots/carve/${LABEL}/`, import.meta.url);

it('carves a lake shore', async () => {
  mkdirSync(DIR, { recursive: true });
  const lines: string[] = [];
  const shot = await stage(WIDTH, HEIGHT, { seeded: false });
  const { scene } = shot;
  const { player, blocks } = scene;
  const [x, y, z] = AT;
  await place(shot, { name: 'carve', hour: 12, at: [x, z], height: 120, yaw: 0, pitch: -1 });
  const eye = [x + 0.5 + EYE[0], y + EYE[1], z + 0.5 + EYE[2]];
  // WALK stands the player on the ground at the eye's column, to fall as the carve takes it away
  const walk = process.env.WALK === '1';
  let pinned = true;
  const stand = () => {
    if (walk && !pinned) {
      const [dx, dy, dz] = [player.position[0]! - x - 0.5, player.eye[1] - y, player.position[2]! - z - 0.5];
      player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
      return;
    }
    if (walk) {
      if (player.flying) player.toggleFlying();
      eye[1] = blocks.ground(Math.floor(eye[0]!), Math.floor(eye[2]!)) + (player.eye[1] - player.position[1]!) + 0.05;
    }
    const [dx, dy, dz] = [eye[0]! - x - 0.5 - LOOK[0], eye[1]! - y - LOOK[1], eye[2]! - z - 0.5 - LOOK[2]];
    player.velocity.fill(0);
    player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
    player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]!), eye[2]!);
  };
  for (let n = 0; n < 400 && !(blocks.ready && blocks.holds(x - 60, z - 60) && blocks.holds(x + 60, z + 60)); n++) {
    stand();
    await shot.run(1);
  }
  for (let n = 0; n < 300 && scene.fluid.pooled.awake > 0; n++) {
    stand();
    await shot.run(1);
  }
  const save = async (name: string) => {
    const png = new PNG({ width: WIDTH, height: HEIGHT });
    png.data.set(await shot.pixels());
    writeFileSync(new URL(`${name}.png`, DIR), PNG.sync.write(png));
  };
  if (process.env.OMIT) scene.omitPart(process.env.OMIT);
  stand();
  await shot.run(60);
  await save('before');
  const tick: Tick = {
    brush: 'sphere',
    target: { x, y, z, nx: 0, ny: 1, nz: 0 },
    radius: RADIUS,
    strength: 0.5,
    inverse: true,
    kind: Kind.soil,
  };
  scene.brushes.apply(tick);
  scene.brushes.lift();
  pinned = false;
  let seconds = 0;
  for (const time of TIMES) {
    while (seconds < time - 1e-6) {
      stand();
      await shot.run(1, DT);
      seconds += DT;
    }
    stand();
    await shot.run(1, DT);
    seconds += DT;
    await save(`t${String(time).padStart(2, '0')}`);
    const churns = scene.fluid.churning();
    lines.push(
      `t ${time}: eye ${player.position.map((v) => v.toFixed(1)).join(',')}, ground under ${blocks.ground(Math.floor(player.position[0]!), Math.floor(player.position[2]!))}`,
    );
    lines.push(
      `t ${time}: churning ${churns.length}, top ${churns
        .slice(0, 6)
        .map((c) => `${c.x - x - 0.5},${c.z - z - 0.5}:${c.churn.toFixed(1)}`)
        .join(' ')}`,
    );
    const row: string[] = [];
    for (let dz = -48; dz <= 48; dz += 8) {
      const cells: string[] = [];
      for (let dx = -48; dx <= 48; dx += 8) {
        const w = scene.fluid.depthsAt(x + dx, z + dz)?.water;
        cells.push(w === undefined ? '   ?' : w.toFixed(1).padStart(5));
      }
      row.push(cells.join(''));
    }
    lines.push(...row);
  }
  writeFileSync(new URL('notes.txt', DIR), lines.join('\n'));
  shot.destroy();
}, 900_000);
