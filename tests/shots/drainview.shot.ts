import { execFileSync } from 'node:child_process';
import { mkdirSync, rmSync } from 'node:fs';
import { it } from 'vitest';
import type { Tick } from '../../src/tools/brushes.ts';
import { Kind, SEA } from '../../src/world/cells.ts';
import { outputPath, stage } from '../shoot.ts';

/**
 * A lake drained by a carve at its shore, in pictures: from over the hole looking across the lake,
 * a frame every half second for AFTER seconds, made into a video, and from FAR cells off before
 * and after, where the far land draws the lake. LAKE is a column of the lake, AT the carve's
 * centre and RADIUS its radius. Into `shots/generated/drainview/<LABEL>/`.
 */
const LABEL = process.env.LABEL ?? 'small';
const LAKE = (process.env.LAKE ?? '4566,-4236').split(',').map(Number) as [number, number];
const AT = (process.env.AT ?? '4677,39,-4236').split(',').map(Number) as [number, number, number];
const RADIUS = Number(process.env.RADIUS ?? 24);
const AFTER = Number(process.env.AFTER ?? 60);
const FAR = Number(process.env.FAR ?? 520);
/** Whether to wait after the video for the lake to settle, every tile asleep, and show it then. */
const SETTLED = process.env.SETTLED === '1';
const [WIDTH, HEIGHT] = [960, 540];

it('shows a lake draining', async () => {
  const dir = `drainview/${LABEL}`;
  rmSync(outputPath(dir), { recursive: true, force: true });
  mkdirSync(outputPath(`${dir}/frames`), { recursive: true });
  const shot = await stage(WIDTH, HEIGHT, { seeded: false });
  const { scene } = shot;
  const { player, blocks, fluid } = scene;
  if (!player.flying) player.toggleFlying();
  scene.day.hour = 11;
  scene.freezeHour();
  const [hx, hy, hz] = AT;
  const away = Math.hypot(LAKE[0] - hx, LAKE[1] - hz);
  const [ux, uz] = [(hx - LAKE[0]) / away, (hz - LAKE[1]) / away];
  const near = [hx + ux * 40, SEA + 100, hz + uz * 40];
  const far = [LAKE[0] + (ux - uz) * FAR * 0.7, SEA + FAR * 0.35, LAKE[1] + (uz + ux) * FAR * 0.7];
  const at = (eye: number[], target: number[]) => {
    const [dx, dy, dz] = [target[0]! - eye[0]!, target[1]! - eye[1]!, target[2]! - eye[2]!];
    player.velocity.fill(0);
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
    player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]!), eye[2]!);
  };
  const lake = [LAKE[0], SEA, LAKE[1]];
  const settle = async (eye: number[], frames: number) => {
    for (let n = 0; n < frames; n++) {
      at(eye, lake);
      await shot.run(1);
    }
  };
  await settle(far, 240);
  for (let n = 0; n < 600 && (!blocks.ready || fluid.pooled.awake > 0); n++) await settle(far, 1);
  await settle(far, 60);
  await shot.shoot(`${dir}/far-before`);
  await settle(near, 240);
  for (
    let n = 0;
    n < 600 && !(blocks.ready && blocks.holds(hx - RADIUS - 4, hz - RADIUS - 4) && blocks.holds(hx + RADIUS + 4, hz + RADIUS + 4));
    n++
  )
    await settle(near, 1);
  for (let n = 0; n < 600 && fluid.pooled.awake > 0; n++) await settle(near, 1);
  await settle(near, 60);
  await shot.shoot(`${dir}/near-before`);
  const tick: Tick = {
    brush: 'sphere',
    target: { x: hx, y: hy, z: hz, nx: 0, ny: 1, nz: 0 },
    radius: RADIUS,
    strength: 0.5,
    inverse: true,
    kind: Kind.soil,
  };
  scene.brushes.apply(tick);
  scene.brushes.lift();
  for (let frame = 0; frame <= AFTER * 2; frame++) {
    if (frame > 0 && frame % 2 === 0) process.stdout.write(`${frame / 2}s awake ${fluid.pooled.awake}\n`);
    await shot.shoot(`${dir}/frames/${String(frame).padStart(4, '0')}`);
    if ([0, 10, 30, 60, 120].includes(frame / 2)) await shot.shoot(`${dir}/near-${frame / 2}s`);
    await settle(near, 30);
  }
  if (SETTLED) {
    for (let n = 0; n < 600 && fluid.pooled.awake > 0; n++) await settle(near, 30);
    await shot.shoot(`${dir}/near-settled`);
  }
  await settle(far, 300);
  await shot.shoot(`${dir}/far-after`);
  shot.destroy();
  if (AFTER === 0) return;
  const frames = outputPath(`${dir}/frames`);
  execFileSync('ffmpeg', [
    '-y',
    '-loglevel',
    'error',
    '-framerate',
    '12',
    '-i',
    `${frames}/%04d.png`,
    '-c:v',
    'libx264',
    '-pix_fmt',
    'yuv420p',
    '-crf',
    '22',
    outputPath(`${dir}/drain.mp4`),
  ]);
}, 1_800_000);
