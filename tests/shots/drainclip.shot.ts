import { execFileSync } from 'node:child_process';
import { mkdirSync, rmSync } from 'node:fs';
import { it } from 'vitest';
import type { Tick } from '../../src/tools/brushes.ts';
import { Kind } from '../../src/world/cells.ts';
import { lakeNear } from '../lake.ts';
import { outputPath, stage } from '../shoot.ts';

/**
 * A lake drained by a carve, filmed from a still eye: EYE looking at LOOK, a frame every EVERY sim
 * seconds for SECONDS, made into a video at FPS, and full-size stills at the sim seconds in STILLS.
 * AT is the carve's centre and RADIUS its radius. LIFT, if set, puts the eye that high over the
 * land under it. SCOUT, `x,z;x,z…`, instead shoots a still from LIFT over each place, looking at
 * LOOK, and stops. PAN, `degrees,seconds`, then turns the eye that far about it at an even pace,
 * filmed at the same pace, and shoots `moving` halfway and `settled` a second after it stops.
 * RESERVOIR=1 gives the lake joined to the column LAKE, `x,z`, a reservoir over its tiles in a
 * square SPAN across before the carve.
 * Into `shots/generated/drainclip/<LABEL>/`.
 */
const LABEL = process.env.LABEL ?? 'medium';
const list = (value: string) => value.split(',').filter(Boolean).map(Number);
const AT = list(process.env.AT ?? '5831,39,-2593') as [number, number, number];
const RADIUS = Number(process.env.RADIUS ?? 40);
const EYE = list(process.env.EYE ?? '5800,42,-2560');
const LOOK = list(process.env.LOOK ?? '5700,39.5,-2593');
const SECONDS = Number(process.env.SECONDS ?? 30);
const EVERY = Number(process.env.EVERY ?? 1 / 30);
const FPS = Number(process.env.FPS ?? 30);
const STILLS = list(process.env.STILLS ?? '');
const [WIDTH, HEIGHT] = list(process.env.SIZE ?? '1280,720') as [number, number];
const LIFT = process.env.LIFT === undefined ? undefined : Number(process.env.LIFT);
const SCOUT = (process.env.SCOUT ?? '').split(';').filter(Boolean).map(list);
const TINT = process.env.TINT === '1';
const [PAN, PANNING] = list(process.env.PAN ?? '0,4');
const RESERVOIR = process.env.RESERVOIR === '1';
/** POUR, `rate,seconds,reach`, pours water at AT for that long in place of the carve. */
const POUR = list(process.env.POUR ?? '');
const LAKE = list(process.env.LAKE ?? '5670,-2593') as [number, number];
const SPAN = Number(process.env.SPAN ?? 1024);

it('films a lake draining', async () => {
  const dir = `drainclip/${LABEL}`;
  rmSync(outputPath(dir), { recursive: true, force: true });
  mkdirSync(outputPath(`${dir}/frames`), { recursive: true });
  const shot = await stage(WIDTH, HEIGHT, { seeded: false, smooth: process.env.SMOOTH !== '0' });
  const { scene } = shot;
  const { player, blocks, fluid, terrain } = scene;
  if (!player.flying) player.toggleFlying();
  scene.day.hour = 11;
  scene.freezeHour();
  if (TINT) scene.toggleLevels();
  const hold = () => {
    const [dx, dy, dz] = [LOOK[0]! - EYE[0]!, LOOK[1]! - EYE[1]!, LOOK[2]! - EYE[2]!];
    player.velocity.fill(0);
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
    player.position.splice(0, 3, EYE[0]!, EYE[1]! - (player.eye[1] - player.position[1]!), EYE[2]!);
  };
  const run = async (frames: number) => {
    for (let n = 0; n < frames; n++) {
      hold();
      await shot.run(1);
    }
  };
  const [hx, , hz] = AT;
  const lift = () => {
    if (LIFT !== undefined) EYE[1] = Math.max(terrain.landAt(EYE[0]!, EYE[2]!) ?? 0, 40) + LIFT;
  };
  for (const [n, [x, z]] of SCOUT.entries()) {
    EYE.splice(0, 3, x!, 60, z!);
    await run(120);
    lift();
    await run(120);
    await shot.shoot(`${dir}/scout-${n}`);
  }
  if (SCOUT.length) {
    shot.destroy();
    return;
  }
  await run(240);
  lift();
  for (
    let n = 0;
    n < 600 && !(blocks.ready && blocks.holds(hx - RADIUS - 4, hz - RADIUS - 4) && blocks.holds(hx + RADIUS + 4, hz + RADIUS + 4));
    n++
  )
    await run(1);
  for (let n = 0; n < 600 && fluid.pooled.awake > 0; n++) await run(1);
  if (RESERVOIR) fluid.startLake((await lakeNear(LAKE, SPAN)).members);
  await run(120);
  await shot.shoot(`${dir}/before`);
  const tick: Tick = {
    brush: 'sphere',
    target: { x: AT[0], y: AT[1], z: AT[2], nx: 0, ny: 1, nz: 0 },
    radius: RADIUS,
    strength: 0.5,
    inverse: true,
    kind: Kind.soil,
  };
  if (POUR.length) fluid.pour(AT[0] + 0.5, AT[2] + 0.5, { water: POUR[0]!, seconds: POUR[1]!, reach: POUR[2]! });
  else {
    scene.brushes.apply(tick);
    scene.brushes.lift();
  }
  const step = Math.max(Math.round(EVERY * 60), 1);
  const stills = new Set(STILLS.map((s) => Math.round((s * 60) / step)));
  const count = Math.round((SECONDS * 60) / step);
  let filmed = 0;
  const film = () => shot.shoot(`${dir}/frames/${String(filmed++).padStart(5, '0')}`);
  for (let frame = 0; frame <= count; frame++) {
    await film();
    if (stills.has(frame)) await shot.shoot(`${dir}/at-${Math.round((frame * step) / 60)}s`);
    if (frame % Math.max(Math.round(60 / step) * 10, 1) === 0)
      process.stdout.write(`${((frame * step) / 60).toFixed(0)}s awake ${fluid.pooled.awake} settled ${fluid.pooled.settled}\n`);
    await run(step);
  }
  if (PAN) {
    const [dx, dz] = [LOOK[0]! - EYE[0]!, LOOK[2]! - EYE[2]!];
    const count = Math.round(PANNING! * 60);
    for (let n = 1; n <= count; n++) {
      const turn = (((PAN * n) / count) * Math.PI) / 180;
      LOOK.splice(0, 1, EYE[0]! + dx * Math.cos(turn) - dz * Math.sin(turn));
      LOOK.splice(2, 1, EYE[2]! + dx * Math.sin(turn) + dz * Math.cos(turn));
      await run(1);
      if (n % step === 0) await film();
      if (n === Math.round(count / 2)) await shot.shoot(`${dir}/moving`);
    }
    await run(60);
    await shot.shoot(`${dir}/settled`);
  }
  shot.destroy();
  const frames = outputPath(`${dir}/frames`);
  execFileSync('ffmpeg', [
    '-y',
    '-loglevel',
    'error',
    '-framerate',
    String(FPS),
    '-i',
    `${frames}/%05d.png`,
    '-c:v',
    'libx264',
    '-pix_fmt',
    'yuv420p',
    '-crf',
    '20',
    outputPath(`${dir}/${LABEL}.mp4`),
  ]);
  rmSync(frames, { recursive: true, force: true });
}, 3_600_000);
