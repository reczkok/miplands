import type { GpuDebug } from '@typegpu/kit/debug';
import { SEA } from '../src/cells.ts';
import { TIMED } from '../src/measure.ts';
import { facing } from '../src/player.ts';
import { SPAWN, type Loam } from '../src/scene.ts';
import { hover, type View } from '../src/views.ts';

/**
 * The bench in the page, on `?profile`: each view's frame at the size the game draws, per pass and
 * with the CPU's frame callbacks, `rounds` times. Run from the console as
 * `(await import('/tests/perf.page.ts')).bench(window.loam.scene, window.loamDebug)`; it sets the
 * result on `window.benched` as lines. `fast` flies F at about 440 cells a second while measured,
 * `fast-still` holds the same view. A build that sums its frame's CPU by part on `window.loamCpu`
 * gets that split as a line too.
 */
const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));
const [AHEAD_X, , AHEAD_Z] = facing(SPAWN.yaw, 0);

export const VIEWS: (View & { fly?: boolean })[] = [
  ...TIMED,
  { name: 'lake', hour: 16, at: [SPAWN.position[0] + AHEAD_X * 60, SPAWN.position[2] + AHEAD_Z * 60], height: SEA + 12, yaw: SPAWN.yaw, pitch: -0.1 },
  { name: 'fast', hour: 17.3, at: [3670, -2894], lift: 30, yaw: 0.85, pitch: -0.15, fly: true },
  { name: 'fast-still', hour: 17.3, at: [3670, -2894], lift: 30, yaw: 0.85, pitch: -0.15 },
];

async function place(loam: Loam, view: View) {
  const { player, blocks } = loam;
  const [x, z] = (view.at ?? [SPAWN.position[0], SPAWN.position[2]]).map(Math.floor) as [number, number];
  if (!player.flying) player.toggleFlying();
  loam.day.hour = view.hour;
  player.position.splice(0, 3, x + 0.5, 100, z + 0.5);
  player.face(view.yaw ?? SPAWN.yaw, view.pitch ?? SPAWN.pitch);
  for (let n = 0; n < 150 && !(blocks.ready && blocks.ground(x, z) > 0); n++) await wait(100);
  await wait(100);
  const ground = blocks.ground(x, z);
  hover(player, ground, view.height === undefined ? (view.lift ?? 0) : Math.max(2, view.height - ground));
  await wait(1500);
  loam.day.hour = view.hour;
  loam.settle();
  await wait(400);
}

export async function bench(loam: Loam, debug: GpuDebug, options: { names?: readonly string[]; rounds?: number; seconds?: number } = {}) {
  const { names, rounds = 2, seconds = 2 } = options;
  const lines: string[] = [];
  const out = window as unknown as { benched: string[] };
  out.benched = lines;
  if (loam.toggleUpscale() === 1) loam.toggleUpscale();
  for (let round = 0; round < rounds; round++) {
    for (const view of VIEWS.filter(({ name }) => !names || names.includes(name))) {
      await place(loam, view);
      if (view.fly) {
        loam.player.keys.add('KeyW');
        loam.player.keys.add('AltLeft');
        // Three notches up from 45 with the fast key held: about 440 cells a second
        for (let n = 0; n < 3; n++) {
          loam.player.scroll(-120);
          await wait(100);
        }
        await wait(1500);
      }
      const cpus = window as unknown as { loamCpu?: Record<string, number> };
      cpus.loamCpu = {};
      const measured = await debug.measure({ seconds, dt: 1 / 60, detail: 'pass' }).catch(() => undefined);
      const speed = loam.player.speed;
      loam.player.keys.clear();
      if (view.fly) for (let n = 0; n < 3; n++) {
        loam.player.scroll(120);
        await wait(100);
      }
      if (!measured?.gpu) {
        lines.push(`${view.name} r${round}: untimed`);
        continue;
      }
      const { gpu, cpu, wall } = measured;
      lines.push(`${view.name} r${round}: gpu ${gpu.median.toFixed(2)} (p10 ${gpu.low.toFixed(2)}, p90 ${gpu.high.toFixed(2)}, max ${gpu.max.toFixed(2)}) cpu ${cpu.toFixed(2)} wall ${wall.toFixed(2)}${view.fly ? ` speed ${speed.toFixed(0)}` : ''}`);
      const split = cpus.loamCpu ?? {};
      const frames = split.frames || 1;
      if (split.frames) lines.push(`  cpu ${Object.entries(split).filter(([name, ms]) => name !== 'frames' && ms / frames >= 0.01).map(([name, ms]) => `${name} ${(ms / frames).toFixed(2)}`).join('; ')}`);
      lines.push(`  ${measured.parts.map(({ name, ms, calls }) => `${name} ${ms.toFixed(2)}${calls > 1 ? `x${calls}` : ''}`).join('; ')}`);
    }
  }
  return lines;
}
