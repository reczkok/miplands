import { expect, it } from 'vitest';
import type { Tick } from '../../src/tools/brushes.ts';
import { Kind } from '../../src/world/cells.ts';
import { facing } from '../../src/sim/player.ts';
import { landed } from '../shoot.ts';

const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));
/** The slowest and the 95th percentile of some times, in milliseconds. */
const p95s: number[] = [];
const spread = (times: number[]) => {
  const sorted = [...times].sort((a, b) => a - b);
  const p95 = sorted[Math.floor(sorted.length * 0.95)]!;
  p95s.push(p95);
  return `worst ${sorted.at(-1)!.toFixed(1)} ms, p95 ${p95.toFixed(1)} ms`;
};

/**
 * The CPU cost of a held stroke's tick and of laying its ghost, for each brush at radius 5, 16 and
 * 48: the tick's whole job, the longest single step `blocks.work` takes when given 1 ms, and the
 * longest `show` while a ghost lays. Wall-clock milliseconds on dawn.node's main thread.
 */
it('times brush ticks and ghosts', async () => {
  const shot = await landed(640, 360);
  const { scene } = shot;
  const { player, brushes, blocks } = scene;
  const [x, z] = [Math.floor(player.position[0]) + 60, Math.floor(player.position[2])];
  const ground = blocks.ground(x, z);
  if (!player.flying) player.toggleFlying();
  brushes.toggle();
  const rows: string[] = [];
  for (const radius of [5, 16, 48]) {
    for (const brush of ['sphere', 'raise', 'smooth']) {
      for (const inverse of [false, true]) {
        const tick: Tick = {
          brush,
          target: { x, y: ground - 1, z, nx: 0, ny: 1, nz: 0 },
          radius,
          strength: 0.5,
          inverse,
          kind: Kind.stone,
        };
        let whole = 0;
        const steps: number[] = [];
        for (let n = 0; n < 3; n++) {
          brushes.lift();
          brushes.apply(tick);
          const began = performance.now();
          while (blocks.working) {
            const step = performance.now();
            blocks.work(1);
            steps.push(performance.now() - step);
          }
          whole += (performance.now() - began) / 3;
        }
        brushes.lift();
        rows.push(`tick ${brush}${inverse ? '-' : '+'} r${radius}: job ${whole.toFixed(1)} ms, steps ${spread(steps)}`);
        await shot.run(2);
      }
    }
  }
  // The ghost, laid anew as the aim moves a cell at a time
  player.position.splice(0, 3, x + 0.5, ground + 12, z - 14.5);
  // Once round at the smallest first, so the code is warm
  for (const [round, radius] of [5, 5, 16, 48].entries()) {
    for (const brush of ['sphere', 'raise', 'smooth', 'water', 'fill']) {
      brushes.choose(brush);
      brushes.setRadius(radius);
      const shows: number[] = [];
      const idle: number[] = [];
      for (let n = 0; n < 4; n++) {
        const [dx, dy, dz] = [n + 0.5, ground - 0.5 - player.eye[1]!, z + 0.5 - player.eye[2]!];
        player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
        await wait(brush === 'smooth' ? 800 : 500);
        for (let frame = 0; frame < 200; frame++) {
          const began = performance.now();
          brushes.show(player.eye, facing(player.yaw, player.pitch), 640, 360);
          shows.push(performance.now() - began);
          if (!brushes.laying) break;
        }
        // The same aim again, with nothing left to lay
        for (let frame = 0; frame < 5; frame++) {
          const began = performance.now();
          brushes.show(player.eye, facing(player.yaw, player.pitch), 640, 360);
          idle.push(performance.now() - began);
        }
      }
      if (round === 0) continue;
      rows.push(
        `ghost ${brush} r${radius}: laying ${spread(shows)} over ${shows.length} frames, idle ${spread(idle)}, ${brushes.ghostFaces} faces`,
      );
    }
  }
  console.log(rows.join('\n'));
  // The hitch rule: a brush adds about 2 ms of main-thread work to a frame at most, on a quiet machine
  expect(Math.max(...p95s)).toBeLessThan(3);
  shot.destroy();
}, 600_000);
