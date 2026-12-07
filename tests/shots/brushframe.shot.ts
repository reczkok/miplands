import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { Kind } from '../../src/world/cells.ts';
import { landed } from '../shoot.ts';

/**
 * A brush's cost a frame on dawn.node at 2560×1440, flying 40 over and 40 back from the ground:
 * brushes off, a brush on with the aim drifting and resting, and held strokes sweeping. Each phase
 * gives the main thread's time a frame and the wait for the GPU after it, median and p95. Written
 * to `FRAME_OUT` under the label `LABEL`, so one run times two trees alike.
 */
it('times brush frames', async () => {
  const shot = await landed(2560, 1440);
  const { scene } = shot;
  const { player, brushes, blocks } = scene;
  if (!player.flying) player.toggleFlying();
  scene.freezeHour();
  const [x, z] = [Math.floor(player.position[0]!), Math.floor(player.position[2]!)];
  const ground = blocks.holds(x, z) ? blocks.ground(x, z) : (blocks.top(x, z) ?? 0);
  player.position.splice(0, 3, x + 0.5, ground + 40, z + 40.5);
  await shot.run(1);
  const pitch = Math.atan2(ground - 0.5 - player.eye[1]!, 40);
  player.face(0, pitch);
  await shot.run(60);
  // The rc tree sizes by the wheel's travel, this one by steps
  const sized = brushes as unknown as { setRadius?: (radius: number) => void; turn: (delta: number, which: 'radius') => void };
  const size = (radius: number) =>
    sized.setRadius ? sized.setRadius(radius) : (sized.turn(-1e5, 'radius'), sized.turn(Math.log(48 / radius) / 0.002, 'radius'));
  const rows: string[] = [];
  const phase = async (name: string, frames: number, each: (n: number) => void) => {
    const [cpu, gpu]: number[][] = [[], []];
    for (let n = 0; n < frames; n++) {
      each(n);
      const [recorded, waited] = await shot.timed();
      cpu.push(recorded);
      gpu.push(waited);
    }
    const at = (values: number[], share: number) => [...values].sort((a, b) => a - b)[Math.floor(values.length * share)]!.toFixed(2);
    rows.push(
      `${name.padEnd(22)} main ${at(cpu, 0.5)} ms median, ${at(cpu, 0.95)} p95 · GPU wait ${at(gpu, 0.5)} median, ${at(gpu, 0.95)} p95`,
    );
  };
  const drift = (n: number) => player.face(Math.sin(n / 40) * 0.25, pitch);
  await phase('off, still', 90, () => {});
  brushes.toggle();
  for (const [brush, radius] of [
    ['sphere', 16],
    ['raise', 16],
  ] as const) {
    brushes.choose(brush);
    size(radius);
    player.face(0, pitch);
    for (let n = 0; n < 120 && (n < 20 || brushes.laying); n++) await shot.run(1);
    await phase(`${brush} r${radius} idle, still`, 90, () => {});
    await phase(`${brush} r${radius} idle, drifting`, 120, drift);
    // Held, sweeping: carving for the sphere, raising for raise
    brushes.press(brush === 'sphere');
    await phase(`${brush} r${radius} held, sweeping`, 120, (n) => {
      drift(n);
      for (const tick of brushes.ticks(1 / 60, Kind.stone)) brushes.apply(tick);
    });
    brushes.lift();
    for (let n = 0; n < 300 && blocks.working; n++) await shot.run(1);
  }
  writeFileSync(process.env.FRAME_OUT ?? 'brushframe.txt', `${process.env.LABEL ?? ''}\n${rows.join('\n')}\n`, { flag: 'a' });
  shot.destroy();
}, 900_000);
