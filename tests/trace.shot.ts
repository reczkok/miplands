import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { stage } from './shoot.ts';

/**
 * The horizon's cost on dawn.node at 2560×1440, over the woods at golden hour: the median GPU
 * finish of a frame at the day's pace, where a level traces every fourth frame, and of a frame
 * whose sun jumps, where every level traces. `OUT` names the file, `LABEL` the line; `AT=x,z`,
 * `LIFT` and `PITCH` move the eye, as high over the woods as the fast flight to see their far crowns.
 */
const [WIDTH, HEIGHT] = [2560, 1440];
const FRAMES = 120;

it('times the horizon trace', async () => {
  const shot = await stage(WIDTH, HEIGHT, { smooth: true });
  const { loam } = shot;
  const { player } = loam;
  const [x, z] = (process.env.AT?.split(',').map(Number) ?? [3670, -2894]) as [number, number];
  player.toggleFlying();
  player.face(0.85, Number(process.env.PITCH ?? -0.2));
  player.position.splice(0, 3, x, 200, z);
  for (let n = 0; n < 200 && !(loam.blocks.ready && loam.blocks.ground(x, z) > 0); n++) await shot.run(1);
  player.position[1] = (loam.terrain.heightAt(x, z) ?? 0) + Number(process.env.LIFT ?? 16);
  loam.day.hour = 17.3;
  await shot.run(120, 1 / 60);
  const median = (values: number[]) => [...values].sort((a, b) => a - b)[values.length >> 1]!;
  const timed = async (step: (n: number) => void) => {
    const gpu: number[] = [];
    for (let n = 0; n < FRAMES; n++) {
      step(n);
      gpu.push((await shot.timed())[1]);
    }
    return median(gpu);
  };
  const pace = await timed(() => {});
  // A jump of the hour each frame traces every level again
  const jumps = await timed((n) => (loam.day.hour = 17.3 + (n % 2) * 0.05));
  shot.destroy();
  writeFileSync(process.env.OUT ?? 'shots/trace.txt', `${process.env.LABEL ?? ''}: pace ${pace.toFixed(2)} ms, every level traced ${jumps.toFixed(2)} ms\n`, { flag: 'a' });
});
