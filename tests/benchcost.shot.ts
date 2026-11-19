import { appendFileSync } from 'node:fs';
import { it } from 'vitest';
import { place, stage } from './shoot.ts';

/**
 * Frame cost at 2560×1440 at the recipe bench, held: the three trees from the bench's start at
 * 16:00, and the oaks from 20 cells at noon. BENCH=trees grows them, WITHOUT leaves out parts
 * as the scene's `without` names them, comma-separated, VIEWS picks views; LABEL names the line.
 */
const VIEWS = [
  { name: 'bench-eye', hour: 16, at: [3712, -2736] as [number, number], lift: 0, yaw: Math.atan2(3712 - 3712, -2736 + 2785), pitch: 0.12 },
  { name: 'oak-20', hour: 12, at: [3704, -2796] as [number, number], lift: 0, yaw: Math.atan2(3704 - 3690, -2796 + 2814), pitch: 0.25 },
];
it('costs a frame at the bench', async () => {
  const shot = await stage(2560, 1440, { bench: process.env.BENCH, without: process.env.WITHOUT?.split(',') } as Parameters<typeof stage>[2]);
  const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
  for (const view of VIEWS) {
    if (process.env.VIEWS && !process.env.VIEWS.split(',').includes(view.name)) continue;
    await place(shot, { ...view, wait: 3 });
    // The sun held where it stands, so the shadows' layers stay drawn
    if (!shot.loam.frozen.hour) shot.loam.freezeHour();
    await shot.run(120);
    const [cpu, gpu]: number[][] = [[], []];
    for (let n = 0; n < 360; n++) {
      const [c, g] = await shot.timed();
      cpu.push(c);
      gpu.push(g);
    }
    const sorted = [...gpu].sort((a, b) => a - b);
    const eye = shot.loam.player.eye.map((v) => v.toFixed(2)).join(' ');
    appendFileSync('shots/benchcost.txt', `${process.env.LABEL} ${view.name}: record ${median(cpu).toFixed(2)} ms, gpu ${median(gpu).toFixed(2)} ms (p10 ${sorted[36]!.toFixed(2)}, p90 ${sorted[324]!.toFixed(2)}, eye ${eye})\n`);
  }
  shot.destroy();
}, 1_800_000);
