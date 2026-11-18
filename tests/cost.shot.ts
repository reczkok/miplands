import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { place, stage } from './shoot.ts';
import { SPAWN } from '../src/scene.ts';

/**
 * Frame cost at 2560×1440 from the start, 12 cells up, looking across the lake to the far shore's
 * shallows at 16:00 and at 23:00: medians of the recording and of the GPU's finishing the frame.
 */
it('costs a frame', async () => {
  const notes: string[] = [];
  const yaw = Math.atan2(-(4150 - SPAWN.position[0]), -(-2950 - SPAWN.position[2]));
  for (const hour of [16, 23]) {
    const shot = await stage(2560, 1440);
    await place(shot, { name: 'cost', hour, lift: 12, pitch: -0.06, yaw, wait: 4 });
    const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
    const measure = async (label: string) => {
      await shot.run(120);
      const [cpu, gpu]: number[][] = [[], []];
      for (let n = 0; n < 360; n++) {
        const [c, g] = await shot.timed();
        cpu.push(c);
        gpu.push(g);
      }
      notes.push(`${process.env.LABEL}${label} ${hour}:00 record ${median(cpu).toFixed(2)} ms, gpu ${median(gpu).toFixed(2)} ms`);
    };
    await measure('');
    // The same view with every stilt let go, where the build has them
    const loam = shot.loam as { stilts?: { stilts: { home: number }[] } };
    if (loam.stilts) {
      for (const stilt of loam.stilts.stilts) stilt.home = -1;
      await measure(' hidden');
    }
    shot.destroy();
  }
  writeFileSync(`shots/cost-${process.env.LABEL}.txt`, notes.join('\n') + '\n');
}, 1_800_000);
