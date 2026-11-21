import { appendFileSync } from 'node:fs';
import { it } from 'vitest';
import { QUALITY } from '../src/scene.ts';
import { towards } from '../src/sky.ts';
import { place, stage, withoutOf } from './shoot.ts';

/**
 * Frame cost at 2560×1440 at the recipe bench, held: the three trees from the bench's start at
 * 16:00, and the oaks from 20 cells at noon; and flying F at about 440 cells a second, as the
 * page's `fast` does, and held there; and the world's jungle and palm shore, and a wood of giants from inside, held. BENCH=trees grows the bench,
 * WITHOUT=twigs,leaves omits those details, QUALITY=low, medium
 * or max draws a preset at its own size, VIEWS picks views;
 * LABEL names the line.
 */
const VIEWS = [
  { name: 'bench-eye', hour: 16, at: [3712, -2736] as [number, number], lift: 0, yaw: Math.atan2(3712 - 3712, -2736 + 2785), pitch: 0.12 },
  { name: 'oak-20', hour: 12, at: [3704, -2796] as [number, number], lift: 0, yaw: Math.atan2(3704 - 3690, -2796 + 2814), pitch: 0.25 },
  // Both from 74 cells up, whatever trees stand under the start
  { name: 'fast', hour: 17.3, at: [3670, -2894] as [number, number], height: 74, yaw: 0.85, pitch: -0.15, fly: true },
  { name: 'fast-still', hour: 17.3, at: [3670, -2894] as [number, number], height: 74, yaw: 0.85, pitch: -0.15 },
  // The world's stands: a grown giant across a lake, and a shore of palms
  { name: 'jungle-still', hour: 12, at: [2900, 3228] as [number, number], height: 58, yaw: Math.atan2(2900 - 2935, 3228 - 3188), pitch: 0.12 },
  { name: 'jungle-46', hour: 12, at: [2905, 3223] as [number, number], lift: 14, yaw: Math.atan2(2905 - 2935, 3223 - 3188), pitch: 0.05 },
  { name: 'shore-still', hour: 12, at: [3440, 2640] as [number, number], height: 50, yaw: Math.atan2(3440 - 3420, 2640 - 2580), pitch: 0.05 },
  // A wood's edge where oaks stand among firs, at eye height
  { name: 'edge-still', hour: 12, at: [3585, -2670] as [number, number], lift: 0, yaw: Math.atan2(3585 - 3526, -2670 + 2674), pitch: 0.05 },
  // Inside a wood of giants at eye height, towards the afternoon sun through its air
  { name: 'wood-still', hour: 15.5, at: [3643, -2894] as [number, number], lift: 0, yaw: Math.atan2(-towards(15.5).x, -towards(15.5).z), pitch: 0.08 },
];
/** The height a flight holds, over the tallest crowns on its way. */
const FLIGHT = 330;

it('costs a frame at the bench', async () => {
  const quality = QUALITY[process.env.QUALITY as keyof typeof QUALITY];
  const shot = await stage(2560, 1440, { ...quality, treeBench: process.env.BENCH === 'trees', without: withoutOf(process.env.WITHOUT) ?? quality?.without });
  const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
  for (const view of VIEWS) {
    if (process.env.VIEWS && !process.env.VIEWS.split(',').includes(view.name)) continue;
    await place(shot, { ...view, wait: 3 });
    // The sun held where it stands, so the shadows' layers stay drawn
    if (!shot.loam.frozen.hour) shot.loam.freezeHour();
    const { player } = shot.loam;
    if ('fly' in view) {
      // Three notches up from 45 with the fast key held: about 440 cells a second
      player.keys.add('KeyW');
      player.keys.add('AltLeft');
      for (let n = 0; n < 3; n++) {
        player.scroll(-120);
        await shot.run(6);
      }
    }
    await shot.run(120);
    const [cpu, gpu]: number[][] = [[], []];
    for (let n = 0; n < 360; n++) {
      // A flight held at one height, so the trees under it never lift the eye
      if ('fly' in view) player.position[1] = FLIGHT;
      const [c, g] = await shot.timed();
      cpu.push(c);
      gpu.push(g);
    }
    const sorted = [...gpu].sort((a, b) => a - b);
    const eye = player.eye.map((v) => v.toFixed(2)).join(' ');
    const speed = 'fly' in view ? `, speed ${player.speed.toFixed(0)}` : '';
    appendFileSync('shots/benchcost.txt', `${process.env.LABEL} ${view.name}: record ${median(cpu).toFixed(2)} ms, gpu ${median(gpu).toFixed(2)} ms (p10 ${sorted[36]!.toFixed(2)}, p90 ${sorted[324]!.toFixed(2)}, max ${sorted[359]!.toFixed(2)}, eye ${eye}${speed})\n`);
    if ('fly' in view) {
      player.keys.clear();
      for (let n = 0; n < 3; n++) player.scroll(120);
      await shot.run(6);
    }
  }
  shot.destroy();
}, 1_800_000);
