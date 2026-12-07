import { appendFileSync } from 'node:fs';
import { it } from 'vitest';
import { QUALITY } from '../../src/app/scene.ts';
import { facing } from '../../src/sim/player.ts';
import type { View } from '../../src/app/views.ts';
import { changeOf, outputPath, place, savePng, stage } from '../shoot.ts';

/**
 * The grass's reach at 2560×1440 on High, to shots/generated/reach/<TAG>/: standing in a meadow,
 * gliding 20 cells over it, and on a slope looking along it, each held, then moving forward
 * `MOVING` frames at its pace, every frame saved, for popping at the blades' edge. TIME=1 instead
 * times each pose held, the frame's queue completion and again without the main pass's detail
 * (grass, pebbles and twigs), median over `SAMPLES` frames, to shots/generated/reach/cost.txt.
 * POP=1 instead steps the eye 0.04 cells across a boundary of two cells, the wind held, where the
 * blades' squares move with it: a blade that trades places there marks the diff it saves.
 */
const POSES: (View & { pace: number })[] = [
  { name: 'meadow', hour: 15, at: [3968, -2612], lift: 0, yaw: 0, pitch: -0.03, pace: 8 },
  { name: 'glide', hour: 15, at: [3968, -2612], lift: 20, yaw: 0, pitch: -0.3, pace: 25 },
  { name: 'slope', hour: 15, at: [3668, -2472], lift: 0, yaw: (3 * Math.PI) / 2, pitch: -0.1, pace: 8 },
];
const MOVING = Number(process.env.MOVING ?? 8);
const ONLY = process.env.POSES?.split(',');
const SAMPLES = 240;
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;

it.runIf(process.env.TIME === '1')('times the grass reach', { timeout: 1_800_000 }, async () => {
  const tag = process.env.TAG ?? 'now';
  const shot = await stage(2560, 1440, { ...QUALITY.high, seeded: false });
  const { scene } = shot;
  const queued = async () => {
    const times: number[] = [];
    for (let n = 0; n < SAMPLES; n++) times.push((await shot.timed())[1]);
    return median(times);
  };
  for (const pose of POSES.filter(({ name }) => !ONLY || ONLY.includes(name))) {
    await place(shot, pose);
    if (!scene.frozen.hour) scene.freezeHour();
    await shot.run(120);
    const whole = await queued();
    scene.omitPart('detail');
    await shot.run(30);
    const without = await queued();
    scene.omitPart();
    appendFileSync(
      outputPath('reach/cost.txt'),
      `${tag} view ${process.env.VIEW ?? 1} ${pose.name}: frame ${whole.toFixed(2)} ms, without detail ${without.toFixed(2)}, detail ${(whole - without).toFixed(2)}\n`,
    );
  }
  shot.destroy();
});

it.runIf(process.env.POP === '1')('pops no blades as the eye crosses a cell', { timeout: 1_800_000 }, async () => {
  const tag = process.env.TAG ?? 'now';
  const [w, h] = [2560, 1440];
  const shot = await stage(w, h, { ...QUALITY.high, seeded: true });
  const { player } = shot.scene;
  for (const pose of POSES.filter(({ name }) => !ONLY || ONLY.includes(name))) {
    await place(shot, pose);
    const [x, y] = [Math.floor(player.position[0] / 2) * 2 + Number(process.env.FROM ?? 1.98), player.position[1]];
    const at = async (dx: number) => {
      player.position.splice(0, 2, x + dx, y);
      player.velocity.fill(0);
      await shot.run(40, 0);
      return shot.pixels();
    };
    const before = await at(0);
    const after = await at(0.04);
    const marks = new Uint8Array(before);
    const { share } = changeOf(before, after, marks);
    savePng(`reach/${tag}/${pose.name}-pop${process.env.FROM ?? ''}`, w, h, marks);
    appendFileSync(
      outputPath('reach/pop.txt'),
      `${tag} from ${process.env.FROM ?? 1.98} ${pose.name}: ${(share * 100).toFixed(3)}% of pixels change\n`,
    );
  }
  shot.destroy();
});

it.skipIf(process.env.TIME === '1' || process.env.POP === '1')('shoots the grass reach', { timeout: 1_800_000 }, async () => {
  const tag = process.env.TAG ?? 'now';
  const [w, h] = [2560, 1440];
  const shot = await stage(w, h, { ...QUALITY.high, seeded: true });
  const { player } = shot.scene;
  for (const pose of POSES.filter(({ name }) => !ONLY || ONLY.includes(name))) {
    await place(shot, pose);
    await shot.run(30);
    savePng(`reach/${tag}/${pose.name}`, w, h, await shot.pixels());
    const [dx, , dz] = facing(pose.yaw!, 0);
    const y = player.position[1];
    for (let n = 0; n < MOVING; n++) {
      player.position[0] += (dx * pose.pace) / 60;
      player.position[2] += (dz * pose.pace) / 60;
      player.position[1] = y;
      player.velocity.fill(0);
      await shot.run(1);
      savePng(`reach/${tag}/${pose.name}-move${n}`, w, h, await shot.pixels());
    }
  }
  shot.destroy();
});
