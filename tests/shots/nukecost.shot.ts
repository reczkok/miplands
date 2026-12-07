import { it } from 'vitest';
import { facing } from '../../src/sim/player.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { HOURS } from '../../src/render/sky.ts';
import { place, stage } from '../shoot.ts';

/**
 * Times the frames of a big charge at 2560×1440 on High: set off by spawn, seen from the air 1,300
 * cells off and from 450 cells off near the ground, at golden hour, without the low cloud, every frame from the burst to
 * 30 s after it at 30 a second, the GPU waited on each. Prints the median, 95th percentile and
 * worst frame before the burst, over its first second and over the 30 s. `RUNS` picks some.
 */
const [, , GOLDEN] = HOURS;
const [WIDTH, HEIGHT] = [2560, 1440];
const VIEWS = {
  air: { away: 1300, lift: 700, looks: 350 },
  close: { away: 450, lift: 30, looks: 450 },
};

const sorted = (values: number[]) => [...values].sort((a, b) => a - b);
const at = (values: number[], share: number) => sorted(values)[Math.min(values.length - 1, Math.floor(share * values.length))]!;
const summary = (values: number[]) =>
  `median ${at(values, 0.5).toFixed(2)}, p95 ${at(values, 0.95).toFixed(2)}, worst ${Math.max(...values).toFixed(2)} ms`;

async function time(name: string, view: (typeof VIEWS)[keyof typeof VIEWS]) {
  let last = 0;
  const shot = await stage(WIDTH, HEIGHT, { aim: false, frameTiming: (began, _recorded, completed) => (last = completed - began) });
  try {
    const { scene } = shot;
    scene.freezeHour();
    const [bx, , bz] = SPAWN.position.map(Math.floor) as [number, number, number];
    const [fx, , fz] = facing(SPAWN.yaw, 0);
    await place(shot, { name, hour: GOLDEN, at: [bx - fx * view.away, bz - fz * view.away], lift: view.lift, yaw: SPAWN.yaw, pitch: 0 });
    const { player } = scene;
    const eye = [...player.position];
    const ground = scene.terrain.landAt(bx, bz) ?? 0;
    const pitch = Math.atan2(ground + view.looks - player.eye[1], view.away);
    const frame = async () => {
      player.velocity.fill(0);
      player.position.splice(0, 3, ...eye);
      player.face(SPAWN.yaw, pitch);
      await shot.run(1, 1 / 30);
      return last;
    };
    for (let n = 0; n < 60; n++) await frame();
    const before: number[] = [];
    for (let n = 0; n < 60; n++) before.push(await frame());
    scene.setOffBig([bx + 0.5, ground, bz + 0.5]);
    const after: number[] = [];
    for (let n = 0; n < 900; n++) after.push(await frame());
    process.stderr.write(
      `\n${name}: before ${summary(before)}\n${name}: first second ${summary(after.slice(0, 30))}; first frames ${after
        .slice(0, 4)
        .map((ms) => ms.toFixed(1))
        .join(
          ', ',
        )} ms\n${name}: 0–30 s ${summary(after)}, worst at ${(after.indexOf(Math.max(...after)) / 30).toFixed(2)} s; frames over 16.7 ms ${after.filter((ms) => ms > 1000 / 60).length}\n` +
        `${name}: by 5 s ${[0, 5, 10, 15, 20, 25].map((s) => `${s}–${s + 5}: ${at(after.slice(s * 30, (s + 5) * 30), 0.5).toFixed(2)}`).join(', ')}\n`,
    );
  } finally {
    shot.destroy();
  }
}

it('times a big charge', async () => {
  const only = process.env.RUNS?.split(',');
  for (const [name, view] of Object.entries(VIEWS)) if (!only || only.includes(name)) await time(name, view);
}, 3_600_000);
