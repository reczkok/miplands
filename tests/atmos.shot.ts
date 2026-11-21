import { mkdirSync } from 'node:fs';
import { it } from 'vitest';
import { QUALITY } from '../src/scene.ts';
import { towards } from '../src/sky.ts';
import type { View } from '../src/views.ts';
import { place, stage } from './shoot.ts';

// A dense wood of giants at 2560×1440: inside looking up at noon, at eye level towards the sun in
// the afternoon and along its shafts late on, and from across the lake by day and at dusk. Saved
// under shots/OUT/, default `atmos`; QUALITY=low, medium or max draws a preset, ONLY names views and
// CUSTOM adds views as "name,x,z,lift,yaw,pitch[,hour];…"; MOVING shoots each again after half a second's
// walk sideways.
const sunYaw = (hour: number) => {
  const sun = towards(hour);
  return Math.atan2(-sun.x, -sun.z);
};
const WOOD: [number, number] = [3643, -2894];
const custom = (process.env.CUSTOM ?? '').split(';').filter(Boolean).map((v): View => {
  const [name, x, z, lift, yaw, pitch, hour] = v.split(',');
  return { name: name!, at: [Number(x), Number(z)], lift: Number(lift), yaw: Number(yaw), pitch: Number(pitch), hour: Number(hour ?? 12) };
});
const VIEWS: View[] = [
  { name: 'up', hour: 12, at: WOOD, lift: 1, yaw: sunYaw(12), pitch: 0.9 },
  { name: 'level', hour: 15.5, at: WOOD, lift: 1, yaw: sunYaw(15.5), pitch: 0.08 },
  { name: 'shaft', hour: 16.8, at: WOOD, lift: 1, yaw: sunYaw(16.8) + 0.3, pitch: 0.1 },
  { name: 'out-day', hour: 13, at: [WOOD[0] + 100, WOOD[1]], lift: 4, yaw: Math.PI / 2, pitch: 0 },
  { name: 'out-eve', hour: 18.2, at: [WOOD[0] + 100, WOOD[1]], lift: 4, yaw: Math.PI / 2, pitch: 0 },
  ...custom,
];

it('shoots the forest air', async () => {
  const shot = await stage(2560, 1440, QUALITY[process.env.QUALITY as keyof typeof QUALITY]);
  const out = process.env.OUT ?? 'atmos';
  mkdirSync(`shots/${out}`, { recursive: true });
  for (const view of VIEWS.filter((v) => !process.env.ONLY || process.env.ONLY.split(',').includes(v.name))) {
    await place(shot, view);
    await shot.shoot(`${out}/${view.name}`);
    if (!process.env.MOVING) continue;
    // Walking sideways at 4 cells a second for half a second, as TAA sees the air while the eye moves
    const { player } = shot.loam;
    const [x, y, z] = player.position as [number, number, number];
    for (let n = 1; n <= 30; n++) {
      player.position.splice(0, 3, x - Math.cos(view.yaw ?? 0) * n * (4 / 60), y, z + Math.sin(view.yaw ?? 0) * n * (4 / 60));
      await shot.run(1);
    }
    await shot.shoot(`${out}/${view.name}-moving`);
  }
  shot.destroy();
}, 1_800_000);
