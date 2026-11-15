import { appendFileSync, mkdirSync } from 'node:fs';
import { it } from 'vitest';
import { SPAWN, UPSCALE } from '../src/scene.ts';
import type { View } from '../src/views.ts';
import { place, stage } from './shoot.ts';

// The leaves' looks at 2560×1440: a walk to one tree, the dusk birches, inside a canopy and the
// forest edge, each in the looks TREATS names (`faces.LEAVES`), with STRAFE for five frames
// sideways and TIMEIT for frame times. OUT names the folder, ONLY the views, CUSTOM adds views
// as "name,x,z,lift,yaw,pitch[,hour];…".
const along = (yaw: number, distance: number): [number, number] => [SPAWN.position[0] - Math.sin(yaw) * distance, SPAWN.position[2] - Math.cos(yaw) * distance];
const TREES = SPAWN.yaw + 0.75;
/** A spot whose tree stands about 11.5 cells off, 0.58 to the right of `TREES - 0.5`. */
const LONE = [along(TREES, 20)[0] - Math.sin(TREES - 0.5) * 8, along(TREES, 20)[1] - Math.cos(TREES - 0.5) * 8] as [number, number];
const custom = (process.env.CUSTOM ?? '').split(';').filter(Boolean).map((v): View => {
  const [name, x, z, lift, yaw, pitch, hour] = v.split(',');
  return { name: name!, at: [Number(x), Number(z)], lift: Number(lift), yaw: Number(yaw), pitch: Number(pitch), hour: Number(hour ?? 12) };
});
const VIEWS: View[] = [
  { name: 'birches', hour: 18.4, at: along(TREES, 120), lift: 2, yaw: TREES + 0.35, pitch: 0.2 },
  { name: 'canopy', hour: 12, at: [-20, -4004], lift: 5, yaw: 0.4, pitch: 0.05 },
  { name: 'in-wood', hour: 12, at: [-20, -4004], lift: 1, yaw: 0, pitch: 0.05 },
  { name: 'edge', hour: 12, at: along(TREES, 120), lift: 2, yaw: TREES, pitch: 0.1 },
  ...[40, 30, 22, 17, 12, 7, 3, 80].map((stand): View => ({ name: `walk${stand}`, hour: 12, at: LONE, lift: 4, yaw: TREES - 0.5, pitch: stand < 5 ? 0.12 : 0.03 })),
  ...custom,
];
it('shoots the leaves', async () => {
  const up = process.env.UP ? Number(process.env.UP) : UPSCALE;
  const shot = await stage(2560, 1440, { upscale: up });
  const out = process.env.OUT ?? 'leaves';
  mkdirSync(`shots/${out}`, { recursive: true });
  const log = (line: string) => appendFileSync(`shots/${out}/log.txt`, `${line}\n`);
  const treats = (process.env.TREATS ?? '0').split(',').map(Number);
  const { player } = shot.loam;
  for (const view of VIEWS.filter((v) => !process.env.ONLY || process.env.ONLY.split(',').includes(v.name))) {
    if (player.flying) player.toggleFlying();
    shot.loam.paintLeaves(treats[0]!);
    await place(shot, view);
    const placed = [...player.position];
    const stand = view.name.startsWith('walk') ? Number(view.name.slice(4)) : undefined;
    if (stand !== undefined) {
      // Stand `stand` cells from the lone tree's trunk, facing it
      const bearing = (view.yaw ?? 0) - 0.58;
      const [fx, fz] = [-Math.sin(bearing), -Math.cos(bearing)];
      const trunk = [placed[0]! + fx * 11.5, placed[2]! + fz * 11.5];
      placed.splice(0, 3, trunk[0]! - fx * stand, placed[1]! + (stand < 4 ? 1 : 0), trunk[1]! - fz * stand);
      player.face(bearing, view.pitch ?? 0);
      player.position.splice(0, 3, ...placed);
      await shot.run(60);
    }
    const yaw = view.yaw ?? 0;
    for (const [n, treat] of treats.entries()) {
      shot.loam.paintLeaves(treat);
      player.position.splice(0, 3, ...placed);
      await shot.run(30);
      player.position.splice(0, 3, ...placed);
      if (process.env.TIMEIT) {
        const gpu: number[] = [];
        const cpu: number[] = [];
        for (let k = 0; k < 90; k++) {
          player.position.splice(0, 3, ...placed);
          const [c, g] = await shot.timed();
          cpu.push(c);
          gpu.push(g);
        }
        const mid = (ms: number[]) => [...ms].sort((a, b) => a - b)[45]!.toFixed(2);
        log(`${view.name} treat ${treat} #${n} up ${up}: gpu ${mid(gpu)} max ${Math.max(...gpu).toFixed(2)} | cpu ${mid(cpu)}`);
        continue;
      }
      await shot.shoot(`${out}/${view.name}-t${treat}`);
      if (process.env.STRAFE) {
        // Five frames sideways past the view, a fifth of a second and half a cell apart
        for (let k = 0; k < 5; k++) {
          const x = placed[0]! + Math.cos(yaw) * (k - 2) * 0.5;
          const z = placed[2]! - Math.sin(yaw) * (k - 2) * 0.5;
          for (let f = 0; f < 12; f++) {
            player.position.splice(0, 3, x, placed[1]!, z);
            await shot.run(1);
          }
          await shot.shoot(`${out}/${view.name}-t${treat}-s${k}`);
        }
      }
    }
  }
  shot.destroy();
}, 1_800_000);
