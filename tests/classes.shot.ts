import { mkdirSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import type { Tick } from '../src/brushes.ts';
import { Kind } from '../src/cells.ts';
import { facing } from '../src/player.ts';
import { SPAWN } from '../src/scene.ts';
import { stage } from './shoot.ts';

// Seeded stills, TAA off and the clock held, near what the faces' rich class draws: stretches
// over a lake, a dug cave and a far lake, each from 45 to 1200 cells off. Run on two builds with
// `SEEDED=1` and the same `OUT` under different `TAG`s, then compare the folders pixel for pixel.

type Shot = Awaited<ReturnType<typeof stage>>;
type Cell = [x: number, y: number, z: number];
type Place = (across: number, up: number, on?: number) => Cell;

const [WIDTH, HEIGHT] = [1280, 720];
const OUT = process.env.OUT ?? 'shots/classes';
const TAG = process.env.TAG ?? 'branch';
const LAKE = [3900, -3300] as const;

const ball = (at: Cell, radius: number, carve = false): Tick => ({
  brush: 'sphere',
  target: { x: at[0], y: at[1], z: at[2], nx: 0, ny: 0, nz: 0 },
  radius,
  strength: 0.5,
  inverse: carve,
  kind: Kind.stone,
});

interface Scene {
  at: readonly [number, number];
  ticks?(at: Place): Tick[];
  /** How far over the ground the eye looks at. */
  middle: number;
}

const SCENES: Record<string, Scene> = {
  // A span of rock over the lake, its ends on either shore or over the water
  'lake-overhang': { at: LAKE, ticks: (at) => Array.from({ length: 11 }, (_, k) => ball(at(k * 5 - 25, 9), 5)), middle: 9 },
  // A hill across the view with a tunnel dug along it
  cave: {
    at: [SPAWN.position[0], SPAWN.position[2]],
    ticks: (at) => [...[-24, -8, 8, 24].flatMap((across) => [0, 14].map((on) => ball(at(across, 0, on), 18))), ...Array.from({ length: 15 }, (_, k) => ball(at(0, 5, k * 4 - 24), 4, true))],
    middle: 10,
  },
  'far-lake': { at: LAKE, middle: 0 },
};

async function settle(shot: Shot, frames: number) {
  for (let n = 0; n < 900 && shot.loam.blocks.working; n++) await shot.run(1);
  await shot.run(frames);
  shot.loam.settle();
  await shot.run(40);
}

const groundAt = (shot: Shot, x: number, z: number) => {
  const [cx, cz] = [Math.floor(x), Math.floor(z)];
  return shot.loam.blocks.holds(cx, cz) ? shot.loam.blocks.ground(cx, cz) : (shot.loam.terrain.landAt(cx, cz) ?? 0);
};

it('shoots the land near stretches and lakes', async () => {
  mkdirSync(OUT, { recursive: true });
  for (const [name, scene] of Object.entries(SCENES)) {
    if (process.env.SCENES && !process.env.SCENES.split(',').includes(name)) continue;
    const shot = await stage(WIDTH, HEIGHT, { smooth: false, upscale: 1 });
    const { loam } = shot;
    loam.day.hour = 11;
    loam.player.toggleFlying();
    const [x, z] = scene.at.map(Math.floor) as [number, number];
    const yaw = SPAWN.yaw;
    const [fx, , fz] = facing(yaw, 0);
    loam.player.position.splice(0, 3, x - fx * 30, 400, z - fz * 30);
    loam.player.face(yaw, 0);
    for (let n = 0; n < 300 && !(loam.blocks.ready && loam.blocks.holds(x, z)); n++) await shot.run(1);
    await shot.run(4);
    const ground = groundAt(shot, x, z);
    const at: Place = (across, up, on = 0) => [Math.round(x - fz * across + fx * on), Math.round(ground + up), Math.round(z + fx * across + fz * on)];
    for (const tick of scene.ticks?.(at) ?? []) loam.brushes.apply(tick);
    loam.brushes.lift();
    await settle(shot, 30);
    const eyeOver = loam.player.eye[1]! - loam.player.position[1]!;
    for (const distance of [45, 150, 400, 1200]) {
      const lift = Math.max(scene.middle + 6, distance * 0.12);
      const eye: Cell = [x - fx * distance, ground + lift, z - fz * distance];
      loam.player.position.splice(0, 3, eye[0], Math.max(eye[1], groundAt(shot, eye[0], eye[2]) + 2), eye[2]);
      loam.player.face(yaw, Math.atan2(ground + scene.middle - loam.player.position[1]! - eyeOver, distance));
      await settle(shot, 120);
      const png = new PNG({ width: WIDTH, height: HEIGHT });
      png.data.set(await shot.pixels());
      writeFileSync(`${OUT}/${TAG}-${name}-${distance}.png`, PNG.sync.write(png));
    }
    shot.destroy();
  }
});
