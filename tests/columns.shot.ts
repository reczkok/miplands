import { appendFileSync } from 'node:fs';
import { it } from 'vitest';
import type { Tick } from '../src/brushes.ts';
import { Kind } from '../src/cells.ts';
import { facing } from '../src/player.ts';
import { SPAWN } from '../src/scene.ts';
import { stage } from './shoot.ts';

// Shapes the brushes make that the far land must keep: `SCENES=trail,ledges` of the scenes below,
// each seen from the distances `DISTANCES` gives, `below` from the ground 100 cells off, as
// shots/columns-<TAG>-<scene>-<distance>.png. `WALK=3` walks the eye 200 cells away and back
// along x and along z, and 150 up and back down, that many times before the shots. `TIMED=1` times
// 90 frames at 2560 by 1440 at each view instead, adding their medians and worst to shots/timing.txt.

const TIMED = Boolean(process.env.TIMED);
const [WIDTH, HEIGHT] = TIMED ? [2560, 1440] : [1280, 720];
type Shot = Awaited<ReturnType<typeof stage>>;
type Cell = [x: number, y: number, z: number];
/** Where a scene puts things: `across` the view, `up` over the site's ground and `on` along the view. */
type Place = (across: number, up: number, on?: number) => Cell;

/** A ball stamped at a cell, or carved there. */
const ball = (at: Cell, radius: number, carve = false, kind: number = Kind.stone): Tick => ({
  brush: 'sphere',
  target: { x: at[0], y: at[1], z: at[2], nx: 0, ny: 0, nz: 0 },
  radius,
  strength: 0.5,
  inverse: carve,
  kind,
});

/** The cells of a box from `low`, `size` cells across, up and along the view. */
const slab = (at: Place, low: Cell, size: Cell) => {
  const cells: Cell[] = [];
  for (let a = 0; a < size[0]; a++) for (let u = 0; u < size[1]; u++) for (let o = 0; o < size[2]; o++) cells.push(at(low[0] + a, low[1] + u, low[2] + o));
  return cells;
};

interface Scene {
  /** The ticks that build it. */
  ticks?(at: Place): Tick[];
  /** The cells of stone it puts, after its ticks. */
  cells?(at: Place): Cell[];
  /** How far over the ground the eye looks at. */
  middle: number;
  /** Whether it stands on the steepest slope near the site, rather than on the site. */
  slope?: boolean;
  /** How far round from the view along it, in radians, the eye looks from. */
  turn?: number;
}

const SCENES: Record<string, Scene> = {
  // A trail of balls rising into the sky at an angle, its first clear of the ground
  trail: {
    ticks: (at) => Array.from({ length: 12 }, (_, k) => ball(at(k * 4 - 22, 9 + k * 4), 5)),
    middle: 30,
  },
  // Soil lumps rising off the meadow, as a brush stroke leaves them
  lumps: {
    ticks: (at) => Array.from({ length: 14 }, (_, k) => ball(at(k * 3 - 20, 2 + k * 3, k * 2), 6, false, Kind.soil)),
    middle: 25,
  },
  // A cliff across the view with two lips out towards the eye, one over the other
  ledges: {
    ticks: (at) => [
      ...Array.from({ length: 9 }, (_, k) => [8, 20, 32].map((up) => ball(at(k * 5 - 20, up, 8), 9))).flat(),
      ...Array.from({ length: 9 }, (_, k) => [16, 38].flatMap((up) => [-1, -6].map((on) => ball(at(k * 4 - 16, up, on), 3)))).flat(),
    ],
    middle: 20,
    turn: 1,
  },
  // Six floors on four corner posts, the lowest over the ground
  tower: {
    cells: (at) => [
      ...[0, 1, 2, 3, 4, 5].flatMap((floor) => slab(at, [-7, 5 + floor * 6, -7], [14, 1, 14])),
      ...[-7, 5].flatMap((a) => [-7, 5].flatMap((o) => slab(at, [a, 0, o], [2, 36, 2]))),
    ],
    middle: 18,
  },
  // A deck across the view over dry ground, on a pier at each end
  bridge: {
    cells: (at) => [...slab(at, [-24, 9, -3], [48, 2, 6]), ...slab(at, [-24, 0, -3], [4, 9, 6]), ...slab(at, [20, 0, -3], [4, 9, 6])],
    middle: 8,
  },
  // A hill across the view with a tunnel along it, its mouth towards the eye
  tunnel: {
    ticks: (at) => [
      ...[-24, -8, 8, 24].flatMap((across) => [0, 14].map((on) => ball(at(across, 0, on), 18))),
      ...Array.from({ length: 15 }, (_, k) => ball(at(0, 5, k * 4 - 24), 4, true)),
    ],
    middle: 10,
  },
  // The land as generated
  plain: { middle: 10 },
  // A ball dug into a slope, and a mound raised beside it
  crater: {
    ticks: (at) => [ball(at(0, 0), 12, true)],
    middle: 0,
    slope: true,
  },
  mound: {
    ticks: (at) => [ball(at(0, 0), 12), ball(at(0, 8), 8)],
    middle: 10,
    slope: true,
  },
};

/** The ground under a column, from the volume where it holds the column, else the maps. */
const groundAt = (shot: Shot, x: number, z: number) => {
  const [cx, cz] = [Math.floor(x), Math.floor(z)];
  return shot.loam.blocks.holds(cx, cz) ? shot.loam.blocks.ground(cx, cz) : (shot.loam.terrain.landAt(cx, cz) ?? 0);
};

/** Of the columns within 120 of `x, z`, the one whose ground falls most over 16 cells along `ahead`. */
const steepestNear = (shot: Shot, x: number, z: number, ahead: [number, number]) => {
  let best: [number, number, number] = [x, z, -1];
  for (let j = -120; j <= 120; j += 8) {
    for (let i = -120; i <= 120; i += 8) {
      const [cx, cz] = [x + i, z + j];
      const drop = Math.abs(groundAt(shot, cx - ahead[0] * 8, cz - ahead[1] * 8) - groundAt(shot, cx + ahead[0] * 8, cz + ahead[1] * 8));
      if (drop > best[2]) best = [cx, cz, drop];
    }
  }
  return [best[0], best[1]] as const;
};

/** Runs frames until the shapes are in and the land around the eye has settled. */
async function settle(shot: Shot, frames: number) {
  for (let n = 0; n < 900 && shot.loam.blocks.working; n++) await shot.run(1);
  await shot.run(frames);
  shot.loam.settle();
  await shot.run(40);
}

it.skipIf(!process.env.SCENES)('draws the brushes’ shapes far off', async () => {
  const tag = process.env.TAG ?? 'branch';
  const distances = (process.env.DISTANCES ?? '45,100,300,1000,below').split(',');
  for (const name of process.env.SCENES!.split(',')) {
    const scene = SCENES[name]!;
    const shot = await stage(WIDTH, HEIGHT);
    const { loam } = shot;
    loam.day.hour = 11;
    loam.player.toggleFlying();
    // On the grass behind the start, seen from over the lake ahead of it
    const [sx, , sz] = facing(SPAWN.yaw, 0);
    let [x, z] = [Math.floor(SPAWN.position[0] - sx * 140), Math.floor(SPAWN.position[2] - sz * 140)];
    const yaw = SPAWN.yaw + Math.PI;
    const [fx, , fz] = facing(yaw, 0);
    const ahead: [number, number] = [fx, fz];
    const right: [number, number] = [-fz, fx];
    const reach = async (x: number, z: number) => {
      loam.player.position.splice(0, 3, x - fx * 30, 400, z - fz * 30);
      loam.player.face(yaw, 0);
      for (let n = 0; n < 300 && !(loam.blocks.ready && loam.blocks.holds(x, z)); n++) await shot.run(1);
      await shot.run(4);
    };
    await reach(x, z);
    if (scene.slope) {
      [x, z] = steepestNear(shot, x, z, ahead);
      await reach(x, z);
    }
    const ground = groundAt(shot, x, z);
    const at: Place = (across, up, on = 0) => [
      Math.round(x + right[0] * across + ahead[0] * on),
      Math.round(ground + up),
      Math.round(z + right[1] * across + ahead[1] * on),
    ];
    for (const tick of scene.ticks?.(at) ?? []) loam.brushes.apply(tick);
    loam.brushes.lift();
    for (const cell of scene.cells?.(at) ?? []) loam.put(...cell, Kind.stone);
    await settle(shot, 30);
    const walks = Number(process.env.WALK ?? 0);
    for (let n = 0; n < walks; n++) {
      for (const [dx, dy, dz] of [[200, 0, 0], [-200, 0, 0], [0, 0, 200], [0, 0, -200], [0, 150, 0], [0, -150, 0]] as const) {
        for (let step = 0; step < 40; step++) {
          loam.player.position[0] += dx / 40;
          loam.player.position[1] += dy / 40;
          loam.player.position[2] += dz / 40;
          await shot.run(1);
        }
      }
    }
    if (walks) await settle(shot, 30);
    const eyeOver = loam.player.eye[1]! - loam.player.position[1]!;
    const looking = yaw + (scene.turn ?? 0);
    const [lx, , lz] = facing(looking, 0);
    for (const shown of distances) {
      const below = shown === 'below';
      const distance = below ? 100 : Number(shown);
      const lift = below ? 0 : Math.max(scene.middle + 6, distance * 0.12);
      const eye: Cell = [x - lx * distance, ground + lift, z - lz * distance];
      loam.player.position.splice(0, 3, eye[0], Math.max(eye[1], groundAt(shot, eye[0], eye[2]) + 2), eye[2]);
      loam.player.face(looking, Math.atan2(ground + scene.middle - loam.player.position[1]! - eyeOver, distance));
      await settle(shot, 120);
      if (!TIMED) {
        await shot.shoot(`columns-${tag}-${name}-${shown}`);
        continue;
      }
      const [cpu, gpu]: number[][] = [[], []];
      for (let k = 0; k < 90; k++) {
        const [c, g] = await shot.timed();
        cpu.push(c);
        gpu.push(g);
      }
      const mid = (ms: number[]) => [...ms].sort((a, b) => a - b)[45]!.toFixed(2);
      appendFileSync('shots/timing.txt', `${tag} ${name} ${shown}: gpu ${mid(gpu)} max ${Math.max(...gpu).toFixed(2)} | cpu ${mid(cpu)}\n`);
    }
    shot.destroy();
  }
}, 3_600_000);
