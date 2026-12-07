import * as playerOf from '../src/sim/player.ts';

/**
 * Scripted walks, jumps, sprints, swims, a haul, a glide and flights over one course, for the
 * golden traces in paths.test.ts.
 *
 * The course: ground at 10; a ledge a cell high east of x 8; a wall over z -40; a pool west, its floor at 7, its surface at 9.8. */
const POOL = { x0: -20, x1: -8, z0: -20, z1: -4, floor: 7, top: 9.8 };
const pooled = (x: number, z: number) => x >= POOL.x0 && x < POOL.x1 && z >= POOL.z0 && z < POOL.z1;
const solid = (x: number, y: number, z: number) =>
  y < (pooled(x, z) ? POOL.floor : 10) || (x >= 8 && x < 12 && z > -30 && z < 0 && y < 11) || (z < -40 && y < 30);
const surfaceOver = (x: number, y: number, z: number) => {
  const [cx, cy, cz] = [Math.floor(x), Math.floor(y), Math.floor(z)];
  return pooled(cx, cz) && y >= POOL.floor && y < POOL.top && !solid(cx, cy, cz) ? POOL.top : undefined;
};
export const course: playerOf.World = {
  solid,
  water: (x, y, z) => surfaceOver(x, y, z) ?? null,
  surface: () => 10,
};

interface Beat {
  seconds: number;
  keys?: string[];
  face?: [yaw: number, pitch: number];
  /** Toggles flight as the beat begins. */
  fly?: true;
}
export interface Script {
  at: [number, number, number];
  face: [number, number];
  beats: Beat[];
  /** The frames' lengths, in turn. */
  dts?: number[];
}

const EAST = -Math.PI / 2;
const WEST = Math.PI / 2;
const SOUTH = Math.PI;
export const SCRIPTS: Record<string, Script> = {
  walk: {
    at: [0.5, 10, 0.5],
    face: [0, 0],
    beats: [
      { seconds: 3, keys: ['KeyW'] },
      { seconds: 2, keys: ['KeyW'], face: [EAST, 0] },
      { seconds: 1, keys: ['KeyD'] },
      { seconds: 0.5 },
    ],
  },
  jump: {
    at: [0.5, 10, -10],
    face: [EAST, 0],
    beats: [
      { seconds: 1.3, keys: ['KeyW'] },
      { seconds: 0.1, keys: ['KeyW', 'Space'] },
      { seconds: 0.8, keys: ['KeyW'] },
      { seconds: 0.1, keys: ['KeyW', 'Space'] },
      { seconds: 1.5, keys: ['KeyW'] },
      { seconds: 1 },
    ],
  },
  mixed: {
    at: [0.5, 10, -10],
    face: [EAST, 0],
    dts: [1 / 30, 1 / 144, 1 / 60, 0.05, 1 / 90],
    beats: [{ seconds: 0.6, keys: ['KeyW'] }, { seconds: 2.4, keys: ['KeyW', 'Space'] }, { seconds: 1.5, keys: ['KeyW'] }, { seconds: 1 }],
  },
  sprint: {
    at: [0.5, 10, -10],
    face: [0, 0],
    beats: [{ seconds: 4, keys: ['KeyW', 'ShiftLeft'] }, { seconds: 1 }],
  },
  swim: {
    at: [-10.5, 10, -12],
    face: [WEST, 0],
    beats: [
      { seconds: 1.5, keys: ['KeyW'] },
      { seconds: 1.5, keys: ['Space'] },
      { seconds: 2 },
      { seconds: 1, keys: ['KeyW'], face: [WEST, -0.8] },
      { seconds: 1.5, keys: ['KeyW', 'ShiftLeft'], face: [SOUTH, -0.2] },
      { seconds: 2 },
    ],
  },
  haul: {
    at: [-12.5, 8.5, -12],
    face: [EAST, 0],
    beats: [{ seconds: 1 }, { seconds: 3, keys: ['KeyW'] }, { seconds: 1 }],
  },
  glide: {
    at: [0.5, 40, -10],
    face: [SOUTH, 0],
    beats: [
      { seconds: 0.3 },
      { seconds: 1 / 60, keys: ['Space'] },
      { seconds: 2, face: [SOUTH, -0.4] },
      { seconds: 1, face: [SOUTH + 0.5, -0.1], keys: ['ShiftLeft'] },
      { seconds: 6, face: [SOUTH + 0.5, 0.05] },
      { seconds: 2 },
    ],
  },
  fly: {
    at: [0.5, 10, 0.5],
    face: [SOUTH, 0],
    beats: [
      { seconds: 1, keys: ['KeyW'], fly: true },
      { seconds: 0.5, keys: ['KeyW', 'Space'] },
      { seconds: 1, keys: ['KeyW', 'AltLeft'] },
      { seconds: 0.5 },
      { seconds: 3, fly: true },
    ],
  },
  wall: {
    at: [0.5, 12, 0.5],
    face: [0, 0],
    beats: [
      { seconds: 1.5, keys: ['KeyW'], fly: true },
      { seconds: 0.5, keys: ['KeyA'] },
      { seconds: 2, fly: true },
    ],
  },
};

/** The feet at each frame of a script. */
export function trace(script: Script, world: playerOf.World = course) {
  const player = playerOf.create(world);
  player.position.splice(0, 3, ...script.at);
  player.face(...script.face);
  const dts = script.dts ?? [1 / 60];
  const feet: number[] = [];
  let frame = 0;
  for (const beat of script.beats) {
    if (beat.face) player.face(...beat.face);
    if (beat.fly) player.toggleFlying();
    player.keys.clear();
    for (const key of beat.keys ?? []) player.keys.add(key);
    for (let left = beat.seconds; left > 1e-9; frame++) {
      const dt = dts[frame % dts.length]!;
      player.update(dt);
      left -= dt;
      feet.push(...player.position);
    }
  }
  return feet;
}
