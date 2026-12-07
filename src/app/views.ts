import { HEAVY, crater } from '../effects/blasts.ts';
import { Kind, SEA } from '../world/cells.ts';
import { EYE, facing, type Player } from '../sim/player.ts';
import { SPAWN, type Scene } from './scene.ts';
import { HOURS, towards } from '../render/sky.ts';

const [DAWN, NOON, GOLDEN, NIGHT] = HOURS;
export { DAWN, GOLDEN };

export interface View {
  name: string;
  hour: number;
  // Horizontal position in cells. Defaults to spawn
  at?: readonly [x: number, z: number];
  lift?: number;
  // Target eye height in world coordinates, clamped above the ground
  height?: number;
  yaw?: number;
  pitch?: number;
  // The callback receives the cell beneath the player
  before?(scene: Scene, x: number, y: number, z: number): void;
  // Simulation seconds before capture, stepped at 30 fps. Defaults to 0.2
  wait?: number;
  // Normalized centre for the 1:1 crop. The gallery otherwise chooses the busiest region
  crop?: readonly [x: number, y: number];
}

const [HOME_X, , HOME_Z] = SPAWN.position;
const [AHEAD_X, , AHEAD_Z] = facing(SPAWN.yaw, 0);
const SHORE = [HOME_X + AHEAD_X * 16, HOME_Z + AHEAD_Z * 16] as const;
const BANK = [HOME_X + AHEAD_X * 10, HOME_Z + AHEAD_Z * 10] as const;

const CANYON = [6168, 3976] as const;
const CRATER = [3198, -2780] as const;
const LOOKOUT = [3900, -3300] as const;
const SUMMIT = [3983, -8405] as const;
const HOMEWARD = Math.atan2(-(HOME_X - SUMMIT[0]), -(HOME_Z - SUMMIT[1]));

const MOON = towards(NIGHT);
const MOONWARD = Math.atan2(-MOON.x, -MOON.z);
const SUN = towards(GOLDEN);
const SUNWARD = Math.atan2(-SUN.x, -SUN.z);

const vent = { at: [CRATER[0] + 45, CRATER[1]], lift: 6, yaw: Math.PI / 2, pitch: -0.35, wait: 12 } as const;

const flank = {
  hour: 17,
  at: [CRATER[0] + 150, CRATER[1]],
  lift: 14,
  yaw: Math.PI / 2,
  pitch: -0.2,
  before(scene, x, _y, z) {
    const [bx, bz] = [x - 26, z];
    scene.blast([bx + 0.5, scene.blocks.ground(bx, bz), bz + 0.5], 6);
  },
} satisfies Omit<View, 'name'>;

export const VIEWS: View[] = [
  { name: 'hero-dawn', hour: DAWN },
  { name: 'hero-noon', hour: NOON },
  { name: 'hero-golden', hour: GOLDEN },
  { name: 'hero-night', hour: NIGHT },
  { name: 'vista', hour: GOLDEN, lift: 28, yaw: SPAWN.yaw + 0.35, pitch: -0.16 },
  { name: 'shore', hour: 16, at: SHORE, lift: 5, yaw: SPAWN.yaw, pitch: -0.45 },
  {
    name: 'pit',
    hour: NOON,
    at: BANK,
    yaw: SPAWN.yaw,
    lift: 2,
    pitch: -0.5,
    before(scene, x, y, z) {
      for (let dx = -7; dx <= -3; dx++) {
        for (let dz = -7; dz <= -3; dz++) {
          for (let dy = SEA - 4; dy <= y + 3; dy++) scene.put(x + dx, dy, z + dz, Kind.air);
        }
      }
    },
  },
  {
    name: 'crater',
    hour: GOLDEN,
    yaw: SPAWN.yaw + Math.PI,
    lift: 4,
    pitch: -0.45,
    before(scene, x, _y, z) {
      const [ax, az] = [x + 2, z + 14];
      scene.blast([ax + 0.5, scene.blocks.ground(ax, az), az + 0.5], 9);
      scene.blast([ax + 9.5, scene.blocks.ground(ax + 9, az - 3), az - 2.5], 4);
    },
  },
  {
    name: 'flood',
    hour: 16,
    at: BANK,
    yaw: SPAWN.yaw,
    lift: 3,
    pitch: -0.55,
    before(scene, x, y, z) {
      for (let along = -4; along < 40; along++) {
        const [ax, az] = [Math.floor(x + 0.5 + AHEAD_X * along), Math.floor(z + 0.5 + AHEAD_Z * along)];
        if (scene.blocks.ground(ax, az) < SEA - 3) break;
        for (let side = -1; side <= 1; side++) {
          const [cx, cz] = [Math.floor(x + 0.5 + AHEAD_X * along - AHEAD_Z * side), Math.floor(z + 0.5 + AHEAD_Z * along + AHEAD_X * side)];
          for (let dy = SEA - 3; dy <= y + 4; dy++) scene.put(cx, dy, cz, Kind.air);
        }
      }
    },
    wait: 12,
  },
  { ...vent, name: 'vent', hour: GOLDEN },
  { ...vent, name: 'vent-night', hour: NIGHT },
  { ...flank, name: 'flank', wait: 8 },
  {
    // Look up at the excavated wall to catch gaps at the volume-to-ring transition
    name: 'bowl',
    hour: NOON,
    at: [CRATER[0] + 170, CRATER[1]],
    lift: 2,
    yaw: Math.PI / 2,
    pitch: 0.35,
    before(scene, x, _y, z) {
      const [bx, bz] = [x - 20, z];
      scene.blocks.stamp(crater([bx + 0.5, scene.blocks.ground(bx, bz), bz + 0.5], 48, 1, HEAVY));
    },
    wait: 6,
  },
  {
    name: 'falls',
    hour: 16,
    at: [CRATER[0] + 150, CRATER[1]],
    lift: 14,
    yaw: Math.PI / 2,
    pitch: -0.2,
    before(scene, x, _y, z) {
      scene.fluid.pour(x - 30, z, { water: 12, reach: 1.5, seconds: 20 });
    },
    wait: 10,
  },
  {
    name: 'waterfall',
    hour: 16,
    lift: 4,
    yaw: SPAWN.yaw + Math.PI,
    pitch: -0.12,
    before(scene, x, y, z) {
      const at = (along: number, side: number) =>
        [Math.floor(x + 0.5 - AHEAD_X * along + AHEAD_Z * side), Math.floor(z + 0.5 - AHEAD_Z * along - AHEAD_X * side)] as const;
      for (let along = 13; along <= 25; along++) {
        for (let side = -5; side <= 5; side++) {
          const [cx, cz] = at(along, side);
          if (along >= 22 && Math.abs(side) <= 3) for (let dy = y - 2; dy <= y + 9; dy++) scene.put(cx, dy, cz, Kind.stone);
          else if (along < 22 && Math.abs(side) <= 4) for (let dy = y - 2; dy <= y + 3; dy++) scene.put(cx, dy, cz, Kind.air);
        }
      }
      const [px, pz] = at(23, 0);
      scene.fluid.pour(px, pz, { water: 7, reach: 1.5, seconds: 30 });
    },
    wait: 12,
  },
  {
    name: 'lamps',
    hour: NIGHT,
    lift: 1,
    pitch: -0.2,
    before(scene, x, _y, z) {
      const [ax, az] = [x - 7, z - 5];
      const at = scene.blocks.ground(ax, az);
      scene.put(ax, at, az, Kind.wood);
      scene.put(ax, at + 1, az, Kind.lamp);
      scene.put(ax - 4, scene.blocks.ground(ax - 4, az + 5), az + 5, Kind.lamp);
    },
  },
  {
    name: 'gliding',
    hour: GOLDEN,
    lift: 70,
    yaw: SPAWN.yaw + 0.5,
    pitch: -0.28,
    before(scene) {
      const [dx, dy, dz] = facing(scene.player.yaw, scene.player.pitch);
      scene.player.openWings([dx * 48, dy * 48, dz * 48]);
    },
  },
  {
    name: 'canyon',
    hour: 16,
    at: CANYON,
    lift: 22,
    yaw: -2.356,
    pitch: -0.08,
    before(scene) {
      const [dx, dy, dz] = facing(scene.player.yaw, scene.player.pitch);
      scene.player.openWings([dx * 40, dy * 40, dz * 40]);
    },
  },
  {
    name: 'surge',
    hour: GOLDEN,
    at: [3755, -2787],
    lift: 30,
    yaw: Math.atan2(-0.6, -0.8),
    pitch: -0.05,
    before(scene) {
      // Start far enough from the wisp to catch it just before capture
      const { player } = scene;
      const [wisp] = scene.wisps
        .around(player.position)
        .sort((a, b) => Math.hypot(a[0] - 3773, a[2] + 2763) - Math.hypot(b[0] - 3773, b[2] + 2763));
      player.position.splice(0, 3, wisp![0] - 0.6 * 31, wisp![1] - 0.9, wisp![2] - 0.8 * 31);
      player.openWings([0.6 * 36, 0, 0.8 * 36]);
    },
    wait: 0.35,
  },
  { name: 'horizon', hour: 17, at: LOOKOUT, lift: 350, yaw: 2.2, pitch: -0.2 },
  { name: 'range', hour: GOLDEN, lift: 2, pitch: 0.06 },
  { name: 'ridges', hour: 17.3, at: [2600, -6200], lift: 600, yaw: -0.6, pitch: -0.22 },
  { name: 'summit', hour: 16, at: SUMMIT, lift: 6, yaw: HOMEWARD, pitch: -0.25 },
  { name: 'moonlit', hour: NIGHT, at: SUMMIT, lift: 4, yaw: MOONWARD, pitch: Math.min(Math.asin(MOON.y) - 0.3, 0.6) },
  { name: 'dusk-lakes', hour: 18.4, at: LOOKOUT, lift: 450, yaw: 4.71, pitch: -0.5 },
  {
    name: 'glide',
    hour: 16.5,
    at: SUMMIT,
    lift: 40,
    yaw: HOMEWARD,
    pitch: -0.35,
    before(scene) {
      scene.player.openWings([-Math.sin(HOMEWARD) * 30, 0, -Math.cos(HOMEWARD) * 30]);
    },
    wait: 1,
  },
  { name: 'long-shadow', hour: 18.2, at: [5200, -2600], lift: 350, yaw: 0.6, pitch: -0.3 },
  { name: 'far-horizon', hour: GOLDEN, lift: 1500, pitch: -0.12 },
  { name: 'inland-sea', hour: 14, at: [-1500, 2500], lift: 2000, yaw: Math.PI, pitch: -0.3 },
  { name: 'volcanic-field', hour: 14, at: [2000, -500], lift: 1800, yaw: Math.PI, pitch: -0.35 },
  { name: 'canyon-country', hour: 16, at: [6168, 1000], lift: 1500, yaw: Math.PI, pitch: -0.35 },
  { name: 'forest', hour: 14, at: [0, -4000], lift: 1500, yaw: 0, pitch: -0.3 },
  { name: 'wood-floor', hour: 14, at: [-20, -4004], lift: 0, yaw: 0, pitch: -Math.PI / 6 },
  { name: 'feet', hour: NOON, lift: 0, pitch: -1.4 },
  { name: 'valley-shadow', hour: 18.05, lift: 120, yaw: 2.6, pitch: -0.3 },
  // Frame the boundary between the first two shadow cascades
  { name: 'cascade-edge', hour: 17.3, lift: 6, yaw: SPAWN.yaw + 0.6, pitch: -0.3, crop: [0.5, 0.47] },
  { name: 'shafts', hour: GOLDEN, lift: 1, yaw: SUNWARD, pitch: Math.asin(SUN.y) * 0.7, wait: 0.5 },
  { name: 'look-down', hour: GOLDEN, pitch: -1.55 },
  { name: 'look-slant', hour: NOON, pitch: -0.79 },
  { name: 'levels', hour: NOON, lift: 30, pitch: -0.3, before: (scene) => scene.toggleLevels() },
];

export function hover(player: Player, ground: number, lift: number) {
  player.position[1] = ground + lift + EYE - (player.eye[1] - player.position[1]);
}
