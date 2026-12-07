import { crater, HEAVY } from '../../src/effects/blasts.ts';
import { SEA } from '../../src/world/cells.ts';
import { facing } from '../../src/sim/player.ts';
import { SPAWN, type Options } from '../../src/app/scene.ts';
import { towards } from '../../src/render/sky.ts';
import { hover, VIEWS, type View } from '../../src/app/views.ts';
import type { stage } from '../shoot.ts';
import { stoneBall } from './edits.ts';

type Shot = Awaited<ReturnType<typeof stage>>;

interface FollowUp {
  name: string;
  run(shot: Shot): Promise<void>;
}

export interface GalleryView extends View {
  options?: Pick<Options, 'treeBench' | 'smooth' | 'upscale'>;
  followUps?: readonly FollowUp[];
}

const SHAFT_HOUR = 16.8;
const sun = towards(SHAFT_HOUR);
const [HOME_X, , HOME_Z] = SPAWN.position;

async function acrossTheView(shot: Shot) {
  const { player } = shot.scene;
  const [dx, dz] = [(Math.cos(player.yaw) * 4) / 60, (Math.sin(player.yaw) * 4) / 60];
  for (let n = 0; n < 30; n++) {
    player.position[0] -= dx;
    player.position[2] += dz;
    await shot.run(1);
  }
}

async function closeToStilt(shot: Shot) {
  const { player, stilts, terrain } = shot.scene;
  const [x, , z] = player.eye;
  const nearest = stilts.stilts
    .filter((_, i) => stilts.shown(i))
    .sort((a, b) => Math.hypot(a.x - x, a.z - z) - Math.hypot(b.x - x, b.z - z))[0];
  if (!nearest) throw new Error('No stilt is visible at the lake');
  const along = Math.atan2(HOME_Z - nearest.z, HOME_X - nearest.x) + 0.6;
  const [nx, nz] = [nearest.x + Math.cos(along) * 17, nearest.z + Math.sin(along) * 17];
  const ground = Math.max(SEA, terrain.landAt(nx, nz) ?? SEA);
  player.position.splice(0, 3, nx, 100, nz);
  hover(player, ground, 2.2);
  player.face(Math.atan2(nx - nearest.x, nz - nearest.z), -0.03);
  await shot.run(240);
}

const [AHEAD_X, , AHEAD_Z] = facing(SPAWN.yaw, 0);
const fromSpawn = (distance: number) => [HOME_X + AHEAD_X * distance, HOME_Z + AHEAD_Z * distance] as const;

function craterView(name: string, along: number, distance: number, lift: number, radius: number): View {
  const [x, z] = fromSpawn(along);
  const heavy = radius === 48;
  return {
    name,
    hour: heavy ? 16 : 12,
    at: fromSpawn(along - distance),
    lift,
    yaw: SPAWN.yaw,
    pitch: -Math.atan2(lift + 5, distance),
    wait: heavy ? 30 : 8,
    before(scene) {
      const hit = [x, scene.blocks.ground(Math.floor(x), Math.floor(z)), z] as const;
      if (heavy) scene.blocks.stamp(crater(hit, radius, 1, HEAVY));
      else scene.blast(hit, radius);
    },
  };
}

const LAKE = [3900, -3300] as const;
const unfiltered = { smooth: false, upscale: 1 };

function sculptAt(scene: Shot['scene'], x: number, z: number) {
  const ground = scene.blocks.ground(x, z);
  return (across: number, up: number, along: number, radius: number, carve = false) => {
    scene.brushes.apply(
      stoneBall(
        Math.round(x - AHEAD_Z * across + AHEAD_X * along),
        ground + up,
        Math.round(z + AHEAD_X * across + AHEAD_Z * along),
        radius,
        carve,
      ),
    );
  };
}

export const GALLERY: readonly GalleryView[] = [
  craterView('dry-pit', 4, 22, 16, 10),
  craterView('sea-floor-crater', 40, 34, 18, 12),
  craterView('lake-rim', 70, 46, 6, 48),
  {
    name: 'cave',
    hour: 11,
    at: fromSpawn(-45),
    lift: 16,
    yaw: SPAWN.yaw,
    pitch: -0.14,
    wait: 3,
    options: unfiltered,
    before(scene) {
      const ball = sculptAt(scene, Math.floor(HOME_X), Math.floor(HOME_Z));
      for (const across of [-24, -8, 8, 24]) for (const along of [0, 14]) ball(across, 0, along, 18);
      for (let n = 0; n < 15; n++) ball(0, 5, n * 4 - 24, 4, true);
      scene.brushes.lift();
    },
  },
  {
    name: 'lake-overhang',
    hour: 11,
    at: [LAKE[0] - AHEAD_X * 45, LAKE[1] - AHEAD_Z * 45],
    lift: 16,
    yaw: SPAWN.yaw,
    pitch: -0.14,
    wait: 3,
    options: unfiltered,
    before(scene) {
      const ball = sculptAt(scene, ...LAKE);
      for (let n = 0; n < 11; n++) ball(n * 5 - 25, 9, 0, 5);
      scene.brushes.lift();
    },
  },
  {
    name: 'far-lake',
    hour: 11,
    at: [LAKE[0] - AHEAD_X * 400, LAKE[1] - AHEAD_Z * 400],
    lift: 48,
    yaw: SPAWN.yaw,
    pitch: -0.12,
    options: unfiltered,
  },
  { name: 'forest-edge', hour: 12, at: [3585, -2670], yaw: Math.atan2(59, 4), pitch: 0.1 },
  {
    name: 'forest-shafts',
    hour: SHAFT_HOUR,
    at: [3643, -2894],
    lift: 1,
    yaw: Math.atan2(-sun.x, -sun.z) + 0.3,
    pitch: 0.1,
    followUps: [{ name: 'forest-shafts-moving', run: acrossTheView }],
  },
  {
    name: 'under-canopy',
    hour: 12,
    at: [-20, -4004],
    lift: 1,
    yaw: 0,
    pitch: 0.05,
    followUps: [{ name: 'under-canopy-moving', run: acrossTheView }],
  },
  { name: 'lone-palm', hour: 12, at: [3524, 2619], lift: 2, yaw: Math.atan2(-19, -7), pitch: 0.15 },
  { name: 'bench-jungle', hour: 12, options: { treeBench: true }, at: [3739, -2738], lift: 4, yaw: Math.PI / 4, pitch: 0.24 },
  { name: 'bench-under-oak', hour: 18.4, options: { treeBench: true }, at: [3693, -2812], yaw: Math.atan2(3, 2), pitch: 1.2 },
  {
    name: 'falling-leaves',
    hour: 12,
    at: [3684, -2836],
    yaw: 2.19,
    pitch: 0.18,
    wait: 8,
    followUps: [1, 2].map((n) => ({ name: `falling-leaves-${n}s`, run: (shot) => shot.run(60) })),
  },
  {
    name: 'stilts-wide',
    hour: 16,
    lift: 12,
    pitch: -0.06,
    yaw: Math.atan2(HOME_X - 4150, HOME_Z + 2950),
    wait: 4,
    followUps: [{ name: 'stilts-close', run: closeToStilt }],
  },
];

export const GALLERY_VIEWS: readonly GalleryView[] = [...VIEWS, ...GALLERY];
export const DEFAULT_GALLERY: readonly GalleryView[] = [
  ...VIEWS.filter(({ name }) => ['hero-golden', 'dusk-lakes'].includes(name)),
  ...GALLERY,
];
