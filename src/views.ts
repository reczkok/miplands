import { HEAVY, crater } from './blasts.ts';
import { Kind, SEA } from './cells.ts';
import { EYE, facing, type Player } from './player.ts';
import { SPAWN, type Loam } from './scene.ts';
import { HOURS, towards } from './sky.ts';

export const [DAWN, NOON, GOLDEN, NIGHT] = HOURS;
export interface View {
  name: string;
  hour: number;
  /** Where to stand, `lift` above the ground, and where to look. Default the start. */
  at?: readonly [x: number, z: number];
  lift?: number;
  /** The eye's height above the sea's floor in place of `lift`, never under the ground. */
  height?: number;
  yaw?: number;
  pitch?: number;
  /** Changes the world before the picture: `x`, `y`, `z` is the cell under the player. */
  before?(loam: Loam, x: number, y: number, z: number): void;
  /** Seconds the world runs after `before`, at 30 frames a second. Default 0.2. */
  wait?: number;
  /** Where the 1:1 crop is centred, as shares of the picture. Default its busiest part. */
  crop?: readonly [x: number, y: number];
}

const [HOME_X, , HOME_Z] = SPAWN.position;
const [AHEAD_X, , AHEAD_Z] = facing(SPAWN.yaw, 0);
/** A place by the water ahead of the start, and a bank a little above the sea. */
const SHORE = [HOME_X + AHEAD_X * 16, HOME_Z + AHEAD_Z * 16] as const;
const BANK = [HOME_X + AHEAD_X * 10, HOME_Z + AHEAD_Z * 10] as const;
/** A dry canyon in the red rock country south-east of the start, between walls fifty cells high. */
const CANYON = [6168, 3976] as const;
/** The floor of the crater of the volcano west of the start. */
const CRATER = [3198, -2780] as const;
/** High over the lakes, looking out across the ranges. */
const LOOKOUT = [3900, -3300] as const;
/** The summit of the range across the lake, some 1,560 cells up, and the way back down to the start. */
const SUMMIT = [3983, -8405] as const;
const HOMEWARD = Math.atan2(-(HOME_X - SUMMIT[0]), -(HOME_Z - SUMMIT[1]));

/** Towards the moon at night. */
const MOON = towards(NIGHT);
const MOONWARD = Math.atan2(-MOON.x, -MOON.z);
/** Towards the low sun at golden hour, through the trees behind the start. */
const SUN = towards(17.6);
const SUNWARD = Math.atan2(-SUN.x, -SUN.z);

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
    before(loam, x, y, z) {
      // A pit dug from the bank to under the sea, five cells ahead
      for (let dx = -7; dx <= -3; dx++) {
        for (let dz = -7; dz <= -3; dz++) {
          for (let dy = SEA - 4; dy <= y + 3; dy++) loam.put(x + dx, dy, z + dz, Kind.air);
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
    before(loam, x, _y, z) {
      // A charge's crater a dozen cells inland, and a smaller one beside it
      const [ax, az] = [x + 2, z + 14];
      loam.blast([ax + 0.5, loam.blocks.ground(ax, az), az + 0.5], 9);
      loam.blast([ax + 9.5, loam.blocks.ground(ax + 9, az - 3), az - 2.5], 4);
    },
  },
  {
    name: 'flood',
    hour: 16,
    at: BANK,
    yaw: SPAWN.yaw,
    lift: 3,
    pitch: -0.55,
    before(loam, x, y, z) {
      // A trench three wide dug from the water back past the player, under the sea's level
      for (let along = -4; along < 40; along++) {
        const [ax, az] = [Math.floor(x + 0.5 + AHEAD_X * along), Math.floor(z + 0.5 + AHEAD_Z * along)];
        if (loam.blocks.ground(ax, az) < SEA - 3) break;
        for (let side = -1; side <= 1; side++) {
          const [cx, cz] = [Math.floor(x + 0.5 + AHEAD_X * along - AHEAD_Z * side), Math.floor(z + 0.5 + AHEAD_Z * along + AHEAD_X * side)];
          for (let dy = SEA - 3; dy <= y + 4; dy++) loam.put(cx, dy, cz, Kind.air);
        }
      }
    },
    wait: 12,
  },
  {
    name: 'lava-shore',
    hour: GOLDEN,
    at: BANK,
    yaw: SPAWN.yaw + 0.3,
    lift: 8,
    pitch: -0.45,
    before(loam, x, _y, z) {
      // Lava welling on the bank a few cells from the water, running down into it
      loam.fluid.pour(x + AHEAD_X * 9, z + AHEAD_Z * 9, { lava: 3, reach: 1.5, seconds: 8 });
    },
    wait: 6,
  },
  {
    name: 'lava-night',
    hour: NIGHT,
    at: BANK,
    yaw: SPAWN.yaw + 0.3,
    lift: 8,
    pitch: -0.45,
    before(loam, x, _y, z) {
      loam.fluid.pour(x + AHEAD_X * 9, z + AHEAD_Z * 9, { lava: 3, reach: 1.5, seconds: 8 });
    },
    wait: 8,
  },
  // Into the volcano's crater from its wall, the vent's lava spread over the floor
  { name: 'vent', hour: GOLDEN, at: [CRATER[0] + 45, CRATER[1]], lift: 6, yaw: Math.PI / 2, pitch: -0.35, wait: 12 },
  { name: 'vent-night', hour: NIGHT, at: [CRATER[0] + 45, CRATER[1]], lift: 6, yaw: Math.PI / 2, pitch: -0.35, wait: 12 },
  {
    // A charge blasted into the volcano's flank, lava welling out of the hole and down the slope
    name: 'flank',
    hour: 17,
    at: [CRATER[0] + 150, CRATER[1]],
    lift: 14,
    yaw: Math.PI / 2,
    pitch: -0.2,
    before(loam, x, _y, z) {
      const [bx, bz] = [x - 26, z];
      loam.blast([bx + 0.5, loam.blocks.ground(bx, bz), bz + 0.5], 6);
    },
    wait: 8,
  },
  {
    // The same flow half a minute on: stalled, crusted from its edges and setting into rock
    name: 'flank-cooled',
    hour: 17,
    at: [CRATER[0] + 150, CRATER[1]],
    lift: 14,
    yaw: Math.PI / 2,
    pitch: -0.2,
    before(loam, x, _y, z) {
      const [bx, bz] = [x - 26, z];
      loam.blast([bx + 0.5, loam.blocks.ground(bx, bz), bz + 0.5], 6);
    },
    wait: 35,
  },
  {
    // Down in a big crater blasted into the flank twenty cells uphill, looking up its far wall:
    // the rock it undercuts and the slope past the hand-over stand whole, no sky through them
    name: 'bowl',
    hour: NOON,
    at: [CRATER[0] + 170, CRATER[1]],
    lift: 2,
    yaw: Math.PI / 2,
    pitch: 0.35,
    before(loam, x, _y, z) {
      const [bx, bz] = [x - 20, z];
      loam.blocks.stamp(crater([bx + 0.5, loam.blocks.ground(bx, bz), bz + 0.5], 48, 1, HEAVY));
    },
    wait: 6,
  },
  {
    // Water poured on the flank above, falling down its terraces
    name: 'falls',
    hour: 16,
    at: [CRATER[0] + 150, CRATER[1]],
    lift: 14,
    yaw: Math.PI / 2,
    pitch: -0.2,
    before(loam, x, _y, z) {
      loam.fluid.pour(x - 30, z, { water: 12, reach: 1.5, seconds: 20 });
    },
    wait: 10,
  },
  {
    name: 'waterfall',
    hour: 16,
    lift: 4,
    yaw: SPAWN.yaw + Math.PI,
    pitch: -0.12,
    before(loam, x, y, z) {
      // Inland, away from the sea: a wall of stone nine high ahead, a pool dug at its foot, and
      // water poured on its top
      const at = (along: number, side: number) =>
        [Math.floor(x + 0.5 - AHEAD_X * along + AHEAD_Z * side), Math.floor(z + 0.5 - AHEAD_Z * along - AHEAD_X * side)] as const;
      for (let along = 13; along <= 25; along++) {
        for (let side = -5; side <= 5; side++) {
          const [cx, cz] = at(along, side);
          if (along >= 22 && Math.abs(side) <= 3) for (let dy = y - 2; dy <= y + 9; dy++) loam.put(cx, dy, cz, Kind.stone);
          else if (along < 22 && Math.abs(side) <= 4) for (let dy = y - 2; dy <= y + 3; dy++) loam.put(cx, dy, cz, Kind.air);
        }
      }
      const [px, pz] = at(23, 0);
      loam.fluid.pour(px, pz, { water: 7, reach: 1.5, seconds: 30 });
    },
    wait: 12,
  },
  {
    name: 'lamps',
    hour: NIGHT,
    lift: 1,
    pitch: -0.2,
    before(loam, x, y, z) {
      const [ax, az] = [x - 7, z - 5];
      const at = loam.blocks.ground(ax, az);
      loam.put(ax, at, az, Kind.wood);
      loam.put(ax, at + 1, az, Kind.lamp);
      loam.put(ax - 4, loam.blocks.ground(ax - 4, az + 5), az + 5, Kind.lamp);
      const knoll = loam.creatures.actors[0]!;
      Object.assign(knoll, { x: ax + 1.5, y: loam.blocks.ground(ax + 1, az + 2), z: az + 2.5 });
    },
  },
  {
    name: 'gliding',
    hour: GOLDEN,
    lift: 70,
    yaw: SPAWN.yaw + 0.5,
    pitch: -0.28,
    before(loam) {
      const [dx, dy, dz] = facing(loam.player.yaw, loam.player.pitch);
      loam.player.openWings([dx * 48, dy * 48, dz * 48]);
    },
  },
  {
    name: 'canyon',
    hour: 16,
    at: CANYON,
    lift: 22,
    yaw: -2.356,
    pitch: -0.08,
    before(loam) {
      const [dx, dy, dz] = facing(loam.player.yaw, loam.player.pitch);
      loam.player.openWings([dx * 40, dy * 40, dz * 40]);
    },
  },
  {
    name: 'surge',
    hour: GOLDEN,
    at: [3755, -2787],
    lift: 30,
    yaw: Math.atan2(-0.6, -0.8),
    pitch: -0.05,
    before(loam) {
      // On wings short of the wisp on the ridge above the start, which they catch a moment before
      // the picture
      const { player } = loam;
      const [wisp] = loam.wisps
        .around(player.position)
        .sort((a, b) => Math.hypot(a[0] - 3773, a[2] + 2763) - Math.hypot(b[0] - 3773, b[2] + 2763));
      player.position.splice(0, 3, wisp![0] - 0.6 * 31, wisp![1] - 0.9, wisp![2] - 0.8 * 31);
      player.openWings([0.6 * 36, 0, 0.8 * 36]);
    },
    wait: 0.35,
  },
  { name: 'horizon', hour: 17, at: LOOKOUT, lift: 350, yaw: 2.2, pitch: -0.2 },
  { name: 'range', hour: GOLDEN, lift: 2, pitch: 0.06 },
  // High over the range's flanks towards its summit, its slopes reaching off to the horizon
  { name: 'ridges', hour: 17.3, at: [2600, -6200], lift: 600, yaw: -0.6, pitch: -0.22 },
  { name: 'summit', hour: 16, at: SUMMIT, lift: 6, yaw: HOMEWARD, pitch: -0.25 },
  // From the summit towards the moon
  { name: 'moonlit', hour: NIGHT, at: SUMMIT, lift: 4, yaw: MOONWARD, pitch: Math.min(Math.asin(MOON.y) - 0.3, 0.6) },
  // Gliding over the lakes at dusk, looking down along a chain of them toward the low sun's side
  { name: 'dusk-lakes', hour: 18.4, at: LOOKOUT, lift: 450, yaw: 4.71, pitch: -0.5 },
  {
    name: 'glide',
    hour: 16.5,
    at: SUMMIT,
    lift: 40,
    yaw: HOMEWARD,
    pitch: -0.35,
    before(loam) {
      // Off the summit on wings, homeward over the lake
      loam.player.openWings([-Math.sin(HOMEWARD) * 30, 0, -Math.cos(HOMEWARD) * 30]);
    },
    wait: 1,
  },
  // The range's shadow over the lowland at sunset, the lakes beyond it still lit
  { name: 'long-shadow', hour: 18.2, at: [5200, -2600], lift: 350, yaw: 0.6, pitch: -0.3 },
  { name: 'far-horizon', hour: GOLDEN, lift: 1500, pitch: -0.12 },
  // The countries of the lowland from high over each: the inland sea and its islands, a volcanic
  // field, the red canyon country and the deep forest
  { name: 'inland-sea', hour: 14, at: [-1500, 2500], lift: 2000, yaw: Math.PI, pitch: -0.3 },
  { name: 'volcanic-field', hour: 14, at: [2000, -500], lift: 1800, yaw: Math.PI, pitch: -0.35 },
  { name: 'canyon-country', hour: 16, at: [6168, 1000], lift: 1500, yaw: Math.PI, pitch: -0.35 },
  { name: 'forest', hour: 14, at: [0, -4000], lift: 1500, yaw: 0, pitch: -0.3 },
  /** Standing in the wood, looking 30° down, and standing on open ground looking at one's feet. */
  { name: 'wood-floor', hour: 14, at: [-20, -4004], lift: 0, yaw: 0, pitch: -Math.PI / 6 },
  { name: 'feet', hour: NOON, lift: 0, pitch: -1.4 },
  // A ridge's shadow across the valley as the sun sets, the far land still lit
  { name: 'valley-shadow', hour: 18.05, lift: 120, yaw: 2.6, pitch: -0.3 },
  // Long shadows of trees over the meadow, where the first cascade gives way to the second
  { name: 'cascade-edge', hour: 17.3, lift: 6, yaw: SPAWN.yaw + 0.6, pitch: -0.3, crop: [0.5, 0.47] },
  {
    name: 'knoll-day',
    hour: 15,
    lift: 0,
    pitch: -0.3,
    at: [HOME_X + 30, HOME_Z + 4],
    before: (loam, x, _y, z) => knollsAhead(loam, x, z, [3.4, 1.4]),
    wait: 0.5,
    crop: [0.68, 0.68],
  },
  {
    name: 'knoll-night',
    hour: 22.5,
    lift: 0,
    pitch: -0.32,
    before(loam, x, _y, z) {
      knollsAhead(loam, x, z, [2.6, 0.4]);
      loam.day.hour = 22.5;
    },
    wait: 2.3,
  },
  // The Cinderknolls about the meadow by night, seen from a way off
  {
    name: 'knolls-night',
    hour: 22.5,
    lift: 2,
    pitch: -0.12,
    before(loam, x, _y, z) {
      knollsAhead(loam, x, z, [14, -4], [19, 5], [25, -9], [31, 3]);
      loam.day.hour = 22.5;
    },
    wait: 2.3,
  },
  // Light shafts through the trees towards the setting sun
  { name: 'shafts', hour: 17.6, lift: 1, yaw: SUNWARD, pitch: Math.asin(SUN.y) * 0.7, wait: 0.5 },
  // Standing in the grass, looking straight down and half way down
  { name: 'look-down', hour: GOLDEN, pitch: -1.55 },
  { name: 'look-slant', hour: NOON, pitch: -0.79 },
  { name: 'levels', hour: NOON, lift: 30, pitch: -0.3, before: (loam) => loam.toggleLevels() },
];

/** Puts the eye where a standing player's would be `lift` over ground at `ground`, whatever the body's height. */
export function hover(player: Player, ground: number, lift: number) {
  player.position[1] = ground + lift + EYE - (player.eye[1] - player.position[1]);
}

/** Puts each Cinderknoll on the ground at a spot `ahead` cells along the view and `side` across it, those without one far off. */
export function knollsAhead(loam: Loam, x: number, z: number, ...spots: [ahead: number, side: number][]) {
  const [dx, , dz] = facing(loam.player.yaw, 0);
  loam.creatures.actors.forEach((knoll, n) => {
    const [ahead, side] = spots[n] ?? [0, 400 + n * 3];
    const [at, bt] = [Math.floor(x + dx * ahead - dz * side) + 0.5, Math.floor(z + dz * ahead + dx * side) + 0.5];
    Object.assign(knoll, { x: at, y: loam.blocks.ground(Math.floor(at), Math.floor(bt)), z: bt, angle: Math.atan2(-dz, -dx), heading: Math.atan2(-dz, -dx) });
  });
}
