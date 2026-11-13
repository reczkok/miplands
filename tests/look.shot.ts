import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { Kind, SEA } from '../src/cells.ts';
import * as playerOf from '../src/player.ts';
import { SPAWN, type Loam } from '../src/scene.ts';
import { HOURS, towards } from '../src/sky.ts';
import { hover, knollAhead, savePng, stage } from './shoot.ts';

const [DAWN, NOON, GOLDEN, NIGHT] = HOURS;
const WIDTH = Number(process.env.WIDTH ?? 2560);
const HEIGHT = (WIDTH * 9) / 16;
/** The size of a frame on the contact sheet, and of a crop at 1:1. */
const FRAME = [760, 428] as const;

interface View {
  name: string;
  hour: number;
  /** Where to stand, `lift` above the ground, and where to look. Default the start. */
  at?: readonly [x: number, z: number];
  lift?: number;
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
const [AHEAD_X, , AHEAD_Z] = playerOf.facing(SPAWN.yaw, 0);
/** A place by the water ahead of the start, and a bank a little above the sea. */
const SHORE = [HOME_X + AHEAD_X * 16, HOME_Z + AHEAD_Z * 16] as const;
const BANK = [HOME_X + AHEAD_X * 10, HOME_Z + AHEAD_Z * 10] as const;
/** A dry canyon south-west of the start, running north-east between walls a hundred cells high. */
const CANYON = [1793, -3427] as const;
/** The floor of the crater of the volcano west of the start. */
const CRATER = [3198, -2780] as const;
/** High over the lakes, looking out across the ranges. */
const LOOKOUT = [3900, -3300] as const;

/** Towards the low sun at golden hour, through the trees behind the start. */
const SUN = towards(17.6);
const SUNWARD = Math.atan2(-SUN.x, -SUN.z);

const VIEWS: View[] = [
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
      loam.fluid.pour(x + AHEAD_X * 9, z + AHEAD_Z * 9, { lava: 6, reach: 1.5, seconds: 6 });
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
      loam.fluid.pour(x + AHEAD_X * 9, z + AHEAD_Z * 9, { lava: 6, reach: 1.5, seconds: 6 });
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
      const [dx, dy, dz] = playerOf.facing(loam.player.yaw, loam.player.pitch);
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
      const [dx, dy, dz] = playerOf.facing(loam.player.yaw, loam.player.pitch);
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
    before: (loam, x, _y, z) => knollAhead(loam, x, z, 3.4, 1.4),
    wait: 0.5,
    crop: [0.68, 0.68],
  },
  {
    name: 'knoll-night',
    hour: 22.5,
    lift: 0,
    pitch: -0.32,
    before(loam, x, _y, z) {
      knollAhead(loam, x, z, 2.6, 0.4);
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

/** The corner of the `FRAME` window with the most contrast between neighbouring pixels. */
function busiest(pixels: Uint8Array) {
  const step = 8;
  const [columns, rows] = [Math.floor(WIDTH / step), Math.floor(HEIGHT / step)];
  const busy = new Float64Array((columns + 1) * (rows + 1));
  const light = (x: number, y: number) => pixels[(y * WIDTH + x) * 4]! + pixels[(y * WIDTH + x) * 4 + 1]!;
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      let sum = 0;
      for (let y = row * step; y < row * step + step - 1; y++) {
        for (let x = column * step; x < column * step + step - 1; x++) {
          sum += Math.abs(light(x, y) - light(x + 1, y)) + Math.abs(light(x, y) - light(x, y + 1));
        }
      }
      // A summed table, so any window's total is four reads
      const at = (row + 1) * (columns + 1) + column + 1;
      busy[at] = sum + busy[at - 1]! + busy[at - columns - 1]! - busy[at - columns - 2]!;
    }
  }
  const [wide, tall] = [FRAME[0] / step, Math.floor(FRAME[1] / step)];
  let best = [0, 0, -1];
  for (let row = 0; row + tall <= rows; row++) {
    for (let column = 0; column + wide <= columns; column++) {
      const corner = (r: number, c: number) => busy[r * (columns + 1) + c]!;
      const total =
        corner(row + tall, column + wide) - corner(row, column + wide) - corner(row + tall, column) + corner(row, column);
      if (total > best[2]!) best = [column * step, row * step, total];
    }
  }
  return best as [x: number, y: number, total: number];
}

function crop(pixels: Uint8Array, x: number, y: number) {
  const out = new Uint8Array(FRAME[0] * FRAME[1] * 4);
  for (let row = 0; row < FRAME[1]; row++) {
    const from = ((y + row) * WIDTH + x) * 4;
    out.set(pixels.subarray(from, from + FRAME[0] * 4), row * FRAME[0] * 4);
  }
  return out;
}

/** The picture at the size of a contact sheet's frame, each pixel the mean of those it covers. */
function shrink(pixels: Uint8Array) {
  const out = new Uint8Array(FRAME[0] * FRAME[1] * 4);
  for (let y = 0; y < FRAME[1]; y++) {
    for (let x = 0; x < FRAME[0]; x++) {
      const [x0, x1] = [Math.floor((x * WIDTH) / FRAME[0]), Math.ceil(((x + 1) * WIDTH) / FRAME[0])];
      const [y0, y1] = [Math.floor((y * HEIGHT) / FRAME[1]), Math.ceil(((y + 1) * HEIGHT) / FRAME[1])];
      for (let channel = 0; channel < 4; channel++) {
        let sum = 0;
        for (let sy = y0; sy < y1; sy++) for (let sx = x0; sx < x1; sx++) sum += pixels[(sy * WIDTH + sx) * 4 + channel]!;
        out[(y * FRAME[0] + x) * 4 + channel] = sum / ((x1 - x0) * (y1 - y0));
      }
    }
  }
  return out;
}

/**
 * The look checkpoint: a still of every view under `shots/`, beside each a 1:1 crop of its busiest
 * region, and a contact sheet of them all. `ONLY=vista,pit` takes some, `WIDTH=1280` smaller ones,
 * and `SPOTS='x,z,yaw,pitch,lift,hour;…'` other places.
 */
it('takes the stills', async () => {
  const only = process.env.ONLY?.split(',');
  const spots = (process.env.SPOTS?.split(';') ?? []).map((spot): View => {
    const [x, z, yaw, pitch, lift, hour] = spot.split(',').map(Number);
    return { name: `spot-${x}-${z}`, hour: hour ?? GOLDEN, at: [x!, z!], yaw, pitch, lift };
  });
  const views = spots.length ? spots : VIEWS.filter((view) => !only || only.includes(view.name));
  const frames: Uint8Array[] = [];
  const notes: string[] = [];

  for (const view of views) {
    const shot = await stage(WIDTH, HEIGHT);
    const { loam } = shot;
    const { player, blocks } = loam;
    loam.day.hour = view.hour;
    const [x, z] = (view.at ?? [SPAWN.position[0], SPAWN.position[2]]).map(Math.floor) as [number, number];
    player.toggleFlying();
    player.position.splice(0, 3, x + 0.5, 100, z + 0.5);
    player.face(view.yaw ?? SPAWN.yaw, view.pitch ?? SPAWN.pitch);
    for (let n = 0; n < 150 && !(blocks.ready && blocks.ground(x, z) > 0); n++) await shot.run(1);
    // The scene sets the player on the ground in the frame after the land arrives
    await shot.run(1);
    const ground = blocks.ground(x, z);
    hover(player, ground, view.lift ?? 0);
    view.before?.(loam, x, ground - 1, z);
    await shot.run(Math.round((view.wait ?? 0.2) * 30), 1 / 30);
    loam.settle();
    await shot.run(40, 1 / 60);

    const pixels = await shot.pixels();
    savePng(view.name, WIDTH, HEIGHT, pixels);
    notes.push(`${view.name}: ${JSON.stringify(loam.stats())} at ${player.position.map(Math.round).join(',')}`);
    if (WIDTH >= 1600) {
      const [cx, cy] = view.crop
        ? [Math.round(view.crop[0] * WIDTH - FRAME[0] / 2), Math.round(view.crop[1] * HEIGHT - FRAME[1] / 2)]
        : busiest(pixels);
      const detail = crop(pixels, cx, cy);
      savePng(`${view.name}-crop`, FRAME[0], FRAME[1], detail);
      frames.push(shrink(pixels), detail);
    } else {
      frames.push(shrink(pixels));
    }
    shot.destroy();
  }

  const columns = Math.min(frames.length, 4);
  const rows = Math.ceil(frames.length / columns);
  const sheet = new Uint8Array(columns * FRAME[0] * rows * FRAME[1] * 4).fill(255);
  frames.forEach((frame, n) => {
    const [left, top] = [(n % columns) * FRAME[0], Math.floor(n / columns) * FRAME[1]];
    for (let row = 0; row < FRAME[1]; row++) {
      const line = frame.subarray(row * FRAME[0] * 4, (row + 1) * FRAME[0] * 4);
      sheet.set(line, ((top + row) * columns * FRAME[0] + left) * 4);
    }
  });
  savePng(only || spots.length ? 'sheet-some' : 'sheet', columns * FRAME[0], rows * FRAME[1], sheet);
  writeFileSync('shots/look.txt', notes.join('\n'));
}, 600_000);
