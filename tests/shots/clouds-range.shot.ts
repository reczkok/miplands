import { it } from 'vitest';
import { BASE_Y, CUBE } from '../../src/render/clouds.ts';
import { facing } from '../../src/sim/player.ts';
import { FOV, SPAWN } from '../../src/app/scene.ts';
import { HOURS, towards } from '../../src/render/sky.ts';
import { heaps } from '../heaps.ts';
import { place, savePng, stage } from '../shoot.ts';

/**
 * The cloud field's reach and its levels' hand-overs at 2560×1440, into
 * shots/generated/clouds-range/`<run>`/:
 *
 * - `cross` flies 1,500 cells straight over the field at 500 cells a second, saving each
 *   hand-over's 1:1 crops every half second one under another, and prints how much each band
 *   round a hand-over's distance changes a frame, so a level's switch stands out if it pops.
 * - `heap-golden` and `heap-noon` fly straight through the biggest heap near the start at its
 *   middle's height, saving every fifth 1:1 frame and printing how much each frame changes, its
 *   mean brightness's step and how deep in the cloud the eye is.
 *
 * `RUNS` picks some.
 */
const [, NOON, GOLDEN] = HOURS;
const [WIDTH, HEIGHT] = [2560, 1440];
const [ex, , ez] = SPAWN.position;
const [ax, , az] = facing(SPAWN.yaw, 0);
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** The cross flight's height and pitch, and the height of the clouds' tops it looks over. */
const CROSS = { height: 1000, pitch: -0.04, clouds: BASE_Y + 6 * CUBE };
/** The hand-overs, by distance: the cubes to the fine level, the fine columns growing into the coarse ones and the coarse level taking over, the sun's baked depth giving way to a marched one, and the haze's edge band. */
const HANDOVERS = [
  { name: 'cubes', distance: 2000 },
  { name: 'morph', distance: 5600 },
  { name: 'coarse', distance: 6400 },
  { name: 'baked', distance: 7400 },
  { name: 'edge', distance: 13300 },
];
const focal = HEIGHT / 2 / Math.tan(FOV / 2);
/** The row of the picture where the clouds' tops lie `distance` cells off, from the cross flight. */
const rowAt = (distance: number) =>
  Math.round(HEIGHT / 2 + focal * Math.tan(Math.atan((CROSS.height - CROSS.clouds) / distance) + CROSS.pitch));
const STRIP = { top: rowAt(16000) - 40, bottom: rowAt(1600) + 40, left: 640, width: 1280 };
/** The rows of each hand-over's 1:1 crop. */
const CROP = 48;

function region(pixels: Uint8Array, left: number, top: number, width: number, height: number) {
  const out = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row++) {
    const from = ((top + row) * WIDTH + left) * 4;
    out.set(pixels.subarray(from, from + width * 4), row * width * 4);
  }
  return out;
}

/** The share of pixels that change by more than `threshold` between two frames, in rows `from` to `to` of a region `width` wide. */
function changed(a: Uint8Array, b: Uint8Array, width: number, from = 0, to = a.length / 4 / width, threshold = 24) {
  let count = 0;
  for (let at = from * width * 4; at < to * width * 4; at += 4) {
    if (Math.max(Math.abs(a[at]! - b[at]!), Math.abs(a[at + 1]! - b[at + 1]!), Math.abs(a[at + 2]! - b[at + 2]!)) > threshold) count++;
  }
  return count / ((to - from) * width);
}

const brightness = (pixels: Uint8Array) => {
  let sum = 0;
  for (let at = 0; at < pixels.length; at += 4) sum += 0.2126 * pixels[at]! + 0.7152 * pixels[at + 1]! + 0.0722 * pixels[at + 2]!;
  return sum / (pixels.length / 4);
};
const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;
const percent = (value: number) => `${(value * 100).toFixed(2)}%`;
/** The frames that change most over the frames round them. */
const spikes = (changes: number[]) =>
  changes
    .map((change, n) => ({ n: n + 1, change, over: change - mean(changes.slice(Math.max(0, n - 4), n + 5)) }))
    .sort((a, b) => b.over - a.over)
    .slice(0, 3)
    .map(({ n, change, over }) => `#${n} ${percent(change)} (+${percent(over)})`)
    .join(', ');

async function cross() {
  const frames = 90;
  const eye = (t: number) => [ex + ax * mix(-750, 750, t), CROSS.height, ez + az * mix(-750, 750, t)] as const;
  const shot = await stage(WIDTH, HEIGHT, { aim: false, clouds: true });
  try {
    shot.scene.freezeHour();
    const [x, y, z] = eye(0);
    await place(shot, { name: 'cross', hour: GOLDEN, at: [x, z], height: y, yaw: SPAWN.yaw, pitch: CROSS.pitch });
    const { player } = shot.scene;
    const bands = HANDOVERS.map((handover) => ({ ...handover, row: rowAt(handover.distance) - STRIP.top, changes: [] as number[] }));
    const all: number[] = [];
    let last: Uint8Array | undefined;
    let most = [0, 0];
    const crops = bands.map(() => [] as Uint8Array[]);
    for (let n = 0; n < frames; n++) {
      player.velocity.fill(0);
      player.position.splice(0, 3, ...eye(n / (frames - 1)));
      player.face(SPAWN.yaw, CROSS.pitch);
      await shot.run(1, 1 / 30);
      const strip = region(await shot.pixels(), STRIP.left, STRIP.top, STRIP.width, STRIP.bottom - STRIP.top);
      if (n % 15 === 0)
        bands.forEach((band, k) =>
          crops[k]!.push(strip.slice((band.row - CROP / 2) * STRIP.width * 4, (band.row + CROP / 2) * STRIP.width * 4)),
        );
      if (last) {
        all.push(changed(last, strip, STRIP.width));
        for (const band of bands) band.changes.push(changed(last, strip, STRIP.width, Math.max(0, band.row - 10), band.row + 10));
      }
      last = strip;
      most = most.map((count, level) => Math.max(count, shot.scene.banks!.farCount[level]!));
    }
    process.stderr.write(
      `\ncross: rows ${STRIP.top}–${STRIP.bottom}, change a frame mean ${percent(mean(all))}, largest over its neighbours ${spikes(all)}; most far columns listed ${most.join(' / ')}\n`,
    );
    for (const band of bands) {
      process.stderr.write(
        `  ${band.name} (${band.distance} cells, row ${band.row + STRIP.top}): mean ${percent(mean(band.changes))}, max ${percent(Math.max(...band.changes))}, largest over its neighbours ${spikes(band.changes)}\n`,
      );
    }
    // Each hand-over's band as the flight goes on, a 1:1 crop every half second, one under another
    bands.forEach((band, k) => {
      const sheet = new Uint8Array(crops[k]!.reduce((sum, crop) => sum + crop.length, 0));
      crops[k]!.reduce((at, crop) => (sheet.set(crop, at), at + crop.length), 0);
      savePng(`clouds-range/cross/${band.name}`, STRIP.width, CROP * crops[k]!.length, sheet);
    });
  } finally {
    shot.destroy();
  }
}

async function heap(name: string, hour: number) {
  const frames = 150;
  const shot = await stage(WIDTH, HEIGHT, { aim: false, clouds: true });
  try {
    shot.scene.freezeHour();
    await place(shot, { name, hour, at: [ex, ez], height: 900, yaw: SPAWN.yaw, pitch: 0 });
    const { banks, player } = shot.scene;
    const masks = await banks!.columns.read();
    const [wx, wz] = banks!.drift;
    // The biggest heap ahead, flown through across the low sun at its thickest column's middle
    const found = heaps(masks, [ex + ax * 900 - wx, ez + az * 900 - wz], 900)[0]!;
    const size = Math.sqrt(masks.length);
    const mask = masks[(Math.floor(found.z / CUBE) & (size - 1)) * size + (Math.floor(found.x / CUBE) & (size - 1))]!;
    const height = BASE_Y + ((31 - Math.clz32(mask & -mask) + (32 - Math.clz32(mask))) / 2) * CUBE;
    const sun = towards(GOLDEN);
    const yaw = Math.atan2(-sun.x, -sun.z) + 1.8;
    const [fx, , fz] = facing(yaw, 0);
    const eye = (t: number) => {
      const [dx, dz] = banks!.drift;
      const along = mix(-300, 300, t);
      return [found.x + dx + fx * along, height, found.z + dz + fz * along] as const;
    };
    const [x, , z] = eye(0);
    await place(shot, { name, hour, at: [x, z], height, yaw, pitch: 0 });
    const changes: number[] = [];
    const steps: number[] = [];
    const depths: string[] = [];
    let last: Uint8Array | undefined;
    for (let n = 0; n < frames; n++) {
      player.velocity.fill(0);
      player.position.splice(0, 3, ...eye(n / (frames - 1)));
      player.face(yaw, 0);
      await shot.run(1, 1 / 30);
      const pixels = await shot.pixels();
      if (n % 5 === 0) savePng(`clouds-range/${name}/${String(n).padStart(4, '0')}`, WIDTH, HEIGHT, pixels);
      if (last) {
        changes.push(changed(last, pixels, WIDTH));
        steps.push(Math.abs(brightness(pixels) - brightness(last)));
      }
      last = pixels;
      depths.push(`${n}:${banks!.inside.toFixed(0)}/${banks!.veiled.toFixed(2)}/${(steps.at(-1) ?? 0).toFixed(1)}`);
    }
    process.stderr.write(
      `\n${name}: heap at ${found.x.toFixed(0)},${found.z.toFixed(0)} height ${height}, change a frame mean ${percent(mean(changes))} max ${percent(Math.max(...changes))}, largest over its neighbours ${spikes(changes)}; ` +
        `brightness step mean ${mean(steps).toFixed(2)} max ${Math.max(...steps).toFixed(2)} of 255\n  depth/veil/brightness step by frame ${depths.filter((_, n) => n % 3 === 0).join(' ')}\n`,
    );
  } finally {
    shot.destroy();
  }
}

it('films the cloud field reaching out and a flight through a heap', async () => {
  const only = process.env.RUNS?.split(',');
  const runs: [string, () => Promise<void>][] = [
    ['cross', cross],
    ['heap-golden', () => heap('heap-golden', GOLDEN)],
    ['heap-noon', () => heap('heap-noon', NOON)],
  ];
  for (const [name, run] of runs) if (!only || only.includes(name)) await run();
}, 3_600_000);
