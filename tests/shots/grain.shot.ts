import { appendFileSync, readFileSync } from 'node:fs';
import { it } from 'vitest';
import type { Session } from '../../src/app/session.ts';
import { SPAWN, UPSCALE, type Scene } from '../../src/app/scene.ts';
import { facing } from '../../src/sim/player.ts';
import { Kind, SEA, VOLUME } from '../../src/world/cells.ts';
import { towards } from '../../src/render/sky.ts';
import type { View } from '../../src/app/views.ts';
import { replay, rowsOf } from '../replay.ts';
import { outputPath, place, savePng, stage } from '../shoot.ts';

/**
 * The water's grain as the game shows it, TAA on and the world drawn `UPSCALE` smaller: per view,
 * over a crop of water, how far a pixel's brightness stands from its neighbours' (spatial grain)
 * and how far it moves from one frame to the next with the eye held (shimmer), in 255ths.
 * `LABEL` names the control the run's source carries, `OUT` the folder; `MOVE=1` flies the eye
 * over the water at 45 cells a second and reports the spatial grain alone.
 * `SESSION=<file>` instead replays a recording at its full page size (`SCALE` shrinks it) and
 * holds its last eye and hour, over a `SIDE`-pixel crop centred at `SPOT`, as shares of the
 * picture, its middle by default, saved 1:1 with a pair of frames' change and the mean change,
 * amplified 16 times. Only running water counts: the run reads the water under the middle of the
 * picture each frame, reports how fast it runs beside the grain, and is invalid where it stood.
 * `UNTIL` ends the recording that many seconds in, the eye still held where it ends, so water a
 * recorded blast let in still runs; `POUR=<cells a second>` keeps water pouring `AHEAD` cells in
 * front of the eye, 3 by default. `WARM` frames, 30 by default, run before the measured ones.
 * `WATER` sets the Water step, `NOTAA=1` and `NOUPSCALE=1` turn TAA and the upscale off,
 * `NOSHAFTS=1` leaves the water's shafts out and `FULL=1` saves the whole last picture too.
 * `COST=1` stops the water as it runs and times frames back to back instead, the GPU kept busy.
 * `RIVER=1` measures, or times, a spring's water running down to the sea at the recording's hour
 * and size instead, near, filling the picture, and from about 16 and 45 cells off, `VIEWS` some of them.
 */
const [WIDTH, HEIGHT] = [1280, 720];
const CROP = 192;
const FRAMES = 60;
const OUT = process.env.OUT ?? 'grain';
const LABEL = process.env.LABEL ?? 'base';
const ONLY = process.env.VIEWS?.split(',');
const LAKE = [3900, -3300] as const;

interface Spot extends View {
  /** The crop's centre, as shares of the picture. */
  crop: readonly [number, number];
}

const [AHEAD_X, , AHEAD_Z] = facing(SPAWN.yaw, 0);
/** Well out over the water ahead of the start. */
const OUTSIDE = [SPAWN.position[0] + AHEAD_X * 60, SPAWN.position[2] + AHEAD_Z * 60] as const;
const SUN = towards(17.3);
const SUNWARD = Math.atan2(-SUN.x, -SUN.z);

const SPOTS: Spot[] = [
  { name: 'near-day', hour: 13, at: OUTSIDE, height: SEA + 4, yaw: SPAWN.yaw, pitch: -0.4, crop: [0.5, 0.7] },
  { name: 'near-golden', hour: 17.3, at: OUTSIDE, height: SEA + 4, yaw: SPAWN.yaw, pitch: -0.4, crop: [0.5, 0.7] },
  { name: 'far-day', hour: 13, lift: 30, yaw: SPAWN.yaw, pitch: -0.08, crop: [0.5, 0.6] },
  { name: 'far-golden', hour: 17.3, lift: 30, yaw: SPAWN.yaw, pitch: -0.08, crop: [0.5, 0.6] },
  { name: 'sunward-golden', hour: 17.3, at: OUTSIDE, height: SEA + 12, yaw: SUNWARD, pitch: -0.2, crop: [0.5, 0.7] },
  { name: 'shade-golden', hour: 17.3, at: [3670, -2894], lift: 8, yaw: 0.85, pitch: -0.5, crop: [0.5, 0.6] },
  { name: 'shade-day', hour: 13, at: [3670, -2894], lift: 8, yaw: 0.85, pitch: -0.5, crop: [0.5, 0.6] },
  { name: 'lakes-golden', hour: 17.3, at: LAKE, lift: 60, yaw: SPAWN.yaw, pitch: -0.35, crop: [0.5, 0.6] },
];

/** Brightness of a pixel, 0–255. */
const luma = (p: Uint8Array, at: number) => 0.2126 * p[at]! + 0.7152 * p[at + 1]! + 0.0722 * p[at + 2]!;

function cropOf(pixels: Uint8Array, [cx, cy]: readonly [number, number], side = CROP, width = WIDTH, height = HEIGHT) {
  const x0 = Math.round(cx * width - side / 2);
  const y0 = Math.round(cy * height - side / 2);
  const out = new Uint8Array(side * side * 4);
  for (let y = 0; y < side; y++) out.set(pixels.subarray(((y0 + y) * width + x0) * 4, ((y0 + y) * width + x0 + side) * 4), y * side * 4);
  return out;
}

/** The mean distance of each pixel's brightness from its eight neighbours' mean. */
function grainOf(crop: Uint8Array, side = CROP) {
  let sum = 0;
  for (let y = 1; y < side - 1; y++) {
    for (let x = 1; x < side - 1; x++) {
      let around = 0;
      for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) if (ox || oy) around += luma(crop, ((y + oy) * side + x + ox) * 4);
      sum += Math.abs(luma(crop, (y * side + x) * 4) - around / 8);
    }
  }
  return sum / (side - 2) ** 2;
}

/** Each pixel's change in brightness between two crops, amplified 16 times, in red over the first darkened. */
function changeMap(a: Uint8Array, change: (at: number) => number) {
  const map = new Uint8Array(a.length);
  for (let at = 0; at < a.length / 4; at++)
    map.set([Math.min(255, change(at) * 16), a[at * 4 + 1]! >> 3, a[at * 4 + 2]! >> 3, 255], at * 4);
  return map;
}

function shimmerOf(a: Uint8Array, b: Uint8Array) {
  let sum = 0;
  for (let at = 0; at < a.length; at += 4) sum += Math.abs(luma(a, at) - luma(b, at));
  return sum / (a.length / 4);
}

/**
 * The water in the columns within 2 of `x, z`, read from the GPU: per column its depth, how fast
 * it runs and the most it flows out a side, in cells a second.
 */
async function waterNear(scene: Scene, x: number, z: number) {
  const { columns } = await scene.fluid.cells.read();
  const near: { water: number; runs: number; out: number }[] = [];
  for (let cz = Math.floor(z) - 2; cz <= Math.floor(z) + 2; cz++) {
    for (let cx = Math.floor(x) - 2; cx <= Math.floor(x) + 2; cx++) {
      const cell = columns[(((cz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((cx % VOLUME) + VOLUME) % VOLUME)]!;
      if (cell.owner.x !== cx || cell.owner.y !== cz) continue;
      const out = cell.waterOut;
      near.push({ water: cell.water, runs: Math.hypot(cell.drift.x, cell.drift.y), out: Math.max(out.x, out.y, out.z, out.w) });
    }
  }
  return near;
}

/** Water whose columns under the crop all run slower than this, in cells a second, the speed it starts to whiten from, is still, and its run is not measured. */
const STILL = 1.2;

type Shot = Awaited<ReturnType<typeof stage>>;

/** Times frames back to back, the GPU kept busy; stop the water first so each round draws the same surface. */
async function costOf(shot: Shot, hold: () => void, name: string) {
  for (let n = 0; n < 60; n++) {
    hold();
    await shot.run(1, 1 / 60);
  }
  let busy = 0;
  for (let round = 0; round < 3; round++) busy += (await shot.busy(120)) / 3;
  appendFileSync(outputPath(`${OUT}/cost.txt`), `${name}: busy frame ${busy.toFixed(3)} ms\n`);
}

/**
 * Measures `FRAMES` frames with `hold` placing the eye before each, over a `side`-pixel crop
 * centred at `spot`, and reads the water under it about `target` each frame: a run where it
 * stood is invalid.
 */
async function measureHeld(
  shot: Shot,
  name: string,
  hold: () => void,
  target: readonly [number, number],
  side: number,
  spot: readonly [number, number],
) {
  const { width: w, height: h } = shot.surface;
  let previous = await waterNear(shot.scene, ...target);
  let [changed, runs, out, still] = [0, 0, 0, 0];
  const crops: Uint8Array[] = [];
  let [grain, shimmer] = [0, 0];
  const mean = new Float32Array(side * side);
  for (let n = 0; n < FRAMES; n++) {
    hold();
    await shot.run(1, 1 / 60);
    const full = await shot.pixels();
    if (process.env.FULL && n === FRAMES - 1) savePng(`${OUT}/${name}-full`, w, h, full);
    const crop = cropOf(full, spot, side, w, h);
    grain += grainOf(crop, side) / FRAMES;
    const before = crops.at(-1);
    if (before) {
      let sum = 0;
      for (let at = 0; at < side * side; at++) {
        const delta = Math.abs(luma(crop, at * 4) - luma(before, at * 4));
        sum += delta;
        mean[at]! += delta / (FRAMES - 1);
      }
      shimmer += sum / (side * side) / (FRAMES - 1);
    }
    crops.push(crop);
    if (crops.length > 2) crops.shift();
    const water = await waterNear(shot.scene, ...target);
    const frameRuns = Math.max(0, ...water.map((cell) => cell.runs));
    changed = Math.max(changed, ...water.map((cell, at) => Math.abs(cell.water - (previous[at]?.water ?? cell.water))));
    runs += frameRuns / FRAMES;
    out += Math.max(0, ...water.map((cell) => cell.out)) / FRAMES;
    if (frameRuns < STILL) still++;
    previous = water;
  }
  const [a, b] = crops as [Uint8Array, Uint8Array];
  savePng(`${OUT}/${name}`, side, side, b);
  savePng(
    `${OUT}/${name}-diff16`,
    side,
    side,
    changeMap(a, (at) => Math.abs(luma(b, at * 4) - luma(a, at * 4))),
  );
  savePng(
    `${OUT}/${name}-mean16`,
    side,
    side,
    changeMap(b, (at) => mean[at]!),
  );
  const flow = `flow under the crop, means of the fastest column: runs ${runs.toFixed(2)}, flows out ${out.toFixed(2)} cells/s; depth moves up to ${changed.toFixed(3)} a frame; still ${still}/${FRAMES} frames`;
  const verdict = still > 0 ? 'INVALID, the water under the crop stood still' : `grain ${grain.toFixed(2)}, shimmer ${shimmer.toFixed(2)}`;
  appendFileSync(outputPath(`${OUT}/grain.txt`), `${name}: ${verdict}; ${flow}\n`);
}

/** A hold of the eye at `eye` facing `yaw` and `pitch`. */
function holder(shot: Shot, eye: readonly number[], yaw: number, pitch: number) {
  const { player } = shot.scene;
  return () => {
    player.position.splice(0, 3, ...eye);
    player.velocity.fill(0);
    player.face(yaw, pitch);
  };
}

const SIDE = Number(process.env.SIDE ?? 512);
const SPOT = (process.env.SPOT ?? '0.5,0.5').split(',').map(Number) as [number, number];

it.skipIf(!process.env.SESSION)(
  'measures the water grain of a recording',
  async () => {
    const session = JSON.parse(readFileSync(process.env.SESSION!, 'utf8')) as Session;
    const last = rowsOf(session).at(-1)!;
    if (process.env.UNTIL)
      session.frames = rowsOf(session).filter((row) => row.time - session.start.time <= Number(process.env.UNTIL)).length;
    const { width, height, devicePixelRatio, upscale } = session.start.state.page;
    const scale = Number(process.env.SCALE ?? 1);
    const shot = await stage(Math.round(width * devicePixelRatio * scale), Math.round(height * devicePixelRatio * scale), {
      upscale,
      shafts: !process.env.NOSHAFTS,
    });
    const { scene } = shot;
    if (process.env.WATER) scene.fluid.steps = Number(process.env.WATER);
    for (let n = 0; n < 300 && !scene.blocks.ready; n++) await shot.run(1);
    await replay({ scene, run: (dt) => shot.run(1, dt) }, session);
    if (!!last.flying !== scene.player.flying) scene.player.toggleFlying();
    scene.freezeHour();
    if (process.env.NOTAA) scene.toggleSmooth();
    if (process.env.NOUPSCALE) scene.toggleUpscale();
    const hold = holder(shot, [last.playerX, last.playerY, last.playerZ], last.playerYaw, last.playerPitch);
    if (process.env.POUR) {
      const [ax, , az] = facing(last.playerYaw, 0);
      const ahead = Number(process.env.AHEAD ?? 3);
      scene.fluid.pour(last.eyeX + ax * ahead, last.eyeZ + az * ahead, { water: Number(process.env.POUR), reach: 1.5, seconds: 1e6 });
    }
    for (let n = 0; n < Number(process.env.WARM ?? 30); n++) {
      hold();
      await shot.run(1, 1 / 60);
    }
    const name = `${process.env.TAG ?? 'session'}-${LABEL}`;
    if (process.env.COST) {
      scene.freezeWater();
      await costOf(shot, hold, name);
    } else {
      // Where the middle of the picture meets the sea's level, under which the gate reads the water
      const ray = facing(last.playerYaw, last.playerPitch);
      const along = (last.eyeY - SEA) / Math.max(-ray[1], 1e-3);
      await measureHeld(shot, name, hold, [last.eyeX + ray[0] * along, last.eyeZ + ray[2] * along], SIDE, SPOT);
    }
    shot.destroy();
  },
  3_600_000,
);

/**
 * The river: a trench three cells wide and one deep from the plateau over the spawn's shore down
 * to the sea, its spring at the head, and where the views look, halfway down.
 */
const SPRING = [3814, -2700] as const;
const MOUTH = [3868, -2748] as const;
const RIVER = [(SPRING[0] + MOUTH[0]) / 2, (SPRING[1] + MOUTH[1]) / 2] as const;
const RIVER_VIEWS = [
  // The recording's: an eye a cell and a half over the running water, looking down at it
  { name: 'river-near', lift: 1.6, back: 1, pitch: -0.6 },
  // Running water across the whole picture, looking straight down from two cells over it
  { name: 'river-filled', lift: 2, back: 0.2, pitch: -1.5 },
  // The river from about 16 cells off, two of its streaks' pivots' spacing
  { name: 'river-mid', lift: 8, back: 14, pitch: -0.5 },
  // The river from about 45 cells off
  { name: 'river-far', lift: 25, back: 37, pitch: -0.6 },
];

it.skipIf(!process.env.RIVER)(
  "measures the grain of a river at the recording's hour and size",
  async () => {
    const shot = await stage(3728, 2006, { upscale: UPSCALE });
    const { scene } = shot;
    scene.day.hour = 17.9;
    scene.freezeHour();
    if (!scene.player.flying) scene.player.toggleFlying();
    const yaw = Math.atan2(-(MOUTH[0] - SPRING[0]), -(MOUTH[1] - SPRING[1]));
    const [ax, , az] = facing(yaw, 0);
    let surface = SEA + 2;
    const pose = (view: (typeof RIVER_VIEWS)[number]) =>
      holder(shot, [RIVER[0] - ax * view.back, surface + view.lift, RIVER[1] - az * view.back], yaw, view.pitch);
    const far = pose(RIVER_VIEWS.at(-1)!);
    far();
    for (let n = 0; n < 300 && !(scene.blocks.ready && scene.blocks.ground(...SPRING) > 0); n++) await shot.run(1);
    const length = Math.hypot(MOUTH[0] - SPRING[0], MOUTH[1] - SPRING[1]);
    const dug = new Set<string>();
    for (let along = 0; along <= length; along += 0.5) {
      for (let side = -1; side <= 1; side++) {
        const [x, z] = [Math.floor(SPRING[0] + ax * along - az * side), Math.floor(SPRING[1] + az * along + ax * side)];
        if (dug.has(`${x},${z}`)) continue;
        dug.add(`${x},${z}`);
        const ground = scene.blocks.ground(x, z);
        if (ground > SEA) scene.put(x, ground - 1, z, Kind.air);
      }
    }
    await shot.run(2);
    scene.fluid.pour(SPRING[0], SPRING[1], { water: Number(process.env.POUR ?? 15), reach: 1, seconds: 1e6 });
    // The spring's water runs down to the sea before the views
    for (let n = 0; n < Number(process.env.WARM ?? 600); n++) {
      far();
      await shot.run(1, 1 / 60);
    }
    const [x, z] = RIVER.map(Math.floor) as [number, number];
    surface = scene.blocks.ground(x, z) + Math.max(...(await waterNear(scene, x + 0.5, z + 0.5)).map((cell) => cell.water));
    if (process.env.COST) scene.freezeWater();
    for (const view of RIVER_VIEWS.filter(({ name }) => !ONLY || ONLY.includes(name))) {
      const hold = pose(view);
      for (let n = 0; n < 30; n++) {
        hold();
        await shot.run(1, 1 / 60);
      }
      const name = `${view.name}-${LABEL}`;
      if (process.env.COST) await costOf(shot, hold, name);
      else await measureHeld(shot, name, hold, RIVER, SIDE, SPOT);
    }
    shot.destroy();
  },
  3_600_000,
);

it.skipIf(!!process.env.SESSION || !!process.env.RIVER)('measures the water grain', async () => {
  const shot = await stage(WIDTH, HEIGHT, { smooth: !process.env.NOTAA, upscale: UPSCALE });
  const { scene } = shot;
  const lines: string[] = [];
  for (const spot of SPOTS) {
    if (ONLY && !ONLY.includes(spot.name)) continue;
    await place(shot, spot);
    const start = [...scene.player.position];
    const [dx, , dz] = facing(spot.yaw ?? SPAWN.yaw, 0);
    let grain = 0;
    let shimmer = 0;
    let last: Uint8Array | undefined;
    let crop = new Uint8Array();
    let full = new Uint8Array();
    const moved = new Float32Array(WIDTH * HEIGHT);
    let before: Uint8Array | undefined;
    for (let n = 0; n < FRAMES; n++) {
      if (process.env.MOVE) scene.player.position.splice(0, 3, start[0]! + dx * 45 * (n / 60), start[1]!, start[2]! + dz * 45 * (n / 60));
      else scene.player.position.splice(0, 3, ...start);
      await shot.run(1, 1 / 60);
      full = await shot.pixels();
      crop = cropOf(full, spot.crop);
      if (before) for (let at = 0; at < moved.length; at++) moved[at]! += Math.abs(luma(full, at * 4) - luma(before, at * 4));
      before = full;
      grain += grainOf(crop);
      if (last) shimmer += shimmerOf(last, crop);
      last = crop;
    }
    const name = `${spot.name}${process.env.MOVE ? '-moving' : ''}-${LABEL}`;
    savePng(`${OUT}/${name}`, CROP, CROP, crop);
    if (process.env.FULL) {
      savePng(`${OUT}/${name}-full`, WIDTH, HEIGHT, full);
      // How far each pixel moved a frame, eight times over, in red over the picture darkened
      const map = new Uint8Array(full.length);
      for (let at = 0; at < moved.length; at++) {
        map[at * 4] = Math.min(255, (moved[at]! / (FRAMES - 1)) * 32);
        map[at * 4 + 1] = full[at * 4 + 1]! >> 2;
        map[at * 4 + 2] = full[at * 4 + 2]! >> 2;
        map[at * 4 + 3] = 255;
      }
      savePng(`${OUT}/${name}-shimmer`, WIDTH, HEIGHT, map);
    }
    lines.push(
      `${name}: grain ${(grain / FRAMES).toFixed(2)}${process.env.MOVE ? '' : `, shimmer ${(shimmer / (FRAMES - 1)).toFixed(2)}`}`,
    );
  }
  shot.destroy();
  appendFileSync(outputPath(`${OUT}/grain.txt`), `${lines.join('\n')}\n`);
});
