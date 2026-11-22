import { gltf } from '@typegpu/kit';
import { spawn } from 'node:child_process';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { Mode } from '../src/blocks.ts';
import { Kind, SEA } from '../src/cells.ts';
import { boxShape, cellOf, columnKey, dwelt, mark, middleOf } from '../src/houses.ts';
import { PARTS, type Characters } from '../src/people.ts';
import { QUALITY } from '../src/scene.ts';
import { sunHeightAt, towards } from '../src/sky.ts';
import type { Part } from '../src/town.ts';
import { findEye, type Subject, type World } from './eyes.ts';
import { outputPath, pixelsOf, savePng, stage } from './shoot.ts';

/**
 * The town by the first monument on dawn.node, into shots/generated/town/, each family a short run
 * from a fresh world, as `VIEWS` lists them: `timelapse`, five game days of growth from a raised
 * eye no plot can take, into an mp4 and four stills; `air`, a town of a dozen houses more, built at
 * once by the growth rule, from a thousand cells up by day and night and from a hill at dusk;
 * `clip`, its first new house going up, time-lapsed; `stall`, settlers waiting at the foot of a
 * shelf the shot raises, then going up the ramp it cuts; `cost`, the frame timed with the town
 * and without it at its street and from 300 up, under `gpu-lock time`; and `burn`, a house burnt
 * out of the town, its ruin by day and night, and the house built again on its footing. Each step logs to
 * `town/steps.txt` and fails after a few minutes rather than hanging.
 */
const WIDTH = 1600;
const HEIGHT = 900;
const VIEWS = process.env.VIEWS?.split(',') ?? ['timelapse', 'air', 'clip', 'stall'];
/** Which stage the `people` family shoots on: `medium`, `still` without TAA, or `full` drawn at full size. */
const DRAWN = process.env.DRAWN ?? 'medium';
/** The suffix this round's files carry. */
const ROUND = process.env.ROUND ?? 'v3';
/** How long one step may take before the run fails, in milliseconds. */
const STEP = 300_000;
const CHARACTERS = ['a', 'b', 'c', 'e', 'f', 'i', 'k', 'm', 'n', 'q'];
/** Game seconds in an hour, as the sky's day of 720 s runs. */
const HOUR = 30;
/** The hearth's square's radius, as `town.ts` lays it. */
const SQUARE_EDGE = 4;
/** How far the evening eye stands from the fire, and the smoke's drift as `town.ts` blows it. */
const EVENING_OUT = SQUARE_EDGE + 3;
const DRIFT = [0.6, 0.2] as const;
/** Days the growth clip runs, from the founding morning. */
const GROW_DAYS = 8;
/** How long a town takes to notice rock laid bare, in seconds, as `town.ts` looks for it. */
const SEEK = 20;

type V3 = [number, number, number];

/** Kenney's characters as the page loads them, read from `public/` with their textures decoded by pngjs. */
async function characters(names = CHARACTERS): Promise<Characters> {
  const fetchFile = async (url: string | URL) => new Response(readFileSync(fileURLToPath(url)));
  const models = await Promise.all(
    names.map((name) => gltf.load(new URL(`../public/town/characters/character-${name}.glb`, import.meta.url).href, { parts: PARTS, fetch: fetchFile as typeof fetch })),
  );
  return {
    models,
    decode: async (image) => {
      const png = PNG.sync.read(Buffer.from(image.bytes));
      return { width: png.width, height: png.height, pixels: new Uint8Array(png.data) };
    },
  };
}

/** The hour after noon when the sun stands at `height`. */
function hourAt(height: number) {
  let hour = 12;
  while (hour < 23 && sunHeightAt(hour) > height) hour += 0.01;
  return Number(hour.toFixed(2));
}

const steps = outputPath('town/steps.txt');

/** Runs one step of a shot, logged, failing with its name if it takes longer than `limit`. */
async function step<T>(name: string, work: () => Promise<T>, limit = STEP): Promise<T> {
  const began = Date.now();
  appendFileSync(steps, `${new Date().toISOString()} ${name}\n`);
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<never>((_, fail) => (timer = setTimeout(() => fail(new Error(`${name} took over ${limit / 1000} s`)), limit)));
  try {
    return await Promise.race([work(), late]);
  } finally {
    clearTimeout(timer);
    appendFileSync(steps, `  ${name} ${((Date.now() - began) / 1000).toFixed(1)} s\n`);
  }
}

/** Running and placing the eye over a stage: frames, frames until a test holds, aiming, the ground, and hovering over a point once the volume holds it. */
function helpersOf(shot: Awaited<ReturnType<typeof stage>>) {
  const { player, blocks, terrain } = shot.loam;
  const frames = (count: number, dt = 1 / 30) => shot.run(count, dt);
  const until = async (done: () => boolean, most: number, dt = 1 / 30) => {
    for (let n = 0; n < most && !done(); n++) await frames(1, dt);
    return done();
  };
  const lookAt = (target: readonly number[]) => {
    const eye = player.eye;
    const [dx, dy, dz] = [target[0]! - eye[0], target[1]! - eye[1], target[2]! - eye[2]];
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
  };
  const groundAt = (x: number, z: number) => (blocks.holds(Math.floor(x), Math.floor(z)) ? blocks.ground(Math.floor(x), Math.floor(z)) : (terrain.landAt(Math.floor(x), Math.floor(z)) ?? 0));
  const hoverAt = async (eye: readonly number[]) => {
    if (!player.flying) player.toggleFlying();
    const put = () => player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
    put();
    const [x, z] = [Math.floor(eye[0]!), Math.floor(eye[2]!)];
    await until(() => blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0, 400);
    await frames(20);
    put();
  };
  return { frames, until, lookAt, groundAt, hoverAt };
}

/** A fresh world with the town laid out, at `site` if given, else by the first monument; the eye over its hearth, and helpers to look round it. */
async function townStage(name: string, before?: (town: NonNullable<Awaited<ReturnType<typeof stage>>['loam']['town']>) => void, options?: Parameters<typeof stage>[2], site?: { x: number; z: number }) {
  // A chosen site founds only once the volume holds it, as it would once a player stood there
  let armed = false;
  const hamlet = site && { at: () => (armed ? site : undefined) };
  const shot = await stage(WIDTH, HEIGHT, { ...QUALITY.medium, light: true, town: true, characters: await characters(), aim: false, seeded: true, hamlet, ...options });
  const { loam } = shot;
  const { player, blocks, day } = loam;
  const light = loam.light!;
  const town = loam.town!;
  before?.(town);
  const notes: Record<string, unknown> = {};
  const { frames, until, lookAt, groundAt, hoverAt } = helpersOf(shot);
  const capture = (file: string, target: readonly number[]) => step(file, async () => {
    lookAt(target);
    loam.settle();
    await frames(90, 1 / 60);
    lookAt(target);
    await frames(30, 1 / 60);
    savePng(`town/${file}`, WIDTH, HEIGHT, await pixelsOf(shot.root, shot.surface.texture));
    const laid = town.laid!;
    notes[file] = {
      eye: player.eye.map((v) => Math.round(v)),
      hour: Number(day.hour.toFixed(2)),
      target: target.map((v) => Math.round(v)),
      houses: laid.houses.length,
      storeys: laid.houses.map((house) => house.plot.storeys),
      people: town.figures.length,
      site: laid.site && { middle: middleOf(laid.site.house.plot).map(Math.round), courses: Number(laid.site.courses.toFixed(2)), of: laid.site.of, waiting: laid.site.foot !== undefined, upgrade: laid.site.upgrade },
    };
  });

  appendFileSync(steps, `${new Date().toISOString()} start ${name}\n`);
  day.hour = 10;
  await until(() => light.monuments.length > 0, 900);
  const monument = light.monuments[0]!;
  // Over the monument, or the site, so the finest map holds the land the town searches
  if (site) {
    await until(() => loam.terrain.landAt(site.x, site.z) !== undefined, 600);
    await hoverAt([site.x + 0.5, loam.terrain.landAt(site.x, site.z)! + 25, site.z + 0.5]);
    await until(() => !blocks.working, 900);
    armed = true;
  } else await hoverAt([monument.x + 0.5, monument.top + 30, monument.z + 0.5]);
  await until(() => town.laid !== undefined, 600);
  const [hx, hy, hz] = town.laid!.hearth;
  // Close over the hearth while the houses go in, so the volume holds them
  await hoverAt([hx, hy + 25, hz]);
  await until(() => !blocks.working, 900);
  await frames(60);
  notes.town = { hearth: town.laid!.hearth, shore: town.laid!.shore, monument: [monument.x, monument.top, monument.z] };
  const save = () => writeFileSync(outputPath(`town/notes-${ROUND}-${name}.json`), JSON.stringify(notes, null, 1));
  return { shot, loam, town, notes, frames, until, lookAt, groundAt, hoverAt, capture, save, monument, hearth: [hx, hy, hz] as V3 };
}

/** Pipes frames into an mp4 at 30 a second, 1280 wide. */
function film(file: string) {
  const video = spawn('ffmpeg', ['-y', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${WIDTH}x${HEIGHT}`, '-r', '30', '-i', '-', '-vf', 'scale=1280:-2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', outputPath(`town/${file}.mp4`)], { stdio: ['pipe', 'ignore', 'ignore'] });
  const written: Promise<void>[] = [];
  return {
    add: (pixels: Uint8Array) => written.push(new Promise((done) => video.stdin.write(pixels, () => done()))),
    async close() {
      await Promise.all(written);
      video.stdin.end();
      await new Promise((done) => video.on('close', done));
    },
  };
}

it.runIf(VIEWS.includes('timelapse'))('films five days of growth from a raised eye', async () => {
  const s = await townStage('timelapse');
  const { loam, town, hearth } = s;
  const [hx, hy, hz] = hearth;
  try {
    // Forty up and seventy out over the shore, looking down at the hearth; the volume held round the hearth
    const shore = town.laid!.shore;
    const [ax, az] = shore ? [shore.x - hx, shore.z - hz] : [1, 0];
    const length = Math.hypot(ax, az) || 1;
    const eyeAt: V3 = [hx + (ax / length) * 70, hy + 40, hz + (az / length) * 70];
    loam.holdAt(hearth);
    await step('timelapse place', async () => {
      await s.hoverAt(eyeAt);
      await s.until(() => !loam.blocks.working, 900);
      s.lookAt([hx, hy - 4, hz]);
      loam.settle();
      await s.frames(90, 1 / 60);
    });
    loam.day.hour = 10.5;
    // Days 0 to 5 in about 28 s: 18 steps of a quarter second between frames
    const START = 10.5;
    const STILLS = [
      [0, 12],
      [1, 15.5],
      [3, 15.5],
      [5, 15.5],
    ] as const;
    const end = 5 * 24 + 15.6;
    const video = film(`timelapse-${ROUND}`);
    const counts: unknown[] = [];
    s.notes.counts = counts;
    let hours = START;
    let still = 0;
    await step('timelapse film', async () => {
      for (let n = 0; hours < end; n++) {
        await s.frames(18, 0.25);
        hours += (18 * 0.25) / HOUR;
        const pixels = await pixelsOf(s.shot.root, s.shot.surface.texture);
        video.add(pixels);
        const laid = town.laid!;
        if (n % 30 === 0) counts.push({ day: Math.floor(hours / 24), hour: Number((hours % 24).toFixed(2)), houses: laid.houses.length, people: town.figures.length });
        const [day, hour] = STILLS[still] ?? [];
        if (day !== undefined && hours >= day * 24 + hour!) {
          still++;
          const file = `grow-${still}-${ROUND}`;
          savePng(`town/${file}`, WIDTH, HEIGHT, pixels);
          s.notes[file] = { eye: loam.player.eye.map(Math.round), day, hour: Number(loam.day.hour.toFixed(2)), houses: laid.houses.length, people: town.figures.length, storeys: laid.houses.map((house) => house.plot.storeys) };
        }
        if (n % 60 === 0) appendFileSync(steps, `  day ${Math.floor(hours / 24)} hour ${(hours % 24).toFixed(1)} houses ${laid.houses.length} people ${town.figures.length}\n`);
      }
    }, 2_400_000);
    await video.close();
    // Every plot against the shore path, which no plot may come within two cells of
    const laid = town.laid!;
    const path = new Set(laid.shoreWay.map(([x, z]) => columnKey(Math.floor(x), Math.floor(z))));
    s.notes.plots = laid.houses.map((house) => {
      const { plot } = house;
      let near = 0;
      for (let v = -2; v < plot.depth + 2; v++) for (let u = -2; u < plot.width + 2; u++) if (path.has(columnKey(...cellOf(plot, u, v)))) near++;
      return { x: plot.x, z: plot.z, width: plot.width, depth: plot.depth, facing: plot.facing, storeys: plot.storeys, nearPath: near };
    });
    s.notes.shoreWay = laid.shoreWay.map(([x, z]) => [Number(x.toFixed(1)), Number(z.toFixed(1))]);
  } finally {
    s.save();
    s.shot.destroy();
  }
}, 3_600_000);

it.runIf(VIEWS.includes('air'))('shoots a grown town from the air by day and night, and from a hill at dusk', async () => {
  const s = await townStage('air');
  const { loam, town, hearth, monument } = s;
  const [hx, hy, hz] = hearth;
  try {
    await step('air build', async () => {
      town.build(12);
      await s.until(() => !loam.blocks.working, 1800);
      await s.frames(60);
    });
    // A thousand cells up and off to the side, the town and its monument below
    const middle: V3 = [(hx + monument.x) / 2, hy, (hz + monument.z) / 2];
    const high: V3 = [middle[0] - 250, hy + 1000, middle[2] + 250];
    loam.day.hour = 11;
    await step('air place', async () => {
      await s.hoverAt(high);
      await s.frames(90);
    });
    await s.capture(`air-day-${ROUND}`, [hx, hy, hz]);
    loam.day.hour = 22.5;
    await step('air night frames', () => s.frames(60));
    await s.capture(`air-night-${ROUND}`, [hx, hy, hz]);
    // About 200 cells off and 60 up at dusk, from the side away from the monument
    const [bx, bz] = [hx - monument.x, hz - monument.z];
    const bearing = Math.atan2(bz, bx) + 0.6;
    const [fx, fz] = [hx + Math.cos(bearing) * 200, hz + Math.sin(bearing) * 200];
    loam.day.hour = hourAt(-0.035);
    await step('hill place', async () => {
      await s.hoverAt([fx, Math.max(hy + 60, s.groundAt(fx, fz) + 6), fz]);
      await s.frames(60);
    });
    await s.capture(`hill-dusk-${ROUND}`, [hx, hy + 3, hz]);
  } finally {
    s.save();
    s.shot.destroy();
  }
}, 3_600_000);

it.runIf(VIEWS.includes('clip'))('films the first new house going up, time-lapsed', async () => {
  const s = await townStage('clip');
  const { loam, town } = s;
  try {
    loam.day.hour = 7.2;
    await s.until(() => town.laid!.site !== undefined && town.laid!.site.foot === undefined, 600);
    const site = town.laid!.site!.house;
    const { plot } = site;
    const [mx, mz] = middleOf(plot);
    const [cx, cz] = cellOf(plot, Math.floor(plot.width / 2) - 6, -12);
    await s.hoverAt([cx + 0.5, s.groundAt(cx, cz) + 5.5, cz + 0.5]);
    const target: V3 = [mx, site.floor + 2.5, mz];
    s.lookAt(target);
    loam.settle();
    await s.frames(60, 1 / 60);
    const video = spawn('ffmpeg', ['-y', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${WIDTH}x${HEIGHT}`, '-r', '30', '-i', '-', '-vf', 'scale=1280:-2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', outputPath(`town/clip-${ROUND}.mp4`)], { stdio: ['pipe', 'ignore', 'inherit'] });
    const written: Promise<void>[] = [];
    const progress: unknown[] = [];
    s.notes.progress = progress;
    let after = 60;
    for (let n = 0; n < 900 && after > 0; n++) {
      // Small steps between the frames it keeps: some of the world's work grows with a frame's step
      await s.frames(4, 0.1);
      if (town.laid!.site?.house.plot !== plot) after--;
      const pixels = await pixelsOf(s.shot.root, s.shot.surface.texture);
      written.push(new Promise((done) => video.stdin.write(pixels, () => done())));
      if (n === 0) savePng('town/clip-first', WIDTH, HEIGHT, pixels);
      if (n % 100 === 0) progress.push({ n, hour: Number(loam.day.hour.toFixed(2)), courses: town.laid!.site && Number(town.laid!.site.courses.toFixed(2)) });
    }
    await Promise.all(written);
    video.stdin.end();
    await new Promise((done) => video.on('close', done));
    savePng('town/clip-last', WIDTH, HEIGHT, await pixelsOf(s.shot.root, s.shot.surface.texture));
    s.notes.clip = { eye: loam.player.eye.map(Math.round), hourEnd: Number(loam.day.hour.toFixed(2)), house: { width: plot.width, depth: plot.depth, storeys: plot.storeys } };
  } finally {
    s.save();
    s.shot.destroy();
  }
}, 3_600_000);

it.runIf(VIEWS.includes('stall'))('stalls at the foot of a shelf until a ramp is cut', async () => {
  const s = await townStage('stall', (town) => (town.growing = false));
  const { loam, town, hearth } = s;
  const { blocks } = loam;
  const [hx, , hz] = hearth;
  try {
    // A shelf five cells over the ground, seventeen cells square, on free dry land away from the shore
    const shore = town.laid!.shore;
    const away = shore ? Math.atan2(hz - shore.z, hx - shore.x) : 0;
    const taken = new Set(town.laid!.houses.flatMap((house) => [...house.columns]));
    const SIDE = 17;
    let corner: [number, number] | undefined;
    for (let turn = 0; turn < 24 && !corner; turn++) {
      for (const out of [30, 26, 34]) {
        const angle = away + (turn % 2 ? 1 : -1) * Math.ceil(turn / 2) * 0.26;
        const [x0, z0] = [Math.round(hx + Math.cos(angle) * out - SIDE / 2), Math.round(hz + Math.sin(angle) * out - SIDE / 2)];
        let ok = true;
        for (let dz = -3; dz < SIDE + 3 && ok; dz++) for (let dx = -3; dx < SIDE + 3 && ok; dx++) ok = !taken.has(columnKey(x0 + dx, z0 + dz)) && s.groundAt(x0 + dx, z0 + dz) > SEA + 1 && !loam.terrain.treeAt(x0 + dx, z0 + dz);
        if (ok) {
          corner = [x0, z0];
          break;
        }
      }
    }
    if (!corner) throw new Error('No free ground for the shelf');
    const [x0, z0] = corner;
    let [low, high] = [Infinity, 0];
    for (let dz = 0; dz < SIDE; dz++) for (let dx = 0; dx < SIDE; dx++) [low, high] = [Math.min(low, s.groundAt(x0 + dx, z0 + dz)), Math.max(high, s.groundAt(x0 + dx, z0 + dz))];
    const top = high + 5;
    const rock = boxShape([x0, low - 1, z0], [SIDE, top - low, SIDE], Kind.stone);
    const turf = boxShape([x0, top - 1, z0], [SIDE, 1, SIDE], Kind.grass);
    for (let dz = 0; dz < SIDE; dz++) for (let dx = 0; dx < SIDE; dx++) {
      for (let y = low - 1; y < top - 1; y++) mark(rock, x0 + dx, y, z0 + dz);
      mark(turf, x0 + dx, top - 1, z0 + dz);
    }
    blocks.stamp([rock, turf]);
    await s.until(() => !blocks.working, 900);
    await s.frames(30);
    const inset = 4;
    town.only((x, z) => x >= x0 + inset && z >= z0 + inset && x < x0 + SIDE - inset && z < z0 + SIDE - inset);
    town.growing = true;
    await s.until(() => town.laid!.site?.foot !== undefined, 300);
    const foot = town.laid!.site!.foot!;
    // Let them walk there and stand
    await s.frames(1200, 1 / 15);
    const [mx, mz] = [x0 + SIDE / 2, z0 + SIDE / 2];
    const [ox, oz] = [foot[0] + 0.5 - mx, foot[1] + 0.5 - mz];
    // The player will cut a way up: a ramp three cells wide along the shelf's side, from the foot down, a
    // cell down a cell, so it stays on the free ground beside the shelf
    const [ux, uz] = Math.abs(ox) > Math.abs(oz) ? [Math.sign(ox), 0] : [0, Math.sign(oz)];
    const edge = ux ? (ux > 0 ? x0 + SIDE : x0 - 1) : uz > 0 ? z0 + SIDE : z0 - 1;
    const along = ux ? foot[1] - z0 : foot[0] - x0;
    const way = along < SIDE / 2 ? 1 : -1;
    // Raised off the shelf's side where the ramp will run down, looking back along the wall at the foot
    const [vx, vz] = ux ? [0, way] : [way, 0];
    const [ex, ez] = [foot[0] + 0.5 + vx * 20 + ux * 9, foot[1] + 0.5 + vz * 20 + uz * 9];
    await s.hoverAt([ex, top + 10, ez]);
    await s.capture(`stall-${ROUND}`, [foot[0] + 0.5 - vx * 2, top - 2, foot[1] + 0.5 - vz * 2]);
    s.notes.shelf = { corner, side: SIDE, top, foot };

    const ramp: V3[] = [];
    for (let j = 1; j <= top - low; j++) {
      for (let w = 0; w < 3; w++) {
        const [x, z] = ux ? [edge + ux * w, foot[1] + way * (j - 1)] : [foot[0] + way * (j - 1), edge + uz * w];
        for (let y = s.groundAt(x, z) - 1; y < top - j; y++) ramp.push([x, y, z]);
      }
    }
    const min: V3 = [Math.min(...ramp.map((c) => c[0])), Math.min(...ramp.map((c) => c[1])), Math.min(...ramp.map((c) => c[2]))];
    const shape = boxShape(min, [Math.max(...ramp.map((c) => c[0])) - min[0] + 1, Math.max(...ramp.map((c) => c[1])) - min[1] + 1, Math.max(...ramp.map((c) => c[2])) - min[2] + 1], Kind.stone, Mode.all);
    for (const cell of ramp) mark(shape, ...cell);
    blocks.stamp([shape]);
    await s.until(() => !blocks.working, 900);
    await s.until(() => town.laid!.site !== undefined && town.laid!.site.foot === undefined, 600, 1 / 15);
    await s.frames(1800, 1 / 10);
    await s.capture(`stall-ramp-${ROUND}`, [mx, top, mz]);
  } finally {
    s.save();
    s.shot.destroy();
  }
}, 3_600_000);

it.runIf(VIEWS.includes('lod'))('flies out from the hearth to 160 cells and back, by day and at dusk', async () => {
  const s = await townStage('lod');
  const { loam, town, hearth, monument } = s;
  const { player, blocks } = loam;
  const [hx, hy, hz] = hearth;
  try {
    await step('lod build', async () => {
      town.build(8);
      await s.until(() => !blocks.working, 1800);
      await s.frames(60);
    });
    // Out along the bearing the hill shot takes, away from the monument, rising a little with distance
    const bearing = Math.atan2(hz - monument.z, hx - monument.x) + 0.6;
    const eyeAt = (out: number): V3 => [hx + Math.cos(bearing) * out, hy + 9 + out * 0.06, hz + Math.sin(bearing) * out];
    const place = (eye: V3) => {
      player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]), eye[2]);
      s.lookAt([hx, hy + 2, hz]);
    };
    const houses = town.laid!.houses;
    /** Each house's middle, for when the volume lets it go. */
    const middles = houses.map((house) => middleOf(house.plot));
    for (const [label, hour] of [['day', 11], ['dusk', 19.3]] as const) {
      loam.day.hour = hour;
      await step(`lod ${label} place`, async () => {
        await s.hoverAt(eyeAt(25));
        place(eyeAt(25));
        loam.settle();
        await s.frames(90);
      });
      const video = film(`lod-${label}-${ROUND}`);
      const flips: unknown[] = [];
      let held = middles.map(([x, z]) => blocks.holds(Math.floor(x), Math.floor(z)));
      // Twelve cells a second, out from 25 to 160 and back, a frame each thirtieth
      await step(`lod ${label} film`, async () => {
        const SPEED = 12 / 30;
        const most = Math.round(135 / SPEED);
        for (let n = 0; n <= most * 2; n++) {
          const out = 25 + SPEED * (n <= most ? n : most * 2 - n);
          place(eyeAt(out));
          await s.frames(1, 1 / 30);
          video.add(await pixelsOf(s.shot.root, s.shot.surface.texture));
          const now = middles.map(([x, z]) => blocks.holds(Math.floor(x), Math.floor(z)));
          now.forEach((h, k) => {
            if (h === held[k]) return;
            const [x, z] = middles[k]!;
            const eye = player.eye;
            flips.push({ frame: n, out: Number(out.toFixed(1)), house: k, held: h, reach: Math.round(Math.max(Math.abs(x - eye[0]), Math.abs(z - eye[2]))) });
          });
          held = now;
          for (const at of [38, 45, 52, 66, 100]) {
            if (n === Math.round((at - 25) / SPEED)) savePng(`town/lod-${label}-${at}-${ROUND}`, WIDTH, HEIGHT, await pixelsOf(s.shot.root, s.shot.surface.texture));
          }
        }
      }, 600_000);
      await video.close();
      s.notes[`lod-${label}`] = { flips, eyes: { from: eyeAt(25).map(Math.round), to: eyeAt(160).map(Math.round) } };
    }
  } finally {
    s.save();
    s.shot.destroy();
  }
}, 3_600_000);

it.runIf(VIEWS.includes('people'))('shoots a standing and a walking person up close', async () => {
  const drawn = { medium: {}, still: { smooth: false }, full: { upscale: 1 } }[DRAWN] ?? {};
  const s = await townStage(`people-${DRAWN}`, undefined, drawn);
  const { loam, town } = s;
  const { player } = loam;
  try {
    loam.day.hour = 10.5;
    loam.freezeHour();
    await s.frames(600, 1 / 15);
    type Person = (typeof town.figures)[number];
    // Three cells off a person's face, at their head's height
    const near = (figure: Person, out: number): V3 => [figure.x + Math.sin(figure.heading) * out, figure.y + 1.5, figure.z + Math.cos(figure.heading) * out];
    /** Whether the cells between a person and the eye before them are open. */
    const open = (figure: Person) => {
      for (let t = 0.5; t <= 3.5; t += 0.5) {
        const [x, y, z] = near(figure, t);
        if (loam.blocks.solid(Math.floor(x), Math.floor(y), Math.floor(z)) || loam.blocks.solid(Math.floor(x), Math.floor(y) - 1, Math.floor(z))) return false;
      }
      return true;
    };
    const follow = async (pick: (figure: Person) => boolean, file: string) => {
      let figure: Person | undefined;
      await s.until(() => (figure = town.figures.find((one) => pick(one) && open(one))) !== undefined, 600);
      if (!figure) throw new Error(`No one to shoot for ${file}`);
      await step(file, async () => {
        await s.hoverAt(near(figure!, 3));
        for (let n = 0; n < 90; n++) {
          const eye = near(figure!, 3);
          player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]), eye[2]);
          s.lookAt([figure!.x, figure!.y + 1, figure!.z]);
          await s.frames(1, 1 / 60);
        }
        savePng(`town/${file}`, WIDTH, HEIGHT, await pixelsOf(s.shot.root, s.shot.surface.texture));
      });
      s.notes[file] = { at: [figure.x, figure.y, figure.z].map((v) => Number(v.toFixed(1))), moving: Number(figure.moving.toFixed(2)), carry: figure.carry };
    };
    await follow((figure) => figure.working && figure.moving < 0.02, `person-standing-${DRAWN}-${ROUND}`);
    await follow((figure) => figure.moving > 0.95, `person-walking-${DRAWN}-${ROUND}`);
    // From a still eye three cells off a walker's way, as they pass, where TAA has no motion to follow them by
    const passing = `person-passing-${DRAWN}-${ROUND}`;
    let walker: Person | undefined;
    await s.until(() => (walker = town.figures.find((one) => one.moving > 0.95 && open(one))) !== undefined, 600);
    if (!walker) throw new Error('No one walking to shoot');
    const w = walker;
    await step(passing, async () => {
      const ahead: V3 = [w.x + Math.sin(w.heading) * 2.5, w.y, w.z + Math.cos(w.heading) * 2.5];
      const side: V3 = [ahead[0] + Math.cos(w.heading) * 3, ahead[1] + 1.5, ahead[2] - Math.sin(w.heading) * 3];
      player.position.splice(0, 3, side[0], side[1] - (player.eye[1] - player.position[1]), side[2]);
      s.lookAt([ahead[0], ahead[1] + 1, ahead[2]]);
      let best = Infinity;
      for (let n = 0; n < 150; n++) {
        await s.frames(1, 1 / 60);
        const away = Math.hypot(w.x - ahead[0], w.z - ahead[2]);
        if (away > best + 0.05) break;
        best = away;
      }
      savePng(`town/${passing}`, WIDTH, HEIGHT, await pixelsOf(s.shot.root, s.shot.surface.texture));
    });
    s.notes[passing] = { at: [w.x, w.y, w.z].map((v) => Number(v.toFixed(1))), moving: Number(w.moving.toFixed(2)) };
  } finally {
    s.save();
    s.shot.destroy();
  }
}, 3_600_000);

it.runIf(VIEWS.includes('glow'))('shoots the lit town at dusk from the hill and the street', async () => {
  const s = await townStage('glow');
  const { loam, town, hearth, monument } = s;
  const [hx, hy, hz] = hearth;
  try {
    await step('glow build', async () => {
      town.build(12);
      await s.until(() => !loam.blocks.working, 1800);
      await s.frames(60);
    });
    loam.day.hour = 19.6;
    loam.freezeHour();
    const way = town.laid!.shoreWay;
    const [ex, ez] = way.reduce((best, point) => (Math.abs(Math.hypot(point[0] - hx, point[1] - hz) - 20) < Math.abs(Math.hypot(best[0] - hx, best[1] - hz) - 20) ? point : best), way[0] ?? [hx + 20, hz]);
    await step('glow street place', async () => {
      await s.hoverAt([ex, town.standOn(Math.floor(ex), Math.floor(ez), hy) + 1.6, ez]);
      await s.frames(60);
    });
    await s.capture(`glow-street-${ROUND}`, [hx, hy + 2, hz]);
    const bearing = Math.atan2(hz - monument.z, hx - monument.x) + 0.6;
    const [fx, fz] = [hx + Math.cos(bearing) * 200, hz + Math.sin(bearing) * 200];
    await step('glow hill place', async () => {
      await s.hoverAt([fx, Math.max(hy + 60, s.groundAt(fx, fz) + 6), fz]);
      await s.frames(60);
    });
    await s.capture(`glow-hill-${ROUND}`, [hx, hy + 3, hz]);
  } finally {
    s.save();
    s.shot.destroy();
  }
}, 3_600_000);

it.runIf(VIEWS.includes('night'))('shoots the grown town at dusk, late night and deep night, and the valley with a star\'s trail', async () => {
  const s = await townStage('night');
  const { loam, town, hearth, monument } = s;
  const [hx, hy, hz] = hearth;
  const light = loam.light!;
  const hours = [['dusk', hourAt(-0.035)], ['late', 23], ['deep', 2]] as const;
  try {
    await step('night build', async () => {
      town.build(12);
      await s.until(() => !loam.blocks.working, 1800);
      await s.frames(60);
    });
    loam.freezeHour();
    const bearing = Math.atan2(hz - monument.z, hx - monument.x) + 0.6;
    const out = (reach: number) => [hx + Math.cos(bearing) * reach, hz + Math.sin(bearing) * reach] as const;
    const way = town.laid!.shoreWay;
    const [ex, ez] = way.reduce((best, point) => (Math.abs(Math.hypot(point[0] - hx, point[1] - hz) - 20) < Math.abs(Math.hypot(best[0] - hx, best[1] - hz) - 20) ? point : best), way[0] ?? [hx + 20, hz]);
    const [fx, fz] = out(200);
    const [ax, az] = out(100);
    const views: [string, () => V3, V3][] = [
      ['hill', () => [fx, Math.max(hy + 60, s.groundAt(fx, fz) + 6), fz], [hx, hy + 3, hz]],
      ['air', () => [ax, hy + 140, az], [hx, hy, hz]],
      ['street', () => [ex, town.standOn(Math.floor(ex), Math.floor(ez), hy) + 1.6, ez], [hx, hy + 2, hz]],
    ];
    for (const [view, eye, target] of views) {
      await step(`night ${view} place`, async () => {
        await s.hoverAt(eye());
        await s.frames(60);
      });
      for (const [label, hour] of hours) {
        loam.day.hour = hour;
        await s.capture(`night-${view}-${label}-${ROUND}`, target);
      }
    }
    // A star called from the monument, its trail lit out across the valley, seen from behind the town at late night
    await step('night star', async () => {
      await s.hoverAt([monument.x + 0.5, monument.top + 1.6, monument.z + 0.5]);
      loam.day.hour = 20.2;
      await s.frames(10);
      light.star();
      loam.day.hour = 23.4;
      await s.until(() => light.debug().falling?.landed === true, 3000);
      await s.until(() => (light.debug().stars.at(-1)?.trail.length ?? 0) > 0, 600);
      await s.frames(300);
    });
    const star = light.debug().stars.at(-1)!;
    const trail = star.trail as unknown as V3[];
    const path = star.path;
    const nearestTo = (along: number) => trail[path.reduce((best, one, n) => (Math.abs(one.along - along) < Math.abs(path[best]!.along - along) ? n : best), 0)]!;
    const ahead = nearestTo(1200);
    const back = [hx - ahead[0], hz - ahead[2]].map((v, _, all) => v / Math.hypot(all[0]!, all[1]!));
    const [vx, vz] = [hx + back[0]! * 260, hz + back[1]! * 260];
    loam.day.hour = 23;
    await step('night valley place', async () => {
      await s.hoverAt([vx, Math.max(hy + 140, s.groundAt(vx, vz) + 40), vz]);
      await s.frames(60);
    });
    await s.capture(`night-valley-late-${ROUND}`, [ahead[0], ahead[1] - 80, ahead[2]]);
    s.notes.star = { at: star.at, wisps: trail.length };
  } finally {
    s.save();
    s.shot.destroy();
  }
}, 3_600_000);
/**
 * What the cost view times in turn: `base` for the whole town, `off` for the world without it, a
 * part of the town to leave out, or `lamps` for its dressing's lights. Interleave them to see the
 * swing: `COST=base,off,people,base,off,people`. Base, then off, by default.
 */
const COSTED = (process.env.COST?.split(',') ?? ['base', 'off']) as ('base' | 'off' | 'lamps' | 'few' | 'still' | Part)[];

it.runIf(VIEWS.includes('cost'))('times the frame with the town and without it, at its street and from 300 up', async () => {
  const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
  const results: Record<string, unknown> = {};
  /** The steady frame at each eye: five rounds of 120 frames after a warm-up, medians of recording, of the GPU's wait for each frame, and of each frame's share of 120 run back to back. */
  const time = async (shot: Awaited<ReturnType<typeof stage>>, eyes: Record<string, { eye: V3; target: V3 }>, label: string) => {
    const h = helpersOf(shot);
    for (const [view, { eye, target }] of Object.entries(eyes)) {
      await h.hoverAt(eye);
      h.lookAt(target);
      shot.loam.settle();
      await h.frames(180, 1 / 60);
      const cpu: number[] = [];
      const gpu: number[] = [];
      for (let round = 0; round < 5; round++) {
        const times = [];
        for (let n = 0; n < 120; n++) times.push(await shot.timed());
        cpu.push(median(times.map((t) => t[0])));
        gpu.push(median(times.map((t) => t[1])));
      }
      // And back to back, so the GPU never idles between frames: a frame's share of a busy GPU
      const busy: number[] = [];
      for (let round = 0; round < 5; round++) busy.push(await shot.busy(120));
      results[`${label} ${view}`] = { record: Number(median(cpu).toFixed(2)), wait: Number(median(gpu).toFixed(2)), busy: Number(median(busy).toFixed(2)), rounds: { cpu: cpu.map((v) => Number(v.toFixed(2))), gpu: gpu.map((v) => Number(v.toFixed(2))), busy: busy.map((v) => Number(v.toFixed(2))) } };
      appendFileSync(steps, `  ${label} ${view}: record ${median(cpu).toFixed(2)} ms, wait ${median(gpu).toFixed(2)} ms, busy ${median(busy).toFixed(2)} ms\n`);
    }
  };
  /** The eyes come from the first town's hearth and shore path, so every run is timed from the same place. */
  let eyes: Record<string, { eye: V3; target: V3 }> | undefined;
  try {
    for (const [n, part] of COSTED.entries()) {
      const label = `${part}#${n}`;
      if (part === 'off') {
        // The same world and eyes, without the town
        const bare = await stage(WIDTH, HEIGHT, { ...QUALITY.medium, light: true, aim: false, seeded: true });
        try {
          const h = helpersOf(bare);
          bare.loam.day.hour = 10;
          await h.until(() => bare.loam.light!.monuments.length > 0, 900);
          bare.loam.day.hour = 10.5;
          bare.loam.freezeHour();
          await step(`cost ${label}`, () => time(bare, eyes!, label), 600_000);
        } finally {
          bare.destroy();
        }
        continue;
      }
      // With the town, grown by a dozen houses
      const whole = part === 'base' || part === 'lamps' || part === 'few' || part === 'still';
      const s = await townStage('cost', undefined, { hamlet: { leaveOut: whole ? [] : [part], lamps: part !== 'lamps' }, ...(part === 'few' ? { characters: await characters(CHARACTERS.slice(0, 2)) } : {}) });
      const { loam, town, hearth } = s;
      const [hx, hy, hz] = hearth;
      try {
        town.build(12);
        await s.until(() => !loam.blocks.working, 1800);
        // COST_HOUR times another hour, such as 23 for the night's light
        loam.day.hour = Number(process.env.COST_HOUR ?? 10.5);
        loam.freezeHour();
        if (part === 'still') loam.freezeTown();
        if (!eyes) {
          const way = town.laid!.shoreWay;
          const [ex, ez] = way.reduce((best, point) => (Math.abs(Math.hypot(point[0] - hx, point[1] - hz) - 20) < Math.abs(Math.hypot(best[0] - hx, best[1] - hz) - 20) ? point : best), way[0] ?? [hx + 20, hz]);
          eyes = {
            street: { eye: [ex, town.standOn(Math.floor(ex), Math.floor(ez), hy) + 1.6, ez] as V3, target: [hx, hy + 2, hz] as V3 },
            high: { eye: [hx - 150, hy + 300, hz + 150] as V3, target: [hx, hy, hz] as V3 },
          };
          results.eyes = eyes;
        }
        await step(`cost ${label}`, () => time(s.shot, eyes!, label), 600_000);
        const laid = town.laid!;
        results[`${label} town`] = { houses: laid.houses.length, people: town.figures.length, fields: laid.fields.length, orchard: laid.orchard, second: laid.second?.houses ?? 0, woodlot: laid.woodlot, civics: laid.civics.map((planned) => planned.kind) };
      } finally {
        s.shot.destroy();
      }
    }
  } finally {
    writeFileSync(outputPath(`town/notes-${ROUND}-cost.json`), JSON.stringify(results, null, 1));
  }
}, 3_600_000);

it.runIf(VIEWS.includes('burn'))('burns a house out of the town and builds it again on its footing', async () => {
  const s = await townStage('burn');
  const { loam, town, hearth } = s;
  const [hx, , hz] = hearth;
  try {
    town.build(10);
    await s.until(() => !loam.blocks.working, 1800);
    loam.day.hour = 10.5;
    loam.freezeHour();
    await s.frames(60, 1 / 30);
    const laid = town.laid!;
    // The lived-in house nearest the hearth
    const out = (house: (typeof laid.houses)[number]) => Math.hypot(middleOf(house.plot)[0] - hx, middleOf(house.plot)[1] - hz);
    const house = laid.houses.filter((h) => h !== laid.site?.house && dwelt(h.plot.use ?? 'cottage')).sort((a, b) => out(a) - out(b))[0]!;
    const [mx, mz] = middleOf(house.plot);
    const subject = [[mx, house.floor, mz] as V3, Math.max(house.plot.width, house.plot.depth) + 2, house.top, [house.door[0], house.door[2]]] as const;
    const tally = () => {
      const now = town.laid!;
      return { day: now.days, hour: Number(loam.day.hour.toFixed(2)), houses: now.houses.length, people: town.figures.length, away: now.away, ruins: now.ruins, lit: now.lit, site: now.site && middleOf(now.site.house.plot).map(Math.round) };
    };
    // Every still from the eye finder's pick for the house standing, raised so the footing shows over what stands before it
    await foundStill(s, `burn-found-${ROUND}`, ...subject);
    const eye: V3 = [loam.player.eye[0]!, loam.player.eye[1]! + 4, loam.player.eye[2]!];
    const target: V3 = [mx, house.floor, mz];
    const still = async (file: string) => {
      await s.hoverAt(eye);
      await s.capture(file, target);
    };
    s.notes.before = tally();
    await still(`burn-before-${ROUND}`);
    town.burn(house);
    await s.until(() => !loam.blocks.working, 600);
    await s.frames(120, 1 / 30);
    s.notes.burnt = tally();
    await still(`burn-ruin-${ROUND}`);
    // That night: its neighbours lit, it dark
    loam.day.hour = 21.5;
    await s.frames(600, 1 / 30);
    s.notes.night = tally();
    await still(`burn-night-${ROUND}`);
    // On until a house stands on the footing again, lived in
    loam.freezeHour();
    const ledger: unknown[] = [];
    const standing = () => town.laid!.houses.some((h) => h !== town.laid!.site?.house && Math.hypot(middleOf(h.plot)[0] - mx, middleOf(h.plot)[1] - mz) < 0.5);
    await step('burn rebuilt', async () => {
      for (let n = 0; !standing() && n < 1200; n++) {
        await s.frames(18, 0.25);
        if (n % 40 === 0) ledger.push(tally());
      }
    }, 2_400_000);
    s.notes.ledger = ledger;
    s.notes.rebuilt = { ...tally(), standing: standing() };
    while (loam.day.hour < 10 || loam.day.hour > 10.5) await s.frames(18, 0.25);
    loam.freezeHour();
    await s.frames(120, 1 / 30);
    s.notes.after = tally();
    await still(`burn-rebuilt-${ROUND}`);
    // Four more burn at once: more people than the houses left have room for, so some leave
    for (const other of town.laid!.houses.filter((h) => h !== town.laid!.site?.house && dwelt(h.plot.use ?? 'cottage')).slice(0, 4)) town.burn(other);
    await s.frames(600, 1 / 30);
    s.notes.four = { ...tally(), hidden: town.figures.filter((f) => f.inside).length };
  } finally {
    s.save();
    s.shot.destroy();
  }
}, 3_000_000);

/** The look branch's sites, by its places harness: a wood's edge, a coast, high ground under the snow. */
const SITES = { forest: { x: 3679, z: -2964 }, coast: { x: 4177, z: -2975 }, high: { x: 2215, z: -7017 } } as const;
const GROWN = (process.env.SITE?.split(',') ?? ['forest']) as (keyof typeof SITES)[];
/** The houses a site's town grows to, and the most days it is given. */
const GROWN_HOUSES = Number(process.env.GROWN_HOUSES ?? 15);
const GROWN_DAYS = 9;

/**
 * A still of the town from the air, `up` over `at` and `out` to the side, looking at it: from the
 * south-west, else the nearest bearing round from there that sees `at` well over the land between,
 * else the most open one, so a peak beside the town neither lifts the eye nor fills the frame.
 */
async function airStill(s: Awaited<ReturnType<typeof townStage>>, file: string, at: V3, up: number, out: number) {
  const groundAt = (x: number, z: number) => s.loam.terrain.heightAt(Math.floor(x), Math.floor(z)) ?? at[1];
  const from = Math.atan2(0.8, -0.6);
  const eyeAt = (b: number): V3 => [at[0] + Math.cos(b) * out, at[1] + up, at[2] + Math.sin(b) * out];
  /** How far the sight line passes over the land at its lowest, past the town's own first stretch. */
  const clearance = (eye: V3) => Math.min(...Array.from({ length: 40 }, (_, k) => 0.1 + (0.9 * k) / 40).map((t) => at[1] + (eye[1] - at[1]) * t - groundAt(at[0] + (eye[0] - at[0]) * t, at[2] + (eye[2] - at[2]) * t)));
  const bearings = Array.from({ length: 24 }, (_, k) => from + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * ((Math.PI * 2) / 24));
  // The nearest bearing with the land well below the line; else the most open one
  const open = bearings.map((bearing) => ({ bearing, over: clearance(eyeAt(bearing)) }));
  const widest = open.reduce((best, side) => (side.over > best.over ? side : best));
  const b = (open.find((side) => side.over >= 30) ?? (widest.over > 6 ? widest : undefined))?.bearing;
  const eye = b === undefined ? eyeAt(from) : eyeAt(b);
  if (b === undefined) eye[1] = Math.max(at[1], groundAt(eye[0], eye[2])) + up;
  await s.hoverAt(eye);
  s.loam.holdAt(at);
  await s.until(() => !s.loam.blocks.working, 600);
  await s.capture(file, at);
  s.loam.holdAt(s.hearth);
}

for (const site of GROWN) {
  it.runIf(VIEWS.includes('grown'))(`grows a town at the ${site} site with its economy and shoots it from the air and the street`, async () => {
    const s = await townStage(site, undefined, undefined, SITES[site]);
    const { loam, town, hearth } = s;
    const [hx, hy, hz] = hearth;
    const ledger: unknown[] = [];
    s.notes.ledger = ledger;
    const tally = () => {
      const laid = town.laid!;
      const carrying: Record<string, number> = {};
      for (const figure of town.figures) carrying[figure.carry] = (carrying[figure.carry] ?? 0) + 1;
      return JSON.parse(
        JSON.stringify({
          day: laid.days,
          hour: Number(loam.day.hour.toFixed(1)),
          houses: laid.houses.length,
          uses: laid.houses.map((house) => house.plot.use ?? 'cottage'),
          civics: laid.civics.map((civic) => civic.kind),
          stores: laid.stores,
          trees: { standing: laid.trees.left, felled: laid.trees.felled },
          cleared: laid.cleared,
          woodlot: laid.woodlot && { at: laid.woodlot.at, trips: laid.woodlot.trips },
          second: laid.second && { at: laid.second.at, houses: laid.second.houses },
          hands: laid.hands,
          roles: laid.roles,
          why: laid.why,
          flow: laid.flow,
          works: laid.works?.kind,
          lacking: laid.site?.lacking,
          foot: laid.site?.foot !== undefined,
          carrying,
        }),
      );
    };
    try {
      s.notes.founded = tally();
      s.notes.style = town.laid!.houses[0]?.plot.style;
      loam.day.hour = 6;
      await s.hoverAt([hx + 30, hy + 44, hz + 30]);
      s.lookAt([hx, hy, hz]);
      // A woodcutter at work away from the hearth, from six cells off, the first time one is seen by day
      let cut = false;
      const cutter = async () => {
        const figure = town.figures.find((one) => one.carry === 'axe' && one.working && Math.hypot(one.x - hx, one.z - hz) > 12);
        if (!figure) return;
        cut = true;
        const [dx, dz] = [figure.x - hx, figure.z - hz];
        const off = Math.hypot(dx, dz) || 1;
        await s.hoverAt([figure.x - (dx / off) * 6 + (dz / off) * 2, figure.y + 3, figure.z - (dz / off) * 6 - (dx / off) * 2]);
        await s.capture(`${site}-cutter-${ROUND}`, [figure.x, figure.y + 1, figure.z]);
        await s.hoverAt([hx + 30, hy + 44, hz + 30]);
      };
      await step(`${site} grow`, async () => {
        for (let n = 0; town.laid!.houses.length < GROWN_HOUSES && town.laid!.days < GROWN_DAYS; n++) {
          await s.frames(18, 0.25);
          if (!cut && n % 8 === 0 && loam.day.hour > 8 && loam.day.hour < 16) await cutter();
          if (n % 40 === 0) {
            ledger.push(tally());
            appendFileSync(steps, `  ${JSON.stringify(ledger.at(-1))}\n`);
          }
        }
      }, 2_400_000);
      // Then a working morning, for the stills
      while (loam.day.hour < 10 || loam.day.hour > 10.5) await s.frames(18, 0.25);
      loam.freezeHour();
      await s.frames(60, 1 / 30);
      const laid = town.laid!;
      // No trunk left standing in a house's walls
      let trunks = 0;
      for (const { plot } of laid.houses) for (let v = 0; v < plot.depth; v++) for (let u = 0; u < plot.width; u++) if (loam.terrain.treeAt(...cellOf(plot, u, v))) trunks++;
      s.notes.end = { ...tally(), trunksInHouses: trunks };
      // Aimed at the houses' middle, so the town stands in the frame's middle third
      const houses = laid.houses.map((house) => middleOf(house.plot));
      const [mx, mz] = [houses.reduce((sum, [x]) => sum + x, 0) / houses.length, houses.reduce((sum, [, z]) => sum + z, 0) / houses.length];
      await airStill(s, `${site}-air-${ROUND}`, [mx, hy, mz], 140, 90);
      // The well and the shrine with the pad round them, which on a slope its builders cut
      for (const planned of laid.civics.filter((planned) => planned.kind === 'well' || planned.kind === 'shrine')) {
        await foundStill(s, `${site}-${planned.kind}-${ROUND}`, [planned.middle[0], planned.floor, planned.middle[1]], planned.size + 6, planned.floor + planned.size * 0.8 + 1, planned.front);
      }
      // Down a lane: from ten cells out on the walk to the farthest house, looking along it at the houses
      const out = (house: (typeof laid.houses)[number]) => Math.hypot(middleOf(house.plot)[0] - hx, middleOf(house.plot)[1] - hz);
      const near = laid.houses.filter((house) => out(house) < 52);
      const far = near.reduce((best, house) => (out(house) > out(best) ? house : best), near[0]!);
      const [fx, fz] = middleOf(far.plot);
      const away = Math.hypot(fx - hx, fz - hz) || 1;
      const [ex, ez] = [hx + ((fx - hx) / away) * 10, hz + ((fz - hz) / away) * 10];
      await s.hoverAt([ex, town.standOn(Math.floor(ex), Math.floor(ez), hy) + 1.7, ez]);
      await s.capture(`${site}-street-${ROUND}`, [hx, hy + 2, hz]);
      if (laid.second) await airStill(s, `${site}-second-${ROUND}`, [(laid.second.at[0] + hx) / 2, hy, (laid.second.at[1] + hz) / 2], 150, 70);
      if (laid.woodlot?.track) await airStill(s, `${site}-woodlot-${ROUND}`, [(laid.woodlot.at[0] + hx) / 2, hy, (laid.woodlot.at[1] + hz) / 2], 160, 60);
      if (!cut) await cutter();
    } finally {
      s.save();
      s.shot.destroy();
    }
  }, 2_700_000);
}

type Loam = Awaited<ReturnType<typeof townStage>>['loam'];

/** Whether the sight line from `eye` to `at` crosses no block, past the subject's own first stretch. */
function clearLine(loam: Loam, at: V3, eye: V3, from: number) {
  for (let t = from; t <= 1; t += 0.02) {
    const [x, y, z] = [at[0] + (eye[0] - at[0]) * t, at[1] + (eye[1] - at[1]) * t, at[2] + (eye[2] - at[2]) * t];
    if (loam.blocks.holds(Math.floor(x), Math.floor(z)) && loam.blocks.get(Math.floor(x), Math.floor(y), Math.floor(z)) !== Kind.air) return false;
  }
  return true;
}

/** An eye `distance` out and `rise` up from `at`, on the bearing nearest `prefer` with a clear line. */
function viewOf(loam: Loam, at: V3, distance: number, rise: number, prefer: number, from: number): V3 {
  const eyeAt = (bearing: number): V3 => [at[0] + Math.cos(bearing) * distance, at[1] + rise, at[2] + Math.sin(bearing) * distance];
  for (let k = 0; k <= 16; k++) {
    const eye = eyeAt(prefer + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * (Math.PI / 12));
    if (clearLine(loam, at, eye, from)) return eye;
  }
  return [at[0] + Math.cos(prefer) * distance * 0.7, at[1] + rise * 2, at[2] + Math.sin(prefer) * distance * 0.7];
}

/**
 * A still of a building by day, `size` across from `at` on its floor to `top`, its front towards
 * `front`: the eye finder's pick where it finds one, the building whole, three-quarter on, the sun
 * from the side, nothing near in the view, its stand where `keep` allows; else from before its
 * front, a little to the side and above, on a clear line.
 */
async function foundStill(s: Awaited<ReturnType<typeof townStage>>, file: string, at: V3, size: number, top: number, front: readonly number[], keep: (x: number, z: number) => boolean = () => true) {
  const { loam, town, hearth } = s;
  const clearShot = async (file: string, at: V3, size: number, front: readonly number[]) => {
    const eye = viewOf(loam, at, size + 6, size * 0.6 + 4.5, Math.atan2(front[1] - at[2], front[0] - at[0]) + 0.5, (size * 0.6) / (size + 6));
    loam.holdAt(at);
    await s.hoverAt(eye);
    await s.until(() => !loam.blocks.working, 600);
    await s.capture(file, at);
    loam.holdAt(hearth);
  };
  // The eye finder's pick where it finds one: the building whole, three-quarter on, the sun from the side, nothing near in the view
  const sun = towards(loam.day.hour);
  const world: World = { solid: (x, y, z) => loam.blocks.solid(x, y, z), standOn: (x, z, from) => town.standOn(x, z, from), people: town.figures };
  const found = async (file: string, at: V3, size: number, top: number, front: readonly number[], keep: (x: number, z: number) => boolean = () => true) => {
    const [mx, floor, mz] = at;
    const half = size / 2;
    const outline = [[-half, -half], [half, -half], [-half, half], [half, half]].flatMap(([dx, dz]): V3[] => [[mx + dx!, floor - 0.5, mz + dz!], [mx + dx!, top, mz + dz!]]);
    const subject: Subject = { outline, middle: [mx, floor + (top - floor) * 0.45, mz], front: Math.atan2(front[1]! - mz, front[0]! - mx), floor };
    const grounds = [3, 5, 7, 9, 12, 15].flatMap((r) => Array.from({ length: 24 }, (_, n): [number, number] => [mx + Math.cos((n / 24) * Math.PI * 2) * (half + r), mz + Math.sin((n / 24) * Math.PI * 2) * (half + r)])).filter(([x, z]) => keep(x, z));
    const own = (x: number, z: number) => Math.abs(x + 0.5 - mx) <= half + 1 && Math.abs(z + 0.5 - mz) <= half + 1;
    const pick = () => findEye({ ...world, own }, subject, grounds, { toSun: [sun.x, sun.y, sun.z], fill: 0.4 });
    const rough = pick();
    if (!rough) return clearShot(file, [mx, floor + 1.5, mz], size, front);
    await s.hoverAt(rough.eye);
    await s.until(() => !loam.blocks.working, 600);
    const { eye, target } = pick() ?? rough;
    await s.hoverAt(eye);
    await s.capture(file, target);
  };
  return found(file, at, size, top, front, keep);
}

it.runIf(VIEWS.includes('life'))('films the town at work: its trades, stores and stalls, from a raised eye and the street', async () => {
  const PARTS_ = process.env.LIFE?.split(',') ?? ['air', 'street', 'evening', 'stills'];
  const s = await townStage('life');
  const { loam, town, hearth } = s;
  const [hx, hy, hz] = hearth;
  const ledger: unknown[] = [];
  s.notes.ledger = ledger;
  /** What the town holds and does now, for the notes. */
  const tally = () => {
    const laid = town.laid!;
    const carrying: Record<string, number> = {};
    for (const figure of town.figures) carrying[figure.carry] = (carrying[figure.carry] ?? 0) + 1;
    return JSON.parse(JSON.stringify({
      day: laid.days,
      market: laid.market,
      hour: Number(loam.day.hour.toFixed(1)),
      houses: laid.houses.length,
      people: town.figures.length,
      stores: laid.stores,
      quarry: laid.quarry && { left: laid.quarry.left, rim: laid.quarry.rim },
      trees: { standing: laid.trees.left, felled: laid.trees.felled },
      fields: laid.fields.map((field) => field.stage),
      site: laid.site && { courses: Number(laid.site.courses.toFixed(2)), of: laid.site.of, delivered: laid.site.delivered, bill: laid.site.bill, lacking: laid.site.lacking ?? null, waiting: laid.site.foot !== undefined },
      carrying,
      about: laid.phases,
      roles: laid.roles,
      why: laid.why,
      flow: laid.flow,
      lit: laid.lit,
      inside: town.figures.filter((figure) => figure.inside).length,
    }));
  };
  let hoursRun = 0;
  try {
    const laid = town.laid!;
    const kinds: Record<string, number> = {};
    for (let dz = -110; dz <= 110; dz += 4) {
      for (let dx = -110; dx <= 110; dx += 4) {
        const kind = loam.terrain.surfaceAt(Math.floor(hx) + dx, Math.floor(hz) + dz)?.kind ?? -1;
        kinds[kind] = (kinds[kind] ?? 0) + 1;
      }
    }
    s.notes.kinds = kinds;
    const columns: Record<string, number[]> = {};
    for (const [dx, dz] of [[20, 0], [-25, 10], [0, 30], [10, -35], [40, 40]]) {
      const [x, z] = [Math.floor(hx) + dx!, Math.floor(hz) + dz!];
      const g = loam.blocks.ground(x, z);
      columns[`${dx},${dz}`] = Array.from({ length: 12 }, (_, k) => loam.blocks.get(x, g - 1 - k, z));
    }
    s.notes.columns = columns;
    s.notes.economy = { spots: laid.spots, quarry: laid.quarry, trees: laid.trees, fields: laid.fields, reed: laid.reed, fish: laid.fish, roof: laid.roof, stores: laid.stores };
    loam.holdAt(hearth);
    const shore = laid.shore;
    const [ax, az] = shore ? [shore.x - hx, shore.z - hz] : [1, 0];
    const length = Math.hypot(ax, az) || 1;
    if (process.env.OUTCROP !== '0') {
      // The meadow has its rock four cells under the turf: stage an outcrop the town can quarry, a
      // stepped knoll of bare stone on open ground off the side away from the water
      const houses = new Set(laid.houses.flatMap((house) => [...house.columns]));
      let placed: V3 | undefined;
      for (let k = 0; k < 48 && !placed; k++) {
        const bearing = Math.atan2(-az, -ax) + (k % 2 ? 1 : -1) * Math.floor((k + 1) / 2) * 0.2;
        for (const out of [34, 40, 46]) {
          const [cx, cz] = [Math.floor(hx + Math.cos(bearing) * out), Math.floor(hz + Math.sin(bearing) * out)];
          let ok = true;
          const g = loam.blocks.ground(cx, cz);
          // Its knoll on open grass, three cells clear of any house
          for (let dz = -8; dz <= 8 && ok; dz++) {
            for (let dx = -8; dx <= 8 && ok; dx++) {
              const [x, z] = [cx + dx, cz + dz];
              if (houses.has(columnKey(x, z))) ok = false;
              if (Math.abs(dx) > 5 || Math.abs(dz) > 5) continue;
              const top = loam.blocks.get(x, loam.blocks.ground(x, z) - 1, z);
              if (top !== Kind.grass || Math.abs(loam.blocks.ground(x, z) - g) > 1 || loam.terrain.treeAt(x, z)) ok = false;
            }
          }
          if (ok) {
            placed = [cx, g, cz];
            break;
          }
        }
      }
      if (placed) {
        const [cx, g, cz] = placed;
        const knoll = boxShape([cx - 4, g - 1, cz - 4], [9, 6, 9], Kind.stone, Mode.all);
        for (let y = 0; y < 6; y++) {
          const r = 4.6 - y * 0.75;
          for (let dz = -4; dz <= 4; dz++) for (let dx = -4; dx <= 4; dx++) if (Math.hypot(dx, dz * 1.15) <= r) mark(knoll, cx + dx, g - 1 + y, cz + dz);
        }
        loam.blocks.stamp([knoll]);
        await s.until(() => !loam.blocks.working, 900);
        await s.frames(SEEK + 30, 1);
      }
      s.notes.outcrop = placed ?? null;
    }

    if (PARTS_.includes('air')) {
      // Two days from a raised eye over the shore, framing the hearth and the work round it: the quarry, the fields and the woods
      const now = town.laid!;
      const wood = now.trees.nearest;
      const sites = [[hx, hz], ...(now.quarry ? [now.quarry.middle] : []), ...now.fields.map((field) => field.middle), ...(wood ? [[wood.x, wood.z]] : [])];
      const [tx, tz] = [sites.reduce((a, p) => a + p[0]!, 0) / sites.length, sites.reduce((a, p) => a + p[1]!, 0) / sites.length];
      const spread = Math.max(24, ...sites.map((p) => Math.hypot(p[0]! - tx, p[1]! - tz)));
      const eyeAt: V3 = [tx + (ax / length) * spread * 1.9, hy + spread * 1.7, tz + (az / length) * spread * 1.9];
      s.notes.airEye = { eye: eyeAt.map(Math.round), target: [Math.round(tx), hy, Math.round(tz)] };
      await step('life air place', async () => {
        await s.hoverAt(eyeAt);
        await s.until(() => !loam.blocks.working, 900);
        s.lookAt([tx, hy - 2, tz]);
        loam.settle();
        await s.frames(60, 1 / 60);
      });
      loam.day.hour = 6;
      const video = film(`life-air-${ROUND}`);
      const end = 2 * 24;
      await step('life air film', async () => {
        for (let n = 0; hoursRun < end; n++) {
          await s.frames(18, 0.25);
          hoursRun += (18 * 0.25) / HOUR;
          const pixels = await pixelsOf(s.shot.root, s.shot.surface.texture);
          video.add(pixels);
          if (n % 13 === 0) {
            ledger.push(tally());
            appendFileSync(steps, `  ${JSON.stringify(ledger.at(-1))}\n`);
          }
          if (n === 40 || n === 150) savePng(`town/life-air-${n}-${ROUND}`, WIDTH, HEIGHT, pixels);
        }
      }, 2_400_000);
      await video.close();
    }

    if (PARTS_.includes('grow')) {
      // Six days and more from a raised eye over the shore: the houses going up, the well, the shrine, the workshop and the granary arriving, and a house rebuilt in stone; nights at three times the pace
      const eyeAt: V3 = [hx + (ax / length) * 64, hy + 44, hz + (az / length) * 64];
      s.notes.growEye = eyeAt.map(Math.round);
      await step('life grow place', async () => {
        await s.hoverAt(eyeAt);
        await s.until(() => !loam.blocks.working, 900);
        s.lookAt([hx - (ax / length) * 6, hy - 6, hz - (az / length) * 6]);
        loam.settle();
        await s.frames(60, 1 / 60);
      });
      loam.day.hour = 6;
      const video = film(`life-grow-${ROUND}`);
      const end = GROW_DAYS * 24 + 12;
      const events: Record<string, unknown>[] = [];
      s.notes.growth = events;
      const seen = new Set<string>();
      let rebuilding = false;
      let stillIn: { file: string; frames: number } | undefined;
      let ran = 0;
      await step('life grow film', async () => {
        for (let n = 0; ran < end; n++) {
          await s.frames(18, 0.25);
          ran += (18 * 0.25) / HOUR;
          hoursRun += (18 * 0.25) / HOUR;
          const hour = loam.day.hour;
          const now = town.laid!;
          const night = hour < 5.5 || hour >= 20.5;
          for (const civic of now.civics) {
            if (seen.has(civic.kind)) continue;
            seen.add(civic.kind);
            events.push({ civic: civic.kind, day: now.days, hour: Number(hour.toFixed(1)), houses: now.houses.length });
            stillIn ??= { file: `life-grow-${civic.kind}-${ROUND}`, frames: 3 };
          }
          if (now.site?.rebuild && !rebuilding) {
            rebuilding = true;
            events.push({ rebuild: 'begun', day: now.days, hour: Number(hour.toFixed(1)), middle: middleOf(now.site.house.plot).map(Math.round) });
          }
          if (rebuilding && now.site?.rebuild && now.site.courses >= now.site.of * 0.45 && !seen.has('rebuild-mid')) {
            seen.add('rebuild-mid');
            stillIn ??= { file: `life-grow-rebuild-${ROUND}`, frames: 0 };
          }
          if (rebuilding && !now.site?.rebuild) {
            rebuilding = false;
            events.push({ rebuild: 'done', day: now.days, hour: Number(hour.toFixed(1)) });
          }
          const film = !night || n % 3 === 0;
          const still = stillIn !== undefined && stillIn.frames-- <= 0;
          if (film || still) {
            const pixels = await pixelsOf(s.shot.root, s.shot.surface.texture);
            if (film) video.add(pixels);
            if (still) {
              savePng(`town/${stillIn!.file}`, WIDTH, HEIGHT, pixels);
              s.notes[stillIn!.file] = tally();
              stillIn = undefined;
            }
          }
          if (n % 40 === 0) {
            ledger.push({ ...tally(), hands: now.hands, emptyFor: now.emptyFor, civics: now.civics.map((civic) => civic.kind), works: now.works, granary: now.granary });
            appendFileSync(steps, `  ${JSON.stringify(ledger.at(-1))}\n`);
          }
        }
      }, 2_400_000);
      savePng(`town/life-grow-end-${ROUND}`, WIDTH, HEIGHT, await pixelsOf(s.shot.root, s.shot.surface.texture));
      s.notes[`life-grow-end-${ROUND}`] = tally();
      await video.close();
      // The second cluster and the track to the woodlot, from the air
      const grown = town.laid!;
      s.notes.grown = { woodlot: grown.woodlot, second: grown.second };
      if (grown.second) await airStill(s, `life-second-${ROUND}`, [(grown.second.at[0] + hx) / 2, hy, (grown.second.at[1] + hz) / 2], 150, 70);
      if (grown.woodlot?.track) await airStill(s, `life-woodlot-${ROUND}`, [(grown.woodlot.at[0] + hx) / 2, hy, (grown.woodlot.at[1] + hz) / 2], 160, 60);
    }

    if (PARTS_.includes('civic')) {
      // Each common building by day from before its front, a little to the side and above; and the house rebuilt in stone
      loam.day.hour = 10.5;
      await s.frames(20, 0.5);
      loam.freezeHour();
      for (const civic of town.laid!.civics) {
        const [mx, mz] = civic.middle;
        // The well upwind of the hearth's smoke and clear of it
        const keep = civic.kind === 'well' ? (x: number, z: number) => Math.hypot(x - hx, z - hz) > 7 && (x - mx) * DRIFT[0] + (z - mz) * DRIFT[1] < 0 : undefined;
        await foundStill(s, `life-civic-${civic.kind}-${ROUND}`, [mx, civic.floor, mz], civic.size, civic.floor + civic.size * 0.8 + 1, civic.front, keep);
      }
      for (const [k, house] of town.laid!.rebuilt.entries()) {
        const [mx, mz] = house.middle;
        await foundStill(s, `life-civic-rebuilt-${k}-${ROUND}`, [mx, house.floor, mz], 8, house.floor + 7, house.front);
      }
      // Anyone standing well over the land, as on a roof
      s.notes.aloft = town.figures.filter((f) => f.y - (loam.terrain.landAt(Math.floor(f.x), Math.floor(f.z)) ?? f.y) > 2.5).map((f) => ({ at: [f.x, f.y, f.z].map((v) => Number(v.toFixed(1))), carry: f.carry, working: f.working }));
      loam.freezeHour();
      // Someone at a door in the late afternoon, the leaf swung in: from five cells out to one side, a little up
      loam.day.hour = 17.4;
      let open: NonNullable<typeof town.laid>['opened'] | undefined;
      for (let n = 0; n < 900; n++) {
        await s.frames(1, 1 / 10);
        const opened = town.laid!.opened;
        if (opened.length) {
          open = opened;
          break;
        }
      }
      if (open) {
        const { door, middle, floor } = open[0]!;
        const [ux, uz] = [door[0] - middle[0], door[2] - middle[1]];
        const length = Math.hypot(ux, uz);
        const eye = viewOf(loam, [door[0], floor + 1, door[2]], 5.5, 1.9, Math.atan2(uz / length, ux / length) + 0.35, 0.15);
        await s.hoverAt(eye);
        s.lookAt([door[0], floor + 1, door[2]]);
        // Framed, it waits for that door to swing again: the next to come home, or a while
        for (let n = 0; n < 1200 && !town.laid!.opened.some((other) => other.door[0] === door[0] && other.door[2] === door[2]); n++) await s.frames(1, 1 / 10);
        // The flight drifts the facing over a long wait: aim again before the grab
        s.lookAt([door[0], floor + 1, door[2]]);
        await s.frames(2, 1 / 60);
        s.lookAt([door[0], floor + 1, door[2]]);
        await s.frames(1, 1 / 60);
        const pixels = await pixelsOf(s.shot.root, s.shot.surface.texture);
        savePng(`town/life-door-${ROUND}`, WIDTH, HEIGHT, pixels);
        s.notes[`life-door-${ROUND}`] = { eye, door, hour: loam.day.hour };
      }
    }

    if (PARTS_.includes('street')) {
      // A day at the street: 1.6 up on the way to the water, twelve out, looking at the hearth and the stores
      const way = town.laid!.shoreWay;
      const [ex, ez] = way.reduce((best, point) => (Math.abs(Math.hypot(point[0] - hx, point[1] - hz) - 12) < Math.abs(Math.hypot(best[0] - hx, best[1] - hz) - 12) ? point : best), way[0] ?? [hx + 12, hz]);
      await step('life street place', async () => {
        await s.hoverAt([ex, town.standOn(Math.floor(ex), Math.floor(ez), hy) + 1.6, ez]);
        s.lookAt([hx, hy + 1, hz]);
        loam.settle();
        await s.frames(60, 1 / 60);
      });
      loam.day.hour = 5.5;
      let marketShot = false;
      const video = film(`life-street-${ROUND}`);
      await step('life street film', async () => {
        for (let n = 0; loam.day.hour < 22.5 && loam.day.hour >= 5; n++) {
          await s.frames(6, 0.25);
          hoursRun += (6 * 0.25) / HOUR;
          const pixels = await pixelsOf(s.shot.root, s.shot.surface.texture);
          video.add(pixels);
          if (n % 40 === 0) ledger.push(tally());
          if (!marketShot && loam.day.hour >= 10.5) {
            marketShot = true;
            savePng(`town/life-market-${ROUND}`, WIDTH, HEIGHT, pixels);
            s.notes[`life-market-${ROUND}`] = { hour: loam.day.hour, market: town.laid!.market };
          }
        }
      }, 2_400_000);
      await video.close();
    }

    if (PARTS_.includes('evening')) {
      // The evening at the square, at a person's height: work ending, the gathering round the fire, the houses lit and going dark one by one
      // Off the square and a little over the heads, on the bearing that sees the most houses past the fire, clear of the stores and stalls
      const houses = town.laid!.houses;
      const spots = town.laid!.spots;
      const clutter = [...Object.values(spots).map(({ at }) => [at[0], at[2]] as const), ...town.laid!.stalls.map(({ at }) => [at[0], at[2]] as const)];
      // The crates and the reed rack kept out of the frame
      const framedOut = [spots.food.at, spots.reed.at].map((at) => [at[0] + 0.5, at[2] + 0.5] as const);
      // Downwind of the fire, where the gathering leaves its ring open, so the faces round it turn to the eye
      const downwind = Math.atan2(DRIFT[1], DRIFT[0]);
      let best = { seen: -1, ux: 1, uz: 0 };
      for (let k = 0; k < 24; k++) {
        const bearing = downwind + ((k - 11.5) / 24) * 2.2;
        const [ux, uz] = [Math.cos(bearing), Math.sin(bearing)];
        const [x, z] = [hx + ux * EVENING_OUT, hz + uz * EVENING_OUT];
        if (clutter.some(([cx, cz]) => Math.hypot(cx - x, cz - z) < 4)) continue;
        if (framedOut.some(([cx, cz]) => (-ux * (cx - x) - uz * (cz - z)) / Math.hypot(cx - x, cz - z) > Math.cos(0.75) && Math.hypot(cx - x, cz - z) < 18)) continue;
        const seen = houses.filter((house) => {
          const [dx, dz] = [house.door[0] - x, house.door[2] - z];
          return (-ux * dx - uz * dz) / Math.hypot(dx, dz) > Math.cos(0.6);
        }).length;
        if (seen > best.seen) best = { seen, ux, uz };
      }
      const { ux, uz } = best;
      const [ex, ez] = [hx + ux * EVENING_OUT, hz + uz * EVENING_OUT];
      const eyeAt: V3 = [ex, town.standOn(Math.floor(ex), Math.floor(ez), hy) + 2, ez];
      const target: V3 = [hx - ux * 5, hy + 1, hz - uz * 5];
      s.notes.eveningEye = { eye: eyeAt.map((v) => Math.round(v * 10) / 10), target: target.map((v) => Math.round(v * 10) / 10) };
      await step('life evening place', async () => {
        await s.hoverAt(eyeAt);
        s.lookAt(target);
        loam.settle();
        await s.frames(60, 1 / 60);
      });
      loam.day.hour = 17.5;
      const video = film(`life-evening-${ROUND}`);
      // Dusk, late at night and past two in the morning, as hours past midnight count over 24
      const shots = [20.4, 23, 26];
      let start = 0;
      await step('life evening film', async () => {
        for (let n = 0; start < 9; n++) {
          await s.frames(2, 0.25);
          start += 0.5 / HOUR;
          hoursRun += 0.5 / HOUR;
          const pixels = await pixelsOf(s.shot.root, s.shot.surface.texture);
          video.add(pixels);
          if (n % 40 === 0) ledger.push(tally());
          const hour = 17.5 + start;
          if (shots.length && hour >= shots[0]! && hour < shots[0]! + 1) {
            savePng(`town/life-evening-${String(shots[0]).replace('.', '')}-${ROUND}`, WIDTH, HEIGHT, pixels);
            s.notes[`life-evening-${shots[0]}-${ROUND}`] = { hour: loam.day.hour, ...tally() };
            shots.shift();
          }
        }
      }, 2_400_000);
      await video.close();
    }

    if (PARTS_.includes('stills')) {
      loam.day.hour = 10;
      await s.frames(30, 0.5);
      /** A still of someone at a trade, from 4.5 cells off and 2 up, on the side clear of walls and hills. */
      const closeOn = async (file: string, wanted: (carry: string) => boolean) => {
        let figure: (typeof town.figures)[number] | undefined;
        for (let n = 0; n < 400 && !figure; n++) {
          await s.frames(4, 0.25);
          figure = town.figures.find((f) => wanted(f.carry) && f.working && f.moving < 0.1);
        }
        if (!figure) {
          s.notes[file] = 'nobody';
          return;
        }
        const at: V3 = [figure.x, figure.y, figure.z];
        loam.freezeHour();
        // An eye clear of cells, of crowns over any trunk within three, and of walls and doors within one, three at the eye
        const built = new Set([...town.laid!.houses, ...(town.laid!.site ? [town.laid!.site.house] : [])].flatMap((house) => [...house.columns]));
        const nearHouse = (x: number, z: number) => {
          for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) if (built.has(columnKey(Math.floor(x) + dx, Math.floor(z) + dz))) return true;
          return false;
        };
        const underCrown = (x: number, y: number, z: number) => {
          if (y < s.groundAt(x, z) + 1.6) return false;
          for (let dz = -3; dz <= 3; dz++) for (let dx = -3; dx <= 3; dx++) if (loam.terrain.treeAt(Math.floor(x) + dx, Math.floor(z) + dz)) return true;
          return false;
        };
        const seen = (eye: V3) => {
          for (let t = 0.15; t <= 1; t += 0.05) {
            const [x, y, z] = [at[0] + (eye[0] - at[0]) * t, at[1] + 1 + (eye[1] - at[1] - 1) * t, at[2] + (eye[2] - at[2]) * t];
            if (loam.blocks.get(Math.floor(x), Math.floor(y), Math.floor(z)) !== Kind.air) return false;
            if (t > 0.3 && (nearHouse(x, z) || underCrown(x, y, z))) return false;
          }
          for (let up = 0; up < 2; up++) if (loam.blocks.get(Math.floor(eye[0]), Math.floor(eye[1]) + up, Math.floor(eye[2])) !== Kind.air) return false;
          for (let dz = -3; dz <= 3; dz++) for (let dx = -3; dx <= 3; dx++) if (built.has(columnKey(Math.floor(eye[0]) + dx, Math.floor(eye[2]) + dz))) return false;
          return true;
        };
        // Of the clear eyes, the one on the most open side: the fewest trunks within five
        const trunks = (x: number, z: number) => {
          let count = 0;
          for (let dz = -5; dz <= 5; dz++) for (let dx = -5; dx <= 5; dx++) if (loam.terrain.treeAt(Math.floor(x) + dx, Math.floor(z) + dz)) count++;
          return count;
        };
        let eye: V3 | undefined;
        let fewest = Infinity;
        for (const out of [4.5, 6, 3.5, 8]) {
          for (let k = 0; k < 8; k++) {
            const bearing = figure.heading + Math.PI * 0.75 + k * (Math.PI / 4);
            const x = at[0] + Math.sin(bearing) * out;
            const z = at[2] + Math.cos(bearing) * out;
            const tried: V3 = [x, Math.max(at[1], s.groundAt(x, z)) + 2.2, z];
            const near = trunks(x, z) * 4 + trunks((x + at[0]) / 2, (z + at[2]) / 2);
            if (near < fewest && seen(tried)) [eye, fewest] = [tried, near];
          }
          if (eye && fewest === 0) break;
        }
        s.notes[`${file}-eye`] = eye ?? 'none';
        if (eye) {
          // The volume round the figure, as work can lie past the town's
          loam.holdAt(at);
          await s.hoverAt(eye);
          await s.capture(`${file}-${ROUND}`, [at[0], at[1] + 0.9, at[2]]);
          (s.notes[`${file}-${ROUND}`] as Record<string, unknown>).carry = figure.carry;
          loam.holdAt(hearth);
        }
        loam.freezeHour();
      };
      await closeOn('life-wood', (carry) => carry === 'axe');
      await closeOn('life-mason', (carry) => carry === 'pick');
      await closeOn('life-farm', (carry) => carry === 'hoe' || carry === 'sickle');
      await closeOn('life-fish', (carry) => carry === 'rod');
      // The quarry from above its low side, and the stores by the hearth from across the square, by day
      loam.day.hour = 11;
      await s.frames(10, 0.5);
      const q = town.laid!.quarry;
      if (q) {
        const [mx, mz] = q.middle;
        const [sx, sz] = q.stand;
        await s.hoverAt([sx + (sx - mx) * 2.5, s.groundAt(sx, sz) + 6, sz + (sz - mz) * 2.5]);
        await s.capture(`life-quarry-${ROUND}`, [mx, s.groundAt(sx, sz), mz]);
      }
      // The town from 60 up and 70 off, where its houses stand in for themselves
      await s.hoverAt([hx + 50, hy + 60, hz + 50]);
      await s.frames(30, 0.5);
      await s.capture(`life-far-${ROUND}`, [hx, hy, hz]);
      const spots = town.laid!.spots;
      const food = spots.food.at;
      await s.hoverAt([hx + (hx - food[0]) * 1.4, hy + 3.5, hz + (hz - food[2]) * 1.4]);
      await s.capture(`life-stores-${ROUND}`, [hx, hy, hz]);
    }
    ledger.push(tally());
  } finally {
    s.save();
    s.shot.destroy();
  }
}, 3_600_000);

it.runIf(VIEWS.includes('probe'))('probes the trees round the hearth by ring', async () => {
  const s = await townStage('probe');
  const { loam, hearth } = s;
  const [hx, , hz] = hearth;
  const rings: Record<string, number> = {};
  const seen = new Set<number>();
  for (let dz = -260; dz <= 260; dz++) {
    for (let dx = -260; dx <= 260; dx++) {
      const away = Math.hypot(dx, dz);
      if (away > 260) continue;
      const [x, z] = [Math.floor(hx) + dx, Math.floor(hz) + dz];
      if (!loam.terrain.treeAt(x, z) || seen.has(columnKey(x, z))) continue;
      for (let ez = -2; ez <= 2; ez++) for (let ex = -2; ex <= 2; ex++) seen.add(columnKey(x + ex, z + ez));
      const ring = `${Math.floor(away / 30) * 30}`;
      rings[ring] = (rings[ring] ?? 0) + 1;
    }
  }
  s.notes.rings = rings;
  // What styleAt reads at the hearth: the nearest water on eight bearings, and the water's share 200 round
  const wetAt = (x: number, z: number) => (loam.terrain.heightAt(x, z) ?? 99) <= SEA;
  let nearest: number | undefined;
  for (let out = 2; out <= 64 && nearest === undefined; out += 2) for (let n = 0; n < 8; n++) if (wetAt(Math.round(hx + Math.cos((n / 8) * Math.PI * 2) * out), Math.round(hz + Math.sin((n / 8) * Math.PI * 2) * out))) nearest ??= out;
  const share = (reach: number) => {
    let [water, all] = [0, 0];
    for (let dz = -reach; dz <= reach; dz += 4) for (let dx = -reach; dx <= reach; dx += 4) if (Math.hypot(dx, dz) <= reach) [all, water] = [all + 1, water + (wetAt(Math.round(hx + dx), Math.round(hz + dz)) ? 1 : 0)];
    return Number((water / all).toFixed(3));
  };
  s.notes.coast = { nearestWater: nearest, share200: share(200), share100: share(100), style: s.town.laid!.houses[0]?.plot.style, height: loam.terrain.heightAt(Math.floor(hx), Math.floor(hz)), kind: loam.terrain.surfaceAt(Math.floor(hx), Math.floor(hz))?.kind };
  await s.hoverAt([hx, hearth[1] + 260, hz - 1]);
  await s.capture(`probe-${ROUND}`, [hx, hearth[1], hz]);
  s.save();
}, 600_000);
