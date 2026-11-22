import { gltf } from '@typegpu/kit';
import { spawnSync } from 'node:child_process';
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { NIGHT_LEVEL, setNightLevel, windowLight } from '../src/households.ts';
import { Kind } from '../src/cells.ts';
import { columnKey, middleOf } from '../src/houses.ts';
import { PARTS, type Characters } from '../src/people.ts';
import { QUALITY } from '../src/scene.ts';
import { sunHeightAt } from '../src/sky.ts';
import { outputPath, pixelsOf, savePng, stage } from './shoot.ts';

/**
 * The town's look variants, each against `base`, from the same four eyes over the same 16-house
 * town, as `toy2/POLISH-BRIEF.md` sets them: `street` on the shore path 20 cells from the hearth at
 * 10:30, `square` at the hearth along the main lane at 16:00, `dusk` from the hill 200 off and 60
 * up at full dusk, `air` 300 up at 11:00, and for the night looks `night` on the street at 22:00.
 * `LOOKS` lists the variants, each a `+`-joined list of `look.ts` names or `base`, with `@level` for
 * the night looks' window level; `VIEWS` the eyes. Dusk and night hold one exposure for every variant.
 * PNGs go to shots/generated/look/, 1600 px JPEGs to `OUT` when set.
 */
const WIDTH = 1600;
const HEIGHT = 900;
const LOOKS = (process.env.LOOKS ?? 'base').split(',');
const VIEWS = (process.env.VIEWS ?? 'street,square,dusk,air').split(',');
const DEFAULT_LEVEL = NIGHT_LEVEL;
const OUT = process.env.OUT;
/** The exposures held at dusk and at night, so the variants compare. */
const DUSK_EXPOSURE = Number(process.env.DUSK_EXPOSURE ?? 3);
const NIGHT_EXPOSURE = Number(process.env.NIGHT_EXPOSURE ?? 3);
const STEP = 300_000;
const CHARACTERS = ['a', 'b', 'c', 'e', 'f', 'i', 'k', 'm', 'n', 'q'];

type V3 = [number, number, number];

async function characters(): Promise<Characters> {
  const fetchFile = async (url: string | URL) => new Response(readFileSync(fileURLToPath(url)));
  const models = await Promise.all(
    CHARACTERS.map((name) => gltf.load(new URL(`../public/town/characters/character-${name}.glb`, import.meta.url).href, { parts: PARTS, fetch: fetchFile as typeof fetch })),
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

const steps = outputPath('look/steps.txt');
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

/** Writes a still as PNG, and as a 1600 px JPEG into `OUT` when set. */
function keep(name: string, pixels: Uint8Array) {
  savePng(`look/${name}`, WIDTH, HEIGHT, pixels);
  if (!OUT) return;
  mkdirSync(OUT, { recursive: true });
  spawnSync('sips', ['-s', 'format', 'jpeg', '-s', 'formatOptions', '88', outputPath(`look/${name}.png`), '--out', `${OUT}/${name}.jpg`], { stdio: 'ignore' });
}

/** A fresh world with the town laid and grown to 16 houses under `looks`, and its eyes. */
async function lookStage(looks: string[]) {
  const shot = await stage(WIDTH, HEIGHT, { ...QUALITY.medium, light: true, town: true, characters: await characters(), aim: false, seeded: true, looks });
  const { loam } = shot;
  const { player, blocks, day } = loam;
  const light = loam.light!;
  const town = loam.town!;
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
  const groundAt = (x: number, z: number) => (blocks.holds(Math.floor(x), Math.floor(z)) ? blocks.ground(Math.floor(x), Math.floor(z)) : (loam.terrain.landAt(Math.floor(x), Math.floor(z)) ?? 0));
  const hoverAt = async (eye: readonly number[]) => {
    if (!player.flying) player.toggleFlying();
    const put = () => player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
    put();
    const [x, z] = [Math.floor(eye[0]!), Math.floor(eye[2]!)];
    await until(() => blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0, 400);
    await frames(20);
    put();
  };
  day.hour = 10;
  await until(() => light.monuments.length > 0, 900);
  const monument = light.monuments[0]!;
  await hoverAt([monument.x + 0.5, monument.top + 30, monument.z + 0.5]);
  await until(() => town.laid !== undefined, 600);
  const [hx, hy, hz] = town.laid!.hearth;
  await hoverAt([hx, hy + 25, hz]);
  await until(() => !blocks.working, 900);
  town.build(12);
  await until(() => !blocks.working, 1800);
  await frames(60);
  loam.freezeHour();

  const way = town.laid!.shoreWay;
  const [sx, sz] = way.reduce((best, point) => (Math.abs(Math.hypot(point[0] - hx, point[1] - hz) - 20) < Math.abs(Math.hypot(best[0] - hx, best[1] - hz) - 20) ? point : best), way[0] ?? [hx + 20, hz]);
  // The main lane: the bearing from the hearth that runs along the most worn path before a house
  let lane = 0;
  let most = -1;
  const houseAt = (x: number, z: number) => town.laid!.houses.some((house) => house.columns.has(columnKey(x, z)));
  for (let n = 0; n < 64; n++) {
    const bearing = (n / 64) * Math.PI * 2;
    let worn = 0;
    for (let r = 5; r < 32; r += 0.5) {
      const [x, z] = [Math.floor(hx + Math.cos(bearing) * r), Math.floor(hz + Math.sin(bearing) * r)];
      if (houseAt(x, z)) break;
      if (blocks.get(x, groundAt(x, z) - 1, z) === Kind.path) worn++;
    }
    if (worn > most) [most, lane] = [worn, bearing];
  }
  const [lx, lz] = [Math.cos(lane), Math.sin(lane)];
  const away = Math.atan2(hz - monument.z, hx - monument.x) + 0.6;
  const [fx, fz] = [hx + Math.cos(away) * 200, hz + Math.sin(away) * 200];
  const eyes: Record<string, { eye: () => V3; target: V3; hour: number; exposure?: number }> = {
    street: { eye: () => [sx, town.standOn(Math.floor(sx), Math.floor(sz), hy) + 1.6, sz], target: [hx, hy + 2, hz], hour: 10.5 },
    square: { eye: () => [hx + lx * 4.5, town.standOn(Math.floor(hx + lx * 4.5), Math.floor(hz + lz * 4.5), hy) + 1.6, hz + lz * 4.5], target: [hx + lx * 26, hy + 1.8, hz + lz * 26], hour: 16 },
    dusk: { eye: () => [fx, Math.max(hy + 60, groundAt(fx, fz) + 6), fz], target: [hx, hy + 3, hz], hour: hourAt(-0.075), exposure: DUSK_EXPOSURE },
    air: { eye: () => [hx - 150, hy + 300, hz + 150], target: [hx, hy, hz], hour: 11 },
    night: { eye: () => [sx, town.standOn(Math.floor(sx), Math.floor(sz), hy) + 1.6, sz], target: [hx, hy + 2, hz], hour: 22, exposure: NIGHT_EXPOSURE },
    // Eight cells up the shore path from the hearth, a little over head height, onto the people there
    crowd: { eye: () => [hx + (sx - hx) * 0.4, hy + 2.6, hz + (sz - hz) * 0.4], target: [hx, hy + 0.8, hz], hour: 10.5 },
  };
  // The deepest yard, from over its fence and off to a side, or the base town's first house when none
  const yard = [...(loam.dressing?.yards ?? [])].sort((a, b) => b.depth - a.depth)[0];
  if (yard) {
    const [mx, mz] = middleOf(yard.house.plot);
    const [bx, bz] = [yard.middle[0] - mx, yard.middle[2] - mz];
    const length = Math.hypot(bx, bz) || 1;
    const [ux, uz] = [bx / length, bz / length];
    eyes.yard = { eye: () => [yard.middle[0] + ux * 9 - uz * 6, yard.middle[1] + 7, yard.middle[2] + uz * 9 + ux * 6], target: [yard.middle[0], yard.middle[1] + 0.5, yard.middle[2]], hour: 10.5 };
  }
  const shoot = (file: string, view: string) =>
    step(file, async () => {
      const { eye, target, hour, exposure } = eyes[view]!;
      day.hour = hour;
      loam.expose(exposure);
      await hoverAt(eye());
      lookAt(target);
      loam.settle();
      await frames(90, 1 / 60);
      lookAt(target);
      await frames(30, 1 / 60);
      keep(file, await pixelsOf(shot.root, shot.surface.texture));
      return { eye: player.eye.map((v) => Math.round(v * 10) / 10), target: target.map((v) => Math.round(v)), hour, exposure, houses: town.laid!.houses.length, people: town.figures.length, ...facing() };
    });
  /** How many windows face the eye, and how many of those are lit with the night looks on. */
  const facing = () => {
    const panes = town.laid!.houses.flatMap((house) => house.windows.map((window) => ({ house, window })));
    const toward = panes.filter(({ window }) => window.out[0] * (player.eye[0]! - window.at[0]) + window.out[1] * (player.eye[2]! - window.at[2]) > 0);
    const lit = toward.filter(({ house, window }) => windowLight(house, window, [1, 1, 1], 1)[0] > 0);
    return { windows: panes.length, facing: toward.length, litFacing: lit.length };
  };
  /** Follows the first person `pick` finds with open ground before them, from four cells off their side at head height. */
  type Person = (typeof town.figures)[number];
  const follow = (file: string, pick: (figure: Person) => boolean) =>
    step(file, async () => {
      day.hour = 10.5;
      loam.expose(undefined);
      await frames(300, 1 / 15);
      let figure: Person | undefined;
      await until(() => (figure = town.figures.find(pick)) !== undefined, 600, 1 / 15);
      if (!figure) return { missing: true };
      const f = figure;
      // Up over a scaffold's ledgers for someone working on it
      const [out, up] = f.working ? [5.5, 3.4] : [5, 1.75];
      // At the first bearing round the figure with clear cells all the way from its head to the eye
      const clear = (angle: number) => {
        for (let t = 0.15; t <= 1.08; t += 0.06) {
          const [x, y, z] = [f.x + Math.sin(angle) * out * t, f.y + 1.1 + (up - 1.1) * t, f.z + Math.cos(angle) * out * t];
          for (const dy of [-0.4, 0.4]) if (blocks.solid(Math.floor(x), Math.floor(y + dy), Math.floor(z))) return false;
        }
        return true;
      };
      let angle = f.heading + 1.2;
      for (let k = 0; k < 16; k++) {
        const a = f.heading + 1.2 + (k % 2 ? -1 : 1) * Math.ceil(k / 2) * 0.39;
        if (clear(a)) {
          angle = a;
          break;
        }
      }
      const off = (): V3 => [f.x + Math.sin(angle) * out, f.y + up, f.z + Math.cos(angle) * out];
      await hoverAt(off());
      for (let n = 0; n < 90; n++) {
        const eye = off();
        player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]), eye[2]);
        lookAt([f.x, f.y + 1.1, f.z]);
        await frames(1, 1 / 60);
      }
      keep(file, await pixelsOf(shot.root, shot.surface.texture));
      return { at: [f.x, f.y, f.z].map((v) => Math.round(v * 10) / 10), carry: f.carry, working: f.working };
    });
  /** The steady frame at an eye: three rounds of 120 frames after a warm-up, medians of recording and of the GPU's wait. */
  const cost = (file: string, view: string) =>
    step(file, async () => {
      const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
      const { eye, target, hour, exposure } = eyes[view]!;
      day.hour = hour;
      loam.expose(exposure);
      await hoverAt(eye());
      lookAt(target);
      loam.settle();
      await frames(180, 1 / 60);
      const cpu: number[] = [];
      const gpu: number[] = [];
      for (let round = 0; round < 3; round++) {
        const times = [];
        for (let n = 0; n < 120; n++) times.push(await shot.timed());
        cpu.push(median(times.map((t) => t[0])));
        gpu.push(median(times.map((t) => t[1])));
      }
      return { record: Number(median(cpu).toFixed(2)), wait: Number(median(gpu).toFixed(2)), rounds: { cpu, gpu } };
    }, 600_000);
  return { shot, loam, town, shoot, eyes, follow, cost, hearth: [hx, hy, hz] as V3, middles: () => town.laid!.houses.map((house) => middleOf(house.plot)) };
}

it('shoots the look variants from the matched eyes', async () => {
  const notes: Record<string, unknown> = {};
  for (const variant of LOOKS) {
    // `night-a@3` holds the night looks' window level at 3
    const [named, level] = variant.split('@');
    setNightLevel(level ? Number(level) : DEFAULT_LEVEL);
    const looks = named === 'base' ? [] : named!.split('+');
    const s = await step(`stage ${variant}`, () => lookStage(looks));
    try {
      notes[variant] = { looks, hearth: s.hearth, middles: s.middles().map((m) => m.map(Math.round)) };
      notes[variant] = { ...(notes[variant] as object), yards: s.loam.dressing?.yards.length, rows: s.loam.dressing?.rows };
      for (const view of VIEWS) if (s.eyes[view]) notes[`${variant}-${view}`] = await s.shoot(`${variant}-${view}`, view);
      // `cost` times the street, the 300-up eye and the night street instead of shooting them
      if (VIEWS.includes('cost')) for (const view of ['street', 'air', 'night']) notes[`${variant}-cost-${view}`] = await s.cost(`${variant}-cost-${view}`, view);
      const roles = { water: (f: { carry: string }) => f.carry === 'bucket', errand: (f: { carry: string }) => f.carry === 'basket', builder: (f: { carry: string }) => f.carry === 'hammer', beam: (f: { carry: string }) => f.carry === 'beam' };
      for (const [role, pick] of Object.entries(roles)) if (VIEWS.includes(role)) notes[`${variant}-${role}`] = await s.follow(`${variant}-${role}`, pick as never);
    } finally {
      s.shot.destroy();
    }
  }
  writeFileSync(outputPath(`look/notes-${LOOKS.join('_').slice(0, 60)}.json`), JSON.stringify(notes, null, 1));
}, 3_600_000);
