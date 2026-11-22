import { gltf } from '@typegpu/kit';
import { spawn } from 'node:child_process';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { PARTS, type Characters } from '../src/people.ts';
import { QUALITY } from '../src/scene.ts';
import { outputPath, pixelsOf, savePng, stage } from './shoot.ts';

/**
 * Toy 6 on dawn.node, into shots/generated/found/: a fresh world from the normal spawn, its town by
 * the first monument grown to its offer, then the gable on its trestles, carried and staked, the
 * party walking out, the first house of the new town and its days, and both towns from the air.
 * One run, as `VIEWS=found`; each step logs to `found/steps.txt` and fails rather than hanging.
 */
const WIDTH = 1600;
const HEIGHT = 900;
const VIEWS = process.env.VIEWS?.split(',') ?? ['found'];
const STEP = 600_000;
const CHARACTERS = ['a', 'b', 'c', 'e', 'f', 'i', 'k', 'm', 'n', 'q'];
const steps = outputPath('found/steps.txt');

type V3 = [number, number, number];

async function characters(): Promise<Characters> {
  const fetchFile = async (url: string | URL) => new Response(readFileSync(fileURLToPath(url)));
  const models = await Promise.all(CHARACTERS.map((name) => gltf.load(new URL(`../public/town/characters/character-${name}.glb`, import.meta.url).href, { parts: PARTS, fetch: fetchFile as typeof fetch })));
  return {
    models,
    decode: async (image) => {
      const png = PNG.sync.read(Buffer.from(image.bytes));
      return { width: png.width, height: png.height, pixels: new Uint8Array(png.data) };
    },
  };
}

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

/** A fresh world from the normal spawn with the town by the first monument grown by a dozen houses, and helpers to film it. */
async function grown(width: number, height: number, found: boolean) {
  const shot = await stage(width, height, { ...QUALITY.medium, light: true, town: true, fire: true, found, characters: await characters(), aim: false, seeded: true });
  const { loam } = shot;
  const { player, blocks, terrain, day } = loam;
  const light = loam.light!;
  const town = loam.town!;
  let video: ReturnType<typeof spawn> | undefined;
  let keep = 1;
  let stepped = 0;
  let held: (() => void) | undefined;
  const frames = async (count: number, dt = 1 / 30) => {
    for (let n = 0; n < count; n++) {
      held?.();
      await shot.run(1, dt);
      if (video && stepped++ % keep === 0) video.stdin!.write(await pixelsOf(shot.root, shot.surface.texture));
    }
  };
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
  const putEye = (eye: readonly number[]) => player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
  /** Holds the eye at a point, looking at another, whatever the frames do. */
  const view = (eye: () => readonly number[], at: () => readonly number[]) => {
    if (!player.flying) player.toggleFlying();
    held = () => {
      player.velocity.fill(0);
      putEye(eye());
      lookAt(at());
    };
    held();
  };
  const film = (file: string, every = 1) => {
    keep = every;
    stepped = 0;
    video = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${width}x${height}`, '-r', '30', '-i', '-', '-c:v', 'libx264', '-crf', '21', '-preset', 'slow', '-pix_fmt', 'yuv420p', outputPath(`found/${file}.mp4`)]);
  };
  const cut = async () => {
    const done = video;
    video = undefined;
    if (!done) return;
    done.stdin!.end();
    await new Promise((resolve) => done.on('close', resolve));
  };
  day.hour = 10;
  await until(() => light.monuments.length > 0, 900);
  const monument = light.monuments[0]!;
  view(() => [monument.x + 0.5, monument.top + 30, monument.z + 0.5], () => [monument.x, monument.top, monument.z + 1]);
  await until(() => town.laid !== undefined, 900);
  const hearth = town.laid!.hearth;
  view(() => [hearth[0], hearth[1] + 25, hearth[2]], () => [hearth[0], hearth[1], hearth[2] + 1]);
  await until(() => !blocks.working, 900);
  town.build(12);
  await until(() => !blocks.working, 1800);
  await frames(60);
  return { shot, loam, frames, until, lookAt, groundAt, view, film, cut, hearth: [...hearth] as V3 };
}

it.runIf(VIEWS.includes('found'))('offers, carries, stakes, walks and founds a second town', async () => {
  const world = await grown(WIDTH, HEIGHT, true);
  const { shot, loam, frames, until, groundAt, view, film, cut } = world;
  const { player, blocks, terrain, day } = loam;
  const town = loam.town!;
  const daughter = loam.daughter!;
  const founding = loam.founding!;
  const notes: Record<string, unknown> = {};
  const log = (line: string) => ((notes.log ??= [] as string[]) as string[]).push(line);
  const capture = async (file: string) => {
    savePng(`found/${file}`, WIDTH, HEIGHT, await pixelsOf(shot.root, shot.surface.texture));
    notes[file] = { eye: player.eye.map(Math.round), hour: Number(day.hour.toFixed(2)), ...tally() };
  };
  const tally = () => ({
    stage: founding.laid.stage,
    mother: { houses: town.laid?.houses.length, roof: town.laid?.roof, people: town.figures.length, away: town.laid?.away, stores: town.laid?.stores },
    daughter: daughter.laid && { houses: daughter.laid.houses.length, people: daughter.figures.length, roof: daughter.laid.roof, site: daughter.laid.site && { courses: Number(daughter.laid.site.courses.toFixed(2)), of: daughter.laid.site.of }, stores: daughter.laid.stores, days: daughter.laid.days },
  });
  const save = () => writeFileSync(outputPath('found/notes.json'), JSON.stringify(notes, null, 1));

  try {
    // The town by the first monument, from the normal spawn, grown to a dozen houses more
    const [hx, hy, hz] = world.hearth;
    await step('offer by rule', async () => {
      if (!(await until(() => founding.laid.stage === 'offered', 90))) {
        log(`no offer by the rule: ${JSON.stringify(tally())}; offered by hand`);
        founding.offer();
      }
      log(`offered: ${JSON.stringify({ stand: founding.laid.stand, ...tally() })}`);
    });

    const stand = founding.laid.stand!;
    await step('offer', async () => {
      // Street height on the square's side, the painted face towards the eye
      const toward = [hx - stand.at[0], hz - stand.at[2]];
      const length = Math.hypot(toward[0]!, toward[1]!) || 1;
      const eye: V3 = [stand.at[0] + (toward[0]! / length) * 7 + (toward[1]! / length) * 2.5, stand.at[1] + 2.2, stand.at[2] + (toward[1]! / length) * 7 - (toward[0]! / length) * 2.5];
      view(() => eye, () => [stand.at[0], stand.at[1] + 1.6, stand.at[2]]);
      loam.settle();
      await frames(90, 1 / 60);
      await capture('offer');
    });

    // Somewhere a hearth can go: open, dry, gentle ground the light reaches, out past the town's land, that a walk reaches
    const site = await step('site', async () => {
      for (const out of [140, 160, 180, 125, 200, 220]) {
        for (let k = 0; k < 24; k++) {
          const angle = (k / 24) * Math.PI * 2;
          const [x, z] = [Math.floor(hx + Math.cos(angle) * out), Math.floor(hz + Math.sin(angle) * out)];
          if (terrain.landAt(x, z) === undefined) continue;
          player.position[1] = groundAt(x, z) + 1;
          if (founding.why(x, z)) continue;
          const way = town.wayTo([x + 0.5, z + 0.5]);
          if (way?.reached) return { x, z, way: way.line.length };
        }
      }
      throw new Error('no site found');
    });
    log(`site: ${JSON.stringify(site)}`);

    await step('stake', async () => {
      // Lift it from the square, fly out with it, a refused set-down on the way, then stake it
      const toHearth = [hx - stand.at[0], hz - stand.at[2]];
      const length = Math.hypot(toHearth[0]!, toHearth[1]!) || 1;
      const start: V3 = [stand.at[0] + (toHearth[0]! / length) * 4, stand.at[1] + 1.8, stand.at[2] + (toHearth[1]! / length) * 4];
      view(() => start, () => [stand.at[0], stand.at[1] + 1.4, stand.at[2]]);
      await frames(30);
      film('stake');
      await frames(45);
      if (!founding.haul()) throw new Error('the gable was not lifted');
      await frames(30);
      // Turn to the site and rise
      const [sx, sz] = [site.x + 0.5, site.z + 0.5];
      const ground = groundAt(site.x, site.z);
      const path = (u: number): V3 => {
        const e = u * u * (3 - 2 * u);
        const lift = Math.sin(Math.PI * u) * 22;
        return [start[0] + (sx - start[0]) * e, start[1] + (ground + 3 - start[1]) * e + lift, start[2] + (sz - start[2]) * e];
      };
      let u = 0;
      const total = 330;
      view(() => path(Math.min(1, u)), () => {
        const ahead = path(Math.min(1, u + 0.08));
        const at = path(Math.min(1, u));
        // Near the end, look down at the ground ahead, where the glimmer shows
        const dip = Math.max(0, (u - 0.75) * 4);
        return [ahead[0] + (ahead[0] - at[0]) * 3, ahead[1] - 4 - dip * 6, ahead[2] + (ahead[2] - at[2]) * 3];
      });
      for (let n = 0; n < total; n++) {
        u = (n + 1) / total;
        await frames(1);
        // Halfway, over the town's own land, a set-down is refused
        if (n === 70) {
          founding.haul();
          log(`set down in flight: ${founding.laid.stage}, "${founding.prompt}"`);
        }
      }
      // Stand at the site, the ground ahead in view, glimmering
      const facingSite = Math.atan2(sx - start[0], sz - start[2]);
      const back: V3 = [sx - Math.sin(facingSite) * 4, ground + 2.6, sz - Math.cos(facingSite) * 4];
      view(() => back, () => [sx, ground + 0.3, sz]);
      await frames(40);
      const staked = founding.haul();
      log(`staked: ${staked} ${JSON.stringify(founding.laid)}`);
      await frames(60);
      await cut();
      if (founding.laid.stage !== 'walking') throw new Error(`not staked: ${founding.laid.stage}`);
    });

    await step('party', async () => {
      const party = founding.laid.party;
      const lead = () => town.figures[party[0]!]!;
      loam.pace = 8;
      view(() => [lead().x + 14, lead().y + 16, lead().z + 22], () => [lead().x, lead().y + 1, lead().z]);
      await frames(20);
      film('party', 2);
      const arrived = await until(() => founding.laid.stage === 'founded', 2400);
      await cut();
      log(`party arrived: ${arrived} ${JSON.stringify(tally())}`);
      if (!arrived) throw new Error('the party did not arrive');
    }, 1_200_000);

    await step('founded', async () => {
      const [sx, sz] = [site.x + 0.5, site.z + 0.5];
      const ground = groundAt(site.x, site.z);
      let up = 22;
      let out = 34;
      view(() => [sx + out * 0.6, ground + up, sz + out * 0.8], () => [sx, ground, sz]);
      await until(() => daughter.laid !== undefined, 600);
      log(`daughter laid: ${JSON.stringify(tally())}`);
      // The first house goes up by day, as builders work
      day.hour = 7.5;
      loam.pace = 16;
      film('founded', 2);
      // The first house rising
      await until(() => (daughter.laid?.houses.length ?? 0) > 0 && !daughter.laid?.site, 2400);
      log(`first house: ${JSON.stringify(tally())}`);
      await frames(60);
      await capture('first-house');
      // Then up to 60 and days compressed
      for (let n = 0; n < 90; n++) {
        up += (60 - up) / 30;
        out += (80 - out) / 30;
        await frames(1);
      }
      loam.pace = 64;
      for (let n = 0; n < 900; n++) {
        await frames(1);
        if (n % 300 === 0) log(`days: ${JSON.stringify(tally())}`);
      }
      await cut();
      log(`after days: ${JSON.stringify(tally())}`);
    }, 1_800_000);

    await step('two towns', async () => {
      loam.pace = 1;
      day.hour = 11;
      const [sx, sz] = [site.x + 0.5, site.z + 0.5];
      const middle: V3 = [(hx + sx) / 2, hy, (hz + sz) / 2];
      const apart = Math.hypot(sx - hx, sz - hz);
      const [ux, uz] = [(sx - hx) / apart, (sz - hz) / apart];
      // Off to the side of the line between them and back, 350 up, both towns in the lower half
      view(() => [middle[0] - uz * 420, hy + 350, middle[2] + ux * 420], () => middle);
      await frames(120);
      await until(() => !blocks.working, 600);
      loam.settle();
      await frames(60, 1 / 60);
      await capture('two-towns');
    });
  } finally {
    await cut();
    save();
    shot.destroy();
  }
}, 7_200_000);

/**
 * The second town's cost, under `gpu-lock time`: the frame at 2560 by 1440 with both towns and with
 * the first alone, at each town's street and from 400 up between them, interleaved as `COST` lists
 * them (`two,one,two` by default). The new town's site comes from the first `two` run.
 */
const COSTED = (process.env.COST?.split(',') ?? ['two', 'one', 'two']) as ('two' | 'one')[];

it.runIf(VIEWS.includes('cost'))('times the frame with the second town and without it', async () => {
  const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
  const results: Record<string, unknown> = {};
  let eyes: Record<string, { eye: V3; target: V3 }> | undefined;
  try {
    for (const [n, kind] of COSTED.entries()) {
      const world = await grown(2560, 1440, kind === 'two');
      const { shot, loam, frames, until, groundAt, view } = world;
      const [hx, hy, hz] = world.hearth;
      try {
        if (kind === 'two') {
          const founding = loam.founding!;
          const daughter = loam.daughter!;
          if (founding.laid.stage !== 'offered') founding.offer();
          const stand = founding.laid.stand!;
          view(() => [stand.at[0] + 2, stand.at[1] + 1.6, stand.at[2]], () => stand.at);
          await frames(2);
          founding.haul();
          let site: { x: number; z: number } | undefined;
          for (const out of [140, 160, 180, 125, 200, 220]) {
            for (let k = 0; k < 24 && !site; k++) {
              const angle = (k / 24) * Math.PI * 2;
              const [x, z] = [Math.floor(hx + Math.cos(angle) * out), Math.floor(hz + Math.sin(angle) * out)];
              if (loam.terrain.landAt(x, z) !== undefined && !founding.why(x, z) && loam.town!.wayTo([x + 0.5, z + 0.5])?.reached) site = { x, z };
            }
            if (site) break;
          }
          if (!site) throw new Error('no site');
          const ground = groundAt(site.x, site.z);
          view(() => [site.x + 0.5, ground + 2.6, site.z + 4.5], () => [site.x + 0.5, ground, site.z + 0.5]);
          await frames(2);
          founding.haul();
          loam.pace = 16;
          if (!(await until(() => daughter.laid !== undefined, 3000))) throw new Error(`not founded: ${founding.laid.stage}`);
          loam.pace = 1;
          daughter.build(6);
          await until(() => !loam.blocks.working, 1800);
          if (!eyes) {
            const [dx, dy, dz] = daughter.laid!.hearth;
            const apart = Math.hypot(dx - hx, dz - hz);
            const [ux, uz] = [(dx - hx) / apart, (dz - hz) / apart];
            const middle: V3 = [(hx + dx) / 2, hy, (hz + dz) / 2];
            eyes = {
              // The first town's street, looking away from the new one, which stands far behind; and the new town's, looking back at the first
              first: { eye: [hx - ux * 14, hy + 1.8, hz - uz * 14], target: [hx, hy + 1.5, hz] },
              second: { eye: [dx + ux * 14, dy + 1.8, dz + uz * 14], target: [dx, dy + 1.5, dz] },
              high: { eye: [middle[0] - uz * 420, hy + 400, middle[2] + ux * 420], target: middle },
            };
            results.eyes = eyes;
            results.second = { site, houses: daughter.laid!.houses.length, people: daughter.figures.length };
          }
        }
        loam.day.hour = 10.5;
        if (!loam.frozen.hour) loam.freezeHour();
        for (const [name, { eye, target }] of Object.entries(eyes!)) {
          view(() => [eye[0], Math.max(eye[1], groundAt(eye[0], eye[2]) + 1.8), eye[2]], () => target);
          loam.settle();
          await until(() => !loam.blocks.working, 600);
          await frames(180, 1 / 60);
          const cpu: number[] = [];
          const gpu: number[] = [];
          for (let round = 0; round < 5; round++) {
            const times = [];
            for (let k = 0; k < 120; k++) times.push(await shot.timed());
            cpu.push(median(times.map((t) => t[0])));
            gpu.push(median(times.map((t) => t[1])));
          }
          const busy: number[] = [];
          for (let round = 0; round < 5; round++) busy.push(await shot.busy(120));
          const label = `${kind}#${n} ${name}`;
          results[label] = { record: Number(median(cpu).toFixed(2)), wait: Number(median(gpu).toFixed(2)), busy: Number(median(busy).toFixed(2)), rounds: { busy: busy.map((v) => Number(v.toFixed(2))) } };
          appendFileSync(steps, `  ${label}: record ${median(cpu).toFixed(2)} ms, wait ${median(gpu).toFixed(2)} ms, busy ${median(busy).toFixed(2)} ms\n`);
        }
      } finally {
        shot.destroy();
      }
    }
  } finally {
    writeFileSync(outputPath('found/notes-cost.json'), JSON.stringify(results, null, 1));
  }
}, 3_600_000);
