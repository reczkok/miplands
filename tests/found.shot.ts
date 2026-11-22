import { gltf } from '@typegpu/kit';
import { execFileSync, spawn } from 'node:child_process';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { PARTS, type Characters } from '../src/people.ts';
import { QUALITY } from '../src/scene.ts';
import { SEA } from '../src/cells.ts';
import { styleAt, type Land } from '../src/buildings.ts';
import { corridorOf } from '../src/trade.ts';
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
export async function grown(width: number, height: number, found: boolean) {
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
  const free = () => (held = undefined);
  return { shot, loam, frames, until, lookAt, groundAt, view, free, film, cut, hearth: [...hearth] as V3 };
}

/**
 * The country a far hearth is staked in: a target 330 to 470 cells from the town, the highest gentle
 * dry ground or ground of another style that a walk reaches, and the relays placed out to it until
 * the light reaches it.
 */
export async function country(world: Awaited<ReturnType<typeof grown>>, log: (line: string) => void) {
  const { loam, frames, until, groundAt, view } = world;
  const { player, blocks, terrain } = loam;
  const town = loam.town!;
  const [hx, hy, hz] = world.hearth;
  // Out over the country, 330 to 470 cells from the town: the highest gentle dry ground, or ground of another style, that a walk reaches
  const land: Land = { ground: (x, z) => groundAt(x, z), surface: (x, z) => terrain.surfaceAt(x, z)?.kind, tree: (x, z) => terrain.treeAt(x, z) === true };
  const home = styleAt(land, hx, hz);
  const target = await step('target', async () => {
    const coarse = (x: number, z: number) => terrain.heightAt(x, z) ?? -1;
    const scored: { x: number; z: number; score: number; style: string }[] = [];
    for (const out of [330, 380, 430, 470]) {
      for (let k = 0; k < 48; k++) {
        const angle = (k / 48) * Math.PI * 2;
        const [x, z] = [Math.floor(hx + Math.cos(angle) * out), Math.floor(hz + Math.sin(angle) * out)];
        const h = coarse(x, z);
        if (h <= SEA + 2) continue;
        if ([[10, 0], [-10, 0], [0, 10], [0, -10], [20, 20], [-20, 20], [20, -20], [-20, -20]].some(([dx, dz]) => Math.abs(coarse(x + dx!, z + dz!) - h) > (Math.abs(dx!) > 10 ? 6 : 3))) continue;
        const style = styleAt(land, x, z);
        scored.push({ x, z, style, score: Math.min(60, Math.abs(h - hy)) + (style !== home ? 40 : 0) });
      }
    }
    scored.sort((a, b) => b.score - a.score);
    for (const one of scored.slice(0, 8)) {
      const way = town.wayTo([one.x + 0.5, one.z + 0.5]);
      log(`candidate ${JSON.stringify(one)}: way ${way?.reached} ${way?.line.length}`);
      if (way?.reached) return one;
    }
    throw new Error('no target over the country');
  });
  log(`target: ${JSON.stringify(target)}, home style ${home}`);

  /** Stands the player on the ground at a column, once the volume holds it. */
  const standAt = async (x: number, z: number) => {
    view(() => [x + 0.5, (terrain.heightAt(x, z) ?? 200) + 60, z + 0.5], () => [x + 0.5, 0, z + 1.5]);
    await until(() => blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0 && !blocks.working, 600);
    world.free();
    if (player.flying) player.toggleFlying();
    player.position.splice(0, 3, x + 0.5, blocks.ground(x, z) + 0.01, z + 0.5);
    await frames(15);
  };

  // Relays out from the monument towards it, until the light reaches it
  const relays = await step('relays', async () => {
    const monument = loam.light!.monuments[0]!;
    let [px, pz] = [monument.x, monument.z];
    const feet: V3[] = [];
    for (let n = 0; n < 5 && !loam.light!.reaches(target.x, target.z); n++) {
      const heading = Math.atan2(target.x - px, target.z - pz);
      const left = Math.hypot(target.x - px, target.z - pz);
      let placed = false;
      for (const turn of [0, 0.3, -0.3, 0.6, -0.6]) {
        for (const reach of [Math.min(200, left), Math.min(150, left)]) {
          const [x, z] = [Math.round(px + Math.sin(heading + turn) * reach), Math.round(pz + Math.cos(heading + turn) * reach)];
          const h = terrain.heightAt(x, z) ?? SEA;
          if (h <= SEA + 1) continue;
          await standAt(x, z);
          if (terrain.treeAt(x, z) !== false) continue;
          const before = loam.light!.nodes.length;
          loam.light!.use();
          await frames(4);
          if (loam.light!.nodes.length === before) continue;
          if (loam.light!.debug().steps.at(-1)! < Infinity) {
            [px, pz] = [x, z];
            feet.push([x, blocks.ground(x, z), z]);
            placed = true;
            break;
          }
          loam.light!.use();
          await frames(4);
        }
        if (placed) break;
      }
      if (!placed) break;
    }
    return feet;
  });
  log(`relays: ${JSON.stringify(relays)}, reaches target ${loam.light!.reaches(target.x, target.z)}`);
  return { target, relays, standAt, land, home };
}

it.runIf(VIEWS.includes('found'))('offers, carries, stakes, walks and founds a second town', async () => {
  const world = await grown(WIDTH, HEIGHT, true);
  const { shot, loam, frames, until, groundAt, view, film, cut } = world;
  const { player, blocks, day } = loam;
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
    hearth: { lit: founding.laid.lit, dawns: founding.laid.dawns },
    mother: { houses: town.laid?.houses.length, roof: town.laid?.roof, people: town.figures.length, away: town.laid?.away, stores: town.laid?.stores },
    trade: loam.trade && { lap: loam.trade.laid.lap, laps: loam.trade.laid.laps.length, last: loam.trade.laid.laps.at(-1), short: { mother: town.short(), daughter: daughter.short() } },
    daughter: daughter.laid && { houses: daughter.laid.houses.length, people: daughter.figures.length, roof: daughter.laid.roof, fields: daughter.laid.fields.length, roles: daughter.laid.roles, why: daughter.laid.why, lacking: daughter.laid.site?.lacking, site: daughter.laid.site && { courses: Number(daughter.laid.site.courses.toFixed(2)), of: daughter.laid.site.of }, stores: daughter.laid.stores, days: daughter.laid.days },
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
      const eye: V3 = [stand.at[0] + (toward[0]! / length) * 12 + (toward[1]! / length) * 3.5, stand.at[1] + 2.2, stand.at[2] + (toward[1]! / length) * 12 - (toward[0]! / length) * 3.5];
      view(() => eye, () => [stand.at[0], stand.at[1] + 1.6, stand.at[2]]);
      loam.settle();
      await frames(90, 1 / 60);
      await capture('offer');
    });

    const { target, standAt, land } = await country(world, log);

    /**
     * An eye `out` cells from a point and `up` over it, on the side the land lies lowest between
     * them, kept over the ground along the way so no hill stands in between.
     */
    const eyeOver = (at: readonly number[], up: number, out: number, street = false): V3 => {
      let best: { eye: V3; score: number } | undefined;
      for (let k = 0; k < 24; k++) {
        const angle = (k / 24) * Math.PI * 2;
        const [ex, ez] = [at[0]! + Math.sin(angle) * out, at[2]! + Math.cos(angle) * out];
        let high = -Infinity;
        for (let t = 0.15; t <= 1; t += 0.05) high = Math.max(high, groundAt(at[0]! + (ex - at[0]!) * t, at[2]! + (ez - at[2]!) * t));
        const under = groundAt(ex, ez);
        const y = street ? under + 1.7 : Math.max(at[1]! + up, high + 6);
        // A street eye wants level ground and a clear line; a high one the least climb over the land
        // and no wall beside it
        const near = [-3, -2, -1, 0, 1, 2, 3];
        const walled = street && near.some((dx) => near.some((dz) => groundAt(ex + dx, ez + dz) > under + 2));
        const score = street ? -Math.abs(under - at[1]!) * 3 - Math.max(0, high - at[1]! - 1.5) * 4 - (walled ? 50 : 0) : -(y - at[1]! - up) - Math.max(0, high - y + 3) * 10;
        if (!best || score > best.score) best = { eye: [ex, y, ez], score };
      }
      return best!.eye;
    };

    // The hearth's ground near the target: a column the light and the open-ground rule both take, and a walk reaches
    const site = await step('site', async () => {
      await standAt(target.x, target.z);
      for (let ring = 0; ring <= 40; ring += 4) {
        for (let k = 0; k < Math.max(1, ring * 2); k++) {
          const angle = (k / Math.max(1, ring * 2)) * Math.PI * 2;
          const [x, z] = [Math.floor(target.x + Math.cos(angle) * ring), Math.floor(target.z + Math.sin(angle) * ring)];
          if (!blocks.holds(x, z) || founding.why(x, z)) continue;
          const way = town.wayTo([x + 0.5, z + 0.5]);
          if (way?.reached) return { x, z, way: way.line.length, style: styleAt(land, x, z), why: undefined };
        }
      }
      throw new Error(`no site by the target: ${founding.why(target.x, target.z)}`);
    });
    log(`site: ${JSON.stringify(site)}, ${Math.round(Math.hypot(site.x - hx, site.z - hz))} from the town`);

    await step('stake', async () => {
      // Lift it from the square, fly out with it over the country, a refused set-down on the way, then stake it
      const toHearth = [hx - stand.at[0], hz - stand.at[2]];
      const length = Math.hypot(toHearth[0]!, toHearth[1]!) || 1;
      const start: V3 = [stand.at[0] + (toHearth[0]! / length) * 4, stand.at[1] + 1.8, stand.at[2] + (toHearth[1]! / length) * 4];
      view(() => start, () => [stand.at[0], stand.at[1] + 1.4, stand.at[2]]);
      await until(() => !blocks.working, 600);
      await frames(30);
      film('stake');
      await frames(45);
      if (!founding.haul()) throw new Error('the gable was not lifted');
      await frames(30);
      const [sx, sz] = [site.x + 0.5, site.z + 0.5];
      const ground = groundAt(site.x, site.z);
      const cruise = Math.max(hy, ground) + 45;
      // It ends four cells short of the site, facing it, so the ground ahead is the site
      const across = Math.hypot(sx - start[0], sz - start[2]);
      const [ex, ez] = [sx - ((sx - start[0]) / across) * 4, sz - ((sz - start[2]) / across) * 4];
      const path = (u: number): V3 => {
        const e = u * u * (3 - 2 * u);
        const up = Math.min(1, u * 6, (1 - u) * 6);
        return [start[0] + (ex - start[0]) * e, start[1] + (groundAt(ex, ez) + 4.5 - start[1]) * e + (cruise - Math.max(start[1], ground)) * up, start[2] + (ez - start[2]) * e];
      };
      let u = 0;
      const total = 480;
      view(() => path(Math.min(1, u)), () => {
        const ahead = path(Math.min(1, u + 0.06));
        const at = path(Math.min(1, u));
        const [tx, tz] = [ahead[0] + (ahead[0] - at[0]) * 3, ahead[2] + (ahead[2] - at[2]) * 3];
        return u > 0.88 ? [sx, ground + 1.5, sz] : [tx, groundAt(tx, tz) + 1, tz];
      });
      for (let n = 0; n < total; n++) {
        u = (n + 1) / total;
        await frames(1);
        // Over the town's own country, a set-down is refused
        if (n === 90) {
          founding.haul();
          log(`set down in flight: ${founding.laid.stage}, "${founding.prompt}"`);
        }
      }
      await frames(40);
      const staked = founding.haul();
      log(`staked: ${staked} ${JSON.stringify(founding.laid)} "${founding.prompt}"`);
      await frames(60);
      await cut();
      if (founding.laid.stage !== 'walking') throw new Error(`not staked: ${founding.laid.stage}`);
    });

    await step('party', async () => {
      const party = founding.laid.party;
      const lead = () => town.figures[party[0]!]!;
      // Back over the square while the party gathers in file, the morning they set out
      day.hour = 7;
      loam.pace = 4;
      view(() => [lead().x + 10, lead().y + 14, lead().z + 10], () => [lead().x, lead().y + 1, lead().z]);
      await until(() => (town.laid?.leaving ?? 0) > 0 && party.every((n) => town.figures[n]!.moving > 0.5), 1200);
      // Then behind them, 28 up, over the country, the crossing compressed
      let [dx, dz] = [0, 1];
      let [lx, lz] = [lead().x, lead().z];
      view(
        () => {
          const { x, z } = lead();
          const [mx, mz] = [x - lx, z - lz];
          const moved = Math.hypot(mx, mz);
          if (moved > 0.05) [dx, dz] = [dx * 0.97 + (mx / moved) * 0.03, dz * 0.97 + (mz / moved) * 0.03];
          [lx, lz] = [x, z];
          const off = Math.hypot(dx, dz) || 1;
          return [x - (dx / off) * 20, Math.max(lead().y, groundAt(x - (dx / off) * 20, z - (dz / off) * 20)) + 22, z - (dz / off) * 20];
        },
        () => {
          const off = Math.hypot(dx, dz) || 1;
          return [lead().x + (dx / off) * 6, lead().y, lead().z + (dz / off) * 6];
        },
      );
      // The crossing takes most of a day at this pace: the sun is held at mid-morning while it is filmed
      loam.pace = 16;
      day.hour = 9;
      if (!loam.frozen.hour) loam.freezeHour();
      film('party', 2);
      const arrived = await until(() => founding.laid.stage === 'founded', 6000);
      await frames(60);
      await cut();
      loam.freezeHour();
      log(`party arrived: ${arrived} ${JSON.stringify(tally())}`);
      if (!arrived) throw new Error('the party did not arrive');
    }, 1_800_000);

    await step('founded', async () => {
      const [sx, sz] = [site.x + 0.5, site.z + 0.5];
      const ground = groundAt(site.x, site.z);
      let eye = eyeOver([sx, ground, sz], 22, 34);
      view(() => eye, () => [sx, ground, sz]);
      await until(() => daughter.laid !== undefined, 600);
      log(`daughter laid: ${JSON.stringify(tally())}`);
      // The first house goes up by day, as builders work
      day.hour = 7.5;
      loam.pace = 16;
      film('founded', 2);
      // The first house rising
      await until(() => (daughter.laid?.houses.length ?? 0) > 0 && !daughter.laid?.site, 2400);
      log(`first house: ${JSON.stringify(tally())}`);
      const hour = day.hour;
      day.hour = 11;
      await frames(45);
      await capture('first-house');
      day.hour = hour;
      // Then up to 60 and days compressed
      const from = eye;
      const to = eyeOver([sx, ground, sz], 60, 80);
      for (let n = 0; n < 90; n++) {
        const e = (n + 1) / 90;
        eye = [from[0] + (to[0] - from[0]) * e, from[1] + (to[1] - from[1]) * e, from[2] + (to[2] - from[2]) * e];
        await frames(1);
      }
      loam.pace = 64;
      for (let n = 0; n < 900; n++) {
        await frames(1);
        if (n % 300 === 0) log(`days: ${JSON.stringify(tally())}`);
      }
      await cut();
      // On, unfilmed, to the street's day
      await until(() => (daughter.laid?.days ?? 0) >= 5, 3000);
      log(`after days: ${JSON.stringify(tally())}`);
      const debug = loam.light!.debug();
      log(`light: reaches site ${loam.light!.reaches(site.x, site.z)}, hearths ${JSON.stringify(debug.hearths)}, nodes ${JSON.stringify(loam.light!.nodes.map((node) => ({ at: node.at.map(Math.round), step: node.step, lit: node.lit, range: node.range })))}`);
    }, 1_800_000);

    await step('daughter street', async () => {
      // The new town at street height, by day, its hearth and houses ahead
      loam.pace = 1;
      day.hour = 10.5;
      const hearth = daughter.laid!.hearth;
      const eye = eyeOver(hearth, 1.7, 16, true);
      view(() => eye, () => [hearth[0], hearth[1] + 2.5, hearth[2]]);
      await until(() => !blocks.working, 600);
      loam.settle();
      await frames(90, 1 / 60);
      await capture('daughter-street');
    });

    await step('two towns', async () => {
      loam.pace = 1;
      day.hour = 11;
      const [sx, sz] = [site.x + 0.5, site.z + 0.5];
      const middle: V3 = [(hx + sx) / 2, hy, (hz + sz) / 2];
      const apart = Math.hypot(sx - hx, sz - hz);
      const [ux, uz] = [(sx - hx) / apart, (sz - hz) / apart];
      // Off to the side of the line between them, 460 over the first town, both towns and the country between in view
      const side = apart * 0.75;
      view(() => [middle[0] - uz * side, hy + 460, middle[2] + ux * side], () => [middle[0] + uz * 30, middle[1], middle[2] - ux * 30]);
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
          // The found view's site: out over the country, the relays placed, the nearest column a hearth takes
          const { target, standAt } = await country(world, () => undefined);
          await standAt(target.x, target.z);
          let site: { x: number; z: number } | undefined;
          for (let ring = 0; ring <= 40 && !site; ring += 4) {
            for (let k = 0; k < Math.max(1, ring * 2) && !site; k++) {
              const angle = (k / Math.max(1, ring * 2)) * Math.PI * 2;
              const [x, z] = [Math.floor(target.x + Math.cos(angle) * ring), Math.floor(target.z + Math.sin(angle) * ring)];
              if (loam.blocks.holds(x, z) && !founding.why(x, z) && loam.town!.wayTo([x + 0.5, z + 0.5])?.reached) site = { x, z };
            }
          }
          if (!site) throw new Error('no site');
          const ground = groundAt(site.x, site.z);
          view(() => [site.x + 0.5, ground + 2.6, site.z + 4.5], () => [site.x + 0.5, ground, site.z + 0.5]);
          await frames(2);
          founding.haul();
          loam.pace = 64;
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
        } else {
          // The same relays out over the country, so the light is the same in both
          await country(world, () => undefined);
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

/**
 * The trade's cost, as `VIEWS=tradecost`: one world founded at the country site, with a lap under
 * way, then with the trade stopped and no lap, then a lap again, from the new town's street and from
 * 400 up between the towns. The trade's own update and each lap's way search are timed on the CPU.
 */
it.runIf(VIEWS.includes('tradecost'))('times the frame with a lap of trade under way and without one', async () => {
  const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
  const high = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length * 0.99)]!;
  const results: Record<string, unknown> = {};
  const world = await grown(2560, 1440, true);
  const { shot, loam, frames, until, groundAt, view } = world;
  const founding = loam.founding!;
  const daughter = loam.daughter!;
  const trade = loam.trade!;
  const light = loam.light!;
  const town = loam.town!;
  const [hx, hy, hz] = world.hearth;
  const ms = (from: bigint) => Number(process.hrtime.bigint() - from) / 1e6;
  // The setup renders under a load hold; the measuring alone under a time hold, its stamp kept with the numbers
  const lock = (...words: string[]) => execFileSync('gpu-lock', words, { encoding: 'utf8' });
  const stamps: string[] = [];
  const timed = async (measuring: () => Promise<void>) => {
    lock('load', 'end', 'found-trade-setup');
    lock('time', 'begin', 'found-trade', 'trade cost');
    try {
      await measuring();
    } finally {
      stamps.push(lock('time', 'end', 'found-trade').trim());
      lock('load', 'begin', 'found-trade-setup', 'trade cost setup');
    }
  };
  lock('load', 'begin', 'found-trade-setup', 'trade cost setup');
  try {
    if (founding.laid.stage !== 'offered') founding.offer();
    const stand = founding.laid.stand!;
    view(() => [stand.at[0] + 2, stand.at[1] + 1.6, stand.at[2]], () => stand.at);
    await frames(2);
    founding.haul();
    const { target, standAt } = await country(world, () => undefined);
    await standAt(target.x, target.z);
    let site: { x: number; z: number } | undefined;
    for (let ring = 0; ring <= 40 && !site; ring += 4) {
      for (let k = 0; k < Math.max(1, ring * 2) && !site; k++) {
        const angle = (k / Math.max(1, ring * 2)) * Math.PI * 2;
        const [x, z] = [Math.floor(target.x + Math.cos(angle) * ring), Math.floor(target.z + Math.sin(angle) * ring)];
        if (loam.blocks.holds(x, z) && !founding.why(x, z) && town.wayTo([x + 0.5, z + 0.5])?.reached) site = { x, z };
      }
    }
    if (!site) throw new Error('no site');
    const ground = groundAt(site.x, site.z);
    view(() => [site.x + 0.5, ground + 2.6, site.z + 4.5], () => [site.x + 0.5, ground, site.z + 0.5]);
    await frames(2);
    founding.haul();
    // The trade's own update, timed on the CPU, and stopped while `on` is false
    let on = true;
    const spent: number[] = [];
    const update = trade.update;
    trade.update = (dt: number) => {
      if (!on) return;
      const began = process.hrtime.bigint();
      update(dt);
      spent.push(ms(began));
    };
    loam.pace = 64;
    if (!(await until(() => daughter.laid !== undefined, 3000))) throw new Error(`not founded: ${founding.laid.stage}`);
    const [dx, dy, dz] = daughter.laid!.hearth;
    const apart = Math.hypot(dx - hx, dz - hz);
    const [ux, uz] = [(dx - hx) / apart, (dz - hz) / apart];
    const middle: V3 = [(hx + dx) / 2, hy, (hz + dz) / 2];
    const eyes = {
      second: { eye: [dx + ux * 14, dy + 1.8, dz + uz * 14] as V3, target: [dx, dy + 1.5, dz] as V3 },
      high: { eye: [middle[0] - uz * 420, hy + 400, middle[2] + ux * 420] as V3, target: middle },
    };
    /** Runs the towns on, watched from over the new town as the link view does, until a lap is under way and its carriers walk the way, a third along it. */
    const lapUnderWay = async () => {
      view(() => [dx + 20, dy + 30, dz + 20], () => [dx, dy, dz]);
      on = true;
      loam.pace = 64;
      if (loam.frozen.hour) loam.freezeHour();
      if (!(await until(() => trade.laid.lap !== undefined, 12000))) throw new Error('no lap');
      const lap = trade.laid.lap!;
      const from = lap.from === 0 ? town : daughter;
      const lead = () => from.figures[lap.members[0]!]!;
      const start = trade.laid.way![0]!;
      await until(() => Math.hypot(lead().x - start[0], lead().z - start[1]) > lap.length / 3, 6000);
      return lap;
    };
    const measure = async (label: string) => {
      loam.pace = 1;
      loam.day.hour = 10.5;
      if (!loam.frozen.hour) loam.freezeHour();
      for (const [name, { eye, target }] of Object.entries(eyes)) {
        view(() => [eye[0], Math.max(eye[1], groundAt(eye[0], eye[2]) + 1.8), eye[2]], () => target);
        loam.settle();
        await until(() => !loam.blocks.working, 600);
        await frames(120, 1 / 60);
        spent.length = 0;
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
        const key = `${label} ${name}`;
        results[key] = {
          record: Number(median(cpu).toFixed(2)),
          wait: Number(median(gpu).toFixed(2)),
          busy: Number(median(busy).toFixed(2)),
          update: spent.length ? { median: Number(median(spent).toFixed(4)), p99: Number(high(spent).toFixed(4)), most: Number(Math.max(...spent).toFixed(4)), calls: spent.length } : undefined,
          lap: trade.laid.lap && { carriers: trade.laid.lap.members.length, out: trade.laid.lap.out },
        };
        appendFileSync(steps, `  ${key}: record ${median(cpu).toFixed(2)} ms, busy ${median(busy).toFixed(2)} ms, update ${JSON.stringify((results[key] as { update?: unknown }).update)}\n`);
      }
    };
    // Each lap's search for its way, kept in the light: the one cost a lap adds at its start
    const search = () => {
      const runs: number[] = [];
      let reached = 0;
      for (const kind of ['logs', 'food'] as const) {
        const [x, , z] = daughter.laid!.spots[kind].at;
        for (let k = 0; k < 5; k++) {
          const began = process.hrtime.bigint();
          const way = town.wayTo([x, z], corridorOf(() => light.nodes, [[hx, hz], [x, z]]));
          runs.push(ms(began));
          if (way?.reached) reached++;
        }
      }
      return { median: Number(median(runs).toFixed(2)), most: Number(Math.max(...runs).toFixed(2)), runs: runs.length, reached };
    };
    await lapUnderWay();
    results.search = search();
    await timed(() => measure('lap#0'));
    // Home, and no lap after it while the trade is stopped
    loam.pace = 64;
    if (loam.frozen.hour) loam.freezeHour();
    view(() => [dx + 20, dy + 30, dz + 20], () => [dx, dy, dz]);
    await until(() => trade.laid.lap === undefined, 12000);
    on = false;
    await timed(() => measure('none#1'));
    await lapUnderWay();
    await timed(() => measure('lap#2'));
    // The same search with the eye 400 up, where the volume holds the land between the towns coarser
    results.searchHigh = search();
    // The next lap with the eye kept 400 up: it walks the last way found
    const before = trade.laid.laps.length;
    on = true;
    loam.pace = 64;
    if (loam.frozen.hour) loam.freezeHour();
    view(() => eyes.high.eye, () => eyes.high.target);
    results.lapFromHigh = (await until(() => trade.laid.laps.length > before, 12000)) ? trade.laid.laps.at(-1) : 'none';
    results.second = { houses: daughter.laid!.houses.length, people: daughter.figures.length, laps: trade.laid.laps.length };
  } finally {
    lock('load', 'end', 'found-trade-setup');
    results.stamps = stamps;
    writeFileSync(outputPath('found/notes-tradecost.json'), JSON.stringify(results, null, 1));
    shot.destroy();
  }
}, 3_600_000);

/**
 * Toy 6's link, as `VIEWS=link`: the same world founded quickly, a still of the gable carried and
 * of the hearth sunk into its slope, then the first lap of trade followed out and met at the new
 * town, a relay lighting a shorter way and the next lap taking it, and the worn way from the air.
 */
it.runIf(VIEWS.includes('link'))('trades along the lit way between the towns', async () => {
  const world = await grown(WIDTH, HEIGHT, true);
  const { shot, loam, frames, until, groundAt, view, film, cut } = world;
  const { player, blocks, day } = loam;
  const town = loam.town!;
  const daughter = loam.daughter!;
  const founding = loam.founding!;
  const trade = loam.trade!;
  const light = loam.light!;
  const notes: Record<string, unknown> = {};
  const log = (line: string) => ((notes.log ??= [] as string[]) as string[]).push(line);
  const tally = () => ({
    hour: Number(day.hour.toFixed(2)),
    lap: trade.laid.lap,
    laps: trade.laid.laps,
    short: { mother: town.short(), daughter: daughter.short() },
    mother: { houses: town.laid?.houses.length, stores: town.laid?.stores },
    daughter: daughter.laid && { houses: daughter.laid.houses.length, people: daughter.figures.length, stores: daughter.laid.stores, site: daughter.laid.site && { courses: Number(daughter.laid.site.courses.toFixed(2)), of: daughter.laid.site.of, lacking: daughter.laid.site.lacking }, days: daughter.laid.days },
  });
  const capture = async (file: string) => {
    savePng(`found/${file}`, WIDTH, HEIGHT, await pixelsOf(shot.root, shot.surface.texture));
    notes[file] = { eye: player.eye.map(Math.round), ...tally() };
  };
  const save = () => writeFileSync(outputPath('found/notes-link.json'), JSON.stringify(notes, null, 1));
  const lengthOf = (line: readonly (readonly number[])[]) => line.reduce((sum, point, k) => sum + (k ? Math.hypot(point[0]! - line[k - 1]![0]!, point[1]! - line[k - 1]![1]!) : 0), 0);
  /** Behind and over a figure, along the way it walks. */
  const follow = (figure: () => { x: number; y: number; z: number }, back: number, up: number) => {
    let [dx, dz] = [0, 1];
    let [lx, lz] = [figure().x, figure().z];
    view(
      () => {
        const { x, y, z } = figure();
        const [mx, mz] = [x - lx, z - lz];
        const moved = Math.hypot(mx, mz);
        if (moved > 0.05) [dx, dz] = [dx * 0.97 + (mx / moved) * 0.03, dz * 0.97 + (mz / moved) * 0.03];
        [lx, lz] = [x, z];
        const off = Math.hypot(dx, dz) || 1;
        return [x - (dx / off) * back, Math.max(y, groundAt(x - (dx / off) * back, z - (dz / off) * back)) + up, z - (dz / off) * back];
      },
      () => {
        const off = Math.hypot(dx, dz) || 1;
        return [figure().x + (dx / off) * 6, figure().y, figure().z + (dz / off) * 6];
      },
    );
  };

  try {
    const [hx, hy, hz] = world.hearth;
    const site = await step('found quickly', async () => {
      if (founding.laid.stage !== 'offered') founding.offer();
      const stand = founding.laid.stand!;
      view(() => [stand.at[0] + 2, stand.at[1] + 1.6, stand.at[2]], () => stand.at);
      await frames(2);
      if (!founding.haul()) throw new Error('the gable was not lifted');
      const { target, standAt } = await country(world, log);
      await standAt(target.x, target.z);
      for (let ring = 0; ring <= 48; ring += 4) {
        for (let k = 0; k < Math.max(1, ring * 2); k++) {
          const angle = (k / Math.max(1, ring * 2)) * Math.PI * 2;
          const [x, z] = [Math.floor(target.x + Math.cos(angle) * ring), Math.floor(target.z + Math.sin(angle) * ring)];
          if (blocks.holds(x, z) && !founding.why(x, z) && town.wayTo([x + 0.5, z + 0.5])?.reached) return { x, z };
        }
      }
      throw new Error(`no site by the target: ${founding.why(target.x, target.z)}`);
    });
    log(`site: ${JSON.stringify(site)}, ${Math.round(Math.hypot(site.x - hx, site.z - hz))} from the town`);

    await step('stake and hearth', async () => {
      const ground = groundAt(site.x, site.z);
      view(() => [site.x + 0.5, ground + 4.5, site.z + 4.5], () => [site.x + 0.5, ground, site.z + 0.5]);
      await frames(2);
      founding.haul();
      if (founding.laid.stage !== 'walking') throw new Error(`not staked: ${founding.laid.stage} "${founding.prompt}"`);
      // The hearthstone set into its slope, from the downhill side
      const [sx, , sz] = founding.laid.hearth!;
      let low = { x: sx + 4, z: sz + 4, g: Infinity };
      for (let k = 0; k < 8; k++) {
        const b = (k / 8) * Math.PI * 2;
        const [x, z] = [sx + Math.cos(b) * 5, sz + Math.sin(b) * 5];
        if (groundAt(x, z) < low.g) low = { x, z, g: groundAt(x, z) };
      }
      view(() => [low.x, low.g + 2.4, low.z], () => [sx, groundAt(sx, sz), sz]);
      await until(() => !blocks.working, 300);
      loam.settle();
      await frames(60, 1 / 60);
      await capture('hearth');
    });

    await step('party, broadside', async () => {
      const party = founding.laid.party;
      const lead = () => town.figures[party[0]!]!;
      day.hour = 9;
      if (!loam.frozen.hour) loam.freezeHour();
      loam.pace = 8;
      view(() => [lead().x + 10, lead().y + 14, lead().z + 10], () => [lead().x, lead().y + 1, lead().z]);
      await until(() => (town.laid?.leaving ?? 0) > 0 && party.every((n) => town.figures[n]!.moving > 0.5), 1200);
      await frames(240);
      // From behind and above, then from the side
      follow(lead, 9, 6);
      await frames(60);
      await capture('broadside');
      const side = () => {
        const { x, y, z, heading } = lead();
        return [x + Math.cos(heading) * 9, y + 3, z - Math.sin(heading) * 9];
      };
      view(side, () => [lead().x, lead().y + 1.5, lead().z]);
      await frames(20);
      await capture('broadside-side');
      loam.pace = 64;
      if (!(await until(() => founding.laid.stage === 'founded', 6000))) throw new Error('the party did not arrive');
      loam.freezeHour();
      const [sx, sy, sz] = founding.laid.hearth!;
      view(() => [sx + 20, sy + 24, sz + 20], () => [sx, sy, sz]);
      await until(() => daughter.laid !== undefined, 600);
      loam.pace = 16;
      await until(() => (daughter.laid?.houses.length ?? 0) > 0 && !daughter.laid?.site, 3000);
      log(`first house: ${JSON.stringify(tally())}`);
    });

    // The first lap: wait for it, unfilmed, then follow its carriers out a stretch and meet them at the town they carry to
    await step('trade', async () => {
      loam.pace = 64;
      const [sx, sy, sz] = daughter.laid!.hearth;
      view(() => [sx + 20, sy + 30, sz + 20], () => [sx, sy, sz]);
      if (!(await until(() => trade.laid.lap !== undefined, 9000))) throw new Error(`no lap: ${JSON.stringify(tally())}`);
      const lap = trade.laid.lap!;
      log(`lap out: ${JSON.stringify(tally())}`);
      const from = lap.from === 0 ? town : daughter;
      const lead = () => from.figures[lap.members[0]!]!;
      if (day.hour < 7 || day.hour > 16) day.hour = 8;
      loam.pace = 4;
      follow(lead, 14, 9);
      await until(() => lead().moving > 0.5, 600);
      film('trade-a', 2);
      loam.pace = 12;
      await frames(420);
      await cut();
      // On, unfilmed, until they near the new town: out to it, or home to it with what they fetched
      const [tx, ty, tz] = daughter.laid!.hearth;
      const homeward = lap.from === 1;
      loam.pace = 64;
      view(() => [tx + 18, ty + 22, tz + 18], () => [tx, ty, tz]);
      await until(() => (!homeward || trade.laid.lap?.home === true) && Math.hypot(lead().x - tx, lead().z - tz) < 70, 9000);
      log(`lap near the new town: ${JSON.stringify(tally())}`);
      if (day.hour < 7 || day.hour > 16.5) day.hour = 9;
      // The hour is held while it's filmed, so the loads come in by day
      if (!loam.frozen.hour) loam.freezeHour();
      const [ex, ey, ez] = [tx + (lead().x - tx) * 0.2 + 16, ty + 20, tz + (lead().z - tz) * 0.2 + 16];
      view(() => [ex, ey, ez], () => [tx + (lead().x - tx) * 0.3, ty, tz + (lead().z - tz) * 0.3]);
      loam.pace = 8;
      film('trade-b', 2);
      await until(() => (homeward ? trade.laid.lap === undefined : trade.laid.lap?.home === true), 3000);
      log(`loads set down at the new town: ${JSON.stringify(tally())}`);
      // The new town's carriers take them on to its site
      view(() => [ex, ey, ez], () => [tx, ty, tz]);
      await frames(600);
      await cut();
      loam.freezeHour();
      log(`after the lap: ${JSON.stringify(tally())}`);

    }, 1_800_000);
    await new Promise<void>((done, fail) => {
      const join = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-i', outputPath('found/trade-a.mp4'), '-i', outputPath('found/trade-b.mp4'), '-filter_complex', '[0:v][1:v]concat=n=2:v=1[v]', '-map', '[v]', '-c:v', 'libx264', '-crf', '21', '-preset', 'slow', '-pix_fmt', 'yuv420p', outputPath('found/trade.mp4')]);
      join.on('close', (code) => (code === 0 ? done() : fail(new Error(`concat ${code}`))));
    });

    // Lighting a shorter way: the network relit round by the east, laps on the dogleg, then a relay on the gap and the next lap straight
    await step('shortcut light', async () => {
      const [dx, , dz] = daughter.laid!.hearth;
      const apart = Math.hypot(dx - hx, dz - hz);
      const [ux, uz] = [(dx - hx) / apart, (dz - hz) / apart];
      /** A column `t` along the line from the town to the new one and `side` off it, west positive. */
      const along = (t: number, side: number): [number, number] => [Math.floor(hx + (dx - hx) * t - uz * side), Math.floor(hz + (dz - hz) * t + ux * side)];
      const ends: [number, number][] = [
        [hx, hz],
        [dx, dz],
      ];
      const store = daughter.laid!.spots.food.at;
      const lit = () => town.wayTo([store[0], store[2]], corridorOf(() => light.nodes, ends));
      /** Stands on a column and uses a light there: sets a relay, or takes back the one stood on. Says whether a lit relay stands there after. */
      const use = async (x: number, z: number) => {
        await until(() => !light.debug().searching, 3000);
        view(() => [x + 0.5, groundAt(x, z) + 60, z + 0.5], () => [x + 0.5, 0, z + 1.5]);
        await until(() => blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0 && !blocks.working, 600);
        world.free();
        if (player.flying) player.toggleFlying();
        player.position.splice(0, 3, x + 0.5, blocks.ground(x, z) + 0.01, z + 0.5);
        await frames(15);
        const count = light.nodes.length;
        light.use();
        await frames(4);
        return light.nodes.length > count && light.debug().steps.at(-1)! < Infinity;
      };
      /** Sets a relay at the first column that lights and keeps `holds`, taking back those that don't. */
      const relay = async (columns: [number, number][], holds = () => true) => {
        for (const at of columns) {
          if (await use(...at)) {
            if (holds()) return [at[0], blocks.ground(...at), at[1]] as V3;
            await use(...at);
          } else if (light.nodes.some((node) => Math.floor(node.at[0]!) === at[0] && Math.floor(node.at[2]!) === at[1])) await use(...at);
        }
        throw new Error(`no relay lit at ${JSON.stringify(columns)}`);
      };
      // Wait out the lap under way, so the next starts on the new lights, and set them in the morning, once the dawn search has run
      loam.pace = 64;
      await until(() => trade.laid.lap === undefined, 9000);
      if (day.hour < 7 || day.hour > 16) day.hour = 9;
      await until(() => !light.debug().searching, 3000);
      const straight = lit();
      for (const node of light.nodes.filter((one) => !one.monument)) {
        for (let k = 0; k < 4 && light.nodes.includes(node); k++) await use(node.foot![0], node.foot![2]);
        if (light.nodes.includes(node)) throw new Error(`the relay at ${node.foot} was not taken back`);
      }
      await relay([along(0.75, -190), along(0.7, -180), along(0.8, -170), along(0.85, -180)]);
      await relay([along(0.98, -90), along(1.0, -100), along(1.05, -80), along(0.95, -110)], () => light.reaches(dx, dz));
      const round = lit();
      log(`nodes round by the east: ${JSON.stringify(light.nodes.map(({ at, step, range, monument, foot }) => ({ at: at.map(Math.round), step, range, monument: monument !== undefined, foot })))}`);
      log(`ways: straight ${straight && Math.round(lengthOf(straight.line))}, round by the east ${round?.reached && Math.round(lengthOf(round.line))}`);
      if (!round?.reached) throw new Error('no lit way round by the east');

      // The dogleg lap, met at its bend
      const before = trade.laid.laps.length;
      const side = ([x, z]: readonly number[]) => (z! - hz) * ux - (x! - hx) * uz;
      const bend = round.line.reduce((east, point) => (side(point) < side(east) ? point : east));
      const bendAt: V3 = [bend[0], groundAt(...bend), bend[1]];
      view(() => [bendAt[0] + 40, bendAt[1] + 70, bendAt[2] + 20], () => bendAt);
      if (!(await until(() => trade.laid.laps.length > before, 9000))) throw new Error(`no dogleg lap: ${JSON.stringify(tally())}`);
      const dogleg = trade.laid.lap!;
      log(`dogleg lap: ${JSON.stringify(trade.laid.laps.at(-1))}`);
      const lead = (lap: typeof dogleg) => () => (lap.from === 0 ? town : daughter).figures[lap.members[0]!]!;
      const near = (figure: () => { x: number; z: number }, at: V3, most: number) => Math.hypot(figure().x - at[0], figure().z - at[2]) < most;
      await until(() => near(lead(dogleg), bendAt, 80), 9000);
      if (day.hour < 7 || day.hour > 16.5) day.hour = 9;
      loam.pace = 8;
      // Behind the carriers as they go round the bend
      follow(lead(dogleg), 22, 16);
      film('shortcut-a', 2);
      await until(() => near(lead(dogleg), bendAt, 15), 1200);
      await until(() => !near(lead(dogleg), bendAt, 60), 1200);
      await cut();

      // A relay set on the gap, once the dogleg lap is home, filmed as it lights
      loam.pace = 64;
      await until(() => trade.laid.lap === undefined, 9000);
      const [px, pz] = along(0.72, 0);
      let low = groundAt(px, pz);
      const eye = () => [px + 14.5, Math.max(low, groundAt(px + 14, pz + 14)) + 9, pz + 14.5];
      const foot = () => [px + 0.5, low + 2, pz + 0.5];
      view(eye, foot);
      await until(() => blocks.ready && blocks.holds(px, pz) && blocks.ground(px, pz) > 0 && !blocks.working, 600);
      low = groundAt(px, pz);
      await until(() => !light.debug().searching, 3000);
      if (day.hour < 7 || day.hour > 16.5) day.hour = 9;
      loam.pace = 1;
      await frames(20);
      film('shortcut-b', 1);
      await frames(30);
      const count = light.nodes.length;
      world.free();
      if (player.flying) player.toggleFlying();
      player.position.splice(0, 3, px + 0.5, blocks.ground(px, pz) + 0.01, pz + 0.5);
      light.use();
      view(eye, foot);
      await frames(120);
      await cut();
      if (light.nodes.length === count || light.debug().steps.at(-1)! === Infinity) throw new Error('the relay on the gap did not light');
      const placed: V3 = [px, blocks.ground(px, pz), pz];
      const short = lit();
      log(`relay on the gap at ${placed}: the lit way now ${short?.reached && Math.round(lengthOf(short.line))}, steps ${light.nodes.map((node) => node.step)}`);

      // The next lap, met where it passes the new relay
      const after = trade.laid.laps.length;
      loam.pace = 64;
      view(() => [placed[0] + 30, placed[1] + 50, placed[2] + 30], () => placed);
      if (!(await until(() => trade.laid.laps.length > after, 9000))) throw new Error(`no next lap: ${JSON.stringify(tally())}`);
      const next = trade.laid.lap!;
      log(`next lap: ${JSON.stringify(trade.laid.laps.at(-1))}, steps ${light.nodes.map((node) => node.step)}`);
      for (const kind of ['logs', 'stone', 'food'] as const) {
        const [x, , z] = daughter.laid!.spots[kind].at;
        const way = town.wayTo([x, z], corridorOf(() => light.nodes, [[hx, hz], [x, z]]));
        log(`  lit way to the ${kind} spot at ${[x, z].map(Math.round)}: ${way?.reached && Math.round(lengthOf(way.line))}`);
      }
      await until(() => near(lead(next), placed, 90), 9000);
      if (day.hour < 7 || day.hour > 16.5) day.hour = 9;
      loam.pace = 8;
      view(() => [placed[0] + 28, placed[1] + 40, placed[2] + 28], () => [lead(next)().x, lead(next)().y, lead(next)().z]);
      film('shortcut-c', 2);
      await until(() => !near(lead(next), placed, 90) && near(lead(next), placed, 100), 1500);
      await frames(60);
      await cut();
    }, 3_600_000);
    await new Promise<void>((done, fail) => {
      const join = spawn('ffmpeg', ['-y', '-loglevel', 'error', ...['a', 'b', 'c'].flatMap((part) => ['-i', outputPath(`found/shortcut-${part}.mp4`)]), '-filter_complex', '[0:v][1:v][2:v]concat=n=3:v=1[v]', '-map', '[v]', '-c:v', 'libx264', '-crf', '21', '-preset', 'slow', '-pix_fmt', 'yuv420p', outputPath('found/shortcut-light.mp4')]);
      join.on('close', (code) => (code === 0 ? done() : fail(new Error(`concat ${code}`))));
    });

    await step('link air', async () => {
      // The eye passes over the way once, so the volume takes its columns and wears them in
      const way = trade.laid.way!;
      loam.pace = 16;
      for (let k = 0; k < way.length; k += 12) {
        const [x, z] = way[k]!;
        view(() => [x, groundAt(x, z) + 50, z], () => [x, 0, z + 1]);
        await frames(8);
      }
      loam.pace = 1;
      day.hour = 11;
      const [dx, , dz] = daughter.laid!.hearth;
      const middle: V3 = [(hx + dx) / 2, hy, (hz + dz) / 2];
      const apart = Math.hypot(dx - hx, dz - hz);
      const [ux, uz] = [(dx - hx) / apart, (dz - hz) / apart];
      view(() => [middle[0] - uz * apart * 0.6, Math.max(hy, groundAt(dx, dz)) + 400, middle[2] + ux * apart * 0.6], () => middle);
      await frames(120);
      await until(() => !blocks.working, 600);
      loam.settle();
      await frames(60, 1 / 60);
      await capture('link-air');
    });
  } finally {
    save();
    shot.destroy();
  }
}, 7_200_000);
