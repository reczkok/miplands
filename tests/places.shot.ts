import { gltf } from '@typegpu/kit';
import { spawnSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { Kind, SEA } from '../src/cells.ts';
import { cellOf, columnKey, middleOf, type House, type Use } from '../src/houses.ts';
import { ALPINE, SNOW } from '../src/land.ts';
import { PARTS, type Characters } from '../src/people.ts';
import { QUALITY, SPAWN } from '../src/scene.ts';
import { sunHeightAt, towards } from '../src/sky.ts';
import { findEye, spread, type Eye, type Subject, type World } from './eyes.ts';
import { outputPath, pixelsOf, savePng, stage } from './shoot.ts';

/**
 * Stage 2's proof across places, as `toy2/POLISH-BRIEF.md` sets it: a hamlet founded at each of
 * seven sites the harness finds in the land (meadow, forest edge, coast, red rock, steep slope,
 * lakeshore, high ground near snow), built to about twelve buildings of every kind with
 * `town.build`, from the stage 1 eyes: `street`, `square`, `dusk` and `air`. With `KINDS=1` each
 * kind also gets a close-up, three-quarter at eye height at noon, where it first stands.
 * `SITES` and `VIEWS` pick; the found sites are kept in shots/generated/places/sites.json, found
 * again with `REFIND=1`. PNGs go to shots/generated/places/, 1600 px JPEGs to `OUT` when set.
 */
const WIDTH = 1600;
const HEIGHT = 900;
const ALL = ['meadow', 'forest', 'coast', 'redrock', 'slope', 'lake', 'high'] as const;
type SiteName = (typeof ALL)[number];
const SITES = (process.env.SITES?.split(',') ?? ALL) as SiteName[];
const VIEWS = (process.env.VIEWS ?? 'street,square,dusk,air').split(',');
const KINDS = process.env.KINDS === '1';
/** The looks each run is staged with, a comma between runs; `base` for none. */
const VARIANTS = (process.env.LOOKS ?? 'depth-a+depth-b+wear+yards+night-b+people').split(',');
const OUT = process.env.OUT;
const STEP = 300_000;
const CHARACTERS = ['a', 'b', 'c', 'e', 'f', 'i', 'k', 'm', 'n', 'q'];
/** The order a hamlet raises its buildings in, so twelve show every kind; a boat shed early by water. */
const SCHEDULE: Use[] = ['cottage', 'hall', 'well', 'cottage', 'smithy', 'longhouse', 'workroom', 'granary', 'stalls', 'sawpit', 'shrine', 'mill', 'chapel', 'cottage', 'cottage', 'hall', 'cottage'];

type V3 = [number, number, number];
interface Found {
  x: number;
  z: number;
}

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

function hourAt(height: number) {
  let hour = 12;
  while (hour < 23 && sunHeightAt(hour) > height) hour += 0.01;
  return Number(hour.toFixed(2));
}

const steps = outputPath('places/steps.txt');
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

function keep(name: string, pixels: Uint8Array) {
  savePng(`places/${name}`, WIDTH, HEIGHT, pixels);
  if (!OUT) return;
  mkdirSync(dirname(`${OUT}/${name}`), { recursive: true });
  spawnSync('sips', ['-s', 'format', 'jpeg', '-s', 'formatOptions', '88', outputPath(`places/${name}.png`), '--out', `${OUT}/${name}.jpg`], { stdio: 'ignore' });
}

async function placeStage(at: () => Found | undefined, uses?: (n: number) => Use, looks: string[] = VARIANTS[0]!.split('+')) {
  const shot = await stage(WIDTH, HEIGHT, { ...QUALITY.medium, light: true, town: true, characters: await characters(), aim: false, seeded: true, looks, hamlet: { at, uses } });
  const { loam } = shot;
  const { player, blocks } = loam;
  const frames = (count: number, dt = 1 / 30) => shot.run(count, dt);
  // Blocks fill on the wall clock, so each wait gives them time between frames
  const until = async (done: () => boolean, most: number, dt = 1 / 30) => {
    for (let n = 0; n < most && !done(); n++) {
      await frames(1, dt);
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    return done();
  };
  const hoverAt = async (eye: readonly number[]) => {
    if (!player.flying) player.toggleFlying();
    const put = () => player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
    put();
    const [x, z] = [Math.floor(eye[0]!), Math.floor(eye[2]!)];
    // At least a few seconds, so the volume and the levels have moved before their state is read
    const began = Date.now();
    await until(() => Date.now() - began > 3000 && blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0 && !blocks.working, 4000);
    await frames(20);
    put();
  };
  const lookAt = (target: readonly number[]) => {
    const eye = player.eye;
    const [dx, dy, dz] = [target[0]! - eye[0], target[1]! - eye[1], target[2]! - eye[2]];
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
  };
  // The toy holds the player on its first monument's top until the blocks have laid it
  await until(() => loam.light!.monuments.length > 0, 3000);
  const monument = loam.light!.monuments[0]!;
  await hoverAt([monument.x + 0.5, monument.top + 30, monument.z + 0.5]);
  return { shot, loam, frames, until, hoverAt, lookAt };
}

/**
 * The sites, found on the land the levels read back round the spawn: each the nearest column that
 * passes its test on the coarse maps, then the best hearth within 60 cells of it on the finest.
 */
async function findSites(): Promise<Record<SiteName, Found | undefined>> {
  const s = await placeStage(() => undefined);
  try {
    const { terrain } = s.loam;
    const [sx, sz] = [SPAWN.position[0], SPAWN.position[2]];
    s.loam.day.hour = 11;
    await s.hoverAt([sx, 200, sz]);
    await s.until(() => terrain.heightAt(sx + 3000, sz) !== undefined, 900);
    await s.frames(60);
    const h = (x: number, z: number) => terrain.heightAt(Math.floor(x), Math.floor(z));
    const k = (x: number, z: number) => terrain.surfaceAt(Math.floor(x), Math.floor(z))?.kind;
    const disk = (x: number, z: number, r: number, each: (x: number, z: number) => void) => {
      const step = Math.max(2, r / 5);
      for (let dz = -r; dz <= r; dz += step) for (let dx = -r; dx <= r; dx += step) if (Math.hypot(dx, dz) <= r) each(x + dx, z + dz);
    };
    const wet = (x: number, z: number, r: number) => {
      let [w, all] = [0, 0];
      disk(x, z, r, (px, pz) => {
        all++;
        if ((h(px, pz) ?? SEA + 1) <= SEA) w++;
      });
      return w / all;
    };
    const relief = (x: number, z: number, r: number) => {
      let [lo, hi] = [Infinity, -Infinity];
      disk(x, z, r, (px, pz) => {
        const g = h(px, pz);
        if (g === undefined || g <= SEA) return;
        [lo, hi] = [Math.min(lo, g), Math.max(hi, g)];
      });
      return hi - lo;
    };
    const snowNear = (x: number, z: number) => {
      let any = false;
      for (let n = 0; n < 24 && !any; n++) for (const r of [80, 160]) if (k(x + Math.cos(n * 0.26) * r, z + Math.sin(n * 0.26) * r) === Kind.snow) any = true;
      return any;
    };
    const tests: Record<SiteName, (x: number, z: number, g: number, kind: number | undefined) => boolean> = {
      meadow: (x, z, g, kind) => kind === Kind.grass && g > SEA + 12 && g < SEA + 260 && relief(x, z, 24) <= 3 && wet(x, z, 90) === 0,
      forest: (x, z, g, kind) => kind === Kind.grass && g > SEA + 12 && g < ALPINE.treeline - 150 && relief(x, z, 20) <= 4 && wet(x, z, 60) === 0,
      coast: (x, z, g, kind) => (kind === Kind.sand || kind === Kind.grass) && g >= SEA + 2 && g <= SEA + 9 && relief(x, z, 10) <= 3 && wet(x, z, 40) > 0.25 && wet(x, z, 40) < 0.55 && wet(x, z, 300) > 0.35,
      redrock: (x, z, _g, kind) => kind === Kind.clay && relief(x, z, 20) <= 4 && wet(x, z, 60) === 0,
      slope: (x, z, g, kind) => (kind === Kind.grass || kind === Kind.soil) && g < ALPINE.treeline - 100 && relief(x, z, 14) >= 6 && relief(x, z, 14) <= 14 && wet(x, z, 80) === 0,
      lake: (x, z, g, kind) => kind === Kind.grass && g >= SEA + 2 && g <= SEA + 12 && relief(x, z, 10) <= 3 && wet(x, z, 40) > 0.12 && wet(x, z, 40) < 0.45 && wet(x, z, 300) < 0.12,
      high: (x, z, g, kind) => kind !== Kind.snow && g > SNOW.line - 260 && g < SNOW.line - 40 && relief(x, z, 24) <= 14 && snowNear(x, z),
    };
    const coarse: Record<string, Found[]> = {};
    for (let r = 64; r < 6400; r += r < 3200 ? 32 : 64) {
      const around = Math.ceil((Math.PI * 2 * r) / 48);
      for (let n = 0; n < around; n++) {
        const [x, z] = [sx + Math.cos((n / around) * Math.PI * 2) * r, sz + Math.sin((n / around) * Math.PI * 2) * r];
        const g = h(x, z);
        if (g === undefined || g <= SEA) continue;
        const kind = k(x, z);
        for (const name of ALL) {
          const list = (coarse[name] ??= []);
          if (list.length >= 6 || list.some((other) => Math.hypot(other.x - x, other.z - z) < 300)) continue;
          if (tests[name](x, z, g, kind)) list.push({ x: Math.round(x), z: Math.round(z) });
        }
      }
    }
    appendFileSync(steps, `  coarse ${JSON.stringify(coarse)}\n`);
    // On the finest level: a dry, even hearth with no tree on it, the forest's at a wood's edge
    const found = {} as Record<SiteName, Found | undefined>;
    const taken: Found[] = [];
    for (const name of ALL) {
      for (const candidate of (coarse[name] ?? []).filter((c) => taken.every((t) => Math.hypot(t.x - c.x, t.z - c.z) > 300))) {
        await s.hoverAt([candidate.x, (h(candidate.x, candidate.z) ?? SEA) + 40, candidate.z]);
        await s.until(() => terrain.landAt(candidate.x, candidate.z) !== undefined && terrain.treeAt(candidate.x + 60, candidate.z) !== undefined, 600);
        await s.frames(30);
        const land = (x: number, z: number) => terrain.landAt(x, z);
        let best: (Found & { score: number }) | undefined;
        const why = { unknown: 0, wet: 0, rough: 0, other: 0, least: Infinity };
        const [wide, by] = name === 'high' ? [120, 6] : [60, 4];
        for (let dz = -wide; dz <= wide; dz += by) {
          for (let dx = -wide; dx <= wide; dx += by) {
            const [x, z] = [candidate.x + dx, candidate.z + dz];
            let [lo, hi, wetCells, treesNear, all] = [Infinity, -Infinity, 0, 0, 0];
            const halves = [0, 0, 0, 0];
            for (let oz = -30; oz <= 30; oz += 3) {
              for (let ox = -30; ox <= 30; ox += 3) {
                const out = Math.hypot(ox, oz);
                if (out > 30) continue;
                const g = land(x + ox, z + oz);
                if (g === undefined) continue;
                all++;
                if (g <= SEA) wetCells++;
                else if (out < 14) [lo, hi] = [Math.min(lo, g), Math.max(hi, g)];
                if (terrain.treeAt(x + ox, z + oz)) {
                  if (out < 10) treesNear += 10;
                  halves[ox > 0 ? 0 : 1]! += 1;
                  halves[oz > 0 ? 2 : 3]! += 1;
                }
              }
            }
            const centre = land(x, z);
            if (centre === undefined || all === 0) {
              why.unknown++;
              continue;
            }
            if (centre <= SEA + 1) {
              why.wet++;
              continue;
            }
            const share = wetCells / all;
            const rise = hi - lo;
            const edge = Math.max(Math.abs(halves[0]! - halves[1]!), Math.abs(halves[2]! - halves[3]!));
            const trees = halves[0]! + halves[1]!;
            let score: number | undefined;
            if (name === 'slope') score = rise >= 5 && rise <= 12 ? -Math.abs(rise - 7) - treesNear : undefined;
            else if (name === 'high') score = rise <= 16 ? -rise - treesNear : undefined;
            else if (rise > (name === 'redrock' ? 6 : 4)) score = undefined;
            else if (name === 'forest') score = trees >= 8 && edge >= 5 && treesNear === 0 ? edge - rise : undefined;
            else if (name === 'coast' || name === 'lake') score = share > 0.08 && share < 0.4 ? -Math.abs(share - 0.2) * 20 - rise - treesNear - trees * 0.5 : undefined;
            else score = trees <= 6 ? -rise - treesNear - trees - share * 40 : undefined;
            why.least = Math.min(why.least, rise);
            if (score === undefined) why.other++;
            if (score !== undefined && (!best || score > best.score)) best = { x, z, score };
          }
        }
        appendFileSync(steps, `  refine ${name} ${candidate.x},${candidate.z} ${best ? best.score.toFixed(1) : 'none'} land ${land(candidate.x, candidate.z)} ${JSON.stringify(why)}\n`);
        if (best) {
          found[name] = { x: best.x, z: best.z };
          taken.push(best);
          break;
        }
      }
    }
    return found;
  } finally {
    s.shot.destroy();
  }
}

/** Every kind's close-up is taken at the first site it stands at; a cottage at each. */
const shotKinds = new Set<string>();

/** The eyes the first variant's cost run took, so every variant is timed from the same place. */
const costEyes = new Map<string, { eye: V3; target: V3 }>();

async function shootSite(name: SiteName, site: Found, looks: string[]) {
  const water = name === 'coast' || name === 'lake';
  // By water the boat shed and the mill come early, while the shore is free
  let schedule = water ? [...SCHEDULE.slice(0, 2), 'boatshed' as Use, 'mill' as Use, ...SCHEDULE.slice(2).filter((use) => use !== 'mill')] : SCHEDULE;
  // The town founds there only once the volume holds the site, as it would once a player stood there
  let armed = false;
  const s = await placeStage(() => (armed ? site : undefined), (n) => schedule[n % schedule.length]!, looks);
  const { loam, frames, until, hoverAt, lookAt } = s;
  const { blocks, day, player } = loam;
  const town = loam.town!;
  const notes: Record<string, unknown> = { site };
  try {
    day.hour = 10;
    await until(() => loam.terrain.landAt(site.x, site.z) !== undefined, 600);
    await hoverAt([site.x + 0.5, loam.terrain.landAt(site.x, site.z)! + 25, site.z + 0.5]);
    await until(() => !blocks.working, 900);
    armed = true;
    await until(() => town.laid !== undefined, 600);
    await until(() => !blocks.working, 900);
    town.build(14 - town.laid!.houses.length);
    // A mill goes only where water or high ground drives it: where none does, the town builds on without it
    if (town.laid!.houses.length < 14 && schedule[town.laid!.houses.length] === 'mill') {
      schedule = schedule.filter((use) => use !== 'mill');
      town.build(14 - town.laid!.houses.length);
    }
    await until(() => !blocks.working, 1800);
    await frames(60);
    loam.freezeHour();
    const laid = town.laid!;
    const [hx, hy, hz] = laid.hearth;
    notes.houses = laid.houses.map((house) => ({ use: house.plot.use, style: house.plot.style, walls: house.plot.walls, base: house.plot.base, pitch: house.plot.pitch, across: house.plot.across, storeys: house.plot.storeys, mill: house.plot.mill, at: middleOf(house.plot).map(Math.round) }));
    // People stand still from here, so the eyes are picked among them as they stand in the shot
    loam.freezeTown();
    // The woodpile is a prop, not cells: it stands as a block of its own
    const [px, py, pz] = laid.pile;
    const pile = (x: number, y: number, z: number) => Math.abs(x - Math.floor(px!)) <= 1 && Math.abs(z - Math.floor(pz!)) <= 1 && y >= Math.floor(py!) && y < py! + 2;
    // So is the scaffold round the building going up, a cell out from its walls
    const going = laid.site?.house;
    const scaffold = new Set<number>();
    if (going) for (let v = -1; v <= going.plot.depth; v++) for (let u = -1; u <= going.plot.width; u++) scaffold.add(columnKey(...cellOf(going.plot, u, v)));
    const raised = (x: number, y: number, z: number) => going !== undefined && scaffold.has(columnKey(x, z)) && y >= going.floor - 1 && y <= going.top + 1;
    const things = (x: number, y: number, z: number) => pile(x, y, z) || raised(x, y, z) || (loam.dressing?.stands(x, y, z) ?? false);
    const worldOf = (own?: House, bonus?: World['bonus']): World => ({
      solid: (x, y, z) => blocks.solid(x, y, z),
      things,
      standOn: (x, z, from) => town.standOn(x, z, from),
      people: town.figures,
      own: own && ((x, z) => own.columns.has(columnKey(x, z))),
      bonus,
    });
    const onPath = (x: number, stand: number, z: number) => (blocks.get(x, stand - 1, z) === Kind.path ? 1 : 0);
    /** A point in a plot's own frame: `s` across from its left wall, `t` back from its front. */
    const local = (house: House, s: number, y: number, t: number): V3 => {
      const [ox, oz] = cellOf(house.plot, 0, 0);
      const [ax, az] = [cellOf(house.plot, 1, 0)[0] - ox, cellOf(house.plot, 1, 0)[1] - oz];
      const [bx, bz] = [cellOf(house.plot, 0, 1)[0] - ox, cellOf(house.plot, 0, 1)[1] - oz];
      return [ox + 0.5 + ax * (s - 0.5) + bx * (t - 0.5), y, oz + 0.5 + az * (s - 0.5) + bz * (t - 0.5)];
    };
    /** A building as the eye finder frames it: its corners at the foot and the top, its works, its front. */
    const subjectOf = (house: House): Subject => {
      const { plot, floor } = house;
      const [W, D] = [house.body.width, house.body.depth];
      const outline: V3[] = [];
      for (const [s0, t0] of [[0, 0], [W, 0], [0, D], [W, D]] as const) outline.push(local(house, s0, floor - 0.5, t0), local(house, s0, house.top, t0));
      if (plot.mill === 'wind') for (const [ds, dy] of [[-5.4, 0], [5.4, 0], [0, -5.4], [0, 5.4]] as const) outline.push(local(house, W / 2 + ds, floor + 2 * 3 + 2.6 + dy, 0));
      if (plot.mill === 'water') for (const dt of [-2.4, 2.4]) outline.push(local(house, W + 0.7, Math.max(40 + 1.2, floor - 1.2) - 2.4, D - 1.4 + dt), local(house, W + 0.7, Math.max(40 + 1.2, floor - 1.2) + 2.6, D - 1.4 + dt));
      const [fdx, fdz] = ([[0, -1], [1, 0], [0, 1], [-1, 0]] as const)[plot.facing];
      const [mx, mz] = middleOf(plot);
      // A water mill shows its wheel side, its right
      const [rdx, rdz] = ([[1, 0], [0, 1], [-1, 0], [0, -1]] as const)[plot.facing];
      const front = plot.mill === 'water' ? Math.atan2(rdz, rdx) : Math.atan2(fdz, fdx);
      return { outline, middle: [mx, floor + (house.top - floor) * 0.45, mz], front, floor };
    };
    const ring = (cx: number, cz: number, radii: number[], count: number): [number, number][] =>
      radii.flatMap((r) => Array.from({ length: count }, (_, n): [number, number] => [cx + Math.cos((n / count) * Math.PI * 2) * r, cz + Math.sin((n / count) * Math.PI * 2) * r]));
    const toSun = (hour: number) => {
      const sun = towards(hour);
      return [sun.x, sun.y, sun.z];
    };
    const dwellings = laid.houses.filter((house) => house !== laid.site?.house);
    /** The best eye over every house as the lead, from `grounds`: the town view takes the house it frames best. */
    const leading = (grounds: [number, number][], hour: number, fill: number, toward?: V3, bonus?: World['bonus']) => {
      let best: Eye | undefined;
      for (const house of dwellings) {
        const subject = subjectOf(house);
        if (toward) subject.outline.push(toward);
        const found = findEye(worldOf(house, bonus), subject, grounds, { toSun: toSun(hour), fill, toward, pull: 0.35 });
        if (found && (!best || found.why.broken! < best.why.broken! || (found.why.broken === best.why.broken && found.score > best.score))) best = found;
      }
      return best;
    };
    // The street: on a path 12 to 24 out, a house three-quarter on with the square beyond it
    const street = (hour: number) => {
      const grounds = ring(hx, hz, [12, 14, 16, 18, 20, 22, 24], 32);
      const paths = grounds.filter(([x, z]) => onPath(Math.floor(x), town.standOn(Math.floor(x), Math.floor(z), hy), Math.floor(z)) > 0);
      return leading(paths.length >= 8 ? paths : grounds, hour, 0.45, [hx, hy + 1, hz], (x, stand, z) => onPath(x, stand, z));
    };
    // The square: on its cobbles, a house down a lane three-quarter on
    const square = (hour: number) => leading(ring(hx, hz, [2.5, 3.2, 3.9, 4.6, 5.4, 6.2], 24), hour, 0.4);
    // From afar: the town whole in frame, over a foreground that falls clear of the line to it
    const houseOutline = dwellings.flatMap((house) => subjectOf(house).outline);
    const clearance = (eye: V3) => {
      let least = Infinity;
      for (let t = 0.04; t < 0.9; t += 0.02) {
        const [x, y, z] = [eye[0] + (hx - eye[0]) * t, eye[1] + (hy + 3 - eye[1]) * t, eye[2] + (hz - eye[2]) * t];
        least = Math.min(least, y - (loam.terrain.heightAt(Math.floor(x), Math.floor(z)) ?? 0));
      }
      return least;
    };
    const afar = (outs: number[], ups: number[], hour: number, fill: number, prefer: (eye: V3) => number) => {
      let best: Eye | undefined;
      const sun = toSun(hour);
      for (const out of outs) {
        for (const up of ups) {
          for (let n = 0; n < 32; n++) {
            const b = (n / 32) * Math.PI * 2;
            const [x, z] = [hx + Math.cos(b) * out, hz + Math.sin(b) * out];
            const eye: V3 = [x, Math.max(hy + up, (loam.terrain.heightAt(Math.floor(x), Math.floor(z)) ?? 0) + 8), z];
            const margin = clearance(eye);
            if (margin < 4) continue;
            const facing = (Math.cos(b + Math.PI) * sun[0]! + Math.sin(b + Math.PI) * sun[2]!) / (Math.hypot(sun[0]!, sun[2]!) || 1);
            const size = spread(eye, [hx, hy + 3, hz], houseOutline);
            if (size === undefined) continue;
            const score = Math.min(margin, 24) * 0.15 - Math.abs(size - fill) * 6 + prefer(eye) + (hour > 17 ? facing * 1.5 : -Math.max(0, facing - 0.2) * 3);
            if (!best || score > best.score) best = { eye, target: [hx, hy + 3, hz], score, why: { margin, size, facing } };
          }
        }
      }
      return best;
    };
    type Pick = () => { eye: V3; target: V3; why?: Record<string, number> } | undefined;
    const duskHour = hourAt(-0.075);
    const eyes: Record<string, { pick: Pick; hour: number; exposure?: number }> = {
      street: { pick: () => street(10.5), hour: 10.5 },
      square: { pick: () => square(16), hour: 16 },
      dusk: { pick: () => afar([60, 75, 90, 110, 130], [18, 26, 36, 48], duskHour, 0.5, () => 0), hour: duskHour, exposure: 3 },
      air: { pick: () => afar([212], [300], 11, 0.25, (eye) => -Math.hypot(eye[0] - (hx - 150), eye[2] - (hz + 150)) * 0.02), hour: 11 },
      night: { pick: () => street(22), hour: 22, exposure: 3 },
    };
    /** Goes to the eye `pick` gives, lets the volume arrive, picks again on what it now holds, and shoots. */
    const capture = async (file: string, pick: Pick, hour: number, exposure?: number) => {
      day.hour = hour;
      loam.expose(exposure);
      const rough = pick();
      if (!rough) return { missing: true };
      await hoverAt(rough.eye);
      const { eye, target, why } = pick() ?? rough;
      player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]), eye[2]);
      lookAt(target);
      loam.settle();
      await frames(70, 1 / 60);
      lookAt(target);
      await frames(20, 1 / 60);
      keep(file, await pixelsOf(s.shot.root, s.shot.surface.texture));
      return { eye: eye.map((v) => Math.round(v * 10) / 10), target: target.map(Math.round), hour, why: why && Object.fromEntries(Object.entries(why).map(([k, v]) => [k, Math.round(v * 100) / 100])) };
    };
    /** The steady frame at an eye, people walking: three rounds of 120 frames after a warm-up, medians of recording and of the GPU's wait. */
    const cost = async (view: string) => {
      const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
      const e = eyes[view]!;
      day.hour = e.hour;
      loam.expose(e.exposure);
      if (!costEyes.has(view)) {
        const rough = e.pick();
        if (!rough) return { missing: true };
        await hoverAt(rough.eye);
        const picked = e.pick() ?? rough;
        costEyes.set(view, { eye: picked.eye, target: picked.target });
      }
      const { eye, target } = costEyes.get(view)!;
      await hoverAt(eye);
      lookAt(target);
      if (loam.frozen.town) loam.freezeTown();
      loam.settle();
      await frames(180, 1 / 60);
      const cpu: number[] = [];
      const gpu: number[] = [];
      for (let round = 0; round < 3; round++) {
        const times = [];
        for (let n = 0; n < 120; n++) times.push(await s.shot.timed());
        cpu.push(median(times.map((t) => t[0])));
        gpu.push(median(times.map((t) => t[1])));
      }
      return { eye: eye.map((v) => Math.round(v)), record: Number(median(cpu).toFixed(2)), wait: Number(median(gpu).toFixed(2)), rounds: { cpu: cpu.map((v) => Number(v.toFixed(2))), gpu: gpu.map((v) => Number(v.toFixed(2))) } };
    };
    // `cost` times the street and the eye 300 up instead of shooting them
    if (VIEWS.includes('cost')) for (const view of ['street', 'air']) notes[`cost-${view}`] = await step(`${name}-cost-${view}`, () => cost(view), 600_000);
    for (const view of VIEWS) {
      const e = eyes[view];
      if (e) notes[view] = await step(`${name}-${view}`, () => capture(`${name}-${view}`, e.pick, e.hour, e.exposure));
    }
    if (KINDS) {
      // Back over the town, so the volume holds the ground round the buildings again
      await hoverAt([hx, hy + 3, hz]);
      for (const house of laid.houses) {
        const use = house.plot.use ?? 'cottage';
        // Every kind at the meadow; elsewhere the cottage, and the boat shed by open water
        // Every kind at the meadow; elsewhere the cottage and the chapel, the mill where it stands, the
        // boat shed by open water and the ramada over the red rock sawpit
        const own = use === 'cottage' || use === 'chapel' || (use === 'sawpit' && name === 'redrock');
        const file = own ? `${use}-${name}` : use === 'mill' ? `mill-${house.plot.mill}` : use;
        if (!(name === 'meadow' || own || use === 'mill' || (use === 'boatshed' && name === 'coast'))) continue;
        if (shotKinds.has(file) || laid.site?.house === house) continue;
        // Three-quarter on to its front at eye height, the whole of it in frame, the sun behind or beside
        const subject = subjectOf(house);
        const [mx, mz] = middleOf(house.plot);
        const reach = Math.hypot(house.plot.width, house.plot.depth) / 2;
        const grounds = ring(mx, mz, [reach + 4, reach + 6, reach + 8, reach + 11, reach + 14, reach + 18], 32);
        const pick: Pick = () => findEye(worldOf(house), subject, grounds, { toSun: toSun(12), fill: 0.7 });
        if (!pick()) continue;
        shotKinds.add(file);
        notes[`kind-${file}`] = await step(`kind-${file}`, () => capture(`kinds/${file}`, pick, 12));
      }
    }
  } finally {
    s.shot.destroy();
  }
  return notes;
}

it('founds a hamlet at each kind of place and shoots it', async () => {
  const file = outputPath('places/sites.json');
  const sites: Record<string, Found | undefined> = existsSync(file) && process.env.REFIND !== '1' ? JSON.parse(readFileSync(file, 'utf8')) : await step('find', findSites, 900_000);
  writeFileSync(file, JSON.stringify(sites, null, 1));
  const notes: Record<string, unknown> = { sites };
  for (const name of SITES) {
    const site = sites[name];
    if (!site) {
      notes[name] = { missing: true };
      continue;
    }
    for (const variant of VARIANTS) {
      const key = VARIANTS.length > 1 ? `${name}@${variant}` : name;
      notes[key] = await step(`site ${key}`, () => shootSite(name, site, variant === 'base' ? [] : variant.split('+')), 1_500_000);
    }
    writeFileSync(outputPath(`places/notes.json`), JSON.stringify(notes, null, 1));
  }
}, 7_200_000);
