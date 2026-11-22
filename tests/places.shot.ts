import { gltf } from '@typegpu/kit';
import { spawn, spawnSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { Kind, SEA } from '../src/cells.ts';
import { cellOf, columnKey, dwelt, middleOf, STYLES, type House, type Use } from '../src/houses.ts';
import { knollTally, WHEEL_OUT } from '../src/buildings.ts';
import { ALPINE, SNOW } from '../src/land.ts';
import { PARTS, type Characters } from '../src/people.ts';
import { facing } from '../src/player.ts';
import { FAR, nearFor, QUALITY, SPAWN } from '../src/scene.ts';
import { sunHeightAt, towards } from '../src/sky.ts';
import { FOV, rankEyes, spread, type Eye, type Subject, type World } from './eyes.ts';
import { depthsOf, outputPath, pixelsOf, savePng, stage } from './shoot.ts';

/**
 * Stage 2's proof across places, as `toy2/POLISH-BRIEF.md` sets it: a hamlet founded at each of
 * seven sites the harness finds in the land (meadow, forest edge, coast, red rock, steep slope,
 * lakeshore, high ground near snow), built to about twelve buildings of every kind with
 * `town.build`, from the eyes `street`, `square`, `dusk`, `air` and `far`. With `KINDS=1` each
 * kind also gets a close-up, three-quarter at eye height at noon, where it first stands. The eyes
 * on the ground are screened by the scene's depth, so nothing near fills their frames.
 * `SITES` and `VIEWS` pick; the found sites are kept in shots/generated/places/sites.json, found
 * again with `REFIND=1`. PNGs go to shots/generated/places/, 1600 px JPEGs to `OUT` when set.
 */
const WIDTH = 1600;
const HEIGHT = 900;
const ALL = ['meadow', 'forest', 'coast', 'redrock', 'slope', 'lake', 'high'] as const;
type SiteName = (typeof ALL)[number];
const SITES = (process.env.SITES?.split(',') ?? ALL) as SiteName[];
const VIEWS = (process.env.VIEWS ?? 'street,square,dusk,air,far').split(',');
const KINDS = process.env.KINDS === '1';
/** The looks each run is staged with, a comma between runs; `base` for none. */
const VARIANTS = (process.env.LOOKS ?? 'depth-a+depth-b+wear+yards+night-b+people').split(',');
const OUT = process.env.OUT;
/**
 * Each site's hero frame at golden hour, composed by hand from the `scout` stills: the eye's bearing
 * from the hearth in degrees round from the sun, how far out and how far over the ground it stands,
 * and the aim, across to the right of the line from the eye and up from the hearth. With `level`
 * the eye stands `up` over the hearth instead, lifted clear of rock, for ground too rough to stand on.
 */
const HEROES: Partial<Record<SiteName, { bearing: number; far: number; up: number; aim: [number, number]; level?: boolean; exposure?: number }>> = {
  // The chapel's tower among the thatch, the peaks behind across open fields
  meadow: { bearing: 240, far: 50, up: 5, aim: [0, 7] },
  // The clearing in the woods, the chapel over it, the lake and the red mesa past the trees
  forest: { bearing: 80, far: 70, up: 9, aim: [0, 5] },
  // The town along its beach, the bay's curve leading in, the mesa over it
  coast: { bearing: 45, far: 80, up: 10, aim: [0, 4] },
  // The towers on the red rock's top, its steps in front, the peaks behind
  redrock: { bearing: 215, far: 55, up: 5, aim: [0, 7] },
  // The houses stepping up the slope, the hillside rising behind them
  slope: { bearing: 110, far: 55, up: 6, aim: [0, 6] },
  // The town on the lakeshore under the peaks and the red cliffs
  lake: { bearing: 270, far: 80, up: 10, aim: [0, 4] },
  // The houses clinging between the spires, the valleys far below in the evening haze
  high: { bearing: 0, far: 85, up: 12, aim: [0, 5] },
};
const STEP = 300_000;
/**
 * How many of the best-ranked eyes the depth test tries, distinct in place or aim, and the share of the frame's middle that
 * may stand nearer than the subject, as the architect's stage 4 brief sets them.
 */
const SHORTLIST = 24;
const SCREEN = 0.03;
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
    notes.knolls = { ...knollTally() };
    notes.houses = laid.houses.map((house) => ({ use: house.plot.use, style: house.plot.style, walls: house.plot.walls, base: house.plot.base, pitch: house.plot.pitch, across: house.plot.across, storeys: house.plot.storeys, mill: house.plot.mill, at: middleOf(house.plot).map(Math.round), rise: house.top - house.floor, top: house.top, drop: Math.round((house.floor - house.door[1]) * 10) / 10 }));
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
      if (plot.mill === 'water') for (const dt of [-2.4, 2.4]) outline.push(local(house, W - 0.5, SEA + 1.35 - 2.4, D + WHEEL_OUT + 0.4 + dt), local(house, W - 0.5, SEA + 1.35 + 2.6, D + WHEEL_OUT + 0.4 + dt));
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
    /** The eyes over every house as the lead, from `grounds`, best first: the town view takes the house it frames best. */
    const leading = (grounds: [number, number][], hour: number, fill: number, toward?: V3, bonus?: World['bonus']) =>
      dwellings
        .flatMap((house) => {
          const subject = subjectOf(house);
          if (toward) subject.outline.push(toward);
          return rankEyes(worldOf(house, bonus), subject, grounds, { toSun: toSun(hour), fill, toward, pull: 0.35 });
        })
        .sort((a, b) => a.why.broken! - b.why.broken! || b.score - a.score);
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
    // The middle of the houses' spread, which the views from afar aim at
    const spanOf = (c: 0 | 2) => [Math.min(...houseOutline.map((p) => p[c])), Math.max(...houseOutline.map((p) => p[c]))];
    const middle: V3 = [(spanOf(0)[0]! + spanOf(0)[1]!) / 2, hy + 3, (spanOf(2)[0]! + spanOf(2)[1]!) / 2];
    const clearance = (eye: V3) => {
      let least = Infinity;
      for (let t = 0.04; t < 0.9; t += 0.02) {
        const [x, y, z] = [eye[0] + (middle[0] - eye[0]) * t, eye[1] + (middle[1] - eye[1]) * t, eye[2] + (middle[2] - eye[2]) * t];
        least = Math.min(least, y - (loam.terrain.heightAt(Math.floor(x), Math.floor(z)) ?? 0));
      }
      return least;
    };
    const afar = (outs: number[], ups: number[], hour: number, fill: number, prefer: (eye: V3) => number, height = 0.15) => {
      let best: Eye | undefined;
      const sun = toSun(hour);
      for (const out of outs) {
        for (const up of ups) {
          for (let n = 0; n < 32; n++) {
            const b = (n / 32) * Math.PI * 2;
            const [x, z] = [middle[0] + Math.cos(b) * out, middle[2] + Math.sin(b) * out];
            const eye: V3 = [x, Math.max(hy + up, (loam.terrain.heightAt(Math.floor(x), Math.floor(z)) ?? 0) + 8), z];
            const margin = clearance(eye);
            if (margin < 4) continue;
            const facing = (Math.cos(b + Math.PI) * sun[0]! + Math.sin(b + Math.PI) * sun[2]!) / (Math.hypot(sun[0]!, sun[2]!) || 1);
            const size = spread(eye, middle, houseOutline);
            if (size === undefined) continue;
            const score = Math.min(margin, 24) * height - Math.abs(size - fill) * 6 + prefer(eye) + (hour > 17 ? facing * 1.5 : -Math.max(0, facing - 0.2) * 3);
            if (!best || score > best.score) best = { eye, target: middle, score, near: 0, why: { margin, size, facing } };
          }
        }
      }
      return best ? [best] : [];
    };
    /** Eyes best first; those with a `near` are screened by depth before one is taken. */
    type Shot = { eye: V3; target: V3; near?: number; sky?: V3[]; why?: Record<string, number> };
    type Pick = () => Shot[];
    const duskHour = hourAt(-0.075);
    /**
     * A doorway and its wall from six to eight cells, three-quarter on at eye height, for the
     * dwellings nearest the hearth, the doorway a little off the frame's middle.
     */
    /** Whether a house's door has a stoop: its landing level with the floor, and lower two cells out. */
    const stoopOf = (house: House) => {
      const [bx, bz] = cellOf(house.plot, house.plot.door, house.body.depth);
      const back = Math.floor(house.door[0]) === bx && Math.floor(house.door[2]) === bz;
      const [t0, out] = back ? [house.body.depth, 1] : [0, -1];
      const [x1, , z1] = local(house, house.plot.door + 0.5, 0, t0 + out * 0.5).map(Math.floor);
      const [x2, , z2] = local(house, house.plot.door + 0.5, 0, t0 + out * 1.5).map(Math.floor);
      return blocks.holds(x1!, z1!) && blocks.holds(x2!, z2!) && blocks.solid(x1!, house.floor - 1, z1!) && !blocks.solid(x2!, house.floor - 1, z2!);
    };
    // A door up a stoop is the one worth showing
    const doorway: Pick = () =>
      dwellings
        .filter((house) => dwelt(house.plot.use ?? 'cottage'))
        .filter((house) => !town.figures.some((p) => Math.hypot(p.x - house.door[0], p.z - house.door[2]) < 3))
        .sort((a, b) => Math.hypot(a.door[0] - hx, a.door[2] - hz) - Math.hypot(b.door[0] - hx, b.door[2] - hz))
        .slice(0, 8)
        .flatMap((house) => {
          const [bx, bz] = cellOf(house.plot, house.plot.door, house.body.depth);
          const back = Math.floor(house.door[0]) === bx && Math.floor(house.door[2]) === bz;
          const [t0, out] = back ? [house.body.depth, 1] : [0, -1];
          const s0 = house.plot.door + 0.5;
          return [6, 7, 8].flatMap((far) =>
            [-0.85, -0.6, -0.35, 0.35, 0.6, 0.85].flatMap((side): (Shot & { open: number })[] => {
              const [x, , z] = local(house, s0 + Math.sin(side) * far, 0, t0 + out * Math.cos(side) * far);
              const [cx, cz] = [Math.floor(x), Math.floor(z)];
              if (!blocks.holds(cx, cz)) return [];
              const g = blocks.ground(cx, cz);
              // Held at the doorway's level over ground that falls away, never under ground that rises
              if (g > house.door[1] + 1 || g < house.door[1] - 3) return [];
              const stand = Math.max(g, house.door[1]);
              if (blocks.solid(cx, stand, cz) || blocks.solid(cx, stand + 1, cz)) return [];
              const eye: V3 = [x, stand + 1.7, z];
              const target = local(house, s0 + Math.sign(side) * 0.6, house.floor + 1.2, t0);
              // Nothing solid on the way to the doorway, and room round the eye
              for (let k = 1; k < 10; k++) {
                const f = (k / 10) * 0.85;
                if (blocks.solid(Math.floor(x + (target[0] - x) * f), Math.floor(eye[1] + (target[1] - eye[1]) * f), Math.floor(z + (target[2] - z) * f))) return [];
              }
              let open = 0;
              for (let dz = -3; dz <= 3; dz++) for (let dx = -3; dx <= 3; dx++) for (const dy of [1, 2]) if (!blocks.solid(cx + dx, stand + dy, cz + dz)) open++;
              return [{ eye, target, near: far - 1.5, open: open + (stoopOf(house) ? 30 : 0) - 10 * (stand - g) - 25 * Math.max(0, g - house.door[1]) }];
            }),
          );
        })
        .sort((a, b) => b.open - a.open);
    const eyes: Record<string, { pick: Pick; hour: number; exposure?: number }> = {
      street: { pick: () => street(10.5), hour: 10.5 },
      square: { pick: () => square(16), hour: 16 },
      dusk: { pick: () => afar([60, 75, 90, 110, 130], [18, 26, 36, 48], duskHour, 0.5, () => 0), hour: duskHour, exposure: 2 },
      // The hill at dusk from 150 to 300 out, where the lit windows have to read as groups
      hill: { pick: () => afar([150, 200, 250, 300], [30, 45, 60], duskHour, 0.3, () => 0), hour: duskHour, exposure: 2 },
      // From the air: 120 to 160 up and about 100 off, looking down about 50 degrees, the town a third of the frame
      air: { pick: () => afar([85, 95, 105, 115], [120, 130, 140, 160], 11, 0.4, () => 0, 0), hour: 11 },
      far: { pick: () => afar([212], [300], 11, 0.25, (eye) => -Math.hypot(eye[0] - (hx - 150), eye[2] - (hz + 150)) * 0.02), hour: 11 },
      night: { pick: () => street(22), hour: 22, exposure: 3 },
      detail: { pick: doorway, hour: 10.5 },
    };
    const tanV = Math.tan(FOV / 2);
    /**
     * The share of the middle 80% of the frame from `shot`'s eye, sampled 160 by 90 on the scene's
     * own depth, that stands nearer than the subject's nearest corner less two cells: anything drawn,
     * trees, props and people as much as cells, but for the ground and other level tops under it.
     */
    const screenOf = async (shot: Shot) => {
      const { eye, target } = shot;
      player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]), eye[2]);
      lookAt(target);
      await frames(3, 1 / 60);
      const texture = s.shot.root.unwrap(loam.screen.textures.depth);
      const { width, height } = loam.screen.regions.depth;
      const depths = await depthsOf(s.shot.root, texture);
      const near = nearFor(eye[1] - (loam.terrain.heightAt(eye[0], eye[2]) ?? eye[1]));
      const [a, b] = [(near * FAR) / (FAR - near), near / (FAR - near)];
      const tanH = (tanV * width) / height;
      const length = Math.hypot(target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]);
      const f = [(target[0] - eye[0]) / length, (target[1] - eye[1]) / length, (target[2] - eye[2]) / length];
      const across = Math.hypot(f[0]!, f[2]!);
      const r = [-f[2]! / across, 0, f[0]! / across];
      const u = [r[1]! * f[2]! - r[2]! * f[1]!, r[2]! * f[0]! - r[0]! * f[2]!, r[0]! * f[1]! - r[1]! * f[0]!];
      const at = (x: number, y: number) => {
        const z = a / (depths[y * texture.width + x]! + b);
        const [nx, ny] = [((x + 0.5) / width) * 2 - 1, 1 - ((y + 0.5) / height) * 2];
        return [0, 1, 2].map((c) => eye[c]! + z * (f[c]! + r[c]! * nx * tanH + u[c]! * ny * tanV)).concat(z);
      };
      const limit = shot.near! - 2;
      let [nearer, count] = [0, 0];
      for (let j = 0; j < 90; j++) {
        for (let i = 0; i < 160; i++) {
          const [x, y] = [Math.floor(width * (0.1 + (0.8 * (i + 0.5)) / 160)), Math.floor(height * (0.1 + (0.8 * (j + 0.5)) / 90))];
          count++;
          const p = at(x, y);
          if (p[3]! >= limit) continue;
          // A level top, the ground or a step, faces up: its neighbours lie at its own height
          const [px, py] = [at(x + 3, y), at(x, y + 3)];
          const [dx, dy] = [px.map((v, c) => v - p[c]!), py.map((v, c) => v - p[c]!)];
          const n = [dx[1]! * dy[2]! - dx[2]! * dy[1]!, dx[2]! * dy[0]! - dx[0]! * dy[2]!, dx[0]! * dy[1]! - dx[1]! * dy[0]!];
          if (Math.abs(n[1]!) > 0.9 * Math.hypot(n[0]!, n[1]!, n[2]!)) continue;
          // Grass and flowers: low on an open cell over a filled one
          const q = [0, 1, 2].map((c) => p[c]! - (p[c]! - eye[c]!) * 0.01);
          const [cx, cy, cz] = q.map(Math.floor) as [number, number, number];
          if (q[1]! - cy < 0.8 && blocks.get(cx, cy, cz) === Kind.air && blocks.solid(cx, cy - 1, cz)) continue;
          nearer++;
        }
      }
      // The share of `sky` points that the sky shows at: none of the scene drawn there
      const shown = (shot.sky ?? []).filter((point) => {
        const d = [0, 1, 2].map((c) => point[c]! - eye[c]!);
        const z = d[0]! * f[0]! + d[1]! * f[1]! + d[2]! * f[2]!;
        if (z <= 0) return false;
        const nx = (d[0]! * r[0]! + d[2]! * r[2]!) / z / tanH;
        const ny = (d[0]! * u[0]! + d[1]! * u[1]! + d[2]! * u[2]!) / z / tanV;
        if (Math.abs(nx) >= 1 || Math.abs(ny) >= 1) return false;
        return depths[Math.floor(((1 - ny) / 2) * height) * texture.width + Math.floor(((nx + 1) / 2) * width)] === 0;
      });
      return { share: nearer / count, sky: shot.sky ? shown.length / shot.sky.length : undefined };
    };
    /**
     * Goes to the eye `pick` gives, lets the volume arrive and picks again on what it now holds; tries
     * the best few by depth, taking the first with no more than `SCREEN` of its frame standing nearer
     * than the subject, else the least screened, or of those, the one with the most sky behind its
     * `sky` points; and shoots.
     */
    const capture = async (file: string, pick: Pick, hour: number, exposure?: number) => {
      day.hour = hour;
      loam.expose(exposure);
      // An eye near the houses finds nothing while the volume is still round an eye far off
      let rough = pick()[0];
      if (!rough) {
        await hoverAt([hx, hy + 20, hz]);
        rough = pick()[0];
      }
      if (!rough) return { missing: true };
      await hoverAt(rough.eye);
      const ranked = pick();
      let chosen = ranked[0] ?? rough;
      let screened: number | undefined;
      let rejected = 0;
      let skyShown: number | undefined;
      if (chosen.near !== undefined && chosen.near > 0) {
        let least = Infinity;
        let clear: Shot | undefined;
        const tried: Shot[] = [];
        for (const shot of ranked) {
          if (tried.length === SHORTLIST) break;
          // The same stand aimed the same way is the same frame, whichever house leads it
          const aim = (t: Shot) => Math.atan2(t.target[2] - t.eye[2], t.target[0] - t.eye[0]);
          if (tried.some((t) => Math.hypot(t.eye[0] - shot.eye[0], t.eye[2] - shot.eye[2]) < 1.5 && Math.abs(Math.sin((aim(t) - aim(shot)) / 2)) < 0.13)) continue;
          tried.push(shot);
          const { share, sky } = await screenOf(shot);
          if (share > SCREEN) {
            rejected++;
            if (!clear && share < least) [least, chosen, screened] = [share, shot, share];
            continue;
          }
          if (!clear || (sky ?? 0) > (skyShown ?? 0)) [clear, chosen, screened, skyShown] = [shot, shot, share, sky];
          if (sky === undefined || sky === 1) break;
        }
      }
      const { eye, target, why } = chosen;
      player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]), eye[2]);
      lookAt(target);
      loam.settle();
      await frames(70, 1 / 60);
      lookAt(target);
      await frames(20, 1 / 60);
      keep(file, await pixelsOf(s.shot.root, s.shot.surface.texture));
      const depth = screened === undefined ? undefined : { rejected, screened: Math.round(screened * 1000) / 1000, ...(skyShown === undefined ? {} : { sky: Math.round(skyShown * 100) / 100 }) };
      return { eye: eye.map((v) => Math.round(v * 10) / 10), target: target.map(Math.round), hour, depth, why: why && Object.fromEntries(Object.entries(why).map(([k, v]) => [k, Math.round(v * 100) / 100])) };
    };
    /**
     * The town's landmark, its chapel or else its tallest hall, granary or mill: whether it is the
     * town's highest point, and whether its top shows from the eye as it stands, nothing drawn
     * nearer at its pixel.
     */
    const landmarkSeen = async () => {
      const chapel = dwellings.find((house) => house.plot.use === 'chapel');
      const mark = chapel ?? dwellings.filter((house) => house.plot.use === 'hall' || house.plot.use === 'granary' || house.plot.use === 'mill').sort((a, b) => b.top - a.top)[0];
      if (!mark) return undefined;
      const flat = mark.plot.style !== undefined && STYLES[mark.plot.style].flat;
      const [mx, mz] = middleOf(mark.plot);
      const point: V3 = chapel ? local(mark, flat ? 1.5 : Math.floor(mark.body.width / 2) + 0.5, mark.top - 1.5, flat ? 1.5 : 2.5) : [mx, mark.top - 0.7, mz];
      const eye = player.eye;
      const f = facing(player.yaw, player.pitch);
      const across = Math.hypot(f[0], f[2]);
      const r = [-f[2] / across, 0, f[0] / across];
      const u = [r[1]! * f[2] - r[2]! * f[1], r[2]! * f[0] - r[0]! * f[2], r[0]! * f[1] - r[1]! * f[0]];
      const d = [0, 1, 2].map((c) => point[c] - eye[c]!);
      const z = d[0]! * f[0] + d[1]! * f[1] + d[2]! * f[2];
      const texture = s.shot.root.unwrap(loam.screen.textures.depth);
      const { width, height } = loam.screen.regions.depth;
      const nx = (d[0]! * r[0]! + d[2]! * r[2]!) / z / ((tanV * width) / height);
      const ny = (d[0]! * u[0]! + d[1]! * u[1]! + d[2]! * u[2]!) / z / tanV;
      const tallest = dwellings.every((house) => house === mark || house.top <= mark.top);
      if (z <= 0 || Math.abs(nx) >= 1 || Math.abs(ny) >= 1) return { use: mark.plot.use, top: mark.top, tallest, framed: false };
      const depths = await depthsOf(s.shot.root, texture);
      const near = nearFor(eye[1] - (loam.terrain.heightAt(eye[0], eye[2]) ?? eye[1]));
      const [px, py] = [Math.floor(((nx + 1) / 2) * width), Math.floor(((1 - ny) / 2) * height)];
      let farthest = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const depth = depths[Math.min(height - 1, Math.max(0, py + dy)) * texture.width + Math.min(width - 1, Math.max(0, px + dx))]!;
          farthest = Math.max(farthest, depth === 0 ? Infinity : (near * FAR) / (FAR - near) / (depth + near / (FAR - near)));
        }
      }
      return { use: mark.plot.use, top: mark.top, tallest, framed: true, seen: farthest >= z - 1.5 };
    };
    /** The steady frame at an eye, people walking: three rounds of 120 frames after a warm-up, medians of recording and of the GPU's wait. */
    const cost = async (view: string) => {
      const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
      const e = eyes[view]!;
      day.hour = e.hour;
      loam.expose(e.exposure);
      if (!costEyes.has(view)) {
        const rough = e.pick()[0];
        if (!rough) return { missing: true };
        await hoverAt(rough.eye);
        const picked = e.pick()[0] ?? rough;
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
    /**
     * The descent from the eye 300 up to the street eye over twelve seconds at noon, filmed at 30 a
     * second. A frame that changes much more than the frames round it is a pop, listed by its number.
     */
    const approach = async () => {
      day.hour = 12;
      loam.expose(undefined);
      const far = eyes.far!.pick()[0];
      if (!far) return { missing: true };
      // The street eye of the ten best on the far eye's side of the town, so the descent comes in, not over
      const facingTen = (shots: Shot[]) =>
        shots.slice(0, 10).sort((a, b) => (b.eye[0] - hx) * (far.eye[0] - hx) + (b.eye[2] - hz) * (far.eye[2] - hz) - ((a.eye[0] - hx) * (far.eye[0] - hx) + (a.eye[2] - hz) * (far.eye[2] - hz)));
      const street = facingTen(eyes.street!.pick())[0];
      if (!street) return { missing: true };
      await hoverAt(street.eye);
      // Of those, the first that nothing near screens, as the street view takes its eye
      let to = street;
      for (const shot of facingTen(eyes.street!.pick())) {
        if (shot.near === undefined || (await screenOf(shot)).share <= SCREEN) {
          to = shot;
          break;
        }
      }
      await hoverAt(far.eye);
      const from = eyes.far!.pick()[0] ?? far;
      const file = `approach-${name}`;
      const video = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${WIDTH}x${HEIGHT}`, '-r', '30', '-i', '-', '-vf', 'scale=1280:-2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', OUT ? `${OUT}/${file}.mp4` : outputPath(`places/${file}.mp4`)], { stdio: ['pipe', 'ignore', 'inherit'] });
      const written: Promise<void>[] = [];
      const COUNT = 360;
      const changes: number[] = [];
      let last: Uint8Array | undefined;
      const lerp = (a: readonly number[], b: readonly number[], f: number): V3 => [0, 1, 2].map((i) => a[i]! + (b[i]! - a[i]!) * f) as V3;
      let lift = 0;
      for (let n = 0; n <= COUNT; n++) {
        const f = n / COUNT;
        const along = f * f * (3 - 2 * f);
        // The height falls a little behind the distance, the eye kept 5 over whatever stands under it until
        // the last stretch, and the aim easing from the town to the street over the last two thirds
        const eye = lerp(from.eye, to.eye, along);
        eye[1] = from.eye[1] + (to.eye[1] - from.eye[1]) * along ** 1.1;
        const [cx, cz] = [Math.floor(eye[0]), Math.floor(eye[2])];
        if (f < 0.96 && blocks.holds(cx, cz)) {
          // Over the highest cell standing within 8 under the eye or 3 over it, by a margin that shrinks to none
          let top = -Infinity;
          for (let y = Math.floor(eye[1]) - 8; y <= Math.floor(eye[1]) + 3; y++) if (blocks.solid(cx, y, cz)) top = y + 1;
          lift = Math.max(lift * 0.96, top + 5 * (1 - Math.min(1, Math.max(0, (f - 0.7) / 0.26))) - eye[1]);
        } else lift *= 0.85;
        eye[1] += Math.max(0, lift) * Math.min(1, (1 - f) / 0.03);
        player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]), eye[2]);
        const turn = Math.min(1, Math.max(0, (f - 0.3) / 0.7));
        lookAt(lerp(from.target, to.target, turn * turn * (3 - 2 * turn)));
        await frames(1, 1 / 30);
        const pixels = await pixelsOf(s.shot.root, s.shot.surface.texture);
        written.push(new Promise((done) => video.stdin.write(pixels, () => done())));
        if (last) {
          let sum = 0;
          for (let i = 0; i < pixels.length; i += 64) sum += Math.abs(pixels[i]! - last[i]!) + Math.abs(pixels[i + 1]! - last[i + 1]!) + Math.abs(pixels[i + 2]! - last[i + 2]!);
          changes.push(sum / (pixels.length / 64) / 3);
        }
        last = pixels;
      }
      await Promise.all(written);
      video.stdin.end();
      await new Promise((done) => video.on('close', done));
      const pops = changes.flatMap((change, n) => {
        const round = changes.slice(Math.max(0, n - 6), n + 7).filter((_, k, all) => all[k] !== change).sort((a, b) => a - b);
        const usual = round[Math.floor(round.length / 2)] ?? change;
        return change > usual * 2.5 + 1.5 ? [{ frame: n + 1, change: Math.round(change * 10) / 10, usual: Math.round(usual * 10) / 10 }] : [];
      });
      return { from: from.eye.map(Math.round), to: to.eye.map(Math.round), pops };
    };
    /**
     * The water wheel from 9 cells off its outer face, a little over its hub, at the hour whose sun
     * falls most on that face while well up, turning for three seconds, filmed at 30 a second.
     */
    const wheelClip = async () => {
      const wheel = loam.dressing?.wheels()[0];
      if (!wheel) return { missing: true };
      const { hub, axle } = wheel;
      const length = Math.hypot(axle[0], axle[2]);
      const out = [axle[0] / length, axle[2] / length] as const;
      let [hour, lit] = [12, -Infinity];
      for (let h = 7; h <= 17; h += 0.25) {
        const sun = toSun(h);
        if (sun[1] > 0.25 && sun[0] * out[0] + sun[2] * out[1] > lit) [hour, lit] = [h, sun[0] * out[0] + sun[2] * out[1]];
      }
      day.hour = hour;
      loam.expose(undefined);
      const eye: V3 = [hub[0] + out[0] * 9, hub[1] + 1.5, hub[2] + out[1] * 9];
      await hoverAt(eye);
      player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]), eye[2]);
      lookAt(hub);
      // The town thawed while filming, so the wheel turns
      const frozen = loam.frozen.town;
      if (frozen) loam.freezeTown();
      loam.settle();
      await frames(60, 1 / 30);
      const video = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${WIDTH}x${HEIGHT}`, '-r', '30', '-i', '-', '-vf', 'scale=1280:-2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', OUT ? `${OUT}/mill-water.mp4` : outputPath('places/mill-water.mp4')], { stdio: ['pipe', 'ignore', 'inherit'] });
      const written: Promise<void>[] = [];
      for (let n = 0; n < 90; n++) {
        await frames(1, 1 / 30);
        const pixels = await pixelsOf(s.shot.root, s.shot.surface.texture);
        if (n === 0) keep('mill-water-sun', pixels);
        written.push(new Promise((done) => video.stdin.write(pixels, () => done())));
      }
      await Promise.all(written);
      video.stdin.end();
      await new Promise((done) => video.on('close', done));
      if (frozen) loam.freezeTown();
      return { hour, lit: Math.round(lit * 100) / 100, eye: eye.map(Math.round) };
    };
    // `scout`: the town from eight bearings at two distances at golden hour, for composing its hero by hand
    if (VIEWS.includes('scout')) {
      const golden = hourAt(0.12);
      day.hour = golden;
      loam.expose(undefined);
      const sun = toSun(golden);
      const sunward = Math.atan2(sun[2], sun[0]);
      for (const far of [45, 85]) {
        for (let k = 0; k < 8; k++) {
          const bearing = sunward + (k / 8) * Math.PI * 2;
          const [x, z] = [hx + Math.cos(bearing) * far, hz + Math.sin(bearing) * far];
          await hoverAt([x, hy + 30, z]);
          const g = blocks.holds(Math.floor(x), Math.floor(z)) ? blocks.ground(Math.floor(x), Math.floor(z)) : hy;
          const eye: V3 = [x, Math.max(g, SEA) + (far > 60 ? 12 : 5), z];
          player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]), eye[2]);
          lookAt([hx, hy + 5, hz]);
          loam.settle();
          await frames(40, 1 / 60);
          keep(`scout/${name}-${far}-${k * 45}`, await pixelsOf(s.shot.root, s.shot.surface.texture));
        }
      }
    }
    // `hero`: each site's frame at golden hour, its eye and aim set by hand in `HEROES`
    // `HERO` overrides the frame with JSON in the same shape, for trying one before setting it
    const hero = process.env.HERO ? (JSON.parse(process.env.HERO) as (typeof HEROES)[SiteName]) : HEROES[name];
    if (VIEWS.includes('hero') && hero) {
      notes.hero = await step(`hero-${name}`, async () => {
        const golden = hourAt(0.12);
        day.hour = golden;
        loam.expose(hero.exposure);
        const sun = toSun(golden);
        const bearing = Math.atan2(sun[2], sun[0]) + (hero.bearing * Math.PI) / 180;
        const [x, z] = [hx + Math.cos(bearing) * hero.far, hz + Math.sin(bearing) * hero.far];
        await hoverAt([x, hy + hero.up, z]);
        const g = blocks.holds(Math.floor(x), Math.floor(z)) ? blocks.ground(Math.floor(x), Math.floor(z)) : hy;
        const eye: V3 = [x, (hero.level ? hy : Math.max(g, SEA)) + hero.up, z];
        while (blocks.solid(Math.floor(x), Math.floor(eye[1]), Math.floor(z)) || blocks.solid(Math.floor(x), Math.floor(eye[1]) - 1, Math.floor(z))) eye[1] += 1;
        const side = bearing + Math.PI / 2;
        const target: V3 = [hx + Math.cos(side) * hero.aim[0], hy + hero.aim[1], hz + Math.sin(side) * hero.aim[0]];
        player.position.splice(0, 3, eye[0], eye[1] - (player.eye[1] - player.position[1]), eye[2]);
        lookAt(target);
        loam.settle();
        await frames(90, 1 / 60);
        lookAt(target);
        await frames(20, 1 / 60);
        keep(`hero-${name}`, await pixelsOf(s.shot.root, s.shot.surface.texture));
        return { hour: golden, eye: eye.map(Math.round), target: target.map(Math.round) };
      });
    }
    if (VIEWS.includes('wheel')) notes.wheel = await step(`${name}-wheel`, wheelClip, 300_000);
    if (VIEWS.includes('approach')) notes.approach = await step(`${name}-approach`, approach, 600_000);
    // `cost` times the street, the air and the eye 300 up instead of shooting them
    if (VIEWS.includes('cost')) for (const view of ['street', 'air', 'far']) notes[`cost-${view}`] = await step(`${name}-cost-${view}`, () => cost(view), 600_000);
    for (const view of VIEWS) {
      const e = eyes[view];
      const file = view === 'detail' ? `detail-${name}` : `${name}-${view}`;
      if (e) notes[view] = await step(file, () => capture(file, e.pick, e.hour, e.exposure));
      // From the hill, the landmark stands over the town
      if (view === 'dusk' && e) notes.landmark = await landmarkSeen();
    }
    // Each dwelling's details past its door's frame, and how many pairs near each other share a set
    const kits = laid.houses.flatMap((house) => {
      const kit = loam.dressing?.kit(house);
      return kit ? [{ house, kit: kit.join() }] : [];
    });
    const twins = kits.filter((a, n) => kits.some((b, m) => m > n && a.kit === b.kit && Math.hypot(middleOf(a.house.plot)[0] - middleOf(b.house.plot)[0], middleOf(a.house.plot)[1] - middleOf(b.house.plot)[1]) < 16)).length;
    notes.details = { twins, kits: kits.map(({ house, kit }) => `${house.plot.use}: frame,${kit}`), stoops: laid.houses.filter(stoopOf).map((house) => house.plot.use) };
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
        // A windmill from its hub's height and further off, its sails against the sky round the cap
        const wind = house.plot.mill === 'wind';
        const grounds = ring(mx, mz, wind ? [reach + 8, reach + 11, reach + 14, reach + 18, reach + 22, reach + 27] : [reach + 4, reach + 6, reach + 8, reach + 11, reach + 14, reach + 18], 32);
        const hub = house.floor + 2 * 3 + 2.6;
        const sky = wind ? [4.2, 5.8].flatMap((radius) => Array.from({ length: 16 }, (_, n) => (n / 16) * Math.PI * 2).filter((a) => Math.abs(Math.cos(a)) * radius > 2.8).map((a) => local(house, house.body.width / 2 + Math.cos(a) * radius, hub + Math.sin(a) * radius, 0))) : undefined;
        const pick: Pick = () => rankEyes(worldOf(house), subject, grounds, { toSun: toSun(12), fill: 0.7, ...(wind ? { level: hub + 0.8 } : {}) }).map((eye) => ({ ...eye, sky }));
        if (!pick().length) continue;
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
