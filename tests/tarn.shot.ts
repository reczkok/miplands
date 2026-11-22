import { gltf } from '@typegpu/kit';
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { expect, it, onTestFinished } from 'vitest';
import { Mode } from '../src/blocks.ts';
import { Kind } from '../src/cells.ts';
import { boxShape, middleOf } from '../src/houses.ts';
import { PARTS, type Characters } from '../src/people.ts';
import { QUALITY } from '../src/scene.ts';
import { STAGE } from '../src/tarn.ts';
import { outputPath, pixelsOf, savePng, stage } from './shoot.ts';

/** The wall clock, taken before a shot seeds its budget clock. */
const wall = performance.now.bind(performance);

/**
 * The tarn toy on dawn.node, into shots/generated/tarn/: the staged tarn over its dry town, then,
 * as `VIEWS` lists, a cut through the near rim that waters a basin beside the town, a cut at the
 * saddle that drains the bay off the ford, and a star into the tarn with the surge sent where a
 * cut leads.
 */
const WIDTH = 1600;
const HEIGHT = 900;
const VIEWS = process.env.VIEWS?.split(',') ?? ['stage'];
const CHARACTERS = ['a', 'b', 'c', 'e', 'f', 'i', 'k', 'm', 'n', 'q'];
/** The middle the volume is held round while the stage grows: the near rim, between the tarn and the town. */
const MIDDLE = [4272, 7935] as const;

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

async function toy(name: string, extra: { fire?: boolean } = {}) {
  const shot = await stage(WIDTH, HEIGHT, { ...QUALITY.medium, light: true, town: true, water: true, ...extra, characters: await characters(), aim: false, seeded: true });
  const { loam } = shot;
  const { player, blocks, terrain, day } = loam;
  const town = loam.town!;
  const tarn = loam.tarn!;
  const light = loam.light!;
  const notes: Record<string, unknown> = { name };
  const log = (line: string) => ((notes.log ??= [] as string[]) as string[]).push(line);
  let video: ReturnType<typeof spawn> | undefined;
  let rolling = true;
  let keep = 1;
  let stepped = 0;
  let held: (() => void) | undefined;
  const frames = async (count: number, dt = 1 / 30) => {
    for (let n = 0; n < count; n++) {
      held?.();
      await shot.run(1, dt);
      if (video && rolling && stepped++ % keep === 0) video.stdin!.write(await pixelsOf(shot.root, shot.surface.texture));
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
  /** Puts the eye at a point looking at another, and keeps it there whatever the frames do. */
  const view = (eye: readonly number[], at: readonly number[]) => {
    if (!player.flying) player.toggleFlying();
    player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
    lookAt(at);
    const [yaw, pitch] = [player.yaw, player.pitch];
    held = () => {
      player.velocity.fill(0);
      player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
      player.face(yaw, pitch);
    };
  };
  /**
   * Keeps the eye a fixed offset from a moving point, looking at it, with the volume following the
   * eye as in play: the far land leaves edited tiles to the volume, so a held volume the eye walks
   * past shows the haze through them.
   */
  const follow = (target: () => readonly number[], offset: readonly number[], looking?: () => readonly number[]) => {
    loam.holdAt(undefined);
    if (!player.flying) player.toggleFlying();
    held = () => {
      const at = target();
      player.velocity.fill(0);
      player.position.splice(0, 3, at[0]! + offset[0]!, at[1]! + offset[1]! - (player.eye[1] - player.position[1]), at[2]! + offset[2]!);
      lookAt(looking?.() ?? at);
    };
  };
  /**
   * Moves the eye along a way from point `from` to point `to` of it over `count` frames, `offset`
   * off a point on it and looking on up the way, its height eased over the steps.
   */
  const dolly = async (way: readonly (readonly number[])[], from: number, to: number, count: number, offset: readonly number[]) => {
    const pointAt = (u: number) => {
      const k = Math.max(0, Math.min(way.length - 2, Math.floor(u)));
      const f = Math.min(1, Math.max(0, u - k));
      const [a, b] = [way[k]!, way[k + 1] ?? way[k]!];
      return [a[0]! + (b[0]! - a[0]!) * f + 0.5, a[1]! + (b[1]! - a[1]!) * f + 0.5];
    };
    let n = 0;
    let [y, ahead] = [Number.NaN, Number.NaN];
    let u = from;
    follow(
      () => {
        u = from + ((to - from) * Math.min(n++, count)) / count;
        const [x, z] = pointAt(u);
        const ground = groundAt(x!, z!) + 1;
        y = Number.isNaN(y) ? ground : y + (ground - y) * 0.08;
        return [x!, y, z!];
      },
      offset,
      () => {
        const [x, z] = pointAt(u + 22);
        const ground = groundAt(x!, z!) + 1.5;
        ahead = Number.isNaN(ahead) ? ground : ahead + (ground - ahead) * 0.08;
        return [x!, ahead, z!];
      },
    );
    await frames(count);
  };
  const film = (file: string, every = 1) => {
    keep = every;
    rolling = true;
    video = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${WIDTH}x${HEIGHT}`, '-r', '30', '-i', '-', '-c:v', 'libx264', '-crf', '21', '-preset', 'slow', '-pix_fmt', 'yuv420p', outputPath(`tarn/${file}.mp4`)]);
  };
  const cut = async () => {
    const done = video!;
    video = undefined;
    done.stdin!.end();
    await new Promise((resolve) => done.on('close', resolve));
  };
  const capture = async (file: string) => savePng(`tarn/${file}`, WIDTH, HEIGHT, await pixelsOf(shot.root, shot.surface.texture));
  const tally = () => {
    const laid = town.laid;
    const water = tarn.laid;
    return {
      hour: Number(day.hour.toFixed(2)),
      houses: laid?.houses.length,
      people: town.figures.length,
      roles: laid?.roles,
      shore: laid?.shore && { x: laid.shore.x, z: laid.shore.z, away: laid.shore.away },
      quarry: laid?.quarry,
      stores: laid?.stores,
      bodies: water.bodies.map((body) => ({ ...body, level: Number(body.level.toFixed(2)), middle: body.middle.map(Math.round) })),
      lost: water.lost,
      settles: water.settles.map((ms) => Number(ms.toFixed(1))),
      history: water.history,
    };
  };

  /** Grows the stage: holds the volume over the near rim until the tarn is laid and filled and the town stands. */
  async function grow() {
    loam.holdAt([MIDDLE[0], STAGE.tier, MIDDLE[1]]);
    view([MIDDLE[0], STAGE.tier + 120, MIDDLE[1] + 140], [MIDDLE[0], STAGE.tier, MIDDLE[1]]);
    await until(() => tarn.standing, 1800);
    await until(() => town.laid !== undefined, 1200);
    await until(() => !blocks.working, 1800);
    // The pours run their seconds, and the water finds its level
    await frames(1200);
    day.hour = 10;
    if (!loam.frozen.hour) loam.freezeHour();
    await frames(60);
    log(`staged: ${JSON.stringify(tally())}`);
  }

  /** Digs a notch through the lip as a player's brush does, its floor at `floor`, over a box of columns. */
  const notch = (x0: number, z0: number, x1: number, z1: number, floor: number) => {
    const shape = boxShape([x0, floor, z0], [x1 - x0, 8, z1 - z0], Kind.air, Mode.all);
    shape.bits.fill(0xffffffff);
    blocks.stamp([shape]);
  };
  /** Builds a box of columns up to `top` with red rock, as a player's placing does. */
  const bank = (x0: number, z0: number, x1: number, z1: number, top: number) => {
    const floor = Math.min(groundAt(x0, z0), groundAt(x1 - 1, z1 - 1));
    const shape = boxShape([x0, floor, z0], [x1 - x0, top - floor, z1 - z0], Kind.clay, Mode.all);
    shape.bits.fill(0xffffffff);
    blocks.stamp([shape]);
  };
  /** Throws a charge at a column, a crater of the player's charges. */
  const blastAt = (x: number, z: number, radius = 6) => loam.blast([x + 0.5, groundAt(x, z), z + 0.5], radius);
  /** The fluid's depth and the rule's surface over a column, to compare. */
  const compare = (x: number, z: number) => {
    const depth = loam.fluid.waterAt(x, z);
    const ground = groundAt(x, z);
    return { at: [x, z], sim: depth === undefined ? null : Number((ground + depth).toFixed(2)), simDepth: depth === undefined ? null : Number(depth.toFixed(2)), rule: tarn.waterAt(x, z) ?? null, ground };
  };
  /** The town's people on a box of columns, and those of them carrying. */
  const on = (x0: number, z0: number, x1: number, z1: number) => {
    const there = town.figures.filter((figure) => figure.x >= x0 && figure.x < x1 && figure.z >= z0 && figure.z < z1 && !figure.inside);
    return { people: there.length, carrying: there.filter((figure) => figure.carry !== 'none').map((figure) => figure.carry) };
  };

  return {
    keepEvery: (every: number) => {
      keep = every;
    },
    pause: () => {
      rolling = false;
    },
    roll: () => {
      rolling = true;
    },
    shot, loam, player, blocks, terrain, day, town, tarn, light, notes, log, frames, until, lookAt, groundAt, view, follow, dolly, film, cut, capture, tally, grow, notch, bank, blastAt, compare, on,
    async finish() {
      if (video) await cut();
      writeFileSync(outputPath(`tarn/notes-${name}.json`), JSON.stringify(notes, null, 1));
      shot.destroy();
    },
  };
}


/** The basin's middle at the gully's foot beside the town, and the player's charges that blast it. */
const BASIN = { x: 4237, z: 8005 } as const;
const CHARGES = [[0, 0], [7, 2], [2, 7], [-5, 4], [6, 9]] as const;
/** The plain cut through the near rim, over the gully's head. */
const CUT = { x0: 4235, z0: 7923, x1: 4241, z1: 7932 } as const;
/** The middle the volume is held round while the water runs to the basin: the near rim, the gully, the basin and the town. */
const LOW = [4252, 7962] as const;
/** The shelf the ford crosses, and the box its crossing is counted on. */
const SHELF = { x: 4290, z: 7911, x0: 4286, z0: 7900, x1: 4295, z1: 7922 } as const;
/** The eyes, each for one claim. */
const EYES = {
  stage: { eye: [4280, STAGE.bench + 205, 8012], at: [4272, 256, 7950] },
  ford: { eye: [4297, STAGE.water + 48, 7950], at: [4290, STAGE.water - 1, 7910] },
  surge: { eye: [4196, STAGE.water + 95, 8012], at: [4238, 258, 7952] },
  /** Over the hearth and the basin from the south, where the well and the margin's fields come. */
  basin: { eye: [4262, STAGE.bench + 26, 8048], at: [4256, STAGE.bench, 8004] },
  /** Low beside the ford on its south bank, looking across the shelf. */
  crossing: { eye: [4297, STAGE.water + 8, 7924], at: [4290, STAGE.water - 1, 7909] },
} as const;

if (VIEWS.includes('stage') || VIEWS.includes('looks')) {
  it('stages the tarn over its dry town', async () => {
    const t = await toy('stage');
    await t.grow();
    t.view(EYES.stage.eye, EYES.stage.at);
    await t.frames(90);
    await t.capture('stage');
    t.notes.stage = { eye: EYES.stage.eye, ...t.tally(), shoreWay: t.town.laid?.shoreWay };
    if (VIEWS.includes('looks')) {
      for (const name of ['ford', 'surge', 'basin', 'crossing'] as const) {
        t.view(EYES[name].eye, EYES[name].at);
        await t.frames(30);
        await t.capture(`look-${name}`);
      }
      const way = t.town.laid?.shoreWay ?? [];
      await t.dolly(way, way.length * UP_PATH.from, way.length * 0.4, 150, UP_PATH.offset);
      await t.capture('look-carriers');
      // Where the water carriers are along the yoke path, a second apart
      const spread: unknown[] = [];
      for (let n = 0; n < 600; n += 30) {
        spread.push(doing(t, ['water']).map((k) => {
          const f = t.town.figures[k]!;
          let best = 0;
          way.forEach(([x, z], i) => {
            if (Math.hypot(f.x - x! - 0.5, f.z - z! - 0.5) < Math.hypot(f.x - way[best]![0]! - 0.5, f.z - way[best]![1]! - 0.5)) best = i;
          });
          return [best, Math.round(Math.hypot(f.x - way[best]![0]! - 0.5, f.z - way[best]![1]! - 0.5)), f.carry, f.inside];
        }));
        await t.frames(30);
      }
      t.notes.spread = { length: way.length, spread };
      // A carrier close, full and going for it
      for (const carry of ['bucket', 'yoke'] as const) {
        const k = () => t.town.figures.findIndex((f) => f.carry === carry && !f.inside && Math.hypot(f.x - STAGE.hearth.x, f.z - STAGE.hearth.z) > 25);
        await t.until(() => k() >= 0, 1800);
        const n = k();
        if (n < 0) continue;
        const figure = () => t.town.figures[n]!;
        t.follow(() => [figure().x, t.groundAt(figure().x, figure().z) + 1, figure().z], [3.2, 1.8, 3.2]);
        await t.frames(20);
        await t.capture(`look-${carry}`);
        t.loam.holdAt([LOW[0], STAGE.tier, LOW[1]]);
      }
    }
    await t.finish();
  });
}

type Toy = Awaited<ReturnType<typeof toy>>;

/** The dolly up the yoke path: 6 over it, off its east side and behind, from near the town to near the shore. */
const UP_PATH = { from: 0.08, to: 0.8, offset: [4, 5, 6] } as const;
/** Where the yoke path climbs the slope, as fractions of it, and the stretch of it a file of carriers fills. */
const CLIMB = [0.4, 0.85] as const;
const STRETCH = 24;

/**
 * An eye low beside a point of a way: 8 back down it, 7 off its side on the lower ground and 5 up,
 * looking up the way past the point, so whoever walks it goes by in file.
 */
const besideOf = (t: Toy, way: readonly (readonly number[])[], at: number) => {
  const [a, b] = [way[Math.max(0, at - 4)]!, way[Math.min(way.length - 1, at + 4)]!];
  const length = Math.hypot(b[0]! - a[0]!, b[1]! - a[1]!) || 1;
  const [dx, dz] = [(b[0]! - a[0]!) / length, (b[1]! - a[1]!) / length];
  const [px, pz] = [way[at]![0]! + 0.5, way[at]![1]! + 0.5];
  const sides = [1, -1].map((side) => [px - dx * 8 - dz * 7 * side, pz - dz * 8 + dx * 7 * side] as const);
  const [ex, ez] = sides.sort((p, q) => t.groundAt(p[0], p[1]) - t.groundAt(q[0], q[1]))[0]!;
  const ground = Math.max(t.groundAt(ex, ez), t.groundAt(px, pz));
  return { eye: [ex, ground + 5, ez] as V3, at: [px + dx * 4, t.groundAt(px + dx * 4, pz + dz * 4) + 1, pz + dz * 4] as V3 };
};

/** Whether a figure carries water, full or going for it. */
const yoked = (carry: string) => carry === 'bucket' || carry === 'yoke';

/** The roster's indices doing a trade. */
const doing = (t: Toy, roles: readonly string[]) => (t.town.laid?.roster ?? []).flatMap((role, n) => (roles.includes(role) ? [n] : []));

if (VIEWS.includes('carriers')) {
  it('cuts the near rim into a basin beside the town, and its carriers turn to stone', async () => {
    const t = await toy('carriers');
    await t.grow();
    t.loam.holdAt([LOW[0], STAGE.tier, LOW[1]]);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(120);
    const line = [...(t.town.laid?.shoreWay ?? [])];
    const carriers = doing(t, ['water']);
    /** Where a figure is along the yoke path, and how far off it. */
    const along = (k: number) => {
      const f = t.town.figures[k]!;
      let [best, off] = [0, Infinity];
      line.forEach(([x, z], i) => {
        const d = Math.hypot(f.x - x! - 0.5, f.z - z! - 0.5);
        if (d < off) [best, off] = [i, d];
      });
      return { at: best, off };
    };
    /** The most water carriers on one stretch of the climb, and that stretch's middle. */
    const file = () => {
      const at = doing(t, ['water'])
        .filter((k) => !t.town.figures[k]!.inside && yoked(t.town.figures[k]!.carry))
        .map(along)
        .filter(({ at, off }) => off < 2.5 && at > line.length * CLIMB[0] && at < line.length * CLIMB[1])
        .map(({ at }) => at)
        .sort((p, q) => p - q);
      let most = { count: 0, middle: Math.round(line.length / 2) };
      for (let i = 0; i < at.length; i++) {
        const j = at.findLastIndex((v) => v <= at[i]! + STRETCH);
        if (j - i + 1 > most.count) most = { count: j - i + 1, middle: Math.round((at[i]! + at[j]!) / 2) };
      }
      return most;
    };
    /** The people on the yoke path where it climbs the slope, and those of them with a yoke. */
    const path = () => {
      const on = t.town.figures.flatMap((f, k) => (f.inside ? [] : [{ f, ...along(k) }])).filter(({ at, off }) => off < 2.5 && at > line.length * CLIMB[0] && at < line.length * CLIMB[1]);
      return { people: on.length, yoked: on.filter(({ f }) => yoked(f.carry)).length, full: on.filter(({ f }) => f.carry === 'bucket').length };
    };
    t.notes.before = { ...t.tally(), carriers, path: path() };
    // Before: the carriers strung out on the climb, seen low from below its stretch and off to the side
    t.notes.strung = await t.until(() => file().count >= 4, 14400, 0.25);
    const { middle, count } = file();
    const beside = besideOf(t, line, middle);
    t.notes.file = { middle, count, length: line.length, path: path(), beside };
    t.view(beside.eye, beside.at);
    await t.frames(5);
    t.film('carriers');
    await t.frames(300);
    t.pause();
    // The player's charges for the basin, and a plain cut through the near rim, at the still water's level
    for (const [dx, dz] of CHARGES) {
      t.blastAt(BASIN.x + dx, BASIN.z + dz);
      await t.frames(30);
    }
    await t.until(() => !t.blocks.working, 600);
    t.notch(CUT.x0, CUT.z0, CUT.x1, CUT.z1, STAGE.water);
    t.notes.cut = t.tally();
    await t.until(() => doing(t, ['water']).length < carriers.length, 7200);
    await t.frames(900);
    t.notes.ran = { ...t.tally(), basin: t.compare(BASIN.x + 3, BASIN.z + 3), rim: t.compare(4240, 7922) };
    // After: the same spot, once the last walk down is done
    t.notes.cleared = await t.until(() => path().people === 0, 3600);
    t.view(beside.eye, beside.at);
    await t.frames(5);
    t.roll();
    await t.frames(240);
    t.pause();
    t.notes.empty = { ...t.tally(), path: path() };
    // A day, compressed, with the hour running: the freed hands take up other trades
    if (t.loam.frozen.hour) t.loam.freezeHour();
    const watch: unknown[] = [];
    for (let n = 0; n < 2880; n++) {
      await t.frames(1, 0.5);
      if (n % 240 === 0) watch.push({ hour: Number(t.day.hour.toFixed(1)), roles: t.town.laid?.roles, hands: t.town.laid?.hands });
    }
    t.notes.day = watch;
    t.day.hour = 10;
    t.loam.freezeHour();
    // The player opens the ford too, and the same hands bring stone over it by barrow
    t.loam.holdAt([4288, STAGE.tier, 7962]);
    t.blastAt(STAGE.saddle.x, STAGE.saddle.z);
    await t.frames(45);
    t.blastAt(STAGE.saddle.x + 4, STAGE.saddle.z + 3);
    await t.until(() => !t.blocks.working, 600);
    const hearth = (k: number) => Math.hypot(t.town.figures[k]!.x - STAGE.hearth.x, t.town.figures[k]!.z - STAGE.hearth.z);
    const quarry = t.town.laid?.quarry?.middle ?? [0, 0];
    /** Pushing a loaded barrow along the quarry way, clear of the quarry and the town. */
    const barrow = (k: number) => {
      const f = t.town.figures[k]!;
      return f.carry === 'barrow' && !f.inside && f.moving > 0.5 && hearth(k) > 30 && Math.hypot(f.x - quarry[0]!, f.z - quarry[1]!) > 20;
    };
    const former = () => carriers.find(barrow);
    t.notes.forded = await t.until(() => t.town.laid?.haulWay?.taken === true, 7200, 0.25);
    t.notes.barrow = await t.until(() => former() !== undefined, 7200, 0.25);
    // None of them took to the barrows: whoever pushes one, named as such in the notes
    const n = former() ?? t.town.figures.findIndex((_, k) => barrow(k));
    t.notes.former = carriers.includes(n);
    t.notes.hands = { roster: carriers.map((k) => t.town.laid?.roster[k]), carrying: carriers.map((k) => t.town.figures[k]?.carry), followed: n, hands: t.town.laid?.hands, haulWay: t.town.laid?.haulWay && { length: Math.round(t.town.laid.haulWay.length), taken: t.town.laid.haulWay.taken } };
    if (n >= 0) {
      const figure = () => t.town.figures[n]!;
      t.follow(() => [figure().x, t.groundAt(figure().x, figure().z) + 1, figure().z], [-4, 5, 5]);
      await t.frames(30);
      t.roll();
      await t.frames(300);
    }
    await t.cut();
    t.notes.after = t.tally();
    await t.finish();
  });
}

if (VIEWS.includes('basin')) {
  it('waters the town from the basin: a well by the hearth, and fields green along the margin', async () => {
    const t = await toy('basin');
    await t.grow();
    t.loam.holdAt([LOW[0], STAGE.tier, 7984]);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(120);
    const state = () => {
      const laid = t.town.laid!;
      return { hour: Number(t.day.hour.toFixed(1)), well: (laid.why as Record<string, string>).well, quarry: laid.quarry, hands: laid.hands, civics: laid.civics.map((c) => ({ kind: c.kind, middle: c.middle.map(Math.round) })), works: laid.works, fields: laid.fields.map((f) => [f.middle.map(Math.round), f.stage]), stores: laid.stores, roles: laid.roles };
    };
    t.notes.before = { ...t.tally(), state: state() };
    t.view(EYES.basin.eye, EYES.basin.at);
    await t.frames(30);
    await t.capture('basin-before');
    for (const [dx, dz] of CHARGES) t.blastAt(BASIN.x + dx, BASIN.z + dz);
    await t.until(() => !t.blocks.working, 600);
    t.notch(CUT.x0, CUT.z0, CUT.x1, CUT.z1, STAGE.water);
    t.film('basin', 5);
    await t.frames(240);
    // Two days and a half, compressed, with the hour running
    if (t.loam.frozen.hour) t.loam.freezeHour();
    const watch: unknown[] = [];
    // Filmed by day only: the nights pass off camera
    let rolling = true;
    for (let n = 0; n < 5400; n++) {
      await t.frames(1, 0.5);
      if (n % 300 === 0) watch.push(state());
      const light = t.day.hour > 6.5 && t.day.hour < 19;
      if (light !== rolling) (light ? t.roll : t.pause)();
      rolling = light;
    }
    t.notes.watch = watch;
    await t.cut();
    t.day.hour = 10;
    t.loam.freezeHour();
    await t.frames(120);
    await t.capture('basin-after');
    t.notes.after = { ...t.tally(), state: state() };
    await t.finish();
  });
}

if (VIEWS.includes('stall')) {
  it('stalls the stone houses until the ford opens and the barrows come', async () => {
    const t = await toy('stall');
    await t.grow();
    t.loam.holdAt([4288, STAGE.tier, 7962]);
    await t.until(() => !t.blocks.working, 600);
    const site = () => t.town.laid?.site;
    const state = () => {
      const s = site();
      const laid = t.town.laid!;
      return { hour: Number(t.day.hour.toFixed(1)), site: s && { walls: s.house.plot.walls, courses: Number(s.courses.toFixed(2)), of: s.of, lacking: s.lacking, delivered: s.delivered }, stores: laid.stores, rim: laid.quarry?.rim, roles: laid.roles, way: laid.haulWay && { length: Math.round(laid.haulWay.length), taken: laid.haulWay.taken } };
    };
    // The town works on until its stone house has stood short of stone, the pile empty, a while
    if (t.loam.frozen.hour) t.loam.freezeHour();
    const waited: unknown[] = [];
    const short = () => site()?.house.plot.walls === 'stone' && site()?.lacking === 'stone' && t.town.laid?.stores?.stone === 0;
    let since = 0;
    for (let n = 0; n < 4320 && !(since > 300 && t.day.hour > 8 && t.day.hour < 15); n++) {
      await t.frames(1, 0.5);
      since = short() ? since + 1 : 0;
      if (n % 240 === 0) waited.push(state());
    }
    t.notes.waited = waited;
    t.loam.freezeHour();
    await t.frames(300);
    t.notes.stalled = state();
    const s = site()!;
    // From the street in front of its door, where the builders stand and its stone pile lies
    const [mx, mz] = middleOf(s.house.plot);
    const [dx, ground, dz] = s.house.door;
    const away = Math.hypot(dx - mx, dz - mz) || 1;
    const [ux, uz] = [(dx - mx) / away, (dz - mz) / away];
    const siteEye = { eye: [dx + ux * 8 - uz * 4, ground + 4.5, dz + uz * 8 + ux * 4] as V3, at: [dx + ux * 1.5, ground + 1, dz + uz * 1.5] as V3 };
    t.notes.siteEye = siteEye;
    // Builders idle by the plot with nothing to lay
    const idle = () => doing(t, ['build']).filter((k) => {
      const f = t.town.figures[k]!;
      return !f.inside && f.moving < 0.1 && Math.hypot(f.x - dx, f.z - dz) < 6;
    }).length;
    t.notes.idle = await t.until(() => idle() >= 3, 1800);
    t.view(siteEye.eye, siteEye.at);
    await t.frames(30);
    t.film('stall');
    await t.frames(240);
    t.pause();
    // The player opens the ford: two charges at the saddle
    t.blastAt(STAGE.saddle.x, STAGE.saddle.z);
    await t.frames(45);
    t.blastAt(STAGE.saddle.x + 4, STAGE.saddle.z + 3);
    await t.until(() => !t.blocks.working, 600);
    const barrows = () => t.on(SHELF.x0, SHELF.z0 - 4, SHELF.x1, SHELF.z1 + 4).carrying.filter((carry) => carry === 'barrow').length;
    t.notes.crossing = await t.until(() => barrows() > 0, 12000);
    t.notes.opened = state();
    // The barrows over the ford
    t.view(EYES.crossing.eye, EYES.crossing.at);
    await t.frames(15);
    t.roll();
    await t.frames(240);
    t.pause();
    // And the house going up again: every third frame until two courses more are laid
    const from = site()?.courses ?? 0;
    t.view(siteEye.eye, siteEye.at);
    await t.frames(15);
    // Fast while the stone comes over from the store, then every third frame as the courses go up
    t.keepEvery(12);
    t.roll();
    const resumed: unknown[] = [];
    for (let n = 0; n < 5400 && site()?.house === s.house && (site()?.courses ?? 0) < from + 2; n++) {
      if ((site()?.courses ?? 0) > from) t.keepEvery(3);
      await t.frames(1);
      if (n % 300 === 0) resumed.push(state());
    }
    await t.frames(90);
    t.notes.resumed = resumed;
    await t.cut();
    t.notes.after = state();
    await t.finish();
  });
}

if (VIEWS.includes('trade')) {
  it('trades the pond for the ford, and a star brings the run back', async () => {
    const t = await toy('trade');
    await t.grow();
    const over = [LOW[0], STAGE.tier, 7984] as const;
    t.loam.holdAt(over);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(120);
    const pond = () => t.tarn.laid.bodies.find((body) => Math.hypot(body.middle[0] - BASIN.x, body.middle[1] - BASIN.z) < 15);
    const state = () => {
      const laid = t.town.laid!;
      const p = pond();
      return {
        hour: Number(t.day.hour.toFixed(1)),
        lake: t.compare(STAGE.lake.x, STAGE.lake.z).rule,
        pond: p && { level: Number(p.level.toFixed(2)), volume: p.volume, columns: p.columns, fed: p.fed },
        shore: laid.shore?.away,
        water: laid.roles.water ?? 0,
        well: laid.civics.some((c) => c.kind === 'well'),
        margin: laid.fields.filter((f) => f.margin).map((f) => (f.withered ? 'withered' : f.stage)),
      };
    };
    /** Runs the hours on, `dt` a frame, filming by day only, noting the state each `every` frames. */
    const days = async (count: number, until: () => boolean, into: unknown[], every = 360) => {
      if (t.loam.frozen.hour) t.loam.freezeHour();
      let rolling = true;
      for (let n = 0; n < count && !until(); n++) {
        await t.frames(1, 1);
        if (n % every === 0) into.push(state());
        const light = t.day.hour > 6.5 && t.day.hour < 19;
        if (light !== rolling) (light ? t.roll : t.pause)();
        rolling = light;
      }
      t.roll();
      t.day.hour = 10;
      t.loam.freezeHour();
    };
    t.notes.before = state();
    t.view(EYES.basin.eye, EYES.basin.at);
    await t.frames(30);
    // The basin and its cut: the pond fills, its run keeps it, the strips green and the well goes in
    t.film('trade', 8);
    for (const [dx, dz] of CHARGES) t.blastAt(BASIN.x + dx, BASIN.z + dz);
    await t.until(() => !t.blocks.working, 600);
    t.notch(CUT.x0, CUT.z0, CUT.x1, CUT.z1, STAGE.water);
    t.keepEvery(3);
    await t.frames(600);
    t.keepEvery(8);
    const fed: unknown[] = [];
    await days(7200, () => t.town.laid!.civics.some((c) => c.kind === 'well') && t.day.hour > 9, fed);
    t.notes.fed = fed;
    t.notes.kept = state();
    await t.frames(60);
    await t.capture('trade-fed');
    // The ford: the player blasts the saddle, off this eye, and the tarn drops below the basin's cut
    t.pause();
    t.loam.holdAt([4288, STAGE.tier, 7962]);
    await t.until(() => !t.blocks.working, 600);
    const settled = t.tarn.laid.settles.length;
    t.blastAt(STAGE.saddle.x, STAGE.saddle.z);
    await t.frames(45);
    t.blastAt(STAGE.saddle.x + 4, STAGE.saddle.z + 3);
    await t.until(() => !t.blocks.working, 600);
    await t.until(() => t.tarn.laid.settles.length > settled && t.compare(STAGE.lake.x, STAGE.lake.z).rule !== null && t.tarn.laid.bodies.some((body) => body.level < STAGE.water - 0.5 && body.columns > 2000), 600);
    t.notes.forded = state();
    t.loam.holdAt(over);
    await t.until(() => !t.blocks.working, 600);
    t.view(EYES.basin.eye, EYES.basin.at);
    await t.frames(15);
    t.roll();
    // Unfed, the pond soaks away over days: the well dries, the strips wither, the carriers go up again
    const unfed: unknown[] = [];
    await days(6 * 720, () => !pond() && (t.town.laid!.roles.water ?? 0) > 1 && t.day.hour > 9, unfed);
    t.notes.unfed = unfed;
    t.notes.dry = state();
    await t.frames(60);
    await t.capture('trade-dry');
    // A star in the tarn: while its swelling stands over the cut, the run fills the pond again
    const { lake } = STAGE;
    let fell = false;
    t.notes.star = await t.until(() => (fell ||= t.light.star([lake.x, STAGE.water, lake.z])), 1800);
    t.roll();
    t.keepEvery(2);
    const back: unknown[] = [];
    // The swelling stands over the cut for about twenty seconds: the run is filmed by day
    for (let n = 0; n < 900; n++) {
      await t.frames(1);
      if (n === 90) t.day.hour = 10;
      if (n === 240) await t.capture('trade-back');
      if (n % 120 === 0) back.push(state());
    }
    t.keepEvery(8);
    await days(720, () => false, back, 180);
    t.notes.back = back;
    await t.cut();
    t.notes.after = state();
    await t.finish();
  });
}

if (VIEWS.includes('play')) {
  it('loads for play: the stage stands with the player at the hearth, and a star swells the tarn', async () => {
    const errors: unknown[] = [];
    const logged = console.error;
    console.error = (...args: unknown[]) => {
      errors.push(args.map(String).join(' '));
      logged(...args);
    };
    onTestFinished(() => {
      console.error = logged;
    });
    const t = await toy('play', { fire: true });
    const where = () => t.player.position.map((v) => Number(v.toFixed(1)));
    t.notes.spawn = where();
    t.notes.standing = await t.until(() => t.tarn.standing, 3600);
    t.notes.town = await t.until(() => t.town.laid !== undefined, 1800);
    await t.until(() => !t.blocks.working, 1800);
    await t.frames(900);
    t.day.hour = 10;
    await t.frames(60);
    const [x, , z] = t.player.position;
    t.notes.player = { at: where(), ground: t.groundAt(x!, z!), following: t.blocks.holds(4282, 8060) };
    t.notes.staged = t.tally();
    await t.capture('play-hearth');
    const settled = t.tarn.laid.settles.length;
    const { lake } = STAGE;
    // A star still falling elsewhere holds the next back, as the key says
    let fell = false;
    t.notes.star = await t.until(() => (fell ||= t.light.star([lake.x, STAGE.water, lake.z])), 5400);
    t.notes.struck = await t.until(() => t.tarn.laid.settles.length > settled, 1800);
    t.notes.errors = errors;
    await t.finish();
    expect(t.notes.standing && t.notes.town && t.notes.star && t.notes.struck).toBe(true);
    expect(errors).toEqual([]);
  });
}

if (VIEWS.includes('cost')) {
  it('times the settle rule on the lake', async () => {
    const t = await toy('cost');
    await t.grow();
    // The shot's budget clock steps 0.05 a read: the settles are timed on the wall clock
    const steady = performance.now;
    performance.now = wall;
    onTestFinished(() => {
      performance.now = steady;
    });
    t.loam.holdAt([LOW[0], STAGE.tier, LOW[1]]);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(60);
    const from = t.tarn.laid.settles.length;
    const since = (n: number) => t.tarn.laid.settles.slice(n).map((ms) => Number(ms.toFixed(2)));
    const levels = () => t.tarn.laid.bodies.map((body) => [Number(body.level.toFixed(2)), body.columns]);
    for (const [dx, dz] of CHARGES) t.blastAt(BASIN.x + dx, BASIN.z + dz);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(60);
    let n = t.tarn.laid.settles.length;
    t.notch(CUT.x0, CUT.z0, CUT.x1, CUT.z1, STAGE.water);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(60);
    const basin = { blasts: since(from).slice(0, n - from), cut: since(n), levels: levels() };
    // The saddle lies outside the volume held over the near rim
    t.loam.holdAt([4288, STAGE.tier, 7962]);
    await t.until(() => !t.blocks.working, 600);
    n = t.tarn.laid.settles.length;
    t.blastAt(STAGE.saddle.x, STAGE.saddle.z);
    await t.frames(45);
    t.blastAt(STAGE.saddle.x + 4, STAGE.saddle.z + 3);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(60);
    const ford = { cuts: since(n), levels: levels() };
    // The last settle again and again over the land as it stands, for a median
    n = t.tarn.laid.settles.length;
    for (let k = 0; k < 25; k++) {
      t.tarn.edited(STAGE.lake.x - 40, STAGE.lake.z - 40, STAGE.lake.x + 40, STAGE.lake.z + 40);
      await t.frames(2);
    }
    const again = since(n).sort((p, q) => p - q);
    t.notes.cost = { basin, ford, again: { runs: again.length, median: again[again.length >> 1], max: again.at(-1) }, columns: t.tarn.laid.bodies.reduce((sum, body) => sum + body.columns, 0) };
    await t.finish();
  });
}

if (VIEWS.includes('ford')) {
  it('drains the bay off the shelf, and barrows take the ford', async () => {
    const t = await toy('ford');
    await t.grow();
    t.loam.holdAt([4296, STAGE.tier, 7932]);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(120);
    t.view(EYES.ford.eye, EYES.ford.at);
    await t.frames(30);
    t.notes.before = { ...t.tally(), shelf: t.compare(SHELF.x, SHELF.z), on: t.on(SHELF.x0, SHELF.z0, SHELF.x1, SHELF.z1) };
    t.film('ford', 3);
    await t.frames(90);
    // A deep spillway: two charges through the saddle, into the wash
    t.blastAt(STAGE.saddle.x, STAGE.saddle.z);
    await t.frames(45);
    t.blastAt(STAGE.saddle.x + 4, STAGE.saddle.z + 3);
    await t.until(() => !t.blocks.working, 600);
    t.notes.cut = t.tally();
    const watch: unknown[] = [];
    let crossed = 0;
    for (let n = 0; n < 12000 && crossed < 4; n++) {
      await t.frames(1);
      const there = t.on(SHELF.x0, SHELF.z0, SHELF.x1, SHELF.z1);
      if (n % 300 === 0) watch.push({ s: n / 30, shelf: t.compare(SHELF.x, SHELF.z), lake: t.compare(STAGE.lake.x, STAGE.lake.z), on: there, told: t.tarn.waterAt(SHELF.x, SHELF.z) ?? null });
      if (there.carrying.includes('stone') && n % 45 === 0) crossed++;
    }
    t.notes.watch = watch;
    await t.frames(300);
    t.notes.after = { ...t.tally(), shelf: t.compare(SHELF.x, SHELF.z), crossed };
    await t.finish();
  });
}

if (VIEWS.includes('surge')) {
  it("sends a star's surge down the gully the player cut", async () => {
    const t = await toy('surge');
    await t.grow();
    t.loam.holdAt([LOW[0], STAGE.tier, LOW[1]]);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(300);
    // The player banks the saddle up, blasts the basin, and cuts the near rim a cell over the still water
    t.bank(STAGE.saddle.x - 3, STAGE.saddle.z - 3, STAGE.saddle.x + 3, STAGE.saddle.z + 4, STAGE.water + 3);
    for (const [dx, dz] of CHARGES) t.blastAt(BASIN.x + dx, BASIN.z + dz);
    await t.until(() => !t.blocks.working, 600);
    t.notch(CUT.x0, CUT.z0, CUT.x1, CUT.z1, STAGE.water + 1);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(120);
    t.view(EYES.surge.eye, EYES.surge.at);
    t.notes.before = t.tally();
    t.film('surge', 2);
    await t.frames(30);
    const { lake } = STAGE;
    // The star the hour's jump to morning let fall lands first; then the player's
    let fell = false;
    await t.until(() => (fell ||= t.light.star([lake.x, STAGE.water, lake.z])), 1800);
    t.notes.star = fell;
    const watch: unknown[] = [];
    for (let n = 0; n < 4500; n++) {
      await t.frames(1);
      // The strike lights the night; the surge is watched by day
      if (n === 360) t.day.hour = 9;
      if (n % 300 === 0) watch.push({ s: n / 30, tarn: t.compare(lake.x, lake.z), rim: t.compare(4240, 7922), cut: t.compare(4238, 7928), basin: t.compare(BASIN.x + 3, BASIN.z + 3), saddle: t.compare(STAGE.saddle.x, STAGE.saddle.z) });
    }
    t.notes.watch = watch;
    t.notes.after = t.tally();
    await t.finish();
  });
}

if (VIEWS.includes('far')) {
  it('shows the tarn and the pond from afar, outside the fluid window', async () => {
    const t = await toy('far');
    await t.grow();
    t.loam.holdAt([LOW[0], STAGE.tier, LOW[1]]);
    await t.until(() => !t.blocks.working, 600);
    for (const [dx, dz] of CHARGES) t.blastAt(BASIN.x + dx, BASIN.z + dz);
    await t.until(() => !t.blocks.working, 600);
    t.notch(CUT.x0, CUT.z0, CUT.x1, CUT.z1, STAGE.water);
    await t.until(() => t.town.laid?.shore?.away !== undefined && t.town.laid.shore.away < 60, 7200);
    await t.frames(300);
    // The player's own window: it follows the eye, 300 south of the town and 250 over the bench
    t.loam.holdAt(undefined);
    const eye: V3 = [4262, STAGE.bench + 250, 8320];
    t.view(eye, [4262, STAGE.bench + 10, 7965]);
    await t.until(() => !t.blocks.working, 900);
    await t.frames(300);
    await t.capture('far');
    t.notes.far = { eye, ...t.tally(), pooled: t.loam.fluid.pooled, sim: { tarn: t.compare(STAGE.lake.x, STAGE.lake.z), basin: t.compare(BASIN.x + 3, BASIN.z + 3) } };
    await t.finish();
  });
}
