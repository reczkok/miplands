import { gltf } from '@typegpu/kit';
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { Mode } from '../src/blocks.ts';
import { Kind } from '../src/cells.ts';
import { boxShape, mark } from '../src/houses.ts';
import { PARTS, type Characters } from '../src/people.ts';
import { QUALITY } from '../src/scene.ts';
import { STAGE } from '../src/tarn.ts';
import { outputPath, pixelsOf, savePng, stage } from './shoot.ts';

/**
 * The tarn toy on dawn.node, into shots/generated/tarn/: the staged tarn over its dry town, then,
 * as `VIEWS` lists, a cut into a basin beside the town, a cut that drains the arm off the ford, and
 * a star into the tarn with the surge sent where a cut leads.
 */
const WIDTH = 1600;
const HEIGHT = 900;
const VIEWS = process.env.VIEWS?.split(',') ?? ['stage'];
const CHARACTERS = ['a', 'b', 'c', 'e', 'f', 'i', 'k', 'm', 'n', 'q'];
/** The middle the volume is held round: the tier's edge between the tarn and the town. */
const MIDDLE = [4275, 7940] as const;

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

async function toy(name: string) {
  const shot = await stage(WIDTH, HEIGHT, { ...QUALITY.medium, light: true, town: true, water: true, characters: await characters(), aim: false, seeded: true });
  const { loam } = shot;
  const { player, blocks, terrain, day } = loam;
  const town = loam.town!;
  const tarn = loam.tarn!;
  const light = loam.light!;
  const notes: Record<string, unknown> = { name };
  const log = (line: string) => ((notes.log ??= [] as string[]) as string[]).push(line);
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
  const film = (file: string, every = 1) => {
    keep = every;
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

  /** Grows the stage: holds the volume over the tier's edge until the tarn is cut and filled and the town stands. */
  async function grow() {
    loam.holdAt([MIDDLE[0], STAGE.tier, MIDDLE[1]]);
    view([MIDDLE[0], STAGE.tier + 120, MIDDLE[1] + 140], [MIDDLE[0], STAGE.tier, MIDDLE[1]]);
    await until(() => tarn.standing, 1200);
    await until(() => town.laid !== undefined, 1200);
    await until(() => !blocks.working, 1800);
    // The pours run their seconds, and the water finds its level
    await frames(900);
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
  /**
   * Digs a channel `width` wide down the slope from row `z0` to row `z1` at columns from `x`, a cell
   * under the land and never rising, as a player's brush does it, a stretch of `rows` at a time.
   */
  const channel = async (x: number, z0: number, z1: number, width: number, rows: number, frames_ = 20) => {
    let floor = Infinity;
    for (let z = z0; z < z1; z += rows) {
      const shape = boxShape([x, 200, z], [width, 90, rows], Kind.air, Mode.all);
      for (let dz = 0; dz < rows && z + dz < z1; dz++) {
        let low = Infinity;
        for (let dx = 0; dx < width; dx++) low = Math.min(low, groundAt(x + dx, z + dz));
        floor = Math.min(floor, low - 1);
        for (let dx = 0; dx < width; dx++) for (let y = floor; y < groundAt(x + dx, z + dz) + 4; y++) mark(shape, x + dx, y, z + dz);
      }
      blocks.stamp([shape]);
      await frames(frames_);
    }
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
    shot, loam, player, blocks, terrain, day, town, tarn, light, notes, log, frames, until, lookAt, groundAt, view, film, cut, capture, tally, grow, notch, bank, channel, blastAt, compare, on,
    async finish() {
      if (video) await cut();
      writeFileSync(outputPath(`tarn/notes-${name}.json`), JSON.stringify(notes, null, 1));
      shot.destroy();
    },
  };
}

if (VIEWS.includes('stage')) {
  it('stages the tarn over its dry town', async () => {
    const t = await toy('stage');
    await t.grow();
    const { hearth } = STAGE;
    // From 210 up over the bench south of the town, the tier and the tarn beyond
    const eye: V3 = [hearth.x + 20, STAGE.bench + 210, hearth.z + 120];
    t.view(eye, [MIDDLE[0], STAGE.bench + 12, MIDDLE[1] - 5]);
    await t.frames(90);
    await t.capture('stage');
    t.notes.stage = { eye, ...t.tally() };
    const grids = t.tarn.grids;
    writeFileSync(outputPath('tarn/grids-stage.bin'), Buffer.concat([Buffer.from(grids.ground.buffer), Buffer.from(grids.settled.buffer), Buffer.from(grids.first.buffer)]));
    await t.finish();
  });
}

/** The basin's middle, beside the town under the west lobe, the cut through the lip, and the channel down to the basin. */
const BASIN = { x: 4238, z: 8006 } as const;
const SILL = { x0: 4233, z0: 7932, x1: 4240, z1: 7940 } as const;
const CHANNEL = { x: 4234, z0: 7940, z1: 7998, width: 4 } as const;
const CHARGES = [[0, 0], [7, 2], [2, 7], [-5, 4], [6, 9]] as const;
/** The middle the volume is held round while the water runs to the basin: the west lobe, the channel, the basin and the town. */
const LOW = [4252, 7962] as const;

if (VIEWS.includes('basin')) {
  it('cuts a sill into a basin beside the town, and its carriers go quiet', async () => {
    const t = await toy('basin');
    await t.grow();
    t.loam.holdAt([LOW[0], STAGE.tier, LOW[1]]);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(120);
    const eye: V3 = [4196, STAGE.bench + 44, 8046];
    t.view(eye, [4252, STAGE.bench + 8, 7974]);
    await t.frames(30);
    t.notes.before = { ...t.tally(), path: t.on(4276, 7940, 4292, 7996) };
    t.film('basin', 2);
    await t.frames(60);
    // The basin: the player's charges beside the town
    for (const [dx, dz] of CHARGES) {
      t.blastAt(BASIN.x + dx, BASIN.z + dz);
      await t.frames(30);
    }
    await t.until(() => !t.blocks.working, 600);
    // The channel down the slope, from under the lip to the basin's rim
    await t.channel(CHANNEL.x, CHANNEL.z0, CHANNEL.z1, CHANNEL.width, 6);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(60);
    // A shallow sill: the lip dug down to the tier's ground at the west end of the arm
    t.notch(SILL.x0, SILL.z0, SILL.x1, SILL.z1, t.tarn.laid.tier);
    t.notes.cut = t.tally();
    // The water runs: two minutes at the fluid's pace
    await t.frames(3600);
    t.notes.ran = { ...t.tally(), basin: t.compare(BASIN.x + 3, BASIN.z + 3), tarn: t.compare(STAGE.lobes[0].x, STAGE.lobes[0].z) };
    // Then a day, compressed, with the hour running
    if (t.loam.frozen.hour) t.loam.freezeHour();
    const watch: unknown[] = [];
    for (let n = 0; n < 2880; n++) {
      await t.frames(1, 0.5);
      if (n % 240 === 0) watch.push({ hour: Number(t.day.hour.toFixed(1)), path: t.on(4276, 7940, 4292, 7996), roles: t.town.laid?.roles });
      if (n === 0) t.keepEvery(8);
    }
    t.notes.day = watch;
    t.notes.after = { ...t.tally(), path: t.on(4276, 7940, 4292, 7996), basin: t.compare(BASIN.x + 3, BASIN.z + 3) };
    await t.finish();
  });
}

/** The shelf the ford crosses, and the spillway blasted at the saddle into the wash. */
const SHELF = { x0: STAGE.shelf.x0, z0: STAGE.arm.z0, x1: STAGE.shelf.x1, z1: STAGE.arm.z1 } as const;

if (VIEWS.includes('ford')) {
  it('drains the arm off the shelf, and barrows take the ford', async () => {
    const t = await toy('ford');
    await t.grow();
    const eye: V3 = [4318, STAGE.tier + 45, 7972];
    t.view(eye, [4277, STAGE.tier - 2, 7918]);
    await t.frames(30);
    t.notes.before = { ...t.tally(), shelf: t.compare(4277, 7927), on: t.on(SHELF.x0, SHELF.z0, SHELF.x1, SHELF.z1) };
    t.film('ford', 2);
    await t.frames(60);
    // A deep spillway: two charges through the saddle, into the wash
    t.blastAt(STAGE.saddle.x, STAGE.saddle.z);
    await t.frames(45);
    t.blastAt(STAGE.saddle.x + 4, STAGE.saddle.z + 4);
    await t.until(() => !t.blocks.working, 600);
    t.notes.cut = t.tally();
    const watch: unknown[] = [];
    let crossed = 0;
    for (let n = 0; n < 9000 && crossed < 3; n++) {
      await t.frames(1);
      const there = t.on(SHELF.x0, SHELF.z0, SHELF.x1, SHELF.z1);
      if (n % 300 === 0) watch.push({ s: n / 30, shelf: t.compare(4277, 7927), arm: t.compare(4250, 7927), on: there, told: t.tarn.waterAt(4277, 7927) ?? null });
      if (there.carrying.length && n % 30 === 0) crossed++;
    }
    t.notes.watch = watch;
    await t.frames(240);
    t.notes.after = { ...t.tally(), shelf: t.compare(4277, 7927), crossed };
    await t.finish();
  });
}

if (VIEWS.includes('surge')) {
  it("sends a star's surge where the player cut", async () => {
    const t = await toy('surge');
    await t.grow();
    t.loam.holdAt([LOW[0], STAGE.tier, LOW[1]]);
    await t.until(() => !t.blocks.working, 600);
    // The player shuts the saddle and cuts a notch as low toward the basin, with its channel, then blasts the basin
    await t.frames(600);
    t.bank(STAGE.saddle.x - 2, STAGE.saddle.z - 3, STAGE.saddle.x + 2, STAGE.saddle.z + 4, t.tarn.laid.tier + 2);
    for (const [dx, dz] of CHARGES) t.blastAt(BASIN.x + dx, BASIN.z + dz);
    await t.until(() => !t.blocks.working, 600);
    await t.channel(CHANNEL.x, CHANNEL.z0, CHANNEL.z1, CHANNEL.width, 6, 1);
    t.notch(SILL.x0, SILL.z0, SILL.x1, SILL.z1, t.tarn.laid.tier + 1);
    await t.until(() => !t.blocks.working, 600);
    await t.frames(120);
    const eye: V3 = [4200, STAGE.tier + 60, 7990];
    t.view(eye, [4245, STAGE.tier - 4, 7935]);
    t.notes.before = t.tally();
    t.film('surge', 2);
    await t.frames(30);
    const [lobe] = STAGE.lobes;
    // The star the hour's jump to morning let fall lands first; then the player's
    let fell = false;
    await t.until(() => (fell ||= t.light.star([lobe.x, STAGE.tier, lobe.z])), 1800);
    t.notes.star = fell;
    const watch: unknown[] = [];
    for (let n = 0; n < 4500; n++) {
      await t.frames(1);
      // The strike lights the night; the surge is watched by day
      if (n === 360) t.day.hour = 9;
      if (n % 300 === 0) watch.push({ s: n / 30, tarn: t.compare(lobe.x, lobe.z), sill: t.compare(4236, 7938), basin: t.compare(BASIN.x + 3, BASIN.z + 3), saddle: t.compare(STAGE.saddle.x + 3, STAGE.saddle.z) });
    }
    t.notes.watch = watch;
    t.notes.after = t.tally();
    await t.finish();
  });
}
