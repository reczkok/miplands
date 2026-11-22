import { gltf } from '@typegpu/kit';
import { spawn } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { Kind } from '../src/cells.ts';
import { PARTS, type Characters } from '../src/people.ts';
import { QUALITY } from '../src/scene.ts';
import { outputPath, pixelsOf, savePng, stage } from './shoot.ts';

/**
 * The play build's fire on dawn.node, into shots/generated/play/: a grown town by the first
 * monument, the woods upwind of it struck by day with the hour held, and the head let run until it
 * burns 100 cells from the nearest house. Then, at the fire's own pace, `lost` leaves it be, and
 * `saved` has a player cut a break across its way with a brush at five cells a second and craters
 * along the stretch the head comes at, as `RUNS` lists. Each
 * films the fire from above the town, a frame kept every `KEEP` steps.
 */
const WIDTH = 1600;
const HEIGHT = 900;
const RUNS = process.env.RUNS?.split(',') ?? ['lost', 'saved'];
const CHARACTERS = ['a', 'b', 'c', 'e', 'f', 'i', 'k', 'm', 'n', 'q'];
/** The fire's wind, as `fire.ts` blows it. */
const WIND = [0.8, 0.6] as const;
const ACROSS = [-WIND[1], WIND[0]] as const;
/** How near the head comes to a house before the player starts, in cells. */
const MARK = 100;
/** A step's length once the player starts, and how many steps each kept frame stands for. */
const DT = 1 / 10;
const KEEP = 3;
/** The longest the fire may run after the mark, in seconds. */
const AFTER = 900;
/** The player's brush: a sphere taking away, its radius, and the cells it moves a tick, ten ticks a second. */
const BRUSH = { radius: 4, step: 0.5 } as const;
/** The player's craters: a thrown charge's radius, and the seconds between throws. */
const CRATER = { radius: 6, every: 2 } as const;

type V3 = [number, number, number];
type V2 = readonly [number, number];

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

async function play(run: string) {
  const shot = await stage(WIDTH, HEIGHT, { ...QUALITY.medium, light: true, town: true, fire: true, characters: await characters(), aim: false, seeded: true });
  const { loam } = shot;
  const { player, blocks, terrain, day } = loam;
  const light = loam.light!;
  const town = loam.town!;
  const fire = loam.fire!;
  const notes: Record<string, unknown> = { run };
  const log = (line: string) => ((notes.log ??= [] as string[]) as string[]).push(line);
  let video: ReturnType<typeof spawn> | undefined;
  let stepped = 0;
  let held: (() => void) | undefined;
  const frames = async (count: number, dt = 1 / 30) => {
    for (let n = 0; n < count; n++) {
      held?.();
      await shot.run(1, dt);
      if (video && stepped++ % KEEP === 0) video.stdin!.write(await pixelsOf(shot.root, shot.surface.texture));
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
  const hoverAt = async (eye: readonly number[]) => {
    held = undefined;
    if (!player.flying) player.toggleFlying();
    const put = () => player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
    put();
    const [x, z] = [Math.floor(eye[0]!), Math.floor(eye[2]!)];
    await until(() => blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0, 400);
    await frames(20);
    put();
  };
  /** Keeps the eye where it is, looking the same way, whatever the frames do. */
  const hold = () => {
    const eye = [...player.eye];
    const [yaw, pitch] = [player.yaw, player.pitch];
    held = () => {
      player.velocity.fill(0);
      player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
      player.face(yaw, pitch);
    };
  };
  const film = (name: string) => {
    video = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${WIDTH}x${HEIGHT}`, '-r', '30', '-i', '-', '-vf', 'scale=1280:-2', '-c:v', 'libx264', '-crf', '21', '-preset', 'slow', '-pix_fmt', 'yuv420p', outputPath(`play/${name}.mp4`)]);
  };
  const cut = async () => {
    const done = video!;
    video = undefined;
    done.stdin!.end();
    await new Promise((resolve) => done.on('close', resolve));
  };
  const capture = async (name: string) => savePng(`play/${name}`, WIDTH, HEIGHT, await pixelsOf(shot.root, shot.surface.texture));
  return {
    shot, loam, player, blocks, terrain, day, light, town, fire, notes, log, frames, until, lookAt, groundAt, hoverAt, hold, film, cut, capture,
    async finish() {
      if (video) await cut();
      writeFileSync(outputPath(`play/notes-${run}.json`), JSON.stringify(notes, null, 1));
      shot.destroy();
    },
  };
}

/** The town's houses as points to measure the fire against: each one's corners and middle. */
function housePoints(houses: readonly { columns: Set<number> }[]) {
  const points: V2[] = [];
  for (const house of houses) {
    let [x0, z0, x1, z1] = [Infinity, Infinity, -Infinity, -Infinity];
    for (const key of house.columns) {
      const [x, z] = [Math.floor(key / 65536) - 32768, (key % 65536) - 32768];
      [x0, z0, x1, z1] = [Math.min(x0, x), Math.min(z0, z), Math.max(x1, x + 1), Math.max(z1, z + 1)];
    }
    points.push([x0, z0], [x1, z0], [x0, z1], [x1, z1], [(x0 + x1) / 2, (z0 + z1) / 2]);
  }
  return points;
}

for (const run of RUNS) {
  it(`fights a fire at the town: ${run}`, async () => {
    const toy = await play(run);
    const { loam, town, fire, light, terrain, log, notes, frames, until, lookAt, groundAt, hoverAt, hold } = toy;
    try {
      // The town grown by the first monument
      loam.day.hour = 10;
      await until(() => light.monuments.length > 0, 900);
      const monument = light.monuments[0]!;
      await hoverAt([monument.x + 0.5, monument.top + 30, monument.z + 0.5]);
      await until(() => town.laid !== undefined, 600);
      const [hx, hy, hz] = town.laid!.hearth;
      await hoverAt([hx, hy + 25, hz]);
      await until(() => !loam.blocks.working, 900);
      town.build(12);
      await until(() => !loam.blocks.working, 1800);
      await frames(60);
      loam.freezeHour();
      loam.day.hour = 11;
      const houses = town.laid!.houses;
      const points = housePoints(houses);
      const [cx, cz] = [points.reduce((sum, p) => sum + p[0], 0) / points.length, points.reduce((sum, p) => sum + p[1], 0) / points.length];
      log(`${houses.length} houses round ${Math.round(cx)},${Math.round(cz)}`);

      // The woods upwind, where the head will run at the houses: the most wooded spot 180 to 320 off
      await hoverAt([cx - WIND[0] * 220, hy + 400, cz - WIND[1] * 220]);
      await frames(120);
      const woodsAround = (x: number, z: number) => {
        let woods = 0;
        for (let dz = -24; dz <= 24; dz += 8) for (let dx = -24; dx <= 24; dx += 8) if (terrain.treeAt(x + dx, z + dz)) woods++;
        return woods / 49;
      };
      if (process.env.DIAG) {
        // The land round the town, as rows of letters 40 cells apart: w woods, g grass, . other, ? unknown, T the town
        for (let dz = -600; dz <= 600; dz += 40) {
          let row = '';
          for (let dx = -600; dx <= 600; dx += 40) {
            const kind = terrain.surfaceAt(cx + dx, cz + dz)?.kind;
            row += Math.abs(dx) < 30 && Math.abs(dz) < 30 ? 'T' : kind === undefined ? '?' : terrain.treeAt(cx + dx, cz + dz) ? 'w' : kind === Kind.grass ? 'g' : '.';
          }
          log(row);
        }
      }
      let best = { woods: -1, at: [0, 0] as [number, number] };
      for (let turn = -6; turn <= 6; turn++) {
        const angle = Math.atan2(-WIND[1], -WIND[0]) + (turn / 6) * 0.6;
        for (let off = 180; off <= 320; off += 20) {
          const at: [number, number] = [Math.round(cx + Math.cos(angle) * off), Math.round(cz + Math.sin(angle) * off)];
          const woods = woodsAround(at[0], at[1]);
          if (woods > best.woods) best = { woods, at };
        }
      }
      log(`woods ${best.woods.toFixed(2)} at ${best.at.join(',')}`);
      const [sx, sz] = best.at;
      const struck: V3 = [sx, groundAt(sx, sz), sz];
      light.star(struck);
      await until(() => fire.burning, 600);
      // A star comes down at night; the fight is by day
      loam.day.hour = 11;

      // The head let run at ten times until it burns `MARK` from a house
      fire.fast = true;
      let shape = await fire.shape(points);
      while (shape.closest > MARK && shape.burning > 0 && fire.debug().seconds < 1200) {
        await frames(30);
        shape = await fire.shape(points);
      }
      fire.fast = false;
      const began = fire.debug().seconds;
      notes.mark = { seconds: Math.round(began), closest: Math.round(shape.closest), burning: shape.burning };
      log(`mark at ${Math.round(began)} s: ${Math.round(shape.closest)} from a house, ${shape.burning} cells burning`);

      // Over the town's upwind side, looking down the wind across the houses at the fire coming
      const eye: V3 = [cx + ACROSS[0] * 160 - WIND[0] * 40, hy + 170, cz + ACROSS[1] * 160 - WIND[1] * 40];
      await hoverAt(eye);
      lookAt([cx - WIND[0] * 60, hy, cz - WIND[1] * 60]);
      hold();
      loam.settle();
      await frames(30, 1 / 60);
      await toy.capture(`${run}-mark`);
      toy.film(`${run}-play`);

      let worked = 0;
      if (run === 'saved') {
        // The break: across the wind, 25 upwind of the nearest houses, as wide as the town and 40 more either side
        const along = points.map(([x, z]) => (x - cx) * WIND[0] + (z - cz) * WIND[1]);
        const side = points.map(([x, z]) => (x - cx) * ACROSS[0] + (z - cz) * ACROSS[1]);
        const back = Math.min(...along) - 25;
        const [from, to] = [Math.min(...side) - 40, Math.max(...side) + 40];
        const lineAt = (t: number): [number, number] => [cx + WIND[0] * back + ACROSS[0] * t, cz + WIND[1] * back + ACROSS[1] * t];
        // The brush first, flown along the line, the volume following the player's work
        const brushes = loam.brushes;
        for (let t = from; t <= to; t += BRUSH.step) {
          const [x, z] = lineAt(t).map(Math.floor) as [number, number];
          loam.holdAt([x, 0, z]);
          if (!loam.blocks.holds(x, z)) await until(() => loam.blocks.holds(x, z), 200, DT);
          const y = loam.blocks.ground(x, z) - 1;
          brushes.apply({ brush: 'sphere', target: { x, y, z, nx: 0, ny: 1, nz: 0 }, radius: BRUSH.radius, strength: 1, inverse: true, kind: Kind.soil });
          await frames(1, DT);
        }
        brushes.lift();
        // Then craters along its middle third, where the head comes, a throw every few seconds
        const third = (to - from) / 3;
        for (let t = from + third; t <= to - third; t += CRATER.radius * 1.6) {
          const [x, z] = lineAt(t);
          loam.blast([x, groundAt(x, z), z], CRATER.radius);
          await frames(CRATER.every / DT, DT);
        }
        loam.holdAt(undefined);
        worked = fire.debug().seconds - began;
        notes.worked = Math.round(worked);
        log(`break done ${Math.round(worked)} s after the mark, ${Math.round(to - from)} cells long, ${Math.round(-back)} upwind of the town's middle`);
      }

      // The fire left to burn out or reach the houses
      for (let left = AFTER; left > 0; left -= 10) {
        await frames(10 / DT, DT);
        shape = await fire.shape(points);
        if (shape.burning === 0) break;
      }
      const after = fire.debug();
      const burnt = fire.houses.filter((house) => house.caught).length;
      notes.end = { seconds: Math.round(after.seconds - began), burning: shape.burning, closest: Math.round(shape.closest), caught: burnt, of: fire.houses.length };
      log(`${run}: ${burnt} of ${fire.houses.length} houses caught; ${shape.burning} cells burning ${Math.round(after.seconds - began)} s after the mark`);
      await toy.cut();
      await toy.capture(`${run}-end`);
    } finally {
      await toy.finish();
    }
  }, 3_600_000);
}
