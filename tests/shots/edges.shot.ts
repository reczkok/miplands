import { appendFileSync, mkdirSync } from 'node:fs';
import { it } from 'vitest';
import * as blastsOf from '../../src/effects/blasts.ts';
import { SIDE } from '../../src/world/bricks.ts';
import { SEA } from '../../src/world/cells.ts';
import { facing } from '../../src/sim/player.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { MARGIN, SPAN, WATERS } from '../../src/terrain/terrain.ts';
import { outputPath, place, savePng, stage } from '../shoot.ts';

/**
 * A hole blasted into a lake near its shore, the lake's surface read across it as the water runs
 * into the hole and after: of each 16-column tile along the way, whether the window, an awake
 * tile, a touched tile asleep or one no one touched holds it, and the frames over the lake. LAKES
 * picks `big`, `medium`, `small` and `sea`, by the spawn, CHARGE `blast` or `big`, SECONDS the times to read, LABEL the run's directory under
 * `shots/generated/edges/`.
 */
type Shot = Awaited<ReturnType<typeof stage>>;
type Scene = Shot['scene'];

const [WIDTH, HEIGHT] = [Number(process.env.WIDTH ?? 1920), Number(process.env.HEIGHT ?? 1080)];
const LABEL = process.env.LABEL ?? 'base';
const CHARGE = process.env.CHARGE ?? 'blast';
const LAKES = (process.env.LAKES ?? 'big,medium,small').split(',');
const SECONDS = (process.env.SECONDS ?? '5,15,40,90').split(',').map(Number);
const DIR = `edges/${LABEL}`;
const NOTES = outputPath(`${DIR}/notes.txt`);
const note = (line: string) => appendFileSync(NOTES, `${line}\n`);

/** The water bench's tarns: where, the surface, and how far across. */
const LAKE = {
  big: { at: [-2616, -4986], surface: 52.85, across: 168 },
  medium: { at: [-3534, -5002], surface: 48.85, across: 44 },
  small: { at: [-3546, -5506], surface: 42.85, across: 36 },
  sea: { at: [0, 0], surface: SEA, across: 200 },
} as const;

function stand(scene: Scene, eye: readonly number[], target: readonly number[]) {
  const { player } = scene;
  const [dx, dy, dz] = [eye[0]! - target[0]!, eye[1]! - target[1]!, eye[2]! - target[2]!];
  player.velocity.fill(0);
  player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
  player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]!), eye[2]!);
}

/** The level 0 map's water at a column: `~` and the surface for a lake's, `s` for the sea's, `.` dry, `?` past the map. */
function waterOf(scene: Scene, maps: ArrayLike<number>, x: number, z: number) {
  const origin = scene.terrain.origins[0]!;
  const [cx, cz] = [Math.floor(x - origin.x), Math.floor(z - origin.y)];
  if (cx < 0 || cz < 0 || cx >= SPAN || cz >= SPAN) return '?';
  const water = maps[WATERS + cz * SPAN + cx]!;
  if ((water & 3) === 0) return '.';
  return `${(water & 3) === 1 ? 's' : ''}${((water >>> 10) / 1024).toFixed(2)}`;
}

/** Who holds the tile of a column: `W` the window, `A` awake, `S` touched asleep, `U` no one. */
function holderOf(scene: Scene, awake: Set<string>, x: number, z: number) {
  const origin = scene.terrain.origins[0]!;
  const [wx, wz] = [origin.x + MARGIN, origin.y + MARGIN];
  const [bx, bz] = [Math.floor(x / SIDE), Math.floor(z / SIDE)];
  if (bx * SIDE >= wx && bz * SIDE >= wz && (bx + 1) * SIDE <= wx + 128 && (bz + 1) * SIDE <= wz + 128) return 'W';
  if (awake.has(`${bx},${bz}`)) return 'A';
  return scene.terrain.touched(bx, bz) || scene.terrain.poolOf(bx, bz) >= 0 ? 'S' : 'U';
}

async function one(name: keyof typeof LAKE) {
  const lake = LAKE[name];
  const shot = await stage(WIDTH, HEIGHT, { seeded: true });
  const { scene } = shot;
  const ground = (x: number, z: number) => scene.blocks.ground(Math.floor(x), Math.floor(z));
  // The shore along `out`, the hole 8 in from it: a lake's along +x, the sea's back towards the spawn
  let [centre, out] = [[lake.at[0], lake.at[1]] as number[], [1, 0] as number[]];
  if (name === 'sea') {
    const ahead = facing(SPAWN.yaw, 0);
    out = [-ahead[0]!, -ahead[2]!].map((v) => v / Math.hypot(ahead[0]!, ahead[2]!));
    await place(shot, { name: 'water', hour: 12, at: [SPAWN.position[0]!, SPAWN.position[2]!], height: 120, yaw: 0, pitch: -0.3 });
    for (let n = 4; n < 200; n++) {
      const [x, z] = [SPAWN.position[0]! - out[0]! * n, SPAWN.position[2]! - out[1]! * n];
      if (ground(x, z) > 0 && ground(x, z) < SEA) {
        centre = [x - out[0]! * 100, z - out[1]! * 100];
        break;
      }
    }
  }
  await place(shot, { name: 'water', hour: 12, at: [centre[0]!, centre[1]!], height: lake.surface + 30, yaw: 0, pitch: -0.3 });
  if (!scene.frozen.hour) scene.freezeHour();
  let bank = lake.across / 2;
  for (let r = 0; r < lake.across; r += 0.5) {
    if (ground(centre[0]! + out[0]! * r, centre[1]! + out[1]! * r) >= lake.surface) {
      bank = r;
      break;
    }
  }
  const hole = [centre[0]! + out[0]! * (bank - 8), centre[1]! + out[1]! * (bank - 8)];
  const eye = [hole[0]! + out[0]! * 24, lake.surface + 12, hole[1]! + out[1]! * 24 + 6];
  const look = [hole[0]! - out[0]! * 60, lake.surface, hole[1]! - out[1]! * 60];
  for (let n = 0; n < 240; n++) {
    stand(scene, eye, look);
    await shot.run(1);
  }
  const way = Array.from({ length: Math.ceil((lake.across + 40) / 2) }, (_, k) => [
    hole[0]! + out[0]! * (12 - k * 2),
    hole[1]! + out[1]! * (12 - k * 2),
  ]);
  const read = async (when: string) => {
    const maps = await scene.terrain.maps.read();
    const awake = new Set(scene.fluid.awakeSlots().map(([x, z]) => `${x},${z}`));
    note(`${name} ${when} surface from 12 past the hole across, every 2: ${way.map(([x, z]) => waterOf(scene, maps, x!, z!)).join(' ')}`);
    note(
      `${name} ${when} tiles along the way: ${way.map(([x, z]) => holderOf(scene, awake, x!, z!)).join('')}; ${JSON.stringify(scene.fluid.pooled)}`,
    );
  };
  await read('before');
  const at = [Math.floor(hole[0]!) + 0.5, ground(hole[0]!, hole[1]!), Math.floor(hole[1]!) + 0.5];
  note(
    `${name}: lake at ${centre.join(',')} surface ${lake.surface}, bank ${bank} along ${out.map((v) => v.toFixed(2)).join(',')}, hole at ${at.join(',')}, ${CHARGE}`,
  );
  if (CHARGE === 'big') scene.blocks.stamp(blastsOf.crater(at, 48, 1, blastsOf.HEAVY));
  else scene.blast(at, 8);
  // How far under and over the body's level the crater's water stands at worst, every half
  // second: the body's level read at the far end of the way, the crater's over the columns under
  // that level joined to the hole, so a puddle walled off on the shore is no part of it
  const radius = CHARGE === 'big' ? 48 : 8;
  const deficit = async () => {
    const maps = await scene.terrain.maps.read();
    const levels = way.map(([x, z]) => waterOf(scene, maps, x!, z!)).filter((w) => w !== '.' && w !== '?');
    const body = Number(levels.at(-1)?.replace('s', '') ?? lake.surface);
    let [worst, over, where] = [0, 0, ''];
    const seen = new Set<string>();
    const open = [[Math.floor(at[0]!), Math.floor(at[2]!)]];
    while (open.length > 0) {
      const [x, z] = open.pop()!;
      if (seen.has(`${x},${z}`) || (x! - at[0]!) ** 2 + (z! - at[2]!) ** 2 > (radius + 4) ** 2) continue;
      seen.add(`${x},${z}`);
      const land = ground(x!, z!);
      const water = waterOf(scene, maps, x!, z!);
      if (land <= 0 || land >= body - 0.5 || water === '?') continue;
      const surface = water === '.' ? land : Number(water.replace('s', ''));
      if (body - surface > worst) [worst, where] = [body - surface, `${x},${z} ground ${land} water ${water}`];
      over = Math.max(over, surface - body);
      open.push([x! + 1, z!], [x! - 1, z!], [x!, z! + 1], [x!, z! - 1]);
    }
    return { body, worst, over, where };
  };
  const fills: string[] = [];
  let filled = -1;
  let frames = 0;
  for (const seconds of SECONDS) {
    for (; frames < seconds * 60; frames++) {
      stand(scene, eye, look);
      await shot.run(1);
      if ((frames + 1) % 30 === 0) {
        const { body, worst, over, where } = await deficit();
        fills.push(`${((frames + 1) / 60).toFixed(1)}:${worst.toFixed(2)}${over > 0.05 ? `+${over.toFixed(2)}` : ''}`);
        if (worst <= 1 && filled < 0) filled = (frames + 1) / 60;
        if (worst > 1) filled = -1;
        if ((frames + 1) % 300 === 0) note(`${name} body ${body.toFixed(2)}, worst at ${where}`);
      }
    }
    await read(`${seconds} s`);
    savePng(`${DIR}/${name}-${CHARGE}-${seconds}s`, WIDTH, HEIGHT, await shot.pixels());
    // From over the eye, the same columns about it, so a tile's straight edge would show as one
    if (process.env.OVERHEAD) {
      stand(scene, [eye[0]!, lake.surface + 90, eye[2]!], [hole[0]! - out[0]! * 30, lake.surface, hole[1]! - out[1]! * 30]);
      await shot.run(1);
      savePng(`${DIR}/${name}-${CHARGE}-${seconds}s-over`, WIDTH, HEIGHT, await shot.pixels());
      stand(scene, eye, look);
    }
  }
  if (process.env.AROUND) {
    const [ax, az] = process.env.AROUND.split(',').map(Number);
    const maps = await scene.terrain.maps.read();
    for (let dz = -5; dz <= 5; dz++)
      note(
        `  ${Array.from({ length: 11 }, (_, k) => `${ground(ax! + k - 5, az! + dz)}/${waterOf(scene, maps, ax! + k - 5, az! + dz)}`.padEnd(11)).join(' ')}`,
      );
  }
  note(`${name} ${CHARGE} crater under the body's level at worst, and over it, by second: ${fills.join(' ')}`);
  note(`${name} ${CHARGE} filled to within a cell at ${filled < 0 ? 'never' : `${filled} s`}`);
  // A few cells to the side, to see whether a border keeps to the world or follows the eye
  for (let n = 0; n < 60; n++) {
    stand(scene, [eye[0]!, eye[1]!, eye[2]! + n * 0.5], look);
    await shot.run(1);
  }
  savePng(`${DIR}/${name}-${CHARGE}-moved`, WIDTH, HEIGHT, await shot.pixels());
  shot.destroy();
}

it('shows how a lake stands as a hole blasted near its shore drains it', async () => {
  mkdirSync(outputPath(DIR), { recursive: true });
  note(`# ${LABEL} ${new Date().toISOString()}`);
  for (const name of LAKES) await one(name as keyof typeof LAKE);
}, 3_600_000);
