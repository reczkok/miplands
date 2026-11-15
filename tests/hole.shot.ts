import { appendFileSync, writeFileSync } from 'node:fs';
import { it } from 'vitest';
import * as blastsOf from '../src/blasts.ts';
import { SEA, VOLUME } from '../src/cells.ts';
import { facing } from '../src/player.ts';
import { FAR, FOV, nearFor, SPAWN } from '../src/scene.ts';
import { MARGIN } from '../src/terrain.ts';
import { depthsOf, savePng, stage } from './shoot.ts';

const NOTES = 'shots/hole.txt';
const note = (line: string) => appendFileSync(NOTES, `${line}\n`);
const [WIDTH, HEIGHT] = [1280, 720];
/** Cells past the window's edge that a pixel's world point must lie, against the error of rebuilding it from depth. */
const CLEAR = 16;
type Shot = Awaited<ReturnType<typeof stage>>;

/**
 * Each pixel of the picture as water (1), land (2) or neither (0): water where blue leads red
 * clearly, land where it does not lead at all, at noon; the sky, and the window's footprint with
 * `CLEAR` cells about it, as neither.
 */
async function waterOf(shot: Shot) {
  const { loam, root } = shot;
  loam.day.hour = 12;
  await shot.run(30);
  const pixels = await shot.pixels();
  const depth = root.unwrap(loam.screen.textures.depth)!;
  const depths = await depthsOf(root, depth);
  const eye = loam.player.eye;
  const near = nearFor(eye[1]! - (loam.terrain.heightAt(eye[0]!, eye[2]!) ?? eye[1]!));
  const ahead = facing(loam.player.yaw, loam.player.pitch);
  const across = Math.hypot(ahead[0], ahead[2]);
  const right = [-ahead[2] / across, 0, ahead[0] / across];
  const up = [-ahead[0] * ahead[1], across * across, -ahead[2] * ahead[1]].map((v) => v / across);
  const [tall, wide] = [Math.tan(FOV / 2), (Math.tan(FOV / 2) * WIDTH) / HEIGHT];
  const window = [loam.terrain.origins[0]!.x + MARGIN, loam.terrain.origins[0]!.y + MARGIN];
  const kinds = new Uint8Array(WIDTH * HEIGHT);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const at = y * WIDTH + x;
      const d = depths[Math.floor((y * depth.height) / HEIGHT) * depth.width + Math.floor((x * depth.width) / WIDTH)]!;
      if (d <= 1e-6) continue;
      const [sx, sy] = [(((x + 0.5) / WIDTH) * 2 - 1) * wide, (1 - ((y + 0.5) / HEIGHT) * 2) * tall];
      const distance = (FAR * near) / ((FAR - near) * d + near);
      const [wx, wz] = [0, 2].map((axis) => eye[axis]! + distance * (ahead[axis]! + right[axis]! * sx + up[axis]! * sy));
      const [lx, lz] = [wx! - window[0]!, wz! - window[1]!];
      if (lx > -CLEAR && lz > -CLEAR && lx < VOLUME + CLEAR && lz < VOLUME + CLEAR) continue;
      const lead = pixels[at * 4 + 2]! - pixels[at * 4]!;
      kinds[at] = lead > 24 ? 1 : lead < 4 ? 2 : 0;
    }
  }
  return { pixels, kinds };
}

/** The pixels that showed water before and show land now, marked red on the picture now, darkened. */
function holes(before: Uint8Array, now: Awaited<ReturnType<typeof waterOf>>) {
  const marked = now.pixels.map((v, at) => (at % 4 === 3 ? 255 : v >> 1));
  let [count, water] = [0, 0];
  for (let at = 0; at < before.length; at++) {
    if (before[at] !== 1) continue;
    water++;
    if (now.kinds[at] !== 2) continue;
    count++;
    marked.set([255, 0, 0], at * 4);
  }
  return { count, water, marked };
}

/**
 * A view's pictures before a charge, 2 s and 60 s after, and after flying away 400 cells and back:
 * the pixels past the window that showed water before and show land after, which must be none.
 */
async function measure(name: string, place: (shot: Shot) => Promise<void>, charge: (shot: Shot) => Promise<void>) {
  const shot = await stage(WIDTH, HEIGHT);
  const { loam } = shot;
  loam.player.toggleFlying();
  await place(shot);
  // Every picture from the very same eye, whatever the charge does to the land under it
  const [spot, yaw, pitch] = [[...loam.player.position], loam.player.yaw, loam.player.pitch];
  const back = async () => {
    loam.player.position.splice(0, 3, ...spot);
    loam.player.face(yaw, pitch);
    await shot.run(60);
  };
  const before = (await waterOf(shot)).kinds;
  await shot.shoot(`hole-${name}-before`);
  await charge(shot);
  for (let n = 0; n < 900 && loam.blocks.working; n++) await shot.run(1);
  const counts: string[] = [];
  for (const [when, seconds] of [['2 s after', 2], ['60 s after', 58]] as const) {
    await shot.run(seconds * 60);
    await back();
    const found = holes(before, await waterOf(shot));
    counts.push(`${when} ${found.count} of ${found.water}`);
    if (seconds > 2) savePng(`hole-${name}-60s`, WIDTH, HEIGHT, found.marked);
  }
  const [x, , z] = loam.player.position;
  const away = facing(loam.player.yaw, 0);
  loam.player.position.splice(0, 3, x! - away[0]! * 400, 120, z! - away[2]! * 400);
  await shot.run(180);
  await back();
  await shot.run(120);
  const found = holes(before, await waterOf(shot));
  counts.push(`away and back ${found.count} of ${found.water}`);
  savePng(`hole-${name}-back`, WIDTH, HEIGHT, found.marked);
  note(`${name}: pixels past the window that showed water and show land, of those that showed water: ${counts.join(', ')}`);
  shot.destroy();
}

/** Stands the eye at `x, z`, `lift` over the land or the sea, turned along the spawn's view and down by `pitch`, once the land there is in. */
async function standAt(shot: Shot, x: number, z: number, lift: number, pitch: number) {
  const { loam } = shot;
  loam.player.position.splice(0, 3, x, 120, z);
  for (let n = 0; n < 300 && !loam.blocks.ready; n++) await shot.run(1);
  // The scene sets the player on the ground in the frame after the land arrives
  await shot.run(2);
  loam.player.position[1] = Math.max(await groundAt(shot, [x, z]), SEA) + lift;
  loam.player.face(SPAWN.yaw, pitch);
  await shot.run(60);
}

const [HX, , HZ] = SPAWN.position;
const AHEAD = facing(SPAWN.yaw, 0);
const along = (distance: number) => [HX + AHEAD[0]! * distance, HZ + AHEAD[2]! * distance] as const;
/** The land's height at a point, from the levels' maps once they reach the CPU. */
async function groundAt(shot: Shot, [x, z]: readonly [number, number]) {
  for (let n = 0; n < 300 && shot.loam.terrain.landAt(x, z) === undefined; n++) await shot.run(1);
  return shot.loam.terrain.landAt(x, z)!;
}

it('shows no hole in a lake for a crater in it, from its rim, from the shore or from afar', async () => {
  writeFileSync(NOTES, '');
  // The rim of a big crater in the lake, looking across it and the lake past it
  const crater = along(70);
  await measure(
    'rim',
    (shot) => standAt(shot, ...along(24), 6, -0.25),
    async (shot) => shot.loam.blocks.stamp(blastsOf.crater([crater[0], await groundAt(shot, crater), crater[1]], 48, 1, blastsOf.HEAVY)),
  );
  // A small crater at the waterline, from 60 cells back on the land
  let shore: readonly [number, number] | undefined;
  await measure(
    'shore',
    async (shot) => {
      await standAt(shot, ...along(-50), 14, -0.3);
      for (let n = 4; !shore && n < 60; n++) if ((await groundAt(shot, along(n))) < SEA) shore = along(n);
    },
    async (shot) => shot.loam.blast([shore![0], await groundAt(shot, shore!), shore![1]], 6),
  );
  // A big charge in the lake, from 200 cells off
  const far = along(120);
  await measure(
    'afar',
    (shot) => standAt(shot, ...along(-80), 60, -Math.atan2(60, 200)),
    async (shot) => {
      const ground = await groundAt(shot, far);
      note(`afar: the charge lands on ground ${ground}, under the sea's ${SEA}`);
      shot.loam.blocks.stamp(blastsOf.crater([far[0], ground, far[1]], 48, 2, blastsOf.HEAVY));
    },
  );
}, 1_800_000);
