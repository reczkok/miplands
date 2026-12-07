import { it } from 'vitest';
import { SEA } from '../../src/world/cells.ts';
import { CUBE } from '../../src/render/clouds.ts';
import { facing } from '../../src/sim/player.ts';
import { SPAWN } from '../../src/app/scene.ts';
import { HOURS, towards } from '../../src/render/sky.ts';
import type { View } from '../../src/app/views.ts';
import { full, heaps } from '../heaps.ts';
import { place, savePng, stage } from '../shoot.ts';

/**
 * The low cloud field at golden hour and at noon at 2560×1440: from the start on the ground, from
 * the vista over it, from high over it with the land's shadows, and flying 2,400 cells out the way
 * the start looks, and from round 1's approved level and ground places. Saves each picture halved into shots/generated/clouds-field/`<view>-<hour>.png`.
 * `VIEWS` picks some, `TAG` names a trial and `FOLDER` the folder. `TIME=1` times the frame with and without the field at
 * the vista, or the views `VIEW` lists, instead, the hour running `PACE` times its speed if given.
 */
const [, NOON, GOLDEN] = HOURS;
const [WIDTH, HEIGHT] = [2560, 1440];
const TAG = process.env.TAG ? `-${process.env.TAG}` : '';
const DIR = process.env.FOLDER ?? 'clouds-field';
const [ex, , ez] = SPAWN.position;
const [ax, , az] = facing(SPAWN.yaw, 0);
const sun = towards(GOLDEN);
/** Across the low sun and a little away from it, as round 1's approved level and ground looks were. */
const ACROSS = Math.atan2(-sun.x, -sun.z) + 1.8;
const [bx, , bz] = facing(ACROSS, 0);

/** A place that looks at the field's biggest heap within some 1,200 cells of a spot, `back` cells short of it along `yaw`. */
interface Aimed {
  name: string;
  near: readonly [number, number];
  back: number;
  yaw: number;
  pitch: number;
  lift?: number;
  height?: number;
}

const PLACES: (Omit<View, 'hour'> | Aimed)[] = [
  { name: 'spawn', at: [ex, ez], yaw: SPAWN.yaw, pitch: SPAWN.pitch },
  { name: 'vista', at: [ex, ez], height: 760, yaw: SPAWN.yaw, pitch: 0.05 },
  { name: 'above', at: [ex - ax * 600, ez - az * 600], height: 1700, yaw: SPAWN.yaw, pitch: -0.75 },
  { name: 'flight', at: [ex + ax * 2400, ez + az * 2400], height: 720, yaw: SPAWN.yaw, pitch: 0.03 },
  { name: 'horizon', at: [ex, ez], lift: 2, yaw: SPAWN.yaw, pitch: 0.06 },
  { name: 'cruise', at: [ex, ez], height: 1000, yaw: SPAWN.yaw, pitch: -0.04 },
  { name: 'level', near: [ex + bx * 750, ez + bz * 750], back: 750, height: 700, yaw: ACROSS, pitch: 0.03 },
  { name: 'ground', near: [ex + bx * 750, ez + bz * 750], back: 260, lift: 2, yaw: ACROSS, pitch: 0.95 },
];

function halved(pixels: Uint8Array) {
  const [w, h] = [WIDTH / 2, HEIGHT / 2];
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < 4; c++) {
        const at = (dy: number, dx: number) => pixels[((y * 2 + dy) * WIDTH + x * 2 + dx) * 4 + c]!;
        out[(y * w + x) * 4 + c] = (at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1)) / 4;
      }
    }
  }
  return out;
}

it('shoots the cloud field', async () => {
  const only = process.env.VIEWS?.split(',');
  if (process.env.TIME) {
    for (const name of (process.env.VIEW ?? 'vista').split(',')) {
      const look = PLACES.find((place) => place.name === name && !('near' in place)) as Omit<View, 'hour'>;
      for (const clouds of [false, true, false, true]) {
        const shot = await stage(WIDTH, HEIGHT, { aim: false, clouds });
        try {
          shot.scene.freezeHour();
          await place(shot, { ...look, hour: GOLDEN });
          // PACE lets the hour run that many times faster, so the land's shadow bakes on as the sun moves
          if (process.env.PACE) {
            shot.scene.freezeHour();
            shot.scene.pace = Number(process.env.PACE);
          }
          await shot.busy(60);
          const ms = await shot.busy(240);
          process.stderr.write(
            `\n${name}: frame ${clouds ? 'with' : 'without'} clouds: ${ms.toFixed(3)} ms${clouds ? `, ${shot.scene.banks!.count} cubes, ${shot.scene.banks!.farCount.join('/')} far columns` : ''}\n`,
          );
        } finally {
          shot.destroy();
        }
      }
    }
    return;
  }
  for (const chosen of PLACES.filter(({ name }) => !only || only.includes(name))) {
    const shot = await stage(WIDTH, HEIGHT, { aim: false, clouds: true });
    try {
      shot.scene.freezeHour();
      let look: Omit<View, 'hour'>;
      if ('near' in chosen) {
        await place(shot, { name: chosen.name, hour: GOLDEN });
        const { banks, blocks, fluid } = shot.scene;
        const [wx, wz] = banks!.drift;
        const masks = await banks!.columns.read();
        const [fx, , fz] = facing(chosen.yaw, 0);
        const { near: _, back, ...rest } = chosen;
        // The thickest heap with clear air between it and the eye, `back` cells short of it
        const clear = ({ x, z }: { x: number; z: number }) => {
          for (let t = back / 2; t <= back + 128; t += CUBE) {
            for (let s = -96; s <= 96; s += CUBE) if (full(masks, x - fx * t - fz * s, z - fz * t + fx * s)) return false;
          }
          return true;
        };
        const ranked = heaps(masks, [chosen.near[0] - wx, chosen.near[1] - wz]);
        const found = ranked.slice(0, 200).find(clear) ?? ranked[0]!;
        const [sx, sz] = [found.x + wx - fx * back, found.z + wz - fz * back];
        look = { ...rest, at: [sx, sz] };
        // On the ground, step aside to open, dry land once it has loaded
        if (chosen.lift !== undefined) {
          const groundAt = (x: number, z: number) => blocks.ground(Math.floor(x), Math.floor(z));
          const open = (x: number, z: number) => {
            const height = groundAt(x, z);
            if (height < SEA || fluid.waterAt(Math.floor(x), Math.floor(z))) return false;
            for (let dz = -8; dz <= 8; dz += 4)
              for (let dx = -8; dx <= 8; dx += 4) if (Math.abs(groundAt(x + dx, z + dz) - height) > 2) return false;
            return true;
          };
          await place(shot, { ...look, hour: GOLDEN });
          const side =
            Array.from({ length: 25 }, (_, n) => (n % 2 ? 1 : -1) * Math.ceil(n / 2) * 12).find((step) =>
              open(sx - fz * step, sz + fx * step),
            ) ?? 0;
          look = { ...look, at: [sx - fz * side, sz + fx * side] };
        }
        process.stderr.write(
          `\n${chosen.name}: a heap ${Math.hypot(found.x - chosen.near[0], found.z - chosen.near[1]).toFixed(0)} cells from the old one, scored ${found.score}${clear(found) ? '' : ', no clear air'}\n`,
        );
      } else look = chosen;
      for (const [hour, label] of [
        [GOLDEN, 'golden'],
        [NOON, 'noon'],
      ] as const) {
        await place(shot, { ...look, hour });
        savePng(`${DIR}/${look.name}-${label}${TAG}`, WIDTH / 2, HEIGHT / 2, halved(await shot.pixels()));
        process.stderr.write(`\n${look.name}-${label}: ${shot.scene.banks!.count} cubes face the air\n`);
      }
    } finally {
      shot.destroy();
    }
  }
}, 1_800_000);
