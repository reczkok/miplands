import { mkdirSync } from 'node:fs';
import { it } from 'vitest';
import { SEA } from '../src/cells.ts';
import { BENCH, BENCH_SPAWN } from '../src/recipes.ts';
import { stage } from './shoot.ts';

// The recipe bench's three trees, each from 5, 20, 60 and 200 cells at noon and at dusk, and the
// three together from eye height. Saved under shots/bench/. ONLY names trees to shoot, such as
// ONLY=oak, and DISTANCES the distances, such as DISTANCES=5,20.
const [W, H] = [1280, 720];
const HEIGHTS = { oak: 16, giant: 42, palm: 13 } as const;

it('shoots the recipe bench', async () => {
  mkdirSync('shots/bench', { recursive: true });
  const shot = await stage(W, H, { bench: process.env.NOBENCH ? null : 'trees', aim: false });
  const { loam } = shot;
  const { player, blocks } = loam;
  player.toggleFlying();
  const height = player.eye[1] - player.position[1]!;
  /** Stands the eye `lift` over the ground at x, z, looking at a point, and lets the picture settle. */
  const look = async (x: number, z: number, lift: number, at: readonly [number, number, number], name: string) => {
    player.position.splice(0, 3, x, 120, z);
    for (let n = 0; n < 600 && !(blocks.ready && blocks.holds(Math.floor(x), Math.floor(z)) && blocks.ground(Math.floor(x), Math.floor(z)) > 0); n++) await shot.run(1);
    await shot.run(30);
    // Over the sea the eye stands on the water
    const ground = Math.max(blocks.ground(Math.floor(x), Math.floor(z)) + 1, SEA + 1);
    const eye = ground + lift + height;
    const yaw = Math.atan2(x - at[0], z - at[2]);
    const pitch = Math.atan2(at[1] - eye, Math.hypot(x - at[0], z - at[2]));
    for (let n = 0; n < 150; n++) {
      player.position.splice(0, 3, x, ground + lift, z);
      player.face(yaw, pitch);
      await shot.run(1, n < 60 ? 1 / 60 : 0);
    }
    await shot.shoot(`bench/${process.env.NOBENCH ? 'off-' : ''}${name}`);
  };
  const only = process.env.ONLY?.split(',');
  const distances = (process.env.DISTANCES ?? '5,20,60,200').split(',').map(Number);
  // The first tree of each species
  for (const tree of BENCH.filter((tree, n) => BENCH.findIndex((other) => other.species === tree.species) === n)) {
    if (only && !only.includes(tree.species)) continue;
    const [tx, tz] = tree.at;
    // The foot's ground, from the land the volume holds there
    player.position.splice(0, 3, tx, 120, tz);
    for (let n = 0; n < 600 && !(blocks.ready && blocks.holds(tx, tz) && blocks.ground(tx, tz) > 0); n++) await shot.run(1);
    const foot = loam.terrain.heightAt(tx + 0.5, tz + 0.5) ?? blocks.ground(tx + 6, tz + 6);
    const tall = HEIGHTS[tree.species];
    for (const hour of process.env.NOON ? [12] : [12, 18.4]) {
      loam.day.hour = hour;
      for (const distance of distances) {
        // The palm up close from the south-east, inland, its sea behind it; from afar from over the
        // sea, the shore behind it, clear of the other palms along it
        const angle = tree.species === 'palm' && distance >= 60 ? 2.35 : { oak: 1.5, giant: -0.8, palm: 0.3 }[tree.species];
        const [x, z] = [tx + Math.sin(angle) * distance, tz + Math.cos(angle) * distance];
        const lift = process.env.LIFT ? Number(process.env.LIFT) : distance >= 200 ? 30 : distance >= 60 ? 8 : 0;
        const target = [tx, foot + (distance <= 5 ? tall * 0.7 : tall * 0.5), tz] as const;
        await look(x, z, lift, target, `${tree.species}-${distance}-${hour === 12 ? 'noon' : 'dusk'}`);
      }
    }
  }
  if (!only || only.includes('all')) {
    loam.day.hour = 16;
    const [x, , z] = BENCH_SPAWN.position;
    await look(x, z, 0, [3710, 64, -2782], 'all-eye');
  }
  shot.destroy();
});
