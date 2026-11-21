import { mkdirSync } from 'node:fs';
import { it } from 'vitest';
import { BENCH } from '../src/recipes.ts';
import { stage } from './shoot.ts';

// The bench's trees from under their crowns at eye height, a few cells from the trunk, looking up
// into the wood and sideways at the trunk's foot, at noon and at dusk. Saved under shots/bench/ as
// under-{species}-{up|side}-{noon|dusk}. ONLY names trees to shoot, such as ONLY=giant.
const [W, H] = [1280, 720];
const VIEWS = {
  oak: { up: { from: [3, 2], at: [0, 11, 0] }, side: { from: [4, 3], at: [-2, 1.5, -2] } },
  giant: { up: { from: [5, 3], at: [1, 30, 1] }, side: { from: [-8, -7], at: [1, 2, 1] } },
  palm: { up: { from: [2, 3], at: [-2, 12, 0] }, side: { from: [3, 4], at: [-1, 2, -1] } },
} as const;

it('shoots the bench from under its crowns', async () => {
  mkdirSync('shots/bench', { recursive: true });
  const shot = await stage(W, H, { treeBench: true, aim: false });
  const { loam } = shot;
  const { player, blocks } = loam;
  player.toggleFlying();
  const height = player.eye[1] - player.position[1]!;
  const only = process.env.ONLY?.split(',');
  // The first, grown tree of each species
  const firsts = new Set<string>();
  for (const tree of BENCH) {
    if ((only && !only.includes(tree.species)) || firsts.has(tree.species)) continue;
    firsts.add(tree.species);
    const [tx, tz] = tree.at;
    player.position.splice(0, 3, tx, 120, tz);
    for (let n = 0; n < 600 && !(blocks.ready && blocks.holds(tx, tz) && blocks.ground(tx, tz) > 0); n++) await shot.run(1);
    await shot.run(30);
    const foot = loam.terrain.heightAt(tx + 0.5, tz + 0.5) ?? blocks.ground(tx + 6, tz + 6);
    for (const hour of process.env.NOON ? [12] : [12, 18.4]) {
      loam.day.hour = hour;
      for (const [name, view] of Object.entries(VIEWS[tree.species])) {
        const [x, z] = [tx + 0.5 + view.from[0], tz + 0.5 + view.from[1]];
        const ground = blocks.ground(Math.floor(x), Math.floor(z)) + 1;
        const eye = ground + height;
        const at = [tx + 0.5 + view.at[0], foot + view.at[1], tz + 0.5 + view.at[2]];
        const yaw = Math.atan2(x - at[0]!, z - at[2]!);
        const pitch = Math.atan2(at[1]! - eye, Math.hypot(x - at[0]!, z - at[2]!));
        for (let n = 0; n < 150; n++) {
          player.position.splice(0, 3, x, ground, z);
          player.face(yaw, pitch);
          await shot.run(1, n < 60 ? 1 / 60 : 0);
        }
        await shot.shoot(`bench/under-${tree.species}-${name}-${hour === 12 ? 'noon' : 'dusk'}`);
      }
    }
  }
  shot.destroy();
});
