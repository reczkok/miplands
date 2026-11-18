import { appendFileSync, writeFileSync } from 'node:fs';
import { it } from 'vitest';
import * as blastsOf from '../src/blasts.ts';
import { facing } from '../src/player.ts';
import { SPAWN } from '../src/scene.ts';
import { farFaults } from './far.ts';
import { stage } from './shoot.ts';

const NOTES = 'shots/shore.txt';
const note = (line: string) => appendFileSync(NOTES, `${line}\n`);
const key = (x: number, z: number) => x * 100_003 + z;

/**
 * Charges at a lake's shore, then a walk along it, a flight away and back: at each stop, the
 * columns of the window that held water on the same walk before the charges and hold none now,
 * more than two tiles from every charge.
 */
it('keeps the lake about a crater at its shore', async () => {
  writeFileSync(NOTES, '');
  const shot = await stage(1280, 720);
  const { loam } = shot;
  loam.day.hour = 18.5;
  loam.player.toggleFlying();
  const [hx, , hz] = SPAWN.position;
  const ahead = facing(SPAWN.yaw, 0);
  const side = [-ahead[2]!, ahead[0]!];
  const read = async () => {
    const water = new Map<number, number>();
    for (const cell of (await loam.fluid.cells.read()).columns) water.set(key(cell.owner.x, cell.owner.y), cell.water);
    return water;
  };
  const go = async (x: number, z: number) => {
    loam.player.position.splice(0, 3, x, 120, z);
    for (let n = 0; n < 200 && !(loam.blocks.ready && loam.blocks.ground(Math.floor(x), Math.floor(z)) > 0); n++) await shot.run(1);
    loam.player.position[1] = Math.max(loam.blocks.ground(Math.floor(x), Math.floor(z)), 40) + 30;
    await shot.run(90);
  };

  await go(hx, hz);
  let shore: number[] = [hx, hz];
  {
    const water = await read();
    for (let n = 0; n < 60; n++) {
      const [x, z] = [hx + ahead[0]! * n, hz + ahead[2]! * n];
      if ((water.get(key(Math.floor(x), Math.floor(z))) ?? 0) > 0.3) {
        shore = [x, z];
        break;
      }
    }
  }
  const at = (along: number, out: number) => [shore[0]! + side[0]! * along + ahead[0]! * out, shore[1]! + side[1]! * along + ahead[2]! * out] as const;
  const stops: [string, readonly [number, number]][] = [
    ['shore', at(0, -30)],
    ['along +100', at(100, -30)],
    ['along +200', at(200, -30)],
    ['shore', at(0, -30)],
    ['along -150', at(-150, -30)],
    ['out over the lake', at(0, 120)],
    ['away 320', at(0, -320)],
    ['shore', at(0, -30)],
    ['along +60', at(60, -30)],
    ['shore', at(0, -30)],
  ];
  const walk = async (baseline: Map<number, number>[] | undefined, edits: { at: readonly number[]; radius: number }[]) => {
    const seen: Map<number, number>[] = [];
    for (const [n, [name, [x, z]]] of stops.entries()) {
      await go(x, z);
      const water = await read();
      seen.push(water);
      if (!baseline) continue;
      let [lost, wet] = [0, 0];
      for (const [place, was] of baseline[n]!) {
        if (was < 0.05) continue;
        const [cx, cz] = [Math.round(place / 100_003), place - Math.round(place / 100_003) * 100_003];
        if (edits.some((edit) => Math.hypot(cx + 0.5 - edit.at[0]!, cz + 0.5 - edit.at[2]!) < edit.radius + 32)) continue;
        const now = water.get(place);
        if (now === undefined) continue;
        wet++;
        if (now < 0.01) lost++;
      }
      note(`  ${name}: ${lost} of ${wet} wet columns dry; tiles with their own water ${loam.fluid.pooled.claimed}; far ${(await farFaults(shot)).text}`);
    }
    return seen;
  };

  const baseline = await walk(undefined, []);
  const edits: { at: readonly number[]; radius: number }[] = [];
  const charge = async (along: number, out: number, radius: number) => {
    const [x, z] = at(along, out);
    await go(...at(along, -30));
    const y = Math.max(loam.blocks.ground(Math.floor(x), Math.floor(z)), 38);
    if (radius > 20) loam.blocks.stamp(blastsOf.crater([x, y, z], radius, edits.length + 1, blastsOf.HEAVY));
    else loam.blast([x, y, z], radius);
    edits.push({ at: [x, y, z], radius });
    for (let n = 0; n < 600 && loam.blocks.working; n++) await shot.run(1);
    await shot.run(120);
  };
  note('small charges on the land side, at the waterline and just in the water:');
  await charge(0, -5, 6);
  await charge(20, 0, 6);
  await charge(40, 4, 6);
  await walk(baseline, edits);
  note('and a big charge at the waterline:');
  await charge(-60, 0, 48);
  await walk(baseline, edits);

  const [x, z] = at(0, -60);
  loam.player.position.splice(0, 3, x, Math.max(loam.blocks.ground(Math.floor(x), Math.floor(z)), 40) + 40, z);
  loam.player.face(SPAWN.yaw, -0.55);
  await shot.run(60);
  await shot.shoot('shore-after');
  shot.destroy();
}, 900_000);
