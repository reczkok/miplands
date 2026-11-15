import { appendFileSync, writeFileSync } from 'node:fs';
import { it } from 'vitest';
import * as blastsOf from '../src/blasts.ts';
import { facing } from '../src/player.ts';
import { SPAWN } from '../src/scene.ts';
import { farFaults, wordsOf } from './far.ts';
import { stage } from './shoot.ts';

const NOTES = 'shots/rim.txt';
const note = (line: string) => appendFileSync(NOTES, `${line}\n`);

/** A big charge in a lake, seen from its rim across the lake and from high over it. */
it('draws the lake about a crater in it from afar as the window holds it', async () => {
  writeFileSync(NOTES, '');
  const shot = await stage(1280, 720);
  const { loam } = shot;
  loam.day.hour = 16;
  loam.player.toggleFlying();
  const [hx, , hz] = SPAWN.position;
  const ahead = facing(SPAWN.yaw, 0);
  const crater = [hx + ahead[0]! * 70, hz + ahead[2]! * 70];
  const rim = [crater[0]! - ahead[0]! * 46, crater[1]! - ahead[2]! * 46];
  loam.player.position.splice(0, 3, rim[0]!, 120, rim[1]!);
  for (let n = 0; n < 200 && !(loam.blocks.ready && loam.blocks.ground(Math.floor(rim[0]!), Math.floor(rim[1]!)) > 0); n++) await shot.run(1);
  loam.player.position[1] = 50;
  await shot.run(60);
  note(`before: ${(await farFaults(shot)).text}`);
  const was = await wordsOf(shot);
  const y = loam.blocks.ground(Math.floor(crater[0]!), Math.floor(crater[1]!));
  loam.blocks.stamp(blastsOf.crater([crater[0]!, y, crater[1]!], 48, 1, blastsOf.HEAVY));
  for (let n = 0; n < 900 && loam.blocks.working; n++) await shot.run(1);
  // As one stands at the rim, looking across the crater and the lake past it, as it fills
  const stand = () => {
    loam.player.position.splice(0, 3, rim[0]!, Math.max(loam.blocks.ground(Math.floor(rim[0]!), Math.floor(rim[1]!)), 40) + 6, rim[1]!);
    loam.player.face(SPAWN.yaw, -0.25);
  };
  let after = 0;
  for (const seconds of [2, 10, 30, 60]) {
    stand();
    await shot.run((seconds - after) * 60);
    after = seconds;
    note(`at the rim, ${seconds} s after: ${(await farFaults(shot, was)).text}; tiles with their own water ${loam.fluid.pooled.claimed}`);
    if (seconds >= 30) await shot.shoot(`rim-across-${seconds}`);
  }
  loam.player.position.splice(0, 3, rim[0]! - ahead[0]! * 120, 260, rim[1]! - ahead[2]! * 120);
  loam.player.face(SPAWN.yaw, -0.85);
  await shot.run(120);
  note(`high over it: ${(await farFaults(shot)).text}`);
  await shot.shoot('rim-high');
  shot.destroy();
}, 900_000);
