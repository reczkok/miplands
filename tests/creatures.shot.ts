import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { place, savePng, stage } from './shoot.ts';
import { SPAWN } from '../src/scene.ts';
import { GOLDEN, hover, type View } from '../src/views.ts';

const WIDTH = Number(process.env.WIDTH ?? 1280);
const HEIGHT = (WIDTH * 9) / 16;
const HOUR = Number(process.env.HOUR ?? 16);
/** The way to look from `from` to `to`, as the player's yaw. */
const yawTo = (from: readonly number[], to: readonly number[]) => Math.atan2(-(to[0]! - from[0]!), -(to[2]! - from[2]!));

/**
 * The stilts: a wide still from over the start across the lake, and a close one standing `CLOSE`
 * cells from the stilt nearest the start; their homes and states go to `shots/creatures.txt`.
 */
it('shows the stilts', async () => {
  const notes: string[] = [];
  const shot = await stage(WIDTH, HEIGHT);
  const { loam } = shot;
  const aim = (process.env.AIM ?? '4150,-2950').split(',').map(Number);
  const yaw = yawTo(SPAWN.position, [aim[0]!, 0, aim[1]!]);
  const wide: View = { name: 'stilts-wide', hour: HOUR, lift: Number(process.env.LIFT ?? 12), pitch: Number(process.env.PITCH ?? -0.06), yaw, wait: 4 };
  await place(shot, wide);
  savePng('creatures-stilts-wide', WIDTH, HEIGHT, await shot.pixels());
  const eye = loam.player.eye;
  const { stilts, runner, Wader } = loam.stilts;
  const stateOf = (i: number) => Object.entries(Wader).find(([, n]) => n === runner.state(i))?.[0];
  notes.push(`eye ${eye.map(Math.round).join(',')}`);
  for (const home of loam.stilts.homes()) notes.push(`home ${Math.round(home.x)},${Math.round(home.z)} ${home.size} at ${Math.round(Math.hypot(home.x - eye[0]!, home.z - eye[2]!))}`);
  const shown = stilts.flatMap((stilt, i) => (loam.stilts.shown(i) ? [{ stilt, i }] : []));
  for (const { stilt, i } of shown) notes.push(`stilt ${i} ${stateOf(i)} ${Math.round(stilt.x)},${Math.round(stilt.z)} bed ${stilt.bed.toFixed(1)} water ${stilt.water.toFixed(2)}`);

  // The close still: on the shore side of the nearest stilt, held where it stands
  const nearest = shown.sort((a, b) => Math.hypot(a.stilt.x - eye[0]!, a.stilt.z - eye[2]!) - Math.hypot(b.stilt.x - eye[0]!, b.stilt.z - eye[2]!))[0];
  if (nearest) {
    const { stilt } = nearest;
    const back = Number(process.env.CLOSE ?? 17);
    const along = Math.atan2(SPAWN.position[2] - stilt.z, SPAWN.position[0] - stilt.x) + Number(process.env.ROUND ?? 0.6);
    const at = [stilt.x + Math.cos(along) * back, 0, stilt.z + Math.sin(along) * back];
    loam.player.position.splice(0, 3, at[0]!, 100, at[2]!);
    const ground = Math.max(loam.terrain.landAt(at[0]!, at[2]!) ?? 40, 40);
    hover(loam.player, ground, 2.2);
    loam.player.face(yawTo(at, [stilt.x, 0, stilt.z]), -0.03);
    await shot.run(Number(process.env.HOLD ?? 240), 1 / 60);
    savePng('creatures-stilts-close', WIDTH, HEIGHT, await shot.pixels());
    notes.push(`close: stilt ${nearest.i} ${stateOf(nearest.i)} from ${back} cells`);
  }
  shot.destroy();
  writeFileSync('shots/creatures.txt', notes.join('\n') + '\n');
  void GOLDEN;
}, 1_800_000);
