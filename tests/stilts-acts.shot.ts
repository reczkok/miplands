import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { Kind } from '../src/cells.ts';
import { place, stage } from './shoot.ts';
import { hover } from '../src/views.ts';

/** The stilts' acts, logged: one startled and fleeing, one stranded by raised ground, all folding at night. */
it('acts as a stilt', async () => {
  const notes: string[] = [];
  const shot = await stage(640, 360);
  const { loam } = shot;
  await place(shot, { name: 'acts', hour: 14, lift: 2 });
  const { stilts, runner, Wader } = loam.stilts;
  const stateOf = (i: number) => Object.entries(Wader).find(([, n]) => n === runner.state(i))?.[0];
  const eye = loam.player.eye;
  const near = stilts.map((s, i) => [Math.hypot(s.x - eye[0]!, s.z - eye[2]!), i] as const).filter(([, i]) => loam.stilts.shown(i)).sort((a, b) => a[0] - b[0]);
  const [, a] = near[0]!;
  const b = near.find(([, i]) => Math.hypot(stilts[i]!.x - stilts[a]!.x, stilts[i]!.z - stilts[a]!.z) > 0.1 && i !== a)?.[1] ?? a;
  const log = (label: string, i: number) =>
    notes.push(`${label}: ${i} ${stateOf(i)} at ${stilts[i]!.x.toFixed(1)},${stilts[i]!.z.toFixed(1)} from eye ${Math.hypot(stilts[i]!.x - eye[0]!, stilts[i]!.z - eye[2]!).toFixed(1)} water ${(stilts[i]!.water - stilts[i]!.bed).toFixed(2)}`);

  // Walk up to within 10 cells of one
  const s = stilts[a]!;
  const from = Math.atan2(eye[2]! - s.z, eye[0]! - s.x);
  loam.player.position.splice(0, 3, s.x + Math.cos(from) * 10, 100, s.z + Math.sin(from) * 10);
  hover(loam.player, Math.max(40, loam.terrain.landAt(loam.player.position[0], loam.player.position[2]) ?? 40), 2);
  for (let t = 0; t < 8; t += 0.5) {
    await shot.run(30, 1 / 60);
    log(`startled ${t.toFixed(1)} s`, a);
  }

  // Raise the bed under another into dry ground
  const o = stilts[b]!;
  loam.player.position.splice(0, 3, o.x + 60, 100, o.z);
  hover(loam.player, Math.max(40, loam.terrain.landAt(o.x + 60, o.z) ?? 40), 30);
  log('before raise', b);
  const [cx, cz] = [Math.floor(o.x), Math.floor(o.z)];
  for (let dx = -3; dx <= 3; dx++) for (let dz = -3; dz <= 3; dz++) for (let y = 34; y <= 40; y++) loam.put(cx + dx, y, cz + dz, Kind.sand);
  for (let t = 0; t < 14; t += 1) {
    await shot.run(60, 1 / 60);
    log(`raised ${t} s`, b);
  }

  loam.day.hour = 23;
  await shot.run(240, 1 / 60);
  notes.push('night: ' + stilts.flatMap((_, i) => (loam.stilts.shown(i) ? [`${stateOf(i)} ${stilts[i]!.fold.toFixed(2)}`] : [])).slice(0, 8).join(' | '));
  loam.day.hour = 9;
  await shot.run(300, 1 / 60);
  notes.push('morning: ' + stilts.flatMap((_, i) => (loam.stilts.shown(i) ? [`${stateOf(i)} ${stilts[i]!.fold.toFixed(2)}`] : [])).slice(0, 8).join(' | '));
  shot.destroy();
  writeFileSync('shots/stilts-acts.txt', notes.join('\n') + '\n');
}, 1_800_000);
