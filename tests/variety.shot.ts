import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { Kind } from '../src/cells.ts';
import { QUALITY } from '../src/scene.ts';
import { GALLERY_VIEWS } from './fixtures/gallery.ts';
import { outputPath, place, savePng, pixelsOf, stage } from './shoot.ts';

/**
 * The share of each top kind in the volume's middle, 96 cells a side, round each of the views
 * `ONLY` names, or under-canopy and forest-edge: how `?variety=` lays the ground where it is shot.
 * Writes `variety/<VARIETY>/kinds.txt`.
 */
const NAMES = Object.fromEntries(Object.entries(Kind).map(([name, kind]) => [kind, name]));

it('counts the ground kinds round the views', async () => {
  const lines: string[] = [];
  for (const name of (process.env.ONLY ?? 'under-canopy,forest-edge').split(',')) {
    const view = GALLERY_VIEWS.find((view) => view.name === name)!;
    const shot = await stage(640, 360, { ...QUALITY.high, aim: false });
    try {
      await place(shot, view);
      const { blocks } = shot.loam;
      const [x0, z0] = (view.at ?? [0, 0]).map((v) => Math.floor(v) - 48);
      const counts = new Map<number, number>();
      for (let z = z0; z < z0 + 96; z++) {
        for (let x = x0; x < x0 + 96; x++) {
          const top = blocks.ground(x, z);
          const kind = blocks.get(x, top - 1, z);
          counts.set(kind, (counts.get(kind) ?? 0) + 1);
        }
      }
      const shares = [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([kind, n]) => `${NAMES[kind] ?? kind} ${((n / 96 / 96) * 100).toFixed(1)}%`);
      lines.push(`${name}: ${shares.join(', ')}`);
    } finally {
      shot.destroy();
    }
  }
  writeFileSync(outputPath(`variety/${process.env.VARIETY ?? 'base'}/kinds.txt`), lines.join('\n') + '\n');
}, 600_000);

/**
 * A low flight across the woods' 200 to 900 cell bands, the hillside's heading, at High: every
 * `EVERY`th frame of `FLIGHT_SECONDS` seconds into `variety/<VARIETY>/flight/`, 1920 by 1080, to watch the
 * far maps take over from the near land and the ring trees from the crowns, in motion.
 */
it('flies low across the far bands', async () => {
  const [width, height] = [1920, 1080];
  const { from, heading, speed, lift, pitch } = { from: [3700, -2900], heading: 1.2, speed: 60, lift: 34, pitch: -0.16 };
  const [seconds, every] = [Number(process.env.FLIGHT_SECONDS ?? 6), Number(process.env.EVERY ?? 2)];
  const shot = await stage(width, height, { ...QUALITY.high });
  try {
    const { loam } = shot;
    const { player } = loam;
    const [dx, dz] = [-Math.sin(heading), -Math.cos(heading)];
    const along = (t: number) => [from[0]! + dx * speed * t, from[1]! + dz * speed * t] as const;
    const ground = (x: number, z: number) => loam.terrain.heightAt(x, z) ?? 0;
    let eased = Number.NaN;
    const move = (t: number) => {
      const [x, z] = along(t);
      let top = 0;
      for (let k = -4; k <= 4; k++) top = Math.max(top, ground(...along(t + k / 8)) * (1 - Math.abs(k) / 16));
      const wanted = Math.max(top, ground(x, z)) + lift;
      eased = Number.isNaN(eased) ? wanted : eased + (wanted - eased) * (wanted > eased ? 0.25 : 0.05);
      player.position.splice(0, 3, x, Math.max(eased, ground(x, z) + 3) - player.eyeHeight, z);
      player.velocity.splice(0, 3, dx * speed, 0, dz * speed);
      player.face(heading, pitch);
    };
    await place(shot, { name: 'flight', hour: 16.5, at: along(-1), lift, yaw: heading, pitch });
    for (let n = -60; n < 0; n++) {
      move(n / 60);
      await shot.run(1);
    }
    const dir = `variety/${process.env.VARIETY ?? 'base'}/flight`;
    for (let n = 0; n < seconds * 60; n++) {
      move(n / 60);
      await shot.run(1);
      if (n % every === 0) savePng(`${dir}/${String(n / every).padStart(4, '0')}`, width, height, await pixelsOf(shot.root, shot.surface.texture));
    }
  } finally {
    shot.destroy();
  }
}, 1_800_000);
