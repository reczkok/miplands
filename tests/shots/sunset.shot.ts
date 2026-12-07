import { mkdirSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { SPAWN } from '../../src/app/scene.ts';
import { DAY, towards } from '../../src/render/sky.ts';
import { place, stage } from '../shoot.ts';

/**
 * The day running through sunset at its own pace, the eye held still: every `EVERY` frames the
 * picture's mean colour and its mean change from the last sample, into
 * `shots/sunset/<LABEL>/<view>.csv`, with the pictures either side of the `KEEP` largest changes.
 * FROM and TO are the hours, VIEWS `sun` (towards the setting sun), `away`, `across` (the sun
 * behind one shoulder) and `down`, AT the place, `x,z`, default the start, and LIFT the eye's height
 * over the ground. SNAPS lists hours whose pictures are kept too, as `<view>-at-<hour>.png`, and
 * CLOUDS=0 leaves the low banks out.
 */
const LABEL = process.env.LABEL ?? 'base';
const [WIDTH, HEIGHT] = [960, 540];
const FROM = Number(process.env.FROM ?? 17.5);
const TO = Number(process.env.TO ?? 20.5);
const EVERY = Number(process.env.EVERY ?? 6);
const KEEP = Number(process.env.KEEP ?? 6);
const AT = (process.env.AT?.split(',').map(Number) ?? [SPAWN.position[0], SPAWN.position[2]]) as [number, number];
const LIFT = process.env.LIFT === undefined ? undefined : Number(process.env.LIFT);
const CLOUDS = process.env.CLOUDS !== '0';
const SNAPS = (process.env.SNAPS ?? '').split(',').filter(Boolean).map(Number);
const DIR = new URL(`../../shots/sunset/${LABEL}/`, import.meta.url);

const setting = towards(19);
const SUN = Math.atan2(-setting.x, -setting.z);
const VIEWS = {
  sun: { yaw: SUN, pitch: -0.12, lift: 30 },
  away: { yaw: SUN + Math.PI, pitch: -0.15, lift: 30 },
  across: { yaw: SUN + 2.2, pitch: -0.2, lift: 30 },
  down: { yaw: SUN + Math.PI / 2, pitch: -0.7, lift: 60 },
} as const;
const PICKED = (process.env.VIEWS ?? 'sun,away').split(',') as (keyof typeof VIEWS)[];

const save = (name: string, pixels: Uint8Array) => {
  const png = new PNG({ width: WIDTH, height: HEIGHT });
  png.data.set(pixels);
  writeFileSync(new URL(name, DIR), PNG.sync.write(png));
};

it('runs the day through sunset', async () => {
  mkdirSync(DIR, { recursive: true });
  for (const name of PICKED) {
    const view = VIEWS[name];
    const shot = await stage(WIDTH, HEIGHT, { seeded: true, clouds: CLOUDS });
    const { scene } = shot;
    await place(shot, { name, hour: FROM, at: AT, ...view, ...(LIFT === undefined ? {} : { lift: LIFT }) });
    const eye = [...scene.player.position];
    const hold = () => {
      scene.player.velocity.fill(0);
      scene.player.position.splice(0, 3, ...eye);
      scene.player.face(view.yaw, view.pitch);
    };
    scene.day.hour = FROM;
    const lines = ['hour,lightY,night,r,g,b,change'];
    const changes: { change: number; hour: number; before: Uint8Array; after: Uint8Array }[] = [];
    let last: Uint8Array | undefined;
    while (scene.day.hour < TO && scene.day.hour >= FROM - 0.01) {
      for (let n = 0; n < EVERY; n++) {
        hold();
        await shot.run(1, 1 / 60);
      }
      const pixels = new Uint8Array(await shot.pixels());
      const sum = [0, 0, 0];
      let change = 0;
      for (let p = 0; p < pixels.length; p += 4) {
        for (let c = 0; c < 3; c++) {
          sum[c]! += pixels[p + c]!;
          if (last) change += Math.abs(pixels[p + c]! - last[p + c]!);
        }
      }
      const count = WIDTH * HEIGHT;
      const mean = change / (count * 3);
      const hour = scene.day.hour;
      for (const snap of SNAPS)
        if (hour >= snap && hour - snap < (EVERY * 24) / DAY / 60) save(`${name}-at-${snap.toFixed(2)}.png`, pixels);
      lines.push(
        [
          hour.toFixed(4),
          scene.day.towards.y.toFixed(4),
          scene.day.night.toFixed(3),
          ...sum.map((s) => (s / count).toFixed(2)),
          mean.toFixed(3),
        ].join(','),
      );
      if (last) {
        changes.push({ change: mean, hour, before: last, after: pixels });
        changes.sort((a, b) => b.change - a.change);
        changes.length = Math.min(changes.length, KEEP);
      }
      last = pixels;
    }
    writeFileSync(new URL(`${name}.csv`, DIR), `${lines.join('\n')}\n`);
    for (const { hour, before, after } of changes) {
      save(`${name}-${hour.toFixed(3)}-a.png`, before);
      save(`${name}-${hour.toFixed(3)}-b.png`, after);
    }
    shot.destroy();
  }
}, 1_200_000);
