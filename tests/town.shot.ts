import { gltf } from '@typegpu/kit';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { cellOf, columnKey } from '../src/houses.ts';
import { PARTS, type Characters } from '../src/people.ts';
import { QUALITY } from '../src/scene.ts';
import { sunHeightAt } from '../src/sky.ts';
import { outputPath, pixelsOf, savePng, stage } from './shoot.ts';

/**
 * Stills of the town by the first monument on dawn.node, into shots/generated/town/: from its
 * street, from a hill at dusk, from high over the land, and at the house being built. `PEOPLE=a`
 * or `b` picks its people; `VIEWS` lists the stills to take, all by default.
 */
const WIDTH = 1600;
const HEIGHT = 900;
const LOOK = (process.env.PEOPLE ?? 'a') as 'a' | 'b';
const VIEWS = process.env.VIEWS?.split(',');
const CHARACTERS = ['a', 'b', 'c', 'e', 'f', 'i', 'k', 'm', 'n', 'q'];

type V3 = [number, number, number];

/** Kenney's characters as the page loads them, read from `public/` with their textures decoded by pngjs. */
async function characters(): Promise<Characters> {
  const fetchFile = async (url: string | URL) => new Response(readFileSync(fileURLToPath(url)));
  const models = await Promise.all(
    CHARACTERS.map((name) => gltf.load(new URL(`../public/town/characters/character-${name}.glb`, import.meta.url).href, { parts: PARTS, fetch: fetchFile as typeof fetch })),
  );
  return {
    models,
    decode: async (image) => {
      const png = PNG.sync.read(Buffer.from(image.bytes));
      return { width: png.width, height: png.height, pixels: new Uint8Array(png.data) };
    },
  };
}

/** The hour after noon when the sun stands at `height`. */
function hourAt(height: number) {
  let hour = 12;
  while (hour < 23 && sunHeightAt(hour) > height) hour += 0.01;
  return Number(hour.toFixed(2));
}

it(`shoots the town with people ${LOOK}`, async () => {
  const shot = await stage(WIDTH, HEIGHT, { ...QUALITY.medium, light: true, town: true, people: LOOK, characters: LOOK === 'a' ? await characters() : undefined, aim: false, seeded: true });
  const { loam } = shot;
  const { player, blocks, terrain, day } = loam;
  const light = loam.light!;
  const town = loam.town!;
  const notes: Record<string, unknown> = {};
  const frames = (count: number, dt = 1 / 30) => shot.run(count, dt);
  const until = async (done: () => boolean, most: number) => {
    for (let n = 0; n < most && !done(); n++) await frames(1);
    return done();
  };
  const lookAt = (target: readonly number[]) => {
    const eye = player.eye;
    const [dx, dy, dz] = [target[0]! - eye[0], target[1]! - eye[1], target[2]! - eye[2]];
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
  };
  const groundAt = (x: number, z: number) => (blocks.holds(Math.floor(x), Math.floor(z)) ? blocks.ground(Math.floor(x), Math.floor(z)) : (terrain.landAt(Math.floor(x), Math.floor(z)) ?? 0));
  const hoverAt = async (eye: readonly number[]) => {
    if (!player.flying) player.toggleFlying();
    const put = () => player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
    put();
    const [x, z] = [Math.floor(eye[0]!), Math.floor(eye[2]!)];
    await until(() => blocks.ready && blocks.holds(x, z) && blocks.ground(x, z) > 0, 400);
    await frames(20);
    put();
  };
  const capture = async (name: string, target: readonly number[]) => {
    lookAt(target);
    loam.settle();
    await frames(90, 1 / 60);
    lookAt(target);
    await frames(30, 1 / 60);
    savePng(`town/${name}`, WIDTH, HEIGHT, await pixelsOf(shot.root, shot.surface.texture));
    notes[`${name}-figures`] = town.figures.map((f) => ({ at: [f.x, f.y, f.z].map((v) => Number(v.toFixed(1))), land: terrain.landAt(Math.floor(f.x), Math.floor(f.z)), held: blocks.holds(Math.floor(f.x), Math.floor(f.z)), carry: f.carry }));
    notes[name] = { eye: player.eye.map((v) => Math.round(v)), hour: Number(day.hour.toFixed(2)), target: target.map((v) => Math.round(v)) };
  };
  const wanted = (name: string) => !VIEWS || VIEWS.includes(name);

  try {
    day.hour = 10.5;
    await until(() => light.monuments.length > 0, 900);
    const monument = light.monuments[0]!;
    // Over the monument, so the finest map holds the land the town searches
    await hoverAt([monument.x + 0.5, monument.top + 30, monument.z + 0.5]);
    await until(() => town.laid !== undefined, 600);
    const laid = town.laid!;
    const [hx, hy, hz] = laid.hearth;
    notes.town = { hearth: laid.hearth, shore: laid.shore, pile: laid.pile, roof: laid.roof, monument: [monument.x, monument.top, monument.z], houses: laid.houses.map((house) => ({ ...house.plot, floor: house.floor })) };
    // Close over the hearth while the houses go in, so the volume holds them
    await hoverAt([hx, hy + 25, hz]);
    await until(() => !blocks.working, 900);
    await frames(120);
    notes.probe = [0, 1, 2, 3].map((dx) => {
      const [x, z] = [Math.floor(hx) + dx, Math.floor(hz) + 2];
      const g = blocks.ground(x, z);
      return { x, z, g, land: terrain.landAt(x, z), kinds: [g - 2, g - 1, g].map((y) => blocks.get(x, y, z)), surface: terrain.surfaceAt(x, z) };
    });
    const taken = new Set<number>();
    for (const house of laid.houses) for (const key of house.columns) taken.add(key);
    const middle: V3 = [hx, hy + 2.5, hz];

    if (wanted('street')) {
      // On foot about 20 cells out on the path to a door, looking back across the hearth
      const doors = laid.houses.filter((house) => house !== laid.building).map((house) => house.door);
      const door = doors.reduce((best, one) => (Math.abs(Math.hypot(one[0] - hx, one[2] - hz) - 20) < Math.abs(Math.hypot(best[0] - hx, best[2] - hz) - 20) ? one : best));
      let [ex, ez] = [door[0], door[2]];
      const out = Math.hypot(ex - hx, ez - hz);
      if (out < 18) [ex, ez] = [hx + ((ex - hx) / out) * 20, hz + ((ez - hz) / out) * 20];
      if (taken.has(columnKey(Math.floor(ex), Math.floor(ez)))) [ex, ez] = [door[0], door[2]];
      day.hour = 10.5;
      const feet = town.standOn(Math.floor(ex), Math.floor(ez), hy);
      await hoverAt([ex, feet + 1.6, ez]);
      player.position.splice(0, 3, ex, town.standOn(Math.floor(ex), Math.floor(ez), hy) + 0.01, ez);
      player.toggleFlying();
      await frames(20);
      // Wait for no one to stand right in front of the eye
      const eye = player.eye;
      await until(() => town.figures.every((f) => Math.hypot(f.x - eye[0], f.z - eye[2]) > 5), 900);
      await capture(`street-${LOOK}`, middle);
    }

    if (wanted('hill')) {
      // About 200 cells off and 60 up at dusk, from the side away from the monument
      const [ax, az] = [hx - monument.x, hz - monument.z];
      const length = Math.hypot(ax, az) || 1;
      const bearing = Math.atan2(az / length, ax / length) + 0.6;
      const [ex, ez] = [hx + Math.cos(bearing) * 200, hz + Math.sin(bearing) * 200];
      day.hour = hourAt(-0.035);
      await hoverAt([ex, Math.max(hy + 60, groundAt(ex, ez) + 6), ez]);
      await frames(60);
      await capture(`hill-dusk-${LOOK}`, [hx, hy + 3, hz]);
    }

    if (LOOK === 'a' && wanted('air')) {
      // A thousand cells up, a little off to the side, the town and its monument below
      day.hour = 11;
      const [ex, ez] = [(hx + monument.x) / 2 - 250, (hz + monument.z) / 2 + 250];
      await hoverAt([ex, hy + 1000, ez]);
      await frames(90);
      await capture('air-day', [(hx + monument.x) / 2, hy, (hz + monument.z) / 2]);
    }

    if (LOOK === 'a' && wanted('air')) {
      // The same from 300 cells up, nearer, where the houses still hold their shape
      day.hour = 11;
      const [mx, mz] = [(hx + monument.x) / 2, (hz + monument.z) / 2];
      await hoverAt([mx - 150, hy + 300, mz + 125]);
      await frames(90);
      await capture('air-300', [mx, hy, mz]);
    }

    if (LOOK === 'a' && wanted('building')) {
      // At the house being built, from a little off its front corner and over head height
      const site = laid.building;
      const [cx, cz] = cellOf(site.plot, Math.floor(site.plot.width / 2), Math.floor(site.plot.depth / 2));
      const [fx, fz] = cellOf(site.plot, -6, -9);
      day.hour = 9.5;
      await hoverAt([fx + 0.5, groundAt(fx, fz) + 4.5, fz + 0.5]);
      await frames(60);
      await capture('building', [cx + 0.5, site.floor + 1, cz + 0.5]);
    }
  } finally {
    writeFileSync(outputPath(`town/notes-${LOOK}.json`), JSON.stringify(notes, null, 1));
    shot.destroy();
  }
}, 3_600_000);
