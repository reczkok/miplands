import { it } from 'vitest';
import * as blastsOf from '../../src/effects/blasts.ts';
import { SEA } from '../../src/world/cells.ts';
import { facing } from '../../src/sim/player.ts';
import { QUALITY, SPAWN } from '../../src/app/scene.ts';
import { VIEWS, type View } from '../../src/app/views.ts';
import { place, savePng, stage } from '../shoot.ts';

/**
 * The far looks' stills: each situation below at 2560×1440 at `QUALITY` (high by default), saved
 * whole as `far-woods/picks/<situation>/<VARIANT>.png`. Run it once per far look, `FAR` the look
 * and `VARIANT` its file's name, with `SEEDED=1` so a blast's crater and its water fall alike in
 * every look. `ONLY` picks situations by their ids.
 */
const [WIDTH, HEIGHT] = [2560, 1440];
const VARIANT = process.env.VARIANT ?? 'base';
const ONLY = process.env.ONLY?.split(',');

const [HX, , HZ] = SPAWN.position;
const AHEAD = facing(SPAWN.yaw, 0);
const along = (distance: number) => [HX + AHEAD[0]! * distance, HZ + AHEAD[2]! * distance] as const;
const named = (name: string) => VIEWS.find((view) => view.name === name)!;

type Shot = Awaited<ReturnType<typeof stage>>;
/** Where the land along the start's view first dips under the sea: the shore the crater and the coast stand at. */
async function shoreOf(shot: Shot) {
  const ground = async ([x, z]: readonly [number, number]) => {
    for (let n = 0; n < 300 && shot.scene.terrain.landAt(x, z) === undefined; n++) await shot.run(1);
    return shot.scene.terrain.landAt(x, z)!;
  };
  for (let n = 4; n < 120; n++) if ((await ground(along(n))) < SEA) return { at: along(n), distance: n, ground };
  throw new Error('No shore ahead of the start');
}

const BANK = 500;
type Situation = { id: string; view: (shot: Shot) => Promise<View> | View };
const SITUATIONS: Situation[] = [
  { id: '01-ridges', view: () => named('ridges') },
  { id: '02-horizon', view: () => named('horizon') },
  { id: '03-vista', view: () => named('vista') },
  { id: '04-hillside', view: () => ({ name: 'hillside', hour: 16, at: [3700, -2900], yaw: 1.2, pitch: -0.38, lift: 70 }) },
  { id: '05-lake', view: () => ({ name: 'lake', hour: 11, at: [3600, -3300], yaw: -Math.PI / 2, pitch: -0.5, lift: 220 }) },
  { id: '06-dusk-lakes', view: () => named('dusk-lakes') },
  // The moonlit view lowered from the moon onto the land under it
  { id: '07-moonlit', view: () => ({ ...named('moonlit'), name: 'moonlit-land', pitch: -0.15 }) },
  { id: '08-range', view: () => named('range') },
  // Towards the ridges' peaks from 700 cells nearer them, level with their snow
  { id: '09-peaks', view: () => ({ name: 'peaks', hour: 15, at: [2995, -6778], yaw: -0.6, pitch: -0.02, lift: 260 }) },
  // Over the red rock country's canyon, towards its mesas
  { id: '10-canyon', view: () => ({ ...named('canyon'), name: 'canyon-high', lift: 180, pitch: -0.12, before: undefined }) },
  // From over the sea 220 cells off the start's shore, back towards the land and the far ranges
  {
    id: '11-coast',
    async view(shot) {
      const shore = await shoreOf(shot);
      return { name: 'coast', hour: 12, at: along(shore.distance + 220), yaw: SPAWN.yaw + Math.PI, pitch: -0.04, height: SEA + 40 };
    },
  },
  // A heavy charge's crater on the start's shore, the water running into it, from `BANK` cells
  // out over the water and a quarter of that up, back towards the land
  {
    id: '12-blasted-bank',
    async view(shot) {
      const shore = await shoreOf(shot);
      const bed = await shore.ground(shore.at);
      return {
        name: 'blasted-bank',
        hour: 12,
        at: along(shore.distance + BANK),
        yaw: SPAWN.yaw + Math.PI,
        pitch: -Math.atan2(BANK / 4, BANK),
        height: SEA + BANK / 4,
        wait: 8,
        before(scene) {
          scene.blocks.stamp(blastsOf.crater([shore.at[0], bed, shore.at[1]], 48, 1, blastsOf.HEAVY));
        },
      };
    },
  },
];

it('shoots the far looks’ stills', async () => {
  const quality = QUALITY[(process.env.QUALITY ?? 'high') as keyof typeof QUALITY];
  for (const situation of SITUATIONS) {
    if (ONLY && !ONLY.includes(situation.id)) continue;
    const shot = await stage(WIDTH, HEIGHT, { ...quality, aim: false });
    try {
      const view = await situation.view(shot);
      await place(shot, view);
      savePng(`far-woods/picks/${situation.id}/${VARIANT}`, WIDTH, HEIGHT, await shot.pixels());
    } finally {
      shot.destroy();
    }
  }
}, 3_600_000);
