import { mkdirSync } from 'node:fs';
import { it } from 'vitest';
import { SEA } from '../src/cells.ts';
import { stage } from './shoot.ts';

// The bench's stands: each at eye height from outside it, the oaks and palms from the sea, at noon
// and at dusk; each stand from 200 cells and from 60 on the same sightline, high enough to clear
// the groves; the whole bench from 60 and 200 cells; and the jungle across the volume's hand-over to the first
// ring and across ring 2 to 3. Saved under shots/bench/stand-*. ONLY names views to shoot, such as
// ONLY=oaks,jungle, and NOON shoots noon alone. TREES=recipes grows the world's oaks too, and
// NOBENCH leaves the bench out; either saves its stills under shots/bench/world-*. A view `on` another stands `distance` cells from
// the point both look at, on the other's line of sight, so the pair shows one approach.
const [W, H] = [1280, 720];
/** Where each view stands, how high over the ground, and the point it looks at: x and z, and its height over the ground there. */
type View = { from: readonly [number, number]; lift: number; at: readonly [number, number, number]; dusk?: boolean } | { on: string; distance: number };
const VIEWS: Record<string, View> = {
  oaks: { from: [3706, -2856], lift: 0, at: [3673, 6, -2828], dusk: true },
  jungle: { from: [3738, -2733], lift: 0, at: [3713, 16, -2765], dusk: true },
  palms: { from: [3712, -2858], lift: 0, at: [3722, 9, -2812], dusk: true },
  'bench-60': { from: [3747, -2847], lift: 8, at: [3705, 10, -2805] },
  'bench-200': { from: [3856, -2644], lift: 30, at: [3715, 10, -2785] },
  'oaks-200': { from: [3814, -2969], lift: 45, at: [3673, 6, -2828] },
  'oaks-60': { on: 'oaks-200', distance: 60 },
  // The world's oak wood from its beach across the fringe's band, at eye height
  'oaks-30': { from: [3696, -2847], lift: 0, at: [3673, 6, -2828] },
  'oaks-40': { from: [3704, -2854], lift: 0, at: [3673, 6, -2828] },
  'oaks-48': { from: [3710, -2859], lift: 0, at: [3673, 6, -2828] },
  'jungle-200': { from: [3854, -2624], lift: 45, at: [3713, 16, -2765] },
  'jungle-60': { on: 'jungle-200', distance: 60 },
  'palms-200': { from: [3863, -2953], lift: 45, at: [3722, 9, -2812] },
  'palms-60': { on: 'palms-200', distance: 60 },
  'handover-36': { from: [3739, -2738], lift: 4, at: [3713, 14, -2764] },
  'handover-46': { from: [3746, -2731], lift: 4, at: [3713, 14, -2764] },
  'handover-56': { from: [3753, -2724], lift: 4, at: [3713, 14, -2764] },
  'ring-430': { from: [4017, -2460], lift: 40, at: [3713, 14, -2764] },
  'ring-490': { from: [4059, -2418], lift: 40, at: [3713, 14, -2764] },
  // The world's stands with TREES=recipes: a grown giant across a lake, a warm shore of palms and
  // a wood's edge where oaks stand among firs
  lakes: { from: [2900, 3228], lift: 0, at: [2935, 14, 3188] },
  'lakes-200': { from: [2803, 3339], lift: 45, at: [2935, 14, 3188] },
  'lakes-60': { on: 'lakes-200', distance: 60 },
  'lakes-handover-36': { on: 'lakes-200', distance: 36 },
  'lakes-handover-46': { on: 'lakes-200', distance: 46 },
  'lakes-handover-56': { on: 'lakes-200', distance: 56 },
  'lakes-ring-430': { on: 'lakes-200', distance: 430 },
  'lakes-ring-490': { on: 'lakes-200', distance: 490 },
  // On a giant's lane through the canopy round it, 20 cells out: its foot, trunk and first fork
  'lakes-opening': { from: [2714.7, 3089.5], lift: 0, at: [2731.5, 11, 3101.5] },
  // The same lane from above, across it, from 200 and 60 cells
  'lakes-lane-200': { from: [2749, 2907], lift: 90, at: [2731, 0, 3101] },
  'lakes-lane-60': { on: 'lakes-lane-200', distance: 60 },
  // A lakeside oak's low side mass, from the ground, as its forks pass the twigs' fade
  'float-10': { from: [3577, -2668], lift: 0, at: [3567, 7, -2668] },
  'float-20': { from: [3587, -2668], lift: 0, at: [3567, 7, -2668] },
  'float-30': { from: [3597, -2668], lift: 0, at: [3567, 7, -2668] },
  'float-40': { from: [3607, -2668], lift: 0, at: [3567, 7, -2668] },
  'float-60': { from: [3627, -2668], lift: 0, at: [3567, 7, -2668] },
  shore: { from: [3470, 2600], lift: 0, at: [3420, 8, 2580] },
  'shore-200': { from: [3606, 2654], lift: 45, at: [3420, 8, 2580] },
  'shore-60': { on: 'shore-200', distance: 60 },
  // A palm at the lagoon spit's tip, leaning out over the water
  'lone-palm': { from: [3524, 2619], lift: 2, at: [3543, 8, 2626] },
  edge: { from: [3585, -2670], lift: 0, at: [3526, 8, -2674] },
  'edge-200': { from: [3725, -2661], lift: 45, at: [3526, 8, -2674] },
  'edge-60': { on: 'edge-200', distance: 60 },
  // The birches up the slope behind the edge, two with lobes off their crowns
  birches: { from: [3630, -2638], lift: 14, at: [3575, 9, -2640] },
};

it('shoots the bench stands', async () => {
  mkdirSync('shots/bench', { recursive: true });
  const shot = await stage(W, H, { bench: process.env.NOBENCH ? null : 'trees', trees: process.env.TREES ?? null, aim: false, without: process.env.WITHOUT?.split(',') } as Parameters<typeof stage>[2]);
  const prefix = process.env.TREES || process.env.NOBENCH ? 'world-' : 'stand-';
  const { loam } = shot;
  const { player, blocks } = loam;
  player.toggleFlying();
  const height = player.eye[1] - player.position[1]!;
  const only = process.env.ONLY?.split(',');
  /** The ground's top at x, z once the volume holds it, or the far land's height there. */
  const groundAt = async (x: number, z: number) => {
    const [cx, cz] = [Math.floor(x), Math.floor(z)];
    for (let n = 0; n < 600 && !(blocks.ready && blocks.holds(cx, cz) && blocks.ground(cx, cz) > 0); n++) await shot.run(1);
    return blocks.holds(cx, cz) ? blocks.ground(cx, cz) + 1 : (loam.terrain.heightAt(x, z) ?? 60);
  };
  /** Where a view's eye stands and the point it looks at, in the world. */
  const placeOf = async (view: View): Promise<{ eye: [number, number, number]; target: [number, number, number] }> => {
    if ('on' in view) {
      const line = await placeOf(VIEWS[view.on]!);
      const k = view.distance / Math.hypot(line.eye[0] - line.target[0], line.eye[2] - line.target[2]);
      const eye = line.target.map((t, n) => t + (line.eye[n]! - t) * k) as [number, number, number];
      player.position.splice(0, 3, eye[0], 120, eye[2]);
      await shot.run(30);
      // Never under the ground or the sea
      eye[1] = Math.max(eye[1], Math.max(await groundAt(eye[0], eye[2]), SEA + 1) + height);
      return { eye, target: line.target };
    }
    // The target's ground, read with the eye standing over it
    player.position.splice(0, 3, view.at[0], 120, view.at[2]);
    const target: [number, number, number] = [view.at[0], (await groundAt(view.at[0], view.at[2])) + view.at[1], view.at[2]];
    const [x, z] = view.from;
    player.position.splice(0, 3, x, 120, z);
    await shot.run(30);
    // Over the sea the eye stands on the water
    const ground = Math.max(await groundAt(x, z), SEA + 1);
    return { eye: [x, ground + view.lift + height, z], target };
  };
  for (const [name, view] of Object.entries(VIEWS)) {
    if (only && !only.includes(name)) continue;
    const { eye, target } = await placeOf(view);
    const [x, z] = [eye[0], eye[2]];
    const yaw = Math.atan2(x - target[0], z - target[2]);
    const pitch = Math.atan2(target[1] - eye[1], Math.hypot(x - target[0], z - target[2]));
    const dusk = 'dusk' in view && view.dusk;
    for (const hour of dusk && !process.env.NOON ? [12, 18.4] : [12]) {
      loam.day.hour = hour;
      for (let n = 0; n < 150; n++) {
        player.position.splice(0, 3, x, eye[1] - height, z);
        player.face(yaw, pitch);
        await shot.run(1, n < 60 ? 1 / 60 : 0);
      }
      await shot.shoot(`bench/${prefix}${name}${dusk ? (hour === 12 ? '-noon' : '-dusk') : ''}`);
    }
  }
  shot.destroy();
});
