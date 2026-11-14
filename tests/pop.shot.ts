import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { changeOf, marked, savePng, stage } from './shoot.ts';

const [WIDTH, HEIGHT] = [1280, 720];
/** Frames before each picture: the six shadow layers a move outdates draw again one a frame. */
const SETTLE = 8;

/**
 * The pop measure: from one still eye, the share of pixels that change when a level moves under
 * it. The eye steps past the level's threshold and back; the level keeps its new place, so any
 * change is pop. A fast glide and a full turn come back to the same view too. Each runs at noon
 * and at a low sun, near the ground and high over it. `DIFF=1` saves where, and `TINT=1` tints
 * each level in those pictures.
 */
/** Where pop is measured: the hour, and how high over the ground the eye hangs. */
const VIEWS = [
  { name: 'noon', hour: 12, lift: 14 },
  { name: 'low sun', hour: 18.4, lift: 14 },
  { name: 'noon high', hour: 12, lift: 450 },
  { name: 'low sun high', hour: 18.4, lift: 450 },
];

it('measures pop as levels move', async () => {
  const notes: string[] = [];
  const shot = await stage(WIDTH, HEIGHT, { smooth: false });
  const { loam } = shot;
  const { player } = loam;
  player.toggleFlying();
  // Beside a cliff some fifty cells off, at the volume's edge, where the skirts meet the sides
  const home = [4672.5, 75, -2895.5] as const;
  const ground = (x: number) => loam.terrain.surfaceAt(x, home[2])?.height ?? 0;
  const tag = (name: string) => name.replace(/ /g, '-');

  /** Takes the picture, runs `trip`, puts the eye back and compares: what differs is pop. */
  async function back(name: string, trip: () => Promise<void>) {
    const start = [...player.position];
    const [yaw, pitch] = [player.yaw, player.pitch];
    await shot.run(SETTLE, 0);
    const before = await shot.pixels();
    await trip();
    player.position.splice(0, 3, ...start);
    player.face(yaw, pitch);
    await shot.run(SETTLE, 0);
    const after = await shot.pixels();
    const marks = new Uint8Array(after.length);
    const changed = changeOf(before, after, marks).share;
    if (process.env.DIFF) savePng(`pop-${tag(name)}`, WIDTH, HEIGHT, marked(after, marks));
    return changed;
  }
  const share = (value: number) => `${(value * 100).toFixed(3)}%`;

  for (const { name, hour, lift } of VIEWS) {
    loam.day.hour = hour;
    player.position.splice(0, 3, ...home);
    player.face(1.6, lift > 100 ? -0.3 : -0.12);
    for (let n = 0; n < 150 && !(loam.blocks.ready && loam.blocks.ground(4672, -2896) > 0); n++) await shot.run(1);
    // Over the ground, which the ranges raised past the eye's old height
    player.position[1] = loam.blocks.ground(4672, -2896) + lift;
    // The sky's light bakes around the eye on a clock, and the exposure adapts; let both settle
    await shot.run(30, 1 / 30);
    loam.day.hour = hour;
    loam.settle();
    if (process.env.TINT) loam.toggleLevels();
    await shot.run(4, 0);
    const levels: string[] = [];
    for (let level = 0; level < 5; level++) {
      // Nearly half a step from the level's centre; a further third of a step moves it, and back
      // where it was the eye is still near enough to its new centre to keep it there
      const step = 16 * 2 ** level;
      const still = Math.round(home[0] / step) * step + 0.45 * step;
      // Over the higher ground of the two places, which the eye keeps between them
      player.position[1] = Math.max(ground(still), ground(still + 0.35 * step)) + lift;
      player.position[0] = still;
      levels.push(
        share(
          await back(`${name}-${level}`, async () => {
            player.position[0] = still + 0.35 * step;
            await shot.run(3, 0);
          }),
        ),
      );
    }
    // A glide of 480 cells at 120 cells a second and back, over the land
    const glide = await back(`${name}-glide`, async () => {
      const [x, y] = [player.position[0], player.position[1]];
      for (let n = 1; n <= 480; n++) {
        const along = (120 * (n <= 240 ? n : 480 - n)) / 60;
        player.position[0] = x + along;
        player.position[1] = Math.max(y, ground(x + along) + lift);
        await shot.run(1, 0);
      }
    });
    // A full turn in two seconds
    const turn = await back(`${name}-turn`, async () => {
      const [yaw, pitch] = [player.yaw, player.pitch];
      for (let n = 1; n <= 120; n++) {
        player.face(yaw + (n / 120) * Math.PI * 2, pitch);
        await shot.run(1, 0);
      }
    });
    // The seam: how the picture differs where the levels meet, between the finer and the coarser
    // level filling every band alone
    loam.showBands('finer');
    await shot.run(2, 0);
    const finer = await shot.pixels();
    loam.showBands('coarser');
    await shot.run(2, 0);
    const coarser = await shot.pixels();
    loam.showBands();
    const marks = new Uint8Array(finer.length);
    const seam = changeOf(finer, coarser, marks).share;
    // How far the two differ where they do, and how far the finer is brighter on average there:
    // a bias shows as a ring, a difference without one as texture
    let sum = 0;
    let bias = 0;
    for (let at = 0; at < finer.length; at += 4) {
      if (!marks[at]) continue;
      sum += [0, 1, 2].reduce((total, c) => total + Math.abs(finer[at + c]! - coarser[at + c]!), 0) / 3;
      bias += [0, 1, 2].reduce((total, c) => total + finer[at + c]! - coarser[at + c]!, 0) / 3;
    }
    const differing = Math.max(1, seam * (finer.length / 4));
    if (process.env.DIFF) {
      savePng(`seam-${tag(name)}`, WIDTH, HEIGHT, marked(coarser, marks));
      savePng(`finer-${tag(name)}`, WIDTH, HEIGHT, finer);
      savePng(`coarser-${tag(name)}`, WIDTH, HEIGHT, coarser);
    }
    notes.push(
      `${name}: levels 0-4 ${levels.join(' ')}, glide ${share(glide)}, turn ${share(turn)}; seam ${share(seam)} by ${(sum / differing).toFixed(1)}, bias ${(bias / differing).toFixed(1)}`,
    );
  }
  shot.destroy();
  writeFileSync('shots/pop.txt', `${notes.join('\n')}\n`);
});
