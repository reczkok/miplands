import { writeFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { Kind, SEA } from '../src/cells.ts';
import { facing } from '../src/player.ts';
import type { Loam } from '../src/scene.ts';
import { HOURS } from '../src/sky.ts';
import { badPixels, marked, pixelsOf, savePng, stage } from './shoot.ts';
import { hover, knollsAhead } from '../src/views.ts';

/** A fullscreen browser on a 16-inch MacBook Pro at two device pixels to a CSS pixel. */
const [WIDTH, HEIGHT] = [3456, 2234];
const [, NOON, GOLDEN] = HOURS;
/** A pixel is a speckle when it stands this much brighter, of 255, than the brightest of its eight neighbours. */
const ISOLATED = 40;

/** Counts the pixels far brighter than all eight of their neighbours, marking each in red in `marks`. */
function speckles(pixels: Uint8Array, marks: Uint8Array) {
  const bright = (at: number) => (pixels[at]! + pixels[at + 1]! + pixels[at + 2]!) / 3;
  let count = 0;
  for (let y = 1; y < HEIGHT - 1; y++) {
    for (let x = 1; x < WIDTH - 1; x++) {
      const at = (y * WIDTH + x) * 4;
      let around = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) if (dx || dy) around = Math.max(around, bright(at + (dy * WIDTH + dx) * 4));
      }
      if (bright(at) - around > ISOLATED) {
        count++;
        marks[at] = 255;
      }
    }
  }
  return count;
}

/** A wall of stone `ahead` cells along the view, as wide as the picture and higher than the eye. */
function wallAhead(loam: Loam, x: number, y: number, z: number, ahead: number) {
  const [dx, , dz] = facing(loam.player.yaw, 0);
  for (let side = -6; side <= 6; side++) {
    const [wx, wz] = [Math.floor(x + 0.5 + dx * ahead - dz * side), Math.floor(z + 0.5 + dz * ahead + dx * side)];
    for (let up = 0; up < 5; up++) loam.put(wx, y + up, wz, Kind.stone);
  }
}

/**
 * A pit dug from the ground to under the sea, its near edge `ahead` cells along the view, as the
 * player digs one by a shore.
 */
function pitAhead(loam: Loam, x: number, y: number, z: number, ahead: number) {
  const [dx, , dz] = facing(loam.player.yaw, 0);
  for (let along = ahead; along < ahead + 5; along++) {
    for (let side = -2; side <= 2; side++) {
      const [px, pz] = [Math.floor(x + 0.5 + dx * along - dz * side), Math.floor(z + 0.5 + dz * along + dx * side)];
      for (let up = SEA - 4; up <= y + 3; up++) loam.put(px, up, pz, Kind.air);
    }
  }
}

/** How many pixels of the depth drawn hold the far plane: the sky, wherever nothing was drawn. */
async function skyPixels(shot: Awaited<ReturnType<typeof stage>>) {
  const { screen } = shot.loam;
  const depths = new Float32Array((await pixelsOf(shot.root, shot.root.unwrap(screen.textures.depth))).buffer);
  const { width, height } = screen.regions.depth;
  let sky = 0;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if (depths[y * screen.width + x]! >= 1) sky++;
  return sky;
}

/**
 * The speckle check: close to the land, the grass, a wall, a pit and a Cinderknoll, still and on
 * the move, at a fullscreen high-density display's size, counts on each frame the pixels far
 * brighter than all their neighbours, and in the picture TAA reads, those not finite or burning
 * past a thousand. `DIFF=1` saves the worst frame with speckles in red and hot pixels in green.
 */
it('finds no speckles up close', async () => {
  type Before = (loam: Loam, x: number, y: number, z: number) => void;
  /** Each view holds still, or walks with the keys held and turns by `turn` pointer pixels a frame. */
  const views: { name: string; hour: number; pitch: number; before?: Before; keys?: string[]; turn?: [number, number] }[] = [
    { name: 'grass', hour: GOLDEN, pitch: -0.15 },
    { name: 'down', hour: GOLDEN, pitch: -1.55 },
    { name: 'down-noon', hour: NOON, pitch: -1.55 },
    { name: 'wall', hour: NOON, pitch: -0.1, before: (loam, x, y, z) => wallAhead(loam, x, y, z, 2) },
    { name: 'knoll', hour: GOLDEN, pitch: -0.3, before: (loam, x, _y, z) => knollsAhead(loam, x, z, [2.2, 0]) },
    { name: 'pit', hour: NOON, pitch: -0.9, before: (loam, x, y, z) => pitAhead(loam, x, y, z, 1) },
    { name: 'walk-grass', hour: GOLDEN, pitch: -0.5, keys: ['KeyW'], turn: [6, 0] },
    { name: 'strafe-wall', hour: NOON, pitch: -0.2, before: (loam, x, y, z) => wallAhead(loam, x, y, z, 2), keys: ['KeyD'], turn: [-4, 1] },
    { name: 'turn-down', hour: NOON, pitch: -1.1, before: (loam, x, y, z) => pitAhead(loam, x, y, z, 1), turn: [18, 0] },
    { name: 'walk-pit', hour: GOLDEN, pitch: -0.7, before: (loam, x, y, z) => pitAhead(loam, x, y, z, 3), keys: ['KeyW', 'KeyA'], turn: [3, -1] },
  ];
  /** The views that look down far enough that no sky belongs in the picture. */
  const downward = (pitch: number) => pitch < -0.79;
  const notes: string[] = [];
  for (const view of views.filter(({ name }) => !process.env.ONLY || process.env.ONLY.split(',').includes(name))) {
    const shot = await stage(WIDTH, HEIGHT);
    const { loam } = shot;
    const { player, blocks } = loam;
    loam.day.hour = view.hour;
    const [x, z] = [Math.floor(player.position[0]), Math.floor(player.position[2])];
    player.toggleFlying();
    player.face(player.yaw, view.pitch);
    for (let n = 0; n < 40 && !(blocks.ready && blocks.ground(x, z) > 0); n++) await shot.run(1);
    await shot.run(1);
    const ground = blocks.ground(x, z);
    hover(player, ground, 1.7);
    view.before?.(loam, x, ground, z);
    await shot.run(6, 1 / 30);
    loam.settle();
    await shot.run(40, 1 / 60);
    for (const key of view.keys ?? []) player.keys.add(key);
    const counts: number[] = [];
    let nonFinite = 0;
    let hot = 0;
    let brightest = 0;
    let where = [0, 0];
    let sky = 0;
    let worst: { pixels: Uint8Array; marks: Uint8Array } | undefined;
    for (let frame = 0; frame < 16; frame++) {
      if (view.turn) player.turn(...view.turn);
      await shot.run(1, 1 / 60);
      const pixels = await shot.pixels();
      const marks = new Uint8Array(pixels.length);
      counts.push(speckles(pixels, marks));
      const bad = await badPixels(shot.root, shot.root.unwrap(loam.screen.textures.lit), 1000, marks);
      nonFinite = Math.max(nonFinite, bad.broken);
      hot = Math.max(hot, bad.hot);
      if (bad.brightest > brightest) [brightest, where] = [bad.brightest, bad.where];
      if (downward(view.pitch)) sky = Math.max(sky, await skyPixels(shot));
      if (counts.at(-1)! >= Math.max(...counts)) worst = { pixels, marks };
    }
    notes.push(
      `${view.name}: ${Math.max(...counts)} speckles at worst, ${(counts.reduce((a, b) => a + b) / counts.length).toFixed(1)} a frame; ` +
        `${nonFinite} pixels not finite, ${hot} over a thousand, the brightest ${brightest.toFixed(0)} at ${where.join(',')}${downward(view.pitch) ? `, ${sky} of sky through the land` : ''}`,
    );
    // No pixel may be broken or burn past a thousand, the sky may never show through the land
    // below, and isolated points stay at a stray one or two a frame across eight million pixels
    expect.soft([view.name, nonFinite, hot, sky]).toEqual([view.name, 0, 0, 0]);
    expect.soft(counts.reduce((a, b) => a + b) / counts.length, view.name).toBeLessThan(2);
    if (process.env.DIFF && worst) savePng(`speckle-${view.name}`, WIDTH, HEIGHT, marked(worst.pixels, worst.marks));
    shot.destroy();
  }
  writeFileSync('shots/speckle.txt', `${notes.join('\n')}\n`);
});
