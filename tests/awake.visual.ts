import { appendFileSync, writeFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import * as blastsOf from '../src/effects/blasts.ts';
import { LEVEL, SEA, VOLUME } from '../src/world/cells.ts';
import { APART, FADE, FADING, QUARTERED } from '../src/render/faces.ts';
import { facing } from '../src/sim/player.ts';
import { FAR, FOV, nearFor, SPAWN } from '../src/app/scene.ts';
import { LEVELS, MARGIN, SPAN, WATERS } from '../src/terrain/terrain.ts';
import { outputPath, depthsOf, savePng, stage } from './shoot.ts';

const NOTES = outputPath('awake.txt');
const note = (line: string) => appendFileSync(NOTES, `${line}\n`);
const [WIDTH, HEIGHT] = [1280, 720];
/** Cells past the window's edge that a pixel's world point must lie, against the error of rebuilding it from depth. */
const CLEAR = 16;
/**
 * How far under a surface a point must lie to be its bed, and how near the sea's level a drawn
 * point lies on its plane, against the same error: a film, and TAA's jitter of half a pixel along
 * a grazing ray, which grows with the distance.
 */
const FILM = 0.1;
const JITTER = 1.5e-3;
/** No water: the waterline's distance where none was drawn, as bits. */
const DRY = 0x7f7fffff;
/** The most holes a picture circling the crater may show while its water still flows. */
const CIRCLING = 6;
type Shot = Awaited<ReturnType<typeof stage>>;

const [HX, , HZ] = SPAWN.position;
const AHEAD = facing(SPAWN.yaw, 0);
const along = (distance: number) => [HX + AHEAD[0]! * distance, HZ + AHEAD[2]! * distance] as const;

async function groundAt(shot: Shot, [x, z]: readonly [number, number]) {
  for (let n = 0; n < 300 && shot.scene.terrain.landAt(x, z) === undefined; n++) await shot.run(1);
  return shot.scene.terrain.landAt(x, z)!;
}

/** Whether the waterline holds water at each of its pixels. */
async function linesOf(root: Shot['root'], texture: GPUTexture) {
  const { device } = root;
  const { width, height } = texture;
  const stride = Math.ceil((width * 16) / 256) * 256;
  const buffer = device.createBuffer({ size: stride * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: stride }, { width, height });
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const mapped = new Uint32Array(buffer.getMappedRange());
  const drawn = new Uint8Array(width * height);
  for (let at = 0; at < width * height; at++) drawn[at] = mapped[(Math.floor(at / width) * stride) / 4 + (at % width) * 4] !== DRY ? 1 : 0;
  buffer.destroy();
  return drawn;
}

/**
 * The picture's holes and coarsened shores past the window, with the `side` of each band where
 * two levels trade pixels filling it alone, so each pixel's land is drawn from a level known here.
 * A hole: that level holds water over the point drawn, which lies under its surface, and no water
 * was drawn there. Where the level's land stands in blocks on whole cells, the point must also lie
 * over its own cell's ground: under it, it is on the wall the cell shows its lower neighbour, as a
 * ray grazing a step between cells meets it. A coarsened shore: it holds none there but a finer level does; it is wide where
 * it holds none within one of its cells either.
 */
async function judge(shot: Shot, side: 'finer' | 'coarser') {
  const { scene, root } = shot;
  const { terrain } = scene;
  const depth = root.unwrap(scene.screen.textures.depth)!;
  const lineTexture = root.unwrap(scene.screen.textures.waterline)!;
  const nearestTexture = root.unwrap(scene.screen.textures.nearest)!;
  const [depths, nearests, lines, maps, pixels] = await Promise.all([
    depthsOf(root, depth),
    depthsOf(root, nearestTexture),
    linesOf(root, lineTexture),
    terrain.maps.read(),
    shot.pixels(),
  ]);
  const waters = maps.slice(WATERS);
  const eye = scene.player.eye;
  const near = nearFor(eye[1]! - (terrain.heightAt(eye[0]!, eye[2]!) ?? eye[1]!));
  const ahead = facing(scene.player.yaw, scene.player.pitch);
  const across = Math.hypot(ahead[0], ahead[2]);
  const right = [-ahead[2] / across, 0, ahead[0] / across];
  const up = [-ahead[0] * ahead[1], across * across, -ahead[2] * ahead[1]].map((v) => v / across);
  const [tall, wide] = [Math.tan(FOV / 2), (Math.tan(FOV / 2) * WIDTH) / HEIGHT];
  const window = [terrain.origins[0]!.x + MARGIN, terrain.origins[0]!.y + MARGIN];
  /** A level's cell over a point, as its index, or -1 off its map. */
  const cellOf = (level: number, x: number, z: number) => {
    const side = 1 << level;
    const [cx, cz] = [Math.floor((x - terrain.origins[level]!.x) / side), Math.floor((z - terrain.origins[level]!.y) / side)];
    return cx < 0 || cz < 0 || cx >= SPAN || cz >= SPAN ? -1 : (level * SPAN + cz) * SPAN + cx;
  };
  const wetOver = (level: number, x: number, z: number, y: number, slack: number) => {
    const cell = cellOf(level, x, z);
    return cell >= 0 && (waters[cell]! & 3) !== 0 && y < (waters[cell]! >>> 10) / 1024 - slack;
  };
  /** Whether a point lies over its cell's ground where the level's land stands in blocks on whole cells, or anywhere coarser. */
  const overGround = (level: number, x: number, z: number, y: number, slack: number) => {
    const cell = cellOf(level, x, z);
    return level >= QUARTERED || cell < 0 || y >= (maps[cell]! & 0x7ff) - slack;
  };
  const wetNear = (level: number, x: number, z: number) => {
    const side = 1 << level;
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        const cell = cellOf(level, x + dx * side, z + dz * side);
        if (cell >= 0 && (waters[cell]! & 3) !== 0) return true;
      }
    }
    return false;
  };
  const marked = new Uint8Array(WIDTH * HEIGHT * 4);
  const found = { holes: 0, coarsened: 0, wide: 0, samples: [] as string[] };
  for (let at = 0; at < WIDTH * HEIGHT; at++) {
    const [x, y] = [at % WIDTH, Math.floor(at / WIDTH)];
    const d = depths[Math.floor((y * depth.height) / HEIGHT) * depth.width + Math.floor((x * depth.width) / WIDTH)]!;
    marked.set([40, 40, 40, 255], at * 4);
    if (d <= 1e-6) continue;
    const [sx, sy] = [(((x + 0.5) / WIDTH) * 2 - 1) * wide, (1 - ((y + 0.5) / HEIGHT) * 2) * tall];
    const distance = (FAR * near) / ((FAR - near) * d + near);
    const [wx, wy, wz] = [0, 1, 2].map((axis) => eye[axis]! + distance * (ahead[axis]! + right[axis]! * sx + up[axis]! * sy)) as [
      number,
      number,
      number,
    ];
    const [lx, lz] = [wx - window[0]!, wz - window[1]!];
    if (lx > -CLEAR && lz > -CLEAR && lx < VOLUME + CLEAR && lz < VOLUME + CLEAR) continue;
    const slack = FILM + distance * JITTER;
    const drawn =
      lines[Math.floor((y * lineTexture.height) / HEIGHT) * lineTexture.width + Math.floor((x * lineTexture.width) / WIDTH)] === 1 ||
      Math.abs(wy - LEVEL) < slack;
    if (drawn) {
      marked.set([40, 60, 160, 255], at * 4);
      continue;
    }
    // The levels the land there may be drawn from, read as faces.ts reads them: from the nearest
    // fading land along the ray where it lies within `APART` of the point drawn
    const n =
      nearests[Math.floor((y * nearestTexture.height) / HEIGHT) * nearestTexture.width + Math.floor((x * nearestTexture.width) / WIDTH)]!;
    const nearer = (FAR * near) / ((FAR - near) * n + near);
    const kept = Math.abs(nearer - distance) <= distance * APART ? nearer : distance;
    const [ax, ay, az] = [0, 1, 2].map((axis) => eye[axis]! + kept * (ahead[axis]! + right[axis]! * sx + up[axis]! * sy)) as [
      number,
      number,
      number,
    ];
    const reach = Math.hypot(Math.max(Math.abs(ax - eye[0]!), Math.abs(az - eye[2]!)), ay - eye[1]!);
    // The point judged: just back along the ray, so a point on a block's side lies over the cell it is seen from
    const ray = [0, 1, 2].map((axis) => ahead[axis]! + right[axis]! * sx + up[axis]! * sy);
    const [bx, by, bz] = ray.map((step, axis) => [wx, wy, wz][axis]! - (step / Math.hypot(...ray)) * 2 * slack) as [number, number, number];
    const octave = Math.floor(Math.log2(Math.max(reach, 1) / FADE));
    let level = 0;
    if (octave >= LEVELS - 1) level = LEVELS - 1;
    else if (octave >= 0) {
      const faded = Math.min(Math.max((reach / 2 ** octave - FADE) / FADING, 0), 1);
      level = octave + ((side === 'finer' ? faded >= 1 : faded > 0) ? 1 : 0);
    }
    // The depth's error along the ray, upright
    const upright = (slack * Math.abs(ray[1]!)) / Math.hypot(...ray);
    if (wetOver(level, bx, bz, by, slack) && overGround(level, bx, bz, by, upright)) {
      found.holes++;
      marked.set([255, 0, 0, 255], at * 4);
      if (found.holes % 53 === 1 && found.samples.length < 10) {
        const crossingOf = () => {
          const meets = (eye[1]! - LEVEL) / (eye[1]! - wy);
          const [cx, cz] = [eye[0]! + (wx - eye[0]!) * meets, eye[2]! + (wz - eye[2]!) * meets];
          const cell = cellOf(0, cx, cz);
          return `${(cx - window[0]!).toFixed(1)},${(cz - window[1]!).toFixed(1)} L0 k${waters[cell]! & 3} L1 k${waters[cellOf(1, cx, cz)]! & 3}`;
        };
        const words = [...Array(LEVELS).keys()].map((level) => {
          const cell = cellOf(level, bx, bz);
          return cell < 0 ? '' : `L${level} k${waters[cell]! & 3} s${((waters[cell]! >>> 10) / 1024).toFixed(2)}`;
        });
        found.samples.push(
          `  hole px ${x},${y} rgb ${[...pixels.subarray(at * 4, at * 4 + 3)].join(',')} eye ${Math.hypot(wx - eye[0]!, wz - eye[2]!).toFixed(0)} at ${wx.toFixed(1)},${wy.toFixed(2)},${wz.toFixed(1)} ${side} level ${level}: ${words.filter(Boolean).join(' | ')}; window-relative ${lx.toFixed(1)},${lz.toFixed(1)}; crossing ${crossingOf()}`,
        );
      }
      continue;
    }
    if ([...Array(level).keys()].some((finer) => wetOver(finer, bx, bz, by, slack))) {
      found.coarsened++;
      const wider = !wetNear(level, wx, wz);
      if (wider) found.wide++;
      marked.set(wider ? [255, 160, 0, 255] : [120, 90, 20, 255], at * 4);
    }
  }
  return { ...found, marked };
}

/**
 * A big charge on the lake's shore watched for a minute from `distance` cells back, from where
 * the picture before was taken or circling the shore: the holes and wide coarsened shores in each
 * picture every half second, which must be none, and the boxes' runs that found no room.
 */
async function watch(name: string, distance: number, circling: boolean) {
  const shot = await stage(WIDTH, HEIGHT);
  const { scene } = shot;
  scene.player.toggleFlying();
  scene.player.position.splice(0, 3, ...along(0), 120);
  for (let n = 0; n < 300 && !scene.blocks.ready; n++) await shot.run(1);
  let shore: readonly [number, number] | undefined;
  for (let n = 4; !shore && n < 120; n++) if ((await groundAt(shot, along(n))) < SEA) shore = along(n);
  const lift = distance / 4;
  /** Stands the eye `distance` back from the shore, turned `angle` about it from the spawn's view, looking at it. */
  const place = (angle: number) => {
    const turned = facing(SPAWN.yaw + angle, 0);
    scene.player.position.splice(0, 3, shore![0] - turned[0]! * distance, SEA + lift, shore![1] - turned[2]! * distance);
    scene.player.face(SPAWN.yaw + angle, -Math.atan2(lift, distance));
  };
  place(0);
  await shot.run(2);
  for (let n = 0; n < 300 && !scene.blocks.ready; n++) await shot.run(1);
  // The scene sets the player on the ground in the frame after the land arrives
  await shot.run(2);
  place(0);
  scene.day.hour = 12;
  await shot.run(270);
  scene.blocks.stamp(blastsOf.crater([shore![0], await groundAt(shot, shore!), shore![1]], 48, 1, blastsOf.HEAVY));
  for (let n = 0; n < 900 && scene.blocks.working; n++) await shot.run(1);
  const counts: string[] = [];
  let [holes, wide, worst] = [0, 0, 0];
  for (let second = 0.5; second <= 60; second += 0.5) {
    place(circling ? (second / 60) * Math.PI * 2 : 0);
    scene.day.hour = 12;
    await shot.run(28);
    const found = { holes: 0, coarsened: 0, wide: 0, samples: [] as string[], marked: new Uint8Array() };
    for (const side of ['finer', 'coarser'] as const) {
      scene.showBands(side);
      await shot.run(1);
      const judged = await judge(shot, side);
      found.holes += judged.holes;
      found.coarsened += judged.coarsened;
      found.wide += judged.wide;
      found.samples.push(...judged.samples);
      if (judged.holes + judged.wide >= found.holes + found.wide - judged.holes - judged.wide) found.marked = judged.marked;
    }
    scene.showBands();
    counts.push(`${found.holes}/${found.coarsened}/${found.wide}`);
    if (found.holes + found.wide > holes + wide || second === 0.5) {
      if (found.samples.length) note(`${name} ${second} s:\n${found.samples.join('\n')}`);
      savePng(`awake-${name}-worst`, WIDTH, HEIGHT, found.marked);
      worst = second;
    }
    holes = Math.max(holes, found.holes);
    wide = Math.max(wide, found.wide);
  }
  const p = scene.fluid.pooled;
  const { lost } = await scene.sea.runs();
  note(`${name} holes/coarsened/wide each half second: ${counts.join(' ')}`);
  note(
    `${name}: most holes ${holes}, most wide coarsened ${wide}${holes + wide ? ` (worst at ${worst} s)` : ''}; runs lost ${lost}; awake ${p.awake}, woken ${p.woken}, slept ${p.slept}, waiting ${p.waiting}`,
  );
  await shot.shoot(`awake-${name}-60s`);
  shot.destroy();
  return { holes, wide, lost };
}

it('shows no hole in a lake watched from afar as a charge on its shore drains it into the crater', async () => {
  writeFileSync(NOTES, '');
  // A few pixels of the flowing crater show its bed as the camera circles
  for (const [name, distance, circling, bound] of [
    ['150', 150, false, 0],
    ['300', 300, false, 0],
    ['circling', 200, true, CIRCLING],
  ] as const) {
    const { holes, wide, lost } = await watch(name, distance, circling);
    expect(holes, `${name}: holes`).toBeLessThanOrEqual(bound);
    expect(wide, `${name}: wide coarsened shores`).toBe(0);
    expect(lost, `${name}: runs lost`).toBe(0);
  }
}, 1_800_000);
