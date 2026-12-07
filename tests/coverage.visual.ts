import { writeFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { CAPTURES, type Capture } from '../src/render/faces.ts';
import { FOV } from '../src/app/scene.ts';
import { depthsOf, halvesOf, outputPath, savePng, stage } from './shoot.ts';

/**
 * With `HOLES=<name>`, each sequence's frames with holes are listed in `<name>/holes.txt` and its
 * worst frame saved with its holes in magenta, for finding where the land goes missing. `ROUTE=low`
 * or `ROUTE=high` runs that flight alone, `ROUTE=ascent` the ascents.
 */
const HOLES = process.env.HOLES;
/** How far across, in cells, land under a downward ray must show. */
const WITHIN = 11000;

// Limits across each sequence and in its worst frame guard the fade's depth precision: land whose
// nearest fading fragment every level drops, the dither's own gaps, which TAA fills, and pixels two
// levels shade, where the later draw wins; one level's own faces meeting at a pixel count once. A
// tree's fading fragment that every level drops shows the land or a farther tree behind it, as a
// leaf's gap does, and never the sky.
const LIMITS = {
  // The worst frame, 589, is a dither shortfall on level 0's land with land behind it, never sky
  'flight low': { neither: [250_000, 2_200], both: [2_600, 70] },
  'flight high': { neither: [17_000, 80], both: [27_000, 60] },
  'ascent 0.00': { neither: [22_000, 650], both: [11_000, 52] },
  'ascent 1.57': { neither: [36_000, 1_550], both: [10_700, 55] },
} as const;

type Shot = Awaited<ReturnType<typeof stage>>;
const [x0, z0] = [3851.5, -2735.5];

/** Lands the coverage flight's start and gives each of its frames: the sequence's name, then where the eye stands and looks. */
async function* route(shot: Shot, only?: string) {
  const { scene } = shot;
  const { player } = scene;
  const ground = (x: number, z: number) => scene.terrain.surfaceAt(x, z)?.height ?? 40;
  player.toggleFlying();
  player.position.splice(0, 3, x0, 100, z0);
  for (let n = 0; n < 150 && !(scene.blocks.ready && scene.blocks.ground(3851, -2736) > 0); n++) await shot.run(1);
  await shot.run(30, 1 / 30);
  for (const [name, lift, pitch] of [
    ['low', 30, -0.2],
    ['high', 600, -0.45],
  ] as const) {
    if (only && only !== name) continue;
    // Out 3,200 cells along x and back at 8 a frame: past every level's step
    for (let n = 0; n <= 800; n++) {
      const x = x0 + 8 * (n <= 400 ? n : 800 - n);
      player.position.splice(0, 3, x, ground(x, z0) + lift, z0);
      player.face(-Math.PI / 2 + (n > 400 ? Math.PI : 0), pitch);
      yield { name: `flight ${name}`, n };
    }
  }
  for (const yaw of only && only !== 'ascent' ? [] : [0, Math.PI / 2]) {
    const base = ground(x0, z0);
    // Up from 2 cells over the land to 4,000 in five seconds and back down
    for (let n = 0; n <= 600; n++) {
      const up = n <= 300 ? n / 300 : (600 - n) / 300;
      player.position.splice(0, 3, x0, base + 2 + (4000 - base) * up * up, z0);
      player.face(yaw, -0.5);
      yield { name: `ascent ${yaw.toFixed(2)}`, n };
    }
  }
}

/**
 * The frame's pixels where land is missing: `HOLE` where a downward ray within `WITHIN` meets
 * nothing, `NEITHER` where no level keeps the nearest fading land and no tree's fragment explains
 * it, and `TREE_SKY` where a tree's dropped fragment shows the sky.
 */
const [HOLE, NEITHER, TREE_SKY] = [1, 2, 4];
async function missingIn(shot: Shot) {
  const { root, scene } = shot;
  const { player } = scene;
  const { textures } = scene.screen;
  const depth = root.unwrap(textures.depth);
  const [w, h] = [depth.width, depth.height];
  const depths = await depthsOf(root, depth);
  const mins = await halvesOf(root, root.unwrap(textures.probeMin!));
  const [yaw, pitch] = [player.yaw, player.pitch];
  const f = [-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)] as const;
  const r = [Math.cos(yaw), 0, -Math.sin(yaw)] as const;
  const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]] as const;
  const t = Math.tan(FOV / 2);
  const height = player.eye[1]! - 40;
  const missing = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const v = (1 - ((y + 0.5) / h) * 2) * t;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (depths[i] === 0) {
        const s = (((x + 0.5) / w) * 2 - 1) * t * (w / h);
        const dy = f[1] + r[1] * s + u[1] * v;
        if (dy < 0 && (height / -dy) * Math.hypot(f[0] + r[0] * s + u[0] * v, f[2] + r[2] * s + u[2] * v) < WITHIN) missing[i] |= HOLE;
      }
      if (mins[i * 4]! > 0 && mins[i * 4 + 1] === 0) {
        if (mins[i * 4 + 2]! < mins[i * 4]!) missing[i] |= NEITHER;
        else if (depths[i] === 0) missing[i] |= TREE_SKY;
      }
    }
  }
  return { missing, depths };
}

it('keeps land and one level per pixel through a flight, an ascent and a descent', async () => {
  const shot = await stage(960, 540, { coverage: true });
  const { scene } = shot;
  const { player } = scene;
  const { textures } = scene.screen;
  const depth = shot.root.unwrap(textures.depth);
  const [w, h] = [depth.width, depth.height];
  const seen: Record<string, { holes: number; neither: number[]; both: number[]; treeSky: number }> = {};

  const listed: string[] = [];
  const worst: Record<string, number> = {};
  /** One frame: land missing under a downward ray, then the two coverage counts. */
  async function check(name: string) {
    await shot.run(1, 0);
    const tally = (seen[name] ??= { holes: 0, neither: [0, 0], both: [0, 0], treeSky: 0 });
    const { missing } = await missingIn(shot);
    const holed: number[] = [];
    let [neither, both] = [0, 0];
    for (let i = 0; i < w * h; i++) {
      if (missing[i]! & HOLE) holed.push(i);
      if (missing[i]! & NEITHER) neither++;
      if (missing[i]! & TREE_SKY) tally.treeSky++;
    }
    tally.holes += holed.length;
    if (HOLES && holed.length > 0) {
      const [x, , z] = player.position;
      listed.push(`${name} ${x!.toFixed(0)},${z!.toFixed(0)} y ${player.eye[1]!.toFixed(0)}: ${holed.length}`);
      if (holed.length > (worst[name] ?? 0)) {
        worst[name] = holed.length;
        const pixels = await shot.pixels();
        const scale = 960 / w;
        for (const i of holed) {
          const [hx, hy] = [Math.floor((i % w) * scale), Math.floor(Math.floor(i / w) * scale)];
          pixels.set([255, 0, 255, 255], (hy * 960 + hx) * 4);
        }
        savePng(`${HOLES}/${name.replace(/ /g, '-')}`, 960, 540, pixels);
      }
    }
    const sums = await halvesOf(shot.root, shot.root.unwrap(textures.probeSum!));
    for (let i = 0; i < w * h; i++) {
      if (
        (sums[i * 4]! > 0 ? 1 : 0) + (sums[i * 4 + 1]! > 0 ? 1 : 0) + (sums[i * 4 + 2]! > 0 ? 1 : 0) + (sums[i * 4 + 3]! > 0 ? 1 : 0) >=
        2
      )
        both++;
    }
    tally.neither = [tally.neither[0]! + neither, Math.max(tally.neither[1]!, neither)];
    tally.both = [tally.both[0]! + both, Math.max(tally.both[1]!, both)];
  }

  for await (const { name } of route(shot, process.env.ROUTE)) await check(name);
  shot.destroy();
  if (HOLES)
    writeFileSync(
      outputPath(`${HOLES}/holes.txt`),
      [
        ...Object.entries(seen).map(
          ([name, tally]) =>
            `${name}: holes ${tally.holes}, tree-sky ${tally.treeSky}, neither ${tally.neither.join('/')}, both ${tally.both.join('/')}`,
        ),
        '',
        ...listed,
      ].join('\n'),
    );
  for (const [name, limit] of Object.entries(LIMITS)) {
    const tally = seen[name]!;
    // The within-level cracks are documented in DESIGN.md#testing
    expect({ name, holes: tally.holes, treeSky: tally.treeSky }).toEqual({ name, holes: 0, treeSky: 0 });
    expect(tally.neither[0], `${name}: land neither keeps`).toBeLessThanOrEqual(limit.neither[0]);
    expect(tally.neither[1], `${name}: land neither keeps in a frame`).toBeLessThanOrEqual(limit.neither[1]);
    expect(tally.both[0], `${name}: two levels shade`).toBeLessThanOrEqual(limit.both[0]);
    expect(tally.both[1], `${name}: two levels shade in a frame`).toBeLessThanOrEqual(limit.both[1]);
  }
}, 3_600_000);

/** The captures after the frame as drawn, in order, each changing one more thing than the last. */
const LATER = ['unculled', 'split', 'whole'] as const satisfies readonly Capture[];
/**
 * What a pixel missing in a capture and found in the next shows, the last when `whole` still
 * misses it. Culling splits by whether listing every face put nearer land in front of the pixel.
 */
const CAUSES = ['culling', 'dither', 'partition', 'geometry'] as const;

it('finds the causes of each pixel of missing land on the flight, from four captures of its frame', async () => {
  expect(Object.values(CAPTURES)).toEqual([4, 5, 6]);
  // Without TAA the dither holds one phase, so the four captures of a frame differ only in what they change
  const shot = await stage(960, 540, { coverage: true, smooth: false });
  const { scene } = shot;
  const found: Record<string, Record<(typeof CAUSES)[number] | 'nearer' | 'two' | 'pixels' | 'frames' | 'lost', number>> = {};
  for await (const { name, n } of route(shot, process.env.ROUTE)) {
    await shot.run(1, 0);
    if (n % 50 !== 0 && !(name === 'flight low' && n === 589)) continue;
    const tally = (found[name] ??= { culling: 0, nearer: 0, dither: 0, partition: 0, geometry: 0, two: 0, pixels: 0, frames: 0, lost: 0 });
    tally.frames++;
    const drawn = await missingIn(shot);
    const empty = [...drawn.missing.keys()].filter((i) => drawn.missing[i] !== 0);
    const captures = [drawn];
    for (const capture of LATER) {
      scene.capture(capture);
      await shot.run(2, 0);
      captures.push(await missingIn(shot));
    }
    scene.capture();
    await shot.run(1, 0);
    for (const i of empty) {
      // A capture that finds the pixel the one before missed names a cause; one missing it still, geometry
      const causes = [0, 1, 2].filter((at) => captures[at]!.missing[i] !== 0 && captures[at + 1]!.missing[i] === 0);
      if (captures[3]!.missing[i] !== 0) causes.push(3);
      for (const at of causes) tally[CAUSES[at]!]++;
      if (causes.includes(0) && captures[1]!.depths[i]! > drawn.depths[i]!) tally.nearer++;
      if (causes.length > 1) tally.two++;
      tally.pixels++;
    }
    if (empty.some((i) => captures[3]!.missing[i] !== 0))
      tally.lost += scene.stats().capacity.faces.regions.reduce((sum, region) => sum + region.lost, 0);
  }
  shot.destroy();
  writeFileSync(
    outputPath(`coverage/causes${process.env.ROUTE ? `-${process.env.ROUTE}` : ''}.txt`),
    Object.entries(found)
      .map(([name, tally]) => `${name}: ${JSON.stringify(tally)}`)
      .join('\n') + '\n',
  );
  // Every level drawn whole keeps every pixel the frame missed: no land is missing, only culled or split
  for (const [name, tally] of Object.entries(found)) expect({ name, geometry: tally.geometry }).toEqual({ name, geometry: 0 });
}, 3_600_000);
