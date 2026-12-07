import { appendFileSync, mkdirSync } from 'node:fs';
import { it } from 'vitest';
import * as blastsOf from '../../src/effects/blasts.ts';
import { LEVEL, SEA, VOLUME } from '../../src/world/cells.ts';
import { facing } from '../../src/sim/player.ts';
import { FAR, FOV, nearFor, SPAWN } from '../../src/app/scene.ts';
import { MARGIN, SPAN, WATERS } from '../../src/terrain/terrain.ts';
import { changeOf, depthsOf, marked, outputPath, place, savePng, stage } from '../shoot.ts';

/**
 * A bank blasted near, its water let run and frozen, then watched from afar after flying back: the
 * pictures at each distance as the rings stand, again after every ring lists its faces and water
 * anew from the maps as they are, and the pixels whose water disagrees with level 0's map read
 * while the eye was near. SCENES picks `crater` (a big charge's bowl on the spawn lake's shore,
 * as `awake.visual.ts` stamps it) and `tarn` (a charge through a raised pond's bank, as the water
 * bench's rim blast) and `pit` (a pit dug by the shore), DISTANCES the reaches, LABEL the run's
 * directory under `shots/generated/shores/`, FLOW the seconds the water runs before it is frozen.
 * With MOVING the frames are kept as the eye flies, stops and flies back instead.
 */
type Shot = Awaited<ReturnType<typeof stage>>;
type Scene = Shot['scene'];

const [WIDTH, HEIGHT] = [Number(process.env.WIDTH ?? 1920), Number(process.env.HEIGHT ?? 1080)];
const LABEL = process.env.LABEL ?? 'base';
const SCENES = (process.env.SCENES ?? 'crater,tarn').split(',');
const DISTANCES = (process.env.DISTANCES ?? '150,250,400,830').split(',').map(Number);
/** The reaches whose frames are kept as the eye flies out and back in, with no hold, when set. */
const MOVING = (process.env.MOVING ?? '').split(',').filter(Boolean).map(Number);
const FLOW = Number(process.env.FLOW ?? 30);
/** `near` freezes the water before flying back, `far` once there, so its lays go on as the eye flies. */
const FREEZE = process.env.FREEZE ?? 'near';
/** How high over the target the eye stands, as a share of its distance back. */
const LIFT = Number(process.env.LIFT ?? 0.4);
/** Whether to list every ring again and shoot once more. */
const RELIST = process.env.RELIST !== '0';
const CROP = [480, 270] as const;
const DRY = 0x7f7fffff;
const DIR = `shores/${LABEL}${process.env.FREEZE === 'far' ? '-far' : ''}`;
const NOTES = outputPath(`${DIR}/notes.txt`);
const note = (line: string) => appendFileSync(NOTES, `${line}\n`);

const TARN = { at: [-3546, -5506], surface: 42.85, across: 36 } as const;

async function groundAt(shot: Shot, x: number, z: number) {
  for (let n = 0; n < 300 && shot.scene.terrain.landAt(x, z) === undefined; n++) await shot.run(1);
  return shot.scene.terrain.landAt(x, z)!;
}

/** The bank's first column out of the tarn along the way whose ground falls lowest past it, as the water bench finds it. */
function breachOf(scene: Scene) {
  const ground = (x: number, z: number) => scene.blocks.ground(Math.floor(x), Math.floor(z));
  let best = { at: [0, 0] as [number, number], out: [0, 0] as [number, number], low: Infinity };
  for (let k = 0; k < 64; k++) {
    const angle = (k / 64) * Math.PI * 2;
    const out = [Math.cos(angle), Math.sin(angle)] as [number, number];
    let bank = -1;
    for (let r = 0; r < TARN.across; r += 0.5) {
      if (ground(TARN.at[0] + out[0] * r, TARN.at[1] + out[1] * r) >= TARN.surface) {
        bank = r;
        break;
      }
    }
    if (bank < 0) continue;
    let low = Infinity;
    for (let r = bank + 4; r < bank + 14; r++) {
      const top = ground(TARN.at[0] + out[0] * r, TARN.at[1] + out[1] * r);
      if (top > 0) low = Math.min(low, top);
    }
    if (low < best.low) best = { at: [TARN.at[0] + out[0] * bank, TARN.at[1] + out[1] * bank], out, low };
  }
  return best;
}

/** Stands the eye at `eye` looking at `target`. */
function stand(scene: Scene, eye: readonly number[], target: readonly number[]) {
  const { player } = scene;
  const [dx, dy, dz] = [eye[0]! - target[0]!, eye[1]! - target[1]!, eye[2]! - target[2]!];
  player.velocity.fill(0);
  player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
  player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]!), eye[2]!);
}

/**
 * Builds a scene and its event, lets the water run `FLOW` seconds and freezes it: the target the
 * views look at, the way the eye flies back from it, and the eye near it.
 */
async function build(shot: Shot, kind: string) {
  const { scene } = shot;
  if (kind === 'crater' || kind === 'pit') {
    const [hx, , hz] = SPAWN.position;
    const ahead = facing(SPAWN.yaw, 0);
    const along = (n: number) => [hx + ahead[0]! * n, hz + ahead[2]! * n] as const;
    scene.player.toggleFlying();
    scene.player.position.splice(0, 3, ...along(0), 120);
    for (let n = 0; n < 300 && !scene.blocks.ready; n++) await shot.run(1);
    let shore: readonly [number, number] | undefined;
    for (let n = 4; !shore && n < 120; n++) if ((await groundAt(shot, ...along(n))) < SEA) shore = along(n);
    const back = [-ahead[0]!, -ahead[2]!].map((v) => v / Math.hypot(ahead[0]!, ahead[2]!)) as [number, number];
    const target = [shore![0], SEA, shore![1]];
    if (kind === 'pit') {
      // A dry pit 40 across and 10 deep dug a block at a time 30 cells back from the shore: edits
      // with no shape landing, which the coarse levels lay one at a time
      const [px, pz] = [Math.floor(shore![0] + back[0] * 30), Math.floor(shore![1] + back[1] * 30)];
      return {
        target: [px, await groundAt(shot, px, pz), pz],
        back,
        close: 10,
        act: async () => {
          let [dug, missed] = [0, 0];
          for (let z = pz - 20; z < pz + 20; z++) {
            for (let x = px - 20; x < px + 20; x++) {
              const top = scene.blocks.holds(x, z) ? scene.blocks.ground(x, z) : 0;
              if (top <= 0) {
                missed++;
                continue;
              }
              for (let y = top - 10; y <= top + 12; y++) {
                if (scene.blocks.get(x, y, z) === 0) continue;
                scene.put(x, y, z, 0);
                dug++;
              }
            }
          }
          note(`pit: dug ${dug} cells, ${missed} columns out of the volume`);
        },
      };
    }
    return {
      target,
      back,
      act: async () =>
        scene.blocks.stamp(blastsOf.crater([shore![0], await groundAt(shot, shore![0], shore![1]), shore![1]], 48, 1, blastsOf.HEAVY)),
    };
  }
  await place(shot, { name: 'tarn', hour: 12, at: [TARN.at[0], TARN.at[1]], height: TARN.surface + 30, yaw: 0, pitch: -0.3 });
  const { at, out } = breachOf(scene);
  const y = scene.terrain.landAt(Math.floor(at[0]), Math.floor(at[1])) ?? TARN.surface;
  return {
    target: [at[0], TARN.surface, at[1]],
    back: out,
    act: async () => scene.blast([Math.floor(at[0]) + 0.5, y, Math.floor(at[1]) + 0.5], 8),
  };
}

/** The eye `distance` back from `target` along `back`, a quarter of that up. */
const eyeAt = (target: readonly number[], back: readonly number[], distance: number) => [
  target[0]! + back[0]! * distance,
  target[1]! + Math.max(12, distance * LIFT),
  target[2]! + back[1]! * distance,
];

/** Level 0's map words about the eye as they are: its water kind and surface, and its land's height, by world column. */
async function referenceOf(scene: Scene) {
  const maps = await scene.terrain.maps.read();
  const origin = { x: scene.terrain.origins[0]!.x, z: scene.terrain.origins[0]!.y };
  const words = maps.slice(WATERS, WATERS + SPAN * SPAN);
  const land = maps.slice(0, SPAN * SPAN);
  return {
    /** The water word at a world column, or undefined off the map. */
    at(x: number, z: number) {
      const [cx, cz] = [Math.floor(x - origin.x), Math.floor(z - origin.z)];
      if (cx < 0 || cz < 0 || cx >= SPAN || cz >= SPAN) return undefined;
      const word = words[cz * SPAN + cx]!;
      return { wet: (word & 3) !== 0, surface: (word >>> 10) / 1024, ground: land[cz * SPAN + cx]! & 0x7ff };
    },
  };
}
type Reference = Awaited<ReturnType<typeof referenceOf>>;

/** Reads the waterline's distance a pixel, `Infinity` where none was drawn. */
async function linesOf(shot: Shot, texture: GPUTexture) {
  const { device } = shot.root;
  const { width, height } = texture;
  const stride = Math.ceil((width * 16) / 256) * 256;
  const buffer = device.createBuffer({ size: stride * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: stride }, { width, height });
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const mapped = new Uint32Array(buffer.getMappedRange());
  const floats = new Float32Array(mapped.buffer);
  const lines = new Float32Array(width * height);
  for (let at = 0; at < width * height; at++) {
    const word = (Math.floor(at / width) * stride) / 4 + (at % width) * 4;
    lines[at] = mapped[word] === DRY ? Infinity : floats[word]!;
  }
  buffer.destroy();
  return lines;
}

/** The eye's frame: its position, the ray through a pixel and the pixel a world point lies at. */
function viewOf(scene: Scene) {
  const eye = [...scene.player.eye];
  const ahead = facing(scene.player.yaw, scene.player.pitch);
  const across = Math.hypot(ahead[0], ahead[2]);
  const right = [-ahead[2] / across, 0, ahead[0] / across];
  const up = [-ahead[0] * ahead[1], across * across, -ahead[2] * ahead[1]].map((v) => v / across);
  const [tall, wide] = [Math.tan(FOV / 2), (Math.tan(FOV / 2) * WIDTH) / HEIGHT];
  const dot = (a: readonly number[], b: readonly number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
  return {
    eye,
    ray: (x: number, y: number) => {
      const [sx, sy] = [(((x + 0.5) / WIDTH) * 2 - 1) * wide, (1 - ((y + 0.5) / HEIGHT) * 2) * tall];
      return [0, 1, 2].map((axis) => ahead[axis]! + right[axis]! * sx + up[axis]! * sy);
    },
    pixelOf: (point: readonly number[]) => {
      const to = [0, 1, 2].map((axis) => point[axis]! - eye[axis]!);
      const z = dot(to, ahead);
      return [((dot(to, right) / z / wide + 1) / 2) * WIDTH, ((1 - dot(to, up) / z / tall) / 2) * HEIGHT] as const;
    },
  };
}

/**
 * The pixels within `RADIUS` cells of the target whose water disagrees with the reference: drawn
 * where level 0 held none (false wet), or land drawn under level 0's surface where it held water
 * (false dry). Marks each, red false dry and blue false wet, over the picture darkened.
 */
const RADIUS = 72;
const CLOSE = 24;
async function wetness(shot: Shot, reference: Reference, target: readonly number[], pixels: Uint8Array) {
  const { scene, root } = shot;
  const view = viewOf(scene);
  const depth = root.unwrap(scene.screen.textures.depth)!;
  const [depths, lines] = await Promise.all([depthsOf(root, depth), linesOf(shot, root.unwrap(scene.screen.textures.waterline)!)]);
  const { eye } = view;
  const near = nearFor(eye[1]! - (scene.terrain.heightAt(eye[0]!, eye[2]!) ?? eye[1]!));
  const window = [scene.terrain.origins[0]!.x + MARGIN, scene.terrain.origins[0]!.y + MARGIN];
  const found = { falseWet: 0, falseDry: 0, lost: 0, high: 0, wet: 0, judged: 0, nearWet: 0, nearLost: 0 };
  const marks = pixels.map((v, at) => (at % 4 === 3 ? 255 : v >> 2));
  /** The pixels judged: the land within `RADIUS` of the target, outside the window. */
  const mask = new Uint8Array(WIDTH * HEIGHT);
  for (let at = 0; at < WIDTH * HEIGHT; at++) {
    const [x, y] = [at % WIDTH, Math.floor(at / WIDTH)];
    const d = depths[Math.floor((y * depth.height) / HEIGHT) * depth.width + Math.floor((x * depth.width) / WIDTH)]!;
    if (d <= 1e-6) continue;
    const ray = view.ray(x, y);
    const length = Math.hypot(...ray);
    const distance = (FAR * near) / ((FAR - near) * d + near);
    const land = [0, 1, 2].map((axis) => eye[axis]! + distance * ray[axis]!);
    if (Math.hypot(land[0]! - target[0]!, land[2]! - target[2]!) > RADIUS) continue;
    const [lx, lz] = [land[0]! - window[0]!, land[2]! - window[1]!];
    if (lx > -16 && lz > -16 && lx < VOLUME + 16 && lz < VOLUME + 16) continue;
    const slack = 0.1 + distance * 1.5e-3;
    const line = lines[at]!;
    const sea = Math.abs(land[1]! - LEVEL) < slack;
    const drawn = line < distance * length + slack || sea;
    // The point the water was drawn at, or the land's
    const point = line < Infinity && !sea ? [0, 1, 2].map((axis) => eye[axis]! + (line / length) * ray[axis]!) : land;
    const truth = reference.at(point[0]!, point[2]!);
    if (!truth) continue;
    found.judged++;
    mask[at] = 1;
    if (drawn) found.wet++;
    if (drawn && !truth.wet) {
      found.falseWet++;
      marks.set([60, 120, 255], at * 4);
    } else if (drawn && point[1]! > truth.surface + 1 + slack) {
      // Water drawn a cell or more over the surface the water there has, as over a bowl filling below the lake
      found.high++;
      marks.set([255, 200, 0], at * 4);
    } else if (!drawn && truth.wet && land[1]! < truth.surface - slack) {
      found.falseDry++;
      marks.set([255, 40, 40], at * 4);
    } else if (!drawn && truth.wet && truth.surface - truth.ground > 0.25 && land[1]! < truth.surface + 3) {
      // Water a quarter cell deep or more drawn as land standing over it, as a shallow outlet coarsened away
      found.lost++;
      marks.set([255, 120, 200], at * 4);
    }
    // Within `CLOSE` cells of the edit
    if (Math.hypot(point[0]! - target[0]!, point[2]! - target[2]!) < CLOSE) {
      if (drawn && !truth.wet) found.nearWet++;
      if (!drawn && truth.wet && truth.surface - truth.ground > 0.25 && land[1]! < truth.surface + 3) found.nearLost++;
    }
  }
  return { ...found, marks, mask };
}

function crop(pixels: Uint8Array, cx: number, cy: number) {
  const [w, h] = CROP;
  const [x0, y0] = [Math.round(Math.min(Math.max(cx - w / 2, 0), WIDTH - w)), Math.round(Math.min(Math.max(cy - h / 2, 0), HEIGHT - h))];
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) out.set(pixels.subarray(((y0 + y) * WIDTH + x0) * 4, ((y0 + y) * WIDTH + x0 + w) * 4), y * w * 4);
  return out;
}

const MODES = ['normal', 'finer', 'coarser'] as const;

/** The pictures at the eye as it stands, one a mode, each with its wet judgement. */
async function shootModes(shot: Shot, reference: Reference, target: readonly number[], hold: readonly number[]) {
  const { scene } = shot;
  const out: Record<string, { pixels: Uint8Array; judged: Awaited<ReturnType<typeof wetness>> }> = {};
  for (const mode of MODES) {
    scene.showBands(mode === 'normal' ? undefined : mode);
    stand(scene, hold, target);
    scene.settle();
    for (let n = 0; n < 24; n++) {
      stand(scene, hold, target);
      await shot.run(1);
    }
    const pixels = await shot.pixels();
    out[mode] = { pixels, judged: await wetness(shot, reference, target, pixels) };
  }
  scene.showBands();
  return out;
}

async function one(kind: string, distance: number) {
  const shot = await stage(WIDTH, HEIGHT, { seeded: true });
  const { scene } = shot;
  const name = `${kind}-${distance}`;
  // INVALIDATE=none lists no faces again over the land the lays laid
  scene.faces.invalidates.land = process.env.INVALIDATE !== 'none';
  const built = await build(shot, kind);
  const { target, back, act } = built;
  const close: number = 'close' in built && built.close !== undefined ? built.close : 60;
  scene.day.hour = 12;
  if (!scene.frozen.hour) scene.freezeHour();
  // The eye near, the event, the water let run
  const near = eyeAt(target, back, close);
  for (let n = 0; n < 240; n++) {
    stand(scene, near, target);
    await shot.run(1);
  }
  await act();
  for (let n = 0; n < 900 && scene.blocks.working; n++) {
    stand(scene, near, target);
    await shot.run(1);
  }
  for (let n = 0; n < FLOW * 60; n++) {
    stand(scene, near, target);
    await shot.run(1);
  }
  if (FREEZE === 'near') scene.freezeWater();
  for (let n = 0; n < 180; n++) {
    stand(scene, near, target);
    await shot.run(1);
  }
  const reference = await referenceOf(scene);
  await shot.shoot(`${DIR}/${name}-near`);
  // Level 0 along the way out through the target, every 2 cells from 20 in: ground, and surface where wet
  const transect = Array.from({ length: 31 }, (_, k) => {
    const r = (k - 10) * 2;
    const held = reference.at(target[0]! + back[0]! * r, target[2]! + back[1]! * r);
    return held ? `${held.ground}${held.wet ? `~${held.surface.toFixed(1)}` : ''}` : '?';
  });
  note(`${name} level 0 along the way out from -20: ${transect.join(' ')}`);
  // Flying back, two cells a frame, as the owner does after blasting, and with MOVING in again,
  // keeping the frames as the eye passes each reach MOVING names
  const keep = async (named: string) => {
    const pixels = await shot.pixels();
    const [x, y] = viewOf(scene).pixelOf(target);
    savePng(`${DIR}/${kind}-${named}`, WIDTH, HEIGHT, pixels);
    savePng(`${DIR}/${kind}-${named}-crop`, CROP[0], CROP[1], crop(pixels, x, y));
  };
  const passing = async (way: string, from: number, to: number) => {
    const step = Math.sign(to - from) * 2;
    const passed = new Set<number>();
    for (let r = from; step > 0 ? r < to : r > to; r += step) {
      stand(scene, eyeAt(target, back, r), target);
      await shot.run(1);
      const mark = MOVING.find((reach) => !passed.has(reach) && (step > 0 ? r >= reach : r <= reach));
      if (mark === undefined) continue;
      passed.add(mark);
      await keep(`moving-${way}-${mark}`);
    }
  };
  await passing('out', close, distance);
  if (MOVING.length) {
    // Then the eye stops where it got to, the frames kept a second and two seconds on
    for (let n = 1; n <= 120; n++) {
      stand(scene, eyeAt(target, back, distance), target);
      await shot.run(1);
      if (n % 60 === 0) await keep(`moving-held-${n}`);
    }
    await passing('in', distance, close);
    shot.destroy();
    return;
  }
  const hold = eyeAt(target, back, distance);
  if (FREEZE === 'far') scene.freezeWater();
  for (let n = 0; n < (FREEZE === 'far' ? 240 : 120); n++) {
    stand(scene, hold, target);
    await shot.run(1);
  }
  const [px, py] = viewOf(scene).pixelOf(target);
  // Each level's words along the same way, as they stand at the eye held far
  const maps = await scene.terrain.maps.read();
  for (let level = 1; level < 5; level++) {
    const side = 1 << level;
    const origin = scene.terrain.origins[level]!;
    const words = Array.from({ length: 31 }, (_, k) => {
      const r = (k - 10) * 2;
      const [cx, cz] = [
        Math.floor((target[0]! + back[0]! * r - origin.x) / side),
        Math.floor((target[2]! + back[1]! * r - origin.y) / side),
      ];
      if (cx < 0 || cz < 0 || cx >= SPAN || cz >= SPAN) return '?';
      const at = (level * SPAN + cz) * SPAN + cx;
      const water = maps[WATERS + at]!;
      return `${maps[at]! & 0x7ff}${water & 3 ? `${(water & 3) === 1 ? 's' : '~'}${((water >>> 10) / 1024).toFixed(1)}` : ''}`;
    });
    note(`${name} level ${level} along the way out from -20: ${words.join(' ')}`);
  }
  const before = await shootModes(shot, reference, target, hold);
  // The same again, untouched, for what the frames change alone
  const again = await shootModes(shot, reference, target, hold);
  const after = RELIST ? (scene.relist(), await shot.run(2), await shootModes(shot, reference, target, hold)) : undefined;
  for (const mode of MODES) {
    const [b, a] = [before[mode]!, after?.[mode]];
    savePng(`${DIR}/${name}-${mode}`, WIDTH, HEIGHT, b.pixels);
    savePng(`${DIR}/${name}-${mode}-crop`, CROP[0], CROP[1], crop(b.pixels, px, py));
    savePng(`${DIR}/${name}-${mode}-wet`, WIDTH, HEIGHT, b.judged.marks);
    savePng(`${DIR}/${name}-${mode}-wet-crop`, CROP[0], CROP[1], crop(b.judged.marks, px, py));
    const mask = b.judged.mask;
    const noise = changeOf(b.pixels, again[mode]!.pixels, undefined, mask);
    const judged = (j: typeof b.judged) =>
      `wet ${j.wet}/${j.judged} false-wet ${j.falseWet} false-dry ${j.falseDry} lost ${j.lost} high ${j.high}, within ${CLOSE}: false-wet ${j.nearWet} lost ${j.nearLost}`;
    let line = `${name} ${mode}: ${judged(b.judged)}; about the bank, repeat changes ${(noise.share * 100).toFixed(2)}%`;
    if (a) {
      const marks = new Uint8Array(b.pixels.length);
      const relisted = changeOf(again[mode]!.pixels, a.pixels, marks, mask);
      savePng(`${DIR}/${name}-${mode}-relisted`, WIDTH, HEIGHT, a.pixels);
      savePng(`${DIR}/${name}-${mode}-relisted-crop`, CROP[0], CROP[1], crop(a.pixels, px, py));
      savePng(`${DIR}/${name}-${mode}-relist-diff`, WIDTH, HEIGHT, marked(again[mode]!.pixels, marks));
      savePng(`${DIR}/${name}-${mode}-relist-diff-crop`, CROP[0], CROP[1], crop(marked(again[mode]!.pixels, marks), px, py));
      savePng(`${DIR}/${name}-${mode}-wet-relisted-crop`, CROP[0], CROP[1], crop(a.judged.marks, px, py));
      line += `; relist changes ${(relisted.share * 100).toFixed(2)}% (${Math.round(relisted.share * b.judged.judged)} px), after: ${judged(a.judged)}`;
    }
    note(line);
  }
  note(
    `${name}: target ${target.map((v) => v.toFixed(1)).join(',')} at px ${px.toFixed(0)},${py.toFixed(0)}; ${scene.doing().streaming}; lost ${(await scene.sea.runs()).lost}; ${JSON.stringify(scene.stats().faces ?? {})}`,
  );
  shot.destroy();
}

it('shows how far banks stand after a blast, as listed and listed again', async () => {
  mkdirSync(outputPath(DIR), { recursive: true });
  note(`# ${LABEL} ${new Date().toISOString()} ${WIDTH}x${HEIGHT} flow ${FLOW} s`);
  for (const kind of SCENES) for (const distance of DISTANCES) await one(kind, distance);
}, 3_600_000);
