import { brackenPictures, unpackBracken } from '../src/render/bracken.ts';
import { frames } from '@typegpu/kit';
import { offscreenSurface } from '@typegpu/kit/testing';
import { checkpoints } from './checkpoint.ts';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { onTestFinished } from 'vitest';
import type { TgpuRoot } from 'typegpu';
import { VOLUME } from '../src/world/cells.ts';
import { STORAGE_BUFFERS } from '../src/water/fluid.ts';
import { createScene, SPAWN, type Scene, type Options } from '../src/app/scene.ts';
import { SPAN } from '../src/terrain/terrain.ts';
import { hover, type View } from '../src/app/views.ts';
import { settled } from '../src/app/rows.ts';

const OUTPUT = fileURLToPath(new URL('../shots/generated/', import.meta.url));

export function outputPath(name: string) {
  const path = resolve(OUTPUT, name);
  if (!path.startsWith(OUTPUT)) throw new Error(`Capture path must stay in shots/generated: ${name}`);
  mkdirSync(dirname(path), { recursive: true });
  return path;
}

export function savePng(name: string, width: number, height: number, pixels: Uint8Array) {
  const png = new PNG({ width, height });
  png.data.set(pixels);
  writeFileSync(outputPath(`${name}.png`), PNG.sync.write(png));
}

/**
 * Between two pictures, over the pixels `mask` has set or over all: the share whose colour differs
 * by more than 6 in a channel, each marked in the red channel of `marks` if given, and the mean
 * change of a pixel's mean channel.
 */
export function changeOf(before: Uint8Array, after: Uint8Array, marks?: Uint8Array, mask?: Uint8Array) {
  let [changed, sum, count] = [0, 0, 0];
  for (let at = 0; at < before.length; at += 4) {
    if (mask && !mask[at / 4]) continue;
    const deltas = [0, 1, 2].map((c) => Math.abs(before[at + c]! - after[at + c]!));
    if (Math.max(...deltas) > 6) {
      changed++;
      if (marks) marks[at] = 255;
    }
    sum += (deltas[0]! + deltas[1]! + deltas[2]!) / 3;
    count++;
  }
  return { share: changed / Math.max(count, 1), mean: sum / Math.max(count, 1) };
}

/** A picture darkened, with the pixels `marks` has red in red, as `changeOf` marks them. */
export const marked = (pixels: Uint8Array, marks: Uint8Array) => pixels.map((v, at) => (at % 4 === 3 ? 255 : Math.max(marks[at]!, v >> 2)));

/**
 * The share of pixels, of those `mask` has set or of all, that flicker over three pictures:
 * brighter then darker, or darker then brighter, by more than `threshold` in their summed channels
 * each time, each marked in the green channel of `marks` if given. An edge that moves on changes a
 * pixel once; one that crawls changes it back.
 */
export function flickerShare(
  first: Uint8Array,
  second: Uint8Array,
  third: Uint8Array,
  threshold = 6,
  mask?: Uint8Array,
  marks?: Uint8Array,
) {
  let [flickered, count] = [0, 0];
  for (let at = 0; at < first.length; at += 4) {
    if (mask && !mask[at / 4]) continue;
    const [a, b, c] = [first, second, third].map((p) => p[at]! + p[at + 1]! + p[at + 2]!) as [number, number, number];
    if ((b - a > threshold && b - c > threshold) || (a - b > threshold && c - b > threshold)) {
      flickered++;
      if (marks) marks[at + 1] = 255;
    }
    count++;
  }
  return flickered / Math.max(count, 1);
}

/** Reads a texture of four bytes a pixel back from the GPU. */
export async function pixelsOf(root: TgpuRoot, texture: GPUTexture) {
  const { device } = root;
  const { width, height } = texture;
  const stride = Math.ceil((width * 4) / 256) * 256;
  const buffer = device.createBuffer({
    size: stride * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: stride }, { width, height });
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const mapped = new Uint8Array(buffer.getMappedRange());
  const pixels = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    pixels.set(mapped.subarray(y * stride, y * stride + width * 4), y * width * 4);
  }
  buffer.destroy();
  return pixels;
}

/** Reads a `depth32float` texture back from the GPU. */
export async function depthsOf(root: TgpuRoot, texture: GPUTexture) {
  const { device } = root;
  const { width, height } = texture;
  const stride = Math.ceil((width * 4) / 256) * 256;
  const buffer = device.createBuffer({ size: stride * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture, aspect: 'depth-only' }, { buffer, bytesPerRow: stride }, { width, height });
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const mapped = new Float32Array(buffer.getMappedRange());
  const depths = new Float32Array(width * height);
  for (let y = 0; y < height; y++) depths.set(mapped.subarray((y * stride) / 4, (y * stride) / 4 + width), y * width);
  buffer.destroy();
  return depths;
}

/** A half float's value. */
function half(bits: number) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 31) return fraction ? Number.NaN : sign * Infinity;
  return sign * 2 ** (exponent ? exponent - 15 : -14) * ((exponent ? 1 : 0) + fraction / 1024);
}

/** Reads an `rgba16float` texture back from the GPU, four values a pixel. */
export async function halvesOf(root: TgpuRoot, texture: GPUTexture) {
  const { device } = root;
  const { width, height } = texture;
  const stride = Math.ceil((width * 8) / 256) * 256;
  const buffer = device.createBuffer({ size: stride * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: stride }, { width, height });
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const words = new Uint16Array(buffer.getMappedRange());
  const values = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width * 4; x++) values[y * width * 4 + x] = half(words[y * (stride / 2) + x]!);
  }
  buffer.destroy();
  return values;
}

/**
 * Reads an `rgba16float` texture for colour no surface should make: how many pixels are not
 * finite or are negative, how many are brighter in a channel than `hot`, and the brightest.
 */
export async function badPixels(root: TgpuRoot, texture: GPUTexture, hot = 1000, marks?: Uint8Array) {
  const { width, height } = texture;
  const values = await halvesOf(root, texture);
  const found = { broken: 0, hot: 0, brightest: 0, where: [0, 0] };
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const at = (y * width + x) * 4;
      const most = Math.max(values[at]!, values[at + 1]!, values[at + 2]!);
      const least = Math.min(values[at]!, values[at + 1]!, values[at + 2]!);
      if (!(least >= 0) || most === Infinity) found.broken++;
      else if (most > hot) found.hot++;
      if (marks && !(most <= hot)) marks[at + 1] = 255;
      if (most > found.brightest && most < Infinity) Object.assign(found, { brightest: most, where: [x, y] });
    }
  }
  return found;
}

/** The blocks' patterns, cut from the strip in `public/`. */
function readPatterns() {
  const png = PNG.sync.read(readFileSync(new URL('../public/blocks.png', import.meta.url)));
  return brackenPictures(unpackBracken(png));
}

let patterns: ReturnType<typeof readPatterns> | undefined;

export function withoutOf(value: string | undefined): Options['without'] {
  return value?.split(',').filter((part) => part === 'twigs' || part === 'leaves');
}

const wallClock = performance.now.bind(performance);

/** Polls Dawn's Node event pump on one reusable 1 ms timer, so its callbacks never pile up in old space; returns a count of the polls. */
export function paceDawnPolls() {
  const immediate = globalThis.setImmediate;
  let pending: (() => void) | undefined;
  let timer: NodeJS.Timeout | undefined;
  let polls = 0;
  function poll() {
    const callback = pending;
    pending = undefined;
    callback?.();
  }
  function schedule(callback: (...args: unknown[]) => void, ...args: unknown[]) {
    // Dawn schedules an unnamed native callback and ignores the returned handle.
    if (
      pending ||
      args.length ||
      typeof callback !== 'function' ||
      callback.name ||
      Function.prototype.toString.call(callback) !== 'function () { [native code] }'
    ) {
      return immediate(callback, ...args);
    }
    polls++;
    pending = callback;
    if (timer) timer.refresh();
    else timer = setTimeout(poll, 1);
  }
  Object.defineProperty(globalThis, 'setImmediate', { value: schedule });
  onTestFinished(() => {
    globalThis.setImmediate = immediate;
    if (timer) clearTimeout(timer);
    if (pending) immediate(pending);
  });
  return () => polls;
}

/** Restart the random sequence and give each read of the budget clock the same increment. */
function seedStage() {
  const random = Math.random;
  const originalNow = Object.getOwnPropertyDescriptor(performance, 'now');
  onTestFinished(() => {
    Math.random = random;
    if (originalNow) Object.defineProperty(performance, 'now', originalNow);
    else Reflect.deleteProperty(performance, 'now');
  });
  let seed = 1;
  Math.random = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let now = 0;
  performance.now = () => (now += 0.05);
}

export async function stage(
  width: number,
  height: number,
  options?: Options & {
    seeded?: boolean;
    /** Runs frames at once, before what compiles behind them has. */
    early?: boolean;
    frameTiming?(began: number, recorded: number, completed: number): void;
    /** The shot's name for its checkpoints under `FAST=1`, and its test's `import.meta.url`: see `checkpoint.ts`. */
    checkpoint?: { name: string; source: string };
  },
) {
  const { seeded = process.env.SEEDED === '1', frameTiming, early = false, checkpoint, ...sceneOptions } = options ?? {};
  if (seeded) seedStage();
  // DAWN_FLAGS, `;`-separated, reaches dawn.node, such as labels for a Metal capture; BUDGET, in
  // milliseconds, is the page's `?budget=`, which times passes
  const root = await gpuRoot({
    optionalFeatures: process.env.BUDGET ? ['timestamp-query'] : [],
    // The farthest Water step binds a storage buffer past the 8 a stage the default allows, as the page asks for
    ...(STORAGE_BUFFERS > 8 ? { limits: { maxStorageBuffersPerShaderStage: STORAGE_BUFFERS } } : {}),
    ...(process.env.DAWN_FLAGS ? { dawn: process.env.DAWN_FLAGS.split(';') } : {}),
  });
  const kept = process.env.FAST === '1' && checkpoint ? checkpoints(root, checkpoint.name, checkpoint.source) : undefined;
  const surface = offscreenSurface(root, { width, height, format: 'rgba8unorm' });
  // UPSCALE draws the world that many times smaller per side than the preset says, to time a size;
  // RESOLVE and WORLD, in percent, are the page's `?resolve=` and `?world=`
  const sized = {
    ...(process.env.UPSCALE ? { upscale: Number(process.env.UPSCALE) } : {}),
    ...(process.env.RESOLVE ? { resolved: Number(process.env.RESOLVE) / 100 } : {}),
    ...(process.env.WORLD ? { world: Number(process.env.WORLD) / 100 } : {}),
    ...(process.env.BUDGET ? { budget: Number(process.env.BUDGET) } : {}),
  };
  const scene: Scene = await createScene(root, surface, { blocks: (patterns ??= readPatterns()), ...sceneOptions, ...sized });
  // What compiles behind the first frames, compiled before them here, so a shot's frames are the game's once it has
  if (!early) await settled(scene.rows);
  const loop = frames.create(root, (frame) => scene.frame(frame));
  let seconds = 0;

  return {
    root,
    surface,
    scene,
    /** Runs frames `dt` seconds apart, letting the GPU finish each. */
    async run(count: number, dt = 1 / 60) {
      kept?.begin();
      for (let n = 0; n < count; n++) {
        const began = frameTiming ? wallClock() : 0;
        loop.run(seconds);
        seconds += dt;
        const recorded = frameTiming ? wallClock() : 0;
        await root.device.queue.onSubmittedWorkDone();
        frameTiming?.(began, recorded, wallClock());
      }
    },
    /** Runs one frame and returns the recording and queue-completion wall times in milliseconds. */
    async timed() {
      const began = wallClock();
      loop.run(seconds);
      seconds += 1 / 60;
      const recorded = wallClock();
      await root.device.queue.onSubmittedWorkDone();
      const completed = wallClock();
      frameTiming?.(began, recorded, completed);
      return [recorded - began, completed - recorded] as const;
    },
    /** Runs `count` frames back to back, the GPU kept busy, and returns the milliseconds each took on average, start to the last one's completion. */
    async busy(count: number) {
      const began = wallClock();
      for (let n = 0; n < count; n++) {
        loop.run(seconds);
        seconds += 1 / 60;
      }
      await root.device.queue.onSubmittedWorkDone();
      return (wallClock() - began) / count;
    },
    pixels: () => (kept ? kept.real(() => pixelsOf(root, surface.texture)) : pixelsOf(root, surface.texture)),
    /** Before the frames of a picture the shot saves; see `checkpoint.ts`. */
    mark: () => kept?.mark(),
    /** Once that picture is read. */
    release: () => kept?.release(),
    async shoot(name: string) {
      savePng(name, surface.width, surface.height, await pixelsOf(root, surface.texture));
    },
    /** Frees the stage; with a checkpoint, once its recording is kept. */
    destroy() {
      const free = () => {
        loop.destroy();
        scene.destroy();
        surface.destroy();
        root.destroy();
      };
      if (!kept) return free();
      return kept.finish().then(free);
    },
  };
}

/** A stage whose land around the player has reached the CPU, with the player on the land where it starts and the water asleep. */
export async function landed(width: number, height: number, options?: Parameters<typeof stage>[2]) {
  const shot = await stage(width, height, options);
  const { blocks, terrain } = shot.scene;
  // The volume holds the middle of level 0's map, which follows the player
  const held = () => {
    const [x, z] = [terrain.origins[0]!.x + (SPAN - VOLUME) / 2, terrain.origins[0]!.y + (SPAN - VOLUME) / 2];
    return blocks.ready && blocks.holds(x, z) && blocks.holds(x + VOLUME - 1, z + VOLUME - 1);
  };
  for (let n = 0; n < 40 && !held(); n++) await shot.run(1);
  for (let n = 0; n < 300 && shot.scene.fluid.pooled.awake > 0; n++) await shot.run(1);
  await shot.run(2);
  return shot;
}

/**
 * A spot of deep open sea, about 7 km west of spawn, with the sea all about it for 280 cells: the
 * sea refills what is dug there, where the spawn lake holds only its own water.
 */
export const OPEN_SEA = [-2756, -5729] as const;

/** Flies the player `lift` over the ground at `x, z` and waits for the window there to settle. */
export async function moveTo(shot: Awaited<ReturnType<typeof stage>>, [x, z]: readonly [number, number], lift: number) {
  const { blocks, fluid, player, terrain } = shot.scene;
  if (!player.flying) player.toggleFlying();
  player.velocity.fill(0);
  player.position.splice(0, 3, x + 0.5, 120, z + 0.5);
  for (let n = 0; n < 300 && !(blocks.ready && blocks.holds(x, z)); n++) await shot.run(1);
  player.position[1] = (terrain.landAt(x, z) ?? blocks.ground(x, z)) + lift;
  for (let n = 0; n < 600 && fluid.pooled.awake > 0; n++) await shot.run(1);
  await shot.run(2);
}

/** Stands the player where `view` says, runs its `before` and lets the picture settle. */
export async function place(shot: Awaited<ReturnType<typeof stage>>, view: View) {
  const { scene } = shot;
  const { player, blocks } = scene;
  scene.day.hour = view.hour;
  const [x, z] = (view.at ?? [SPAWN.position[0], SPAWN.position[2]]).map(Math.floor) as [number, number];
  if (!player.flying) player.toggleFlying();
  // A path that moved the player leaves its velocity, which would carry the eye off the view
  player.velocity.fill(0);
  player.position.splice(0, 3, x + 0.5, 100, z + 0.5);
  player.face(view.yaw ?? SPAWN.yaw, view.pitch ?? SPAWN.pitch);
  for (let n = 0; n < 150 && !(blocks.ready && blocks.ground(x, z) > 0); n++) await shot.run(1);
  // The scene sets the player on the ground in the frame after the land arrives
  await shot.run(1);
  const ground = blocks.ground(x, z);
  hover(player, ground, view.height === undefined ? (view.lift ?? 0) : Math.max(2, view.height - ground));
  view.before?.(scene, x, ground - 1, z);
  await shot.run(Math.round((view.wait ?? 0.2) * 30), 1 / 30);
  scene.settle();
  await shot.run(40, 1 / 60);
  // Particles near the eye, such as the rush of a wisp caught on arrival, die out before the
  // picture, the eye held where it stands
  const placed = [...player.position];
  await shot.run(120, 1 / 60);
  player.position.splice(0, 3, ...placed);
}
