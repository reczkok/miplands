import { frames } from '@typegpu/kit';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import type { TgpuRoot } from 'typegpu';
import { PATTERNS } from '../src/faces.ts';
import { EYE, facing, type Player } from '../src/player.ts';
import { createScene, type Loam, type Options } from '../src/scene.ts';

/** Writes RGBA bytes as a PNG under `shots/`. */
export function savePng(name: string, width: number, height: number, pixels: Uint8Array) {
  const png = new PNG({ width, height });
  png.data.set(pixels);
  mkdirSync('shots', { recursive: true });
  writeFileSync(`shots/${name}.png`, PNG.sync.write(png));
}

/**
 * The share of pixels whose colour differs by more than `threshold` in a channel between two
 * pictures. Marks each in the red channel of `marked`, if given.
 */
export function changedShare(before: Uint8Array, after: Uint8Array, threshold = 6, marked?: Uint8Array) {
  let changed = 0;
  for (let at = 0; at < before.length; at += 4) {
    if (Math.max(...[0, 1, 2].map((c) => Math.abs(before[at + c]! - after[at + c]!))) > threshold) {
      changed++;
      if (marked) marked[at] = 255;
    }
  }
  return changed / (before.length / 4);
}

/** A picture darkened, with the pixels `marks` has red in red, as `changedShare` marks them. */
export const marked = (pixels: Uint8Array, marks: Uint8Array) =>
  pixels.map((v, at) => (at % 4 === 3 ? 255 : Math.max(marks[at]!, v >> 2)));

/**
 * The share of pixels that flicker over three pictures: brighter then darker, or darker then
 * brighter, by more than `threshold` in their summed channels each time. An edge that moves on
 * changes a pixel once; one that crawls changes it back.
 */
export function flickerShare(first: Uint8Array, second: Uint8Array, third: Uint8Array, threshold = 6) {
  let flickered = 0;
  for (let at = 0; at < first.length; at += 4) {
    const [a, b, c] = [first, second, third].map((p) => p[at]! + p[at + 1]! + p[at + 2]!) as [number, number, number];
    if ((b - a > threshold && b - c > threshold) || (a - b > threshold && c - b > threshold)) flickered++;
  }
  return flickered / (first.length / 4);
}

/** Puts the eye where a standing player's would be `lift` over ground at `ground`, whatever the body's height. */
export function hover(player: Player, ground: number, lift: number) {
  player.position[1] = ground + lift + EYE - (player.eye[1] - player.position[1]);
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

/**
 * Reads an `rgba16float` texture for colour no surface should make: how many pixels are not
 * finite or are negative, how many are brighter in a channel than `hot`, and the brightest.
 */
export async function badPixels(root: TgpuRoot, texture: GPUTexture, hot = 1000, marks?: Uint8Array) {
  const { device } = root;
  const { width, height } = texture;
  const stride = Math.ceil((width * 8) / 256) * 256;
  const buffer = device.createBuffer({ size: stride * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: stride }, { width, height });
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const words = new Uint16Array(buffer.getMappedRange());
  const found = { broken: 0, hot: 0, brightest: 0, where: [0, 0] };
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const at = y * (stride / 2) + x * 4;
      const most = Math.max(half(words[at]!), half(words[at + 1]!), half(words[at + 2]!));
      const least = Math.min(half(words[at]!), half(words[at + 1]!), half(words[at + 2]!));
      if (!(least >= 0) || most === Infinity) found.broken++;
      else if (most > hot) found.hot++;
      if (marks && !(most <= hot)) marks[(y * width + x) * 4 + 1] = 255;
      if (most > found.brightest && most < Infinity) Object.assign(found, { brightest: most, where: [x, y] });
    }
  }
  buffer.destroy();
  return found;
}

/** The blocks' patterns, cut from the strip in `public/`. */
function blocks() {
  const strip = PNG.sync.read(readFileSync('public/blocks.png'));
  const side = strip.width;
  return Array.from({ length: PATTERNS }, (_, layer) => ({
    width: side,
    height: side,
    pixels: new Uint8Array(strip.data.subarray(layer * side * side * 4, (layer + 1) * side * side * 4)),
  }));
}

/** A scene on dawn.node drawing into a texture, stepped by hand. */
export async function stage(width: number, height: number, options?: Options) {
  const root = await gpuRoot();
  const surface = offscreenSurface(root, { width, height, format: 'rgba8unorm' });
  const loam: Loam = await createScene(root, surface, { blocks: blocks(), ...options });
  const loop = frames.create(root, (frame) => loam.frame(frame));
  let seconds = 0;

  return {
    root,
    surface,
    loam,
    /** Runs frames `dt` seconds apart, letting the GPU finish each. */
    async run(count: number, dt = 1 / 60) {
      for (let n = 0; n < count; n++) {
        loop.run(seconds);
        seconds += dt;
        await root.device.queue.onSubmittedWorkDone();
      }
    },
    pixels: () => pixelsOf(root, surface.texture),
    async shoot(name: string) {
      savePng(name, surface.width, surface.height, await pixelsOf(root, surface.texture));
    },
    destroy() {
      loop.destroy();
      loam.destroy();
      surface.destroy();
      root.destroy();
    },
  };
}

/** Puts each Cinderknoll on the ground at a spot `ahead` cells along the view and `side` across it, those without one far off. */
export function knollsAhead(loam: Loam, x: number, z: number, ...spots: [ahead: number, side: number][]) {
  const [dx, , dz] = facing(loam.player.yaw, 0);
  loam.creatures.actors.forEach((knoll, n) => {
    const [ahead, side] = spots[n] ?? [0, 400 + n * 3];
    const [at, bt] = [Math.floor(x + dx * ahead - dz * side) + 0.5, Math.floor(z + dz * ahead + dx * side) + 0.5];
    Object.assign(knoll, { x: at, y: loam.blocks.ground(Math.floor(at), Math.floor(bt)), z: bt, angle: Math.atan2(-dz, -dx), heading: Math.atan2(-dz, -dx) });
  });
}
