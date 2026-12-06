import { frames } from '@typegpu/kit';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { it } from 'vitest';
import { brackenPictures, unpackBracken } from '../../src/render/bracken.ts';
import { Kind, SEA } from '../../src/world/cells.ts';
import { STORAGE_BUFFERS } from '../../src/water/fluid.ts';
import { settled } from '../../src/app/rows.ts';
import { createScene, FOV, QUALITY, SPAWN, type Options } from '../../src/app/scene.ts';
import { fallsBench } from '../bench.ts';
import { depthsOf, halvesOf, pixelsOf, stage } from '../shoot.ts';

/**
 * The coverage design's visibility checks (dive ③, DETAIL §7), one per `CHECK=`: `smoke` (7.1), `bands`
 * (7.2), `falls` (7.3), `froxels` (7.4) and `dither` (7.5). Each writes full pictures and 1:1 crops,
 * and a `<check>-<TAG>.json` of its numbers, to `OUT` (the session's `step1/`). `TAG=` names a variant
 * run, such as one with a debug patch applied to the source.
 */
const OUT = process.env.OUT ?? new URL('../../../sessions/coverage/step1/', import.meta.url).pathname;
const TAG = process.env.TAG ?? 'shipped';
const CHECK = process.env.CHECK ?? 'smoke';

mkdirSync(OUT, { recursive: true });

function save(name: string, width: number, height: number, rgba: Uint8Array) {
  const png = new PNG({ width, height });
  png.data.set(rgba);
  writeFileSync(`${OUT}${name}.png`, PNG.sync.write(png));
}

function crop(rgba: Uint8Array, width: number, x: number, y: number, w: number, h: number) {
  const out = new Uint8Array(w * h * 4);
  for (let row = 0; row < h; row++) out.set(rgba.subarray(((y + row) * width + x) * 4, ((y + row) * width + x + w) * 4), row * w * 4);
  return out;
}

/** An `rgba16float` picture shown as 8-bit: Reinhard, then gamma. */
function toned(values: Float32Array, width: number, height: number) {
  const out = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    for (let c = 0; c < 3; c++) {
      const v = Math.max(0, values[i * 4 + c]!);
      out[i * 4 + c] = Math.round(255 * (v / (1 + v)) ** (1 / 2.2));
    }
    out[i * 4 + 3] = 255;
  }
  return out;
}

function note(numbers: unknown) {
  writeFileSync(`${OUT}${CHECK}-${TAG}.json`, JSON.stringify(numbers, null, 2));
}

it(`runs the coverage check ${CHECK}`, { timeout: 1_800_000 }, async () => {
  if (CHECK === 'smoke') await smoke();
  else if (CHECK === 'bands') await bands();
  else if (CHECK === 'falls') await falls();
  else if (CHECK === 'froxels') await froxels();
  else if (CHECK === 'dither') await dither();
  else throw new Error(`No check ${CHECK}`);
});

/**
 * 7.1: a big charge's plume against the sky across the right edge, the world drawn at Medium's
 * fast-flight share so the reduced plume's active extent is smaller than its texture.
 */
async function smoke() {
  const [W, H] = [Number(process.env.WIDTH ?? 1600), Number(process.env.HEIGHT ?? 900)];
  const shot = await stage(W, H, { ...QUALITY.medium, aim: false, seeded: true });
  const { scene, root } = shot;
  const { player, blocks, terrain, screen } = scene;
  const groundAt = (x: number, z: number) => (blocks.holds(Math.floor(x), Math.floor(z)) ? blocks.ground(Math.floor(x), Math.floor(z)) : (terrain.heightAt(x, z) ?? 0));
  const pin = (eye: readonly number[]) => player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
  const half = Math.atan(Math.tan(FOV / 2) * (W / H));
  const lookAt = (target: readonly number[], aside: number) => {
    const eye = player.eye;
    const [dx, dy, dz] = [target[0]! - eye[0], target[1]! - eye[1], target[2]! - eye[2]];
    player.face(Math.atan2(-dx, -dz) + aside, Math.atan2(dy, Math.hypot(dx, dz)));
  };
  scene.day.hour = 12;
  scene.freezeHour();
  player.toggleFlying();
  const [sx, , sz] = SPAWN.position;
  const target = [Math.floor(sx) + 12.5, 0, Math.floor(sz) + 6.5];
  const ASIDE = Number(process.env.ASIDE ?? -0.05);
  const [DIST, UP, LIFT] = [Number(process.env.DIST ?? 220), Number(process.env.UP ?? 25), Number(process.env.LIFT ?? 60)];
  const eye = [target[0]! - 0.8 * DIST, 0, target[2]! - 0.6 * DIST];
  pin([eye[0]!, groundAt(eye[0]!, eye[2]!) + 30, eye[2]!]);
  for (let n = 0; n < 400 && !(blocks.ready && blocks.holds(Math.floor(eye[0]!), Math.floor(eye[2]!))); n++) await shot.run(1, 1 / 30);
  await shot.run(30, 1 / 30);
  target[1] = groundAt(target[0]!, target[2]!);
  eye[1] = groundAt(eye[0]!, eye[2]!) + UP;
  // Held still at fast-flight speed, so Medium draws the world at its fast share
  player.update = () => {};
  player.velocity.splice(0, 3, 350, 0, 0);
  pin(eye);
  lookAt([target[0]!, target[1]! + LIFT, target[2]!], half + ASIDE);
  await shot.run(60, 1 / 30);
  const region = { ...screen.regions.hdr };
  const reduced = { ...screen.regions.puffs };
  const alloc = [root.unwrap(screen.textures.hdr).width, root.unwrap(screen.textures.hdr).height];
  // Dropped from high enough to burst as it lands
  pin([target[0]!, target[1]! + 45, target[2]!]);
  player.face(player.yaw, -Math.PI / 2 + 0.01);
  scene.use('big');
  const numbers: Record<string, unknown> = { size: [W, H], region, reduced, alloc, mod4: [region.width % 4, region.height % 4] };
  for (let n = 1; n <= 300; n++) {
    pin(eye);
    lookAt([target[0]!, target[1]! + LIFT, target[2]!], half + ASIDE);
    await shot.run(1, 1 / 30);
    if (n % 30 !== 0) continue;
    numbers[`plumy${n}`] = scene.effects.plumy;
    const final = await shot.pixels();
    save(`smoke-${TAG}-${n}`, W, H, final);
    save(`smoke-${TAG}-${n}-edge`, 96, H, crop(final, W, W - 96, 0, 96, H));
    const lit = root.unwrap(screen.textures.lit);
    const litPicture = toned(await halvesOf(root, lit), lit.width, lit.height);
    const puffs = root.unwrap(screen.textures.puffs);
    const puffValues = await halvesOf(root, puffs);
    const alpha = new Uint8Array(puffs.width * puffs.height * 4);
    for (let i = 0; i < puffs.width * puffs.height; i++) alpha.set([Math.min(255, puffValues[i * 4 + 3]! * 255), 0, i % puffs.width < reduced.width && Math.floor(i / puffs.width) < reduced.height ? 60 : 0, 255], i * 4);
    save(`smoke-${TAG}-${n}-puffs`, puffs.width, puffs.height, alpha);
    save(`smoke-${TAG}-${n}-lit-edge`, 48, region.height, crop(litPicture, lit.width, region.width - 48, 0, 48, region.height));
  }
  note(numbers);
  shot.destroy();
}

/**
 * 7.2: the cloud land shadow's bands after the boot at noon, as frames 1 to 128 show it, and after
 * the hour skips from dawn to noon with the land long loaded.
 */
async function bands() {
  const [W, H] = [1280, 720];
  const shot = await stage(W, H, { ...QUALITY.medium, aim: false, seeded: true });
  const { scene, root } = shot;
  const { player, blocks, screen } = scene;
  player.toggleFlying();
  scene.day.hour = 12;
  scene.freezeHour();
  const [sx, , sz] = SPAWN.position;
  const hold = () => {
    player.velocity.fill(0);
    player.position.splice(0, 3, sx, Number(process.env.HIGH ?? 250), sz);
    player.face(0.35, Number(process.env.PITCH ?? -0.9));
  };
  const hdr = root.unwrap(screen.textures.hdr);
  /** The land before TAA and exposure, which only its lighting changes from frame to frame at a still eye. */
  const land = async () => toned(await halvesOf(root, hdr), hdr.width, hdr.height);
  const numbers: Record<string, unknown> = { hdr: [hdr.width, hdr.height] };
  const keep = [1, 8, 16, 32, 48, 64, 96, 128];
  /** Runs 128 frames at the still eye, keeping the pictures before TAA at `keep`. */
  const watch = async (name: string) => {
    const kept: Record<number, Uint8Array> = {};
    for (let n = 1; n <= 128; n++) {
      hold();
      await shot.run(1);
      if (blocks.ready && numbers[`${name}ReadyAt`] === undefined) numbers[`${name}ReadyAt`] = n;
      if (keep.includes(n)) kept[n] = await land();
      if (n === 1 || n === 32 || n === 128) save(`bands-${name}-${TAG}-${n}-final`, W, H, await shot.pixels());
    }
    for (const n of keep) save(`bands-${name}-${TAG}-${n}`, hdr.width, hdr.height, kept[n]!);
    numbers[`${name}Diffs`] = Object.fromEntries(keep.map((n) => [n, changed(kept[n]!, kept[128]!)]));
    numbers[`${name}Blurred`] = Object.fromEntries(keep.map((n) => [n, blurredChange(kept[n]!, kept[128]!, hdr.width, hdr.height)]));
    for (const n of [1, 16, 32, 48]) save(`bands-${name}-${TAG}-${n}-diff`, hdr.width, hdr.height, diffPicture(kept[n]!, kept[128]!));
  };
  await watch('boot');
  // The evening the page loads at, long enough for every band to bake at its low sun, then a jump to noon
  scene.day.hour = 17.6;
  for (let n = 0; n < 200; n++) {
    hold();
    await shot.run(1);
  }
  scene.day.hour = 12;
  await watch('skip');
  note(numbers);
  shot.destroy();
}

/** Between two pictures box-filtered 8 × 8, so jittered edges average out: the share of blocks whose mean luminance differs by more than 4, and the mean change. */
function blurredChange(a: Uint8Array, b: Uint8Array, width: number, height: number) {
  let [count, sum, blocks] = [0, 0, 0];
  for (let y = 0; y + 8 <= height; y += 8) {
    for (let x = 0; x + 8 <= width; x += 8) {
      let delta = 0;
      for (let yy = y; yy < y + 8; yy++) for (let xx = x; xx < x + 8; xx++) for (let c = 0; c < 3; c++) delta += a[(yy * width + xx) * 4 + c]! - b[(yy * width + xx) * 4 + c]!;
      delta = Math.abs(delta) / 192;
      if (delta > 4) count++;
      sum += delta;
      blocks++;
    }
  }
  return { share: +(count / blocks).toFixed(4), mean: +(sum / blocks).toFixed(3) };
}

/** Between two pictures, the share of pixels whose colour differs by more than 6 in a channel, and the mean change. */
function changed(a: Uint8Array, b: Uint8Array) {
  let [count, sum] = [0, 0];
  for (let at = 0; at < a.length; at += 4) {
    const d = Math.max(...[0, 1, 2].map((c) => Math.abs(a[at + c]! - b[at + c]!)));
    if (d > 6) count++;
    sum += d;
  }
  return { share: +(count / (a.length / 4)).toFixed(4), mean: +(sum / (a.length / 4)).toFixed(3) };
}

/** Where two pictures differ, amplified four times, over the first darkened. */
function diffPicture(a: Uint8Array, b: Uint8Array) {
  const out = new Uint8Array(a.length);
  for (let at = 0; at < a.length; at += 4) {
    const d = Math.max(...[0, 1, 2].map((c) => Math.abs(a[at + c]! - b[at + c]!)));
    out[at] = Math.min(255, d * 4 + (a[at]! >> 2));
    out[at + 1] = a[at + 1]! >> 2;
    out[at + 2] = a[at + 2]! >> 2;
    out[at + 3] = 255;
  }
  return out;
}

/**
 * 7.3: two thin falls off overhanging shelves, 3 and 6 cells from the eye, the nearer covering
 * half the farther, at noon, seeded, so a variant with a debug cutout runs the same frames.
 */
async function falls() {
  const [W, H] = [1280, 720];
  const shot = await stage(W, H, process.env.PLAIN ? { upscale: 1, smooth: false, seeded: true } : { ...QUALITY.high, aim: false, seeded: true });
  const { scene, root } = shot;
  const { player, blocks, screen, fluid } = scene;
  scene.day.hour = 12;
  scene.freezeHour();
  const [sx, , sz] = SPAWN.position;
  player.toggleFlying();
  player.position.splice(0, 3, sx, 120, sz);
  for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
  const [x, z] = [Math.floor(sx) - 16, Math.floor(sz) - 40];
  const size = [26, 14];
  let f = 0;
  for (let dz = 0; dz < size[1]!; dz++) for (let dx = 0; dx < size[0]!; dx++) f = Math.max(f, blocks.ground(x + dx, z + dz));
  // Above the sea, which takes what pours onto a column at its level
  f = Math.max(f, SEA + 4);
  const cells: [number, number, number, number][] = [];
  const set = (cx: number, y: number, cz: number, kind: number) => cells.push([x + cx, y, z + cz, kind]);
  for (let dz = 0; dz < size[1]!; dz++) {
    for (let dx = 0; dx < size[0]!; dx++) {
      for (let y = blocks.ground(x + dx, z + dz); y < f; y++) set(dx, y, dz, Kind.stone);
      for (let y = f; y < f + 16; y++) if (blocks.solid(x + dx, y, z + dz)) set(dx, y, dz, Kind.air);
    }
  }
  /** A shelf whose top is `top`, its basin walled at the back and sides, open to the eye at `front`. */
  const shelf = (x0: number, x1: number, front: number, back: number, top: number) => {
    for (let cz = front; cz < back; cz++) for (let cx = x0; cx < x1; cx++) set(cx, top - 1, cz, Kind.stone);
    for (let cx = x0; cx < x1; cx++) set(cx, top, back - 1, Kind.stone);
    for (let cz = front; cz < back; cz++) {
      set(x0, top, cz, Kind.stone);
      set(x1 - 1, top, cz, Kind.stone);
    }
  };
  shelf(6, 14, 3, 6, f + 6);
  shelf(10, 20, 6, 9, f + 8);
  const poured: { readonly state: unknown }[] = [];
  if (process.env.BENCH === 'falls') fallsBench(blocks, fluid, x, z);
  else {
    blocks.place(cells, {
      after: () => {
        for (const [px, pz, y] of [[x + 10, z + 4.5, f + 7], [x + 15, z + 7.5, f + 9], [x + 3, z + 11, undefined]] as const) {
          const stream = fluid.stream(px, pz, { water: Number(process.env.WATER ?? 2), reach: Number(process.env.REACH ?? 0.5), seconds: 1e6, ...(y === undefined ? {} : { y }) });
          if (stream) poured.push(stream);
        }
      },
    });
  }
  const timeline: unknown[] = [];
  for (let n = 0; n < 40; n++) {
    player.velocity.fill(0);
    player.position.splice(0, 3, x + 12, f + 20, z + 4);
    await shot.run(30);
    if (n % 8 === 0) timeline.push({ n, poured: poured.map((pour) => pour.state), awake: fluid.awakeCount, pooled: fluid.pooled.awake, wet: blocks.wet(x + 10, f + 6, z + 4) });
  }
  const eye = [x + 12, f + 2.5, z + 0.2];
  const numbers: Record<string, unknown> = { floor: f, corner: [x, z] };
  const lit = root.unwrap(screen.textures.lit);
  for (const [name, pitch, aside, back] of [['feet', -0.45, 0, 0], ['back', -0.22, 0.1, 3], ['above', -1.2, 0, 0]] as const) {
    const at = name === 'above' ? [x + 12, f + 18, z - 2] : [eye[0]!, eye[1]!, eye[2]! - back];
    for (let n = 0; n < 30; n++) {
      player.velocity.fill(0);
      player.position.splice(0, 3, at[0]!, at[1]! - player.eyeHeight, at[2]!);
      player.face(Math.PI + aside, pitch);
      await shot.run(1);
    }
    const final = await shot.pixels();
    save(`falls-${TAG}-${name}`, W, H, final);
    save(`falls-${TAG}-${name}-lit`, lit.width, lit.height, toned(await halvesOf(root, lit), lit.width, lit.height));
  }
  numbers.timeline = timeline;
  note(numbers);
  shot.destroy();
}

/**
 * 7.4: the air's froxels from the first frame at a still eye, and after the hour skips from dawn to
 * noon: the mean added light and woods' transmission against the volume warm.
 */
async function froxels() {
  const [W, H] = [1280, 720];
  const root = await gpuRoot(STORAGE_BUFFERS > 8 ? { limits: { maxStorageBuffersPerShaderStage: STORAGE_BUFFERS } } : {});
  let volume: GPUTexture | undefined;
  const createTexture = root.device.createTexture.bind(root.device);
  root.device.createTexture = (descriptor) => {
    const texture = createTexture(descriptor);
    const size = descriptor.size as number[];
    if (descriptor.dimension === '3d' && descriptor.format === 'rgba16float' && size[0] === 160 && size[1] === 90 && size[2] === 152 && (descriptor.usage & GPUTextureUsage.STORAGE_BINDING)) volume = texture;
    return texture;
  };
  const surface = offscreenSurface(root, { width: W, height: H, format: 'rgba8unorm' });
  const png = PNG.sync.read(readFileSync(new URL('../../public/blocks.png', import.meta.url)));
  const options: Options = { ...QUALITY.high, aim: false, blocks: brackenPictures(unpackBracken(png)) };
  const scene = await createScene(root, surface, options);
  await settled(scene.rows);
  const loop = frames.create(root, (frame) => scene.frame(frame));
  let seconds = 0;
  const run = async () => {
    loop.run(seconds);
    seconds += 1 / 60;
    await root.device.queue.onSubmittedWorkDone();
  };
  /** The mean added light of the farthest slice, and the woods' transmission over the slices before it. */
  const mean = async () => {
    const [w, h, l] = [160, 90, 152];
    const buffer = root.device.createBuffer({ size: w * 8 * h * l, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = root.device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: volume! }, { buffer, bytesPerRow: w * 8, rowsPerImage: h }, [w, h, l]);
    root.device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const halves = new Uint16Array(buffer.getMappedRange());
    const value = (bits: number) => {
      const exponent = (bits >> 10) & 0x1f;
      const fraction = bits & 0x3ff;
      return (bits & 0x8000 ? -1 : 1) * 2 ** (exponent ? exponent - 15 : -14) * ((exponent ? 1 : 0) + fraction / 1024);
    };
    let [added, woods, near] = [0, 0, 0];
    for (let at = 0; at < w * h; at++) {
      const far = ((l - 1) * w * h + at) * 4;
      added += (value(halves[far]!) + value(halves[far + 1]!) + value(halves[far + 2]!)) / 3;
      const mid = (40 * w * h + at) * 4;
      near += (value(halves[mid]!) + value(halves[mid + 1]!) + value(halves[mid + 2]!)) / 3;
      woods += value(halves[(100 * w * h + at) * 4 + 3]!);
    }
    buffer.destroy();
    return { added: added / (w * h), near: near / (w * h), woods: woods / (w * h) };
  };
  const { player } = scene;
  player.toggleFlying();
  scene.day.hour = 12;
  scene.freezeHour();
  const [sx, , sz] = SPAWN.position;
  const hold = () => {
    player.velocity.fill(0);
    player.position.splice(0, 3, sx, 75, sz);
    player.face(SPAWN.yaw, -0.08);
  };
  const keep = [1, 2, 3, 5, 10, 22, 30, 60, 300];
  const boot: Record<number, { added: number; near: number; woods: number }> = {};
  const shots: Record<number, Uint8Array> = {};
  for (let n = 1; n <= 300; n++) {
    hold();
    await run();
    if (keep.includes(n)) {
      boot[n] = await mean();
      shots[n] = await pixelsOf(root, surface.texture);
    }
  }
  for (const n of [1, 3, 10, 30, 300]) save(`froxels-boot-${TAG}-${n}`, W, H, shots[n]!);
  // Dawn, then the skip to noon at the same still eye
  scene.day.hour = 5.8;
  for (let n = 0; n < 120; n++) {
    hold();
    await run();
  }
  scene.day.hour = 12;
  const skip: Record<number, { added: number; near: number; woods: number }> = {};
  const after: Record<number, Uint8Array> = {};
  for (let n = 1; n <= 300; n++) {
    hold();
    await run();
    if (keep.includes(n)) {
      skip[n] = await mean();
      after[n] = await pixelsOf(root, surface.texture);
    }
  }
  for (const n of [1, 3, 10, 30, 300]) save(`froxels-skip-${TAG}-${n}`, W, H, after[n]!);
  note({
    boot,
    skip,
    bootDiffs: Object.fromEntries(keep.map((n) => [n, changed(shots[n]!, shots[300]!)])),
    skipDiffs: Object.fromEntries(keep.map((n) => [n, changed(after[n]!, after[300]!)])),
  });
  loop.destroy();
  scene.destroy();
  surface.destroy();
  root.destroy();
}

/**
 * 7.5: pre-TAA coverage at a still eye where the coverage flight's worst frame was (flight low,
 * frame 589): 64 frames with the dither phase running, then 64 with it frozen (TAA off).
 */
async function dither() {
  const [W, H] = [960, 540];
  const shot = await stage(W, H, { coverage: true });
  const { scene, root } = shot;
  const { player } = scene;
  const { textures } = scene.screen;
  const depth = root.unwrap(textures.depth);
  const [w, h] = [depth.width, depth.height];
  const ground = (x: number, z: number) => scene.terrain.surfaceAt(x, z)?.height ?? 40;
  player.toggleFlying();
  const [x0, z0] = [3851.5, -2735.5];
  player.position.splice(0, 3, x0, 100, z0);
  for (let n = 0; n < 150 && !(scene.blocks.ready && scene.blocks.ground(3851, -2736) > 0); n++) await shot.run(1);
  await shot.run(30, 1 / 30);
  const pose = (n: number) => {
    const x = x0 + 8 * (n <= 400 ? n : 800 - n);
    player.position.splice(0, 3, x, ground(x, z0) + 30, z0);
    player.face(-Math.PI / 2 + (n > 400 ? Math.PI : 0), -0.2);
  };
  for (let n = 0; n <= 589; n++) {
    pose(n);
    await shot.run(1, 0);
  }
  /** Per pixel, how many of `count` frames left it with land that every level dropped. */
  const neitherOver = async (count: number) => {
    const times = new Uint16Array(w * h);
    const perFrame: number[] = [];
    for (let k = 0; k < count; k++) {
      pose(589);
      await shot.run(1, 0);
      const mins = await halvesOf(root, root.unwrap(textures.probeMin!));
      let neither = 0;
      for (let i = 0; i < w * h; i++) {
        if (mins[i * 4]! > 0 && mins[i * 4 + 1]! === 0 && mins[i * 4 + 2]! < mins[i * 4]!) {
          times[i]!++;
          neither++;
        }
      }
      perFrame.push(neither);
    }
    return { times, perFrame };
  };
  const running = await neitherOver(64);
  const hdr = root.unwrap(textures.hdr);
  const picture = toned(await halvesOf(root, hdr), hdr.width, hdr.height);
  const final = await shot.pixels();
  const depths = await depthsOf(root, depth);
  scene.toggleSmooth();
  const frozen = await neitherOver(64);
  scene.toggleSmooth();
  const persistent: number[] = [];
  let ever = 0;
  for (let i = 0; i < w * h; i++) {
    if (running.times[i] === 64) persistent.push(i);
    if (running.times[i]! > 0) ever++;
  }
  // The pre-TAA picture, every pixel some phase left empty marked: yellow by how often, magenta in all 64
  const marked = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const t = running.times[i]!;
    const at = i * 4;
    if (t === 64) marked.set([255, 0, 255, 255], at);
    else if (t > 0) marked.set([255, 255, Math.round(255 * (1 - t / 64)), 255], at);
    else marked.set([picture[at]! >> 1, picture[at + 1]! >> 1, picture[at + 2]! >> 1, 255], at);
  }
  // The densest 128 × 96 window of pixels some phase left empty, for the 1:1 crops
  let best = { x: 0, y: 0, count: -1 };
  for (let y = 0; y + 96 <= h; y += 8) {
    for (let x = 0; x + 128 <= w; x += 8) {
      let count = 0;
      for (let yy = y; yy < y + 96; yy += 2) for (let xx = x; xx < x + 128; xx += 2) count += running.times[yy * w + xx]! > 0 ? 1 : 0;
      if (count > best.count) best = { x, y, count };
    }
  }
  save(`dither-${TAG}-hdr`, w, h, picture);
  save(`dither-${TAG}-marked`, w, h, marked);
  save(`dither-${TAG}-final`, W, H, final);
  save(`dither-${TAG}-hdr-crop`, 128, 96, crop(picture, w, best.x, best.y, 128, 96));
  save(`dither-${TAG}-marked-crop`, 128, 96, crop(marked, w, best.x, best.y, 128, 96));
  const [fx, fy, fw, fh] = [Math.round((best.x * W) / w), Math.round((best.y * H) / h), Math.round((128 * W) / w), Math.round((96 * H) / h)];
  save(`dither-${TAG}-final-crop`, fw, fh, crop(final, W, fx, fy, fw, fh));
  note({
    region: [w, h],
    running: { perFrame: running.perFrame, ever, persistent: persistent.length, persistentSky: persistent.filter((i) => depths[i] === 0).length },
    frozen: { perFrame: frozen.perFrame },
    window: best,
  });
  shot.destroy();
}
