import { expect, it } from 'vitest';
import { landed } from './shoot.ts';

type Shot = Awaited<ReturnType<typeof landed>>;

/** A half float's value. */
const half = (bits: number) => {
  const exponent = (bits >> 10) & 0x1f;
  const value = 2 ** (exponent ? exponent - 15 : -14) * ((exponent ? 1 : 0) + (bits & 0x3ff) / 1024);
  return bits & 0x8000 ? -value : value;
};

/** Every texel of an `rgba16float` texture, 2D or 3D, four values each. */
async function halves(shot: Shot, texture: GPUTexture) {
  const { device } = shot.root;
  const { width, height, depthOrArrayLayers: depth } = texture;
  const stride = Math.ceil((width * 8) / 256) * 256;
  const buffer = device.createBuffer({ size: stride * height * depth, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer(
    { texture },
    { buffer, bytesPerRow: stride, rowsPerImage: height },
    { width, height, depthOrArrayLayers: depth },
  );
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const words = new Uint16Array(buffer.getMappedRange());
  const values = new Float32Array(width * height * depth * 4);
  for (let row = 0; row < height * depth; row++)
    for (let x = 0; x < width * 4; x++) values[row * width * 4 + x] = half(words[row * (stride / 2) + x]!);
  buffer.destroy();
  return values;
}

async function words(shot: Shot, buffer: GPUBuffer) {
  const { device } = shot.root;
  const staged = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staged, 0, buffer.size);
  device.queue.submit([encoder.finish()]);
  await staged.mapAsync(GPUMapMode.READ);
  const read = new Uint32Array(staged.getMappedRange().slice(0));
  staged.destroy();
  return read;
}

/** How far `a` lies from `b`, as the mean difference over the mean size of `b`. */
const apart = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let [off, size] = [0, 0];
  for (let i = 0; i < b.length; i++) [off, size] = [off + Math.abs(a[i]! - b[i]!), size + Math.abs(b[i]!)];
  return off / size;
};

it('takes none of the last hour into the first frame after the hour is set: the whole cloud shadow, the air and the horizon', async () => {
  const shot = await landed(320, 180, { clouds: true });
  const { scene, root } = shot;
  scene.freezeHour();
  scene.day.hour = 22;
  await shot.run(120);
  const before = scene.generation;
  /** The fields that keep history, the time held so the clouds stand still and only their history moves on. */
  const fields = async () => ({
    shadow: await halves(shot, root.unwrap(scene.banks!.shadows)),
    air: await halves(shot, root.unwrap(scene.day.air)),
    horizon: await words(shot, root.unwrap(scene.shadow.horizonCasters)),
  });
  scene.day.hour = 15;
  await shot.run(1, 0);
  const first = await fields();
  const generation = scene.generation;
  await shot.run(120, 0);
  const settled = await fields();
  shot.destroy();

  expect(generation).toBe(before + 1);
  // The cloud shadow bakes all its bands, and the horizon traces every level, in the first frame
  expect(apart(first.shadow, settled.shadow)).toBe(0);
  expect(apart(first.horizon, settled.horizon)).toBe(0);
  // The air holds the new hour's light from the first frame, a frame's samples of it
  expect(apart(first.air, settled.air)).toBeLessThan(0.05);
}, 180_000);
