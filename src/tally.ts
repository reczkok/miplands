/**
 * The bytes a device's buffers and textures hold now, each by its label, counted from their
 * creation to their destruction. Uniform buffers are counted apart: they are small, and what made
 * them leaves them to the garbage collector.
 */
export interface Tally {
  /** Bytes of every buffer alive, uniform buffers among them. */
  buffers: number;
  /** Bytes of the uniform buffers alive. */
  uniforms: number;
  textures: number;
  /** Bytes alive by label, but for the uniform buffers'. */
  readonly by: Map<string, number>;
}

/** Bytes a texel of a format takes, for the tally: 4 for any format not listed. */
const TEXEL: Partial<Record<GPUTextureFormat, number>> = {
  depth16unorm: 2,
  r8unorm: 1,
  r8uint: 1,
  rg8unorm: 2,
  r16float: 2,
  r16uint: 2,
  rgba16float: 8,
  rgba16uint: 8,
  rg32float: 8,
  rg32uint: 8,
  rgba32float: 16,
  rgba32uint: 16,
  depth32float: 4,
};
const extentOf = (size: GPUExtent3DStrict) => (Symbol.iterator in size ? [...size] : [size.width, size.height ?? 1, size.depthOrArrayLayers ?? 1]);

/** Counts what `made` holds into `held` until it is destroyed. */
function count<T extends { destroy(): undefined }>(held: Tally, made: T, kinds: readonly ('buffers' | 'uniforms' | 'textures')[], label: string, bytes: number) {
  for (const kind of kinds) held[kind] += bytes;
  const labelled = !kinds.includes('uniforms');
  if (labelled) held.by.set(label, (held.by.get(label) ?? 0) + bytes);
  const destroy = made.destroy.bind(made);
  let gone = false;
  made.destroy = () => {
    if (!gone) {
      gone = true;
      for (const kind of kinds) held[kind] -= bytes;
      if (labelled) held.by.set(label, (held.by.get(label) ?? 0) - bytes);
    }
    return destroy();
  };
  return made;
}

/** Wraps `device`'s buffer and texture creation to count what they hold into the returned tally. */
export function tally(device: GPUDevice): Tally {
  const held: Tally = { buffers: 0, uniforms: 0, textures: 0, by: new Map() };
  const createBuffer = device.createBuffer.bind(device);
  device.createBuffer = (descriptor) =>
    count(held, createBuffer(descriptor), descriptor.usage & GPUBufferUsage.UNIFORM ? ['buffers', 'uniforms'] : ['buffers'], descriptor.label ?? 'buffer', descriptor.size);
  const createTexture = device.createTexture.bind(device);
  device.createTexture = (descriptor) => {
    const [width = 1, height = 1, layers = 1] = extentOf(descriptor.size);
    let texels = 0;
    for (let level = 0; level < (descriptor.mipLevelCount ?? 1); level++) {
      texels += Math.max(1, width >> level) * Math.max(1, height >> level) * (descriptor.dimension === '3d' ? Math.max(1, layers >> level) : layers);
    }
    const size = texels * (TEXEL[descriptor.format] ?? 4) * (descriptor.sampleCount ?? 1);
    return count(held, createTexture(descriptor), ['textures'], descriptor.label ?? 'texture', size);
  };
  return held;
}
