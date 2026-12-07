import { cameras, frames, passes, targets } from '@typegpu/kit';
import { offscreenSurface } from '@typegpu/kit/testing';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { expect, it } from 'vitest';
import * as smokeOf from '../src/effects/smoke.ts';

/** A half float's value. */
const half = (bits: number) => {
  const exponent = (bits >> 10) & 0x1f;
  const value = 2 ** (exponent ? exponent - 15 : -14) * ((exponent ? 1 : 0) + (bits & 0x3ff) / 1024);
  return bits & 0x8000 ? -value : value;
};

it("lays a reduced plume as thick at the drawn region's last pixels as inside it, at a share of the screen", async () => {
  const root = await gpuRoot();
  const surface = offscreenSurface(root, { width: 320, height: 180, format: 'rgba8unorm' });
  // The world drawn at three quarters, so the plume's drawn texels stop short of its texture's edge
  const screen = targets.create(
    root,
    surface,
    {
      lit: { format: 'rgba16float', sampled: true },
      depth: { format: 'depth32float', sampled: true },
      puffs: { format: 'rgba16float', sampled: true, scale: 1 / smokeOf.REDUCE },
      puffsDepth: { format: 'depth32float', sampled: true, scale: 1 / smokeOf.REDUCE },
    },
    { resolution: () => 0.75 },
  );
  screen.fit();
  const view = cameras.orbit(root, { size: surface, target: [0, 0, 0], distance: 10 });
  // The land and the plume's depth at one depth, so every tap matches; the plume an even half cover over its drawn texels, none past them
  const depths = [
    passes.create(root, screen, { depth: passes.depth }, { depthClear: 0.5 }),
    passes.create(root, screen, { puffsDepth: passes.depth }, { depthClear: 0.5 }),
  ];
  const { width, height } = screen.regions.puffs;
  const puffs = root.unwrap(screen.textures.puffs);
  const cover = new Uint16Array(width * height * 4).fill(0x3800);
  root.device.queue.writeTexture({ texture: puffs }, cover, { bytesPerRow: width * 8 }, { width, height });
  const over = passes
    .create(
      root,
      screen,
      { lit: passes.color },
      {
        shared: {
          behind: smokeOf.behind.bind({ depth: screen.textures.depth }),
          reduced: smokeOf.reduced.bind({ puffs: screen.textures.puffs, nearest: screen.textures.puffsDepth }),
        },
      },
    )
    .pipe(view.inject());
  const laid = over.add(smokeOf.composite);
  const loop = frames.create(root, (frame) => {
    for (const depth of depths) depth.record(frame, []);
    over.record(frame, laid);
  });
  loop.run(0);
  const lit = root.unwrap(screen.textures.lit);
  const stride = Math.ceil((lit.width * 8) / 256) * 256;
  const read = root.device.createBuffer({ size: stride * lit.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = root.device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture: lit }, { buffer: read, bytesPerRow: stride }, { width: lit.width, height: lit.height });
  root.device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const words = new Uint16Array(read.getMappedRange());
  const region = screen.regions.lit;
  const alphas = new Set<number>();
  for (let y = 0; y < region.height; y++) for (let x = 0; x < region.width; x++) alphas.add(half(words[y * (stride / 2) + x * 4 + 3]!));
  read.destroy();
  loop.destroy();
  root.destroy();

  expect([region.width, region.height, width, height]).toEqual([240, 135, 60, 34]);
  expect([...alphas]).toEqual([0.5]);
}, 60_000);
