import { appendFileSync, readFileSync } from 'node:fs';
import { it } from 'vitest';
import { PNG } from 'pngjs';
import { unpackBracken } from '../src/render/bracken.ts';
import { cubePixels, KINDS, lightOf, WIDE, TALL } from '../src/app/cubes.ts';
import { QUALITY } from '../src/app/scene.ts';
import { compose } from './art-stage.ts';
import { outputPath, savePng, stage } from './shoot.ts';

// gpu-lock load run --quick artproto -- env ART_VIEW=blades ./node_modules/.bin/vitest run --project shots tests/art.shot.ts
it.runIf(!!process.env.ART_VIEW)('photographs the block art', async () => {
  const view = process.env.ART_VIEW!;
  const album = process.env.ART_ALBUM ?? 'art';
  if (view === 'hotbar') {
    const png = PNG.sync.read(readFileSync(new URL('../public/blocks.png', import.meta.url)));
    const strip = unpackBracken(png);
    const light = lightOf([0.4, 0.8, 0.4], 0);
    for (const [index, kind] of KINDS.entries()) {
      const pixels = cubePixels(strip, kind, light);
      savePng(`${album}/hotbar/${index + 1}`, WIDE, TALL, new Uint8Array(pixels.buffer));
    }
    return;
  }
  const pan = view === 'pan-flowers';
  const [width, height] = pan ? [960, 540] : [1280, 720];
  const scale = Number(process.env.ART_SCALE ?? (view === 'close' ? 1 : 2 / 3));
  const shot = await stage(width, height, { ...QUALITY.high, seeded: true, upscale: 1 / scale, aim: false, smooth: process.env.ART_TAA !== 'off' });
  try {
    await compose(shot, pan ? 'flowers-mid' : view);
    await shot.run(36);
    const prefix = `${album}/${view}${process.env.ART_TAA === 'off' ? '-no-taa' : ''}`;
    if (!pan) {
      savePng(prefix, width, height, await shot.pixels());
      return;
    }
    const path = outputPath(`${prefix}-${Math.round(scale * 100)}.rgba`);
    const { position } = shot.scene.player;
    const x = position[0];
    for (let i = 0; i < 48; i++) {
      position[0] = x + i * 0.025;
      await shot.run(1, 1 / 24);
      appendFileSync(path, await shot.pixels(), { flag: i === 0 ? 'w' : 'a' });
    }
  } finally {
    shot.destroy();
  }
});
