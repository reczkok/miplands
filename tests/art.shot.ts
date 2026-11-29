import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { PNG } from 'pngjs';
import { bracken, stripName } from '../src/art.ts';
import { unpackBracken } from '../src/bracken.ts';
import { Kind } from '../src/cells.ts';
import { cubePixels, KINDS, lightOf, WIDE, TALL } from '../src/cubes.ts';
import { FAR, nearFor, QUALITY } from '../src/scene.ts';
import { compose } from './art-stage.ts';
import { depthsOf, outputPath, savePng, stage } from './shoot.ts';

// gpu-lock load run --quick artproto -- env ART=crisp ART_VIEW=close ./node_modules/.bin/vitest run --project shots tests/art.shot.ts

it.runIf(!!process.env.ART_VIEW)('photographs the block art', async () => {
  const view = process.env.ART_VIEW!;
  const far = view === 'pan-far';
  const motion = view === 'pan-terrace' || view === 'pan-shore' || far;
  const terraceView = view === 'close' || view === 'pan-terrace';
  const dir = process.env.ART ?? 'baseline';
  const album = process.env.ART_ALBUM ?? 'art';
  if (view === 'hotbar') {
    const png = PNG.sync.read(readFileSync(new URL(`../public/${stripName}`, import.meta.url)));
    const strip = bracken ? unpackBracken(png) : { width: png.width, data: new Uint8ClampedArray(png.data) };
    const light = lightOf([0.4, 0.8, 0.4], 0);
    for (const [index, kind] of KINDS.entries()) {
      const pixels = cubePixels(strip, kind, light);
      savePng(`${album}/${dir}/hotbar/${index + 1}`, WIDE, TALL, new Uint8Array(pixels.buffer));
    }
    return;
  }
  const [width, height] = motion ? [960, 540] : [1280, 720];
  const scale = Number(process.env.ART_SCALE ?? (view === 'close' ? 1 : view === 'pan-terrace' ? 0.5 : 2 / 3));
  const shot = await stage(width, height, { ...QUALITY.high, seeded: true, upscale: 1 / scale, aim: false, smooth: process.env.ART_TAA !== 'off' });
  try {
    const { loam } = shot;
    const { player, blocks } = loam;
    const pose = await compose(shot, terraceView ? 'close' : motion ? 'mid' : view);
    await shot.run(36);
    const prefix = `${album}/${dir}/${view}${process.env.ART_TAA === 'off' ? '-no-taa' : ''}`;
    if (!motion) {
      savePng(prefix, width, height, await shot.pixels());
      return;
    }

    const path = outputPath(`${prefix}-${Math.round(scale * 100)}.rgba`);
    const frames = 72;
    // Both glides track the same sand. The volume hands over at 40–50, the first ring at 96–114.
    const target = [3800.5, 40, -2777.5] as const;
    if (!terraceView && blocks.get(3800, 39, -2778) !== Kind.sand) throw new Error('The tracked bank must be sand.');
    if (far) {
      player.position[0] += 52;
      player.position[1] += 50;
      player.position[2] += 30;
    } else if (!terraceView) player.position[1] += 17;
    const [x, y, z] = player.position;
    const track = () => {
      const dx = target[0]! - player.eye[0];
      const dz = target[2]! - player.eye[2];
      player.face(Math.atan2(-dx, -dz), Math.atan2(target[1]! - player.eye[1], Math.hypot(dx, dz)));
    };
    if (!terraceView) { track(); await shot.run(24); }
    const trace: number[][] = [];
    const sight: number[][] = [];
    for (let n = 0; n < frames; n++) {
      const t = n / (frames - 1);
      if (terraceView) {
        player.position.splice(0, 3, x + 1.35 * t, y + 0.12 * t, z);
        player.face(pose.yaw! + 0.23 * t, pose.pitch!);
      } else {
        player.position.splice(0, 3, x - (far ? 40 : 20) * t, y, z - (far ? 32 : 16) * t);
        track();
      }
      await shot.run(1, 1 / 24);
      const pixels = await shot.pixels();
      appendFileSync(path, pixels, { flag: n === 0 ? 'w' : 'a' });
      if (!terraceView) {
        const rgb = [0, 0, 0];
        for (let row = -3; row <= 3; row++) {
          for (let col = -3; col <= 3; col++) {
            const at = 4 * ((height / 2 + row) * width + width / 2 + col);
            for (let c = 0; c < 3; c++) rgb[c]! += pixels[at + c]! / 49;
          }
        }
        if (n === 0 || n === 35 || n === 71) {
          const depth = shot.root.unwrap(loam.screen.textures.depth)!;
          const depths = await depthsOf(shot.root, depth);
          const sample = depths[Math.floor(depth.height / 2) * depth.width + Math.floor(depth.width / 2)]!;
          const [ex, ey, ez] = player.eye;
          const near = nearFor(ey - (loam.terrain.heightAt(ex, ez) ?? ey));
          const drawn = FAR * near / ((FAR - near) * sample + near);
          sight.push([n, drawn, Math.hypot(ex - target[0], ey - target[1], ez - target[2])]);
        }
        const [ex, ey, ez] = player.eye;
        const horizontal = Math.max(Math.abs(ex - target[0]), Math.abs(ez - target[2]));
        trace.push([n, far ? Math.hypot(horizontal, ey - target[1]) : Math.max(horizontal, ey - target[1]), ...rgb]);
      }
    }
    if (trace.length) writeFileSync(outputPath(`${prefix}.json`), JSON.stringify({ target, sight, trace }));
  } finally {
    shot.destroy();
  }
});
