import { expect, it } from 'vitest';
import { EYE } from '../src/player.ts';
import { FOV } from '../src/scene.ts';
import { depthsOf, halvesOf, stage } from './shoot.ts';

/** How far across, in cells, land under a downward ray must show. */
const WITHIN = 11000;

/**
 * Per sequence, the most pixels over all its frames and in one frame where the fading land's
 * nearest fragment is dropped by every level ("neither keeps", the dither's own gaps, which TAA
 * fills), and where two or more fading fragments pass the colour pass's `equal` test, so two
 * levels shade and the later one wins. The limits sit about a tenth over what `PUSH` gives:
 * both 2,349 and 59 over the low flight, 24,715 and 53 over the high, 10,070 and 45 and 9,689
 * and 47 over the ascents. With the colour pass's cutout they were 1,806 and 74, 1,447 and 12,
 * 478 and 16 and 636 and 60; with a push of 2 ulps instead of 512, 673,558 and 4,169 over the low
 * flight. A change to the push or the depth format shows here first.
 */
const LIMITS = {
  'flight low': { neither: [250_000, 1_500], both: [2_600, 70] },
  'flight high': { neither: [17_000, 80], both: [27_000, 60] },
  'ascent 0.00': { neither: [22_000, 650], both: [11_000, 52] },
  'ascent 1.57': { neither: [36_000, 1_550], both: [10_700, 55] },
} as const;

it('keeps land and one level per pixel through a flight, an ascent and a descent', async () => {
  const shot = await stage(960, 540, { coverage: true });
  const { loam } = shot;
  const { player } = loam;
  const { textures } = loam.screen;
  const depth = shot.root.unwrap(textures.depth);
  const [w, h] = [depth.width, depth.height];
  const ground = (x: number, z: number) => loam.terrain.surfaceAt(x, z)?.height ?? 40;
  const seen: Record<string, { holes: number; neither: number[]; both: number[] }> = {};

  /** One frame: land missing under a downward ray, then the two coverage counts. */
  async function check(name: string) {
    await shot.run(1, 0);
    const tally = (seen[name] ??= { holes: 0, neither: [0, 0], both: [0, 0] });
    const depths = await depthsOf(shot.root, depth);
    const [yaw, pitch] = [player.yaw, player.pitch];
    const f = [-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)] as const;
    const r = [Math.cos(yaw), 0, -Math.sin(yaw)] as const;
    const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]] as const;
    const t = Math.tan(FOV / 2);
    const height = player.position[1] + EYE - 40;
    for (let y = 0; y < h; y++) {
      const v = (1 - ((y + 0.5) / h) * 2) * t;
      for (let x = 0; x < w; x++) {
        if (depths[y * w + x]! < 1) continue;
        const s = (((x + 0.5) / w) * 2 - 1) * t * (w / h);
        const dy = f[1] + r[1] * s + u[1] * v;
        if (dy < 0 && (height / -dy) * Math.hypot(f[0] + r[0] * s + u[0] * v, f[2] + r[2] * s + u[2] * v) < WITHIN) tally.holes++;
      }
    }
    const mins = await halvesOf(shot.root, shot.root.unwrap(textures.probeMin!));
    const sums = await halvesOf(shot.root, shot.root.unwrap(textures.probeSum!));
    let [neither, both] = [0, 0];
    for (let i = 0; i < w * h; i++) {
      if (mins[i * 4]! > 0 && mins[i * 4 + 1]! === 0) neither++;
      if (sums[i * 4]! >= 1.5) both++;
    }
    tally.neither = [tally.neither[0]! + neither, Math.max(tally.neither[1]!, neither)];
    tally.both = [tally.both[0]! + both, Math.max(tally.both[1]!, both)];
  }

  player.toggleFlying();
  const [x0, z0] = [3851.5, -2735.5];
  player.position.splice(0, 3, x0, 100, z0);
  for (let n = 0; n < 150 && !(loam.blocks.ready && loam.blocks.ground(3851, -2736) > 0); n++) await shot.run(1);
  await shot.run(30, 1 / 30);

  for (const [name, lift, pitch] of [['low', 30, -0.2], ['high', 600, -0.45]] as const) {
    // Out 3,200 cells along x and back at 8 a frame: past every level's step
    for (let n = 0; n <= 800; n++) {
      const x = x0 + 8 * (n <= 400 ? n : 800 - n);
      player.position.splice(0, 3, x, ground(x, z0) + lift, z0);
      player.face(-Math.PI / 2 + (n > 400 ? Math.PI : 0), pitch);
      await check(`flight ${name}`);
    }
  }
  for (const yaw of [0, Math.PI / 2]) {
    const base = ground(x0, z0);
    // Up from 2 cells over the land to 4,000 in five seconds and back down
    for (let n = 0; n <= 600; n++) {
      const up = n <= 300 ? n / 300 : (600 - n) / 300;
      player.position.splice(0, 3, x0, base + 2 + (4000 - base) * up * up, z0);
      player.face(yaw, -0.5);
      await check(`ascent ${yaw.toFixed(2)}`);
    }
  }
  shot.destroy();
  for (const [name, limit] of Object.entries(LIMITS)) {
    const tally = seen[name]!;
    expect({ name, holes: tally.holes }).toEqual({ name, holes: 0 });
    expect(tally.neither[0], `${name}: neither keeps`).toBeLessThanOrEqual(limit.neither[0]);
    expect(tally.neither[1], `${name}: neither keeps in a frame`).toBeLessThanOrEqual(limit.neither[1]);
    expect(tally.both[0], `${name}: two levels shade`).toBeLessThanOrEqual(limit.both[0]);
    expect(tally.both[1], `${name}: two levels shade in a frame`).toBeLessThanOrEqual(limit.both[1]);
  }
}, 3_600_000);
