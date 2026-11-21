import { afterEach, expect, it, vi } from 'vitest';
import * as falls from '../src/falls.ts';
import { fallsBench } from './bench.ts';
import { SPAWN } from '../src/scene.ts';
import { depthsOf, halvesOf, stage } from './shoot.ts';

const VIEWS = [
  { name: 'bench', dx: 0, dz: 0, up: 2, yaw: 0, pitch: 0.12 },
  { name: 'trickle', dx: 1.5, dz: 8, up: 4, yaw: -0.35, pitch: -0.75 },
  { name: 'stairs', dx: -2, dz: 7, up: 5, yaw: 0, pitch: -0.7 },
  { name: 'strong', dx: -9.5, dz: 10.5, up: 2.5, yaw: 0, pitch: 0.15 },
];

async function benched() {
  const shot = await stage(1280, 720, { upscale: 1, smooth: false });
  const { loam } = shot;
  const { player, blocks } = loam;
  loam.day.hour = 12;
  const [sx, , sz] = SPAWN.position;
  player.toggleFlying();
  player.position.splice(0, 3, sx, 120, sz);
  for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
  const bench = fallsBench(blocks, loam.fluid, Math.floor(sx) - 16, Math.floor(sz) - 40);
  // The water finds its way down the bench
  for (let n = 0; n < 40; n++) await shot.run(30);
  return { shot, bench };
}

async function capture(save: boolean) {
  const { shot, bench } = await benched();
  const { root, loam: { player, screen } } = shot;
  const depth = root.unwrap(screen.textures.depth);
  const lit = root.unwrap(screen.textures.lit);
  try {
    const pictures: { depths: Float32Array; color: Float32Array }[] = [];
    for (const { name, dx, dz, up, yaw, pitch } of VIEWS) {
      player.face(bench.yaw + yaw, pitch);
      player.position.splice(0, 3, bench.stand[0] + dx, bench.stand[1] + up, bench.stand[2] + dz);
      await shot.run(30);
      if (save) await shot.shoot(`falls-${name}`);
      pictures.push({ depths: await depthsOf(root, depth), color: await halvesOf(root, lit) });
    }
    return pictures;
  } finally {
    shot.destroy();
  }
}

const random = Math.random;
const now = performance.now;
afterEach(() => {
  Math.random = random;
  performance.now = now;
  vi.unstubAllEnvs();
});

it('draws waterfall depth and color in all four bench views', async () => {
  vi.stubEnv('SEEDED', '1');
  const create = falls.create;
  const listed = vi.spyOn(falls, 'create').mockImplementationOnce((...args) => ({
    ...create(...args),
    record() {},
  }));
  const before = await capture(false).finally(() => listed.mockRestore());
  const after = await capture(true);
  for (const [i, { name }] of VIEWS.entries()) {
    const { depths, color } = after[i]!;
    const prior = before[i]!;
    let drawn = 0;
    for (let at = 0; at < depths.length; at++) {
      if (depths[at]! <= prior.depths[at]!) continue;
      const p = at * 4;
      if (Math.abs(color[p]! - prior.color[p]!) > 0.01 ||
          Math.abs(color[p + 1]! - prior.color[p + 1]!) > 0.01 ||
          Math.abs(color[p + 2]! - prior.color[p + 2]!) > 0.01) drawn++;
    }
    expect(drawn, name).toBeGreaterThan(100);
  }
}, 600_000);
