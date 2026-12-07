import { expect, it } from 'vitest';
import { MARGIN } from '../src/terrain/core/layout.ts';
import { Kind, STOREYS, VOLUME } from '../src/world/cells.ts';
import { landed } from './shoot.ts';

/** Decodes an IEEE-754 float16 bit pattern to a JavaScript number. */
const half = (bits: number) => {
  const exponent = (bits >> 10) & 0x1f;
  const value = 2 ** (exponent ? exponent - 15 : -14) * ((exponent ? 1 : 0) + (bits & 0x3ff) / 1024);
  return bits & 0x8000 ? -value : value;
};

/** Reads one `(x, y, z)` volume cell's `(r, g, b, a)` from the newest `128³` `rgba16float` GI texture. */
async function readGiCell(shot: Awaited<ReturnType<typeof landed>>, worldX: number, worldY: number, worldZ: number) {
  const { scene, root } = shot;
  const ox = scene.terrain.origins[0]!.x + MARGIN;
  const oz = scene.terrain.origins[0]!.y + MARGIN;
  const oy = scene.terrain.floor;
  const vx = worldX - ox;
  const vy = worldY - oy;
  const vz = worldZ - oz;
  expect(vx).toBeGreaterThanOrEqual(0);
  expect(vx).toBeLessThan(VOLUME);
  expect(vy).toBeGreaterThanOrEqual(0);
  expect(vy).toBeLessThan(STOREYS);
  expect(vz).toBeGreaterThanOrEqual(0);
  expect(vz).toBeLessThan(VOLUME);

  const tex = root.unwrap(scene.terrain.giFields.textures[scene.giLatest]!);
  const read = root.device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = root.device.createCommandEncoder();
  encoder.copyTextureToBuffer(
    { texture: tex, origin: { x: vx, y: vz, z: vy } },
    { buffer: read, bytesPerRow: 256, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 1 },
  );
  root.device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const words = new Uint16Array(read.getMappedRange(), 0, 4);
  const rgba = [half(words[0]!), half(words[1]!), half(words[2]!), half(words[3]!)] as const;
  read.destroy();
  return rgba;
}

it('keeps sealed 1-block-walled rooms strictly zero under midday sun and beside torches while bouncing coloured light around open corners', async () => {
  const shot = await landed(160, 90);
  try {
    const { scene } = shot;
    const { player, blocks } = scene;
    scene.freezeHour();
    scene.day.hour = 12.5;

    const [px, , pz] = player.position.map(Math.floor) as [number, number, number];
    const baseY = blocks.ground(px, pz) + 3;

    // 1. Sealed 1-block-thick stone box (`5×5×5` outer, `3×3×3` interior) under direct midday sun,
    //    adjacent to a lit torch chamber separated by ONLY a single 1-block stone wall at `dx = +2`.
    //    - Sealed room air: dx in [-1..+1], dy in [1..3], dz in [-1..+1]
    //    - 1-block partition wall: dx = +2
    //    - Lit torch room air: dx in [+3..+5], dy in [1..3], dz in [-1..+1] with torch at (+4, 2, 0)
    //    - Open L-extension off the torch room: dx in [+4..+5], dy in [1..3], dz in [+2..+4] (around corner!)
    const bx = px + 8;
    const bz = pz + 8;
    for (let dx = -2; dx <= 6; dx++) {
      for (let dz = -2; dz <= 5; dz++) {
        for (let dy = 0; dy <= 4; dy++) {
          const inSealed = dx >= -1 && dx <= 1 && dy >= 1 && dy <= 3 && dz >= -1 && dz <= 1;
          const inTorchRoom = dx >= 3 && dx <= 5 && dy >= 1 && dy <= 3 && dz >= -1 && dz <= 1;
          const inCornerArm = dx >= 4 && dx <= 5 && dy >= 1 && dy <= 3 && dz >= 2 && dz <= 4;
          scene.put(bx + dx, baseY + dy, bz + dz, inSealed || inTorchRoom || inCornerArm ? Kind.air : Kind.stone);
        }
      }
    }
    scene.put(bx + 4, baseY + 2, bz, Kind.lamp);

    // Let the edits land in the volume, then start the GI solver fresh from zero so we test true steady-state isolation (not pre-build outdoor history)
    await shot.run(4, 1 / 30);
    await scene.setGi('multi');
    await scene.rows.gi.settled;
    expect(scene.rows.gi.ready).toBe(true);
    await shot.run(45, 1 / 30);

    // Every air cell inside the sealed 1-block-walled room must stay strictly 0.000 (zero sun OR torch leak!)
    const sealedCenter = await readGiCell(shot, bx, baseY + 2, bz);
    const sealedBesideWall = await readGiCell(shot, bx + 1, baseY + 2, bz);
    const wall = await readGiCell(shot, bx + 2, baseY + 2, bz);
    const litSide = await readGiCell(shot, bx + 3, baseY + 2, bz);
    const aroundCorner = await readGiCell(shot, bx + 4, baseY + 2, bz + 3);
    expect(sealedCenter[3]).toBe(1);
    expect(sealedBesideWall[3]).toBe(1);
    expect(Math.max(sealedCenter[0], sealedCenter[1], sealedCenter[2])).toBe(0);
    expect(Math.max(sealedBesideWall[0], sealedBesideWall[1], sealedBesideWall[2])).toBe(0);
    expect(wall).toEqual([0, 0, 0, 0]);
    expect(litSide[0]).toBeGreaterThan(0.15);
    expect(litSide[0]).toBeGreaterThan(litSide[1]);
    expect(litSide[1]).toBeGreaterThan(litSide[2]);
    expect(aroundCorner[0]).toBeGreaterThan(0.01);
    expect(aroundCorner[0]).toBeGreaterThan(aroundCorner[1]);
    expect(aroundCorner[1]).toBeGreaterThan(aroundCorner[2]);
  } finally {
    shot.destroy();
  }
}, 120_000);
