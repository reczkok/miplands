import { expect, it } from 'vitest';
import { HEIGHT_MASK, Kind, KIND_SHIFT, SEA, VOLUME } from '../src/cells.ts';
import { facing } from '../src/player.ts';
import { REGIONS } from '../src/faces.ts';
import { LEVELS, SPAN } from '../src/terrain.ts';
import { badPixels, stage } from './shoot.ts';

/** A stage whose land around the player has reached the CPU. */
async function landed() {
  const shot = await stage(320, 180);
  for (let n = 0; n < 40 && !shot.loam.blocks.ready; n++) await shot.run(1);
  await shot.run(2);
  return shot;
}

it('draws a day and a night, a walk over a level border and edits without a WebGPU error', async () => {
  const shot = await landed();
  const { loam } = shot;
  const { player } = loam;
  const lit = async () => {
    const pixels = await shot.pixels();
    let sum = 0;
    for (let at = 0; at < pixels.length; at += 4) sum += pixels[at]! + pixels[at + 1]! + pixels[at + 2]!;
    return sum / (pixels.length * 0.75 * 255);
  };

  await shot.run(30);
  const counts = loam.stats().faces;
  expect(counts).toHaveLength(REGIONS);
  expect(Math.min(...counts)).toBeGreaterThan(5_000);
  expect(Math.max(...counts)).toBeLessThan(1 << 18);
  expect(await lit()).toBeGreaterThan(0.08);

  // Dusk: the hour that follows golden hour in `skip` is night
  loam.day.skip();
  loam.settle();
  await shot.run(30);
  expect(loam.day.dark).toBe(true);
  expect(await lit()).toBeGreaterThan(0.01);

  const [x, y, z] = player.position.map(Math.floor) as [number, number, number];
  loam.put(x + 2, y, z, Kind.lamp);
  loam.put(x, y - 1, z + 2, Kind.air);
  player.toggleFlying();
  player.position[0] += 40;
  await shot.run(4);
  player.position[0] += 900;
  await shot.run(4);
  shot.destroy();
});

// One NaN or negative pixel lives on in TAA's history and spreads through bloom's levels as
// flashing black squares. These views once made a blade's foot and the sea's clouds give them.
it('keeps every pixel of the picture finite and not negative', async () => {
  const shot = await stage(640, 360);
  const { loam, root } = shot;
  const { player } = loam;
  const hdr = root.unwrap(loam.screen.textures.hdr);
  player.toggleFlying();
  for (const hour of [22, 19]) {
    loam.day.hour = hour;
    player.position.splice(0, 3, 4672.5, 70, -2895.5);
    for (let n = 0; n < 30 && !loam.blocks.ready; n++) await shot.run(1);
    for (let turn = 0; turn < 24; turn++) {
      player.face(turn * 0.27, -0.6 + (turn % 5) * 0.3);
      await shot.run(1);
      expect((await badPixels(root, hdr)).broken).toBe(0);
    }
    for (let n = 0; n < 8; n++) {
      player.position[0] += 37;
      player.position[1] = 40 + n * 6;
      player.face(1.2, -0.3);
      await shot.run(1);
      expect((await badPixels(root, hdr)).broken).toBe(0);
    }
  }
  shot.destroy();
});

it('generates the same levels from the same seed', async () => {
  const maps = [];
  for (let n = 0; n < 2; n++) {
    const shot = await stage(64, 36);
    await shot.run(2);
    maps.push(new Uint32Array(await shot.loam.terrain.maps.read()));
    shot.destroy();
  }
  const [first, second] = maps as [Uint32Array, Uint32Array];
  expect(first).toHaveLength(LEVELS * SPAN * SPAN);
  const heights = Array.from(first.subarray(0, SPAN * SPAN), (column) => column & HEIGHT_MASK);
  expect(Math.max(...heights) - Math.min(...heights)).toBeGreaterThan(10);
  expect(Buffer.compare(Buffer.from(first.buffer), Buffer.from(second.buffer))).toBe(0);
});

it('mirrors on the CPU the land the level map describes', async () => {
  const shot = await landed();
  const { blocks, terrain } = shot.loam;
  const map = await terrain.maps.read();
  const origin = terrain.origins[0]!;
  let differing = 0;
  for (let z = 64; z < 64 + VOLUME; z++) {
    for (let x = 64; x < 64 + VOLUME; x++) {
      const top = map[z * SPAN + x]! & HEIGHT_MASK;
      if (blocks.ground(origin.x + x, origin.y + z) !== top) differing++;
    }
  }
  expect(differing).toBe(0);
  shot.destroy();
});

it('keeps a tower on the GPU, near and in the far levels, when the player leaves and returns', async () => {
  const shot = await landed();
  const { loam } = shot;
  const { blocks, player, terrain } = loam;
  const x = Math.floor(player.position[0]) + 3;
  const z = Math.floor(player.position[2]);
  const ground = blocks.ground(x, z);
  for (let up = 0; up < 6; up++) loam.put(x, ground + up, z, Kind.stone);
  expect(ground).toBeGreaterThan(SEA);

  const columnAt = async (level: number) => {
    const map = await terrain.maps.read();
    const origin = terrain.origins[level]!;
    return map[(level * SPAN + ((z - origin.y) >> level)) * SPAN + ((x - origin.x) >> level)]!;
  };
  const voxelAt = async (y: number) => {
    const { origin, voxels } = await terrain.volume.read();
    const cell = x - origin.x + VOLUME * (z - origin.y + VOLUME * y);
    return (voxels[cell >> 2]! >>> ((cell & 3) * 8)) & 0xff;
  };

  await shot.run(2);
  expect(await columnAt(0)).toBe((ground + 6) | (Kind.stone << KIND_SHIFT));
  expect((await columnAt(3)) & HEIGHT_MASK).toBeGreaterThanOrEqual(ground + 6);
  expect(await voxelAt(ground + 5)).toBe(Kind.stone);

  player.toggleFlying();
  player.position[0] += 700;
  await shot.run(3);
  expect((await columnAt(4)) & HEIGHT_MASK).toBeGreaterThanOrEqual(ground + 6);
  player.position[0] -= 700;
  await shot.run(3);
  expect(await voxelAt(ground + 5)).toBe(Kind.stone);
  expect(await voxelAt(ground + 6)).toBe(Kind.air);
  expect(blocks.ground(x, z)).toBe(ground + 6);
  shot.destroy();
});

// Sparks over the lake fly in front of the sea, which once covered them as if they were under it
it('shows sparks over the water', async () => {
  const shot = await landed();
  const { loam } = shot;
  const { player } = loam;
  loam.day.hour = 12;
  const [dx, , dz] = facing(player.yaw, 0);
  const [x, , z] = player.position;
  const lake = [x! + dx * 30, z! + dz * 30] as const;
  expect(loam.blocks.ground(Math.floor(lake[0]), Math.floor(lake[1]))).toBeLessThan(SEA);
  player.face(player.yaw, -0.25);
  loam.settle();
  await shot.run(20);
  const sparked = async (on: boolean) => {
    for (let n = 0; n < 6; n++) {
      if (on) loam.effects.spark(lake[0], SEA + 2, lake[1], true);
      await shot.run(1);
    }
    return shot.pixels();
  };
  const before = await sparked(false);
  const after = await sparked(true);
  let orange = 0;
  for (let at = 0; at < after.length; at += 4) {
    if (after[at]! - after[at + 2]! > before[at]! - before[at + 2]! + 60) orange++;
  }
  expect(orange).toBeGreaterThan(8);
  shot.destroy();
});

// A crater is one stamp the GPU puts into its volume as the CPU does into its own, and the far
// levels sink under it, where a coarse cell's columns were all blasted
it('blasts the same crater on the GPU as on the CPU, near and in the far levels', async () => {
  const shot = await landed();
  const { loam } = shot;
  const { blocks, player, terrain } = loam;
  const [x, z] = [Math.floor(player.position[0]) + 4, Math.floor(player.position[2]) + 18];
  const ground = blocks.ground(x, z);
  expect(ground).toBeGreaterThan(SEA + 2);
  const level2 = async () => {
    const origin = terrain.origins[2]!;
    return (await terrain.maps.read())[(2 * SPAN + ((z - origin.y) >> 2)) * SPAN + ((x - origin.x) >> 2)]! & HEIGHT_MASK;
  };
  const before = await level2();
  loam.blast([x + 0.5, ground, z + 0.5], 8);
  await shot.run(3);

  const { origin, voxels } = await terrain.volume.read();
  let differ = 0;
  let carved = 0;
  for (let y = ground - 12; y < ground + 8; y++) {
    for (let cz = z - 14; cz <= z + 14; cz++) {
      for (let cx = x - 14; cx <= x + 14; cx++) {
        const cell = cx - origin.x + VOLUME * (cz - origin.y + VOLUME * y);
        const gpu = (voxels[cell >> 2]! >>> ((cell & 3) * 8)) & 0xff;
        if (gpu !== blocks.get(cx, y, cz)) differ++;
        if (y < ground && gpu === Kind.air) carved++;
      }
    }
  }
  expect(differ).toBe(0);
  expect(carved).toBeGreaterThan(400);
  expect(await level2()).toBeLessThan(before);
  shot.destroy();
});
