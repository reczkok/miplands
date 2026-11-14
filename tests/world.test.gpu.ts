import { expect, it } from 'vitest';
import { HEIGHT_MASK, Kind, KIND_SHIFT, SEA, STOREYS, VOLUME } from '../src/cells.ts';
import { heightOf, pondOf } from '../src/land.ts';
import { facing } from '../src/player.ts';
import type { Loam } from '../src/scene.ts';
import { REGIONS } from '../src/faces.ts';
import { LEVELS, SPAN } from '../src/terrain.ts';
import { badPixels, stage } from './shoot.ts';
import { hover } from '../src/views.ts';

/** A stage whose land around the player has reached the CPU. */
async function landed() {
  const shot = await stage(320, 180);
  for (let n = 0; n < 40 && !shot.loam.blocks.ready; n++) await shot.run(1);
  await shot.run(2);
  return shot;
}

/** The middle of a cell of level 5, some kilometres around the player, high on a range's slope: over 300 cells up, falling 60 to 250 across 128, under land 80 higher. */
async function tallSlope(terrain: Loam['terrain']) {
  const level = 5;
  const maps = await terrain.maps.read();
  const origin = terrain.origins[level]!;
  const heightAt = (i: number, j: number) => maps[(level * SPAN + j) * SPAN + i]! & HEIGHT_MASK;
  for (let j = 8; j < SPAN - 8; j++) {
    for (let i = 8; i < SPAN - 8; i++) {
      const drop = Math.max(Math.abs(heightAt(i, j - 2) - heightAt(i, j + 2)), Math.abs(heightAt(i - 2, j) - heightAt(i + 2, j)));
      // Land under the volume stands well over the spot, so its floor climbs past it
      let over = 0;
      for (let n = 0; n < 25; n++) over = Math.max(over, heightAt(i + (n % 5) - 2, j + Math.floor(n / 5) - 2) - heightAt(i, j));
      if (heightAt(i, j) > SEA + 300 && drop > 60 && drop < 250 && over > 80) return [origin.x + i * 32 + 16, origin.y + j * 32 + 16] as const;
    }
  }
  throw new Error('no tall slope around the player');
}

/** The kind of a cell of the volume as read back, from its corner and floor. */
function voxelOf(volume: { origin: { x: number; y: number; z: number }; voxels: ArrayLike<number> }, x: number, y: number, z: number) {
  const { origin, voxels } = volume;
  const cell = x - origin.x + VOLUME * (z - origin.y + VOLUME * (y - origin.z));
  return (voxels[cell >> 2]! >>> ((cell & 3) * 8)) & 0xff;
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
  expect(loam.stats().lost).toEqual(counts.map(() => 0));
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
      // A pond's surface stands on its bed, where the volume's ground lies
      if (blocks.ground(origin.x + x, origin.y + z) !== heightOf(map[z * SPAN + x]!) - pondOf(map[z * SPAN + x]!)) differing++;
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
  const voxelAt = async (y: number) => voxelOf(await terrain.volume.read(), x, y, z);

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

it('keeps the air under a placed block when the volume climbs away and back', async () => {
  const shot = await landed();
  const { loam } = shot;
  const { blocks, player, terrain } = loam;
  const x = Math.floor(player.position[0]) + 3;
  const z = Math.floor(player.position[2]);
  const ground = blocks.ground(x, z);
  loam.put(x, ground + 4, z, Kind.stone);
  await shot.run(4);
  const gap = async () => {
    const volume = await terrain.volume.read();
    return [1, 2, 3].map((up) => voxelOf(volume, x, ground + up, z));
  };
  expect(await gap()).toEqual([Kind.air, Kind.air, Kind.air]);
  player.toggleFlying();
  const floor = terrain.floor;
  for (let n = 0; n < 12 && terrain.floor === floor; n++) {
    player.position[1] += 40;
    await shot.run(3);
  }
  expect(terrain.floor).toBeGreaterThan(floor);
  // The volume fills again from level 0's map before the edits patch it, not from the block's top
  player.position[1] = ground + 2;
  for (let n = 0; n < 20 && terrain.floor !== floor; n++) await shot.run(3);
  await shot.run(4);
  expect(terrain.floor).toBe(floor);
  expect(await gap()).toEqual([Kind.air, Kind.air, Kind.air]);

  // Again after level 0 scrolls under the block: its base scrolls with the map, unpatched
  const origin = terrain.origins[0]!.x;
  for (let n = 0; n < 10 && terrain.origins[0]!.x === origin; n++) {
    player.position[0] += 4;
    await shot.run(2);
  }
  expect(terrain.origins[0]!.x).not.toBe(origin);
  for (let n = 0; n < 12 && terrain.floor === floor; n++) {
    player.position[1] += 40;
    await shot.run(3);
  }
  expect(terrain.floor).toBeGreaterThan(floor);
  player.position[1] = ground + 2;
  for (let n = 0; n < 20 && terrain.floor !== floor; n++) await shot.run(3);
  await shot.run(4);
  expect(await gap()).toEqual([Kind.air, Kind.air, Kind.air]);
  shot.destroy();
});

it('scrolls the maps over a crater, digs and a pour to what a whole fill and the edits give', async () => {
  const shot = await landed();
  const { loam } = shot;
  const { blocks, player, terrain } = loam;
  const [x, , z] = player.position.map(Math.floor) as [number, number, number];
  loam.blast([x + 6.5, blocks.ground(x + 6, z - 4), z - 3.5], 5);
  for (let n = 0; n < 12; n++) loam.put(x - 3 + (n % 4), blocks.ground(x - 3 + (n % 4), z + 5) - 1, z + 5 + Math.floor(n / 4), Kind.air);
  loam.fluid.pour(x + 6, z - 4, { water: 4, reach: 1, seconds: 2 });
  for (let n = 0; n < 60 && blocks.working; n++) await shot.run(1);
  await shot.run(4);
  expect(loam.fluid.depthsAt(x + 6, z - 4)?.water ?? 0).toBeGreaterThan(0);
  const state = async () => ({
    maps: await terrain.maps.read(),
    looks: await terrain.looks.read(),
    volume: (await terrain.volume.read()).voxels,
    faces: [...loam.stats().faces],
  });
  player.toggleFlying();
  // Away along x, so the edits cross level 0's edge at 128 cells and level 1's map scrolls over them
  let compared = 0;
  for (let leg = 0; leg < 6; leg++) {
    for (let n = 0; n < 8; n++) {
      player.position[0] += 4;
      await shot.run(1);
    }
    await shot.run(2);
    const scrolled = await state();
    terrain.refill((1 << LEVELS) - 1);
    await shot.run(3);
    const whole = await state();
    expect(scrolled.maps, `the maps after leg ${leg}`).toEqual(whole.maps);
    expect(scrolled.looks, `the looks after leg ${leg}`).toEqual(whole.looks);
    expect(scrolled.volume, `the volume after leg ${leg}`).toEqual(whole.volume);
    // What the faces list from them, the edits' columns among it
    expect(scrolled.faces, `the faces after leg ${leg}`).toEqual(whole.faces);
    compared++;
  }
  expect(compared).toBe(6);
  shot.destroy();
}, 60_000);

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
// levels sink under it where it blasted most of a cell, while no wider cell rises over its rim
it('blasts the same crater on the GPU as on the CPU, near and in the far levels', async () => {
  const shot = await landed();
  const { loam } = shot;
  const { blocks, player, terrain } = loam;
  const [x, z] = [Math.floor(player.position[0]) + 4, Math.floor(player.position[2]) + 18];
  const ground = blocks.ground(x, z);
  expect(ground).toBeGreaterThan(SEA + 2);
  const levels = async () => {
    const maps = await terrain.maps.read();
    return [2, 6].map((level) => {
      const origin = terrain.origins[level]!;
      return maps[(level * SPAN + ((z - origin.y) >> level)) * SPAN + ((x - origin.x) >> level)]! & HEIGHT_MASK;
    });
  };
  const before = await levels();
  loam.blast([x + 0.5, ground, z + 0.5], 8);
  // The crater goes in over a few frames, a layer at a time
  for (let n = 0; n < 60 && loam.blocks.working; n++) await shot.run(1);
  await shot.run(3);

  const volume = await terrain.volume.read();
  let differ = 0;
  let carved = 0;
  for (let y = ground - 12; y < ground + 8; y++) {
    for (let cz = z - 14; cz <= z + 14; cz++) {
      for (let cx = x - 14; cx <= x + 14; cx++) {
        const gpu = voxelOf(volume, cx, y, cz);
        if (gpu !== blocks.get(cx, y, cz)) differ++;
        if (y < ground && gpu === Kind.air) carved++;
      }
    }
  }
  expect(differ).toBe(0);
  expect(carved).toBeGreaterThan(400);
  const after = await levels();
  expect(after[0]).toBeLessThan(before[0]!);
  expect(after[1]).toBeLessThanOrEqual(before[1]!);
  shot.destroy();
});

it('keeps a tower and a crater on a tall slope, laid once, as the volume climbs past them and back', async () => {
  const shot = await landed();
  const { loam } = shot;
  const { blocks, player, terrain } = loam;
  const [x, z] = await tallSlope(terrain);
  player.toggleFlying();
  player.position.splice(0, 3, x + 0.5, 100, z + 0.5);
  for (let n = 0; n < 150 && !(blocks.ground(x, z) > SEA); n++) await shot.run(1);
  hover(player, blocks.ground(x, z), 2);
  const settle = async () => {
    for (let n = 0; n < 60 && (blocks.working || !blocks.ready); n++) await shot.run(1);
    await shot.run(4);
  };
  await settle();
  const ground = blocks.ground(x, z);
  const start = terrain.floor;
  expect(ground).toBeGreaterThan(SEA + 300);
  expect(Math.max(Math.abs(blocks.ground(x, z - 24) - blocks.ground(x, z + 24)), Math.abs(blocks.ground(x - 24, z) - blocks.ground(x + 24, z)))).toBeGreaterThan(20);
  expect(ground - start).toBeGreaterThan(0);
  expect(ground - start).toBeLessThan(STOREYS);

  const tower = [x + 3, z] as const;
  const base = blocks.ground(...tower);
  for (let up = 0; up < 4; up++) loam.put(tower[0], base + up, tower[1], Kind.stone);
  const crater = [x - 6, z - 6] as const;
  loam.blast([crater[0] + 0.5, blocks.ground(...crater), crater[1] + 0.5], 5);
  await settle();
  const profile = () => {
    const heights: number[] = [];
    for (let dz = -7; dz <= 7; dz++) for (let dx = -7; dx <= 7; dx++) heights.push(blocks.ground(crater[0] + dx, crater[1] + dz));
    return heights;
  };
  const dug = profile();
  expect(blocks.ground(...tower)).toBe(base + 4);

  // Count the volumes the CPU takes in, and the floors and corners that call for one
  let adopted = 0;
  const adopt = blocks.adopt;
  blocks.adopt = (...args) => {
    adopted++;
    adopt(...args);
  };
  const floors = new Set<number>([start]);
  let moves = 0;
  const travel = async (rise: number) => {
    for (let step = 0; step < 12; step++) {
      const [floor, corner] = [terrain.floor, terrain.origins[0]!.x];
      player.position[1] += rise;
      await shot.run(3);
      if (terrain.floor !== floor || terrain.origins[0]!.x !== corner) moves++;
      floors.add(terrain.floor);
    }
  };
  await travel(40);
  // Up here the tower and the crater lie under the volume, read from level 0's patched map
  expect(terrain.floor).toBeGreaterThan(base + 4);
  expect(blocks.ground(...tower)).toBe(base + 4);
  expect(profile()).toEqual(dug);
  await travel(-40);
  hover(player, ground, 2);
  await settle();

  expect(floors.size).toBeGreaterThan(2);
  expect(terrain.floor).toBe(start);
  expect(adopted).toBeGreaterThan(0);
  expect(adopted).toBeLessThanOrEqual(moves + 1);
  expect(blocks.ground(...tower)).toBe(base + 4);
  expect(profile()).toEqual(dug);
  const volume = await terrain.volume.read();
  expect(voxelOf(volume, tower[0], base + 3, tower[1])).toBe(Kind.stone);
  expect(voxelOf(volume, tower[0], base + 4, tower[1])).toBe(Kind.air);
  let differ = 0;
  for (let y = ground - 20; y < ground + 20; y++) {
    for (let cz = crater[1] - 8; cz <= crater[1] + 8; cz++) {
      for (let cx = crater[0] - 8; cx <= crater[0] + 8; cx++) if (voxelOf(volume, cx, y, cz) !== blocks.get(cx, y, cz)) differ++;
    }
  }
  expect(differ).toBe(0);
  shot.destroy();
});
