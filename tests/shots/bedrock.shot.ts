import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { Kind, SEA } from '../../src/world/cells.ts';
import { outputPath, place, stage } from '../shoot.ts';

/**
 * The bottom of the world from real frames: a pit dug straight down from the land by the start to
 * where digging stops, looked into from in it and over it, close up and, opened out into a crater,
 * at noon; a shaft down from a summit, where the volume's floor follows the eye down; and a crater
 * in the seabed, under water. Stills and a log of the floor go to shots/generated/bedrock/.
 */
const [WIDTH, HEIGHT] = [960, 540];
const TAG = process.env.TAG ?? 'now';

it('digs to the bottom of the world', { timeout: 900_000 }, async () => {
  const shot = await stage(WIDTH, HEIGHT, { seeded: true });
  const { scene } = shot;
  const { blocks, player, terrain } = scene;
  const log: string[] = [];
  const eyeAt = (eye: readonly number[], target: readonly number[]) => {
    player.velocity.fill(0);
    player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
    const [dx, dy, dz] = [target[0]! - eye[0]!, target[1]! - eye[1]!, target[2]! - eye[2]!];
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
  };
  /** Digs a pit `side` across at a column down from its ground, a storey a frame, as far as digging goes; returns its floor. */
  const dig = async (x: number, z: number, side: number, eye: (y: number) => readonly number[]) => {
    const ground = blocks.ground(x, z);
    let y = ground - 1;
    for (; y >= -2; y--) {
      for (let dz = 0; dz < side; dz++) for (let dx = 0; dx < side; dx++) scene.put(x + dx, y, z + dz, Kind.air);
      eyeAt(eye(y), [x + side / 2, y, z + side / 2]);
      await shot.run(1);
    }
    for (let n = 0; n < 30; n++) {
      eyeAt(eye(y), [x + side / 2, y, z + side / 2]);
      await shot.run(1);
    }
    return blocks.ground(x + 1, z + 1);
  };
  try {
    // A pit by the start, from the land some 43 cells over the bottom
    const [x, z] = [3800, -2740];
    await place(shot, { name: 'pit', hour: 12, at: [x, z], lift: 4, pitch: -0.3 });
    const ground = blocks.ground(x, z);
    const bottom = await dig(x, z, 8, () => [x + 8, ground + 3, z + 8]);
    log.push(`pit: ground ${ground}, dug to ${bottom}, floor ${terrain.floor}, cell 0 ${blocks.get(x + 1, 0, z + 1)}`);
    // Down in it, looking at the bottom, and from over it
    eyeAt([x + 0.6, bottom + 4, z + 7.4], [x + 4, bottom, z + 3]);
    await shot.run(40);
    await shot.shoot(`bedrock/${TAG}-pit-in`);
    eyeAt([x + 4.5, ground + 12, z + 9], [x + 4, bottom, z + 4]);
    await shot.run(40);
    await shot.shoot(`bedrock/${TAG}-pit-rim`);

    // Close up on the bottom, and the pit opened out into a crater, from its rim at noon
    eyeAt([x + 2.5, bottom + 1.6, z + 5.5], [x + 4, bottom, z + 3.5]);
    await shot.run(40);
    await shot.shoot(`bedrock/${TAG}-close`);
    // A bowl round the pit, narrowing in steps to its floor
    for (let y = ground - 1; y >= bottom; y--) {
      const r = 7 + (y - bottom) * 0.5;
      for (let dz = -Math.ceil(r); dz <= r; dz++)
        for (let dx = -Math.ceil(r); dx <= r; dx++) if (dx * dx + dz * dz < r * r) scene.put(x + 4 + dx, y, z + 4 + dz, Kind.air);
      await shot.run(1);
    }
    eyeAt([x + 4, ground + 30, z + 34], [x + 4, bottom, z + 4]);
    await shot.run(60);
    await shot.shoot(`bedrock/${TAG}-crater`);
    // A charge at its floor takes nothing from the bedrock
    scene.blast([x + 4, bottom, z + 4], 5);
    for (let n = 0; n < 90; n++) await shot.run(1);
    log.push(`blasted at the bottom: cell 0 ${blocks.get(x + 4, 0, z + 4)}, ground ${blocks.ground(x + 4, z + 4)}`);

    // A crater dug into the seabed off the coast, the sea let in over its floor, seen from in it
    const seas: [number, number][] = [];
    for (let dz = -3072; dz <= 3072; dz += 128)
      for (let dx = -3072; dx <= 3072; dx += 128)
        if (Math.hypot(dx, dz) > 256 && terrain.heightAt(x + dx, z + dz) === SEA) seas.push([x + dx, z + dz]);
    seas.sort((a, b) => Math.hypot(a[0] - x, a[1] - z) - Math.hypot(b[0] - x, b[1] - z));
    for (const [bx, bz] of seas.slice(0, 8)) {
      await place(shot, { name: 'seabed', hour: 12, at: [bx, bz], lift: 4, pitch: -0.3 });
      const bed = blocks.ground(bx, bz);
      log.push(`sea at ${bx} ${bz}: bed ${bed}`);
      if (bed > SEA - 8 || bed < 8) continue;
      const deep = await dig(bx, bz, 10, () => [bx + 5, SEA + 4, bz + 12]);
      for (let n = 0; n < 240; n++) await shot.run(1);
      log.push(`seabed: dug to ${deep}, water ${scene.fluid.waterAt(bx + 5, bz + 5)?.toFixed(1)} deep`);
      eyeAt([bx + 1, deep + 5, bz + 9], [bx + 5, deep, bz + 4]);
      await shot.run(60);
      await shot.shoot(`bedrock/${TAG}-seabed`);
      break;
    }

    // A shaft from a summit, the eye following it down
    const [sx, sz] = [3983, -8405];
    await place(shot, { name: 'summit', hour: 12, at: [sx, sz], lift: 4, pitch: -0.3 });
    const peak = blocks.ground(sx, sz);
    const floors = new Set<number>();
    const deepest = await dig(sx, sz, 3, (y) => {
      floors.add(terrain.floor);
      return [sx + 1.5, y + 2.5, sz + 1.5];
    });
    log.push(`shaft: peak ${peak}, dug to ${deepest}, floors ${[...floors].join(' ')}`);
    eyeAt([sx + 1.5, deepest + 2.5, sz + 1.5], [sx + 1.5, deepest, sz + 1.6]);
    await shot.run(40);
    await shot.shoot(`bedrock/${TAG}-shaft`);
  } finally {
    writeFileSync(outputPath(`bedrock/${TAG}.txt`), log.join('\n'));
    shot.destroy();
  }
});
