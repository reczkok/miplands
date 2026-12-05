import { expect, it } from 'vitest';
import type { Tick } from '../src/tools/brushes.ts';
import { Kind, SEA, VOLUME } from '../src/world/cells.ts';
import type { Scene } from '../src/app/scene.ts';
import { landed } from './shoot.ts';

/** The water over each column of a box, read from the GPU. */
async function waterIn(scene: Scene, x0: number, z0: number, x1: number, z1: number) {
  const cells = (await scene.fluid.cells.read()).columns;
  const depths: number[] = [];
  for (let z = z0; z < z1; z++) for (let x = x0; x < x1; x++) depths.push(cells[(((z % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((x % VOLUME) + VOLUME) % VOLUME)]!.water);
  return depths;
}

const tickOf = (brush: string, x: number, y: number, z: number, inverse = false): Tick => ({ brush, target: { x, y, z, nx: 0, ny: 1, nz: 0 }, radius: 2, strength: 1, inverse, kind: Kind.stone });

it('pours with one held pour, stops at the lift, fills a pit to a level and drains it', async () => {
  const shot = await landed(160, 90);
  const { scene } = shot;
  const [x, z] = [Math.floor(scene.player.position[0]) + 4, Math.floor(scene.player.position[2]) + 18];
  const ground = scene.blocks.ground(x, z);
  expect(ground).toBeGreaterThan(SEA + 2);
  const floor = ground - 6;
  for (let y = floor; y < ground + 4; y++) for (let dz = 0; dz < 8; dz++) for (let dx = 0; dx < 8; dx++) scene.put(x + dx, y, z + dz, Kind.air);
  await shot.run(4);
  const { brushes } = scene;
  // Two seconds of a held stroke: 40 ticks on one pour, then a lift ends it
  for (let n = 0; n < 40; n++) {
    brushes.apply(tickOf('water', x + 4, floor - 1, z + 4));
    await shot.run(3);
  }
  brushes.lift();
  await shot.run(30);
  const poured = (await waterIn(scene, x, z, x + 8, z + 8)).reduce((a, b) => a + b, 0);
  await shot.run(120);
  const later = (await waterIn(scene, x, z, x + 8, z + 8)).reduce((a, b) => a + b, 0);
  console.log('poured', poured, 'later', later);
  expect(poured).toBeGreaterThan(20);
  expect(Math.abs(later - poured)).toBeLessThan(1);
  // Fill to the top of the wall cell 3 over the floor
  const level = floor + 3;
  brushes.apply({ ...tickOf('fill', x - 1, level - 1, z + 4), target: { x: x - 1, y: level - 1, z: z + 4, nx: 1, ny: 0, nz: 0 } });
  await shot.run(60 * 20);
  const filled = await waterIn(scene, x, z, x + 8, z + 8);
  console.log('filled', Math.min(...filled), Math.max(...filled), 'want', level - floor);
  for (const depth of filled) expect(Math.abs(depth - (level - floor))).toBeLessThan(0.15);
  // It ended its pours once the basin stood at its level
  expect(brushes.filling).toBe(0);
  // Drain to a cell over the floor
  brushes.apply({ ...tickOf('fill', x - 1, floor, z + 4), target: { x: x - 1, y: floor, z: z + 4, nx: 1, ny: 0, nz: 0 } });
  await shot.run(60 * 20);
  const drained = await waterIn(scene, x, z, x + 8, z + 8);
  console.log('drained', Math.min(...drained), Math.max(...drained), 'want', 1);
  for (const depth of drained) expect(Math.abs(depth - 1)).toBeLessThan(0.15);
  expect(brushes.filling).toBe(0);
  // Strokes started and ended one after another take the pours' slots back: more than the fluid holds at once
  for (let n = 0; n < 40; n++) {
    brushes.apply(tickOf('water', x + 4, floor - 1, z + 4));
    await shot.run(2);
    const started = scene.fluid.stream(x + 0.5, z + 0.5, { seconds: 1, water: 0.1 });
    expect(started).toBeDefined();
    started!.stop();
    brushes.lift();
    await shot.run(2);
  }
  shot.destroy();
}, 300_000);
