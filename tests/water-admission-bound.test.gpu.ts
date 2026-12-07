import { expect, it, onTestFinished } from 'vitest';
import { stampIndex, type Shape } from '../src/world/blocks.ts';
import { Mode, SIDE, tileKey } from '../src/world/bricks.ts';
import { Kind, VOLUME, woody } from '../src/world/cells.ts';
import * as pools from '../src/water/pools.ts';
import { landed } from './shoot.ts';

function box(x: number, y: number, z: number, width: number, height: number, kind: number, mode: number): Shape {
  const size = [width, height, width] as const;
  const bits = new Uint32Array(Math.ceil((width * width * height) / 32));
  for (let dy = 0; dy < height; dy++)
    for (let dz = 0; dz < width; dz++)
      for (let dx = 0; dx < width; dx++) {
        const bit = stampIndex(dx, dy, dz, width, width);
        bits[bit >>> 5]! |= 1 << (bit & 31);
      }
  return { min: [x, y, z], size, bits, kind, mode };
}

it('bounds GPU-derived intervals across adjacent tiles and successive edits', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const { terrain, blocks } = scene;
  const [eyeX, eyeY, eyeZ] = [-20, 255, -4004];
  scene.holdAt([eyeX!, eyeY!, eyeZ!]);
  await shot.run(22);
  scene.freezeWater();

  let seed = 95917;
  const next = (n: number) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed % n;
  };
  let tree: [number, number, number] | undefined;
  for (let dz = -32; dz <= 32 && !tree; dz++)
    for (let dx = -32; dx <= 32 && !tree; dx++) {
      const [x, z] = [eyeX! + dx, eyeZ! + dz];
      const top = blocks.ground(x, z);
      for (let y = top; y < top + 18; y++)
        if (woody(blocks.get(x, y, z))) {
          tree = [x, y, z];
          break;
        }
    }
  expect(tree, 'the conditional fill also sees a generated tree').toBeDefined();
  const bx = Math.round(tree![0] / SIDE);
  const bz = Math.round(tree![2] / SIDE);
  const x = bx * SIDE;
  const z = bz * SIDE;
  const ground = blocks.ground(x, z);
  const tiles = [
    [bx - 1, bz - 1],
    [bx, bz - 1],
    [bx - 1, bz],
    [bx, bz],
  ] as const;

  let recorded = 0;
  let listed = 0;
  for (let revision = 0; revision < 5; revision++) {
    const shapes = [
      box(x - 4, ground + 8 + revision * 3, z - 4, 8, 1, Kind.stone, Mode.all),
      box(x - 5, ground - 9 + revision, z - 5, 10, 2, Kind.air, Mode.all),
    ];
    if (revision === 2) {
      shapes.push(box(x - 4, ground - 6, z - 4, 4, 2, Kind.air, Mode.open));
      shapes.push(box(...tree!, 1, 1, Kind.stone, Mode.fill));
    }
    for (let n = 0; n < 16; n++) {
      const mode = [Mode.all, Mode.coat, Mode.fill][next(3)]!;
      const kind = [Kind.air, Kind.stone, Kind.wood][next(3)]!;
      shapes.push(box(x + next(17) - 8, ground + next(37) - 14, z + next(17) - 8, 1 + next(3), 1 + next(3), kind, mode));
    }
    scene.blocks.stamp(shapes);
    await shot.run(7);
    expect(scene.blocks.working).toBe(false);
    const resident = (await terrain.pools.read()).words;
    const living = (await scene.fluid.cells.read()).columns;
    for (const [tx, tz] of tiles) {
      const tile = blocks.bricks.tile(tx, tz);
      const slot = terrain.claimedOf(tx, tz);
      expect(slot).toBeGreaterThanOrEqual(0);
      let bed = 0;
      let live = 0;
      for (let lane = 0; lane < SIDE * SIDE; lane++) {
        let k = 0;
        while (pools.recordIn(resident, slot, lane, k) !== undefined) k++;
        bed += k;
        const cx = (tx * SIDE + (lane % SIDE) + VOLUME) & (VOLUME - 1);
        const cz = (tz * SIDE + Math.floor(lane / SIDE) + VOLUME) & (VOLUME - 1);
        live += living[cz * VOLUME + cx]!.shelves >>> 17;
      }
      recorded += bed;
      listed += live;
      const bound = pools.intervalBound(tile);
      const held = terrain.water.admissions.boundOf(tileKey(tx, tz));
      const label = `tile ${tx},${tz}, revision ${revision}, bed ${bed}, live ${live}`;
      expect(bound, label).toBeGreaterThanOrEqual(Math.max(bed, live));
      expect(held, label).toBeGreaterThanOrEqual(Math.max(bed, live));
    }
  }
  expect(recorded).toBeGreaterThan(100);
  expect(listed).toBeGreaterThan(100);
}, 40_000);
