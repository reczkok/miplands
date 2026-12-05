import { expect, it, onTestFinished } from 'vitest';
import { type EditDraft, stampIndex, type Shape } from '../src/world/blocks.ts';
import { create as makeBricks, Mode, ruleOf, SIDE, tileKey } from '../src/world/bricks.ts';
import { Kind } from '../src/world/cells.ts';
import { recordIn } from '../src/water/pools.ts';
import { landed } from './shoot.ts';

function sphere(x: number, y: number, z: number, radius: number) {
  const size = radius * 2 + 1;
  const min = [x - radius, y - radius, z - radius] as const;
  const bits = new Uint32Array(Math.ceil(size ** 3 / 32));
  const edits = new Map<number, { bx: number; by: number; bz: number; cells: number[] }>();
  for (let dy = -radius; dy <= radius; dy++) for (let dz = -radius; dz <= radius; dz++) {
    const wide = Math.floor(Math.sqrt(radius ** 2 - dy ** 2 - dz ** 2));
    for (let dx = -wide; dx <= wide; dx++) {
      const px = x + dx;
      const py = y + dy;
      const pz = z + dz;
      const at = stampIndex(dx + radius, dy + radius, dz + radius, size, size);
      bits[at >>> 5]! |= 1 << (at & 31);
      const bx = Math.floor(px / SIDE);
      const by = Math.floor(py / SIDE);
      const bz = Math.floor(pz / SIDE);
      const key = tileKey(bx, bz) * 256 + by;
      let edit = edits.get(key);
      if (!edit) edits.set(key, edit = { bx, by, bz, cells: [] });
      edit.cells.push(px - bx * SIDE + SIDE * (pz - bz * SIDE + SIDE * (py - by * SIDE)));
    }
  }
  const store = makeBricks();
  for (const { bx, by, bz, cells } of edits.values()) {
    store.lay(bx, by, bz, Uint16Array.from(cells), cells.length, ruleOf(Kind.stone, Mode.fill));
  }
  const shape: Shape = { min, size: [size, size, size], bits, kind: Kind.stone, mode: Mode.fill };
  const draft: EditDraft = {
    revision: 1,
    bricks: [...edits.values()].map(({ bx, by, bz }) => [bx, by, bz, store.brick(bx, by, bz)]),
    openings: [],
  };
  return { shape, draft };
}

it('admits a radius-48 stone Fill using known plain and forest voxel kinds', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  const { blocks, terrain } = scene;
  scene.freezeWater();

  for (const [label, cx, seedY, cz] of [['plain', 4104, 246, -2040], ['forest', -20, 255, -4004]] as const) {
    scene.holdAt([cx, seedY, cz]);
    await shot.run(22);
    const y = blocks.ground(cx, cz) + 35;
    scene.holdAt([cx, y + 10, cz]);
    await shot.run(20);
    const { shape, draft } = sphere(cx, y, cz, 48);
    const result = await terrain.water.reserveEdit(draft);
    expect(result.kind, label).toBe('granted');
    if (result.kind !== 'granted') throw new Error(`${label} has room for the sphere`);
    const tiles = new Map<number, readonly [number, number]>();
    for (const [bx, , bz] of draft.bricks) tiles.set(tileKey(bx, bz), [bx, bz]);
    const bound = [...tiles.keys()].reduce((sum, key) => sum + terrain.water.admissions.pendingBound(key), 0);
    result.commit();
    blocks.stamp([shape]);
    await shot.run(70);
    expect(blocks.working).toBe(false);

    const words = (await terrain.pools.read()).words;
    let derived = 0;
    for (const [bx, bz] of tiles.values()) {
      const slot = terrain.claimedOf(bx, bz);
      for (let lane = 0; lane < SIDE * SIDE; lane++) {
        let n = 0;
        while (recordIn(words, slot, lane, n) !== undefined) n++;
        derived += n;
      }
    }
    expect(derived, label).toBeGreaterThan(0);
    expect(bound, label).toBeGreaterThanOrEqual(derived);
    expect(bound / derived, label).toBeLessThan(3);
    process.stderr.write(`${label}: bounds ${bound}, GPU derived ${derived}, factor ${(bound / derived).toFixed(3)}\n`);
  }
}, 90_000);
