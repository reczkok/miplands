import { expect, it, onTestFinished } from 'vitest';
import { Kind, VOLUME } from '../src/world/cells.ts';
import { MARGIN } from '../src/terrain/terrain.ts';
import { landed } from './shoot.ts';

const wrap = (n: number) => ((n % VOLUME) + VOLUME) % VOLUME;
const cellAt = (x: number, z: number) => wrap(z) * VOLUME + wrap(x);

async function atEdge() {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { scene } = shot;
  scene.holdAt([4104, 246, -2040]);
  for (let n = 0; n < 30 && scene.terrain.landAt(4104, -2040) === undefined; n++) await shot.run(1);
  await shot.run(4);
  const origin = scene.terrain.origins[0]!;
  const edge = origin.x + MARGIN + VOLUME;
  const z = origin.y + MARGIN + VOLUME / 2 + 8;
  const wake = async () => {
    scene.fluid.wake(edge / 16, Math.floor(z / 16));
    for (let n = 0; n < 30 && !scene.fluid.awakeSlots().some(([x, tz]) => x === edge / 16 && tz === Math.floor(z / 16)); n++)
      await shot.run(1);
    const tile = scene.fluid.awakeSlots().find(([x, tz]) => x === edge / 16 && tz === Math.floor(z / 16));
    expect(tile, 'tile beside the window has its bed').toBeDefined();
    return tile!;
  };
  return { shot, scene, edge, z, wake };
}

it('limits a roofed receiver taking flow from both the window and an awake tile', async () => {
  const {
    shot,
    scene: { fluid, terrain },
    edge,
    z,
    wake,
  } = await atEdge();
  const [, , slot, index] = await wake();
  const offset = (z & 15) * 16;
  const farGround = (await terrain.beds.read())[index * 256 + offset]!;
  const grounds = await terrain.grounds.read();
  const own = (z - terrain.origins[0]!.y - MARGIN) * VOLUME + VOLUME - 1;
  const roof = grounds[own]! + 2;
  const seeded = await fluid.cells.read();
  const receiver = seeded.columns[cellAt(edge - 1, z)]!;
  receiver.water = receiver.before = 1.99;
  receiver.ceiling = roof;
  seeded.columns[cellAt(edge - 2, z)]!.water = 8;
  fluid.cells.write(seeded);
  shot.root.device.queue.writeBuffer(shot.root.unwrap(terrain.pools), (slot * 256 + offset) * 4, new Float32Array([roof - farGround + 8]));

  let overfill = -Infinity;
  for (let n = 0; n < 4; n++) {
    await shot.run(1);
    const { columns } = await fluid.cells.read();
    overfill = Math.max(overfill, grounds[own]! + columns[cellAt(edge - 1, z)]!.water - roof);
  }
  expect(overfill, 'the combined inflow fits under the roof').toBeLessThanOrEqual(1e-5);
});

it('passes the same discharge on two decks across the edge and inside the window', async () => {
  const { shot, scene, edge, z, wake } = await atEdge();
  const { fluid, terrain } = scene;
  const starts = [edge - 17, edge - 1];
  const slab = Math.max(...starts.flatMap((x) => [terrain.landAt(x, z)!, terrain.landAt(x + 1, z)!])) + 8;
  const decks = [slab + 1, slab + 5];
  for (const x of starts) {
    for (let dx = 0; dx <= 1; dx++) {
      for (const floor of decks) scene.put(x + dx, floor - 1, z, Kind.stone);
    }
  }
  await shot.run(8);
  await wake();
  const initial = await fluid.cells.read();
  const spaceAt = (all: typeof initial, x: number, floor: number) => {
    const shelves = all.columns[cellAt(x, z)]!.shelves;
    const first = shelves & 0x1ffff;
    const space = all.spaces.slice(first, first + (shelves >>> 17)).find((s) => s.floor === floor);
    expect(space, `deck at x=${x}, floor=${floor}`).toBeDefined();
    return space!;
  };
  for (const x of starts) for (const floor of decks) spaceAt(initial, x, floor).water = 1;
  fluid.cells.write(initial);

  await shot.run(1);
  const placed = await fluid.cells.read();
  for (const floor of decks) {
    const interior = spaceAt(placed, starts[0]!, floor).kept.x;
    const crossing = spaceAt(placed, starts[1]!, floor).kept.x;
    expect(interior, 'the control channel runs').toBeGreaterThan(0);
    expect(crossing, 'the same flux crosses the edge').toBeCloseTo(interior, 5);
  }
});
