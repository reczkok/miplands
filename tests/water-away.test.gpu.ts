import { expect, it, onTestFinished } from 'vitest';
import { tileKey } from '../src/bricks.ts';
import { VOLUME } from '../src/cells.ts';
import { WINDOW_TILES } from '../src/pools.ts';
import { MARGIN } from '../src/terrain.ts';
import { landed } from './shoot.ts';

const wrap = (n: number) => ((n % VOLUME) + VOLUME) % VOLUME;

it('pauses lava in its tile slot, including its flow, across a 512-cell move and return', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { loam } = shot;
  loam.holdAt([4104, 246, -2040]);
  await shot.run(25);
  const slot = wrap(-2040) * VOLUME + wrap(4104);
  const before = await loam.fluid.cells.read();
  const column = before.columns[slot]!;
  expect([column.owner.x, column.owner.y]).toEqual([4104, -2040]);
  column.lava = 1.375;
  column.melt = 0.75;
  column.lavaOut.x = 1.25;
  loam.fluid.cells.write(before);
  loam.freezeWater();

  loam.holdAt([4616, 246, -2040]);
  await shot.run(1);
  expect((await loam.fluid.cells.read()).columns[slot]!.owner.x).toBe(4616);
  loam.holdAt([4104, 246, -2040]);
  await shot.run(1);
  const back = (await loam.fluid.cells.read()).columns[slot]!;
  expect([back.owner.x, back.owner.y]).toEqual([4104, -2040]);
  expect([back.lava, back.melt, back.lavaOut.x]).toEqual([column.lava, column.melt, column.lavaOut.x]);
});

it('keeps a blocked spring after 30 seconds, without spending its requested duration', async () => {
  const shot = await landed(160, 90);
  onTestFinished(() => shot.destroy());
  const { loam } = shot;
  loam.holdAt([4104, 246, -2040]);
  await shot.run(25);
  const { fluid, terrain } = loam;
  const origin = terrain.origins[0]!;
  const x = origin.x + MARGIN + VOLUME + 8;
  const z = origin.y + MARGIN + VOLUME / 2 + 8;
  const key = (n: number) => tileKey(-6000 + n % 100, -5000 + Math.floor(n / 100));
  for (let n = 0; terrain.water.leases.free > WINDOW_TILES; n++) {
    terrain.water.leases.transition(key(n), { kind: 'claim', window: false });
  }
  let ended = 0;
  const source = fluid.stream(x, z, { water: 2, seconds: 1, ended: () => ended++ })!;
  await shot.run(630, 1 / 20);
  expect(ended).toBe(0);
  expect(terrain.claimedOf(Math.floor(x / 16), Math.floor(z / 16))).toBe(-1);

  terrain.release(-6000, -5000);
  await shot.run(100);
  expect(ended, 'the original spring runs once its tile acquires a slot').toBe(1);
  source.stop();
}, 120_000);
