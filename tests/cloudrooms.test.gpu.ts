import { frames } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d } from 'typegpu';
import { expect, it, onTestFinished } from 'vitest';
import * as boxesOf from '../src/render/boxes.ts';
import * as cloudsOf from '../src/render/clouds.ts';
import { N } from '../src/render/clouds/field.ts';
import { Weather } from '../src/render/sheet.ts';
import { landed } from './shoot.ts';

it("reports what the clouds' lists lose past their rooms", async () => {
  // Rooms far under what the sky over the spawn lists, cubes and both far levels' columns
  const rooms = { cubes: 256, fine: 256, coarse: 256 };
  const shot = await landed(320, 180, { clouds: true, cloudRooms: rooms });
  await shot.run(60);
  const { clouds } = shot.scene.stats().capacity;
  shot.destroy();

  for (const [list, room] of Object.entries(rooms) as [keyof typeof rooms, number][]) {
    expect(clouds![list].room, list).toBe(room);
    expect(clouds![list].lost, list).toBeGreaterThan(0);
    expect(clouds![list].wanted - clouds![list].lost, list).toBe(room);
  }
}, 120_000);

it('parts clouds round a big blast and restores them once it clears', async () => {
  const root = await gpuRoot();
  const weather = root.createBuffer(Weather).$usage('uniform');
  const boxes = boxesOf.create(root);
  const banks = cloudsOf.create(root, weather, boxes);
  let stepDt = 1 / 60;
  const loop = frames.create(root, (frame) => banks.record(frame, d.vec3f(0, 1, 0), [0, 700, 0], 0, stepDt));
  onTestFinished(() => {
    loop.destroy();
    banks.destroy();
    boxes.destroy();
    weather.destroy();
    root.destroy();
  });

  loop.run(0);
  await root.device.queue.onSubmittedWorkDone();
  const before = await banks.columns.read();
  const hit = before.findIndex((mask) => mask !== 0);
  expect(hit).toBeGreaterThanOrEqual(0);
  const [ix, iz] = [hit % N, Math.floor(hit / N)];
  // Window starts at low = [-N/2, -N/2]; wrap texel index back to signed field column
  const colX = ((ix + N / 2) & (N - 1)) - N / 2;
  const colZ = ((iz + N / 2) & (N - 1)) - N / 2;
  banks.blast([(colX + 0.5) * cloudsOf.CUBE, 200, (colZ + 0.5) * cloudsOf.CUBE], 230);

  stepDt = 5;
  loop.run(5);
  await root.device.queue.onSubmittedWorkDone();
  expect((await banks.columns.read())[hit], 'cloud column cleared at blast peak').toBe(0);

  stepDt = 40;
  loop.run(45);
  await root.device.queue.onSubmittedWorkDone();
  expect((await banks.columns.read())[hit], 'cloud column restored once blast recovers').toBe(before[hit]);
}, 120_000);
