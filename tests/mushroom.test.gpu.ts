import { frames } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { d } from 'typegpu';
import { expect, it, onTestFinished } from 'vitest';
import * as boxesOf from '../src/render/boxes.ts';
import { lastsOf, LIFE, MOST, create } from '../src/effects/mushroom.ts';
import type { Row } from '../src/app/rows.ts';

/** A big charge's blast scale, the one a mushroom rises at. */
const SCALE = 230;
/** Steps a second of the mushroom's own clock. */
const STEPS = 50;

it("heaps no more cubes than it draws at any moment of a big charge's mushroom", async () => {
  const root = await gpuRoot();
  const boxes = boxesOf.create(root);
  const mushroom = create(root, boxes, { ready: true } as Row);
  const steps = LIFE * STEPS;
  const counts = root.createBuffer(d.arrayOf(d.u32, steps)).$usage('storage');
  let step = 0;
  const loop = frames.create(root, (frame) => {
    mushroom.record(frame, [0, 3000, 0]);
    root.unwrap(frame.encoder).copyBufferToBuffer(root.unwrap(mushroom.listed), 0, root.unwrap(counts), step * 4, 4);
  });
  onTestFinished(() => {
    loop.destroy();
    mushroom.destroy();
    boxes.destroy();
    root.destroy();
  });
  mushroom.burst([0, 64, 0], SCALE);
  const dt = lastsOf(SCALE) / steps;
  for (; step < steps; step++) loop.run((step + 1) * dt);
  const heaped = await counts.read();
  const most = Math.max(...heaped);
  expect(heaped.filter((count) => count > 0).length, 'steps that heaped cubes').toBeGreaterThan(steps / 2);
  expect(most, `the most cubes, at ${(heaped.indexOf(most) / STEPS).toFixed(2)} s on its clock`).toBeLessThanOrEqual(MOST);
}, 120_000);
