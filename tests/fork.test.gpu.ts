import { expect, it, vi } from 'vitest';
import { stage } from './shoot.ts';

// The docs fork deletes `editor.ts`, and the terrain is made without an editor
vi.mock('../src/editor.ts', () => ({ create: () => undefined }));

it('draws the land with no editor, still and in flight', async () => {
  const shot = await stage(320, 180);
  const { loam } = shot;
  const lit = async () => {
    const pixels = await shot.pixels();
    let sum = 0;
    for (let at = 0; at < pixels.length; at += 4) sum += pixels[at]! + pixels[at + 1]! + pixels[at + 2]!;
    return sum / (pixels.length * 0.75 * 255);
  };

  await shot.run(40);
  expect(Math.min(...loam.stats().faces)).toBeGreaterThan(5_000);
  expect(await lit()).toBeGreaterThan(0.08);
  const where = await loam.terrain.where.read();
  expect([where.edits, where.patches, where.fresh, where.stamps]).toEqual([0, 0, 0, 0]);

  loam.toggleFlight();
  const flight = loam.flight!;
  for (let n = 0; n < 20 && !flight.land(); n++) await shot.run(1);
  const [x, , z] = flight.position;
  flight.hold('forward', true);
  flight.hold('fast', true);
  await shot.run(60);
  expect(Math.hypot(flight.position[0]! - x!, flight.position[2]! - z!)).toBeGreaterThan(100);
  expect(Math.min(...loam.stats().faces)).toBeGreaterThan(5_000);
  expect(await lit()).toBeGreaterThan(0.08);
  shot.destroy();
});
