import { recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import { Kind, SEA } from '../src/world/cells.ts';
import * as wispsOf from '../src/sim/wisps.ts';

it('keeps a caught wisp caught and a spot read near the body where it is, and reads the others again once the maps show a change', () => {
  const { root } = recordingRoot();
  const ridges = (shift: number) => (x: number, z: number) => SEA + 40 + 12 * Math.sin((x + shift) / 23) * Math.cos(z / 29);
  let [height, revision] = [ridges(0), 0];
  const wisps = wispsOf.create(root, {
    surfaceAt: (x, z) => ({ height: height(x, z), kind: Kind.stone }),
    heightAt: (x, z) => height(x, z),
    get mapsRevision() {
      return revision;
    },
  });
  const away = (at: readonly number[], body: readonly number[]) => Math.hypot(at[0]! - body[0]!, at[2]! - body[2]!);
  const start = [0, SEA + 60, 0];
  wisps.update(1 / 60, start);
  const nearest = wisps.around(start).sort((a, b) => away(a, start) - away(b, start))[0]!;
  const body = [nearest[0], nearest[1] - 0.9, nearest[2]];
  expect(wisps.update(1 / 60, body)).toEqual(nearest);
  const before = wisps.around(body).map((at) => at.join());

  // The land changes everywhere, and the maps show it from revision 1
  height = ridges(37);
  wisps.forget([-2000, 0, -2000, 2000, 256, 2000], 1);
  wisps.update(1 / 60, body);
  expect(wisps.around(body).map((at) => at.join())).toEqual(before);
  revision = 1;
  wisps.update(1 / 60, body);
  const after = new Set(wisps.around(body).map((at) => at.join()));
  expect(wisps.found).toBe(1);
  // Nothing shows in the caught wisp's square
  const square = (at: readonly number[]) => `${Math.floor(at[0]! / wispsOf.SQUARE)},${Math.floor(at[2]! / wispsOf.SQUARE)}`;
  expect([...after].map((at) => square(at.split(',').map(Number)))).not.toContain(square(nearest));
  const near = before.filter((at) => away(at.split(',').map(Number), body) < 250);
  const far = before.filter((at) => away(at.split(',').map(Number), body) > 600);
  expect(near.length).toBeGreaterThan(0);
  expect(near.every((at) => after.has(at))).toBe(true);
  expect(far.filter((at) => !after.has(at)).length).toBeGreaterThan(far.length / 2);
  root.destroy();
});
