import { describe, expect, it } from 'vitest';
import { DRAFT } from '../src/blocks.ts';
import { SEA } from '../src/cells.ts';
import * as stiltsOf from '../src/stilts.ts';

/** A round lake about the origin: dry land, a ring of shallows one and two cells deep, then deep water. */
const lake: stiltsOf.Shore = {
  landAt: (x, z) => {
    const r = Math.hypot(x, z);
    return r > 60 ? SEA + 2 : r > 52 ? SEA - 1 : r > 44 ? SEA - 2 : SEA - 6;
  },
  waterAt: () => undefined,
};
const seeded = (seed = 7) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const depth = (x: number, z: number) => SEA - DRAFT - lake.landAt(x, z)!;

function populated(eye: readonly number[]) {
  const stilts = stiltsOf.create(lake, undefined, seeded());
  for (let n = 0; n < 30; n++) stilts.update(1 / 30, eye);
  return stilts;
}

describe('the stilts', () => {
  it('make the same homes in the shallows from the same seed and view', () => {
    const [a, b] = [populated([0, SEA + 2, 0]), populated([0, SEA + 2, 0])];
    expect(a.homes().length).toBeGreaterThan(0);
    expect(b.homes()).toEqual(a.homes());
    const placed = (stilts: stiltsOf.Stilts) => stilts.stilts.flatMap((stilt, i) => (stilts.shown(i) ? [[stilt.x, stilt.z]] : []));
    expect(placed(b)).toEqual(placed(a));
    for (const [x, z] of placed(a)) expect(depth(x!, z!)).toBeGreaterThanOrEqual(0.5);
    for (const [x, z] of placed(a)) expect(depth(x!, z!)).toBeLessThanOrEqual(2.05);
  });

  it('flee a player who comes within 15 cells until they stand further, in the shallows', () => {
    const stilts = populated([0, SEA + 2, 0]);
    const i = stilts.stilts.findIndex((_, n) => stilts.shown(n));
    const stilt = stilts.stilts[i]!;
    const out = Math.atan2(stilt.z, stilt.x);
    // On the dry shore 10 cells out from it
    const eye = [stilt.x + Math.cos(out) * 10, SEA + 2, stilt.z + Math.sin(out) * 10];
    const seen: number[] = [];
    for (let n = 0; n < 60 * 20; n++) {
      stilts.update(1 / 60, eye);
      if (seen.at(-1) !== stilts.runner.state(i)) seen.push(stilts.runner.state(i));
    }
    const { Wader } = stilts;
    expect(seen).toContain(Wader.alert);
    expect(seen.indexOf(Wader.flee)).toBeGreaterThan(seen.indexOf(Wader.alert));
    // It keeps away until it stands out of their reach
    expect(Math.hypot(stilt.x - eye[0]!, stilt.z - eye[2]!)).toBeGreaterThan(15);
    expect(depth(stilt.to[0]!, stilt.to[1]!)).toBeGreaterThanOrEqual(0.5);
  });
});
