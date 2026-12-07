import { describe, expect, it } from 'vitest';
import { mat4 } from 'wgpu-matrix';
import { LEVEL, SEA } from '../src/world/cells.ts';
import * as stiltsOf from '../src/sim/stilts.ts';

/** A round lake about the origin: dry land, a ring of shallows one and two cells deep, then deep water. */
const lake: stiltsOf.Shore = {
  landAt: (x, z) => {
    const r = Math.hypot(x, z);
    return r > 60 ? SEA + 2 : r > 52 ? SEA - 1 : r > 44 ? SEA - 2 : SEA - 6;
  },
  waterAt: () => undefined,
  revision: () => 0,
  readings: () => 0,
};
const seeded =
  (seed = 7) =>
  () =>
    (seed = (seed * 16807) % 2147483647) / 2147483647;
const depth = (x: number, z: number) => LEVEL - lake.landAt(x, z)!;
const projection = mat4.perspectiveReverseZ(Math.PI / 3, 1, 0.15, 40000);
const viewFrom = (eye: number[], toward: number[], up = [0, 1, 0]) => mat4.multiply(projection, mat4.lookAt(eye, toward, up));
const skyward = viewFrom([0, SEA + 8, 0], [0, SEA + 9, 0], [0, 0, 1]);

function populated(eye: readonly number[], shore = lake) {
  const stilts = stiltsOf.create(shore, undefined, seeded());
  for (let n = 0; n < 30; n++) stilts.update(1 / 30, eye, skyward);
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
      stilts.update(1 / 60, eye, skyward);
      if (seen.at(-1) !== stilts.runner.state(i)) seen.push(stilts.runner.state(i));
    }
    const { Wader } = stilts;
    expect(seen).toContain(Wader.alert);
    expect(seen.indexOf(Wader.flee)).toBeGreaterThan(seen.indexOf(Wader.alert));
    // It keeps away until it stands out of their reach
    expect(Math.hypot(stilt.x - eye[0]!, stilt.z - eye[2]!)).toBeGreaterThan(15);
    expect(depth(stilt.to[0]!, stilt.to[1]!)).toBeGreaterThanOrEqual(0.5);
  });

  it('wades back to the shallows when its bed rises out of the water', () => {
    const eye = [0, SEA + 2, 0];
    let raised: { x: number; z: number } | undefined;
    const shore: stiltsOf.Shore = {
      ...lake,
      landAt: (x, z) => (raised && Math.hypot(x - raised.x, z - raised.z) <= 3 ? SEA + 1 : lake.landAt(x, z)),
    };
    const { Wader, update, runner, shown, stilts } = populated(eye, shore);
    const i = stilts.findIndex((_, n) => shown(n));
    const stilt = stilts[i]!;
    raised = { x: stilt.x, z: stilt.z };
    expect(runner.state(i)).toBe(Wader.stand);
    update(1 / 60, eye, skyward);
    expect(runner.state(i)).toBe(Wader.wade);
    expect(depth(stilt.to[0]!, stilt.to[1]!)).toBeGreaterThanOrEqual(0.5);
    for (let n = 0; n < 20 * 60 && Math.hypot(stilt.x - raised.x, stilt.z - raised.z) <= 3; n++) update(1 / 60, eye, skyward);
    expect(shown(i)).toBe(true);
    expect(Math.hypot(stilt.x - raised.x, stilt.z - raised.z)).toBeGreaterThan(3);
    expect(LEVEL - shore.landAt(stilt.x, stilt.z)!).toBeGreaterThan(0);
  });

  it.each(['water', 'land'] as const)('read again a square that had no home once its %s floods it', (by) => {
    const eye = [0, SEA + 2, 0];
    let [flooded, revision, readings] = [false, 0, 0];
    // A pond in the dry square east of the lake
    const pond = (x: number, z: number) => flooded && Math.hypot(x - 240, z - 80) < 24;
    const east = (x: number, z: number) => x >= 160 && x < 320 && z >= 0 && z < 160;
    const shore: stiltsOf.Shore = {
      landAt: (x, z) => (by === 'land' && pond(x, z) ? SEA - 1 : lake.landAt(x, z)),
      // The window's water over that square, dry until it floods
      waterAt: (x, z) => (by === 'water' && east(x, z) ? (pond(x, z) ? 1 : 0) : undefined),
      revision: () => revision,
      readings: () => readings,
    };
    const stilts = populated(eye, shore);
    const homes = () => stilts.homes().filter(({ x, z }) => east(x, z));
    expect(homes()).toEqual([]);
    flooded = true;
    if (by === 'water') readings++;
    else {
      // The dig's change, which the land's reads show only from its revision
      stilts.forget([224, 0, 64, 256, 64, 96], 1);
      for (let n = 0; n < 30; n++) stilts.update(1 / 30, eye, skyward);
      expect(homes()).toEqual([]);
      revision = 1;
    }
    for (let n = 0; n < 30; n++) stilts.update(1 / 30, eye, skyward);
    expect(homes()).toHaveLength(1);
    expect(homes()[0]!.size).toBeGreaterThan(0);
  });

  it('defers a flooded home until it is out of view and past the freeze distance', () => {
    let readings = 0;
    const pond = (x: number, z: number) => x >= 64 && x < 96 && z >= 64 && z < 96;
    // The shallow strip reaches the far eye between the square's samples.
    const strip = (x: number, z: number) => x >= 40 && x < 64 && z >= 75 && z < 76;
    const shore: stiltsOf.Shore = {
      ...lake,
      landAt: () => SEA - 1,
      waterAt: (x, z) => (readings > 0 && (pond(x, z) || strip(x, z)) ? 1 : 0),
      readings: () => readings,
    };
    const far = [42, SEA + 1, 75.5];
    const near = [68, SEA + 1, 76];
    const east = viewFrom(far, [76, SEA + 1, 76]);
    const westFrom = (eye: number[]) => viewFrom(eye, [eye[0]! - 1, eye[1]!, eye[2]!]);
    const stilts = populated(far, shore);
    const members = () => stilts.stilts.filter((_, i) => stilts.shown(i));
    expect(stilts.homes()).toEqual([]);

    readings++;
    stilts.update(1 / 60, far, east);
    expect(stilts.homes()).toEqual([{ x: 76, z: 76, size: 0 }]);
    expect(members()).toHaveLength(0);

    // The center misses the side of the view, but the spawn bounds still overlap it.
    const edge = viewFrom(far, [far[0]! + 1, far[1]!, far[2]! + Math.tan((34 * Math.PI) / 180)]);
    stilts.update(1 / 60, far, edge);
    expect(members()).toHaveLength(0);

    stilts.update(1 / 60, near, westFrom(near));
    expect(members()).toHaveLength(0);

    stilts.update(1 / 60, far, westFrom(far));
    expect(members()).toHaveLength(3);
  });

  it('folds at night and stands again after daylight returns', () => {
    const eye = [0, SEA + 2, 0];
    const { Wader, update, daylight, runner, shown, stilts } = populated(eye);
    const i = stilts.findIndex((_, n) => shown(n));
    const stilt = stilts[i]!;
    daylight(true);
    for (let n = 0; n < 240; n++) update(1 / 60, eye, skyward);
    expect(runner.state(i)).toBe(Wader.fold);
    expect(stilt.fold).toBeGreaterThan(0.99);

    daylight(false);
    update(1 / 60, eye, skyward);
    expect(runner.state(i)).toBe(Wader.rise);
    for (let n = 0; n < 180; n++) update(1 / 60, eye, skyward);
    expect(runner.state(i)).toBe(Wader.stand);
    expect(stilt.fold).toBeLessThan(0.01);
  });

  it('wade and flee smoothly, their feet always under their hips', () => {
    const stilts = populated([0, SEA + 2, 0]);
    const i = stilts.stilts.findIndex((_, n) => stilts.shown(n));
    const stilt = stilts.stilts[i]!;
    const out = Math.atan2(stilt.z, stilt.x);
    const eye = [stilt.x + Math.cos(out) * 10, SEA + 2, stilt.z + Math.sin(out) * 10];
    const dt = 1 / 60;
    const worst = { bed: 0, water: 0, accel: 0, foot: -Infinity };
    let [bed, water, x, z, speed] = [stilt.bed, stilt.water, stilt.x, stilt.z, 0];
    let fled = false;
    for (let n = 0; n < 20 * 60; n++) {
      stilts.update(dt, eye, skyward);
      fled ||= stilts.runner.state(i) === stilts.Wader.flee;
      const now = Math.hypot(stilt.x - x, stilt.z - z) / dt;
      worst.bed = Math.max(worst.bed, Math.abs(stilt.bed - bed));
      worst.water = Math.max(worst.water, Math.abs(stilt.water - water));
      worst.accel = Math.max(worst.accel, Math.abs(now - speed) / dt);
      for (const foot of stilt.feet) worst.foot = Math.max(worst.foot, foot.y - stilt.bed);
      [bed, water, x, z, speed] = [stilt.bed, stilt.water, stilt.x, stilt.z, now];
    }
    expect(fled).toBe(true);
    // The hips ride over the bed: a step never lifts them, a column never jolts them, and a foot clears the water short of them
    expect(worst.bed).toBeLessThan(0.05);
    expect(worst.water).toBeLessThan(0.05);
    expect(worst.foot).toBeLessThan(stiltsOf.HIP - 1);
    // In cells a second squared, where taking up a pace at once would be a hundred
    expect(worst.accel).toBeLessThan(8);
  });
});
