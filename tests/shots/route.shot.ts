import { expect, it } from 'vitest';
import { padReadsOf } from '../../src/tools/brushes.ts';
import { Kind } from '../../src/world/cells.ts';
import * as padOf from '../../src/tools/level.ts';
import { landed } from '../shoot.ts';

/**
 * The acceptance route's steps that need the real world, on dawn.node: Level on a lakebed from the
 * shore, low over the water, resized and applied; again from under the water; and Fill aimed
 * where its basin is open, which says why before anything pours. Stills in
 * shots/generated/route-*.png; route.test.ts has the rest.
 */
it('levels a lakebed from the shore and from under the water, and tells why an open basin will not fill', async () => {
  const shot = await landed(1280, 720);
  const { scene } = shot;
  const { player, brushes, blocks } = scene;
  if (!player.flying) player.toggleFlying();
  scene.freezeHour();
  scene.day.hour = 10;
  const [sx, sz] = [Math.floor(player.position[0]!), Math.floor(player.position[2]!)];
  const waterAt = (x: number, z: number) => brushes.land.waterAt(x, z) ?? 0;
  const bedOf = (x: number, z: number) => blocks.ground(x, z);
  /** Puts the eye at `x, y, z` looking at the top of the column `tx, tz`. */
  const eyeAt = async (x: number, y: number, z: number, tx: number, tz: number) => {
    player.position.splice(0, 3, x, y, z);
    await shot.run(1);
    const [dx, dy, dz] = [tx + 0.5 - player.eye[0]!, bedOf(tx, tz) - 0.5 - player.eye[1]!, tz + 0.5 - player.eye[2]!];
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
    await shot.run(3);
  };
  /** Applies the frame's ticks and runs until the land took them. */
  const apply = async () => {
    let count = 0;
    for (const tick of brushes.ticks(1 / 60, Kind.stone)) count += brushes.apply(tick) ? 1 : 0;
    for (let n = 0; n < 120 && (blocks.working || blocks.waiting); n++) await shot.run(1);
    await shot.run(4);
    return count;
  };
  /** The tops of the columns a plan levels, against its level. */
  const off = (plan: padOf.Plan) => {
    let wrong = 0;
    plan.classes.forEach((kind, n) => {
      if (kind !== padOf.Class.cut && kind !== padOf.Class.fill && kind !== padOf.Class.keep) return;
      const [x, z] = [plan.x0 + (n % plan.width), plan.z0 + Math.floor(n / plan.width)];
      if (blocks.groundNear(x, z, plan.levels[n]! + 2) !== plan.levels[n]) wrong++;
    });
    return wrong;
  };

  // A lakebed: a column with water three or more deep, the shore 20 back to the south
  let lake: [number, number] | undefined;
  for (let n = 0; n < 1600 && !lake; n++) {
    const [x, z] = [sx + ((n % 40) - 20) * 3, sz + (Math.floor(n / 40) - 20) * 3];
    if (blocks.holds(x, z) && blocks.holds(x, z + 24) && waterAt(x, z) >= 3) lake = [x, z];
  }
  expect(lake, 'a lake near the start').toBeDefined();
  const [lx, lz] = lake!;
  const surface = bedOf(lx, lz) + waterAt(lx, lz);
  if (!brushes.on) brushes.toggle();
  brushes.choose('level');
  brushes.setRadius(9);
  await eyeAt(lx + 0.5, surface + 4, lz + 20.5, lx, lz);
  expect(brushes.target).toMatchObject({ found: true, ny: 1 });
  const aimed = { x: brushes.target.x, z: brushes.target.z };
  expect(waterAt(aimed.x, aimed.z), 'the aim is under water').toBeGreaterThan(0);
  brushes.press(false);
  brushes.turn(1, 'radius');
  await shot.run(4);
  const shore = brushes.pad;
  console.log('shore', JSON.stringify(shore), brushes.describe());
  expect(shore).toMatchObject({ is: 'ready', lake: true });
  expect(brushes.radius).toBe(13);
  await shot.shoot('route-shore-sampled');
  const shorePlan = padOf.planOf(padReadsOf(brushes.land), brushes.target.x, brushes.target.z, brushes.target.y, 13, shore.level);
  brushes.press(false);
  expect(await apply()).toBe(1);
  brushes.lift();
  await shot.shoot('route-shore-applied');
  expect(off(shorePlan), 'columns off the level after the shore pad').toBe(0);

  // From under the water, a little east, down at the bed six over
  const [ux, uz] = [lx + 6, lz + 2];
  await eyeAt(ux + 0.5, bedOf(ux, uz) + Math.min(1.6, waterAt(ux, uz) - 0.6), uz + 6.5, ux, uz);
  expect(player.eye[1]!, 'the eye is under the water').toBeLessThan(bedOf(ux, uz) + waterAt(ux, uz));
  expect(brushes.target).toMatchObject({ found: true, ny: 1 });
  brushes.press(true);
  await shot.run(4);
  const under = brushes.pad;
  console.log('under', JSON.stringify(under), brushes.describe());
  expect(under.is).toBe('ready');
  await shot.shoot('route-under-sampled');
  const underPlan = padOf.planOf(padReadsOf(brushes.land), brushes.target.x, brushes.target.z, brushes.target.y, 13, under.level);
  brushes.press(false);
  expect(await apply()).toBe(1);
  brushes.lift();
  expect(off(underPlan), 'columns off the level after the pad under water').toBe(0);

  // Fill aimed at dry ground on a slope: the basin is open, and it says so before a press, and a press pours nothing
  let slope: [number, number] | undefined;
  for (let n = 0; n < 900 && !slope; n++) {
    const [x, z] = [sx + ((n % 30) - 15) * 3, sz + (Math.floor(n / 30) - 15) * 3];
    if (blocks.holds(x, z) && waterAt(x, z) === 0 && Math.abs(bedOf(x + 3, z) - bedOf(x - 3, z)) >= 3) slope = [x, z];
  }
  expect(slope, 'a slope near the start').toBeDefined();
  const [fx, fz] = slope!;
  brushes.choose('fill');
  await eyeAt(fx + 0.5, bedOf(fx, fz) + 14, fz + 16.5, fx, fz);
  for (let n = 0; n < 240 && brushes.aimed.status === 'searching'; n++) await shot.run(1);
  const status = brushes.aimed;
  console.log('fill', JSON.stringify(status), brushes.describe());
  expect(status.columns).toBe(0);
  expect(status.status).not.toBe('searching');
  expect(status.status).not.toBe('');
  await shot.shoot('route-fill-open');
  brushes.press(false);
  await apply();
  for (let n = 0; n < 60; n++) await shot.run(1);
  brushes.lift();
  console.log('fill after', brushes.describe());
  expect(brushes.describe()).toContain(`last ${status.status}`);
  // Fill aimed across the lake at a bank's side, over the water: the basin spills before it fills that high
  let rim: [number, number] | undefined;
  for (let d = 2; d < 60 && !rim; d++) {
    for (let k = -d; k <= d && !rim; k++) {
      for (const [x, z] of [
        [lx + k, lz - d],
        [lx + k, lz + d],
        [lx - d, lz + k],
        [lx + d, lz + k],
      ] as const) {
        if (!rim && blocks.holds(x, z) && waterAt(x, z) === 0 && bedOf(x, z) >= surface + 3) rim = [x, z];
      }
    }
  }
  expect(rim, 'a bank over the lake').toBeDefined();
  player.position.splice(0, 3, lx + 0.5, surface + 1.5 - (player.eye[1]! - player.position[1]!), lz + 0.5);
  await shot.run(1);
  player.face(Math.atan2(-(rim![0] - lx), -(rim![1] - lz)), 0);
  await shot.run(3);
  console.log('bank', JSON.stringify(brushes.target), 'rim', rim, 'surface', surface);
  expect(brushes.target).toMatchObject({ found: true, ny: 0 });
  for (let n = 0; n < 240 && brushes.aimed.status === 'searching'; n++) await shot.run(1);
  const spill = brushes.aimed;
  console.log('rim', JSON.stringify(spill), brushes.describe());
  expect(spill).toMatchObject({ columns: 0, status: 'spills over, aim lower' });
  await shot.shoot('route-fill-spills');
  brushes.toggle();
  shot.destroy();
}, 600_000);
