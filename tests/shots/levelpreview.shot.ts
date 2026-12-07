import { it } from 'vitest';
import { landed } from '../shoot.ts';

/**
 * Level's preview on dawn.node: a pad over a slope, sampled at its middle so it cuts and fills,
 * seen from 30 off; and the same over a lakebed from the shore, low over the water. Grade's from
 * the slope's middle to 24 across it, live to the aim and set. Stills in shots/generated/level-*.png
 * and grade-*.png.
 */
it('shows level previews', async () => {
  const shot = await landed(1280, 720);
  const { scene } = shot;
  const { player, brushes, blocks } = scene;
  if (!player.flying) player.toggleFlying();
  scene.freezeHour();
  scene.day.hour = 10;
  const [sx, sz] = [Math.floor(player.position[0]!), Math.floor(player.position[2]!)];
  const groundOf = (x: number, z: number) => blocks.ground(x, z);
  /** The spread of the tops over a square about a column, inside the volume. */
  const spread = (x: number, z: number, half: number) => {
    let [low, high] = [Infinity, -Infinity];
    for (let dz = -half; dz <= half; dz++)
      for (let dx = -half; dx <= half; dx++) {
        if (!blocks.holds(x + dx, z + dz)) return 0;
        const top = groundOf(x + dx, z + dz);
        [low, high] = [Math.min(low, top), Math.max(high, top)];
      }
    return high - low;
  };
  const aimAt = async (x: number, z: number, back: number, up: number) => {
    const ground = groundOf(x, z);
    player.position.splice(0, 3, x + 0.5, ground + up, z + back + 0.5);
    await shot.run(1);
    const [dy, dz] = [ground - 0.5 - player.eye[1]!, -back];
    player.face(0, Math.atan2(dy, Math.abs(dz)));
    await shot.run(3);
  };
  const level = async (name: string, x: number, z: number, back: number, up: number, width: number) => {
    await aimAt(x, z, back, up);
    if (!brushes.on) brushes.toggle();
    brushes.choose('level');
    brushes.setRadius(width);
    await shot.run(2);
    await shot.shoot(`level-${name}-aiming`);
    brushes.press(false);
    await shot.run(6);
    await shot.shoot(`level-${name}-sampled`);
    console.log(name, JSON.stringify(brushes.pad), brushes.describe());
    brushes.toggle();
  };
  // A slope: the first square of 13 near the start whose tops spread 4 or more
  let slope: [number, number] | undefined;
  for (let n = 0; n < 900 && !slope; n++) {
    const [x, z] = [sx + ((n % 30) - 15) * 3, sz + (Math.floor(n / 30) - 15) * 3];
    if (spread(x, z, 6) >= 4 && !brushes.land.waterAt(x, z)) slope = [x, z];
  }
  if (slope) await level('slope', slope[0], slope[1], 28, 18, 13);
  if (slope) {
    const [x, z] = slope;
    await aimAt(x, z, 26, 20);
    if (!brushes.on) brushes.toggle();
    brushes.choose('grade');
    brushes.setRadius(3);
    // Straight down at a column, so the aim lands on its top
    const lookDown = async (at: number, along: number) => {
      brushes.show([at + 0.5, 200, along + 0.5], [0, -1, 0], 1280, 720);
      brushes.press(false);
    };
    await lookDown(x - 12, z - 6);
    await shot.run(2);
    await shot.shoot('grade-end');
    await lookDown(x + 12, z + 4);
    await shot.run(4);
    await shot.shoot('grade-ready');
    console.log('grade', JSON.stringify(brushes.grade));
    brushes.press(true);
    brushes.press(true);
    brushes.toggle();
  }
  // A lakebed: a column with water two or more deep, seen low from 24 back
  let lake: [number, number] | undefined;
  for (let n = 0; n < 1600 && !lake; n++) {
    const [x, z] = [sx + ((n % 40) - 20) * 3, sz + (Math.floor(n / 40) - 20) * 3];
    if (blocks.holds(x, z) && (brushes.land.waterAt(x, z) ?? 0) >= 2) lake = [x, z];
  }
  if (lake && !process.env.DRY) await level('lake', lake[0], lake[1], 24, (brushes.land.waterAt(lake[0], lake[1]) ?? 0) + 4, 9);
  console.log('slope', slope, 'lake', lake);
  shot.destroy();
}, 600_000);
