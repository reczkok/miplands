import { it } from 'vitest';
import { landed } from '../shoot.ts';

/**
 * The brushes' flat rings on dawn.node: Sphere carving at rest and adding held on open ground, and the water
 * brush and the fill over a lake from its shore. Stills in shots/generated/ring-*.png.
 */
it('shows the flat rings', async () => {
  const shot = await landed(1280, 720);
  const { scene } = shot;
  const { player, brushes, blocks } = scene;
  if (!player.flying) player.toggleFlying();
  scene.freezeHour();
  scene.day.hour = 10;
  const [sx, sz] = [Math.floor(player.position[0]!), Math.floor(player.position[2]!)];
  const aimAt = async (x: number, z: number, back: number, up: number) => {
    const ground = blocks.ground(x, z);
    player.position.splice(0, 3, x + 0.5, ground + up, z + back + 0.5);
    await shot.run(1);
    player.face(0, Math.atan2(ground - 0.5 - player.eye[1]!, back));
    await shot.run(3);
  };
  /** The ring at rest, Sphere's carving, or held adding with `adding`. */
  const ring = async (name: string, brush: string, radius: number, adding: boolean) => {
    if (!brushes.on) brushes.toggle();
    brushes.choose(brush);
    brushes.setRadius(radius);
    if (adding) brushes.press(false);
    await shot.run(2);
    await shot.shoot(`ring-${name}`);
    brushes.lift();
  };
  let dry: [number, number] | undefined;
  for (let n = 0; n < 900 && !dry; n++) {
    const [x, z] = [sx + ((n % 30) - 15) * 3, sz + (Math.floor(n / 30) - 15) * 3];
    if (blocks.holds(x, z) && !brushes.land.waterAt(x, z)) dry = [x, z];
  }
  if (dry) {
    await aimAt(dry[0], dry[1], 18, 10);
    await ring('sphere-carve', 'sphere', 4, false);
    await ring('sphere-add', 'sphere', 4, true);
  }
  let lake: [number, number] | undefined;
  for (let n = 0; n < 1600 && !lake; n++) {
    const [x, z] = [sx + ((n % 40) - 20) * 3, sz + (Math.floor(n / 40) - 20) * 3];
    if (blocks.holds(x, z) && (brushes.land.waterAt(x, z) ?? 0) >= 2) lake = [x, z];
  }
  if (lake) {
    await aimAt(lake[0], lake[1], 16, (brushes.land.waterAt(lake[0], lake[1]) ?? 0) + 5);
    await ring('water', 'water', 6, false);
    await ring('fill', 'fill', 1, false);
  }
  shot.destroy();
}, 600_000);
