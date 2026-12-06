import { writeFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { HEIGHT, RADIUS } from '../../src/sim/player.ts';
import { QUALITY, SPAWN } from '../../src/app/scene.ts';
import { outputPath, pixelsOf, savePng, stage } from '../shoot.ts';

/**
 * The sandbox from the plain page on dawn.node: the player stands on the land at the spawn and
 * walks, then the movement's speeds from above it: a level glide, a tucked dive pulled out level,
 * and held flight. Stills go to shots/generated/sandbox/.
 */
const [WIDTH, HEIGHT_PX] = [960, 540];
type V3 = [number, number, number];

it('walks from the spawn and times glides, dives and flight', { timeout: 900_000 }, async () => {
  const shot = await stage(WIDTH, HEIGHT_PX, { ...QUALITY.medium, aim: false, seeded: true });
  const { scene } = shot;
  const { player, blocks } = scene;
  const log: Record<string, unknown> = {};
  const still = async (name: string) => savePng(`sandbox/${name}`, WIDTH, HEIGHT_PX, await pixelsOf(shot.root, shot.surface.texture));
  const eyeAt = (eye: readonly number[]) => {
    if (!player.flying) player.toggleFlying();
    player.velocity.fill(0);
    player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]), eye[2]!);
  };
  const buried = () => {
    const [px, py, pz] = player.position;
    for (let x = Math.floor(px - RADIUS); x <= Math.floor(px + RADIUS); x++)
      for (let y = Math.floor(py); y <= Math.floor(py + HEIGHT - 1e-5); y++)
        for (let z = Math.floor(pz - RADIUS); z <= Math.floor(pz + RADIUS); z++) if (blocks.solid(x, y, z)) return true;
    return false;
  };
  try {
    // Spawn: the player stands on the land once it arrives, and walks
    for (let n = 0; n < 900 && !(blocks.ready && player.grounded); n++) await shot.run(1, 0.1);
    await shot.run(60, 1 / 30);
    const start = [...player.position];
    const embedded = buried();
    player.keys.add('KeyW');
    await shot.run(60, 1 / 30);
    player.keys.delete('KeyW');
    const walked = Math.hypot(player.position[0] - start[0]!, player.position[2] - start[2]!);
    log.spawn = { start, embedded, walked, grounded: player.grounded };
    await still('spawn');

    // Movement, each run from rest on open wings at 20 cells a second, along the spawn's view
    const yaw = SPAWN.yaw;
    const [x, , z] = SPAWN.position;
    const ground = blocks.ground(Math.floor(x), Math.floor(z));
    const speed = () => Math.hypot(...player.velocity);
    const glideFrom = async (at: V3, pitch: number) => {
      eyeAt(at);
      for (let n = 0; n < 120 && !blocks.holds(Math.floor(at[0]), Math.floor(at[2])); n++) await shot.run(1, 1 / 30);
      await shot.run(10, 1 / 30);
      eyeAt(at);
      player.face(yaw, pitch);
      player.toggleFlying();
      player.openWings([-Math.sin(yaw) * 20 * Math.cos(pitch), Math.sin(pitch) * 20, -Math.cos(yaw) * 20 * Math.cos(pitch)]);
    };
    /** Runs on wings for at most `seconds`, until `done`, and gives the seconds and the top speed. */
    const glideFor = async (seconds: number, done: () => boolean = () => false) => {
      let [t, top] = [0, 0];
      for (; t < seconds && player.gliding && !done(); t += 1 / 30) {
        await shot.run(1, 1 / 30);
        top = Math.max(top, speed());
      }
      return { seconds: +t.toFixed(2), top: Math.round(top), gliding: player.gliding };
    };
    const covered = (from: V3) => () => Math.hypot(player.position[0] - from[0], player.position[2] - from[2]) >= 250;

    const levelAt: V3 = [x, ground + 60, z];
    await glideFrom(levelAt, 0);
    const level = { ...(await glideFor(12, covered(levelAt))), speed: Math.round(speed()) };
    await still('glide');

    const highAt: V3 = [x, ground + 600, z];
    player.keys.add('ShiftLeft');
    await glideFrom(highAt, -1.3);
    const dive = await glideFor(14, () => player.position[1] < ground + 160);
    player.keys.delete('ShiftLeft');
    player.face(yaw, 0);
    const pulled = { at: Math.round(speed()), oneSecond: NaN, threeSeconds: NaN };
    for (let n = 1; n <= 90 && player.gliding; n++) {
      await shot.run(1, 1 / 30);
      if (n === 30) pulled.oneSecond = Math.round(speed());
      if (n === 90) pulled.threeSeconds = Math.round(speed());
    }

    eyeAt(levelAt);
    player.face(yaw, 0);
    player.keys.add('KeyW');
    await shot.run(30, 1 / 30);
    const flight = Math.round(speed());
    player.keys.delete('KeyW');
    log.movement = { level, dive, pulled, flight };
    expect(dive.top).toBeGreaterThan(200);
    expect(pulled.threeSeconds).toBeGreaterThan(dive.top * 0.6);
    expect(log.spawn).toMatchObject({ embedded: false });
    expect(walked).toBeGreaterThan(2);
  } finally {
    writeFileSync(outputPath('sandbox/sandbox.json'), JSON.stringify(log, null, 1));
    shot.destroy();
  }
});
