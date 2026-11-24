import { writeFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { HEIGHT, RADIUS } from '../src/player.ts';
import { QUALITY } from '../src/scene.ts';
import { outputPath, pixelsOf, savePng, stage } from './shoot.ts';

/**
 * The sandbox from the plain page on dawn.node: the player stands on the monument and walks off
 * it, three pillars set in a line link to each other, and the movement's speeds: a level glide, one
 * pushed along a link's field and turned out of it, a tucked dive pulled out level, and held
 * flight in and out of a field. Stills go to shots/generated/sandbox/.
 */
const [WIDTH, HEIGHT_PX] = [960, 540];
type V3 = [number, number, number];

it('walks, links three pillars in a line and goes fast along them', { timeout: 900_000 }, async () => {
  const shot = await stage(WIDTH, HEIGHT_PX, { ...QUALITY.medium, aim: false, seeded: true });
  const { loam } = shot;
  const { player, blocks, pillars } = loam;
  const log: Record<string, unknown> = {};
  const still = async (name: string) => savePng(`sandbox/${name}`, WIDTH, HEIGHT_PX, await pixelsOf(shot.root, shot.surface.texture));
  const face = (eye: readonly number[], target: readonly number[]) => {
    const [dx, dy, dz] = [target[0]! - eye[0]!, target[1]! - eye[1]!, target[2]! - eye[2]!];
    player.face(Math.atan2(-dx, -dz), Math.atan2(dy, Math.hypot(dx, dz)));
  };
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
    // Spawn: the monument stands under the player, who walks off its top
    for (let n = 0; n < 900 && !pillars.home; n++) await shot.run(1, 0.1);
    await shot.run(60, 1 / 30);
    const home = pillars.home!;
    const start = [...player.position];
    const embedded = buried();
    player.keys.add('KeyW');
    await shot.run(60, 1 / 30);
    player.keys.delete('KeyW');
    const walked = Math.hypot(player.position[0] - start[0]!, player.position[2] - start[2]!);
    log.spawn = { home, start, embedded, walked, grounded: player.grounded };
    await still('spawn');

    // Three pillars in a line, about 240 cells apart, on the first bearing from the monument where
    // each finds ground it may stand on near its mark
    const sites: V3[] = [];
    const tried: unknown[] = [];
    for (let bearing = 0; bearing < 16 && sites.length < 3; bearing++) {
      sites.length = 0;
      const turn = (bearing / 16) * Math.PI * 2;
      for (const out of [60, 300, 540]) {
        const mark = [home.x + Math.cos(turn) * out, home.z + Math.sin(turn) * out];
        eyeAt([mark[0]!, 0, mark[1]!]);
        await shot.run(1, 1 / 30);
        const ground = blocks.holds(Math.floor(mark[0]!), Math.floor(mark[1]!)) ? blocks.ground(Math.floor(mark[0]!), Math.floor(mark[1]!)) : (loam.terrain.heightAt(mark[0]!, mark[1]!) ?? 0);
        const eye = [mark[0]!, ground + 14, mark[1]!];
        eyeAt(eye);
        for (let n = 0; n < 120 && !blocks.holds(Math.floor(mark[0]!), Math.floor(mark[1]!)); n++) await shot.run(1, 1 / 30);
        await shot.run(10, 1 / 30);
        let found: V3 | undefined;
        for (let ring = 4; ring <= 20 && !found; ring += 4) {
          for (let k = 0; k < 8 && !found; k++) {
            const [x, z] = [mark[0]! + Math.cos((k / 8) * Math.PI * 2) * ring, mark[1]! + Math.sin((k / 8) * Math.PI * 2) * ring];
            face(player.eye, [x, blocks.ground(Math.floor(x), Math.floor(z)) - 0.5, z]);
            await shot.run(1, 1 / 30);
            const aim = pillars.aim();
            if (aim?.ok) found = [aim.x, aim.y, aim.z];
          }
        }
        tried.push({ bearing, out, found });
        if (!found) break;
        sites.push(found);
      }
    }
    log.tried = tried;
    expect(sites.length).toBe(3);
    const before = pillars.nodes.length;
    for (const [i, [x, y, z]] of sites.entries()) {
      eyeAt([x + 0.5, y + 14, z + 7.5]);
      await shot.run(4, 1 / 30);
      face(player.eye, [x + 0.5, y - 0.5, z + 0.5]);
      pillars.hold();
      await shot.run(2, 1 / 30);
      pillars.release();
      for (let n = 0; n < 200 && (pillars.standing || pillars.nodes.length < before + i + 1); n++) await shot.run(1, 1 / 30);
      await shot.run(30, 1 / 30);
    }
    const nodes = pillars.nodes.slice(before).map((node) => node.at);
    const { links } = pillars.debug();
    const linked = (a: number, b: number) => links.some((one) => one.arrived && ((one.a === before + a && one.b === before + b) || (one.a === before + b && one.b === before + a)));
    log.pillars = { sites, nodes, links, line: [linked(0, 1), linked(1, 2), linked(0, 2)] };
    expect(nodes.length).toBe(3);
    expect(linked(0, 1) && linked(1, 2)).toBe(true);
    // From the side and above, looking at the first link, then close by the second pillar
    const [a, b] = [nodes[0]!, nodes[1]!];
    const across = [-(b[2] - a[2]) / Math.hypot(b[0] - a[0], b[2] - a[2]), (b[0] - a[0]) / Math.hypot(b[0] - a[0], b[2] - a[2])];
    const middle = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
    const sideways = [middle[0]! + across[0]! * 160, middle[1]! + 90, middle[2]! + across[1]! * 160];
    eyeAt(sideways);
    face(sideways, middle);
    await shot.run(30, 1 / 30);
    await still('line');
    const close = [b[0] + across[0]! * 22, b[1] + 4, b[2] + across[1]! * 22];
    eyeAt(close);
    face(close, [b[0], b[1] - 8, b[2]]);
    await shot.run(30, 1 / 30);
    await still('pillar');

    // Movement, each run from rest on open wings at 20 cells a second: a level glide beside the
    // line, out of its field; one along the line, in it, which then turns away and leaves it; a
    // tucked dive pulled out level; and held flight, out of the field and in it
    const [p, q, r] = nodes as [V3, V3, V3];
    const way = [q[0] - p[0], q[2] - p[2]];
    const yawAlong = Math.atan2(-way[0]!, -way[1]!);
    const side = [-way[1]! / Math.hypot(...way), way[0]! / Math.hypot(...way)];
    const speed = () => Math.hypot(...player.velocity);
    const glideFrom = async (at: V3, yaw: number, pitch: number) => {
      eyeAt(at);
      for (let n = 0; n < 120 && !blocks.holds(Math.floor(at[0]), Math.floor(at[2])); n++) await shot.run(1, 1 / 30);
      await shot.run(10, 1 / 30);
      eyeAt(at);
      player.face(yaw, pitch);
      player.toggleFlying();
      player.openWings([-Math.sin(yaw) * 20 * Math.cos(pitch), Math.sin(pitch) * 20, -Math.cos(yaw) * 20 * Math.cos(pitch)]);
    };
    /** Runs on wings for at most `seconds`, until `done`, and gives the seconds, the top speed and whether a field pushed at any time. */
    const glideFor = async (seconds: number, done: () => boolean = () => false) => {
      let [t, top, pushed] = [0, 0, false];
      for (; t < seconds && player.gliding && !done(); t += 1 / 30) {
        await shot.run(1, 1 / 30);
        top = Math.max(top, speed());
        pushed ||= pillars.field !== undefined;
      }
      return { seconds: +t.toFixed(2), top: Math.round(top), pushed, gliding: player.gliding };
    };
    const covered = (from: V3) => () => Math.hypot(player.position[0] - from[0], player.position[2] - from[2]) >= 250;

    const besideAt: V3 = [p[0] + side[0]! * 80, Math.max(p[1], q[1]) + 30, p[2] + side[1]! * 80];
    await glideFrom(besideAt, yawAlong, 0);
    const level = { ...(await glideFor(12, covered(besideAt))), speed: Math.round(speed()) };

    const alongAt: V3 = [p[0], p[1] + 6, p[2]];
    await glideFrom(alongAt, yawAlong, Math.atan2(q[1] - p[1], Math.hypot(...way)));
    const field = { ...(await glideFor(12, covered(alongAt))), speed: Math.round(speed()) };
    await still('field');
    // Turned 70 degrees off the line, the wings carry the body out of the field and it slows, read
    // at 1 and 2.5 seconds, before it meets the land
    player.face(yawAlong + 1.2, 0);
    const path: unknown[] = [];
    const turned = { start: Math.round(speed()), out: NaN, oneSecond: NaN, later: NaN, offView: NaN };
    for (let n = 1; n <= 90 && player.gliding; n++) {
      await shot.run(1, 1 / 30);
      if (Number.isNaN(turned.out) && pillars.field === undefined) turned.out = +(n / 30).toFixed(2);
      if (n === 30) {
        turned.oneSecond = Math.round(speed());
        const view = [-Math.sin(yawAlong + 1.2), -Math.cos(yawAlong + 1.2)];
        turned.offView = +((Math.acos((player.velocity[0] * view[0]! + player.velocity[2] * view[1]!) / Math.hypot(player.velocity[0], player.velocity[2])) * 180) / Math.PI).toFixed(1);
      }
      if (n === 75) turned.later = Math.round(speed());
      if (n % 15 === 0) path.push({ n, speed: Math.round(speed()), over: Math.round(player.position[1] - blocks.ground(Math.floor(player.position[0]), Math.floor(player.position[2]))) });
    }

    const highAt: V3 = [r[0], r[1] + 600, r[2]];
    player.keys.add('ShiftLeft');
    await glideFrom(highAt, yawAlong + Math.PI, -1.3);
    const dive = await glideFor(14, () => player.position[1] < r[1] + 160);
    player.keys.delete('ShiftLeft');
    player.face(yawAlong + Math.PI, 0);
    const pulled = { at: Math.round(speed()), oneSecond: NaN, threeSeconds: NaN };
    for (let n = 1; n <= 90 && player.gliding; n++) {
      await shot.run(1, 1 / 30);
      if (n === 30) pulled.oneSecond = Math.round(speed());
      if (n === 90) pulled.threeSeconds = Math.round(speed());
    }

    const flown = async (at: V3) => {
      eyeAt(at);
      player.face(yawAlong, Math.atan2(q[1] - p[1], Math.hypot(...way)));
      player.keys.add('KeyW');
      await shot.run(30, 1 / 30);
      const held = Math.round(speed());
      player.keys.delete('KeyW');
      return held;
    };
    const flight = { level: await flown(besideAt), field: await flown(alongAt) };
    log.movement = { level, field, turned, path, dive, pulled, flight };
    expect(level.pushed).toBe(false);
    expect(field.pushed).toBe(true);
    expect(field.seconds).toBeLessThan(level.seconds);
    expect(turned.out).toBeLessThan(3);
    expect(turned.offView).toBeLessThan(15);
    expect(turned.later).toBeLessThan(turned.oneSecond);
    expect(dive.top).toBeGreaterThan(200);
    expect(pulled.threeSeconds).toBeGreaterThan(dive.top * 0.6);
    expect(flight.field).toBeGreaterThan(flight.level * 1.5);
    expect(log.spawn).toMatchObject({ embedded: false });
    expect(walked).toBeGreaterThan(2);
  } finally {
    writeFileSync(outputPath('sandbox/sandbox.json'), JSON.stringify(log, null, 1));
    shot.destroy();
  }
});
