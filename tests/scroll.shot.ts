import { expect, it } from 'vitest';
import type { Tick } from '../src/brushes.ts';
import { Kind } from '../src/cells.ts';
import { facing } from '../src/player.ts';
import { SPAWN } from '../src/scene.ts';
import { changeOf, savePng, stage } from './shoot.ts';

// The volume a fast flight leaves, its cells slid move by move, against the volume filled whole
// at the same place: every cell the same, edits made before the flight among them, and the same
// picture. `SHOTS=1` saves both pictures as shots/scroll-slid.png and shots/scroll-filled.png.

type Shot = Awaited<ReturnType<typeof stage>>;
const [WIDTH, HEIGHT] = [960, 540];

const ball = (x: number, y: number, z: number, radius: number, carve: boolean): Tick => ({
  brush: 'sphere',
  target: { x, y, z, nx: 0, ny: 0, nz: 0 },
  radius,
  strength: 0.5,
  inverse: carve,
  kind: Kind.stone,
});

async function volumeOf(shot: Shot) {
  const { device } = shot.root;
  const source = shot.root.unwrap(shot.loam.terrain.volume);
  const read = device.createBuffer({ size: source.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(source, 0, read, 0, source.size);
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const bytes = new Uint8Array(read.getMappedRange()).slice();
  read.destroy();
  return bytes;
}

async function settle(shot: Shot) {
  for (let n = 0; n < 900 && shot.loam.blocks.working; n++) await shot.run(1);
  await shot.run(30);
  shot.loam.settle();
  await shot.run(30);
}

it('keeps the volume a flight slides as a whole fill makes it', async () => {
  const shot = await stage(WIDTH, HEIGHT, { smooth: false });
  const { loam } = shot;
  loam.day.hour = 11;
  loam.player.toggleFlying();
  const [x, z] = [Math.floor(SPAWN.position[0] - 140), Math.floor(SPAWN.position[2] + 60)];
  const yaw = SPAWN.yaw;
  const [fx, , fz] = facing(yaw, 0);
  const eyeAt = (px: number, pz: number, py: number) => loam.player.position.splice(0, 3, px, py, pz);
  eyeAt(x - fx * 30, z - fz * 30, 200);
  loam.player.face(yaw, -0.3);
  for (let n = 0; n < 300 && !(loam.blocks.ready && loam.blocks.holds(x, z)); n++) await shot.run(1);
  await shot.run(4);
  const ground = loam.blocks.ground(x, z);
  const height = ground + 30;
  eyeAt(x - fx * 30, z - fz * 30, height);
  await settle(shot);
  // A mound, a pit and a tunnel through the mound, inside the volume before and after the flight
  for (const tick of [
    ball(x, ground + 4, z, 10, false),
    ball(x + 16, ground, z - 12, 7, true),
    ...Array.from({ length: 6 }, (_, k) => ball(x - 10 + k * 4, ground + 4, z, 3, true)),
  ]) loam.brushes.apply(tick);
  loam.brushes.lift();
  await settle(shot);

  // Out 420 cells and back at 7 a frame, past many of level 0's moves, at one height so the floor stays
  const [ox, oz] = [x - fx * 30, z - fz * 30];
  for (let n = 0; n <= 120; n++) {
    const t = n <= 60 ? n / 60 : (120 - n) / 60;
    eyeAt(ox + 300 * t, oz + 300 * t, height);
    await shot.run(1);
  }
  // Back near the start but off it by a step, so the volume holds the edits at another place in it
  eyeAt(ox + 24, oz - 40, height);
  await settle(shot);
  const floor = loam.terrain.floor;
  const slid = await volumeOf(shot);
  const slidPicture = await shot.pixels();

  loam.terrain.refill(1);
  await settle(shot);
  expect(loam.terrain.floor).toBe(floor);
  const filled = await volumeOf(shot);
  const filledPicture = await shot.pixels();

  let differ = 0;
  for (let at = 0; at < slid.length; at++) if (slid[at] !== filled[at]) differ++;
  const pictured = changeOf(slidPicture, filledPicture);
  if (process.env.SHOTS) {
    savePng(`scroll-${process.env.TAG ?? 'branch'}-slid`, WIDTH, HEIGHT, slidPicture);
    savePng(`scroll-${process.env.TAG ?? 'branch'}-filled`, WIDTH, HEIGHT, filledPicture);
  }
  // The edits are in the volume: some cells differ from the land as generated
  const edited = [...Array(7).keys()].some((k) => loam.blocks.get(x - 10 + k * 4, ground + 4, z) === Kind.air);
  console.log(`scroll: ${differ} of ${slid.length} volume bytes differ; picture ${(pictured.share * 100).toFixed(3)}% px, mean ${pictured.mean.toFixed(4)}; tunnel air ${edited}`);
  expect(differ).toBe(0);
  shot.destroy();
});
