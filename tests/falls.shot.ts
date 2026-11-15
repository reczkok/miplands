import { expect, it } from 'vitest';
import { fallsBench } from './bench.ts';
import { SPAWN } from '../src/scene.ts';
import { stage } from './shoot.ts';

type Shot = Awaited<ReturnType<typeof stage>>;
type Stand = { dx: number; dz: number; up: number; yaw: number; pitch: number };
/** Before the bench, the whole of it; a trickle's foot close up; the one-cell stairs from above; the strong fall face on. */
const BENCH: Stand = { dx: 0, dz: 0, up: 2, yaw: 0, pitch: 0.12 };
const TRICKLE: Stand = { dx: 1.5, dz: 8, up: 4, yaw: -0.35, pitch: -0.75 };
const STAIRS: Stand = { dx: -2, dz: 7, up: 5, yaw: 0, pitch: -0.7 };
const STRONG: Stand = { dx: -9.5, dz: 10.5, up: 2.5, yaw: 0, pitch: 0.15 };
/** A fall this many cells high or less is a trickle over one cell; one this high or more is strong. */
const ONE_CELL = 1.5;
const STRONG_DROP = 3;
/**
 * The ridge along a strong fall, in columns this many pixels wide over this many frames a quarter
 * second apart, stands nowhere lower than this share of its middle height, but within this many
 * columns of where the fall ends.
 */
const BIN = 2;
const FRAMES = 16;
const LOWEST = 0.4;
const ENDS = 8;
/** Standing still, no frame shows more than this many foam pixels farther than two from the last frame's foam. */
const BORN = 40;

/** The waterline's falls: per pixel, whether it is foam where a fall lands, a fall's sheet, its drop and how high it stands over its foot. */
async function fallsOf(shot: Shot) {
  const { root, loam } = shot;
  const texture = root.unwrap(loam.screen.textures.waterline)!;
  const { width, height } = texture;
  const stride = Math.ceil((width * 16) / 256) * 256;
  const buffer = root.device.createBuffer({ size: stride * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = root.device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: stride }, { width, height });
  root.device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const words = new Uint32Array(buffer.getMappedRange());
  const foam = new Uint8Array(width * height);
  const sheet = new Uint8Array(width * height);
  const drop = new Float32Array(width * height);
  const over = new Float32Array(width * height);
  for (let at = 0; at < width * height; at++) {
    const word = (Math.floor(at / width) * stride) / 4 + (at % width) * 4;
    const churn = half(words[word + 2]! >>> 16);
    if (!(churn < 0)) continue;
    const [lip, foot] = [half(words[word + 3]! & 0xffff), half(words[word + 3]! >>> 16)];
    // The foam where a fall lands marks its churn below -4.5
    if (churn < -4.5) foam[at] = 1;
    else sheet[at] = 1;
    drop[at] = lip + foot;
    over[at] = foot;
  }
  buffer.destroy();
  return { width, height, foam, sheet, drop, over };
}

function half(bits: number) {
  const exponent = (bits >>> 10) & 31;
  const value = exponent === 0 ? (bits & 1023) * 2 ** -24 : exponent === 31 ? Infinity : (1 + (bits & 1023) / 1024) * 2 ** (exponent - 15);
  return bits & 0x8000 ? -value : value;
}

async function benched() {
  const shot = await stage(1280, 720, { upscale: 1 });
  const { loam } = shot;
  const { player, blocks } = loam;
  loam.day.hour = 12;
  const [sx, , sz] = SPAWN.position;
  player.toggleFlying();
  player.position.splice(0, 3, sx, 120, sz);
  for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
  const bench = fallsBench(blocks, loam.fluid, Math.floor(sx) - 16, Math.floor(sz) - 40);
  // The water finds its way down the bench
  for (let n = 0; n < 40; n++) await shot.run(30);
  /** Stands the player at `stand` before the bench for `frames` frames. */
  const stand = async (at: Stand, frames: number) => {
    if (!player.flying) player.toggleFlying();
    player.face(bench.yaw + at.yaw, at.pitch);
    for (let n = 0; n < frames; n++) {
      player.position.splice(0, 3, bench.stand[0] + at.dx, bench.stand[1] + at.up, bench.stand[2] + at.dz);
      await shot.run(1);
    }
  };
  return { shot, stand };
}

it('stands no foam at a trickle, one ridge along a strong fall, and none that pops', async () => {
  const { shot, stand } = await benched();

  // A trickle over one cell lands with no foam, where its sheet is in view
  for (const at of [TRICKLE, STAIRS]) {
    await stand(at, 30);
    const { foam, sheet, drop } = await fallsOf(shot);
    const trickles = sheet.filter((on, n) => on === 1 && drop[n]! < ONE_CELL).length;
    const foamed = foam.filter((on, n) => on === 1 && drop[n]! < ONE_CELL).length;
    expect(trickles).toBeGreaterThan(1000);
    expect(foamed).toBe(0);
  }

  // Along a strong fall the foam is one ridge, with no dip where two faces meet: the highest over
  // a few seconds, so the foam's boiling holes do not count
  await stand(STRONG, 30);
  let ridge: Float32Array | undefined;
  let fills: Uint32Array | undefined;
  for (let frame = 0; frame < FRAMES; frame++) {
    const { width, height, foam, sheet, drop, over } = await fallsOf(shot);
    ridge ??= new Float32Array(Math.ceil(width / BIN));
    fills ??= new Uint32Array(Math.ceil(width / BIN));
    for (let at = 0; at < width * height; at++) {
      if (drop[at]! < STRONG_DROP) continue;
      const bin = Math.floor((at % width) / BIN);
      if (sheet[at]) fills[bin]! += 1;
      if (foam[at]) ridge[bin] = Math.max(ridge[bin]!, over[at]!);
    }
    await stand(STRONG, 15);
  }
  const runs: number[][] = [];
  fills!.forEach((filled, bin) => {
    if (filled < 5 * FRAMES) return;
    if (runs.at(-1)?.at(-1) === bin - 1) runs.at(-1)!.push(bin);
    else runs.push([bin]);
  });
  const along = runs.filter((run) => run.length > ENDS * 4).map((run) => run.slice(ENDS, -ENDS).map((bin) => ridge![bin]!));
  expect(along.length).toBeGreaterThan(0);
  for (const heights of along) {
    const middle = [...heights].sort((a, b) => a - b)[Math.floor(heights.length / 2)]!;
    expect(middle).toBeGreaterThan(0.05);
    expect(Math.min(...heights)).toBeGreaterThanOrEqual(middle * LOWEST);
  }

  // Standing still for ten seconds before the whole bench, no foam appears at once
  await stand(BENCH, 30);
  let last = await fallsOf(shot);
  let most = 0;
  for (let frame = 0; frame < 600; frame++) {
    await stand(BENCH, 1);
    const now = await fallsOf(shot);
    const { width, height } = now;
    let born = 0;
    for (let at = 0; at < width * height; at++) {
      if (!now.foam[at]) continue;
      const [x, y] = [at % width, Math.floor(at / width)];
      let near = false;
      for (let dy = -2; dy <= 2 && !near; dy++) {
        for (let dx = -2; dx <= 2 && !near; dx++) {
          const [nx, ny] = [x + dx, y + dy];
          near = nx >= 0 && ny >= 0 && nx < width && ny < height && last.foam[ny * width + nx] === 1;
        }
      }
      if (!near) born++;
    }
    most = Math.max(most, born);
    last = now;
  }
  expect(most).toBeLessThanOrEqual(BORN);
  shot.destroy();
}, 1_800_000);
