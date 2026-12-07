import { appendFileSync, writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { mat4 } from 'wgpu-matrix';
import { SPAWN } from '../../src/app/scene.ts';
import { outputPath, depthsOf, savePng, stage } from '../shoot.ts';

const [WIDTH, HEIGHT] = [960, 540];
/**
 * The fly-through pop measure. The eye flies a straight route at a speed the player uses, TAA
 * off, and each frame is checked against the one before through the depth: a point of the last
 * frame that the new one should still show where the new one sees past it has vanished, a point
 * of the new frame the last one saw past has appeared, and a point both show whose colour jumps
 * has changed its shade. Parallax never makes the first two: what the eye sees past was there to
 * see. `SHOTS=n` saves the n worst frames into `OUT`, marked: red vanished, green appeared, blue shade;
 * `TINT=1` draws each level in its own colour.
 */
const ROUTES = [
  { name: 'still', speed: 0, lift: 18, seconds: 8 },
  { name: 'fly', speed: 45, lift: 18, seconds: 8 },
  { name: 'fast', speed: 400, lift: 90, seconds: 5 },
] as const;
const HOURS = (process.env.HOURS ?? '17.3').split(',').map(Number);
const ONLY = process.env.ROUTES?.split(',');
const OUT = process.env.OUT ?? 'fly';
const TAG = process.env.TAG ?? '';
/** How far a point may stand from the surface the other frame shows there and still be it: a share of its distance, and cells. */
const SAME = [0.005, 0.3] as const;
/** How much a channel of a point's colour may change between frames before it counts as a jump. */
const JUMP = Number(process.env.JUMP ?? 48);
const START = (process.env.START?.split(',').map(Number) ?? [SPAWN.position[0], SPAWN.position[2]]) as unknown as readonly [number, number];
const HEADING = Number(process.env.HEADING ?? SPAWN.yaw + 0.5);
/** With `STILLTIME=1` the route's frames pass no time, so only the eye moves: what still pops comes from the view. */
const STEP = process.env.STILLTIME ? 0 : 1 / 60;

it('measures pop along a flight', async () => {
  const ringsFile = outputPath(`${OUT}/rings${TAG}.txt`);
  const framesFile = outputPath(`${OUT}/frames${TAG}.txt`);
  const shot = await stage(WIDTH, HEIGHT, { smooth: Boolean(process.env.SMOOTH) });
  const { scene } = shot;
  const { player, view } = scene;
  const lines: string[] = [];
  // Every matrix the scene writes, so each frame's view and projection are known after it
  let written = { view: mat4.identity(), projection: mat4.identity() };
  const write = view.write.bind(view);
  view.write = (v, p) => {
    written = { view: mat4.clone(v), projection: mat4.clone(p) };
    write(v, p);
  };
  player.toggleFlying();
  const ground = (x: number, z: number) => scene.terrain.heightAt(x, z) ?? 0;
  const keep = Number(process.env.SHOTS ?? 4);
  /** Frames saved whatever their score, as `KEEP=167,200`, to compare one frame across builds. */
  const kept = process.env.KEEP?.split(',').map(Number) ?? [];
  if (process.env.TINT) scene.toggleLevels();

  for (const hour of HOURS) {
    for (const route of ROUTES) {
      if (ONLY && !ONLY.includes(route.name)) continue;
      const [dx, dz] = [-Math.sin(HEADING), -Math.cos(HEADING)];
      const along = (t: number) => [START[0] + dx * route.speed * t, START[1] + dz * route.speed * t] as const;
      /** The eye's height at `t`: `lift` over the highest ground within a second's flight ahead and behind, eased. */
      const heightAt = (t: number) => {
        let top = 0;
        for (let k = -4; k <= 4; k++) {
          const [x, z] = along(t + k / 8);
          top = Math.max(top, ground(x, z) * (1 - Math.abs(k) / 16));
        }
        return top + route.lift;
      };
      /** The eye's height, eased towards `heightAt` so it never steps a cell between frames as a player would not. */
      let eased = Number.NaN;
      const placeAt = (t: number) => {
        const [x, z] = along(t);
        const wanted = Math.max(heightAt(t), ground(x, z) + route.lift);
        eased = Number.isNaN(eased) ? wanted : eased + (wanted - eased) * (wanted > eased ? 0.25 : 0.05);
        player.position.splice(0, 3, x, Math.max(eased, ground(x, z) + 3) - 1.62, z);
      };
      scene.day.hour = hour;
      player.face(HEADING, -0.2);
      placeAt(0);
      for (let n = 0; n < 200 && !(scene.blocks.ready && ground(START[0], START[1]) > 0); n++) await shot.run(1);
      placeAt(0);
      await shot.run(40, 1 / 30);
      scene.day.hour = hour;
      scene.settle();
      if (process.env.HOLD && !scene.frozen.hour) scene.freezeHour();
      await shot.run(60, 1 / 60);

      const frames = Math.round(route.seconds * 60);
      let last: Frame | undefined;
      const worst: { n: number; score: number; marks: Uint8Array; pixels: Uint8Array; before: Uint8Array }[] = [];
      const totals = { vanished: 0, appeared: 0, shade: 0 };
      const byDistance = new Map<number, [number, number, number]>();
      const perFrame: string[] = [];
      for (let n = 0; n <= frames; n++) {
        placeAt(n / 60);
        await shot.run(1, STEP);
        const now = await frameOf(shot, written);
        if (last) {
          const marks = new Uint8Array(WIDTH * HEIGHT * 4);
          const counts = { vanished: 0, appeared: 0, shade: 0, square: new Map<number, number>() };
          compare(last, now, marks, counts, 'vanished', byDistance);
          compare(now, last, marks, counts, 'appeared', byDistance);
          totals.vanished += counts.vanished;
          totals.appeared += counts.appeared;
          totals.shade += counts.shade;
          const score = counts.vanished + counts.appeared + counts.shade;
          perFrame.push(`${n}:${counts.vanished}/${counts.appeared}/${counts.shade}@${now.eye[1].toFixed(2)}`);
          const rings = [...counts.square.entries()]
            .filter(([, c]) => c > 200)
            .sort((a, b) => a[0] - b[0])
            .map(([k, c]) => `${k}:${c}`)
            .join(' ');
          if (rings) appendFileSync(ringsFile, `${route.name} ${n} ${rings}\n`);
          if (n > 12 || kept.includes(n))
            worst.push({ n, score: kept.includes(n) ? Infinity : score, marks, pixels: now.pixels, before: last.pixels });
          worst.sort((a, b) => b.score - a.score);
          worst.length = Math.min(worst.length, keep);
        }
        last = now;
      }
      const tag = `${route.name}-${hour}${TAG}`;
      for (const { n, marks, pixels, before } of worst) {
        savePng(`${OUT}/${tag}-${n}`, WIDTH, HEIGHT, overlay(pixels, marks));
        savePng(`${OUT}/${tag}-${n}-before`, WIDTH, HEIGHT, before);
        savePng(`${OUT}/${tag}-${n}-after`, WIDTH, HEIGHT, pixels);
      }
      const per = (count: number) => (count / frames).toFixed(0);
      const bands = [...byDistance.entries()]
        .sort((a, b) => a[0] - b[0])
        .filter(([, c]) => c[0] + c[1] + c[2] > frames)
        .map(([band, c]) => `${band}:${per(c[0])}/${per(c[1])}/${per(c[2])}`)
        .join(' ');
      lines.push(
        `${tag}: per frame vanished ${per(totals.vanished)}, appeared ${per(totals.appeared)}, shade ${per(totals.shade)}; worst ${worst.map((w) => `${w.n}:${w.score}`).join(' ')}`,
        `  by distance (cells, from 2^k): ${bands}`,
      );
      appendFileSync(framesFile, `${tag} ${perFrame.join(' ')}\n`);
    }
  }
  shot.destroy();
  writeFileSync(outputPath(`${OUT}/fly${TAG}.txt`), `${lines.join('\n')}\n`);
});

interface Frame {
  pixels: Uint8Array;
  /** World position of each pixel's surface, NaN for the sky. */
  world: Float64Array;
  eye: [number, number, number];
  clip: Float32Array;
}

async function frameOf(shot: Awaited<ReturnType<typeof stage>>, written: { view: Float32Array; projection: Float32Array }): Promise<Frame> {
  const { scene, root } = shot;
  const texture = root.unwrap(scene.screen.textures.depth);
  const { width, height } = scene.screen.regions.depth;
  if (width !== WIDTH || height !== HEIGHT) throw new Error(`drawn at ${width}x${height}`);
  const depths = await depthsOf(root, texture);
  const pixels = await shot.pixels();
  const clip = mat4.multiply(written.projection, written.view) as Float32Array;
  const inverse = mat4.inverse(clip);
  const eyeOf = mat4.inverse(written.view);
  const world = new Float64Array(WIDTH * HEIGHT * 3);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const depth = depths[y * texture.width + x]!;
      const at = (y * WIDTH + x) * 3;
      if (!(depth > 0)) {
        world[at] = Number.NaN;
        continue;
      }
      const nx = ((x + 0.5) / WIDTH) * 2 - 1;
      const ny = 1 - ((y + 0.5) / HEIGHT) * 2;
      const m = inverse;
      const w = m[3]! * nx + m[7]! * ny + m[11]! * depth + m[15]!;
      for (let c = 0; c < 3; c++) world[at + c] = (m[c]! * nx + m[4 + c]! * ny + m[8 + c]! * depth + m[12 + c]!) / w;
    }
  }
  return { pixels, world, eye: [eyeOf[12]!, eyeOf[13]!, eyeOf[14]!], clip };
}

/**
 * Projects each surface point of `from` into `into`: where `into` sees past it at every pixel
 * about, it counts as `missing`; where `into` shows the same surface and its colour jumps at every
 * pixel about, as `shade`, once, from the earlier frame's side.
 */
function compare(
  from: Frame,
  into: Frame,
  marks: Uint8Array,
  counts: { vanished: number; appeared: number; shade: number; square: Map<number, number> },
  missing: 'vanished' | 'appeared',
  byDistance: Map<number, [number, number, number]>,
) {
  const m = into.clip;
  const distanceIn = (at: number) => {
    const w = into.world;
    if (Number.isNaN(w[at * 3]!)) return Infinity;
    return Math.hypot(w[at * 3]! - into.eye[0], w[at * 3 + 1]! - into.eye[1], w[at * 3 + 2]! - into.eye[2]);
  };
  for (let y = 1; y < HEIGHT - 1; y++) {
    for (let x = 1; x < WIDTH - 1; x++) {
      const at = y * WIDTH + x;
      const px = from.world[at * 3]!;
      if (Number.isNaN(px)) continue;
      const py = from.world[at * 3 + 1]!;
      const pz = from.world[at * 3 + 2]!;
      const w = m[3]! * px + m[7]! * py + m[11]! * pz + m[15]!;
      if (w <= 0) continue;
      const sx = Math.floor((((m[0]! * px + m[4]! * py + m[8]! * pz + m[12]!) / w + 1) / 2) * WIDTH);
      const sy = Math.floor(((1 - (m[1]! * px + m[5]! * py + m[9]! * pz + m[13]!) / w) / 2) * HEIGHT);
      if (sx < 1 || sy < 1 || sx >= WIDTH - 1 || sy >= HEIGHT - 1) continue;
      const expected = Math.hypot(px - into.eye[0], py - into.eye[1], pz - into.eye[2]);
      const tolerance = expected * SAME[0] + SAME[1];
      let past = true;
      let same = false;
      let jumps = true;
      for (let oy = -1; oy <= 1; oy++) {
        for (let ox = -1; ox <= 1; ox++) {
          const there = (sy + oy) * WIDTH + sx + ox;
          const seen = distanceIn(there);
          if (seen <= expected + tolerance) past = false;
          if (Math.abs(seen - expected) <= tolerance) {
            same = true;
            let most = 0;
            for (let c = 0; c < 3; c++) most = Math.max(most, Math.abs(from.pixels[at * 4 + c]! - into.pixels[there * 4 + c]!));
            if (most <= JUMP) jumps = false;
          }
        }
      }
      const band = Math.floor(Math.log2(Math.max(1, Math.hypot(px - from.eye[0], pz - from.eye[2]))));
      const tally = byDistance.get(band) ?? [0, 0, 0];
      byDistance.set(band, tally);
      // Mark on the later frame: a vanished point where it should stand, an appeared one where it is
      const mark = missing === 'vanished' ? (sy * WIDTH + sx) * 4 : at * 4;
      if (past) {
        counts[missing]++;
        // Its distance across the levels' square rings, in 8-cell steps
        const square = Math.floor(Math.max(Math.abs(px - from.eye[0]), Math.abs(pz - from.eye[2])) / 8) * 8;
        counts.square.set(square, (counts.square.get(square) ?? 0) + 1);
        tally[missing === 'vanished' ? 0 : 1]++;
        marks[mark + (missing === 'vanished' ? 0 : 1)] = 255;
      } else if (same && jumps && missing === 'vanished') {
        counts.shade++;
        tally[2]++;
        marks[mark + 2] = 255;
      }
    }
  }
}

/** A picture darkened, with the marked pixels in their colours. */
function overlay(pixels: Uint8Array, marks: Uint8Array) {
  const out = new Uint8Array(pixels.length);
  for (let at = 0; at < pixels.length; at += 4) {
    const any = marks[at]! | marks[at + 1]! | marks[at + 2]!;
    for (let c = 0; c < 3; c++) out[at + c] = any ? marks[at + c]! : pixels[at + c]! >> 1;
    out[at + 3] = 255;
  }
  return out;
}
