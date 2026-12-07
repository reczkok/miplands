import { mkdirSync, writeFileSync } from 'node:fs';
import { d } from 'typegpu';
import { it } from 'vitest';
import { VOLUME } from '../../src/world/cells.ts';
import { place, stage } from '../shoot.ts';

/**
 * A charge set off on the spawn lake's floor, its water read from the sim every frame: the surface
 * at the blast's centre, on rings about it and over a square around it, into
 * `shots/slosh/<LABEL>/`, with how often the surface turns, how fast it calms, how long the hole
 * takes to refill and how much of the motion alternates between columns or steps. `WATER` is the
 * Water setting, as `tests/view.ts` reads it, `RADIUS` the charge's, `AFTER` the seconds read after it.
 */
const LABEL = process.env.LABEL ?? 'base';
const RADIUS = Number(process.env.RADIUS ?? 6);
const AFTER = Number(process.env.AFTER ?? 12);
const STILLS = (process.env.STILLS ?? '').split(',').filter(Boolean).map(Number);
const HALF = 3 * RADIUS;
const DIR = new URL(`../../shots/slosh/${LABEL}/`, import.meta.url);

it('settles a lake after a blast', async () => {
  mkdirSync(DIR, { recursive: true });
  const [width, height] = STILLS.length > 0 ? [960, 540] : [160, 90];
  const shot = await stage(width, height, { seeded: true });
  const { scene, root } = shot;
  const shore = [3840, -2762];
  await place(shot, { name: 'slosh', hour: 17.7, at: [shore[0], shore[1] - 30], lift: 40, yaw: 0, pitch: -1.2 });
  let spot = [shore[0]!, shore[1]! - 30];
  for (let dz = 10; dz < 160; dz += 2) {
    const g = scene.blocks.ground(shore[0]!, shore[1]! - dz);
    if (g > 0 && g <= 34) {
      spot = [shore[0]!, shore[1]! - dz - 12];
      break;
    }
  }
  const [cx, cz] = spot as [number, number];
  const floor = scene.blocks.ground(cx, cz);
  const eye = [cx + 0.5, floor + 15, cz + 28.5];
  const hold = () => {
    const [dx, dy, dz] = [eye[0]! - cx - 0.5, eye[1]! - floor, eye[2]! - cz - 0.5];
    scene.player.velocity.fill(0);
    scene.player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
    scene.player.position.splice(0, 3, eye[0]!, eye[1]! - (scene.player.eye[1] - scene.player.position[1]!), eye[2]!);
  };

  // The window's columns straight from the sim: each one's water at a fixed offset in its record
  const columns = scene.fluid.cells.dataType.propTypes.columns;
  const stride = d.sizeOf(columns.elementType);
  const start = Math.ceil(4 / d.alignmentOf(columns.elementType)) * d.alignmentOf(columns.elementType);
  const bytes = VOLUME * VOLUME * stride;
  const device = root.device;
  const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const side = 2 * HALF + 1;
  const read = async () => {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(root.unwrap(scene.fluid.cells), start, staging, 0, bytes);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(staging.getMappedRange());
    const ints = new Int32Array(all.buffer);
    const surface = new Float64Array(side * side);
    for (let z = 0; z < side; z++) {
      for (let x = 0; x < side; x++) {
        const [wx, wz] = [cx - HALF + x, cz - HALF + z];
        const at = ((((wz % VOLUME) + VOLUME) % VOLUME) * VOLUME + (((wx % VOLUME) + VOLUME) % VOLUME)) * (stride / 4);
        if (ints[at] !== wx || ints[at + 1] !== wz) throw new Error(`column ${wx},${wz} not in the window`);
        surface[z * side + x] = scene.blocks.ground(wx, wz) + all[at + 3]! + all[at + 2]!;
      }
    }
    staging.unmap();
    return surface;
  };
  const ring = (r: number) => {
    const at: number[] = [];
    for (let z = -HALF; z <= HALF; z++)
      for (let x = -HALF; x <= HALF; x++) if (Math.abs(Math.hypot(x, z) - r) < 0.5) at.push((z + HALF) * side + x + HALF);
    return at;
  };
  const rings = { centre: [HALF * side + HALF], rim: ring(RADIUS), mid: ring(2 * RADIUS), out: ring(3 * RADIUS - 1) };
  const mean = (surface: Float64Array, at: number[]) => at.reduce((sum, n) => sum + surface[n]!, 0) / at.length;

  for (let n = 0; n < 240; n++) {
    hold();
    await shot.run(1, 1 / 60);
  }
  const before = await read();
  const level = before.reduce((sum, h) => sum + h, 0) / before.length;
  scene.blast([cx + 0.5, floor + 1, cz + 0.5], RADIUS);
  const series: Float64Array[] = [];
  for (let n = 0; n < AFTER * 60; n++) {
    hold();
    await shot.run(1, 1 / 60);
    series.push(await read());
    for (const still of STILLS) if (Math.round(still * 60) === n + 1) await shot.shoot(`slosh-${LABEL}-${still}s`);
  }
  staging.destroy();

  const t = (n: number) => (n + 1) / 60;
  const lines = ['seconds,centre,rim,mid,out'];
  series.forEach((s, n) => lines.push([t(n).toFixed(4), ...Object.values(rings).map((at) => mean(s, at).toFixed(4))].join(',')));
  writeFileSync(new URL('rings.csv', DIR), `${lines.join('\n')}\n`);

  // Turning points of a series, each swing at least `eps`
  const turns = (values: number[]) => {
    const eps = 0.01;
    const points: [number, number][] = [];
    let [low, high] = [0, 0];
    let way = 0;
    for (let n = 1; n < values.length; n++) {
      if (values[n]! > values[high]!) high = n;
      if (values[n]! < values[low]!) low = n;
      if (way >= 0 && values[high]! - values[n]! > eps && (way === 1 || high > 0)) {
        if (way === 1) points.push([t(high), values[high]!]);
        way = -1;
        low = n;
      } else if (way <= 0 && values[n]! - values[low]! > eps) {
        if (way === -1) points.push([t(low), values[low]!]);
        way = 1;
        high = n;
      }
    }
    return points;
  };
  const report: Record<string, unknown> = { label: LABEL, water: scene.fluid.steps, radius: RADIUS, spot, floor, level: +level.toFixed(3) };
  for (const [name, at] of Object.entries(rings)) {
    const values = series.map((s) => mean(s, at));
    const points = turns(values);
    const swings = points.slice(1).map(([, v], n) => Math.abs(v - points[n]![1]));
    report[name] = {
      reversals: points.length,
      big: swings.filter((s) => s > 0.05).length,
      lastBig: +(points.filter((_, n) => n > 0 && swings[n - 1]! > 0.05).at(-1)?.[0] ?? 0).toFixed(2),
      swings: swings.slice(0, 12).map((s) => +s.toFixed(3)),
      at: points.slice(0, 12).map(([time]) => +time.toFixed(2)),
    };
  }
  // The hole: how far the centre stands under the out ring, and when it is back within a tenth of its worst
  const deficit = series.map((s) => mean(s, rings.out) - mean(s, rings.centre));
  const worst = deficit.reduce((m, v, n) => (v > deficit[m]! ? n : m), 0);
  const back = deficit.findIndex((v, n) => n > worst && v <= 0.1 * deficit[worst]!);
  report.hole = { deepest: +deficit[worst]!.toFixed(3), at: +t(worst).toFixed(2), refill90: back < 0 ? null : +t(back).toFixed(2) };
  // Calm: the fastest the square's surface moves, and the last moment it moves faster than 0.1 cells a second
  const speeds = series.map((s, n) => (n === 0 ? 0 : s.reduce((m, h, k) => Math.max(m, Math.abs(h - series[n - 1]![k]!)), 0) * 60));
  const rms = (s: Float64Array) => {
    const m = s.reduce((sum, h) => sum + h, 0) / s.length;
    return Math.sqrt(s.reduce((sum, h) => sum + (h - m) ** 2, 0) / s.length);
  };
  report.calm = {
    last01: +t(speeds.findLastIndex((v) => v > 0.1)).toFixed(2),
    last03: +t(speeds.findLastIndex((v) => v > 0.3)).toFixed(2),
    speedAt: Object.fromEntries([1, 2, 3, 4, 6, 8, 10].filter((s) => s <= AFTER).map((s) => [s, +speeds[s * 60 - 1]!.toFixed(3)])),
    spreadAt: Object.fromEntries([1, 2, 3, 4, 6, 8, 10].filter((s) => s <= AFTER).map((s) => [s, +rms(series[s * 60 - 1]!).toFixed(4)])),
  };
  // Alternation: between neighbouring columns, the checkerboard's share of the square's spread; between
  // steps, the mean size of the second difference in time over the first's, from 0.5 s on (2 for a pure flip)
  let [board, boardMost] = [0, 0];
  let [second, first] = [0, 0];
  for (let n = 30; n < series.length; n++) {
    const s = series[n]!;
    const m = s.reduce((sum, h) => sum + h, 0) / s.length;
    let c = 0;
    for (let z = 0; z < side; z++) for (let x = 0; x < side; x++) c += ((x + z) % 2 === 0 ? 1 : -1) * (s[z * side + x]! - m);
    const share = Math.abs(c / s.length) / Math.max(rms(s), 1e-6);
    board += share;
    boardMost = Math.max(boardMost, share);
    if (n + 1 < series.length) {
      for (let k = 0; k < s.length; k++) {
        second += Math.abs(series[n + 1]![k]! - 2 * s[k]! + series[n - 1]![k]!);
        first += Math.abs(series[n + 1]![k]! - s[k]!);
      }
    }
  }
  // Where it rings: each column's mean second difference in time, from 2 to 6 s, over the middle
  const ringing: string[] = [];
  for (let z = HALF - RADIUS - 2; z <= HALF + RADIUS + 2; z++) {
    const row: string[] = [];
    for (let x = HALF - RADIUS - 2; x <= HALF + RADIUS + 2; x++) {
      let sum = 0;
      for (let n = 120; n < Math.min(360, series.length - 1); n++)
        sum += Math.abs(series[n + 1]![z * side + x]! - 2 * series[n]![z * side + x]! + series[n - 1]![z * side + x]!);
      row.push((sum / 240).toFixed(3));
    }
    ringing.push(row.join(' '));
  }
  const grounds: string[] = [];
  for (let z = HALF - RADIUS - 2; z <= HALF + RADIUS + 2; z++) {
    const row: number[] = [];
    for (let x = HALF - RADIUS - 2; x <= HALF + RADIUS + 2; x++) row.push(scene.blocks.ground(cx - HALF + x, cz - HALF + z));
    grounds.push(row.join(' '));
  }
  writeFileSync(new URL('ringing.txt', DIR), `${ringing.join('\n')}\n\n${grounds.join('\n')}\n`);
  report.alternation = {
    checker: +(board / (series.length - 30)).toFixed(4),
    checkerMost: +boardMost.toFixed(4),
    steps: +(second / first).toFixed(3),
  };
  writeFileSync(new URL('report.json', DIR), `${JSON.stringify(report, null, 1)}\n`);
  console.log(JSON.stringify(report));
  shot.destroy();
}, 900_000);
