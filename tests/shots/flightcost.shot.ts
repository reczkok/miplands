import { execFileSync } from 'node:child_process';
import { appendFileSync, writeFileSync } from 'node:fs';
import { constants, PerformanceObserver, type PerformanceEntry } from 'node:perf_hooks';
import { instrument, type GpuCommand } from '@typegpu/kit/debug/recording';
import { it, onTestFinished } from 'vitest';
import { VIEW, WATER } from '../../src/app/reach.ts';
import { QUALITY } from '../../src/app/scene.ts';
import { towards } from '../../src/render/sky.ts';
import { outputPath, paceDawnPolls, place, stage } from '../shoot.ts';

/**
 * Frame cost along fixed paths at 2560×1440, the eye moved along each path frame by frame at
 * 1/60 s a frame, not by the keys, so changes to flight leave the paths alone, and the hour
 * running as in play, so the sun's new aims draw their layers as they do there:
 * - `cruise`: 250 cells a second for 20 s, 30 cells over the land ahead, from the shore by the
 *   start over the wood of giants and the lakes into the ranges towards the ridges;
 * - `dive`: from 900 cells over the lakes, down at 250 and on at 120 cells a second, levelling
 *   out 30 over the land at 200;
 * - `held`: four still views, the heaviest the bench knows;
 * - `cruise-held`: the cruise's eye held at its 5th and 18th second, or the seconds HELD_AT lists.
 * QUALITY=medium or max picks the preset, PATHS picks paths, LABEL prefixes each line, and
 * LEDGER=1 appends the lines to shots/benchcost.txt (use only on an otherwise idle GPU).
 * PASSES=1 times every pass with timestamps through the kit's debug instrument and writes each
 * path's passes, slowest frames and GC to shots/generated/flightcost/; with it, PARTS=1 times the
 * main pass of the cruise and each held view again with each of its parts left out.
 */
const PATHS = ['cruise', 'dive', 'held', 'cruise-held'] as const;
const CRUISE = { from: [3700, -2600], towards: [2600, -6200], speed: 250, seconds: 20, lift: 30, pitch: -0.12 } as const;
const DIVE = { at: [3900, -3300], height: 900, down: 250, on: 120, level: 200, lift: 30, seconds: 7 } as const;
const HELD = [
  { name: 'fast-still', hour: 17.3, at: [3670, -2894] as [number, number], height: 74, yaw: 0.85, pitch: -0.15 },
  {
    name: 'jungle-still',
    hour: 12,
    at: [2900, 3228] as [number, number],
    height: 58,
    yaw: Math.atan2(2900 - 2935, 3228 - 3188),
    pitch: 0.12,
  },
  {
    name: 'shore-still',
    hour: 12,
    at: [3440, 2640] as [number, number],
    height: 50,
    yaw: Math.atan2(3440 - 3420, 2640 - 2580),
    pitch: 0.05,
  },
  {
    name: 'wood-still',
    hour: 15.5,
    at: [3643, -2894] as [number, number],
    lift: 0,
    yaw: Math.atan2(-towards(15.5).x, -towards(15.5).z),
    pitch: 0.08,
  },
];
/** The cruise's eye held still at two of its seconds, to tell the cost of moving from that of the view. */
const CRUISE_HELD = (process.env.HELD_AT ?? '5,18')
  .split(',')
  .map(Number)
  .map((second) => {
    const { from, towards: to, speed, lift, pitch } = CRUISE;
    const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
    const [dx, dz] = [(to[0] - from[0]) / length, (to[1] - from[1]) / length];
    return {
      name: `cruise-${second}`,
      hour: 16.5,
      at: [from[0] + dx * speed * second, from[1] + dz * speed * second] as [number, number],
      lift,
      yaw: Math.atan2(-dx, -dz),
      pitch,
    };
  });
const HELD_SAMPLES = 180;
/** Frames run along a path before it is sampled, so streaming has caught up with the start. */
const RUN_UP = 60;

type Sample = {
  began: number;
  ended: number;
  record: number;
  queue: number;
  gpu?: number;
  passes?: GpuCommand[];
  own?: number[];
  major: boolean;
};

const sortedOf = (xs: number[]) => [...xs].sort((a, b) => a - b);
const at = (sorted: number[], q: number) => sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * q) - 1)]!;
const spread = (xs: number[]) => {
  const s = sortedOf(xs);
  return `${at(s, 0.5).toFixed(2)}/${at(s, 0.9).toFixed(2)}/${at(s, 0.95).toFixed(2)}/${at(s, 0.99).toFixed(2)}/${s.at(-1)!.toFixed(2)}`;
};
const nameOf = (pass: GpuCommand) => pass.label ?? (pass.pipelines.join(' + ') || pass.name);
/**
 * Each timed pass's own milliseconds, as the kit's debug panel counts them: a tile GPU overlaps a
 * pass with the ones before it, so a pass starts no earlier than the one before it, or `floor`,
 * and time another pass already covers is counted once.
 */
function ownTimes(passes: GpuCommand[], floor: bigint) {
  let covered: { start: bigint; end: bigint }[] = [];
  let previous = floor;
  return passes.map(({ start: begun, end }) => {
    const start = begun! > previous ? begun! : previous;
    previous = start;
    if (end! <= start) return 0;
    let own = end! - start;
    const merged = { start, end: end! };
    const apart: typeof covered = [];
    for (const span of covered) {
      if (span.end < start || span.start > end!) {
        apart.push(span);
        continue;
      }
      own -= (end! < span.end ? end! : span.end) - (start > span.start ? start : span.start);
      if (span.start < merged.start) merged.start = span.start;
      if (span.end > merged.end) merged.end = span.end;
    }
    covered = [...apart, merged];
    return Number(own) / 1e6;
  });
}

/** Times every pass: the commands each frame submits, their timestamps filled in as they arrive. */
function passTimer() {
  const instrumentation = instrument({ frames: 'animate' });
  let frame: GpuCommand[] | undefined;
  const all: GpuCommand[] = [];
  instrumentation.start({
    capturing: () => false,
    splitComputePasses: () => false,
    deviceRequested() {},
    frameStarted() {},
    callbackTimed() {},
    submitted(commands) {
      frame?.push(...commands);
      all.push(...commands);
    },
    timed() {},
  });
  onTestFinished(() => instrumentation[Symbol.dispose]());
  return {
    begin: () => (frame = []),
    async settled() {
      for (let n = 0; n < 200 && all.some((pass) => pass.timestamps === 'written' && pass.end === undefined); n++) {
        await new Promise((done) => setTimeout(done, 10));
      }
      all.length = 0;
    },
  };
}

function observeGc() {
  const entries: PerformanceEntry[] = [];
  const observer = new PerformanceObserver((batch) => entries.push(...batch.getEntries()));
  observer.observe({ entryTypes: ['gc'] });
  onTestFinished(() => observer.disconnect());
  return {
    /** The collections since the last call: whether each was major, and when it ran. */
    take() {
      entries.push(...observer.takeRecords());
      return entries.splice(0).map((entry) => ({
        major: (entry as PerformanceEntry & { detail: { kind: number } }).detail.kind === constants.NODE_PERFORMANCE_GC_MAJOR,
        start: entry.startTime,
        end: entry.startTime + entry.duration,
      }));
    },
  };
}

it('records frame cost along flights and held views', async () => {
  const preset = (process.env.QUALITY ?? 'medium') as keyof typeof QUALITY;
  const quality = QUALITY[preset];
  const label = process.env.LABEL ?? 'unlabelled';
  const names = process.env.PATHS?.split(',') ?? PATHS;
  const timer = process.env.PASSES === '1' ? passTimer() : undefined;
  paceDawnPolls();
  const gc = observeGc();
  const shot = await stage(2560, 1440, { ...quality, seeded: false });
  const { scene } = shot;
  const { player } = scene;
  const revision = execFileSync('git', ['rev-parse', '--short', 'HEAD'], {
    cwd: new URL('../..', import.meta.url),
    encoding: 'utf8',
  }).trim();
  const ledger = new URL('../../shots/benchcost.txt', import.meta.url);
  const detail: string[] = [
    `${new Date().toISOString()} ${revision} ${label} ${preset} water ${WATER}× view ${VIEW}×${timer ? ', every pass timed' : ''}`,
  ];
  const ground = (x: number, z: number) => scene.terrain.heightAt(x, z) ?? 0;
  const eyeAt = (x: number, eye: number, z: number) => player.position.splice(0, 3, x, eye - player.eyeHeight, z);

  let minors = 0;
  /** Runs `frames` frames, calling `move` before each with the path's time, and returns their samples. */
  async function sample(frames: number, move?: (t: number) => void, from = 0) {
    const samples: Sample[] = [];
    gc.take();
    for (let n = 0; n < frames; n++) {
      move?.(from + n / 60);
      const passes = timer?.begin();
      const began = performance.now();
      const [record, queue] = await shot.timed();
      samples.push({ began, ended: performance.now(), record, queue, passes, major: false });
    }
    const collections = gc.take();
    minors = collections.filter((event) => !event.major).length;
    for (const event of collections) {
      if (!event.major) continue;
      for (const s of samples) if (event.start < s.ended && event.end > s.began) s.major = true;
    }
    await timer?.settled();
    let floor = 0n;
    for (const s of samples) {
      if (!s.passes) continue;
      s.passes = s.passes.filter((pass) => pass.end !== undefined);
      s.own = ownTimes(s.passes, floor);
      s.gpu = s.own.reduce((sum, ms) => sum + ms, 0);
      for (const { end } of s.passes) if (end! > floor) floor = end!;
    }
    return samples;
  }

  function report(name: string, samples: Sample[], extra = '') {
    const gpu = samples.flatMap((s) => (s.gpu === undefined ? [] : [s.gpu]));
    const line =
      `${label} ${preset} ${name}: record ${spread(samples.map((s) => s.record))}, queue ${spread(samples.map((s) => s.queue))}` +
      `${gpu.length ? `, gpu ${spread(gpu)}` : ''} (median/p90/p95/p99/max ms, ${samples.length} frames, ${minors} minor GCs, ${samples.filter((s) => s.major).length} frames with a major one${extra})\n`;
    if (process.env.LEDGER === '1') appendFileSync(ledger, line);
    detail.push('', line.trim());
    if (!gpu.length) return;
    const byPass = new Map<string, number[]>();
    samples.forEach((s, frame) => {
      s.passes!.forEach((pass, n) => {
        const times = byPass.get(nameOf(pass)) ?? Array<number>(samples.length).fill(0);
        times[frame]! += s.own![n]!;
        byPass.set(nameOf(pass), times);
      });
    });
    const rows = [...byPass].map(([pass, times]) => ({
      pass,
      mean: times.reduce((a, b) => a + b, 0) / times.length,
      p99: at(sortedOf(times), 0.99),
      max: Math.max(...times),
      times,
    }));
    rows.sort((a, b) => b.mean - a.mean);
    detail.push('  passes by mean ms a frame (p99, max):');
    for (const row of rows.slice(0, 30))
      detail.push(`    ${row.mean.toFixed(3).padStart(7)} (${row.p99.toFixed(2)}, ${row.max.toFixed(2)})  ${row.pass}`);
    const median = at(sortedOf(gpu), 0.5);
    const slowest = samples
      .map((s, frame) => ({ frame, s }))
      .filter(({ s }) => s.gpu !== undefined)
      .sort((a, b) => b.s.gpu! - a.s.gpu!)
      .slice(0, 8);
    detail.push(`  slowest frames by gpu, against the median ${median.toFixed(2)}; the passes most over their own mean:`);
    for (const { frame, s } of slowest) {
      const over = rows
        .map((row) => ({ pass: row.pass, over: row.times[frame]! - row.mean }))
        .sort((a, b) => b.over - a.over)
        .slice(0, 4);
      detail.push(
        `    frame ${frame}: gpu ${s.gpu!.toFixed(2)}, record ${s.record.toFixed(2)}: ${over.map(({ pass, over }) => `${pass} +${over.toFixed(2)}`).join(', ')}`,
      );
    }
    if (samples.length >= 300) {
      detail.push('  each second: gpu median, then its three costliest passes by mean');
      for (let from = 0; from + 60 <= samples.length; from += 60) {
        const second = sortedOf(gpu.slice(from, from + 60));
        const top = rows
          .map((row) => ({ pass: row.pass, mean: row.times.slice(from, from + 60).reduce((a, b) => a + b, 0) / 60 }))
          .sort((a, b) => b.mean - a.mean)
          .slice(0, 3);
        detail.push(
          `    ${from / 60}: ${at(second, 0.5).toFixed(2)}; ${top.map(({ pass, mean }) => `${pass} ${mean.toFixed(2)}`).join(', ')}`,
        );
      }
    }
    const records = samples
      .map((s, frame) => ({ frame, record: s.record }))
      .sort((a, b) => b.record - a.record)
      .slice(0, 5);
    detail.push(`  slowest records: ${records.map(({ frame, record }) => `frame ${frame} ${record.toFixed(2)}`).join(', ')}`);
  }

  /** The main pass's mean own time, then again with each of its parts left out, against `samples` of the whole. */
  async function omitting(samples: Sample[]) {
    const mainOf = (taken: Sample[]) =>
      taken.reduce((sum, s) => sum + s.passes!.reduce((own, pass, n) => own + (nameOf(pass) === 'main' ? s.own![n]! : 0), 0), 0) /
      taken.length;
    const whole = mainOf(samples);
    const rows = [`  main ${whole.toFixed(2)} ms a frame; without each part:`];
    for (const part of scene.parts) {
      scene.omitPart(part);
      await shot.run(30);
      const without = mainOf(await sample(HELD_SAMPLES / 2));
      rows.push(`    ${part}: ${without.toFixed(2)} (${(without - whole).toFixed(2)})`);
    }
    scene.omitPart();
    detail.push(...rows);
  }

  for (const name of names) {
    if (name === 'held' || name === 'cruise-held') {
      for (const view of name === 'held' ? HELD : CRUISE_HELD) {
        await place(shot, { ...view, wait: 3 });
        await shot.run(60);
        const before = player.eye.map(Math.round).join(' ');
        const samples = await sample(HELD_SAMPLES);
        report(view.name, samples, `, eye ${before} to ${player.eye.map(Math.round).join(' ')}`);
        if (process.env.PARTS === '1' && timer) await omitting(samples);
      }
      continue;
    }
    if (name === 'cruise') {
      const { from, towards: to, speed, seconds, lift, pitch } = CRUISE;
      const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
      const [dx, dz] = [(to[0] - from[0]) / length, (to[1] - from[1]) / length];
      const along = (t: number) => [from[0] + dx * speed * t, from[1] + dz * speed * t] as const;
      const yaw = Math.atan2(-dx, -dz);
      let eased = Number.NaN;
      const lows: string[] = [];
      const move = (t: number) => {
        const [x, z] = along(t);
        let top = 0;
        for (let k = -4; k <= 4; k++) {
          const [ax, az] = along(t + k / 8);
          top = Math.max(top, ground(ax, az) * (1 - Math.abs(k) / 16));
        }
        const wanted = Math.max(top, ground(x, z)) + lift;
        const was = eased;
        eased = Number.isNaN(eased) ? wanted : eased + (wanted - eased) * (wanted > eased ? 0.25 : 0.05);
        eyeAt(x, Math.max(eased, ground(x, z) + 3), z);
        player.velocity.splice(0, 3, dx * speed, Number.isNaN(was) ? 0 : (eased - was) * 60, dz * speed);
        player.face(yaw, pitch);
        if (t >= 0 && Math.round(t * 60) % 60 === 0) lows.push(`${Math.round(ground(x, z))}/${Math.round(player.eye[1])}`);
      };
      const flown = async () => {
        eased = Number.NaN;
        lows.length = 0;
        await place(shot, { name, hour: 16.5, at: along(-RUN_UP / 60), lift, yaw, pitch });
        await sample(RUN_UP, move, -RUN_UP / 60);
        return sample(seconds * 60, move);
      };
      const samples = await flown();
      report(name, samples, `, ground/eye each second ${lows.join(' ')}`);
      if (process.env.PARTS === '1' && timer) {
        const mainEach = (taken: Sample[]) =>
          Array.from({ length: seconds }, (_, second) => {
            const slice = taken.slice(second * 60, second * 60 + 60);
            return (
              slice.reduce((sum, s) => sum + s.passes!.reduce((own, pass, n) => own + (nameOf(pass) === 'main' ? s.own![n]! : 0), 0), 0) /
              slice.length
            ).toFixed(2);
          }).join(' ');
        detail.push(`  main each second: ${mainEach(samples)}`);
        for (const part of scene.parts) {
          scene.omitPart(part);
          detail.push(`    without ${part}: ${mainEach(await flown())}`);
        }
        scene.omitPart();
      }
      continue;
    }
    if (name === 'dive') {
      const {
        at: [x0, z0],
        height,
        down,
        on,
        level,
        lift,
        seconds,
      } = DIVE;
      const yaw = Math.PI;
      await place(shot, { name, hour: 16.5, at: [x0, z0], lift: height, yaw, pitch: -1.1 });
      let [x, eye, z] = player.eye;
      let diving = true;
      let pitch = Math.atan2(-down, on);
      const move = () => {
        const dt = 1 / 60;
        const floor = ground(x, z) + lift;
        if (diving && eye <= floor) diving = false;
        const speed = diving ? on : level;
        const rise = diving ? -down : (floor - eye) * 4;
        z += speed * dt;
        eye = diving ? eye + rise * dt : Math.max(eye + rise * dt, ground(x, z) + 3);
        pitch += ((diving ? Math.atan2(-down, on) : -0.12) - pitch) * 0.08;
        eyeAt(x, eye, z);
        player.velocity.splice(0, 3, 0, rise, speed);
        player.face(yaw, pitch);
      };
      const samples = await sample(seconds * 60, move);
      report(name, samples, `, levelled at ${Math.round(eye)} over ground ${Math.round(ground(x, z))}`);
    }
  }
  writeFileSync(outputPath(`flightcost/${label}-${preset}.txt`), detail.join('\n') + '\n');
  shot.destroy();
}, 1_800_000);
