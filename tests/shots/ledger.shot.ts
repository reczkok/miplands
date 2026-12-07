import { execFileSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { constants, PerformanceObserver, type PerformanceEntry } from 'node:perf_hooks';
import { instrument, type GpuCommand } from '@typegpu/kit/debug/recording';
import { it, onTestFinished } from 'vitest';
import * as blastsOf from '../../src/effects/blasts.ts';
import { Kind, SEA } from '../../src/world/cells.ts';
import { facing } from '../../src/sim/player.ts';
import { QUALITY, SPAWN } from '../../src/app/scene.ts';
import { PNG } from 'pngjs';
import { globals } from 'webgpu';
import { lakeNear } from '../lake.ts';
import { cornersBench } from '../bench.ts';
import { paceDawnPolls, place, stage } from '../shoot.ts';

/**
 * The perf ledger's benches at 2560×1440, or SIZE such as 3440x1440, every pass timed with the
 * kit's debug instrument, one file for every build it compares, so each build runs the same paths
 * with the same hooks:
 * - `spawn`: the start view, held;
 * - `cruise`: 250 cells a second, 30 over the land, as flightcost's cruise, 10 s;
 * - `dive`: flightcost's dive from 900 cells, 7 s;
 * - `top`: the top pace, 1,856 cells a second, 60 over the land, 6 s;
 * - `charge`: a big charge thrown onto the start from 45 cells over it, watched from 450 cells off
 *   near the ground, 30 s at 30 frames a second;
 * - `lake`: a charge on the bank of a raised pond, its water let out, 15 s;
 * - `sea`: a heavy crater 48 across in the sea's bed by the shore, 15 s;
 * - `drain`: a carve 40 across at a lake's shore, as `drain.shot.ts` digs it, 15 s from the carve,
 *   then 10 s from 40 s and from 90 s on, as `drain-40s` and `drain-90s`, and with DRAINED=1
 *   10 s once its tiles sleep, as `drain-settled`;
 * - `falls`: the corners bench's rough stone steps, falls round every kind of corner, seen close, held.
 * QUALITY picks the preset, BENCHES some benches, LABEL names the run, CLOUDS=0 leaves the clouds
 * out (builds without them ignore it), OUT is the directory for the ledger lines and the JSON.
 * FACES=1 notes the most faces each region lost to its capacity in each bench.
 * SEEDED=1 seeds the stage, as for stills a candidate's are compared with.
 */
const [WIDTH, HEIGHT] = (process.env.SIZE ?? '2560x1440').split('x').map(Number) as [number, number];
const ALL = ['spawn', 'cruise', 'dive', 'top', 'charge', 'lake', 'sea', 'drain', 'falls'] as const;
type Bench = (typeof ALL)[number];
const CRUISE = { from: [3700, -2600], towards: [2600, -6200], speed: 250, seconds: 10, lift: 30, pitch: -0.12 } as const;
const TOP = { ...CRUISE, speed: 58 * 2 ** 5, seconds: 6, lift: 60, pitch: -0.08 } as const;
const DIVE = { at: [3900, -3300], height: 900, down: 250, on: 120, level: 200, lift: 30, seconds: 7 } as const;
const HELD = 180;
const RUN_UP = 60;
const CHARGE = { away: 450, lift: 30, looks: 450, seconds: 30 } as const;
const EVENT_SECONDS = 15;
const BEFORE = 60;
/** The raised pond on whose bank the lake's charge goes: 36 across, the land outside 8 under it. */
const TARN = { at: [-3546, -5506], surface: 42.85, across: 36 } as const;
/** The lake of 87,000 columns east of the start, and where its shore is carved. */
const DRAIN = { at: [5831, 39, -2593], radius: 40, towards: [5670, -2593] } as const;
/** RESERVOIR=1 gives the drained lake a reservoir over its tiles, in a square 1024 across about `towards`, before it is timed. */
const RESERVOIR = process.env.RESERVOIR === '1';

/**
 * CAPTURE=<path>:<bench>:<frame> pauses that bench at that sampled frame for a Metal capture: it
 * writes `<path>.ready` holding its pid and waits for `<path>.go`, for `gpucapture start -p <pid>`.
 */
const CAPTURE = process.env.CAPTURE?.split(':');
let benchNow = '';
/** STILL=1 saves each bench's last frame beside its numbers, to compare a candidate's picture with base's. */
/** FRAMES=first-last saves each bench's frames from first to last too; their numbers then include the reads. */
const FRAMES = process.env.FRAMES?.split('-').map(Number);
let stillOf = '';

type Shot = Awaited<ReturnType<typeof stage>>;
type Sample = {
  record: number;
  queue: number;
  passes?: GpuCommand[];
  own?: number[];
  gpu?: number;
  began: number;
  ended: number;
  major: boolean;
};

const sortedOf = (xs: number[]) => [...xs].sort((a, b) => a - b);
const at = (sorted: number[], q: number) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * q) - 1))]!;
const nameOf = (pass: GpuCommand) => `${pass.label ?? pass.name} [${pass.pipelines.join(' + ')}]`;

/** Each pass's own milliseconds: a pass starts no earlier than the one before it, and time another pass covers counts once. */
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

/** The Miplands module and line that began a pass: the first frame in `src/` on the stack. */
function siteOf() {
  const [prepare, limit] = [Error.prepareStackTrace, Error.stackTraceLimit];
  Error.stackTraceLimit = 24;
  Error.prepareStackTrace = (_error, frames) => frames;
  const frames = new Error().stack as unknown as NodeJS.CallSite[];
  Error.prepareStackTrace = prepare;
  Error.stackTraceLimit = limit;
  for (const frame of frames) {
    const match = (frame.getFileName() ?? '').match(/\/src\/([\w.-]+)\.ts/);
    if (match) return `${match[1]}:${frame.getLineNumber()}`;
  }
  return '?';
}

/**
 * Installs Dawn's WebGPU globals for the whole test, so the instrument and the labels patch its
 * classes before the first device: the kit installs them only while a root lives.
 */
function useDawnGlobals() {
  const before = Object.keys(globals).map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const);
  Object.assign(globalThis, globals);
  onTestFinished(() => {
    for (const [name, descriptor] of before) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor);
      else Reflect.deleteProperty(globalThis, name);
    }
  });
}

/** Labels every pass with the module and line that began it, before the instrument sees it. */
function labelPasses() {
  const encoder = GPUCommandEncoder.prototype;
  const original = { compute: encoder.beginComputePass, render: encoder.beginRenderPass };
  encoder.beginComputePass = function (descriptor) {
    return original.compute.call(this, { ...descriptor, label: `${siteOf()} ${descriptor?.label ?? ''}`.trim() });
  };
  encoder.beginRenderPass = function (descriptor) {
    return original.render.call(this, { ...descriptor, label: `${siteOf()} ${descriptor.label ?? ''}`.trim() });
  };
  onTestFinished(() => {
    Object.assign(encoder, { beginComputePass: original.compute, beginRenderPass: original.render });
  });
}

function passTimer() {
  const instrumentation = instrument({ frames: 'animate' });
  let frame: GpuCommand[] | undefined;
  const all: GpuCommand[] = [];
  instrumentation.start({
    capturing: () => false,
    // SPLIT=1 gives each dispatch its own pass and timestamps
    splitComputePasses: () => process.env.SPLIT === '1',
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
    end: () => (frame = undefined),
    async settled() {
      for (let n = 0; n < 300 && all.some((pass) => pass.timestamps === 'written' && pass.end === undefined); n++) {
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
  return () => {
    entries.push(...observer.takeRecords());
    return entries.splice(0).map((entry) => ({
      major: (entry as PerformanceEntry & { detail: { kind: number } }).detail.kind === constants.NODE_PERFORMANCE_GC_MAJOR,
      start: entry.startTime,
      end: entry.startTime + entry.duration,
    }));
  };
}

const landOf = (shot: Shot, x: number, z: number) => shot.scene.terrain.landAt(Math.floor(x), Math.floor(z)) ?? 0;

function pin(shot: Shot, eye: readonly number[]) {
  const { player } = shot.scene;
  player.velocity.fill(0);
  player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]!), eye[2]!);
}

function look(shot: Shot, eye: readonly number[], target: readonly number[]) {
  const [dx, dy, dz] = [eye[0]! - target[0]!, eye[1]! - target[1]!, eye[2]! - target[2]!];
  shot.scene.player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
}

async function standAt(shot: Shot, eye: readonly number[], target: readonly number[], seconds = 3) {
  look(shot, eye, target);
  for (let n = 0; n < seconds * 60; n++) {
    pin(shot, eye);
    await shot.run(1);
  }
  shot.scene.settle();
  for (let n = 0; n < 60; n++) {
    pin(shot, eye);
    await shot.run(1);
  }
}

/** Where a pond's bank is lowest just past it: its first bank column along the way out, as waterbench's breach. */
function breachOf(shot: Shot) {
  const ground = (x: number, z: number) => shot.scene.blocks.ground(Math.floor(x), Math.floor(z));
  let best = { at: [0, 0] as [number, number], out: [0, 0] as [number, number], low: Infinity };
  for (let k = 0; k < 64; k++) {
    const angle = (k / 64) * Math.PI * 2;
    const out = [Math.cos(angle), Math.sin(angle)] as [number, number];
    let bank = -1;
    for (let r = 0; r < TARN.across; r += 0.5) {
      if (ground(TARN.at[0] + out[0] * r, TARN.at[1] + out[1] * r) >= TARN.surface) {
        bank = r;
        break;
      }
    }
    if (bank < 0) continue;
    let low = Infinity;
    for (let r = bank + 4; r < bank + 14; r++) {
      const top = ground(TARN.at[0] + out[0] * r, TARN.at[1] + out[1] * r);
      if (top > 0) low = Math.min(low, top);
    }
    if (low < best.low) best = { at: [TARN.at[0] + out[0] * bank, TARN.at[1] + out[1] * bank], out, low };
  }
  return best;
}

it('records the perf ledger benches', async () => {
  const preset = (process.env.QUALITY ?? 'medium') as keyof typeof QUALITY;
  const label = process.env.LABEL ?? 'unlabelled';
  const benches = (process.env.BENCHES?.split(',') ?? ALL) as Bench[];
  const clouds = process.env.CLOUDS !== '0';
  const out = process.env.OUT ?? new URL('../../shots/generated/ledger/', import.meta.url).pathname;
  mkdirSync(out, { recursive: true });
  const revision = execFileSync('git', ['rev-parse', '--short', 'HEAD'], {
    cwd: new URL('../..', import.meta.url),
    encoding: 'utf8',
  }).trim();
  useDawnGlobals();
  const timer = passTimer();
  labelPasses();
  const gc = observeGc();
  paceDawnPolls();
  let timing = { record: 0, queue: 0 };
  /** The most faces each region lost in the bench running, for FACES=1. */
  let lost: number[] = [];
  const make = () =>
    stage(WIDTH, HEIGHT, {
      ...QUALITY[preset],
      clouds,
      frameTiming: (began, recorded, completed) => (timing = { record: recorded - began, queue: completed - recorded }),
    });

  async function sample(shot: Shot, frames: number, move?: (n: number) => void, dt = 1 / 60) {
    // SHORT=1 runs a quarter of each bench's frames, to check the benches run
    if (process.env.SHORT === '1') frames = Math.ceil(frames / 4);
    const samples: Sample[] = [];
    gc();
    for (let n = 0; n < frames; n++) {
      move?.(n);
      if (CAPTURE && benchNow === CAPTURE[1] && n === Number(CAPTURE[2])) {
        writeFileSync(`${CAPTURE[0]}.ready`, String(process.pid));
        while (!existsSync(`${CAPTURE[0]}.go`)) await new Promise((done) => setTimeout(done, 100));
        benchNow = '';
      }
      const passes = timer.begin();
      const began = performance.now();
      await shot.run(1, dt);
      if (process.env.FACES === '1') shot.scene.stats().lost.forEach((n, region) => (lost[region] = Math.max(lost[region] ?? 0, n)));
      samples.push({ ...timing, passes, began, ended: performance.now(), major: false });
      if (FRAMES && stillOf && n >= FRAMES[0]! && n <= FRAMES[1]!) {
        const png = new PNG({ width: WIDTH, height: HEIGHT });
        png.data.set(await shot.pixels());
        writeFileSync(`${stillOf}-${String(n).padStart(3, '0')}.png`, PNG.sync.write(png));
      }
    }
    timer.end();
    if (process.env.STILL === '1' && stillOf) {
      const png = new PNG({ width: WIDTH, height: HEIGHT });
      png.data.set(await shot.pixels());
      writeFileSync(`${stillOf}.png`, PNG.sync.write(png));
    }
    for (const event of gc()) {
      if (!event.major) continue;
      for (const s of samples) if (event.start < s.ended && event.end > s.began) s.major = true;
    }
    await timer.settled();
    let floor = 0n;
    for (const s of samples) {
      s.passes = s.passes!.filter((pass) => pass.end !== undefined);
      s.own = ownTimes(s.passes, floor);
      s.gpu = s.own.reduce((sum, ms) => sum + ms, 0);
      for (const { end } of s.passes) if (end! > floor) floor = end!;
    }
    return samples;
  }

  function report(bench: string, samples: Sample[], note = '') {
    if (process.env.FACES === '1') note += `, lost ${lost.join('/')}`;
    lost = [];
    const gpu = samples.map((s) => s.gpu!);
    const s = sortedOf(gpu);
    const q = sortedOf(samples.map((x) => x.queue));
    const r = sortedOf(samples.map((x) => x.record));
    const passes: Record<string, number[]> = {};
    samples.forEach((sample, frame) => {
      sample.passes!.forEach((pass, n) => {
        const times = (passes[nameOf(pass)] ??= Array<number>(samples.length).fill(0));
        times[frame]! += sample.own![n]!;
      });
    });
    const fixed = (n: number) => n.toFixed(2);
    const line = `${label} ${revision} ${preset}${clouds ? '' : ' no-clouds'} ${bench}: gpu ${fixed(at(s, 0.5))}/${fixed(at(s, 0.95))}/${fixed(at(s, 0.99))}/${fixed(s.at(-1)!)}, queue ${fixed(at(q, 0.5))}/${fixed(at(q, 0.95))}/${fixed(q.at(-1)!)}, record ${fixed(at(r, 0.5))}/${fixed(at(r, 0.95))} (median/p95/p99/max; ${samples.length} frames, ${samples.filter((x) => x.major).length} in a major GC${note})\n`;
    appendFileSync(`${out}/ledger.txt`, line);
    process.stderr.write(line);
    writeFileSync(
      `${out}/${label}-${preset}${clouds ? '' : '-noclouds'}-${bench}.json`,
      JSON.stringify({
        label,
        revision,
        preset,
        clouds,
        bench,
        gpu,
        queue: samples.map((x) => x.queue),
        record: samples.map((x) => x.record),
        major: samples.map((x) => x.major),
        passes,
      }),
    );
  }

  /** A straight flight at `path.speed`, `path.lift` over the land ahead. */
  async function fly(shot: Shot, path: typeof CRUISE | typeof TOP) {
    const { player } = shot.scene;
    const ground = (x: number, z: number) => shot.scene.terrain.heightAt(x, z) ?? 0;
    const { from, towards: to, speed, seconds, lift, pitch } = path;
    const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
    const [dx, dz] = [(to[0] - from[0]) / length, (to[1] - from[1]) / length];
    const along = (t: number) => [from[0] + dx * speed * t, from[1] + dz * speed * t] as const;
    const yaw = Math.atan2(-dx, -dz);
    const ahead = 250 / speed;
    let eased = Number.NaN;
    const move = (t: number) => {
      const [x, z] = along(t);
      let top = 0;
      for (let k = -4; k <= 4; k++) {
        const [ax, az] = along(t + (k / 8) * ahead);
        top = Math.max(top, ground(ax, az) * (1 - Math.abs(k) / 16));
      }
      const wanted = Math.max(top, ground(x, z)) + lift;
      const was = eased;
      eased = Number.isNaN(eased) ? wanted : eased + (wanted - eased) * (wanted > eased ? 0.25 : 0.05);
      player.position.splice(0, 3, x, Math.max(eased, ground(x, z) + 3) - player.eyeHeight, z);
      player.velocity.splice(0, 3, dx * speed, Number.isNaN(was) ? 0 : (eased - was) * 60, dz * speed);
      player.face(yaw, pitch);
    };
    await place(shot, { name: 'flight', hour: 16.5, at: along(-RUN_UP / 60), lift, yaw, pitch });
    await sample(shot, RUN_UP, (n) => move((n - RUN_UP) / 60));
    return sample(shot, seconds * 60, (n) => move(n / 60));
  }

  async function dive(shot: Shot) {
    const { player } = shot.scene;
    const ground = (x: number, z: number) => shot.scene.terrain.heightAt(x, z) ?? 0;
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
    await place(shot, { name: 'dive', hour: 16.5, at: [x0, z0], lift: height, yaw, pitch: -1.1 });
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
      player.position.splice(0, 3, x, eye - player.eyeHeight, z);
      player.velocity.splice(0, 3, 0, rise, speed);
      player.face(yaw, pitch);
    };
    return sample(shot, seconds * 60, move);
  }

  /** A big charge thrown straight down onto `target` from 45 cells over it, the eye held at `eye`; `seconds` at 30 frames a second from the throw. */
  async function charge(shot: Shot, eye: readonly number[], target: readonly number[], seen: readonly number[], seconds: number) {
    const { scene } = shot;
    const before = await sample(shot, BEFORE, () => pin(shot, eye), 1 / 30);
    pin(shot, [target[0]!, target[1]! + 45, target[2]!]);
    scene.player.face(scene.player.yaw, -Math.PI / 2 + 0.01);
    scene.use('big');
    pin(shot, eye);
    look(shot, eye, seen);
    return { before, after: await sample(shot, seconds * 30, () => pin(shot, eye), 1 / 30) };
  }

  let shot: Shot | undefined;
  const fresh = async () => {
    shot?.destroy();
    shot = await make();
    await shot.run(120);
    return shot;
  };
  for (const bench of benches) {
    benchNow = bench;
    stillOf = `${out}/${label}-${preset}${clouds ? '' : '-noclouds'}-${bench}`;
    if (bench === 'spawn') {
      const s = shot ?? (await fresh());
      await place(s, { name: 'spawn', hour: 16.5, wait: 3 });
      await s.run(60);
      const held = await sample(s, HELD);
      report(bench, held);
      // PARTS=1 times the main pass again without each of its parts
      if (process.env.PARTS === '1') {
        const mainOf = (taken: Sample[]) =>
          taken.reduce(
            (sum, x) => sum + x.passes!.reduce((own, pass, n) => own + ((pass.label ?? '').endsWith(' main') ? x.own![n]! : 0), 0),
            0,
          ) / taken.length;
        const rows = [`${label} ${revision} ${preset}${clouds ? '' : ' no-clouds'} spawn main ${mainOf(held).toFixed(3)}; without`];
        for (const part of s.scene.parts) {
          s.scene.omitPart(part);
          await s.run(30);
          rows.push(`${part} ${mainOf(await sample(s, 90)).toFixed(3)}`);
        }
        s.scene.omitPart();
        appendFileSync(`${out}/ledger.txt`, `${rows.join(', ')}\n`);
        process.stderr.write(`${rows.join(', ')}\n`);
      }
    } else if (bench === 'cruise' || bench === 'top') {
      const s = shot ?? (await fresh());
      report(bench, await fly(s, bench === 'cruise' ? CRUISE : TOP));
    } else if (bench === 'dive') {
      report(bench, await dive(shot ?? (await fresh())));
    } else if (bench === 'charge') {
      const s = shot ?? (await fresh());
      s.scene.freezeHour();
      const [bx, , bz] = SPAWN.position.map(Math.floor) as [number, number, number];
      const [fx, , fz] = facing(SPAWN.yaw, 0);
      await place(s, {
        name: 'charge',
        hour: 16.5,
        at: [bx - fx! * CHARGE.away, bz - fz! * CHARGE.away],
        lift: CHARGE.lift,
        yaw: SPAWN.yaw,
        pitch: 0,
      });
      const ground = landOf(s, bx, bz);
      const eye = s.scene.player.eye;
      const { before, after } = await charge(
        s,
        eye,
        [bx + 0.5, ground + 1, bz + 0.5],
        [bx + 0.5, ground + CHARGE.looks / 8, bz + 0.5],
        CHARGE.seconds,
      );
      const median = at(sortedOf(before.map((x) => x.gpu!)), 0.5);
      report(bench, after, `, calm before ${median.toFixed(2)}`);
      s.scene.freezeHour();
    } else if (bench === 'lake') {
      const s = await fresh();
      await place(s, { name: 'lake', hour: 12, at: [TARN.at[0], TARN.at[1]], height: TARN.surface + 30, yaw: 0, pitch: -0.3 });
      s.scene.freezeHour();
      const { at: bank, out } = breachOf(s);
      const y = landOf(s, bank[0], bank[1]);
      const eye = [bank[0] + out[0] * 26 - out[1] * 18, TARN.surface + 14, bank[1] + out[1] * 26 + out[0] * 18];
      await standAt(s, eye, [bank[0], TARN.surface, bank[1]]);
      const before = await sample(s, BEFORE, () => pin(s, eye));
      s.scene.blast([Math.floor(bank[0]) + 0.5, y, Math.floor(bank[1]) + 0.5], 8);
      const after = await sample(s, EVENT_SECONDS * 60, () => pin(s, eye));
      report(bench, after, `, calm before ${at(sortedOf(before.map((x) => x.gpu!)), 0.5).toFixed(2)}`);
      s.destroy();
      shot = undefined;
    } else if (bench === 'sea') {
      const s = await fresh();
      const [hx, , hz] = SPAWN.position;
      const ahead = facing(SPAWN.yaw, 0);
      const way = [ahead[0]!, ahead[2]!].map((v) => v / Math.hypot(ahead[0]!, ahead[2]!)) as [number, number];
      await place(s, { name: 'sea', hour: 12, at: [hx, hz], height: 70, yaw: 0, pitch: -0.3 });
      s.scene.freezeHour();
      const groundAt = (along: number) => s.scene.blocks.ground(Math.floor(hx + way[0] * along), Math.floor(hz + way[1] * along));
      let shore = 0;
      while (shore < 200 && groundAt(shore) >= SEA) shore++;
      const spot = [hx + way[0] * (shore + 8), hz + way[1] * (shore + 8)] as const;
      const y = landOf(s, spot[0], spot[1]);
      const eye = [spot[0] - way[0] * 24 - way[1] * 6, SEA + 12, spot[1] - way[1] * 24 + way[0] * 6];
      await standAt(s, eye, [spot[0] + way[0] * 60, SEA, spot[1] + way[1] * 60]);
      const before = await sample(s, BEFORE, () => pin(s, eye));
      s.scene.blocks.stamp(blastsOf.crater([Math.floor(spot[0]) + 0.5, y, Math.floor(spot[1]) + 0.5], 48, 1, blastsOf.HEAVY));
      const after = await sample(s, EVENT_SECONDS * 60, () => pin(s, eye));
      report(bench, after, `, calm before ${at(sortedOf(before.map((x) => x.gpu!)), 0.5).toFixed(2)}`);
      s.destroy();
      shot = undefined;
    } else if (bench === 'drain') {
      const s = await fresh();
      const [hx, hy, hz] = DRAIN.at;
      const eye = [hx - 20, SEA + 40, hz + 30];
      await place(s, { name: 'drain', hour: 12, at: [hx, hz], height: 70, yaw: 0, pitch: -0.3 });
      s.scene.freezeHour();
      await standAt(s, eye, [DRAIN.towards[0], SEA, DRAIN.towards[1]]);
      if (RESERVOIR) {
        s.scene.fluid.startLake((await lakeNear(DRAIN.towards, 1024)).members);
        for (let n = 0; n < 30; n++) {
          pin(s, eye);
          await s.run(1);
        }
      }
      // CALM=1 times 10 s of the lake at rest before the carve, as `drain-calm`; CALM=only stops there
      if (process.env.CALM) {
        report('drain-calm', await sample(s, 600, () => pin(s, eye)), `, awake ${s.scene.fluid.pooled.awake}`);
        if (process.env.CALM === 'only') continue;
      }
      const before = await sample(s, BEFORE, () => pin(s, eye));
      s.scene.brushes.apply({
        brush: 'sphere',
        target: { x: hx, y: hy, z: hz, nx: 0, ny: 1, nz: 0 },
        radius: DRAIN.radius,
        strength: 0.5,
        inverse: true,
        kind: Kind.soil,
      });
      s.scene.brushes.lift();
      report(
        bench,
        await sample(s, EVENT_SECONDS * 60, () => pin(s, eye)),
        `, calm before ${at(sortedOf(before.map((x) => x.gpu!)), 0.5).toFixed(2)}, awake ${s.scene.fluid.pooled.awake}`,
      );
      let seconds = EVENT_SECONDS;
      for (const from of [40, 90]) {
        for (; seconds < from; seconds += 1 / 60) {
          pin(s, eye);
          await s.run(1);
        }
        report(`drain-${from}s`, await sample(s, 600, () => pin(s, eye)), `, awake ${s.scene.fluid.pooled.awake}`);
        seconds += 10;
      }
      // DRAINED=1 waits for the lake's tiles to sleep, at most four minutes more, and times the view of it at rest
      if (process.env.DRAINED === '1') {
        // SETTLED_AT, in seconds, waits at least that long, so runs that settle at different times time the same sky
        const least = Number(process.env.SETTLED_AT ?? 0);
        for (let n = 0; n < 240 * 60 && (s.scene.fluid.pooled.awake > 0 || seconds < least); n++) {
          pin(s, eye);
          await s.run(1);
          seconds += 1 / 60;
        }
        report(
          'drain-settled',
          await sample(s, 600, () => pin(s, eye)),
          `, awake ${s.scene.fluid.pooled.awake} after ${seconds.toFixed(0)} s`,
        );
      }
    } else if (bench === 'falls') {
      const s = await fresh();
      await place(s, { name: 'falls', hour: 12 });
      s.scene.freezeHour();
      const [sx, , sz] = SPAWN.position.map(Math.floor) as [number, number, number];
      const { at: target, eye } = cornersBench(s.scene.blocks, s.scene.fluid, sx - 22, sz - 40).views.rough;
      for (let n = 0; n < 40; n++) await s.run(30);
      await standAt(s, eye, target, 1);
      report(bench, await sample(s, HELD, () => pin(s, eye)));
      s.destroy();
      shot = undefined;
    }
  }
  shot?.destroy();
}, 3_600_000);
