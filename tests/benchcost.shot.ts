import { execFileSync } from 'node:child_process';
import { appendFileSync, writeFileSync } from 'node:fs';
import { constants, performance, PerformanceObserver, type PerformanceEntry } from 'node:perf_hooks';
import { setImmediate } from 'node:timers/promises';
import { getHeapSpaceStatistics } from 'node:v8';
import { it, onTestFinished } from 'vitest';
import { QUALITY } from '../src/scene.ts';
import { towards } from '../src/sky.ts';
import { outputPath, place, stage, withoutOf } from './shoot.ts';

/**
 * Frame cost at 2560×1440 at the recipe bench, held: the three trees from the bench's start at
 * 16:00, and the oaks from 20 cells at noon; and flying F at about 440 cells a second, as the
 * page's `fast` does, and held there; and the world's jungle and palm shore, and a wood of giants from inside, held. BENCH=trees grows the bench,
 * WITHOUT=twigs,leaves omits those details, QUALITY=low, medium
 * or max draws a preset at its own size, VIEWS picks views;
 * LABEL prefixes each result in the timing ledger. GC_EVENTS=1 records GC/frame overlaps to JSON.
 * GC_MEMORY=1 also records process memory and V8 spaces every 30 sampled frames.
 * FORCE_GC=1 also collects once before sampling (use NODE_OPTIONS=--expose-gc for the worker).
 * PACE_DAWN=1 polls Dawn's Node event pump with a reusable 1 ms timer.
 */
const VIEWS = [
  { name: 'bench-eye', hour: 16, at: [3712, -2736] as [number, number], lift: 0, yaw: Math.atan2(3712 - 3712, -2736 + 2785), pitch: 0.12 },
  { name: 'oak-20', hour: 12, at: [3704, -2796] as [number, number], lift: 0, yaw: Math.atan2(3704 - 3690, -2796 + 2814), pitch: 0.25 },
  // Both from 74 cells up, whatever trees stand under the start
  { name: 'fast', hour: 17.3, at: [3670, -2894] as [number, number], height: 74, yaw: 0.85, pitch: -0.15, fly: true },
  { name: 'fast-still', hour: 17.3, at: [3670, -2894] as [number, number], height: 74, yaw: 0.85, pitch: -0.15 },
  // The world's stands: a grown giant across a lake, and a shore of palms
  { name: 'jungle-still', hour: 12, at: [2900, 3228] as [number, number], height: 58, yaw: Math.atan2(2900 - 2935, 3228 - 3188), pitch: 0.12 },
  { name: 'jungle-46', hour: 12, at: [2905, 3223] as [number, number], lift: 14, yaw: Math.atan2(2905 - 2935, 3223 - 3188), pitch: 0.05 },
  { name: 'shore-still', hour: 12, at: [3440, 2640] as [number, number], height: 50, yaw: Math.atan2(3440 - 3420, 2640 - 2580), pitch: 0.05 },
  // A wood's edge where oaks stand among firs, at eye height
  { name: 'edge-still', hour: 12, at: [3585, -2670] as [number, number], lift: 0, yaw: Math.atan2(3585 - 3526, -2670 + 2674), pitch: 0.05 },
  // Inside a wood of giants at eye height, towards the afternoon sun through its air
  { name: 'wood-still', hour: 15.5, at: [3643, -2894] as [number, number], lift: 0, yaw: Math.atan2(-towards(15.5).x, -towards(15.5).z), pitch: 0.08 },
];
/** The height a flight holds, over the tallest crowns on its way. */
const FLIGHT = 330;
const SAMPLES = 360;
const LONG_FRAME = 30;
const GC_KIND: Record<number, string> = {
  [constants.NODE_PERFORMANCE_GC_MAJOR]: 'major',
  [constants.NODE_PERFORMANCE_GC_MINOR]: 'minor',
  [constants.NODE_PERFORMANCE_GC_MINOR_MARK_SWEEP]: 'minor-mark-sweep',
  [constants.NODE_PERFORMANCE_GC_INCREMENTAL]: 'incremental',
  [constants.NODE_PERFORMANCE_GC_WEAKCB]: 'weak-callback',
};
type FrameTime = { began: number; recorded: number; completed: number };

function memoryAt(sample: number) {
  const memory = process.memoryUsage();
  const spaces = getHeapSpaceStatistics();
  const used = (name: string) => spaces.find((space) => space.space_name === name)?.space_used_size ?? 0;
  return {
    sample,
    at: performance.now(),
    ...memory,
    oldSpace: used('old_space'),
    largeObjectSpace: used('large_object_space'),
    newSpace: used('new_space'),
  };
}

function paceDawnPolls() {
  const immediate = globalThis.setImmediate;
  let pending: (() => void) | undefined;
  let timer: NodeJS.Timeout | undefined;
  let polls = 0;
  function poll() {
    const callback = pending;
    pending = undefined;
    callback?.();
  }
  function schedule(callback: (...args: unknown[]) => void, ...args: unknown[]) {
    // Dawn schedules an unnamed native callback and ignores the returned handle.
    if (pending || args.length || typeof callback !== 'function' || callback.name ||
        Function.prototype.toString.call(callback) !== 'function () { [native code] }') {
      return immediate(callback, ...args);
    }
    polls++;
    pending = callback;
    if (timer) timer.refresh();
    else timer = setTimeout(poll, 1);
  }
  Object.defineProperty(globalThis, 'setImmediate', { value: schedule });
  onTestFinished(() => {
    globalThis.setImmediate = immediate;
    if (timer) clearTimeout(timer);
    if (pending) immediate(pending);
  });
  return () => polls;
}

function observeGc() {
  const entries: PerformanceEntry[] = [];
  const frames: FrameTime[] = [];
  const observer = new PerformanceObserver((batch) => entries.push(...batch.getEntries()));
  observer.observe({ entryTypes: ['gc'] });
  onTestFinished(() => observer.disconnect());
  return {
    frames,
    frameTiming(began: number, recorded: number, completed: number) {
      frames.push({ began, recorded, completed });
    },
    async events(from: number, until: number, firstSample: number) {
      // Deliver the last sample's GC notification before reading the trace
      await setImmediate();
      entries.push(...observer.takeRecords());
      return entries.filter((entry) => entry.startTime >= from && entry.startTime < until).map((entry) => {
        const { kind, flags } = (entry as PerformanceEntry & { detail: { kind: number; flags: number } }).detail;
        const end = entry.startTime + entry.duration;
        const frame = frames.findIndex(({ began, completed }) => entry.startTime < completed && end > began);
        const phase = frame < 0 ? null : entry.startTime >= frames[frame]!.recorded ? 'queue' : 'record';
        return {
          kind: GC_KIND[kind] ?? `unknown-${kind}`,
          flags,
          began: entry.startTime,
          duration: entry.duration,
          frame: frame < 0 ? null : frame,
          sample: frame >= firstSample ? frame - firstSample : null,
          phase,
        };
      });
    },
  };
}

it('records frame and queue-completion wall time', async () => {
  const preset = process.env.QUALITY;
  const quality = QUALITY[preset as keyof typeof QUALITY];
  const names = process.env.VIEWS?.split(',');
  const views = VIEWS.filter(({ name }) => !names || names.includes(name));
  if (!views.length) throw new Error('VIEWS must name at least one benchmark view');
  const force = process.env.FORCE_GC === '1';
  const collect = globalThis.gc;
  if (force && !collect) throw new Error('FORCE_GC=1 requires --expose-gc in the Vitest worker');
  const measureMemory = process.env.GC_MEMORY === '1';
  const pacedDawn = process.env.PACE_DAWN === '1';
  const countPolls = pacedDawn ? paceDawnPolls() : undefined;
  const gc = force || measureMemory || pacedDawn || process.env.GC_EVENTS === '1' ? observeGc() : undefined;
  let eventsFrom = performance.now();
  const treeBench = process.env.BENCH === 'trees';
  const without = withoutOf(process.env.WITHOUT) ?? quality?.without;
  const shot = await stage(2560, 1440, { ...quality, seeded: false, treeBench, without, frameTiming: gc?.frameTiming });
  const info = shot.root.device.adapterInfo;
  const revision = execFileSync('git', ['rev-parse', 'HEAD'], {
    cwd: new URL('..', import.meta.url),
    encoding: 'utf8',
  }).trim();
  const label = process.env.LABEL ?? 'unlabelled';
  const ledger = new URL('../shots/benchcost.txt', import.meta.url);
  const out = outputPath('benchcost.txt');
  appendFileSync(out, [
    '',
    `${new Date().toISOString()} ${revision} ${label}`,
    `Dawn on ${process.platform}/${process.arch}, ${info?.description || info?.device || 'adapter unreported'}`,
    `Output ${shot.surface.width}x${shot.surface.height}, ${treeBench ? 'tree bench' : 'world'}, preset ${preset ?? 'default'}, omitted ${without?.join(',') || 'none'}`,
    `Fixed 1/60 s step, 120 warmup frames after placement, ${SAMPLES} sampled frames`,
    ...(pacedDawn ? ['Dawn callbacks paced on a 1 ms Node timer'] : []),
    '',
  ].join('\n'));
  const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
  for (const view of views) {
    await place(shot, { ...view, wait: 3 });
    // The sun held where it stands, so the shadows' layers stay drawn
    if (!shot.loam.frozen.hour) shot.loam.freezeHour();
    const { player } = shot.loam;
    if ('fly' in view) {
      // Three notches up from 45 with the fast key held: about 440 cells a second
      player.keys.add('KeyW');
      player.keys.add('AltLeft');
      for (let n = 0; n < 3; n++) {
        player.scroll(-120);
        await shot.run(6);
      }
    }
    await shot.run(120);
    const [cpu, completion]: number[][] = [[], []];
    const firstSample = gc?.frames.length ?? 0;
    const memory: ReturnType<typeof memoryAt>[] | undefined = measureMemory ? [] : undefined;
    const pollsAtStart = countPolls?.() ?? 0;
    if (force) collect!();
    memory?.push(memoryAt(0));
    for (let n = 0; n < SAMPLES; n++) {
      // A flight held at one height, so the trees under it never lift the eye
      if ('fly' in view) player.position[1] = FLIGHT;
      const [c, g] = await shot.timed();
      cpu.push(c);
      completion.push(g);
      if ((n + 1) % 30 === 0) memory?.push(memoryAt(n + 1));
    }
    const dawnPolls = countPolls && countPolls() - pollsAtStart;
    const sorted = [...completion].sort((a, b) => a - b);
    const eye = player.eye.map((v) => v.toFixed(2)).join(' ');
    const speed = 'fly' in view ? `, speed ${player.speed.toFixed(0)}` : '';
    const record = `record ${median(cpu).toFixed(2)} ms`;
    const queued = `${median(completion).toFixed(2)} ms`;
    const max = sorted[SAMPLES - 1]!;
    const p99 = sorted[Math.ceil(SAMPLES * 0.99) - 1]!;
    const spread = `p10 ${sorted[36]!.toFixed(2)}, p90 ${sorted[324]!.toFixed(2)}, p99 ${p99.toFixed(2)}, max ${max.toFixed(2)}`;
    appendFileSync(ledger, `${label} ${view.name}: ${record}, gpu ${queued} (${spread}, eye ${eye}${speed})\n`);

    const { width, height } = shot.loam.screen.regions.depth;
    appendFileSync(out,
      `${view.name}: draw ${width}x${height}, hour ${shot.loam.day.hour.toFixed(2)}, eye ${eye}, yaw ${player.yaw.toFixed(2)}, pitch ${player.pitch.toFixed(2)}${speed}\n` +
      `  ${record}, queue-completion wall time ${queued} (${spread})\n`,
    );
    if (gc) {
      const frames = gc.frames.slice(firstSample);
      const until = frames.at(-1)!.completed;
      const events = await gc.events(eventsFrom, until, firstSample);
      const gcCounts: Record<string, number> = { major: 0, minor: 0 };
      for (const { began, kind } of events) {
        if (began < frames[0]!.began) continue;
        gcCounts[kind] = (gcCounts[kind] ?? 0) + 1;
      }
      const longFrames = frames.flatMap(({ began, recorded, completed }, sample) => {
        if (completed - began <= LONG_FRAME) return [];
        const collections = events.filter((event) => event.sample === sample);
        return [{
          sample,
          frame: firstSample + sample,
          recordMs: recorded - began,
          queueMs: completed - recorded,
          frameMs: completed - began,
          majorGc: collections.some((event) => event.kind === 'major'),
          collections,
        }];
      });
      writeFileSync(outputPath(`bench-gc/${label}-${view.name}.json`), JSON.stringify({
        revision, label, view: view.name, preset, force, firstSample, max, p99, longFrames, gcCounts, memory, pacedDawn, dawnPolls, events, frames,
      }, null, 2));
      eventsFrom = until;
    }
    if ('fly' in view) {
      player.keys.clear();
      for (let n = 0; n < 3; n++) player.scroll(120);
      await shot.run(6);
    }
  }
  shot.destroy();
}, 1_800_000);
