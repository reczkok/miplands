import { execFileSync } from 'node:child_process';
import { appendFileSync, existsSync, writeFileSync } from 'node:fs';
import { it, onTestFinished, vi } from 'vitest';
import { globals } from 'webgpu';
import * as blastsOf from '../../src/effects/blasts.ts';
import { Kind, SEA, VOLUME } from '../../src/world/cells.ts';
import { facing } from '../../src/sim/player.ts';
import { QUALITY, SPAWN } from '../../src/app/scene.ts';
import { VIEW, WATER } from '../../src/app/reach.ts';
import { AWAKE, MARGIN } from '../../src/terrain/terrain.ts';
import { outputPath, place, stage } from '../shoot.ts';

// The terrain keeps its editor to itself: the bench keeps the one it makes, to time its upload
const made = vi.hoisted(() => ({ editor: undefined as object | undefined }));
vi.mock('../src/terrain/editor.ts', async (original) => {
  const editor = await original<typeof import('../../src/terrain/editor.ts')>();
  return { ...editor, create: (...args: Parameters<typeof editor.create>) => (made.editor = editor.create(...args)) };
});

/**
 * Frame cost through water events at 2560×1440, each from a fixed eye in a scene of its own: a
 * charge through a raised pond's bank, a channel dug from one, a big charge in the river a breach
 * lets out, a channel's fall dammed at its source, and the sea let into a dry basin. Each event
 * records `BEFORE` frames before and `SECONDS` seconds after, with every pass timed on the GPU and
 * the scene's modules timed on the CPU. QUALITY picks a preset (default medium), EVENTS some
 * events, SECONDS the time after, LABEL names the run in `shots/waterbench.txt`.
 */
type Shot = Awaited<ReturnType<typeof stage>>;
type Scene = Shot['scene'];

const BEFORE = 120;
const SECONDS = Number(process.env.SECONDS ?? 20);
/**
 * CAPTURE=<path>:<frames after the event> pauses each event that many frames after it begins, or
 * before with a negative count, for a Metal capture: it writes `<path>-<event>.ready` holding its
 * pid, waits for `<path>-<event>.go` and goes on, for `gpucapture start -p <pid> -c <frames>` to
 * take the frames that follow. A capture arms a little after it starts, so a pause a frame or two
 * early still takes the event's frame.
 */
const CAPTURE = process.env.CAPTURE
  ? { file: process.env.CAPTURE.split(':')[0]!, after: Number(process.env.CAPTURE.split(':')[1] ?? 30) }
  : undefined;

async function captureHere(file: string) {
  writeFileSync(`${file}.ready`, String(process.pid));
  while (!existsSync(`${file}.go`)) await new Promise((done) => setTimeout(done, 100));
}

/** DRY=1 lays no tile again when its water moves, to bound what those lays cost. */
const DRY = process.env.DRY === '1';
/**
 * Water work to leave out after staging, to bound what making it cheaper could win: `lists`, the
 * water's draw lists, and `relist`, the window's spaces listed again as the land changes. The water
 * runs wrong without it; the ledger names what was left out.
 */
const SKIP = new Set(process.env.SKIP?.split(',') ?? []);

/**
 * FULL=1 keeps as many tiles past the volume awake as the Water step allows from the event on, the
 * nearest the eye, to bound what the far water costs at its cap.
 */
const FULL = process.env.FULL === '1';

/** Whether passes with no label or module are named for where they begin, at a cost on the CPU. */
const NAMED = process.env.NAMED === '1';
/** Queries for a frame's passes, two each. */
const QUERIES = 1024;

/** The raised ponds found in the lake district north-west of the start: centre, surface. */
const TARNS = {
  /** 36 across, the land outside 8 under it. */
  e: { at: [-3546, -5506], surface: 42.85, across: 36 },
  /** 44 across, 6 over the land outside. */
  d: { at: [-3534, -5002], surface: 48.85, across: 44 },
  /** 48 across, high on a slope, 8 over the land outside. */
  c: { at: [-3152, -6012], surface: 63.85, across: 48 },
  /** 168 across, 16 over the lowland round it. */
  a: { at: [-2616, -4986], surface: 52.85, across: 168 },
} as const;
type Tarn = (typeof TARNS)[keyof typeof TARNS];

/**
 * Every pass of a frame timed on the GPU, named for its label, the module recording it, or where
 * it was begun. Patches the encoders once; `attach` times a device's frames.
 */
function timePasses() {
  // Dawn's own classes: the kit installs them as globals only while a test's root lives
  const { GPUCommandEncoder, GPUQueue } = globals as unknown as typeof globalThis;
  const encoder = GPUCommandEncoder.prototype;
  const queue = GPUQueue.prototype;
  const original = { compute: encoder.beginComputePass, render: encoder.beginRenderPass, finish: encoder.finish, write: queue.writeBuffer };
  let timing: { querySet: GPUQuerySet; resolved: GPUBuffer; mapped: GPUBuffer } | undefined;
  let names: string[] = [];
  let resolvedNames: string[] = [];
  let section: string | undefined;
  const uploads = new Map<string, { bytes: number; calls: number }>();
  const sites = (): string => {
    const [prepare, limit] = [Error.prepareStackTrace, Error.stackTraceLimit];
    Error.stackTraceLimit = 16;
    Error.prepareStackTrace = (_error, frames) => frames;
    const frames = new Error().stack as unknown as NodeJS.CallSite[];
    Error.prepareStackTrace = prepare;
    Error.stackTraceLimit = limit;
    const found: string[] = [];
    for (const frame of frames) {
      const file = frame.getFileName() ?? '';
      if (file.includes('node_modules') || file.includes('/tests/')) continue;
      const match = file.match(/\/src\/([\w.-]+)\.ts/);
      if (match) found.push(`${match[1]}:${frame.getLineNumber()}`);
      if (found.length === 2) break;
    }
    return found.join('<') || '?';
  };
  const timed = <T extends GPURenderPassDescriptor | GPUComputePassDescriptor>(descriptor: T | undefined): T => {
    const at = names.length;
    if (!timing || descriptor?.timestampWrites || at * 2 + 2 > QUERIES) return descriptor ?? ({} as T);
    names.push(descriptor?.label ?? section ?? (NAMED ? sites() : '?'));
    return {
      ...descriptor,
      timestampWrites: { querySet: timing.querySet, beginningOfPassWriteIndex: at * 2, endOfPassWriteIndex: at * 2 + 1 },
    } as T;
  };
  encoder.beginComputePass = function (descriptor) {
    return original.compute.call(this, timed(descriptor));
  };
  encoder.beginRenderPass = function (descriptor) {
    return original.render.call(this, timed(descriptor));
  };
  encoder.finish = function (descriptor) {
    if (timing && names.length) {
      this.resolveQuerySet(timing.querySet, 0, names.length * 2, timing.resolved, 0);
      this.copyBufferToBuffer(timing.resolved, 0, timing.mapped, 0, names.length * 16);
      resolvedNames = names;
      names = [];
    }
    return original.finish.call(this, descriptor);
  };
  queue.writeBuffer = function (buffer, offset, data, dataOffset, size) {
    // A typed array's offset and size count its elements, any other source's bytes
    const unit =
      ArrayBuffer.isView(data) && !(data instanceof DataView) ? (data as unknown as { BYTES_PER_ELEMENT: number }).BYTES_PER_ELEMENT : 1;
    const whole = 'byteLength' in data ? data.byteLength / unit : 0;
    const bytes = (size ?? whole - (dataOffset ?? 0)) * unit;
    const name = buffer.label || section || 'other';
    const was = uploads.get(name) ?? { bytes: 0, calls: 0 };
    uploads.set(name, { bytes: was.bytes + bytes, calls: was.calls + 1 });
    return original.write.call(this, buffer, offset, data as GPUAllowSharedBufferSource, dataOffset, size);
  };
  onTestFinished(() => {
    Object.assign(encoder, { beginComputePass: original.compute, beginRenderPass: original.render, finish: original.finish });
    queue.writeBuffer = original.write;
  });
  return {
    /** Times the passes of `device`'s frames from now on. */
    attach(device: GPUDevice) {
      timing = {
        querySet: device.createQuerySet({ type: 'timestamp', count: QUERIES }),
        resolved: device.createBuffer({ size: QUERIES * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
        mapped: device.createBuffer({ size: QUERIES * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      };
      names = [];
      resolvedNames = [];
    },
    detach() {
      timing = undefined;
    },
    /** Runs `work` with the passes it begins and the bytes it writes named `name`. */
    within<T>(name: string, work: () => T): T {
      const outer = section;
      section = name;
      try {
        return work();
      } finally {
        section = outer;
      }
    },
    /**
     * The last frame's passes in the order begun: each one's name and its share of the frame, how
     * far its end lies past every end before it, the first from its begin; then the frame's span
     * from the first begin to the last end, and the bytes and writes by buffer since the last read.
     */
    async read() {
      const passes: [string, number][] = [];
      const taken = new Map(uploads);
      uploads.clear();
      if (!timing || !resolvedNames.length) return { passes, span: 0, uploads: taken };
      const { mapped } = timing;
      await mapped.mapAsync(GPUMapMode.READ, 0, resolvedNames.length * 16);
      const stamps = new BigUint64Array(mapped.getMappedRange(0, resolvedNames.length * 16));
      let [first, last] = [stamps[0]!, stamps[0]!];
      resolvedNames.forEach((name, n) => {
        const [begin, end] = [stamps[n * 2]!, stamps[n * 2 + 1]!];
        if (begin < first) first = begin;
        passes.push([name, end > last ? Number(end - last) / 1e6 : 0]);
        if (end > last) last = end;
      });
      mapped.unmap();
      resolvedNames = [];
      return { passes, span: Number(last - first) / 1e6, uploads: taken };
    },
  };
}

/** Wraps a module's method so its CPU time and passes count to `name`. */
function wrap(timer: ReturnType<typeof timePasses>, cpu: Map<string, number>, owner: object, method: string, name: string) {
  const target = owner as Record<string, (...args: unknown[]) => unknown>;
  const inner = target[method]!.bind(owner);
  target[method] = (...args: unknown[]) => {
    const began = performance.now();
    try {
      return timer.within(name, () => inner(...args));
    } finally {
      cpu.set(name, (cpu.get(name) ?? 0) + performance.now() - began);
    }
  };
}

/** The land's height, from level 0's map. */
const landOf = (scene: Scene, x: number, z: number) => scene.terrain.landAt(Math.floor(x), Math.floor(z)) ?? 0;

/**
 * Where to breach a raised pond: along the way out whose ground falls lowest within 14 cells past
 * its bank, the bank's first column from `from` cells out, the way out and the lowest ground past
 * it, read from the volume's cells.
 */
function breachOf(scene: Scene, tarn: Tarn, from = 0) {
  const ground = (x: number, z: number) => scene.blocks.ground(Math.floor(x), Math.floor(z));
  let best = { at: [0, 0] as [number, number], out: [0, 0] as [number, number], low: Infinity, bank: 0 };
  for (let k = 0; k < 64; k++) {
    const angle = (k / 64) * Math.PI * 2;
    const out = [Math.cos(angle), Math.sin(angle)] as [number, number];
    let bank = -1;
    for (let r = from; r < tarn.across; r += 0.5) {
      const top = ground(tarn.at[0] + out[0] * r, tarn.at[1] + out[1] * r);
      if (top >= tarn.surface) {
        bank = r;
        break;
      }
    }
    if (bank < 0) continue;
    let low = Infinity;
    for (let r = bank + 4; r < bank + 14; r++) {
      const top = ground(tarn.at[0] + out[0] * r, tarn.at[1] + out[1] * r);
      if (top > 0) low = Math.min(low, top);
    }
    if (low < best.low) best = { at: [tarn.at[0] + out[0] * bank, tarn.at[1] + out[1] * bank], out, low, bank };
  }
  if (process.env.DEBUG === '1') {
    const row = (dx: number, dz: number) =>
      Array.from({ length: 31 }, (_, k) => ground(tarn.at[0] + dx * (k - 15) * 2, tarn.at[1] + dz * (k - 15) * 2)).join(' ');
    const { player } = scene;
    appendFileSync(
      outputPath('waterbench/debug.txt'),
      `${JSON.stringify({ tarn, best, player: player.position, ready: scene.blocks.ready })}\n x: ${row(1, 0)}\n z: ${row(0, 1)}\n`,
    );
  }
  return best;
}

/** The way out of a pond whose land falls lowest just past its shore, read from the maps. */
function lowestWay(scene: Scene, tarn: Tarn) {
  let best = { out: [1, 0] as [number, number], low: Infinity };
  for (let k = 0; k < 64; k++) {
    const angle = (k / 64) * Math.PI * 2;
    const out = [Math.cos(angle), Math.sin(angle)] as [number, number];
    let low = Infinity;
    for (let r = tarn.across / 2 + 6; r < tarn.across / 2 + 20; r++)
      low = Math.min(low, landOf(scene, tarn.at[0] + out[0] * r, tarn.at[1] + out[1] * r));
    if (low < best.low) best = { out, low };
  }
  return best;
}

/** Stands the eye at `eye`, looking at `target`, and lets the window and the picture settle there. */
async function standAt(shot: Shot, eye: readonly number[], target: readonly number[], seconds = 3) {
  const { player } = shot.scene;
  const [dx, dy, dz] = [eye[0]! - target[0]!, eye[1]! - target[1]!, eye[2]! - target[2]!];
  player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
  pin(shot, eye);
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

function pin(shot: Shot, eye: readonly number[]) {
  const { player } = shot.scene;
  player.position.splice(0, 3, eye[0]!, eye[1]! - (player.eye[1] - player.position[1]!), eye[2]!);
}

/** Loads the land about a column, from above. */
async function goTo(shot: Shot, x: number, z: number, height: number) {
  await place(shot, { name: 'water', hour: 12, at: [x, z], height, yaw: 0, pitch: -0.3 });
  if (!shot.scene.frozen.hour) shot.scene.freezeHour();
}

/** Digs out a box of columns, `y0` up to `y1`, along `out` from `from` for `length`, `half` either side. */
function trench(
  scene: Scene,
  from: readonly number[],
  out: readonly number[],
  length: number,
  half: number,
  y0: number,
  y1: number,
  kind: number = Kind.air,
) {
  const done = new Set<string>();
  for (let along = 0; along < length; along += 0.5) {
    for (let side = -half; side <= half; side += 0.5) {
      const [x, z] = [Math.floor(from[0]! + out[0]! * along - out[1]! * side), Math.floor(from[1]! + out[1]! * along + out[0]! * side)];
      if (done.has(`${x},${z}`)) continue;
      done.add(`${x},${z}`);
      for (let y = y0; y <= y1; y++) if (kind !== Kind.air || scene.blocks.get(x, y, z) !== Kind.air) scene.put(x, y, z, kind);
    }
  }
}

/** Water depths along a line, as last read back, for the debug notes. */
function depthsAlong(scene: Scene, line: Line) {
  return Array.from({ length: Math.ceil(line.length / 2) }, (_, k) => {
    const [x, z] = [line.from[0]! + line.out[0]! * k * 2, line.from[1]! + line.out[1]! * k * 2];
    const water = scene.fluid.waterAt(x, z);
    return `${scene.blocks.ground(Math.floor(x), Math.floor(z))}+${water === undefined ? '?' : water.toFixed(1)}`;
  }).join(' ');
}
type Line = { from: readonly number[]; out: readonly number[]; length: number };

interface Event {
  name: string;
  /** Builds the scene and stands the eye; returns what the event does at its start, and a line through it to note depths along. */
  stage(shot: Shot): Promise<{ act: () => void; line: Line }>;
}

const EVENTS: Event[] = [
  {
    // A charge set on the bank of a pond whose land outside lies 8 cells lower
    name: 'rim-blast',
    async stage(shot) {
      const tarn = TARNS.e;
      await goTo(shot, tarn.at[0], tarn.at[1], tarn.surface + 30);
      const { at, out } = breachOf(shot.scene, tarn);
      const y = landOf(shot.scene, at[0], at[1]);
      await standAt(
        shot,
        [at[0] + out[0] * 26 - out[1] * 18, tarn.surface + 14, at[1] + out[1] * 26 + out[0] * 18],
        [at[0], tarn.surface, at[1]],
      );
      return {
        act: () => shot.scene.blast([Math.floor(at[0]) + 0.5, y, Math.floor(at[1]) + 0.5], 8),
        line: { from: [at[0] - out[0] * 10, at[1] - out[1] * 10], out, length: 30 },
      };
    },
  },
  {
    // A channel three wide dug from a pond's water out through its bank, two cells under its surface
    name: 'channel-dig',
    async stage(shot) {
      const tarn = TARNS.d;
      await goTo(shot, tarn.at[0], tarn.at[1], tarn.surface + 30);
      const { at, out } = breachOf(shot.scene, tarn);
      const from = [at[0] - out[0] * 3, at[1] - out[1] * 3];
      await standAt(
        shot,
        [at[0] + out[0] * 34 - out[1] * 10, tarn.surface + 30, at[1] + out[1] * 34 + out[0] * 10],
        [at[0] + out[0] * 6, tarn.surface - 2, at[1] + out[1] * 6],
      );
      return {
        act: () => trench(shot.scene, from, out, 30, 1, Math.floor(tarn.surface) - 2, Math.floor(tarn.surface) + 6),
        line: { from, out, length: 34 },
      };
    },
  },
  {
    // A pond on a slope let out through a breach into a river down the slope; a big charge thrown
    // into the river 30 cells downstream
    name: 'big-river',
    async stage(shot) {
      const tarn = TARNS.c;
      await goTo(shot, tarn.at[0], tarn.at[1], tarn.surface + 30);
      const { at, out } = breachOf(shot.scene, tarn);
      trench(shot.scene, [at[0] - out[0] * 3, at[1] - out[1] * 3], out, 40, 1, Math.floor(tarn.surface) - 3, Math.floor(tarn.surface) + 8);
      const eye = [at[0] + out[0] * 40 - out[1] * 60, tarn.surface + 30, at[1] + out[1] * 40 + out[0] * 60];
      const target = [at[0] + out[0] * 30, landOf(shot.scene, at[0] + out[0] * 30, at[1] + out[1] * 30), at[1] + out[1] * 30];
      // The river runs for a while before the charge
      await standAt(shot, eye, target, 20);
      const act = () => {
        const { player } = shot.scene;
        pin(shot, [target[0]!, target[1]! + 45, target[2]!]);
        player.face(player.yaw, -Math.PI / 2 + 0.01);
        shot.scene.use('big');
        pin(shot, eye);
        const [dx, dy, dz] = [eye[0]! - target[0]!, eye[1]! - target[1]!, eye[2]! - target[2]!];
        player.face(Math.atan2(dx, dz), -Math.atan2(dy, Math.hypot(dx, dz)));
      };
      return { act, line: { from: [at[0] - out[0] * 3, at[1] - out[1] * 3], out, length: 44 } };
    },
  },
  {
    // A channel from the great pond out over its bank, where it falls to the lowland, dammed at
    // the pond once its fall runs
    name: 'falls-cut',
    async stage(shot) {
      const tarn = TARNS.a;
      await goTo(shot, tarn.at[0], tarn.at[1], tarn.surface + 40);
      const way = lowestWay(shot.scene, tarn).out;
      // Near the bank, so the volume holds it
      await goTo(shot, tarn.at[0] + (way[0] * tarn.across) / 2, tarn.at[1] + (way[1] * tarn.across) / 2, tarn.surface + 20);
      const { at, out } = breachOf(shot.scene, tarn, tarn.across / 2 - 30);
      const from = [at[0] - out[0] * 4, at[1] - out[1] * 4];
      let length = 4;
      while (length < 40 && landOf(shot.scene, at[0] + out[0] * length, at[1] + out[1] * length) >= tarn.surface - 6) length++;
      trench(shot.scene, from, out, length + 4, 1, Math.floor(tarn.surface) - 1, Math.floor(tarn.surface) + 8);
      const lip = [at[0] + out[0] * length, at[1] + out[1] * length];
      await standAt(
        shot,
        [lip[0]! + out[0] * 24 - out[1] * 14, tarn.surface + 26, lip[1]! + out[1] * 24 + out[0] * 14],
        [lip[0]! - out[0] * 4, tarn.surface - 6, lip[1]! - out[1] * 4],
        20,
      );
      return {
        act: () => trench(shot.scene, from, out, 4, 1, Math.floor(tarn.surface) - 1, Math.floor(tarn.surface) + 1, Kind.stone),
        line: { from, out, length: length + 12 },
      };
    },
  },
  {
    // Sixteen springs, as many as run at once, each 20 cells a second over 13 columns for 60 s of
    // steps, in a ring about the highest land within 640 cells of the start: the water runs down
    // every slope past the volume, the most the water's steps and awake tiles meet
    name: 'hill-flood',
    async stage(shot) {
      const [hx, , hz] = SPAWN.position;
      await goTo(shot, hx, hz, 90);
      let peak = [hx, hz, -Infinity];
      for (let z = hz - 640; z <= hz + 640; z += 16) {
        for (let x = hx - 640; x <= hx + 640; x += 16) {
          const height = shot.scene.terrain.heightAt(x, z) ?? -Infinity;
          if (height > peak[2]!) peak = [x, z, height];
        }
      }
      const [px, pz, top] = peak as [number, number, number];
      await goTo(shot, px, pz, top + 40);
      const springs = Array.from({ length: 16 }, (_, n) => [
        px + 24 * Math.cos((n / 16) * Math.PI * 2),
        pz + 24 * Math.sin((n / 16) * Math.PI * 2),
      ]);
      await standAt(shot, [px - 50, top + 60, pz - 50], [px + 20, top - 20, pz + 20], 6);
      if (process.env.DEBUG === '1') appendFileSync(outputPath('waterbench/debug.txt'), `hill-flood: peak ${px} ${pz} ${top}\n`);
      const act = () => {
        for (const [x, z] of springs) shot.scene.fluid.pour(x!, z!, { water: 20, reach: 2, seconds: 60 });
      };
      return { act, line: { from: [px, pz], out: [Math.SQRT1_2, Math.SQRT1_2], length: 120 } };
    },
  },
  {
    // A big charge set on the sea's bed 8 cells out from the shore by the start
    name: 'sea-charge',
    async stage(shot) {
      const [hx, , hz] = SPAWN.position;
      const ahead = facing(SPAWN.yaw, 0);
      const out = [ahead[0]!, ahead[2]!].map((v) => v / Math.hypot(ahead[0]!, ahead[2]!));
      await goTo(shot, hx, hz, 70);
      const groundAt = (along: number) => shot.scene.blocks.ground(Math.floor(hx + out[0]! * along), Math.floor(hz + out[1]! * along));
      let shore = 0;
      while (shore < 200 && groundAt(shore) >= SEA) shore++;
      const at = [hx + out[0]! * (shore + 8), hz + out[1]! * (shore + 8)];
      const y = landOf(shot.scene, at[0]!, at[1]!);
      await standAt(
        shot,
        [at[0]! - out[0]! * 24 - out[1]! * 6, SEA + 12, at[1]! - out[1]! * 24 + out[0]! * 6],
        [at[0]! + out[0]! * 60, SEA, at[1]! + out[1]! * 60],
      );
      return {
        act: () => shot.scene.blocks.stamp(blastsOf.crater([Math.floor(at[0]!) + 0.5, y, Math.floor(at[1]!) + 0.5], 48, 1, blastsOf.HEAVY)),
        line: { from: at, out, length: 60 },
      };
    },
  },
  {
    // A basin dug dry under the sea's level behind a wall three cells thick at the shore by the
    // start, the wall blasted
    name: 'flood-basin',
    async stage(shot) {
      const [hx, , hz] = SPAWN.position;
      const ahead = facing(SPAWN.yaw, 0);
      const out = [ahead[0]!, ahead[2]!].map((v) => v / Math.hypot(ahead[0]!, ahead[2]!));
      await goTo(shot, hx, hz, 70);
      const groundAt = (along: number) => shot.scene.blocks.ground(Math.floor(hx + out[0]! * along), Math.floor(hz + out[1]! * along));
      let shore = 0;
      while (shore < 60 && groundAt(shore) >= SEA) shore++;
      // The basin begins 8 cells back from the first dry land, all of it dry; a channel three
      // wide runs to it from the sea, shut by a plug of stone at its end that the charge breaks
      let dry = shore;
      while (dry > 0 && groundAt(dry) < SEA + 1) dry--;
      const at = (along: number) => [hx + out[0]! * along, hz + out[1]! * along];
      const basin = at(dry - 8);
      const plug = at(dry - 6);
      trench(shot.scene, basin, [-out[0]!, -out[1]!], 24, 10, SEA - 5, SEA + 24);
      trench(shot.scene, at(shore + 2), [-out[0]!, -out[1]!], shore + 2 - (dry - 8), 1, SEA - 5, SEA + 8);
      trench(shot.scene, at(dry - 5), [-out[0]!, -out[1]!], 3, 1, SEA - 5, SEA + 2, Kind.stone);
      if (process.env.DEBUG === '1') appendFileSync(outputPath('waterbench/debug.txt'), `flood: shore ${shore}, dry ${dry}\n`);
      const wall = plug;
      const eye = [basin[0]! - out[0]! * 30 - out[1]! * 30, SEA + 22, basin[1]! - out[1]! * 30 + out[0]! * 30];
      await standAt(shot, eye, [basin[0]! - out[0]! * 8, SEA - 3, basin[1]! - out[1]! * 8], 6);
      return {
        act: () => shot.scene.blast([wall[0]! + 0.5, SEA - 1, wall[1]! + 0.5], 6),
        line: { from: [wall[0]! + out[0]! * 8, wall[1]! + out[1]! * 8], out: [-out[0]!, -out[1]!], length: 36 },
      };
    },
  },
];

const quantile = (sorted: number[], q: number) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * q) - 1))]!;
const spread = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b);
  return {
    median: quantile(sorted, 0.5),
    p90: quantile(sorted, 0.9),
    p95: quantile(sorted, 0.95),
    p99: quantile(sorted, 0.99),
    max: sorted.at(-1)!,
  };
};
const fixed = (n: number) => n.toFixed(2);

/** What a pass is part of, for the table. */
function partOf(name: string) {
  if (name === 'fluid') return 'sim';
  if (name === 'terrain') return 'terrain';
  if (name === 'faces') return 'faces';
  if (name === 'lists') return 'lists';
  if (/water|shelves|sea|fall/.test(name) || name.startsWith('falls')) return 'water draw';
  if (name === 'main') return 'main';
  if (/shadow/.test(name)) return 'shadow';
  return 'rest';
}
const PARTS = ['sim', 'terrain', 'faces', 'lists', 'water draw', 'main', 'shadow', 'rest'];
const SECTIONS = ['fluid', 'terrain', 'upload', 'faces', 'heights', 'raised', 'lists', 'stamping'];

it('records frames through water events', async () => {
  const preset = (process.env.QUALITY ?? 'medium') as keyof typeof QUALITY;
  const quality = QUALITY[preset];
  const names = process.env.EVENTS?.split(',');
  const events = EVENTS.filter(({ name }) => !names || names.includes(name));
  if (!events.length) throw new Error('EVENTS must name at least one event');
  const label = process.env.LABEL ?? 'unlabelled';
  const revision = execFileSync('git', ['rev-parse', '--short', 'HEAD'], {
    cwd: new URL('../..', import.meta.url),
    encoding: 'utf8',
  }).trim();
  // Every device asks for timestamps
  const request = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = function (descriptor) {
    return request.call(this, { ...descriptor, requiredFeatures: [...(descriptor?.requiredFeatures ?? []), 'timestamp-query'] });
  };
  onTestFinished(() => {
    GPUAdapter.prototype.requestDevice = request;
  });
  // A capture times nothing and stills slow the frames they follow, so both keep out of the ledger
  const ledger = new URL(
    CAPTURE || process.env.SHOOT === '1' ? '../../shots/generated/waterbench-captures.txt' : '../../shots/waterbench.txt',
    import.meta.url,
  );
  appendFileSync(
    ledger,
    `\n${new Date().toISOString()} ${revision} ${label}: preset ${preset}, 2560x1440, ${BEFORE} frames before, ${SECONDS} s after, 1/60 s frames, water ${WATER}×, view ${VIEW}×\n`,
  );
  const timer = timePasses();
  for (const event of events) {
    const shot = await stage(2560, 1440, { ...quality, seeded: false });
    if (!CAPTURE) timer.attach(shot.root.device);
    await shot.run(240);
    const cpu = new Map<string, number>();
    const { scene } = shot;
    wrap(timer, cpu, scene.terrain, 'record', 'terrain');
    wrap(timer, cpu, scene.fluid, 'record', 'fluid');
    wrap(timer, cpu, scene.faces, 'record', 'faces');
    wrap(timer, cpu, scene.sea, 'record', 'lists');
    wrap(timer, cpu, scene.blocks, 'work', 'stamping');
    wrap(timer, cpu, scene.terrain, 'highestWithin', 'heights');
    wrap(timer, cpu, made.editor!, 'upload', 'upload');
    wrap(timer, cpu, made.editor!, 'raisedWithin', 'raised');
    // The event's own work: the stamp it starts, its effects and any water it pours
    wrap(timer, cpu, scene.blocks, 'stamp', 'stamp');
    wrap(timer, cpu, scene.effects, 'blast', 'effects');
    wrap(timer, cpu, scene.fluid, 'pour', 'pour');
    // Tiles laid again for their water, those in the window apart: the window draws its own water
    const watered = scene.terrain.watered;
    const laid = { window: new Set<number>(), past: new Set<number>() };
    scene.terrain.watered = (bx, bz) => {
      const [x, z] = [scene.terrain.origins[0]!.x + MARGIN, scene.terrain.origins[0]!.y + MARGIN];
      const inside = bx * 16 >= x && bz * 16 >= z && (bx + 1) * 16 <= x + VOLUME && (bz + 1) * 16 <= z + VOLUME;
      (inside ? laid.window : laid.past).add(bx * 65536 + bz);
      if (!DRY) watered(bx, bz);
    };
    const { act, line } = await event.stage(shot);
    if (SKIP.has('lists')) scene.sea.record = () => {};
    if (SKIP.has('relist')) {
      const raised = scene.terrain.raised;
      Object.defineProperty(scene.terrain, 'raised', { get: () => raised });
    }
    const debug = (when: string) =>
      process.env.DEBUG === '1' &&
      appendFileSync(outputPath('waterbench/debug.txt'), `${label} ${event.name} ${when}: ${depthsAlong(scene, line)}\n`);
    debug('before');
    const eye = [scene.player.position[0]!, scene.player.eye[1], scene.player.position[2]!];
    type Sample = {
      cpu: number;
      queue: number;
      gpu: number;
      parts: Record<string, number>;
      sections: Record<string, number>;
      act: number;
      actParts: Record<string, number>;
      uploads: number;
      uploaded: Record<string, [number, number]>;
      laid: [number, number];
      jobs: [number, number];
      awake: [number, number];
      passes: [string, number][];
    };
    const samples: Sample[] = [];
    // The editor's derive and lay jobs a frame
    const jobsOf = () => (made.editor as { cached: { derived: number; laid: number } }).cached;
    const total = BEFORE + SECONDS * 60;
    const stills =
      process.env.SHOOT === '1'
        ? new Set([BEFORE - 1, BEFORE + 30, BEFORE + 120, BEFORE + 300, BEFORE + 600, total - 1])
        : new Set<number>();
    // The tiles about the eye, ring by ring from just past the volume, as many as wake at once
    const [ex, ez] = [Math.floor(eye[0]! / 16), Math.floor(eye[2]! / 16)];
    const full: [number, number][] = [];
    for (let r = VOLUME / 32 + 1; full.length < AWAKE; r++) {
      for (let tz = ez - r; tz <= ez + r; tz++) {
        for (let tx = ex - r; tx <= ex + r; tx++)
          if (Math.max(Math.abs(tx - ex), Math.abs(tz - ez)) === r && full.length < AWAKE) full.push([tx, tz]);
      }
    }
    // What staging wrote counts in no frame
    await timer.read();
    for (let n = 0; n < total; n++) {
      // The event's own work on the CPU counts apart from the frame's
      let acted = 0;
      let actParts: Record<string, number> = {};
      if (n === BEFORE) {
        cpu.clear();
        const began = performance.now();
        act();
        acted = performance.now() - began;
        actParts = Object.fromEntries(cpu);
      }
      if (FULL && n >= BEFORE) for (const [tx, tz] of full) scene.fluid.wake(tx, tz);
      if (CAPTURE && n === BEFORE + CAPTURE.after) await captureHere(`${CAPTURE.file}-${event.name}`);
      if (stills.has(n - 1)) await shot.shoot(`waterbench/${label}-${event.name}-${n - 1 - BEFORE}`);
      pin(shot, eye);
      cpu.clear();
      laid.window.clear();
      laid.past.clear();
      const had = jobsOf();
      const [recorded, queued] = await shot.timed();
      const done = jobsOf();
      const { passes, span, uploads } = await timer.read();
      const parts: Record<string, number> = {};
      for (const [name, ms] of passes) parts[partOf(name)] = (parts[partOf(name)] ?? 0) + ms;
      samples.push({
        cpu: recorded,
        queue: queued,
        gpu: span,
        parts,
        sections: Object.fromEntries(cpu),
        act: acted,
        actParts,
        uploads: [...uploads.values()].reduce((sum, { bytes }) => sum + bytes, 0),
        uploaded: Object.fromEntries([...uploads].map(([name, { bytes, calls }]) => [name, [bytes, calls]])),
        laid: [laid.window.size, laid.past.size],
        jobs: [done.derived - had.derived, done.laid - had.laid],
        awake: [scene.fluid.pooled.stepping, scene.fluid.pooled.waiting],
        passes: n === BEFORE || n === BEFORE + 1 ? passes : [],
      });
    }
    debug('after');
    const before = samples.slice(0, BEFORE);
    const after = samples.slice(BEFORE);
    const base = spread(before.map(({ gpu }) => gpu)).median;
    const baseCpu = spread(before.map(({ cpu }) => cpu)).median;
    // How long the frame stays over its calm cost: the last frame whose 30-frame median stands
    // more than a tenth, and at least 0.3 ms, over the median before
    const elevated = (values: number[], calm: number) => {
      let last = -1;
      for (let n = 0; n + 30 <= values.length; n++) {
        if (spread(values.slice(n, n + 30)).median > calm + Math.max(0.3, calm * 0.1)) last = n + 30;
      }
      return last < 0 ? 0 : last / 60;
    };
    const features = ['shader-f16', 'subgroups'].filter((feature) => shot.root.device.features.has(feature)).join(', ') || 'none';
    const left = [...SKIP, ...(DRY ? ['lays'] : [])];
    const lines = [
      `${label} ${event.name} (eye ${eye.map((v) => v.toFixed(1)).join(' ')}; features ${features}${left.length ? `; left out ${left.join(', ')}` : ''}${FULL ? '; every awake tile held' : ''}):`,
    ];
    const row = (name: string, values: number[], calm: number) => {
      const s = spread(values);
      lines.push(
        `  ${name.padEnd(12)} before ${fixed(calm)} | after median ${fixed(s.median)} p90 ${fixed(s.p90)} p95 ${fixed(s.p95)} p99 ${fixed(s.p99)} max ${fixed(s.max)}`,
      );
    };
    row(
      'gpu',
      after.map(({ gpu }) => gpu),
      base,
    );
    row(
      'queue wall',
      after.map(({ queue }) => queue),
      spread(before.map(({ queue }) => queue)).median,
    );
    row(
      'cpu record',
      after.map(({ cpu }) => cpu),
      baseCpu,
    );
    lines.push(
      `  elevated: gpu ${elevated(
        after.map(({ gpu }) => gpu),
        base,
      ).toFixed(1)} s, cpu ${elevated(
        after.map(({ cpu }) => cpu),
        baseCpu,
      ).toFixed(
        1,
      )} s; frames over 8 ms gpu ${after.filter(({ gpu }) => gpu > 8).length}, over 16.7 ms ${after.filter(({ gpu }) => gpu > 16.7).length}`,
    );
    for (const part of PARTS)
      row(
        `gpu ${part}`,
        after.map(({ parts }) => parts[part] ?? 0),
        spread(before.map(({ parts }) => parts[part] ?? 0)).median,
      );
    for (const name of SECTIONS)
      row(
        `cpu ${name}`,
        after.map(({ sections }) => sections[name] ?? 0),
        spread(before.map(({ sections }) => sections[name] ?? 0)).median,
      );
    const kb = (values: number[]) => (values.reduce((sum, v) => sum + v, 0) / values.length / 1024).toFixed(1);
    lines.push(
      `  uploads: before ${kb(before.map(({ uploads }) => uploads))} KB a frame, after ${kb(after.map(({ uploads }) => uploads))} KB a frame, most ${(Math.max(...after.map(({ uploads }) => uploads)) / 1024).toFixed(1)} KB`,
    );
    // The buffers written most after the event: mean and most bytes a frame, and most writes
    const names = new Set(after.flatMap(({ uploaded }) => Object.keys(uploaded)));
    const written = [...names].map((name) => {
      const bytes = after.map(({ uploaded }) => uploaded[name]?.[0] ?? 0);
      return {
        name,
        mean: bytes.reduce((sum, v) => sum + v, 0) / bytes.length,
        most: Math.max(...bytes),
        calls: Math.max(...after.map(({ uploaded }) => uploaded[name]?.[1] ?? 0)),
      };
    });
    written.sort((a, b) => b.most - a.most);
    lines.push(
      `  most written: ${written
        .slice(0, 6)
        .map(({ name, mean, most, calls }) => `${name} ${(mean / 1024).toFixed(1)}/${(most / 1024).toFixed(1)} KB x${calls}`)
        .join(', ')}`,
    );
    const acting = after[0]!.actParts;
    lines.push(
      `  event on the CPU: ${fixed(after[0]!.act)} ms (${Object.entries(acting)
        .map(([name, ms]) => `${name} ${fixed(ms)}`)
        .join(', ')})`,
    );
    const lays = (side: 0 | 1) => after.reduce((sum, { laid }) => sum + laid[side], 0);
    lines.push(
      `  tiles laid again for their water: ${lays(0)} in the window, ${lays(1)} past it, on ${after.filter(({ laid }) => laid[0] + laid[1] > 0).length} frames${DRY ? ' (DRY: none laid)' : ''}`,
    );
    const jobs = (side: 0 | 1) => after.reduce((sum, { jobs }) => sum + jobs[side], 0);
    lines.push(`  editor jobs: ${jobs(0)} tiles derived, ${jobs(1)} places laid`);
    const awake = (side: 0 | 1, at = after.length - 1) => Math.max(...after.slice(0, at + 1).map(({ awake }) => awake[side]));
    lines.push(
      `  awake tiles past the volume: most stepping ${awake(0)} (by 5 s ${awake(0, 300)}, 10 s ${awake(0, 600)}), most waiting ${awake(1)}`,
    );
    appendFileSync(ledger, `${lines.join('\n')}\n`);
    writeFileSync(
      outputPath(`waterbench/${label}-${event.name}.json`),
      JSON.stringify({ revision, label, event: event.name, preset, eye, samples }),
    );
    timer.detach();
    shot.destroy();
  }
}, 3_600_000);
