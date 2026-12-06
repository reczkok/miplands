import { frames } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { afterEach, expect, it, onTestFinished, vi } from 'vitest';
import { paced } from '../src/app/pace.ts';
import { settled } from '../src/app/rows.ts';
import { createScene } from '../src/app/scene.ts';

afterEach(() => {
  vi.unstubAllGlobals();
});

function fakeRaf() {
  let nextId = 1;
  const queued = new Map<number, (time: number) => void>();
  const requestAnimationFrame = vi.fn((cb: (time: number) => void) => {
    const id = nextId++;
    queued.set(id, cb);
    return id;
  });
  const cancelAnimationFrame = vi.fn((id: number) => {
    queued.delete(id);
  });
  vi.stubGlobal('requestAnimationFrame', requestAnimationFrame);
  vi.stubGlobal('cancelAnimationFrame', cancelAnimationFrame);
  const fire = (time: number) => {
    const entries = [...queued.entries()];
    queued.clear();
    for (const [, cb] of entries) cb(time);
  };
  return { queued, fire, requestAnimationFrame, cancelAnimationFrame };
}

it('gates refreshes to the FPS beat without adding extra GPU fences on skipped beats', async () => {
  const raf = fakeRaf();
  const onSubmittedWorkDone = vi.fn(async () => undefined);
  const schedule = paced(() => 60, { onSubmittedWorkDone }, 2);

  const ran: number[] = [];
  const step = (time: number) => {
    ran.push(time);
    schedule.request(step);
  };
  schedule.request(step);

  // 120 Hz display ticks every ~8.33 ms; 60 fps beat is ~16.67 ms
  for (const t of [0, 8.33, 16.67, 25, 33.33]) {
    raf.fire(t);
    await Promise.resolve();
    await Promise.resolve();
  }

  expect(ran).toEqual([0, 16.67, 33.33]);
  // One fence per scheduled frame (initial + 3 frame completions = 4), never on the 2 skipped beats
  expect(onSubmittedWorkDone).toHaveBeenCalledTimes(4);
});

it('bounds GPU frames in flight to inFlight ahead of unresolved onSubmittedWorkDone promises', async () => {
  const raf = fakeRaf();
  const resolvers: (() => void)[] = [];
  const queue = {
    onSubmittedWorkDone: vi.fn(
      () =>
        new Promise<undefined>((resolve) => {
          resolvers.push(() => resolve(undefined));
        }),
    ),
  };
  const schedule = paced(() => 0, queue, 2);

  let count = 0;
  let handle = 0;
  const tick = () => {
    count++;
    handle = schedule.request(tick);
  };

  // Start frame 1: queue before first submit is idle, so fence 0 resolves
  handle = schedule.request(tick);
  resolvers.shift()!();
  await Promise.resolve();
  raf.fire(0);
  expect(count).toBe(1);

  // Frame 2 is allowed while frame 1's fence is still pending
  await Promise.resolve();
  raf.fire(16);
  expect(count).toBe(2);

  // Frame 3 must wait because 2 frames (frame 1 & frame 2) are in flight
  await Promise.resolve();
  expect(raf.queued.size).toBe(0);
  raf.fire(32);
  expect(count).toBe(2);

  // Completing the oldest GPU fence lets frame 3 schedule and run
  resolvers.shift()!();
  await Promise.resolve();
  await Promise.resolve();
  expect(raf.queued.size).toBe(1);
  raf.fire(48);
  expect(count).toBe(3);

  // Cancelling stops any further pending callback cleanly
  schedule.cancel(handle);
  resolvers.shift()!();
  await Promise.resolve();
  await Promise.resolve();
  raf.fire(64);
  expect(count).toBe(3);
});

it('cancels a pending skipped-beat rAF cleanly', () => {
  const raf = fakeRaf();
  const schedule = paced(() => 30);
  const cb = vi.fn();

  // First beat runs immediately
  schedule.request(cb);
  raf.fire(0);
  expect(cb).toHaveBeenCalledTimes(1);

  // Next request hits a skipped beat at t=10 (< 33.3 - 2), scheduling a skip rAF
  const handle = schedule.request(cb);
  raf.fire(10);
  expect(cb).toHaveBeenCalledTimes(1);
  expect(raf.queued.size).toBe(1);

  schedule.cancel(handle);
  expect(raf.queued.size).toBe(0);
  raf.fire(50);
  expect(cb).toHaveBeenCalledTimes(1);
});

it('shrinks timestamp-free dynamic resolution under sustained 125 ms frames and resets cleanly', async () => {
  for (const budget of [8, 12, 16]) {
    const { root } = recordingRoot();
    const surface = offscreenSurface(root, { width: 128, height: 72, format: 'bgra8unorm' });
    const scene = await createScene(root, surface, { budget, fps: 60 });
    await settled(scene.rows);
    const loop = frames.create(root, (frame) => scene.frame(frame));
    onTestFinished(() => {
      loop.destroy();
      scene.destroy();
      surface.destroy();
      root.destroy();
    });

    let time = 0;
    for (let n = 0; n < 15; n++) loop.run((time += 0.125));
    expect(scene.stats().budgeted, `budget ${budget} ms`).toBeLessThan(1);
    // Sustained 8 FPS must stay shrunk even after hundreds of slow frames
    for (let n = 0; n < 600; n++) loop.run((time += 0.125));
    expect(scene.stats().budgeted, `budget ${budget} ms after 600 slow frames`).toBeLessThan(1);

    // Resetting timing clears the estimator so a single > 500 ms tab-resume spike is ignored
    scene.resetTiming();
    const beforeSpike = scene.stats().budgeted;
    loop.run((time += 2.0));
    expect(scene.stats().budgeted).toBe(beforeSpike);
  }
});

it('skips the first post-resume frame gap after resetTiming so a 300 ms tab switch does not halve render scale', async () => {
  const { root } = recordingRoot();
  const surface = offscreenSurface(root, { width: 128, height: 72, format: 'bgra8unorm' });
  const scene = await createScene(root, surface, { budget: 12, fps: 60 });
  await settled(scene.rows);
  const loop = frames.create(root, (frame) => scene.frame(frame));
  onTestFinished(() => {
    loop.destroy();
    scene.destroy();
    surface.destroy();
    root.destroy();
  });

  let time = 0;
  for (let n = 0; n < 20; n++) loop.run((time += 1 / 60));
  expect(scene.stats().budgeted).toBe(1);

  scene.resetTiming();
  loop.run((time += 0.3));
  for (let n = 0; n < 20; n++) loop.run((time += 1 / 60));
  expect(scene.stats().budgeted).toBe(1);
});
