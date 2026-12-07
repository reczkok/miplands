import { appendFileSync } from 'node:fs';
import { instrument, type GpuCommand } from '@typegpu/kit/debug/recording';
import { it, onTestFinished } from 'vitest';
import { globals } from 'webgpu';
import { landed, paceDawnPolls } from '../shoot.ts';

/**
 * The idle land brush's GPU time a frame at 2560×1440, every pass timed with the kit's debug
 * instrument: brushes off, then the land brush in hand at width 9 aimed at dry ground 40 off and
 * resting, Level sampled and ready where the tree has it, else Raise. The same file runs on both
 * trees; OUT names the file the lines go to, LABEL the tree.
 */
const ownTimes = (passes: GpuCommand[], floor: bigint) => {
  let previous = floor;
  return passes.map(({ start: begun, end }) => {
    const start = begun! > previous ? begun! : previous;
    previous = start;
    return end! > start ? Number(end! - start) / 1e6 : 0;
  });
};

it('times the idle land brush', async () => {
  const before = Object.keys(globals).map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const);
  Object.assign(globalThis, globals);
  onTestFinished(() => {
    for (const [name, descriptor] of before) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor);
      else Reflect.deleteProperty(globalThis, name);
    }
  });
  const instrumentation = instrument({ frames: 'animate' });
  let frame: GpuCommand[] | undefined;
  const all: GpuCommand[] = [];
  // Each pass labelled with the module and line that began it
  const site = () => {
    const stack = new Error().stack ?? '';
    const match = [...stack.matchAll(/\/src\/([\w.-]+)\.ts:(\d+)/g)][0];
    return match ? `${match[1]}:${match[2]}` : '?';
  };
  const encoder = GPUCommandEncoder.prototype;
  const original = { compute: encoder.beginComputePass, render: encoder.beginRenderPass };
  encoder.beginComputePass = function (descriptor) {
    return original.compute.call(this, { ...descriptor, label: `${site()} ${descriptor?.label ?? ''}`.trim() });
  };
  encoder.beginRenderPass = function (descriptor) {
    return original.render.call(this, { ...descriptor, label: `${site()} ${descriptor.label ?? ''}`.trim() });
  };
  onTestFinished(() => void Object.assign(encoder, { beginComputePass: original.compute, beginRenderPass: original.render }));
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
  paceDawnPolls();

  const shot = await landed(2560, 1440);
  const { scene } = shot;
  const { player, brushes, blocks } = scene;
  if (!player.flying) player.toggleFlying();
  scene.freezeHour();
  scene.freezeWater();
  const [x, z] = [Math.floor(player.position[0]!), Math.floor(player.position[2]!)];
  const ground = blocks.ground(x, z);
  player.position.splice(0, 3, x + 0.5, ground + 25, z + 40.5);
  await shot.run(1);
  player.face(0, Math.atan2(ground - 0.5 - player.eye[1]!, 40));
  for (let n = 0; n < 600 && !scene.rows.preview.ready; n++) await shot.run(1);
  await shot.run(60);
  const rows: string[] = [];
  const phase = async (name: string, frames: number) => {
    const sampled: GpuCommand[][] = [];
    const revision = blocks.bricks.revision;
    for (let n = 0; n < frames; n++) {
      frame = [];
      sampled.push(frame);
      await shot.run(1);
    }
    frame = undefined;
    for (let n = 0; n < 300 && all.some((pass) => pass.timestamps === 'written' && pass.end === undefined); n++)
      await new Promise((done) => setTimeout(done, 10));
    all.length = 0;
    let floor = 0n;
    const gpu: number[] = [];
    const named: Record<string, number[]> = {};
    for (const [frameAt, passes] of sampled.entries()) {
      const done = passes.filter((pass) => pass.end !== undefined);
      const own = ownTimes(done, floor);
      for (const { end } of done) if (end! > floor) floor = end!;
      gpu.push(own.reduce((sum, ms) => sum + ms, 0));
      done.forEach((pass, n) => {
        const times = (named[pass.label ?? pass.name] ??= Array<number>(sampled.length).fill(0));
        times[frameAt]! += own[n]!;
      });
    }
    const at = (values: number[], share: number) => [...values].sort((a, b) => a - b)[Math.floor(values.length * share)]!;
    rows.push(
      `${name.padEnd(26)} GPU ${at(gpu, 0.5).toFixed(3)} ms median, ${at(gpu, 0.95).toFixed(3)} p95 · bricks revision +${blocks.bricks.revision - revision}`,
    );
    // Means, not medians: a pass under the timer's step reads 0 or one step a frame, and its mean is its time
    means.push(
      Object.fromEntries(Object.entries(named).map(([pass, times]) => [pass, times.reduce((sum, ms) => sum + ms, 0) / times.length])),
    );
  };
  const means: Record<string, number>[] = [];
  await phase('off', 240);
  brushes.toggle();
  const tool = brushes.choose('level') === 'level' ? 'level' : brushes.choose('raise');
  brushes.setRadius(9);
  for (let n = 0; n < 20; n++) await shot.run(1);
  if (tool === 'level') brushes.press(false);
  for (let n = 0; n < 60; n++) await shot.run(1);
  const state = tool === 'level' ? ` (${(brushes as unknown as { pad: { is: string } }).pad.is})` : '';
  await phase(`${tool} w9 idle${state}`, 240);
  // The passes whose mean moved by 5 µs or more, off against idle
  const [off, idle] = means as [Record<string, number>, Record<string, number>];
  for (const pass of new Set([...Object.keys(off), ...Object.keys(idle)])) {
    const [a, b] = [off[pass] ?? 0, idle[pass] ?? 0];
    if (Math.abs(b - a) >= 0.005) rows.push(`  ${pass}: ${a.toFixed(3)} → ${b.toFixed(3)} ms mean`);
  }
  appendFileSync(process.env.OUT ?? 'levelcost.txt', `${process.env.LABEL ?? ''}\n${rows.join('\n')}\n`);
  shot.destroy();
}, 600_000);
