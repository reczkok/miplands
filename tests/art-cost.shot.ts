import { appendFileSync } from 'node:fs';
import { instrument, type GpuCommand } from '@typegpu/kit/debug/recording';
import { it, onTestFinished, vi } from 'vitest';
import { globals } from 'webgpu';
import { paceDawnPolls } from './shoot.ts';

// Compare a bracketed sequence of builds in one exclusive hold on the same edited terrace.
// VIEW=1.5 WATER=4 match the desktop Max settings chosen before tests/view.ts requests its device.
it.runIf(!!process.env.ART_TIMING)('times the Max frame on the block-art terrace', async () => {
  const before = Object.keys(globals).map(name => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const);
  Object.assign(globalThis, globals);
  onTestFinished(() => {
    for (const [name, descriptor] of before) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor);
      else Reflect.deleteProperty(globalThis, name);
    }
  });
  paceDawnPolls();
  const recorder = instrument({ frames: 'animate' });
  let collecting: GpuCommand[] | undefined;
  recorder.start({
    capturing: () => false, splitComputePasses: () => false,
    deviceRequested() {}, frameStarted() {}, callbackTimed() {}, timed() {},
    submitted(commands) { collecting?.push(...commands); },
  });
  try {
    for (const direction of process.env.ART_TIMING!.split(',')) {
      const query = new URLSearchParams(location.search);
      query.set('art', direction);
      Object.assign(globalThis, { location: { search: '?' + query } });
      vi.resetModules();
      const { QUALITY } = await import('../src/scene.ts');
      const { VIEW, WATER } = await import('../src/reach.ts');
      const { compose } = await import('./art-stage.ts');
      const { stage, outputPath } = await import('./shoot.ts');
      if (VIEW !== 1.5 || WATER !== 4) throw new Error('Max requires VIEW=1.5 and WATER=4');
      const shot = await stage(2560, 1440, { ...QUALITY.max, seeded: true, aim: false });
      try {
        const view = process.env.ART_VIEW ?? 'close';
        await compose(shot, view);
        await shot.run(60);
        const frames: GpuCommand[][] = [];
        for (let i = 0; i < 72; i++) {
          collecting = [];
          frames.push(collecting);
          await shot.run(1);
        }
        collecting = undefined;
        for (let n = 0; n < 200 && frames.some(frame => frame.some(p => p.timestamps === 'written' && p.end === undefined)); n++) {
          await new Promise(done => setTimeout(done, 10));
        }
        const times = frames.map(frame => {
          const spans = frame.filter(pass => pass.start !== undefined && pass.end !== undefined);
          if (!spans.length) throw new Error('The device returned no GPU timestamps');
          const begin = spans.reduce((min, s) => s.start! < min ? s.start! : min, spans[0]!.start!);
          const end = spans.reduce((max, s) => s.end! > max ? s.end! : max, spans[0]!.end!);
          return Number(end - begin) / 1e6;
        });
        appendFileSync(outputPath(process.env.ART_ALBUM ? `${process.env.ART_ALBUM}/timing-${view}.jsonl` : 'art2/timing.jsonl'), JSON.stringify({ direction, times }) + '\n');
      } finally {
        shot.destroy();
      }
    }
  } finally {
    recorder[Symbol.dispose]();
  }
});
