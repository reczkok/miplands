import { writeFileSync } from 'node:fs';
import { it } from 'vitest';

/**
 * Times each pipeline's compile on dawn.node, one at a time, cold to the Metal cache: every
 * module's copy of the random generator's hash takes a multiplier new to this run, which costs
 * the compiler the same and changes its source. Writes the times by label to `OUT`.
 */
const NONCE = `${(Math.floor(Math.random() * 0x7fffffff) * 2 + 1) >>> 0}u`;

it('compiles', async () => {
  const times: [string, number][] = [];
  let chain: Promise<unknown> = Promise.resolve();
  const serially = <T>(label: string, make: () => Promise<T>) => {
    const run = chain.then(async () => {
      const began = performance.now();
      const made = await make();
      times.push([label, performance.now() - began]);
      return made;
    });
    chain = run.catch(() => undefined);
    return run;
  };
  const { gpuRoot } = await import('@typegpu/kit/testing/dawn');
  const probe = await gpuRoot();
  const proto = Object.getPrototypeOf(probe.device) as GPUDevice;
  const { createShaderModule, createComputePipelineAsync, createRenderPipelineAsync } = proto;
  proto.createShaderModule = function (this: GPUDevice, descriptor) {
    return createShaderModule.call(this, { ...descriptor, code: descriptor.code.replaceAll('3982152891u', NONCE) });
  };
  proto.createComputePipelineAsync = function (this: GPUDevice, descriptor) {
    return serially(descriptor.label ?? '?', () => createComputePipelineAsync.call(this, descriptor));
  };
  proto.createRenderPipelineAsync = function (this: GPUDevice, descriptor) {
    return serially(`render ${descriptor.label ?? '?'}`, () => createRenderPipelineAsync.call(this, descriptor));
  };
  probe.destroy();
  const { stage } = await import('../shoot.ts');
  const { QUALITY } = await import('../../src/app/scene.ts');
  const began = performance.now();
  const shot = await stage(640, 360, { ...QUALITY.max, seeded: false });
  await chain;
  const total = performance.now() - began;
  shot.scene.destroy?.();
  Object.assign(proto, { createShaderModule, createComputePipelineAsync, createRenderPipelineAsync });
  writeFileSync(process.env.OUT ?? 'compile.json', JSON.stringify({ total, times }, null, 1));
}, 600_000);
