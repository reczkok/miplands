import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import { createScene } from '../src/scene.ts';

/**
 * The generator's heavy functions, by name and the start of their WGSL parameters, as other
 * modules' functions share their names. Driver compilers, DXC worst, inline every call: a kernel
 * compiles in the time of the copies it holds.
 */
const HEAVY = {
  groundAt: 'xz: vec2f, spacing: f32',
  columnAt: 'cell: vec2i, spacing: i32, blast',
  burntOf: 'blast',
  downhillOf: 'trunk',
  generated: 'cell: vec2i',
} as const;

/** How many copies of each heavy function inlining writes out: its call paths from the entry points. */
function copiesIn(code: string) {
  const fns = new Map<string, { entry: boolean; params: string; body: string }>();
  const header = /(@(?:compute|vertex|fragment)[^\n]*\s*)?fn (\w+)\s*\(/g;
  for (let m = header.exec(code); m; m = header.exec(code)) {
    const open = code.indexOf('{', header.lastIndex);
    let end = open;
    for (let depth = 0; end < code.length; end++) {
      if (code[end] === '{') depth++;
      else if (code[end] === '}' && --depth === 0) break;
    }
    const params = code.slice(header.lastIndex, code.indexOf(')', header.lastIndex)).replace(/\s+/g, ' ').trim();
    fns.set(m[2] as string, { entry: m[1] !== undefined, params, body: code.slice(open, end + 1) });
    header.lastIndex = end;
  }
  const memo = new Map<string, Map<string, number>>();
  const reached = (name: string): Map<string, number> => {
    const known = memo.get(name);
    if (known) return known;
    const total = new Map([[name, 1]]);
    for (const other of fns.keys()) {
      const sites = (fns.get(name)?.body.match(new RegExp(`(?<![\\w.])${other}\\s*\\(`, 'g')) ?? []).length;
      if (sites) for (const [inner, n] of reached(other)) total.set(inner, (total.get(inner) ?? 0) + sites * n);
    }
    memo.set(name, total);
    return total;
  };
  const counts = new Map<string, number>();
  for (const [name, { entry }] of fns) if (entry) for (const [inner, n] of reached(name)) counts.set(inner, (counts.get(inner) ?? 0) + n);
  return Object.fromEntries(
    Object.entries(HEAVY).map(([base, params]) => {
      const name = [...fns.keys()].find((n) => (n === base || n.startsWith(`${base}_`)) && fns.get(n)?.params.startsWith(params));
      return [base, name ? (counts.get(name) ?? 0) : 0];
    }),
  ) as Record<keyof typeof HEAVY, number>;
}

it('calls the generator once in each kernel', async () => {
  const { root } = recordingRoot();
  const device = root.device;
  const codes = new WeakMap<GPUShaderModule, string>();
  const createShaderModule = device.createShaderModule.bind(device);
  device.createShaderModule = (descriptor) => {
    const module = createShaderModule(descriptor);
    codes.set(module, descriptor.code);
    return module;
  };
  const kernels: Record<string, string> = {};
  const createComputePipelineAsync = device.createComputePipelineAsync.bind(device);
  device.createComputePipelineAsync = (descriptor) => {
    kernels[descriptor.label ?? ''] = codes.get(descriptor.compute.module) ?? '';
    return createComputePipelineAsync(descriptor);
  };
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  const loam = await createScene(root, surface);
  await loam.later;

  const copies = Object.fromEntries(
    Object.entries(kernels)
      .map(([label, code]) => [label, copiesIn(code)] as const)
      .filter(([, counts]) => Object.values(counts).some(Boolean)),
  );
  const ground = { groundAt: 1, columnAt: 0, burntOf: 0, downhillOf: 0, generated: 0 };
  const column = { ...ground, columnAt: 1, burntOf: 1 };
  const trees = { ...ground, downhillOf: 1 };
  expect(copies).toEqual({
    // A trunk's turn reads the ground beside it, apart from the columns
    derive: { ...column, groundAt: 2, downhillOf: 1, generated: 1 },
    bed: { ...column, generated: 1 },
    fillTiles: column,
    fillMaps: column,
    lay: column,
    layRuns: column,
    listTrees: trees,
    listWoods: trees,
    fillVolume: trees,
    scrollVolume: trees,
  });
  loam.destroy();
  surface.destroy();
  root.destroy();
});
