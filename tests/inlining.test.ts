import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import { createScene } from '../src/app/scene.ts';
import { settled } from '../src/app/rows.ts';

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
} as const;

/** The library's 2D lattice gradient, which a Perlin sample hashes its corners with. */
const GRADIENT = { computeJunctionGradient: 'pos: vec2i' } as const;

/** How many copies of each of `heavy`'s functions inlining writes out: its call paths from the entry points. */
function copiesIn<Heavy extends Record<string, string>>(code: string, heavy: Heavy) {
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
    Object.entries(heavy).map(([base, params]) => {
      const name = [...fns.keys()].find((n) => (n === base || n.startsWith(`${base}_`)) && fns.get(n)?.params.startsWith(params));
      return [base, name ? (counts.get(name) ?? 0) : 0];
    }),
  ) as Record<keyof Heavy, number>;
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
  const scene = await createScene(root, surface);
  await settled(scene.rows);

  const copies = Object.fromEntries(
    Object.entries(kernels)
      .map(([label, code]) => [label, copiesIn(code, HEAVY)] as const)
      .filter(([, counts]) => Object.values(counts).some(Boolean)),
  );
  const ground = { groundAt: 1, columnAt: 0, burntOf: 0, downhillOf: 0 };
  const column = { ...ground, columnAt: 1, burntOf: 1 };
  // A palm's lean reads the lowland's height beside its trunk, not the ground
  const trees = { ...ground, groundAt: 0, downhillOf: 1 };
  expect(copies).toEqual({
    // The editor's kernels, derives, beds, lays and surveys, read the columns of the generator's
    // passes; a derive grows the recipes' trees
    gen: column,
    derive: trees,
    // One kernel fills a level's maps whole or tile by tile
    fillMaps: column,
    prepare: column,
    // Open water's ring of points reads the shaped land alone
    seaRing: ground,
    listTrees: trees,
    listWoods: trees,
    askTrees: trees,
    // One kernel fills the volume whole or slides it
    fillVolume: trees,
  });
  // Each Perlin sample writes out one lattice gradient, its hashing and its random generator's
  // steps, where `perlin2d.sample` wrote four: a sample more in the ground adds one to each kernel
  const gradients = Object.fromEntries(
    Object.keys(copies).map((label) => [label, copiesIn(kernels[label] ?? '', GRADIENT).computeJunctionGradient]),
  );
  expect(gradients).toEqual({
    gen: 152,
    derive: 18,
    fillMaps: 159,
    prepare: 152,
    seaRing: 101,
    listTrees: 14,
    listWoods: 14,
    askTrees: 14,
    fillVolume: 14,
  });
  scene.destroy();
  surface.destroy();
  root.destroy();
});
