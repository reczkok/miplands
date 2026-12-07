import { frames, pipelines } from '@typegpu/kit';
import { offscreenSurface, recordingRoot } from '@typegpu/kit/testing';
import { expect, it } from 'vitest';
import { Kind, STOREYS, VOLUME } from '../src/world/cells.ts';
import { createScene } from '../src/app/scene.ts';
import { PHONE } from '../src/app/reach.ts';
import { settled } from '../src/app/rows.ts';
import { BRUSH_NAMES } from '../src/tools/tools.ts';

/**
 * Finds Safari-breaking lone-`vec3f` uniform bindings in WGSL: both bare `var<uniform> x: vec3f;`
 * (or `vec3<f32>`) and `struct S { <single vec3f member> }` referenced by `var<uniform> ...: S;`.
 */
function findLoneVec3fUniforms(code: string): string[] {
  const hits: string[] = [];
  const cleaned = code.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
  for (const match of cleaned.matchAll(/\bvar\s*<\s*uniform\s*>\s+(\w+)\s*:\s*(?:vec3f|vec3\s*<\s*f32\s*>)\s*;/g)) {
    hits.push(match[0]);
  }
  const soloVec3Structs = new Set<string>();
  for (const match of cleaned.matchAll(/\bstruct\s+(\w+)\s*\{([^{}]*)\}/g)) {
    const name = match[1]!;
    const body = match[2]!.trim();
    if (!body) continue;
    const members = body
      .split(',')
      .map((part) => part.trim())
      .filter(Boolean);
    if (members.length === 1 && /:\s*(?:vec3f|vec3\s*<\s*f32\s*>)\s*$/.test(members[0]!)) {
      soloVec3Structs.add(name);
    }
  }
  if (soloVec3Structs.size > 0) {
    for (const match of cleaned.matchAll(/\bvar\s*<\s*uniform\s*>\s+(\w+)\s*:\s*(\w+)\s*;/g)) {
      if (soloVec3Structs.has(match[2]!)) hits.push(match[0]);
    }
  }
  return hits;
}

it('detects both bare vec3f uniforms and single-vec3f uniform structs while allowing multi-field structs', () => {
  expect(findLoneVec3fUniforms('@group(0) @binding(0) var<uniform> u: vec3f;')).toHaveLength(1);
  expect(findLoneVec3fUniforms('@group(0) @binding(0) var<uniform> u: vec3<f32>;')).toHaveLength(1);
  expect(findLoneVec3fUniforms('struct Solo { v: vec3f }\n@group(0) @binding(0) var<uniform> u: Solo;')).toHaveLength(1);
  expect(findLoneVec3fUniforms('struct Solo {\n  @align(16) v: vec3<f32>,\n}\n@group(0) @binding(0) var<uniform> u: Solo;')).toHaveLength(
    1,
  );
  expect(findLoneVec3fUniforms('struct Multi { v: vec3f, pad: f32 }\n@group(0) @binding(0) var<uniform> u: Multi;')).toEqual([]);
  expect(findLoneVec3fUniforms('struct Solo { v: vec3f }\n@group(0) @binding(0) var<storage, read> s: Solo;')).toEqual([]);
});

it('statically checks generated WGSL (including clouds) against two known Safari WebGPU regressions: atomicCompareExchangeWeak and lone vec3f uniform structs', async () => {
  const { root } = recordingRoot();
  const codes: string[] = [];
  const createShaderModule = root.device.createShaderModule.bind(root.device);
  root.device.createShaderModule = (descriptor) => {
    codes.push(descriptor.code);
    return createShaderModule(descriptor);
  };
  const createCommandEncoder = root.device.createCommandEncoder.bind(root.device);
  root.device.createCommandEncoder = (descriptor) => {
    const encoder = createCommandEncoder(descriptor);
    encoder.copyBufferToTexture ??= () => {};
    return encoder;
  };
  const surface = offscreenSurface(root, { width: 64, height: 36, format: 'bgra8unorm' });
  // Phones allocate no multi-bounce volume, so they build standard GI's shaders instead
  const scene = await createScene(root, surface, { clouds: true, gi: PHONE ? 'standard' : 'multi' });
  await settled(scene.rows);
  if (!PHONE) {
    await scene.rows.gi.settled;
    expect(scene.rows.gi.ready).toBe(true);
    expect(pipelines.bindingsOf(scene.giPipeline!).over).toEqual([]);
  }
  const loop = frames.create(root, (frame) => scene.frame(frame));
  let frame = 0;
  const run = (count: number) => {
    for (let n = 0; n < count; n++) loop.run(frame++ / 60);
  };
  run(30);
  // Each brush's ghost, built over a floor of stone under the eye, as the recording root reads nothing back
  const { player, blocks, brushes } = scene;
  const [x, , z] = player.position.map(Math.floor) as [number, number, number];
  blocks.adopt(new Uint8Array(VOLUME * VOLUME * STOREYS).fill(Kind.stone, 0, VOLUME * VOLUME * 20), x - VOLUME / 2, 0, z - VOLUME / 2);
  player.update = () => {};
  player.position.splice(0, 3, x + 0.5, 40, z + 0.5);
  player.face(0, -Math.PI / 2 + 0.01);
  brushes.toggle();
  for (const name of BRUSH_NAMES) {
    brushes.choose(name);
    run(3);
  }

  // Offline static WGSL checks for two known Safari WebGPU regressions (not a Safari runtime test)
  expect(codes.length).toBeGreaterThan(100);
  expect(codes.filter((code) => code.includes('atomicCompareExchangeWeak'))).toEqual([]);
  expect(codes.flatMap(findLoneVec3fUniforms)).toEqual([]);
  loop.destroy();
  scene.destroy();
  surface.destroy();
  root.destroy();
});
