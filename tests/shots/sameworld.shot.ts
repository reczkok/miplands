import { frames } from '@typegpu/kit';
import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { createHash } from 'node:crypto';
import { mkdirSync, writeFileSync } from 'node:fs';
import { d, std, tgpu, type TgpuBuffer, type TgpuRoot } from 'typegpu';
import { it } from 'vitest';
import * as blastsOf from '../../src/effects/blasts.ts';
import * as blocksOf from '../../src/world/blocks.ts';
import * as editorOf from '../../src/terrain/editor.ts';
import { columnAt, downhillOf, trunkOf, turnOf } from '../../src/world/land.ts';
import * as terrainOf from '../../src/terrain/terrain.ts';

/**
 * Dumps what the generator gives, word for word, to `OUT`: every level's columns over tiles near
 * and far off, with and without a blast, and a terrain's maps, looks, stills, beds and volume as
 * it fills, scrolls, takes a crater and burns. Two dumps of the same world compare equal with
 * `cmp`; run it on base and candidate.
 */
const OUT = process.env.OUT ?? 'shots/sameworld';

/** Corners of the tiles, in cells: by spawn, a few kilometres out and far off. */
const ORIGINS = [
  [0, 0],
  [4096, -2048],
  [-30_000, 17_000],
  [120_000, -250_000],
  [-700_000, 400_000],
  [1_500_000, 1_100_000],
] as const;
const TILE = 64;
const LEVELS = terrainOf.LEVELS;
/** Words a cell writes: its column, look, still water, which way is downhill, its trunk and turn. */
const WORDS = 6;

async function wordsOf(root: TgpuRoot, buffer: TgpuBuffer<never>) {
  const gpu = root.unwrap(buffer);
  const staged = root.device.createBuffer({ size: gpu.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = root.device.createCommandEncoder();
  encoder.copyBufferToBuffer(gpu, 0, staged, 0, gpu.size);
  root.device.queue.submit([encoder.finish()]);
  await staged.mapAsync(GPUMapMode.READ);
  const words = new Uint32Array(staged.getMappedRange().slice(0));
  staged.destroy();
  return words;
}

function save(name: string, words: Uint32Array) {
  writeFileSync(`${OUT}/${name}.bin`, words);
  return `${name} ${createHash('sha256').update(words).digest('hex').slice(0, 16)} ${words.length}`;
}

it('dumps the columns of every level near and far off', async () => {
  mkdirSync(OUT, { recursive: true });
  const root = await gpuRoot();
  const regions = ORIGINS.length * LEVELS * 2;
  const cells = regions * TILE * TILE;
  const out = root.createBuffer(d.arrayOf(d.u32, cells * WORDS)).$usage('storage');
  const origins = root.createUniform(
    d.arrayOf(d.vec4i, ORIGINS.length),
    ORIGINS.map(([x, z]) => d.vec4i(x, z, 0, 0)),
  );
  const written = out.as('mutable');
  const pipeline = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { thread: d.builtin.globalInvocationId } })(({ thread }) => {
      'use gpu';
      if (thread.x >= cells) return;
      const region = std.intdiv(thread.x, TILE * TILE);
      const at = thread.x % (TILE * TILE);
      const level = std.intdiv(region, 2) % LEVELS;
      const blasted = region % 2 === 1;
      const spacing = d.i32(1) << level;
      const corner = origins.$[std.intdiv(region, LEVELS * 2)].xy;
      const cell = corner + d.vec2i(d.i32(at % TILE), d.i32(std.intdiv(at, TILE))) * spacing;
      const centre = d.vec2f(cell) + d.f32(spacing) * 0.5;
      // A blast whose burst stands at the tile's middle, reaching a third of the tile
      let blast = d.vec4f(2, 0, 0, 0);
      if (blasted) {
        const off = centre - (d.vec2f(corner) + d.f32(spacing * TILE) * 0.5);
        const reach = d.f32(spacing * TILE) / 3;
        blast = d.vec4f(std.length(off) / reach, std.normalize(off + 1e-3), d.f32(level) * 0.13 + 0.37);
      }
      const made = columnAt(cell, spacing, blast);
      const trunk = trunkOf(cell);
      const word = thread.x * WORDS;
      written.$[word] = made.column;
      written.$[word + 1] = made.look;
      written.$[word + 2] = made.still;
      written.$[word + 3] = downhillOf(cell);
      written.$[word + 4] = d.u32(trunk.x) ^ (d.u32(trunk.y) << 16);
      written.$[word + 5] = turnOf(trunk);
    }),
  });
  const encoder = root['~unstable'].createCommandEncoder();
  pipeline.with(encoder).dispatchWorkgroups(Math.ceil(cells / 64));
  encoder.submit();
  const words = await wordsOf(root, out as TgpuBuffer<never>);
  const lines = [save('columns', words)];
  writeFileSync(`${OUT}/columns.txt`, `${lines.join('\n')}\n`);
  root.destroy();
}, 300_000);

it('dumps a terrain as it fills, scrolls, takes a crater and burns', async () => {
  mkdirSync(OUT, { recursive: true });
  const root = await gpuRoot();
  let terrain!: terrainOf.Terrain;
  const blocks = blocksOf.create((x, z) => terrain.landAt(x, z));
  terrain = terrainOf.create(root, (editing) => editorOf.create(root, blocks, editing, {}));
  await terrain.initAsync();
  await terrain.later();
  const eye = [4096 + 8, 220, -2048 + 8];
  const loop = frames.create(root, (frame) => {
    blocks.work();
    terrain.record(frame, eye[0]!, eye[1]!, eye[2]!);
  });
  let time = 0;
  const run = async (count: number) => {
    for (let n = 0; n < count; n++) {
      loop.run((time += 1 / 60));
      await root.device.queue.onSubmittedWorkDone();
    }
  };
  const settle = async () => {
    for (let n = 0; n < 200 && (!blocks.ready || blocks.working); n++) await run(1);
    await run(8);
  };
  const lines: string[] = [];
  const dump = async (name: string) => {
    for (const [part, buffer] of Object.entries({
      maps: terrain.maps,
      looks: terrain.looks,
      stills: terrain.stills,
      beds: terrain.beds,
      volume: terrain.volume,
    })) {
      lines.push(save(`${name}-${part}`, await wordsOf(root, buffer as unknown as TgpuBuffer<never>)));
    }
  };
  await settle();
  await dump('filled');
  // Scrolls a few tiles at a time, then a jump that fills whole levels again
  for (let n = 0; n < 6; n++) {
    eye[0]! += 24;
    eye[2]! -= 16;
    await run(2);
  }
  await settle();
  await dump('scrolled');
  const site = [eye[0]! + 0.5, 207, eye[2]! + 0.5];
  blocks.stamp(blastsOf.crater(site, 48, 1, blastsOf.HEAVY));
  blocks.stamp(blastsOf.crater([site[0]! + 30, 210, site[2]! - 20], 9, 2));
  await settle();
  await dump('cratered');
  terrain.burn([{ x: eye[0]! + 20.5, z: eye[2]! + 0.5, reach: 430, seed: 0.37 }]);
  await settle();
  await dump('burnt');
  eye[0] = -30_000;
  eye[2] = 17_000;
  await settle();
  await dump('far');
  writeFileSync(`${OUT}/terrain.txt`, `${lines.join('\n')}\n`);
  loop.destroy();
  terrain.destroy();
  root.destroy();
}, 600_000);
