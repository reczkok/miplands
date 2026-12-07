import { gpuRoot } from '@typegpu/kit/testing/dawn';
import { writeFileSync } from 'node:fs';
import tgpu, { d, std } from 'typegpu';
import { it } from 'vitest';
import { SEA } from '../../src/world/cells.ts';
import { columnAt, heightOf, OPEN, openCellOf, UNBLASTED } from '../../src/world/land.ts';
import { outputPath, savePng } from '../shoot.ts';

/** The generator's still water about the spawn at a coarse spacing: a map and the lowland lakes' sizes. */
const STEP = Number(process.env.STEP ?? 8);
const HALF = Number(process.env.HALF ?? 12288);
const CX = 3850;
const CZ = -2735;

it('maps the lakes', async () => {
  const root = await gpuRoot();
  const N = (2 * HALF) / STEP;
  const ROWS = 256;
  const corner = root.createUniform(d.vec2i);
  const out = root.createMutable(d.arrayOf(d.vec2u, N * ROWS));
  const lay = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N || id.y >= ROWS) return;
      const made = columnAt(corner.$ + d.vec2i(d.i32(id.x), d.i32(id.y)) * STEP, STEP, d.vec4f(2, 0, 0, 0));
      out.$[id.y * N + id.x] = d.vec2u(d.u32(heightOf(made.column)), made.still);
    }),
  });
  const height = new Uint16Array(N * N);
  const still = new Uint16Array(N * N);
  for (let row = 0; row < N; row += ROWS) {
    corner.write(d.vec2i(CX - HALF, CZ - HALF + row * STEP));
    lay.dispatchWorkgroups(N / 8, ROWS / 8);
    const got = await out.read();
    for (let i = 0; i < N * ROWS && row * N + i < N * N; i++) {
      height[row * N + i] = got[i]!.x;
      still[row * N + i] = got[i]!.y;
    }
  }
  // Each tile's open water by the game's own rule, at the tile grid
  const T = (2 * HALF) / 16;
  const tileCorner = root.createUniform(d.vec2i);
  const opens = root.createMutable(d.arrayOf(d.u32, T * 16));
  const classify = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= T * 16) return;
      const tile = tileCorner.$ + d.vec2i(d.i32(id.x % T), d.i32(std.intdiv(id.x, T)));
      let open = d.u32(1);
      for (let n = 0; n < OPEN.samples; n++) {
        const made = columnAt(openCellOf(tile, n), OPEN.spacing, UNBLASTED);
        if (made.still !== SEA || heightOf(made.column) >= SEA) open = 0;
      }
      opens.$[id.x] = open;
    }),
  });
  const openTile = new Uint8Array(T * T);
  for (let row = 0; row < T; row += 16) {
    tileCorner.write(d.vec2i(Math.floor((CX - HALF) / 16), Math.floor((CZ - HALF) / 16) + row));
    classify.dispatchWorkgroups((T * 16) / 64);
    const got = await opens.read();
    for (let i = 0; i < T * 16; i++) openTile[row * T + i] = got[i]!;
  }
  const tileOf = (i: number) => {
    const x = i % N,
      z = (i - x) / N;
    const [wx, wz] = [CX - HALF + x * STEP, CZ - HALF + z * STEP];
    return (Math.floor(wz / 16) - Math.floor((CZ - HALF) / 16)) * T + (Math.floor(wx / 16) - Math.floor((CX - HALF) / 16));
  };
  // Lowland water's components, 4-connected
  const label = new Int32Array(N * N).fill(-1);
  const sizes: number[] = [];
  const stack: number[] = [];
  for (let i = 0; i < N * N; i++) {
    if (still[i] !== SEA || label[i]! >= 0) continue;
    const id = sizes.length;
    let count = 0;
    stack.push(i);
    label[i] = id;
    while (stack.length) {
      const at = stack.pop()!;
      count++;
      const x = at % N;
      const z = (at - x) / N;
      for (const [nx, nz] of [
        [x + 1, z],
        [x - 1, z],
        [x, z + 1],
        [x, z - 1],
      ] as const) {
        if (nx < 0 || nz < 0 || nx >= N || nz >= N) continue;
        const n = nz * N + nx;
        if (still[n] === SEA && label[n]! < 0) {
          label[n] = id;
          stack.push(n);
        }
      }
    }
    sizes.push(count);
  }
  const endless = new Uint8Array(sizes.length);
  for (let i = 0; i < N * N; i++) if (label[i]! >= 0 && openTile[tileOf(i)]) endless[label[i]!] = 1;
  const order = sizes.map((s, id) => [s, id] as const).sort((a, b) => b[0] - a[0]);
  const lines: string[] = [`step ${STEP}, half ${HALF}, centre ${CX},${CZ}`];
  const centroid = (id: number) => {
    let [sx, sz, c, x0, x1, z0, z1] = [0, 0, 0, 1e9, -1e9, 1e9, -1e9];
    for (let i = 0; i < N * N; i++)
      if (label[i] === id) {
        const x = i % N,
          z = (i - x) / N;
        sx += x;
        sz += z;
        c++;
        x0 = Math.min(x0, x);
        x1 = Math.max(x1, x);
        z0 = Math.min(z0, z);
        z1 = Math.max(z1, z);
      }
    const w = (v: number, o: number) => o - HALF + v * STEP;
    return `centre ${w(sx / c, CX).toFixed(0)},${w(sz / c, CZ).toFixed(0)} box x ${w(x0, CX)}..${w(x1, CX)} z ${w(z0, CZ)}..${w(z1, CZ)}`;
  };
  for (const [s, id] of order.slice(0, 40))
    lines.push(`lake ${id}: ${s * STEP * STEP} columns (${((s * STEP * STEP) / 256).toFixed(0)} tiles) ${centroid(id)}`);
  for (const [s, id] of order) {
    if (s * STEP * STEP < 2000) break;
    const c = centroid(id);
    const [x, z] = c.split(' ')[1]!.split(',').map(Number) as [number, number];
    if (Math.hypot(x - CX, z - CZ) < 2500) lines.push(`near: lake ${id} ${s * STEP * STEP} columns ${c}`);
  }
  {
    const list = sizes.map((s, id) => [s * STEP * STEP, id] as const);
    const fin = list.filter(([, id]) => !endless[id]).sort((a, b) => b[0] - a[0]);
    const end = list.filter(([, id]) => endless[id]).sort((a, b) => a[0] - b[0]);
    const sum = (l: (readonly [number, number])[]) => l.reduce((a, [s]) => a + s, 0);
    lines.push(
      `game rule: endless ${end.length} lakes ${(sum(end) / 1e6).toFixed(1)}M columns, smallest ${end
        .slice(0, 4)
        .map(([s]) => s)
        .join(',')}; finite ${fin.length} lakes ${(sum(fin) / 1e6).toFixed(1)}M columns, largest ${fin
        .slice(0, 6)
        .map(([s]) => s)
        .join(',')}`,
    );
  }
  const spawnLabel = label[(HALF / STEP) * N + HALF / STEP];
  lines.push(`spawn label ${spawnLabel}`);
  // Size histogram
  const buckets = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e9];
  for (const b of buckets) lines.push(`< ${b} columns: ${sizes.filter((s) => s * STEP * STEP < b).length}`);
  // Which lakes some tile of would count as open water: every sample on a ring about it lowland water
  const wetAt = (x: number, z: number) => x >= 0 && z >= 0 && x < N && z < N && still[z * N + x] === SEA;
  const openOf: Record<number, Uint8Array> = {};
  for (const R of [128, 192, 256, 384, 512]) {
    const K = 12;
    const ring = Array.from(
      { length: K },
      (_, k) =>
        [Math.round((R * Math.cos((k * 2 * Math.PI) / K)) / STEP), Math.round((R * Math.sin((k * 2 * Math.PI) / K)) / STEP)] as const,
    );
    const open = new Uint8Array(sizes.length);
    for (let i = 0; i < N * N; i++) {
      if (still[i] !== SEA || open[label[i]!]) continue;
      const x = i % N,
        z = (i - x) / N;
      if ((x * STEP) % 16 !== 0 || (z * STEP) % 16 !== 0) continue;
      if (ring.every(([dx, dz]) => wetAt(x + dx, z + dz))) open[label[i]!] = 1;
    }
    openOf[R] = open;
    const finite = sizes
      .map((s, id) => [s * STEP * STEP, id] as const)
      .filter(([, id]) => !open[id])
      .sort((a, b) => b[0] - a[0]);
    const endless = sizes
      .map((s, id) => [s * STEP * STEP, id] as const)
      .filter(([, id]) => open[id])
      .sort((a, b) => a[0] - b[0]);
    const area = (list: (readonly [number, number])[]) => list.reduce((a, [s]) => a + s, 0);
    lines.push(
      `R ${R}: endless ${endless.length} lakes, ${(area(endless) / 1e6).toFixed(1)}M columns, smallest ${endless
        .slice(0, 3)
        .map(([s]) => s)
        .join(',')}; finite ${finite.length}, ${(area(finite) / 1e6).toFixed(1)}M columns, largest ${finite
        .slice(0, 5)
        .map(([s]) => s)
        .join(',')}; spawn lake 337 ${open[337] ? 'endless' : 'finite'}`,
    );
  }
  writeFileSync(outputPath('lakes/sizes.txt'), lines.join('\n'));
  const pixels = new Uint8Array(N * N * 4);
  for (let i = 0; i < N * N; i++) {
    const h = height[i]!;
    const up = Math.min(Math.max(h - SEA, 0), 400) / 400;
    let rgb = [70 + 120 * up, 110 + 90 * up, 60 + 100 * up];
    if (still[i] === SEA) rgb = endless[label[i]!] ? (openTile[tileOf(i)] ? [5, 20, 90] : [20, 50, 150]) : [90, 190, 255];
    else if (still[i]! > 0) rgb = [240, 120, 200];
    pixels.set([...rgb, 255], i * 4);
  }
  savePng('lakes/map', N, N, pixels);
  root.destroy();
}, 600_000);
