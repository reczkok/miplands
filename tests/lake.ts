import { gpuRoot } from '@typegpu/kit/testing/dawn';
import tgpu, { d } from 'typegpu';
import { tileKey } from '../src/world/bricks.ts';
import { SEA } from '../src/world/cells.ts';
import { columnAt, heightOf } from '../src/world/land.ts';

/** The generator's height and still over a square of `SPAN` columns about the lake, at spacing 1, read on its own device. */
async function generated(corner: [number, number], SPAN: number) {
  const root = await gpuRoot();
  const ROWS = 64;
  const at = root.createUniform(d.vec2i);
  const out = root.createMutable(d.arrayOf(d.vec2u, SPAN * ROWS));
  const lay = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const made = columnAt(at.$ + d.vec2i(d.i32(id.x), d.i32(id.y)), 1, d.vec4f(2, 0, 0, 0));
      out.$[id.y * SPAN + id.x] = d.vec2u(d.u32(heightOf(made.column)), made.still);
    }),
  });
  const height = new Int16Array(SPAN * SPAN);
  const still = new Uint16Array(SPAN * SPAN);
  for (let row = 0; row < SPAN; row += ROWS) {
    at.write(d.vec2i(corner[0], corner[1] + row));
    lay.dispatchWorkgroups(SPAN / 8, ROWS / 8);
    const got = await out.read();
    for (let i = 0; i < SPAN * ROWS; i++) {
      height[row * SPAN + i] = got[i]!.x;
      still[row * SPAN + i] = got[i]!.y;
    }
  }
  root.destroy();
  return { height, still };
}

/**
 * The lowland water joined to the lake column nearest `at`, over a square of `SPAN` columns about
 * it at spacing 1: the square's corner, its generated heights and stills, the lake's columns, how
 * many there are and whether they reach the square's edge, the column it grew from, its tiles, and
 * the tiles fully in the square that hold one of its columns, each with its columns' heights, x
 * fastest, as a lake's reservoir takes them, and those tiles' bounds, from x and z to past x and z.
 */
export async function lakeNear(at: readonly [number, number], SPAN: number) {
  const corner: [number, number] = [at[0] - SPAN / 2, at[1] - SPAN / 2];
  const { height, still } = await generated(corner, SPAN);
  // The lake: the lowland water joined to LAKE
  const lake = new Uint8Array(SPAN * SPAN);
  // The lake column nearest LAKE
  let seed = -1;
  for (let r = 0; r < SPAN / 2 && seed < 0; r++) {
    for (let dz = -r; dz <= r && seed < 0; dz++) {
      for (let dx = -r; dx <= r; dx++) {
        if (Math.max(Math.abs(dx), Math.abs(dz)) !== r) continue;
        const i = (SPAN / 2 + dz) * SPAN + SPAN / 2 + dx;
        if (still[i] === SEA) {
          seed = i;
          break;
        }
      }
    }
  }
  if (seed < 0) throw new Error(`no lake water near ${at}`);
  const stack = [seed];
  lake[stack[0]!] = 1;
  let area = 0;
  let edge = false;
  while (stack.length) {
    const at = stack.pop()!;
    area++;
    const x = at % SPAN;
    const z = (at - x) / SPAN;
    for (const [nx, nz] of [
      [x + 1, z],
      [x - 1, z],
      [x, z + 1],
      [x, z - 1],
    ] as const) {
      if (nx < 0 || nz < 0 || nx >= SPAN || nz >= SPAN) {
        edge = true;
        continue;
      }
      const n = nz * SPAN + nx;
      if (still[n] === SEA && !lake[n]) {
        lake[n] = 1;
        stack.push(n);
      }
    }
  }
  const tiles = new Set<number>();
  for (let i = 0; i < SPAN * SPAN; i++)
    if (lake[i]) tiles.add(Math.floor((corner[1] + Math.floor(i / SPAN)) / 16) * 100000 + Math.floor((corner[0] + (i % SPAN)) / 16));
  // The reservoir's tiles: each holding a column of the lake, with its columns' heights
  const members = new Map<number, Int16Array>();
  const [tx0, tz0] = [Math.ceil(corner[0] / 16), Math.ceil(corner[1] / 16)];
  const [tx1, tz1] = [Math.floor((corner[0] + SPAN) / 16), Math.floor((corner[1] + SPAN) / 16)];
  for (let bz = tz0; bz < tz1; bz++) {
    for (let bx = tx0; bx < tx1; bx++) {
      const heights = new Int16Array(256);
      let held = false;
      for (let n = 0; n < 256; n++) {
        const i = (bz * 16 + (n >> 4) - corner[1]) * SPAN + bx * 16 + (n & 15) - corner[0];
        heights[n] = height[i]!;
        held ||= lake[i] === 1;
      }
      if (held) members.set(tileKey(bx, bz), heights);
    }
  }
  return { corner, height, still, lake, area, edge, seed, tiles: tiles.size, members, square: [tx0, tz0, tx1, tz1] as const };
}
