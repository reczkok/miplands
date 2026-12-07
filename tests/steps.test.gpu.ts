import { d, std, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import { Edge, edgeOf } from '../src/water/edges.ts';
import { flightOf, groundFallsIn, reachesIn } from '../src/water/falls.ts';
import { WET } from '../src/water/fluid.ts';
import { SPAWN } from '../src/app/scene.ts';
import { cascadeBench, cornersBench, diagonalBench } from './bench.ts';
import { stage } from './shoot.ts';

const SIDES = tgpu.const(d.arrayOf(d.vec2f, 2), [d.vec2f(1, 0), d.vec2f(0, 1)]);
const WAYS = tgpu.const(d.arrayOf(d.vec2i, 4), [d.vec2i(1, 0), d.vec2i(-1, 0), d.vec2i(0, 1), d.vec2i(0, -1)]);

/**
 * Over the corners bench's rough stone steps, where water runs down ground of three heights
 * about a corner, two neighbouring columns of one body, the side between them submerged, draw
 * their quads to one height along the edge they share, so no wedge opens between them.
 */
it('meets the quads of water over uneven steps at one height on their shared edges', async () => {
  const shot = await stage(320, 180, { upscale: 1, smooth: false, seeded: true });
  try {
    const { scene, root } = shot;
    const { player, blocks, fluid } = scene;
    const [sx, , sz] = SPAWN.position;
    player.toggleFlying();
    player.position.splice(0, 3, sx, 120, sz);
    for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
    const [x, z] = [Math.floor(sx) - 22, Math.floor(sz) - 40];
    cornersBench(blocks, fluid, x, z);
    for (let n = 0; n < 40; n++) await shot.run(30);
    const box = d.vec2i(46, 36);
    const origin = root.createUniform(d.vec2i, d.vec2i(x, z));
    // Edges compared, edges whose two sides differ, and the widest gap in thousandths of a cell
    const counts = root.createMutable(d.arrayOf(d.atomic(d.u32), 3));
    const compare = root.createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
        'use gpu';
        if (id.x >= d.u32(box.x) || id.y >= d.u32(box.y)) return;
        const column = origin.$ + d.vec2i(id.xy);
        const here = fluid.columnAt(column);
        if (here.x < 0 || here.y <= WET) return;
        for (let s = 0; s < 2; s++) {
          const side = SIDES.$[s];
          const there = fluid.columnAt(column + d.vec2i(side));
          if (there.x < 0 || there.y <= WET) continue;
          if (edgeOf(d.vec2f(here.x, here.x + here.y), d.vec2f(there.x, there.x + there.y)).kind !== Edge.submerged) continue;
          std.atomicAdd(counts.$[0], 1);
          let gap = d.f32(0);
          for (let t = 0; t < 2; t++) {
            // A point on the shared edge, a quarter or three quarters along it, just inside each quad
            const along = d.vec2f(side.y, side.x) * (0.25 + 0.5 * d.f32(t));
            const edge = d.vec2f(column) + side + along;
            gap = std.max(gap, std.abs(fluid.surfaceAt(edge - side * 0.001) - fluid.surfaceAt(edge + side * 0.001)));
          }
          if (gap > 0.02) std.atomicAdd(counts.$[1], 1);
          std.atomicMax(counts.$[2], d.u32(std.min(gap, 1000) * 1000));
        }
      }),
    });
    compare.dispatchWorkgroups(Math.ceil(box.x / 8), Math.ceil(box.y / 8));
    const [edges, apart, widest] = await counts.read();
    expect(edges).toBeGreaterThan(300);
    expect({ apart, widest: widest! / 1000 }).toEqual({ apart: 0, widest: expect.any(Number) });
  } finally {
    shot.destroy();
  }
}, 300_000);

/**
 * Down a diagonal stair of one-cell steps, each step's water stands deeper where the step above
 * lands on it than at its lips, which turn a corner at every cell. Where a fall leaves a column
 * over a side standing wholly open, the quad over it meets the side's corners no higher than the
 * highest lip there, so the surface comes down to the sheet and no gap opens over it.
 */
it('meets the falls down a diagonal stair at their lips', async () => {
  const shot = await stage(320, 180, { upscale: 1, smooth: false, seeded: true });
  try {
    const { scene, root } = shot;
    const { player, blocks, fluid } = scene;
    const [sx, , sz] = SPAWN.position;
    player.toggleFlying();
    player.position.splice(0, 3, sx, 120, sz);
    for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
    const [x, z] = [Math.floor(sx) - 22, Math.floor(sz) - 40];
    diagonalBench(blocks, fluid, x, z);
    for (let n = 0; n < 40; n++) await shot.run(30);
    const box = d.vec2i(26, 26);
    const origin = root.createUniform(d.vec2i, d.vec2i(x - 8, z - 8));
    // Lip corners compared, those the surface stands over its lip at, and the most it does in thousandths of a cell
    const counts = root.createMutable(d.arrayOf(d.atomic(d.u32), 3));
    const compare = root.createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
        'use gpu';
        if (id.x >= d.u32(box.x) || id.y >= d.u32(box.y)) return;
        const column = origin.$ + d.vec2i(id.xy);
        const here = fluid.columnAt(column);
        if (here.x < 0 || here.y <= WET) return;
        for (let w = 0; w < 4; w++) {
          const way = WAYS.$[w];
          const there = fluid.columnAt(column + way);
          if (there.x < 0 || here.x + here.y <= there.x + there.y) continue;
          // A side handing over to a submerged one rises part way with the water below, by design
          const side = edgeOf(d.vec2f(here.x, here.x + here.y), d.vec2f(there.x, there.x + there.y));
          if (side.kind !== Edge.open || side.joined > 0) continue;
          for (let t = 0; t < 2; t++) {
            // Each corner of the side it falls over, and the highest lip about it
            const corner = column + std.max(way, d.vec2i()) + d.vec2i(std.abs(way.y), std.abs(way.x)) * t;
            let lip = d.f32(-1e9);
            for (let n = 0; n < 4; n++) {
              const high = fluid.columnAt(corner - d.vec2i(n & 1, n >> 1));
              if (high.x < 0 || high.y <= WET) continue;
              for (let k = 1; k < 3; k++) {
                const m = n ^ k;
                const low = fluid.columnAt(corner - d.vec2i(m & 1, m >> 1));
                if (low.x < 0 || low.x + low.y >= high.x + high.y) continue;
                if (edgeOf(d.vec2f(high.x, high.x + high.y), d.vec2f(low.x, low.x + low.y)).kind === Edge.open)
                  lip = std.max(lip, high.x + high.y);
              }
            }
            const inside = d.vec2f(corner) + (d.vec2f(column) + 0.5 - d.vec2f(corner)) * 0.002;
            const over = std.max(fluid.surfaceAt(inside) - lip, 0);
            std.atomicAdd(counts.$[0], 1);
            if (over > 0.03) std.atomicAdd(counts.$[1], 1);
            std.atomicMax(counts.$[2], d.u32(std.min(over, 1000) * 1000));
          }
        }
      }),
    });
    compare.dispatchWorkgroups(Math.ceil(box.x / 8), Math.ceil(box.y / 8));
    const [corners, over, most] = await counts.read();
    expect(corners).toBeGreaterThan(100);
    expect({ over, most: most! / 1000 }).toEqual({ over: 0, most: expect.any(Number) });
  } finally {
    shot.destroy();
  }
}, 300_000);

/**
 * Down a stair of one-cell steps under a lake pouring over it in full and drained at its foot,
 * each fall flies out only as far as the water it falls into: where it lands stands no lower than
 * the tread a cell past its lip, so the water stays on the stair rather than leaping a lower step's
 * lip.
 */
it('lands each fall of a full-strength cascade on the next tread', async () => {
  const shot = await stage(320, 180, { upscale: 1, smooth: false, seeded: true });
  try {
    const { scene, root } = shot;
    const { player, blocks, fluid } = scene;
    const [sx, , sz] = SPAWN.position;
    player.toggleFlying();
    player.position.splice(0, 3, sx, 120, sz);
    for (let n = 0; n < 300 && !(blocks.ready && blocks.ground(Math.floor(sx), Math.floor(sz)) > 0); n++) await shot.run(1);
    const [x, z] = [Math.floor(sx) - 22, Math.floor(sz) - 40];
    const { floor, step } = cascadeBench(blocks, fluid, x, z);
    // Its pool drawn down over the stair's foot, as an opening there would, so the lowest treads run
    // thin under the deep water pouring off those above
    fluid.pour(step[0] + 4, step[1] + 4, { water: -200, reach: 5, top: floor + 1, seconds: 1e6 });
    for (let n = 0; n < 50; n++) await shot.run(30);
    // Every fall found over an open edge is listed or counted lost
    const { open, listed, lost } = scene.stats().capacity.falls;
    expect(open).toBeGreaterThan(0);
    expect(listed + lost).toBe(open);
    const box = d.vec2i(14, 28);
    const origin = root.createUniform(d.vec2i, d.vec2i(x - 2, z - 25));
    const groundFall = groundFallsIn(fluid);
    const reachOf = reachesIn(fluid);
    // Falls, those landing lower than the tread past their lip, and the most lower in thousandths of a cell
    const counts = root.createMutable(d.arrayOf(d.atomic(d.u32), 3));
    const compare = root.createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
        'use gpu';
        if (id.x >= d.u32(box.x) || id.y >= d.u32(box.y)) return;
        const column = origin.$ + d.vec2i(id.xy);
        const place = fluid.placeAt(column);
        if (place.z !== -1) return;
        for (let side = 0; side < 4; side++) {
          const fall = groundFall(place, side);
          if (fall.z <= 0) continue;
          const way = WAYS.$[side];
          const cascade = groundFall(fluid.placeBeside(place, side), side).z > 0;
          const flies = flightOf(fall.z, fall.x, fall.y, cascade, reachOf(column, side, fall.y));
          const lands = fluid.columnAt(column + way * d.i32(std.max(std.ceil(flies.x * flies.y), 1)));
          const tread = fluid.columnAt(column + way);
          const under = std.max(tread.x + tread.y - (lands.x + lands.y), 0);
          std.atomicAdd(counts.$[0], 1);
          if (under > 0.3) std.atomicAdd(counts.$[1], 1);
          std.atomicMax(counts.$[2], d.u32(std.min(under, 1000) * 1000));
        }
      }),
    });
    compare.dispatchWorkgroups(Math.ceil(box.x / 8), Math.ceil(box.y / 8));
    const [falls, under, most] = await counts.read();
    expect(falls).toBeGreaterThanOrEqual(8);
    expect({ under, most: most! / 1000 }).toEqual({ under: 0, most: expect.any(Number) });
  } finally {
    shot.destroy();
  }
}, 300_000);
