import { d, std, tgpu } from 'typegpu';
import { expect, it } from 'vitest';
import { Edge, edgeOf } from '../src/edges.ts';
import { WET } from '../src/fluid.ts';
import { SPAWN } from '../src/scene.ts';
import { cornersBench } from './bench.ts';
import { stage } from './shoot.ts';

const SIDES = tgpu.const(d.arrayOf(d.vec2f, 2), [d.vec2f(1, 0), d.vec2f(0, 1)]);

/**
 * Over the corners bench's rough stone steps, where water runs down ground of three heights
 * about a corner, two neighbouring columns of one body, the side between them submerged, draw
 * their quads to one height along the edge they share, so no wedge opens between them.
 */
it('meets the quads of water over uneven steps at one height on their shared edges', async () => {
  const shot = await stage(320, 180, { upscale: 1, smooth: false, seeded: true });
  try {
    const { loam, root } = shot;
    const { player, blocks, fluid } = loam;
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
        if (here.x < 0 || here.y <= WET || here.z > 0) return;
        for (let s = 0; s < 2; s++) {
          const side = SIDES.$[s];
          const there = fluid.columnAt(column + d.vec2i(side));
          if (there.x < 0 || there.y <= WET || there.z > 0) continue;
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
