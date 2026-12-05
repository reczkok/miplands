import { liveLists } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass } from 'typegpu';
import { SIDES } from '../../world/bricks.ts';
import { VOLUME } from '../../world/cells.ts';
import { foamChurn, maskOf, QUAD, WET } from './schema.ts';
import type { Shown } from './shown.ts';
import type { State } from './state.ts';

/** The columns at the window's edge over which its water's drift fades to the far water's none. */
const EDGE_RUNS = 8;
/** The window's columns, a quad each where it holds water, and the threads a workgroup lays. */
const QUADS = VOLUME * VOLUME;
const LANES = 64;

/** A corner of a column's quad as its vertices draw it: its normal's x and z, how its water runs, its height, depth and churn. */
const QuadCorner = d.struct({ normal: d.vec2f, drift: d.vec2f, top: d.f32, deep: d.f32, churn: d.f32 });
/** A wet column's quad: its corners, x fastest from its own, and whether it splits along the diagonal from its own corner to its far corner. */
const Quad = d.struct({ corners: d.arrayOf(QuadCorner, 4), across: d.u32 });
/** A corner of a quad where its vertex draws it, in world cells, with what the water does there. */
const Drawn = d.struct({ world: d.vec3f, normal: d.vec3f, drift: d.vec2f, deep: d.f32, churn: d.f32 });

/** What the water joins about a corner, as `aroundCorner` reads it. */
type Around = { top: number; deep: number; churn: number; drift: d.v2f; wet: number };
/** The corner math the quads lay once a frame for every vertex to read. */
export type Corners = {
  aroundCorner: (corner: d.v2i, own: d.v2f) => Around;
  splitsAcross: (column: d.v2i, own: d.v2f) => boolean;
};

/**
 * The window's water's quads, laid once a frame after the foam: each wet column's four corners as
 * `aroundCorner` meets them, from the twelve corners about the quad, and its split, then listed so
 * the drawings draw the wet columns alone, each vertex reading its corner.
 */
export function create(state: State, shown: Shown, foamAbout: (corner: d.v2i) => number, { aroundCorner, splitsAcross }: Corners) {
  const { root, cornerOf } = state;
  const { columnAt } = shown;
  const quads = root.createBuffer(d.arrayOf(Quad, QUADS)).$usage('storage');
  const laying = quads.as('mutable');
  const laid = quads.as('readonly');
  const live = liveLists.create(root, { capacity: QUADS, draws: [{ vertexCount: 6 }], workgroupSize: LANES, label: 'water quads' });

  const lay = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [LANES], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      // Every thread lists, the workgroup together: a dry column under group 1, which draws nothing
      let group = d.u32(1);
      if (id.x < QUADS) {
        const column = d.vec2i(d.i32(id.x % VOLUME), d.i32(std.intdiv(id.x, VOLUME))) + cornerOf();
        const there = columnAt(column);
        if (there.y > WET) {
          group = 0;
          const own = d.vec2f(there.x, there.x + there.y);
          const quad = Quad();
          quad.across = d.u32(splitsAcross(column, own));
          // The quad's own corners, then each one's height across the corners beside it, two of
          // them the quad's own and two past it, so the quad meets each of the twelve once
          let tops = d.vec4f();
          let wets = d.vec4f();
          for (let k = 0; k < 4; k++) {
            const corner = column + d.vec2i(k & 1, k >> 1);
            const here = aroundCorner(corner, own);
            tops[k] = here.top;
            wets[k] = here.wet;
            // The far water past the window's edge runs nowhere: the drift, with its white water and
            // carried ripples, fades out over the outermost columns so the two meet without a line
            const local = corner - cornerOf();
            const edge = std.min(std.min(local.x, local.y), std.min(VOLUME - local.x, VOLUME - local.y));
            quad.corners[k].drift = here.drift * std.saturate(d.f32(edge) / EDGE_RUNS);
            quad.corners[k].top = here.top;
            quad.corners[k].deep = here.deep;
            quad.corners[k].churn = std.max(here.churn, foamChurn(foamAbout(corner)));
          }
          for (let k = 0; k < 4; k++) {
            const at = d.vec2i(k & 1, k >> 1);
            let heights = d.vec4f();
            for (let side = 0; side < 4; side++) {
              const next = at + SIDES.$[side];
              let top = d.f32(0);
              let wet = d.f32(0);
              if (next.x >= 0 && next.x <= 1 && next.y >= 0 && next.y <= 1) {
                top = tops[next.x + next.y * 2];
                wet = wets[next.x + next.y * 2];
              } else {
                const past = aroundCorner(column + next, own);
                top = past.top;
                wet = past.wet;
              }
              heights += maskOf(side) * std.mix(tops[k], top, std.min(wet, 1));
            }
            quad.corners[k].normal = d.vec2f(heights.y - heights.x, heights.w - heights.z);
          }
          laying.$[id.x] = Quad(quad);
        }
      }
      live.list(group, id.x);
    }),
  });

  return {
    /** The corner a vertex of a listed quad draws, by `QUAD`, along the diagonal its quad splits on. */
    cornerAt: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const slot = live.slot(0, instanceIndex);
      let corner = vertexIndex % 6;
      if (laid.$[slot].across !== 0) corner += 6;
      const offset = QUAD.$[corner];
      const at = QuadCorner(laid.$[slot].corners[offset.x + offset.y * 2]);
      const xz = d.vec2i(d.i32(slot % VOLUME), d.i32(std.intdiv(slot, VOLUME))) + cornerOf() + offset;
      return Drawn({
        world: d.vec3f(d.f32(xz.x), at.top, d.f32(xz.y)),
        normal: d.vec3f(at.normal.x, 2, at.normal.y),
        drift: d.vec2f(at.drift),
        deep: at.deep,
        churn: at.churn,
      });
    },
    /** Draws the listed quads, six vertices each, with the pipeline set on the pass. */
    draw: (pass: Parameters<typeof live.draw>[0]) => live.draw(pass, 0),
    /** Lays the wet columns' quads and lists them, after the foam their churn reads, into a compute pass. */
    record(pass: TgpuComputePass) {
      lay.with(pass).dispatchWorkgroups(QUADS / LANES);
      live.finish(pass);
    },
    initAsync: () => Promise.all([lay.initAsync(), live.initAsync()]).then(() => undefined),
    destroy() {
      quads.destroy();
      live.destroy();
    },
  };
}
export type Quads = ReturnType<typeof create>;
