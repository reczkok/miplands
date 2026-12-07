import { cameras, meshPool, passes, shading, type Inject } from '@typegpu/kit';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Boxes } from '../boxes.ts';

export const Placed = d.struct({ middle: d.vec3f, size: d.vec3f });
/** Cull once per box and reuse its placement for every vertex */
const Shown = d.struct({ middle: d.vec3f, floor: d.f32, size: d.vec3f, tag: d.u32 });

/**
 * The heap of the box whose face a pixel shades: the height of its floor and of the box's top, in
 * cells, set before `shade` runs, for its light to read.
 */
export const heap = tgpu.privateVar(d.vec2f);
/** The tag of the box whose face a pixel shades, from `tagOf`, set before `shade` runs */
export const tag = tgpu.privateVar(d.u32);

// Integer fields reach the pixel flat-interpolated
const Corner = d.struct({ position: d.vec4f, world: d.vec3f, normal: d.vec3f, heap: d.vec2f, tag: d.u32 });
const Lit = d.struct({ color: d.vec4f });
const LANES = 64;
const LANE_SHIFT = Math.log2(LANES);

export interface Options {
  readonly label: string;
  readonly most: number;
  readonly place: (i: number) => d.Infer<typeof Placed>;
  /** Heap floor in cells, defaulting to the box bottom */
  readonly floorOf?: (i: number, where: d.Infer<typeof Placed>) => number;
  /** An integer the box's pixels read back as `tag`, defaulting to its list entry */
  readonly tagOf?: (i: number) => number;
  /** Must reject entries beyond this frame's count */
  readonly visible: (i: number) => boolean;
  /**
   * How many entries the list held at its last gather, at most `most`, and the entry the cull's
   * `lane`th lane looks at, of those: the cull looks at those alone, as many workgroups as `size`
   * counts after each gather. Without it the cull looks at all `most`.
   */
  readonly held?: { readonly count: () => number; readonly entry: (lane: number) => number };
  /** Shared by the cull and draw pipelines */
  readonly inject?: Inject;
  readonly shade: (point: shading.Point) => d.v3f;
}

const bottomOf = (_i: number, where: d.Infer<typeof Placed>) => {
  'use gpu';
  return where.middle.y - where.size.y * 0.5;
};

const entryOf = (i: number) => {
  'use gpu';
  return d.u32(i);
};

/**
 * Boxes of the pool's unit box, one for each entry of a list a kernel writes on the GPU, opaque and
 * shaded by `shade` alone. Each description the drawing is added to keeps a list of the entries its
 * camera sees, which `clear` empties and `cull` fills, and draws it indirectly, so no row on the CPU
 * stands for an entry.
 */
export function create(
  root: TgpuRoot,
  { pool, box }: Boxes,
  { label, most, place, floorOf = bottomOf, tagOf = entryOf, visible, held, inject, shade }: Options,
) {
  const views = new Set<{ readonly into: passes.Into; readonly args: GPUBuffer; cull(pass: TgpuComputePass): void; destroy(): void }>();
  const { count, entry } = held ?? {
    count: () => {
      'use gpu';
      return d.u32(most);
    },
    entry: (lane: number) => {
      'use gpu';
      return lane;
    },
  };
  const groups = held && root.createBuffer(d.vec3u, [0, 1, 1]).$usage('storage', 'indirect').$name(`${label} cull groups`);
  const groupsOut = groups?.as('mutable');
  const sizing =
    groupsOut &&
    root.createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        groupsOut.$ = d.vec3u((count() + LANES - 1) >>> LANE_SHIFT, 1, 1);
      }),
    });

  const drawing: passes.Compound<d.Infer<typeof Lit>, d.Infer<typeof Corner>> = {
    build(into) {
      const shown = root.createBuffer(d.arrayOf(Shown, most)).$usage('storage').$name(`${label} shown`);
      const args = root
        .createBuffer(d.arrayOf(d.atomic(d.u32), 5), [box.indexCount, 0, box.firstIndex, box.baseVertex, 0])
        .$usage('storage', 'indirect')
        .$name(`${label} draw`);
      const shownOut = shown.as('mutable');
      const shownIn = shown.as('readonly');
      const counted = args.as('mutable');
      const fill = inject ? root.pipe(inject) : root;
      const listing = fill.pipe(into.inject()).createComputePipeline({
        compute: tgpu.computeFn({ workgroupSize: [LANES], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
          'use gpu';
          if (id.x >= count()) return;
          const i = entry(id.x);
          if (!visible(i)) return;
          const where = place(i);
          if (!cameras.sees(cameras.current.$, where.middle, std.length(where.size) * 0.5)) return;
          shownOut.$[std.atomicAdd(counted.$[1], 1)] = Shown({
            middle: where.middle,
            floor: floorOf(i, where),
            size: where.size,
            tag: tagOf(i),
          });
        }),
      });
      const pipeline = into.pipeline(
        {
          label,
          Vertex: Corner,
          at: (vertexIndex: number, instanceIndex: number) => {
            'use gpu';
            const where = Shown(shownIn.$[instanceIndex]);
            const local = meshPool.vertexAt(vertexIndex);
            const world = where.middle + local.position * where.size;
            const top = where.middle.y + where.size.y * 0.5;
            return Corner({
              position: cameras.toClip(world),
              world,
              normal: d.vec3f(local.normal),
              heap: d.vec2f(where.floor, top),
              tag: where.tag,
            });
          },
          pixelOf: (corner: d.Infer<typeof Corner>) => {
            'use gpu';
            const view = cameras.towards(cameras.current.$, corner.world);
            const point = shading.Point({
              position: corner.world,
              normal: std.normalize(corner.normal),
              view,
              uv: d.vec2f(),
              uv1: d.vec2f(),
            });
            heap.$ = d.vec2f(corner.heap);
            tag.$ = corner.tag;
            return Lit({ color: d.vec4f(shade(point), 1) });
          },
          color: passes.shaded,
          primitive: { cullMode: 'back' },
        },
        fill.pipe(into.inject()).pipe(pool.inject()),
      );
      const indexed = pipeline.withIndexBuffer(pool.indices);
      const view = {
        into,
        args: root.unwrap(args),
        cull(pass: TgpuComputePass) {
          if (groups) listing.with(pass).dispatchWorkgroupsIndirect(groups);
          else listing.with(pass).dispatchWorkgroups(Math.ceil(most / LANES));
        },
        destroy() {
          if (!views.delete(view)) return;
          shown.destroy();
          args.destroy();
        },
      };
      views.add(view);
      return {
        draw(pass) {
          pass.setPipeline(indexed);
          pass.drawIndexedIndirect(args, 0);
        },
        initAsync: () => Promise.all([pipeline.initAsync(), listing.initAsync()]).then(() => undefined),
        destroy: () => view.destroy(),
      };
    },
  };

  return {
    drawing,
    /** Clear every instance count, including lists hidden this frame */
    clear(encoder: TgpuCommandEncoder) {
      // The draw's instance count, the second of its five words
      const raw = root.unwrap(encoder);
      for (const view of views) raw.clearBuffer(view.args, 4, 4);
    },
    /** Size the indirect cull after the gather */
    size(pass: TgpuComputePass) {
      sizing?.with(pass).dispatchWorkgroups(1);
    },
    /** Cull after clearing and sizing the lists */
    cull(pass: TgpuComputePass) {
      for (const view of views) if (view.into.enabled) view.cull(pass);
    },
    initAsync: async () => {
      await sizing?.initAsync();
    },
    destroy() {
      for (const view of Array.from(views)) view.destroy();
      groups?.destroy();
    },
  };
}
