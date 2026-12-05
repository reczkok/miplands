import { cameras, meshPool, passes, shading } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Boxes } from '../boxes.ts';

/** Where one box of a list stands: its middle and its size along each axis. */
export const Placed = d.struct({ middle: d.vec3f, size: d.vec3f });

const Corner = d.struct({ position: d.vec4f, world: d.vec3f, normal: d.vec3f });
const Lit = d.struct({ color: d.vec4f });
const LANES = 64;

export interface Options {
  /** Names the buffers and pipelines. */
  readonly label: string;
  /** How many entries the list holds at most. */
  readonly most: number;
  /** Where entry `i` stands. */
  readonly place: (i: number) => d.Infer<typeof Placed>;
  /** Whether entry `i` shows: false past the entries the list holds this frame. */
  readonly visible: (i: number) => boolean;
  /** The light a point of a box's face sends to the eye. */
  readonly shade: (point: shading.Point) => d.v3f;
}

/**
 * Boxes of the pool's unit box, one for each entry of a list a kernel writes on the GPU, opaque and
 * shaded by `shade` alone. Each description the drawing is added to keeps a list of the entries its
 * camera sees, which `cull` fills, and draws it indirectly, so no row on the CPU stands for an entry.
 */
export function create(root: TgpuRoot, { pool, box }: Boxes, { label, most, place, visible, shade }: Options) {
  const views = new Set<{ readonly into: passes.Into; cull(pass: TgpuComputePass): void; destroy(): void }>();

  const drawing: passes.Compound<d.Infer<typeof Lit>, d.Infer<typeof Corner>> = {
    build(into) {
      const shown = root.createBuffer(d.arrayOf(d.u32, most)).$usage('storage').$name(`${label} shown`);
      const args = root
        .createBuffer(d.arrayOf(d.atomic(d.u32), 5), [box.indexCount, 0, box.firstIndex, box.baseVertex, 0])
        .$usage('storage', 'indirect')
        .$name(`${label} draw`);
      const shownOut = shown.as('mutable');
      const shownIn = shown.as('readonly');
      const counted = args.as('mutable');
      const seeing = root.pipe(into.inject());
      const reset = seeing.createComputePipeline({
        compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
          'use gpu';
          std.atomicStore(counted.$[1], 0);
        }),
      });
      const listing = seeing.createComputePipeline({
        compute: tgpu.computeFn({ workgroupSize: [LANES], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
          'use gpu';
          if (id.x >= most) return;
          if (!visible(id.x)) return;
          const where = place(id.x);
          if (!cameras.sees(cameras.current.$, where.middle, std.length(where.size) * 0.5)) return;
          shownOut.$[std.atomicAdd(counted.$[1], 1)] = id.x;
        }),
      });
      const pipeline = into.pipeline(
        {
          label,
          Vertex: Corner,
          at: (vertexIndex: number, instanceIndex: number) => {
            'use gpu';
            const where = place(shownIn.$[instanceIndex]);
            const local = meshPool.vertexAt(vertexIndex);
            const world = where.middle + local.position * where.size;
            return Corner({ position: cameras.toClip(world), world, normal: d.vec3f(local.normal) });
          },
          pixelOf: (corner: d.Infer<typeof Corner>) => {
            'use gpu';
            const view = cameras.towards(cameras.current.$, corner.world);
            const point = shading.Point({ position: corner.world, normal: std.normalize(corner.normal), view, uv: d.vec2f(), uv1: d.vec2f() });
            return Lit({ color: d.vec4f(shade(point), 1) });
          },
          color: passes.shaded,
          primitive: { cullMode: 'back' },
        },
        root.pipe(into.inject()).pipe(pool.inject()),
      );
      const indexed = pipeline.withIndexBuffer(pool.indices);
      const view = {
        into,
        cull(pass: TgpuComputePass) {
          reset.with(pass).dispatchWorkgroups(1);
          listing.with(pass).dispatchWorkgroups(Math.ceil(most / LANES));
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
        initAsync: () => Promise.all([pipeline.initAsync(), reset.initAsync(), listing.initAsync()]).then(() => undefined),
        destroy: () => view.destroy(),
      };
    },
  };

  return {
    drawing,
    /** Lists the entries each description's camera sees, in a compute pass after the list is written. */
    cull(pass: TgpuComputePass) {
      for (const view of views) if (view.into.enabled) view.cull(pass);
    },
    destroy() {
      for (const view of [...views]) view.destroy();
    },
  };
}
export type Listed = ReturnType<typeof create>;
