import { cameras, meshPool, passes, shading, type Inject } from '@typegpu/kit';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Boxes } from '../boxes.ts';

/** Where one box of a list stands: its middle and its size along each axis. */
export const Placed = d.struct({ middle: d.vec3f, size: d.vec3f });
/** A box the cull lists, kept so the drawing reads where it stands rather than placing it at every corner, with its heap's floor. */
const Shown = d.struct({ middle: d.vec3f, floor: d.f32, size: d.vec3f });

/**
 * The heap of the box whose face a pixel shades: the height of its floor and of the box's top, in
 * cells, set before `shade` runs, for its light to read.
 */
export const heap = tgpu.privateVar(d.vec2f);

// The heap is the same at every corner of a box, so it reaches each pixel as it left them
const Corner = d.struct({ position: d.vec4f, world: d.vec3f, normal: d.vec3f, heap: d.vec2f });
const Lit = d.struct({ color: d.vec4f });
const LANES = 64;
const LANE_SHIFT = Math.log2(LANES);

export interface Options {
  /** Names the buffers and pipelines. */
  readonly label: string;
  /** How many entries the list holds at most. */
  readonly most: number;
  /** Where entry `i` stands. */
  readonly place: (i: number) => d.Infer<typeof Placed>;
  /** The height in cells of the floor of the heap entry `i`, standing `where`, is part of, which `heap` gives `shade`. Default its box's bottom. */
  readonly floorOf?: (i: number, where: d.Infer<typeof Placed>) => number;
  /** Whether entry `i` shows: false past the entries the list holds this frame. */
  readonly visible: (i: number) => boolean;
  /**
   * How many entries the list held at its last gather, at most `most`, and the entry the cull's
   * `lane`th lane looks at, of those: the cull looks at those alone, as many workgroups as `size`
   * counts after each gather. Without it the cull looks at all `most`.
   */
  readonly held?: { readonly count: () => number; readonly entry: (lane: number) => number };
  /** Optional extra bindings injected into both the cull compute pipeline and the box render pipeline. */
  readonly inject?: Inject;
  /** The light a point of a box's face sends to the eye, with its box's `heap`. */
  readonly shade: (point: shading.Point) => d.v3f;
}

/** A box's bottom, as the floor of its heap. */
const bottomOf = (_i: number, where: d.Infer<typeof Placed>) => {
  'use gpu';
  return where.middle.y - where.size.y * 0.5;
};

/**
 * Boxes of the pool's unit box, one for each entry of a list a kernel writes on the GPU, opaque and
 * shaded by `shade` alone. Each description the drawing is added to keeps a list of the entries its
 * camera sees, which `clear` empties and `cull` fills, and draws it indirectly, so no row on the CPU
 * stands for an entry.
 */
export function create(root: TgpuRoot, { pool, box }: Boxes, { label, most, place, floorOf = bottomOf, visible, held, inject, shade }: Options) {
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
  /** The cull's workgroups for a list that says what it holds, none until its first gather is sized. */
  const groups = held && root.createBuffer(d.vec3u, d.vec3u(0, 1, 1)).$usage('storage', 'indirect').$name(`${label} cull groups`);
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
          shownOut.$[std.atomicAdd(counted.$[1], 1)] = Shown({ middle: where.middle, floor: floorOf(i, where), size: where.size });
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
            return Corner({ position: cameras.toClip(world), world, normal: d.vec3f(local.normal), heap: d.vec2f(where.floor, top) });
          },
          pixelOf: (corner: d.Infer<typeof Corner>) => {
            'use gpu';
            const view = cameras.towards(cameras.current.$, corner.world);
            const point = shading.Point({ position: corner.world, normal: std.normalize(corner.normal), view, uv: d.vec2f(), uv1: d.vec2f() });
            heap.$ = d.vec2f(corner.heap);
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
    /**
     * Empties every description's list, shown or not, so none draws what an earlier frame listed:
     * outside a pass, before `cull`'s.
     */
    clear(encoder: TgpuCommandEncoder) {
      // The draw's instance count, the second of its five words
      const raw = root.unwrap(encoder);
      for (const view of views) raw.clearBuffer(view.args, 4, 4);
    },
    /** Counts the cull's workgroups from the entries `held` says, in a compute pass after a gather wrote the list and before `cull`. */
    size(pass: TgpuComputePass) {
      sizing?.with(pass).dispatchWorkgroups(1);
    },
    /** Lists the entries each shown description's camera sees, in a compute pass after the list is written and `clear`. */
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
export type Listed = ReturnType<typeof create>;
