import { bindings, cameras, particles, passes, pipelines, sorter } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

/**
 * The depth of what smoke is drawn over. Smoke draws in a pass of its own with no depth target,
 * reading this instead: a puff fades out as what lies behind it nears and is gone behind it, so no
 * card cuts a line where it meets the land or the sea.
 */
export const behind = bindings.layout({ depth: { texture: d.textureDepth2d() } });

/**
 * How far in front of what lies behind it a puff `size` wide fades out: 0.4 of its size, but no
 * more than 4 cells, so a big puff fades where it meets the land rather than thinning in front of
 * everything near it.
 */
export const reachOf = (size: number) => {
  'use gpu';
  return std.clamp(size * 0.4, 1e-3, 4);
};

/** How much of a puff `distance` along the view shows at the pixel `at`, fading out over `reach` before what lies behind it. */
export const softAt = (at: d.v2f, distance: number, reach: number) => {
  'use gpu';
  const held = std.textureLoad(behind.$.depth, d.vec2i(at), 0);
  return std.saturate((cameras.distanceOf(cameras.current.$, held) - distance) / reach);
};

/** How many of the scene's pixels along each side a pixel of reduced smoke, as a big charge's plume draws, covers. */
export const REDUCE = 4;
const SPREAD = Array.from({ length: REDUCE }, (_, n) => n);
/**
 * Smoke drawn at `REDUCE` times less resolution, and the depth it was drawn over: of the scene's
 * pixels each of its pixels covers, the nearest, which smoke's `behind` reads in its place.
 */
export const reduced = bindings.layout({
  puffs: { texture: d.texture2d(d.f32) },
  nearest: { texture: d.textureDepth2d() },
});
/** How far a reduced pixel's depth may lie from a pixel's own, as a share of its distance, for the pixel to take its smoke. */
const MATCH = 0.03;
/** The distance a depth stands for, held finite where nothing was drawn. */
const distanceAt = (depth: number) => {
  'use gpu';
  return std.min(cameras.distanceOf(cameras.current.$, depth), 1e7);
};
const Nearest = d.struct({ depth: d.f32 });
const Seen = d.struct({ color: d.vec4f });

/**
 * Writes the nearest of the scene's depths under each pixel of a reduced depth target, read
 * through `behind`: the greatest, as the scene's depth is reversed. Its taps stay on the scene's
 * pixels drawn for the region this pass draws, which a world drawn at a share of the screen leaves
 * short of the depth texture's edge.
 */
export const reduction = passes.drawing({
  ...passes.fullScreen,
  label: 'smoke depth',
  pixelOf: (corner: d.Infer<typeof passes.fullScreen.Vertex>) => {
    'use gpu';
    const last = std.min(d.vec2i(std.textureDimensions(behind.$.depth)), d.vec2i(passes.viewport.$.size * REDUCE)) - 1;
    const from = d.vec2i(corner.position.xy) * REDUCE;
    let nearest = d.f32(0);
    for (const y of tgpu.unroll(SPREAD)) {
      for (const x of tgpu.unroll(SPREAD)) nearest = std.max(nearest, std.textureLoad(behind.$.depth, std.min(from + d.vec2i(x, y), last), 0));
    }
    return Nearest({ depth: nearest });
  },
  depthOf: (pixel: d.Infer<typeof Nearest>) => {
    'use gpu';
    return pixel.depth;
  },
  draw: (pass) => pass.draw(3),
});

/**
 * Lays the reduced smoke over the picture: each pixel takes the four reduced pixels round it, weighed by how near they lie and how closely their depth matches its own, so
 * smoke stays off what stands in front of it; where none matches, the closest in depth. Its taps
 * stay on the reduced pixels drawn for the region this pass draws, which a world drawn at a share
 * of the screen leaves short of the reduced textures' edge.
 */
export const composite = passes.drawing({
  ...passes.fullScreen,
  label: 'reduced smoke',
  pixelOf: (corner: d.Infer<typeof passes.fullScreen.Vertex>) => {
    'use gpu';
    const own = distanceAt(std.textureLoad(behind.$.depth, d.vec2i(corner.position.xy), 0));
    const last = std.min(d.vec2i(std.textureDimensions(reduced.$.puffs)), d.vec2i(std.ceil(passes.viewport.$.size / REDUCE))) - 1;
    const at = corner.position.xy / REDUCE - 0.5;
    const base = d.vec2i(std.floor(at));
    const f = at - std.floor(at);
    let sum = d.vec4f();
    let weight = d.f32(0);
    let best = d.vec4f();
    let closest = d.f32(3.4e38);
    for (const y of tgpu.unroll([0, 1])) {
      for (const x of tgpu.unroll([0, 1])) {
        const tap = std.clamp(base + d.vec2i(x, y), d.vec2i(), last);
        const gap = std.abs(distanceAt(std.textureLoad(reduced.$.nearest, tap, 0)) - own);
        const value = std.textureLoad(reduced.$.puffs, tap, 0);
        const near = std.mix(1 - f, f, d.vec2f(x, y));
        const w = near.x * near.y * std.exp(-gap / (MATCH * own));
        sum += value * w;
        weight += w;
        if (gap < closest) {
          closest = gap;
          best = d.vec4f(value);
        }
      }
    }
    return Seen({ color: std.select(best, sum / weight, weight > 1e-4) });
  },
  color: passes.shaded,
  blend: pipelines.blend.over,
  draw: (pass) => pass.draw(3),
});

/** The farthest puff the sort orders, in cells, keyed in 2^16 steps. */
const FARTHEST = 4096;
const CORNERS = tgpu.const(d.arrayOf(d.vec2f, 4), [d.vec2f(-1, -1), d.vec2f(1, -1), d.vec2f(-1, 1), d.vec2f(1, 1)]);
/** Off the screen, where a slot with no puff puts its corners. */
const NOWHERE = d.vec4f(0, 0, 2, 1);
/** A puff's corner: `color` is the whole puff's, worked out once at its corners rather than at every pixel. */
const Corner = d.struct({ position: d.vec4f, local: d.vec2f, distance: d.f32, reach: d.f32, color: d.vec4f });

/**
 * Draws the puffs of a particle system far to near, soft against what lies behind them. The kit's
 * particles draw in the order their slots fill, so the dust of bursts that overlap would pop in
 * front of one another as the eye moves; `record` sorts every slot by its distance each frame.
 * `tint` colours a whole puff premultiplied, as at its middle, once at each corner: every pixel
 * only fades it towards the puff's edge, as `particles.softDisc` does.
 */
export function sorted(root: TgpuRoot, view: cameras.CustomCamera, system: particles.Particles, tint: (particle: particles.Particle) => d.v4f) {
  const capacity = system.capacity;
  const keys = root.createBuffer(d.arrayOf(d.f32, capacity)).$usage('storage');
  const order = root.createBuffer(d.arrayOf(d.u32, capacity)).$usage('storage');
  const keyed = keys.as('mutable');
  const ordering = order.as('mutable');
  const ordered = order.as('readonly');
  const sort = sorter.create(root, keys, { values: order, direction: 'descending', range: [0, FARTHEST], keyBits: 16 });
  /** The slot's puff where the drawing places it this frame. */
  const puffAt = (slot: number) => {
    'use gpu';
    const puff = particles.Particle(system.particle(slot));
    puff.position = system.drawnAt(slot);
    return puff;
  };
  const key = root
    .pipe(view.inject())
    .pipe(system.inject())
    .createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
        'use gpu';
        if (id.x >= capacity) return;
        ordering.$[id.x] = id.x;
        // An empty slot keys nearest, so it sorts last
        keyed.$[id.x] = std.select(d.f32(0), std.distance(system.drawnAt(id.x), cameras.current.$.position), system.alive(id.x));
      }),
    });

  return {
    drawing: passes.drawing({
      label: 'sorted puffs',
      Vertex: Corner,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        const slot = ordered.$[instanceIndex];
        const corner = CORNERS.$[vertexIndex];
        if (!system.alive(slot)) {
          return Corner({ position: NOWHERE, local: corner, distance: 0, reach: 1, color: d.vec4f() });
        }
        const puff = puffAt(slot);
        const world = particles.facing(puff, corner);
        const camera = cameras.current.$;
        return Corner({
          position: camera.viewProjection * d.vec4f(world, 1),
          local: corner,
          distance: std.dot(world - camera.position, cameras.forwardOf(camera)),
          reach: reachOf(puff.size),
          color: tint(puff),
        });
      },
      pixelOf: (corner: d.Infer<typeof Corner>) => {
        'use gpu';
        // Past its round edge a puff shows nothing, so the corners of its card read no depth
        const across = std.dot(corner.local, corner.local);
        if (across >= 1) {
          std.discard();
        }
        const soft = softAt(corner.position.xy, corner.distance, corner.reach);
        if (soft <= 0) {
          std.discard();
        }
        const edge = 1 - std.sqrt(across);
        return Seen({ color: corner.color * (edge * edge * soft) });
      },
      color: passes.shaded,
      flat: ['reach', 'color'],
      blend: pipelines.blend.over,
      primitive: { topology: 'triangle-strip' },
      inject: () => system.inject(),
      draw: (pass) => pass.draw(4, capacity),
    }),

    /** Orders the puffs far to near for this frame's drawing, after the system's steps. */
    record(pass: TgpuComputePass) {
      key.with(pass).dispatchWorkgroups(Math.ceil(capacity / 64));
      sort.sort(pass);
    },

    initAsync: () => Promise.all([key.initAsync(), sort.initAsync()]),

    destroy() {
      keys.destroy();
      order.destroy();
      sort.destroy();
    },
  };
}
