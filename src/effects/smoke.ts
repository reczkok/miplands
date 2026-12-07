import { bindings, cameras, particles, passes, pipelines, sorter } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

/** Scene depth for smoke, which has no depth target and fades out near geometry so no card cuts a hard line */
export const behind = bindings.layout({ depth: { texture: d.textureDepth2d() } });

/** Capped at 4 cells so a big puff fades where it meets the land instead of thinning in front of everything */
export const reachOf = (size: number) => {
  'use gpu';
  return std.clamp(size * 0.4, 1e-3, 4);
};

const softAt = (at: d.v2f, distance: number, reach: number) => {
  'use gpu';
  const held = std.textureLoad(behind.$.depth, d.vec2i(at), 0);
  return std.saturate((cameras.distanceOf(cameras.current.$, held) - distance) / reach);
};

/** Downscale factor per side for reduced smoke, used by big charge plumes */
export const REDUCE = 4;

/** `nearest` holds the nearest scene depth under each reduced pixel and stands in for `behind` */
export const reduced = bindings.layout({
  puffs: { texture: d.texture2d(d.f32) },
  nearest: { texture: d.textureDepth2d() },
});
/** Depth match tolerance as a fraction of the pixel's own distance */
const MATCH = 0.03;
/** Clamped so empty sky stays finite */
const distanceAt = (depth: number) => {
  'use gpu';
  return std.min(cameras.distanceOf(cameras.current.$, depth), 1e7);
};
const Seen = d.struct({ color: d.vec4f });

/**
 * Depth-aware upsample: weighs the four nearest reduced pixels by bilinear distance and depth match so
 * smoke stays off foreground edges, falling back to the closest depth when none match. Taps clamp to
 * the drawn viewport, which falls short of the texture edge when the world renders at a fraction of the screen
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

/** Sort range in cells, keyed in 2^16 steps */
const FARTHEST = 4096;
const CORNERS = tgpu.const(d.arrayOf(d.vec2f, 4), [d.vec2f(-1), d.vec2f(1, -1), d.vec2f(-1, 1), d.vec2f(1)]);
const NOWHERE = d.vec4f(0, 0, 2, 1);
/** `color` is computed once per corner for the whole puff, not per pixel */
const Corner = d.struct({ position: d.vec4f, local: d.vec2f, distance: d.f32, reach: d.f32, color: d.vec4f });

/**
 * Draws a particle system's puffs far to near with soft depth fades. Kit particles draw in slot order,
 * which makes overlapping bursts pop as the eye moves, so `record` sorts every slot by distance each
 * frame. `tint` returns the puff's premultiplied centre colour; pixels only fade it towards the edge
 */
export function sorted(
  root: TgpuRoot,
  view: cameras.CustomCamera,
  system: particles.Particles,
  tint: (particle: particles.Particle) => d.v4f,
) {
  const capacity = system.capacity;
  const keys = root.createBuffer(d.arrayOf(d.f32, capacity)).$usage('storage');
  const order = root.createBuffer(d.arrayOf(d.u32, capacity)).$usage('storage');
  const keyed = keys.as('mutable');
  const ordering = order.as('mutable');
  const ordered = order.as('readonly');
  const sort = sorter.create(root, keys, { values: order, direction: 'descending', range: [0, FARTHEST], keyBits: 16 });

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
        keyed.$[id.x] = std.select(0, std.distance(system.drawnAt(id.x), cameras.current.$.position), system.alive(id.x));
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
        // Discard outside the disc so the card's corners skip the depth read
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

    /** Record after the system's steps */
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
