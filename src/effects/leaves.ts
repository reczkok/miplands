import { cameras, clock, environment, particles, shading, type Frame } from '@typegpu/kit';
import { type perlin2d, randf } from '@typegpu/noise';
import { type Configurable, d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Kind } from '../world/cells.ts';
import { type Faces, WOODS_NEAR } from '../render/faces.ts';
import { GROVE, treeColorOf } from '../world/land.ts';
import type { Terrain } from '../terrain/terrain.ts';
import * as foliage from '../render/foliage.ts';
import * as recipesOf from '../world/recipes.ts';

/** Leaves per second per crown within `SHEDDING` cells, in still air and added at peak gust */
const SHED = 2.5;
const GUSTING = 10;
const SHEDDING = 40;
/** Seconds */
const FALLING = 14;
const LYING = 5;
const FADING = 1.5;
const SIZE = 0.34;
/** Cells per second */
const SINKS = 1.1;
const ROCKS = 0.9;
/** Shed leaves mix their crown colour towards this */
const DRY = d.vec3f(0.62, 0.52, 0.16);
const LANES = 64;

/** A nonzero `crown` marks a square flake from a broken cell, coloured from that cell's kind at birth */
const Leaf = particles.schema('Leaf', { rest: d.f32, crown: d.f32 });
const Rest = { falling: 0, ground: 1, water: 2 } as const;

/** Returns the rest height for a column and 1 in `y` where the leaf floats on water */
type RestHook = (column: d.v2i) => d.v2f;

/** Blade axes tumble while falling and lie flat once at rest */
const Blade = d.struct({ u: d.vec3f, v: d.vec3f });
const bladeOf = (leaf: d.Infer<typeof Leaf>) => {
  'use gpu';
  const turn = leaf.seed * 6.2832;
  let u = d.vec3f(std.cos(turn), 0, std.sin(turn));
  let v = d.vec3f(-u.z, 0, u.x);
  if (leaf.rest === Rest.falling) {
    const axis = std.normalize(d.vec3f(std.cos(leaf.seed * 41), 0.6, std.sin(leaf.seed * 41)));
    const angle = leaf.age * (2.2 + leaf.seed * 2.5);
    const c = std.cos(angle);
    const s = std.sin(angle);
    u = u * c + std.cross(axis, u) * s + axis * (std.dot(axis, u) * (1 - c));
    v = v * c + std.cross(axis, v) * s + axis * (std.dot(axis, v) * (1 - c));
  }
  return Blade({ u, v });
};

/** Blades are half as wide as long; flakes are square */
const place = (leaf: d.Infer<typeof Leaf>, corner: d.v2f) => {
  'use gpu';
  const blade = bladeOf(leaf);
  const wide = std.select(0.5, 1, leaf.crown > 0);
  return leaf.position + (blade.u * corner.x + blade.v * (corner.y * wide)) * (leaf.size * 0.5);
};

/** Palms keep their fronds */
export function create(
  root: TgpuRoot,
  eye: cameras.CustomCamera,
  faces: Faces,
  terrain: Terrain,
  time: TgpuUniform<d.F32>,
  restAt: RestHook,
  gradients: ReturnType<typeof perlin2d.staticCache>,
) {
  const { recipes, shelterAt } = terrain;
  // Particle pipelines inject from the camera, so the noise gradients ride along for crown colours to match the land
  const view = { ...eye, inject: () => (cfg: Configurable) => cfg.pipe(eye.inject()).pipe(gradients.inject()) };

  /** Pointed blade lit like crown leaves, by sun and sheltered sky */
  const shade = (leaf: d.Infer<typeof Leaf>, local: d.v2f) => {
    'use gpu';
    const inside = leaf.crown > 0 || std.abs(local.y) < 1 - local.x * local.x;
    const fade = std.saturate((leaf.life - leaf.age) / FADING);
    const light =
      shading.incoming(leaf.position) * 0.65 + environment.irradiance(d.vec3f(0, 1, 0)) * (1.3 * shelterAt(leaf.position, d.f32(1)));
    const shown = std.select(0, fade, inside);
    return d.vec4f(leaf.color.xyz * light * shown, shown);
  };
  const sim = clock.fixedStep({ step: 1 / 60 });
  /** Frame dt and frame count; the count seeds shedding because randf separates whole-number seeds */
  const shedding = root.createUniform(d.vec2f);
  const sheddingNow: [number, number] = [0, 0];

  // Falling leaves rock, sink and ride gusts; landed leaves lie still or drift on water
  const update = (leaf: d.Infer<typeof Leaf>, dt: number, _slot: number) => {
    'use gpu';
    const next = Leaf(leaf);
    const gust = foliage.gustAt(leaf.position.xz, time.$);
    const wind = d.vec3f(foliage.WIND.x, 0, foliage.WIND.y);
    if (leaf.rest === Rest.water) {
      next.velocity = wind * (gust * 0.25);
      return next;
    }
    if (leaf.rest === Rest.ground) return next;
    const rock = std.sin(leaf.age * (2.4 + leaf.seed) + leaf.seed * 40);
    const side = d.vec3f(std.cos(leaf.seed * 53), 0, std.sin(leaf.seed * 53));
    const aim = wind * (gust * gust * 6) + side * (rock * ROCKS) - d.vec3f(0, SINKS * (0.6 + 0.6 * std.abs(rock)), 0);
    next.velocity = std.mix(leaf.velocity, aim, std.saturate(dt * 3));
    const rest = restAt(d.vec2i(std.floor(leaf.position.xz)));
    if (leaf.position.y <= rest.x + 0.03) {
      next.position = d.vec3f(leaf.position.x, rest.x + 0.03, leaf.position.z);
      next.velocity = d.vec3f();
      next.rest = std.select(d.f32(Rest.ground), Rest.water, rest.y > 0.5);
      next.age = std.max(leaf.age, leaf.life - LYING - FADING);
    }
    return next;
  };

  const falling = particles.create(root, view, {
    label: 'leaves',
    particle: Leaf,
    capacity: 4096,
    step: sim.step,
    blend: 'over',
    update,
    born: (leaf) => {
      'use gpu';
      const next = Leaf(leaf);
      if (leaf.crown > 0)
        next.color = d.vec4f(
          treeColorOf(d.u32(leaf.crown), std.floor(leaf.position.xz / GROVE)) * (0.85 + std.fract(leaf.seed * 13.7) * 0.3),
          1,
        );
      return next;
    },
    place,
    shade,
    settings: { gravity: [0, 0, 0], drag: 0 },
  });

  // Each near crown may shed one leaf per frame from under a random leaf cluster
  const shed = root.pipe(view.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [LANES], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const t = id.x;
      if (t >= faces.woods.read.$.near) return;
      const wood = faces.woods.read.$.nearTrees[t];
      const word = d.u32(wood.w);
      const template = recipes.table.$.templates[recipesOf.treeTemplateOf(word)];
      const foot = d.vec3f(wood.xyz);
      const middle = foot + d.vec3f(0.5, d.f32(template.crown.x + template.crown.y) * 0.5, 0.5);
      if (std.distance(middle, cameras.current.$.position) > SHEDDING) return;
      // gustAt reseeds randf, so sample it before seeding
      const gust = foliage.gustAt(foot.xz, time.$);
      randf.seed3(d.vec3f(foot.xz, shedding.$.y));
      if (randf.sample() >= (SHED + GUSTING * gust * gust * gust) * shedding.$.x) return;
      const c = template.clusters.x + std.min(d.u32(randf.sample() * d.f32(template.clusters.y)), template.clusters.y - 1);
      const cluster = recipes.table.$.clusters[c];
      if (cluster.kind !== Kind.leaf) return;
      const spot = cluster.centre + cluster.half * d.vec3f(randf.sample() * 1.6 - 0.8, -0.75, randf.sample() * 1.6 - 0.8);
      const seed = randf.sample();
      const dry = randf.sample();
      const tone = randf.sample();
      const turned = recipes.turnedBounds(spot, spot, recipesOf.treeTurnOf(word));
      const crown = treeColorOf(recipesOf.crownOf(word), std.floor(foot.xz / GROVE));
      falling.emit(
        Leaf({
          position: foot + turned.low,
          age: 0,
          velocity: d.vec3f(0, -0.4, 0),
          life: FALLING,
          color: d.vec4f(std.mix(crown, DRY, 0.15 + dry * 0.25) * (1 + tone * 0.2), 1),
          size: SIZE * (0.85 + seed * 0.3),
          seed,
          rest: Rest.falling,
          crown: 0,
        }),
      );
    }),
  });

  let frames = 0;

  return {
    drawing: falling.drawing,

    record(frame: Frame) {
      frames += 1;
      sheddingNow[0] = Math.min(frame.dt, 0.1);
      sheddingNow[1] = frames;
      shedding.write(sheddingNow);
      const pass = frame.encoder.beginComputePass();
      shed.with(pass).dispatchWorkgroups(WOODS_NEAR / LANES);
      falling.spawn(pass);
      for (let steps = sim.update(frame.dt); steps > 0; steps--) falling.step(pass);
      falling.compact(pass, sim.ahead);
      pass.end();
    },

    /** Flakes from a broken crown cell of `kind` */
    shed(x: number, y: number, z: number, kind: number, count: number) {
      falling.burst({
        count,
        position: [x + 0.5, y + 0.5, z + 0.5],
        area: [0.45, 0.45, 0.45],
        velocity: [0, 0.5, 0],
        scatter: 1.2,
        size: SIZE * 0.6,
        life: FALLING,
        variance: 0.15,
        fields: { rest: Rest.falling, crown: kind },
      });
    },

    /** Last frame's drawn count, for tests */
    async count() {
      return (await falling.args.read())[1]!;
    },

    initAsync: () => Promise.all([falling.initAsync(), shed.initAsync()]),

    destroy() {
      falling.destroy();
    },
  };
}
