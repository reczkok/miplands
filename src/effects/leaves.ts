import { cameras, clock, environment, particles, shading, type Frame } from '@typegpu/kit';
import { type perlin2d, randf } from '@typegpu/noise';
import { type Configurable, d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Kind } from '../world/cells.ts';
import { type Faces, WOODS_NEAR } from '../render/faces.ts';
import { GROVE, treeColorOf } from '../world/land.ts';
import type { Terrain } from '../terrain/terrain.ts';
import * as foliage from '../render/foliage.ts';
import * as recipesOf from '../world/recipes.ts';

/** Leaves a second each recipe crown within `SHEDDING` cells of the eye drops in still air, and more in a gust's strongest. */
const SHED = 2.5;
const GUSTING = 10;
const SHEDDING = 40;
/** How long a leaf may fall, and how long it lies where it lands before it fades, in seconds. */
const FALLING = 14;
const LYING = 5;
const FADING = 1.5;
/** A leaf's length, in cells. */
const SIZE = 0.34;
/** How fast a leaf falls in still air, and how far it rocks side to side as it falls, in cells a second. */
const SINKS = 1.1;
const ROCKS = 0.9;
/** A fallen leaf is its crown's colour turned a little lighter and yellower, towards this. */
const DRY = d.vec3f(0.62, 0.52, 0.16);
const LANES = 64;

/**
 * A leaf: falling, lying on the ground, or floating, as `rest` says. One shed from a breaking
 * cell takes `crown`, that cell's kind, for its colour when it is born, and is a square flake.
 */
const Leaf = particles.schema('Leaf', { rest: d.f32, crown: d.f32 });
const Rest = { falling: 0, ground: 1, water: 2 } as const;

/** The height a falling leaf comes to rest at over a world column, and 1 where it floats on water there. */
type RestHook = (column: d.v2i) => d.v2f;

/** A leaf's two axes across its blade: tumbling about its own axis as it falls, flat once it lies. */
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

/** A corner of the leaf's blade, half as wide as it is long, or square for a flake. */
const place = (leaf: d.Infer<typeof Leaf>, corner: d.v2f) => {
  'use gpu';
  const blade = bladeOf(leaf);
  const wide = std.select(d.f32(0.5), d.f32(1), leaf.crown > 0);
  return leaf.position + (blade.u * corner.x + blade.v * (corner.y * wide)) * (leaf.size * 0.5);
};

/**
 * Creates the falling leaves: a few a second from each recipe crown near the eye, more in gusts,
 * tumbling down to lie on the ground or float on water. Palms keep their fronds.
 */
export function create(root: TgpuRoot, eye: cameras.CustomCamera, faces: Faces, terrain: Terrain, time: TgpuUniform<d.F32>, restAt: RestHook, gradients: ReturnType<typeof perlin2d.staticCache>) {
  const { recipes, shelterAt } = terrain;
  // The particles fill their pipelines from the camera: the noise's gradients ride with it, so a crown's colour reads the stands the land shows
  const view = { ...eye, inject: () => (cfg: Configurable) => cfg.pipe(eye.inject()).pipe(gradients.inject()) };
  /**
   * The blade, pointed at both ends, lit by the sun where it is and the sky its air sees, as the
   * crown's leaves are, fading once it has lain its while.
   */
  const shade = (leaf: d.Infer<typeof Leaf>, local: d.v2f) => {
    'use gpu';
    const inside = leaf.crown > 0 || std.abs(local.y) < 1 - local.x * local.x;
    const fade = std.saturate((leaf.life - leaf.age) / FADING);
    const light = shading.incoming(leaf.position) * 0.65 + environment.irradiance(d.vec3f(0, 1, 0)) * (1.3 * shelterAt(leaf.position, d.f32(1)));
    const shown = std.select(d.f32(0), fade, inside);
    return d.vec4f(leaf.color.xyz * light * shown, shown);
  };
  const sim = clock.fixedStep({ step: 1 / 60 });
  /** The frame's time and the frames the leaves have run, which seed the shedding: randf's seed takes whole numbers apart. */
  const shedding = root.createUniform(d.vec2f);

  // Falling, a leaf rocks side to side and sinks, the gusts carrying it; at the ground it lies, on water it drifts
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
      next.rest = std.select(d.f32(Rest.ground), d.f32(Rest.water), rest.y > 0.5);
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
    // A flake takes the colour its cell's crown has there
    born: (leaf) => {
      'use gpu';
      const next = Leaf(leaf);
      if (leaf.crown > 0) next.color = d.vec4f(treeColorOf(d.u32(leaf.crown), std.floor(leaf.position.xz / GROVE)) * (0.85 + std.fract(leaf.seed * 13.7) * 0.3), 1);
      return next;
    },
    place,
    shade,
    settings: { gravity: [0, 0, 0], drag: 0 },
  });

  // Each near crown sheds a leaf this frame by chance, from under one of its leaf clusters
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
      // The gust's noise seeds randf itself, so it comes first
      const gust = foliage.gustAt(foot.xz, time.$);
      randf.seed3(d.vec3f(foot.x, foot.z, shedding.$.y));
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
    /** The leaves, which the world hides. */
    drawing: falling.drawing,

    /** Sheds this frame's leaves and steps them all by the frame's time. */
    record(frame: Frame) {
      frames += 1;
      shedding.write(d.vec2f(Math.min(frame.dt, 0.1), frames));
      const pass = frame.encoder.beginComputePass();
      shed.with(pass).dispatchWorkgroups(WOODS_NEAR / LANES);
      falling.spawn(pass);
      for (let steps = sim.update(frame.dt); steps > 0; steps--) falling.step(pass);
      falling.compact(pass, sim.ahead);
      pass.end();
    },

    /** Sheds `count` leaves from the cell at `x, y, z`, of a crown's `kind`, as it breaks up. */
    shed(x: number, y: number, z: number, kind: number, count: number) {
      falling.burst({ count, position: [x + 0.5, y + 0.5, z + 0.5], area: [0.45, 0.45, 0.45], velocity: [0, 0.5, 0], scatter: 1.2, size: SIZE * 0.6, life: FALLING, variance: 0.15, fields: { rest: Rest.falling, crown: kind } });
    },

    /** How many leaves the last frame drew, read back for tests. */
    async count() {
      return (await falling.args.read())[1]!;
    },

    initAsync: () => Promise.all([falling.initAsync(), shed.initAsync()]),

    destroy() {
      falling.destroy();
    },
  };
}
