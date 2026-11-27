import { cameras, environment, passes, pipelines, shading, sorter, type Frame } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import * as billowsOf from './billows.ts';
import { reachOf, softAt } from './smoke.ts';

/**
 * The ring of dust a big charge's blast drives over the land, in units of its crater's radius,
 * and the dust its shock front raises, from the burst at `origin`; its mushroom is heaped from
 * cubes in `mushroom.ts`. Every puff keeps its index for the plume's life and follows a path fixed
 * by it, and the puffs are drawn far to near, so the dust holds still from frame to frame.
 */
/** How many of a plume's puffs are its ring's dust, and how many ride its shock front. */
const RING = 768;
const FRONT = 768;
const EACH = RING + FRONT;
/**
 * The land under the shock front, sampled at the burst: its height along `WAYS` ways out, at
 * `STEPS` steps of `STEP` cells each.
 */
const WAYS = 128;
const STEPS = 48;
const STEP = 125;
/** How many plumes may hang at once. */
const PLUMES = 2;
const ALL = EACH * PLUMES;
/** The ring's dust lives `RINGED` seconds and thins away over `CLEARS`, so the land shows soon after the burst. */
const RINGED = 9;
const CLEARS = [4, 8] as const;
/**
 * How far the ring races out, in radii, and how fast it slows: its front is `reach (1 - e^(-t /
 * slows))` from the burst. Its dust stops rising from the front near the end, lives `dust` seconds
 * and swells to `swells` times its size.
 */
const RING_FRONT = { reach: 6, slows: 1.1 };
/** The shock front: cells a second at the speed of sound, how far its first rush adds, and how fast that rush slows. */
const SHOCK = { sound: 340, burst: 900, slows: 0.8 };
/** How far the shock front runs, in cells, and in how many rows its dust trails behind it. */
export const SHOCKS = STEPS * STEP;
const TRAILS = FRONT / WAYS;
const DUST = { ends: 0.97, life: 2.2, swells: 2.6, drag: 1.3, lift: 0.4 };
/** The farthest puff the sort orders, in cells, which it keys in 2^24 steps, a thousandth of a cell, so near puffs never tie. */
const FARTHEST = 16000;
const DUSTY = d.vec3f(0.4, 0.35, 0.29);
/** Off the screen, where a puff that is not shown puts its corners. */
const NOWHERE = d.vec4f(0, 0, 2, 1);
/** Turns between successive puffs of a ring, so its dust spreads evenly round it. */
const GOLDEN = 2.39996;

/**
 * How far a big charge's shock front has run `t` seconds after the burst, in cells: fast at first,
 * then at the speed of sound. It runs on the CPU too.
 */
export const shockOf = (t: number) => {
  'use gpu';
  return SHOCK.sound * t + SHOCK.burst * (1 - std.exp(-t / SHOCK.slows));
};

/** A puff as drawn: where it is and how big, which way its surface faces, its colour and how opaque. */
const Puff = d.struct({
  position: d.vec3f,
  size: d.f32,
  normal: d.vec3f,
  albedo: d.vec3f,
  alpha: d.f32,
});
const HIDDEN = Puff({ position: d.vec3f(), size: 0, normal: d.vec3f(), albedo: d.vec3f(), alpha: 0 });

/** How long a blast's ring and its shock front's dust last, in seconds. */
export const lastsOf = () => Math.max(RINGED, (SHOCKS + 200 - SHOCK.burst) / SHOCK.sound);

/**
 * The ring's puff `index` of `RING` `t` seconds after the burst, risen from the land at `ground`:
 * born on the front as it passes, driven out and up, swelling and thinning.
 */
const ringed = (origin: d.v3f, scale: number, index: number, ground: number, t: number) => {
  'use gpu';
  const passed = DUST.ends * ((index + 0.5) / RING);
  const born = -RING_FRONT.slows * std.log(1 - passed);
  const age = t - born;
  if (age < 0 || age > DUST.life || ground < -1000) {
    return Puff(HIDDEN);
  }
  randf.seed(index * 0.731 + 0.37);
  const angle = index * GOLDEN;
  const out = d.vec3f(std.cos(angle), 0, std.sin(angle));
  const front = passed * RING_FRONT.reach * scale;
  const speed = ((RING_FRONT.reach * scale) / RING_FRONT.slows) * (1 - passed) * 0.45;
  const size = scale * 0.2 + front * 0.06;
  // Driven out at its front's speed and up, both slowed by the air, the warm dust lifting a little
  const slowed = (1 - std.exp(-DUST.drag * age)) / DUST.drag;
  const scatter = (randf.inUnitSphere() * d.vec3f(1, 0.3, 1)) * (size * 0.3);
  const at = d.vec3f(origin.x, ground + size * 0.15, origin.z) + out * front + scatter + out * (speed * slowed) + d.vec3f(0, 0.6 * slowed + DUST.lift * (age - slowed) / DUST.drag, 0);
  const strength = 0.55 * std.sqrt(1 - passed);
  return Puff({
    position: at,
    size: size * (1 + ((DUST.swells - 1) * age) / DUST.life),
    normal: std.normalize(out * 0.6 + d.vec3f(0, 1, 0)),
    albedo: DUSTY,
    alpha: strength * std.pow(1 - age / DUST.life, 1.5) * (1 - std.smoothstep(CLEARS[0], CLEARS[1], t)),
  });
};

/**
 * How strongly a shock front `reach` cells out shows, from 0 to 1: rising as it leaves the burst
 * and fading as it spreads. It runs on the CPU too.
 */
export const shockStrength = (reach: number, scale: number) => {
  'use gpu';
  return std.smoothstep(scale * 0.8, scale * 2, reach) * (1 - reach / SHOCKS) / (1 + reach / 1500);
};

const Burst = d.struct({ origin: d.vec3f, scale: d.f32, radius: d.f32, at: d.f32 });
const Plumes = d.struct({ now: d.f32, bursts: d.arrayOf(Burst, PLUMES) });

const Corner = d.struct({
  position: d.vec4f,
  local: d.vec2f,
  /** How far the card lies along the view, and over how much of that it fades before what lies behind it. */
  distance: d.f32,
  reach: d.f32,
  /** The puff's sunlight, in the shadow the land casts, and its sky light. */
  sun: d.vec3f,
  sky: d.vec3f,
  normal: d.vec3f,
  right: d.vec3f,
  up: d.vec3f,
  /** How opaque the puff is, and its seed for the lumps at its edge. */
  alpha: d.f32,
  seed: d.f32,
});
const Seen = d.struct({ color: d.vec4f });
const Facing = d.struct({ right: d.vec3f, up: d.vec3f });
const CORNERS = tgpu.const(d.arrayOf(d.vec2f, 4), [d.vec2f(-1, -1), d.vec2f(1, -1), d.vec2f(-1, 1), d.vec2f(1, 1)]);

/**
 * Creates the big charges' plumes: `burst` raises one with its ring, `record` places and orders
 * their puffs for the frame, and `drawing` draws them, lit by the day's sun and sky, in a pass that binds smoke's `behind`, fading where they meet what lies behind them.
 * `flat` draws them lighting each puff once, as at its middle, rather than at every pixel.
 */
export function create(root: TgpuRoot, view: cameras.CustomCamera) {
  const state = root.createUniform(Plumes);
  const puffs = root.createBuffer(d.arrayOf(Puff, ALL)).$usage('storage');
  const keys = root.createBuffer(d.arrayOf(d.f32, ALL)).$usage('storage');
  const order = root.createBuffer(d.arrayOf(d.u32, ALL)).$usage('storage');
  const grounds = root.createBuffer(d.arrayOf(d.f32, RING * PLUMES)).$usage('storage');
  const shockHeights = root.createBuffer(d.arrayOf(d.f32, WAYS * STEPS * PLUMES)).$usage('storage');
  const shockGround = shockHeights.as('readonly');
  const placed = puffs.as('mutable');
  const keyed = keys.as('mutable');
  const ordered = order.as('mutable');
  const ground = grounds.as('readonly');
  const drawnPuffs = puffs.as('readonly');
  const drawnOrder = order.as('readonly');
  const billows = billowsOf.create(root);
  /**
   * The two axes across a puff's card at `at`, turned to the eye at `eye` rather than to the view's
   * plane, so looking round turns no puff and only moving does; `fallback` where the eye is
   * straight over or under it.
   */
  const facingFrom = (eye: d.v3f, at: d.v3f, fallback: d.v3f) => {
    'use gpu';
    const toEye = std.normalize(eye - at);
    const level = std.cross(d.vec3f(0, 1, 0), toEye);
    const right = std.select(std.normalize(level), fallback, std.dot(level, level) < 1e-6);
    return Facing({ right, up: std.cross(toEye, right) });
  };
  const sort = sorter.create(root, keys, { values: order, direction: 'descending', range: [0, FARTHEST], keyBits: 24 });
  const bursts = Array.from({ length: PLUMES }, () => ({ origin: d.vec3f(), scale: 1, radius: 0, at: -1e9 }));
  const heights = new Float32Array(RING);
  const ways = new Float32Array(WAYS * STEPS);
  let now = 0;
  /** Whether the kernels have compiled: until then a burst's puffs are neither placed nor drawn. */
  let compiled = false;
  let next = 0;
  const shown = () => bursts.some((burst) => now - burst.at <= lastsOf());

  /**
   * The shock front's puff `index` of `FRONT` `t` seconds after the burst, over land whose heights
   * along its ways start at `heights` in the table: dust raised where the front runs, in rows
   * trailing behind it, each lower in front and higher and thinner behind.
   */
  const shocked = (origin: d.v3f, scale: number, index: number, t: number, heights: number) => {
    'use gpu';
    const way = index % WAYS;
    const row = d.f32(std.intdiv(index, WAYS));
    randf.seed(d.f32(index) * 0.517 + 0.71);
    const front = shockOf(t);
    const wide = 30 + front * 0.025;
    const reach = front - (row + randf.sample()) * wide * 0.7;
    const strength = shockStrength(reach, scale);
    if (strength <= 0.01 || reach <= 0) {
      return Puff(HIDDEN);
    }
    const angle = (d.f32(way) + randf.sample()) * (6.2832 / WAYS);
    const out = d.vec3f(std.cos(angle), 0, std.sin(angle));
    const along = reach / STEP;
    const step = std.min(d.u32(along), STEPS - 2);
    const ground = std.mix(shockGround.$[heights + way * STEPS + step], shockGround.$[heights + way * STEPS + step + 1], std.fract(along));
    if (ground < -1000) {
      return Puff(HIDDEN);
    }
    const behind = row / TRAILS;
    const size = wide * (0.7 + 0.6 * randf.sample()) * (1 + behind);
    return Puff({
      position: d.vec3f(origin.x, ground + size * (0.1 + 0.35 * behind), origin.z) + out * reach,
      size,
      normal: std.normalize(out * 0.5 + d.vec3f(0, 1, 0)),
      albedo: DUSTY,
      alpha: 0.35 * strength * (1 - behind * 0.8),
    });
  };

  const place = root.pipe(view.inject()).createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      const plume = std.intdiv(id.x, EACH);
      const slot = id.x % EACH;
      const nth = d.f32(slot);
      const burst = state.$.bursts[plume];
      const t = state.$.now - burst.at;
      ordered.$[id.x] = id.x;
      let puff = Puff(HIDDEN);
      if (t >= 0 && slot < RING && t <= RINGED) puff = ringed(burst.origin, burst.radius, nth, ground.$[plume * RING + slot], t);
      if (t >= 0 && slot >= RING && shockOf(t) < SHOCKS + 200) puff = shocked(burst.origin, burst.scale, slot - RING, t, plume * WAYS * STEPS);
      // A puff fades as the eye comes into it and is gone before the eye is inside it, so flying
      // through the dust never fills the view with puffs
      const distance = std.distance(puff.position, cameras.current.$.position);
      const near = std.smoothstep(0.7, 1.6, distance / std.max(puff.size, 1e-3));
      puff.alpha *= near;
      if (puff.alpha < 0.004) puff.size = 0;
      placed.$[id.x] = Puff(puff);
      keyed.$[id.x] = std.select(d.f32(0), distance, puff.size > 0);
    }),
  });

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const index = drawnOrder.$[instanceIndex];
    const puff = drawnPuffs.$[index];
    const camera = cameras.current.$;
    const corner = CORNERS.$[vertexIndex];
    if (puff.size <= 0 || puff.alpha <= 0) {
      return Corner({ position: NOWHERE, local: corner, distance: 0, reach: 1, sun: d.vec3f(), sky: d.vec3f(), normal: d.vec3f(), right: d.vec3f(), up: d.vec3f(), alpha: 0, seed: 0 });
    }
    const facing = facingFrom(camera.position, puff.position, camera.right);
    const world = puff.position + (facing.right * corner.x + facing.up * corner.y) * puff.size;
    const air = shading.settings();
    const share = shading.sunShare(shading.pointAt(puff.position, puff.normal));
    return Corner({
      position: camera.viewProjection * d.vec4f(world, 1),
      local: corner,
      distance: std.dot(world - camera.position, cameras.forwardOf(camera)),
      reach: reachOf(puff.size),
      sun: puff.albedo * air.sunColor * (air.sunIntensity * share),
      sky: puff.albedo * environment.irradiance(puff.normal),
      normal: puff.normal,
      right: facing.right,
      up: facing.up,
      alpha: puff.alpha,
      seed: d.f32(index) * 0.618,
    });
  };

  const pixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const soft = softAt(corner.position.xy, corner.distance, corner.reach);
    if (soft <= 0) {
      std.discard();
    }
    const across = std.length(corner.local);
    const lumps = billows.lumps(corner.local, corner.seed, 1 - corner.alpha, d.f32(1));
    const density = lumps.density;
    const billow = lumps.billow;
    if (density <= 0.002) {
      std.discard();
    }
    // Round as a ball facing the eye, bent towards where the puff faces in its plume, and bumped by its billows
    const facingEye = std.cross(corner.right, corner.up);
    const facing = std.sqrt(std.max(1 - across * across, 0));
    const ball = corner.right * corner.local.x + corner.up * corner.local.y + facingEye * facing;
    const bumped = lumps.slope;
    const normal = std.normalize(corner.normal + ball * 0.8 - corner.right * bumped.x - corner.up * bumped.y);
    // Smoke lets light wrap a little past its edge; the hollows between billows see less sky
    const sunward = std.saturate((std.dot(normal, shading.towardsSun()) + 0.2) / 1.2);
    const hollow = 0.85 + 0.15 * std.saturate(billow * 2 + 0.5);
    const lit = corner.sun * sunward + corner.sky * hollow;
    const alpha = density * corner.alpha * soft;
    return Seen({ color: d.vec4f(lit * alpha, alpha) });
  };

  /**
   * A puff lit once, with the light its middle pixel would get under billows at their mean, carried
   * in `sun`, for `flat`.
   */
  const atOnce = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corner = at(vertexIndex, instanceIndex);
    const facingEye = std.cross(corner.right, corner.up);
    const normal = std.normalize(corner.normal + facingEye * 0.8);
    const sunward = std.saturate((std.dot(normal, shading.towardsSun()) + 0.2) / 1.2);
    const lit = corner.sun * sunward + corner.sky * 0.925;
    return Corner({ position: corner.position, local: corner.local, distance: corner.distance, reach: corner.reach, sun: lit, sky: d.vec3f(), normal: corner.normal, right: corner.right, up: corner.up, alpha: corner.alpha, seed: corner.seed });
  };
  /** A puff lit once: only its density is worked out at each pixel. */
  const pixelOnce = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const soft = softAt(corner.position.xy, corner.distance, corner.reach);
    if (soft <= 0) {
      std.discard();
    }
    const density = billows.lumps(corner.local, corner.seed, 1 - corner.alpha, d.f32(1)).density;
    if (density <= 0.002) {
      std.discard();
    }
    const alpha = density * corner.alpha * soft;
    return Seen({ color: d.vec4f(corner.sun * alpha, alpha) });
  };

  const lit = (flat: boolean) => passes.drawing({
    label: flat ? 'flat plumes' : 'plumes',
    Vertex: Corner,
    at: flat ? atOnce : at,
    pixelOf: flat ? pixelOnce : pixelOf,
    color: passes.shaded,
    flat: ['reach', 'sun', 'sky', 'normal', 'right', 'up', 'alpha', 'seed'],
    blend: pipelines.blend.over,
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, ALL),
  });

  return {
    drawing: lit(false),
    flat: lit(true),
    /**
     * Raises a plume of a blast's `scale`, its ring and its shock front's dust, from the burst at `at` of a crater `radius`
     * wide, in place of the oldest. `heightAt` gives the land's height where the ring's dust
     * rises, or undefined where the land is not known.
     */
    burst(at: readonly number[], scale: number, radius: number, heightAt: (x: number, z: number) => number | undefined) {
      for (let index = 0; index < RING; index++) {
        const angle = index * GOLDEN;
        const front = DUST.ends * ((index + 0.5) / RING) * RING_FRONT.reach * radius;
        heights[index] = heightAt(at[0]! + Math.cos(angle) * front, at[2]! + Math.sin(angle) * front) ?? -1e9;
      }
      grounds.write(heights, { startOffset: next * heights.byteLength });
      for (let way = 0; way < WAYS; way++) {
        const angle = ((way + 0.5) * Math.PI * 2) / WAYS;
        const x = Math.cos(angle);
        const z = Math.sin(angle);
        for (let step = 0; step < STEPS; step++) ways[way * STEPS + step] = heightAt(at[0]! + x * step * STEP, at[2]! + z * step * STEP) ?? -1e9;
      }
      shockHeights.write(ways.buffer, { startOffset: next * WAYS * STEPS * 4, endOffset: (next + 1) * WAYS * STEPS * 4 });
      bursts[next] = { origin: d.vec3f(at[0]!, at[1]!, at[2]!), scale, radius, at: now };
      next = (next + 1) % PLUMES;
    },

    /** Places and orders the puffs for the frame, `dt` on from the last. */
    record(frame: Frame) {
      now += frame.dt;
      if (!compiled || !shown()) return;
      state.write({ now, bursts });
      const pass = frame.encoder.beginComputePass();
      billows.bake(pass);
      place.with(pass).dispatchWorkgroups(ALL / 64);
      sort.sort(pass);
      pass.end();
    },

    /** Whether any plume shows this frame. */
    get shown() {
      return compiled && shown();
    },

    initAsync: () =>
      Promise.all([sort.initAsync(), place.initAsync(), billows.initAsync()]).then(() => {
        compiled = true;
      }),

    destroy() {
      puffs.destroy();
      billows.destroy();
      keys.destroy();
      order.destroy();
      grounds.destroy();
      shockHeights.destroy();
      sort.destroy();
    },
  };
}
