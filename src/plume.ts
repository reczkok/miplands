import { cameras, environment, passes, pipelines, shading, sorter, type Frame } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { WIND } from './air.ts';

/**
 * The mushroom a big charge raises, in units of its blast's `scale`, and the ring of dust its
 * blast drives over the land, in units of its crater's radius, from the burst at `origin`. Every
 * puff keeps its index for the plume's life and follows a path fixed by it, and the puffs are
 * drawn far to near, so the cloud's surface holds still from frame to frame and moves only as the
 * cloud does.
 */
const PUFFS = 512;
/** How many of a plume's puffs are its ring's dust, and how many ride its shock front. */
const RING = 768;
const FRONT = 768;
const EACH = PUFFS + RING + FRONT;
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
/**
 * A mushroom's life, and when it starts to thin, on its own clock: a larger one runs slower, as
 * `clockOf` gives, so it rises and hangs as long as its size calls for. Its ring's dust lives
 * `RINGED` seconds and thins away over `CLEARS`, so the land shows soon after the burst.
 */
const LIFE = 14;
const THINS = 7;
const RINGED = 9;
const CLEARS = [4, 8] as const;
/**
 * The column lets go of the land from its foot up, between `lets` and `gone` on the mushroom's
 * clock, all but its top `top` share, fraying over `frays` of its height above the cut; from `drifts` on, as it thins, the cloud drifts downwind at
 * `speed` of its scale for each second of its clock.
 */
const STEM = { lets: 1.9, gone: 5.1, top: 0.4, frays: 0.6 };
const DRIFT = { drifts: 4.5, speed: 0.23 };
/** The seconds the fireball takes to swell, and its size in the blast's scale. */
const FIREBALL = 0.3;
const BALL = 0.5;
/** The scale a mushroom's clock runs at a second a second. */
const CLOCKED = 50;
/** The share of a plume's puffs in its cap, the rest in its column. */
const CAPPED = 0.7;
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
/**
 * A puff that covers those behind it: as opaque as this, over the share of its size that its
 * billows never thin.
 */
const COVERS = { alpha: 0.97, core: 0.55 };
/** The farthest puff the sort orders, in cells. */
const FARTHEST = 16000;
const SMOKE = d.vec3f(0.42, 0.38, 0.34);
const DUSTY = d.vec3f(0.4, 0.35, 0.29);
/** How strongly the billows bend a puff's surface. */
const BUMPY = 0.22;
/**
 * The billows' noise and its gradient, baked once into a tile `BILLOWS` texels a side that holds
 * `TILE` of the noise's cells and repeats without a seam, so a puff's pixel samples it instead of
 * working the noise out.
 */
const BILLOWS = 512;
const TILE = 16;
/** Off the screen, where a puff that is not shown puts its corners. */
const NOWHERE = d.vec4f(0, 0, 2, 1);
/** Turns between successive puffs of a ring, so its dust spreads evenly round it. */
const GOLDEN = 2.39996;

/**
 * The fire's heat `t` seconds after the burst, from 1 at the burst to 0 a few seconds on. The
 * plume glows by it and the burst's light shines by it, so the cloud never glows while nothing
 * lights the land. It runs on the CPU too.
 */
export const heatOf = (t: number) => {
  'use gpu';
  return std.exp(-t / 1.1) * (1 - std.smoothstep(3, 6, t));
};

/** How many seconds a second a mushroom of `scale` lives through: slower the larger it is. It runs on the CPU too. */
export const clockOf = (scale: number) => {
  'use gpu';
  return 1 / std.sqrt(scale / CLOCKED);
};

/** How long the mushroom of a blast of `scale` and its ring last, in seconds. */
export const lastsOf = (scale: number) => Math.max(LIFE / clockOf(scale), RINGED);

/**
 * How far a big charge's shock front has run `t` seconds after the burst, in cells: fast at first,
 * then at the speed of sound. It runs on the CPU too.
 */
export const shockOf = (t: number) => {
  'use gpu';
  return SHOCK.sound * t + SHOCK.burst * (1 - std.exp(-t / SHOCK.slows));
};

/**
 * A puff as drawn: where it is and how big, which way its surface faces and how much of the sky it
 * sees, how much of the sun the cap above keeps from it, its colour, how hot it is and how
 * opaque.
 */
const Puff = d.struct({
  position: d.vec3f,
  size: d.f32,
  normal: d.vec3f,
  open: d.f32,
  albedo: d.vec3f,
  under: d.f32,
  heat: d.f32,
  alpha: d.f32,
});
const HIDDEN = Puff({ position: d.vec3f(), size: 0, normal: d.vec3f(), open: 0, albedo: d.vec3f(), under: 0, heat: 0, alpha: 0 });

/**
 * The plume's puff with `seed` `t` seconds after the burst: its fireball swells and cools in
 * seconds, its mushroom rises and spreads on its own clock.
 */
const plumed = (origin: d.v3f, scale: number, seed: number, t: number) => {
  'use gpu';
  const slow = t * clockOf(scale);
  randf.seed(seed * 7.31 + 0.11);
  const ball = randf.inUnitSphere();
  const spin = randf.sample() * 6.2832 + slow * 0.05;
  const roll = randf.sample() * 6.2832 + slow * 0.6 * std.exp(-slow / 8);
  const deep = 0.55 + 0.45 * std.sqrt(randf.sample());
  const along = randf.sample();
  const sized = randf.sample();
  const leaves = randf.sample();
  const capped = seed < CAPPED;
  const grown = 1 - std.pow(1 - std.min(t / FIREBALL, 1), 3);
  const fire = origin + (ball + d.vec3f(0, 0.45, 0)) * (grown * scale * BALL);
  const high = scale * (0.3 + 4 * (1 - std.exp(-slow / 3.2)));
  const wide = scale * (0.5 + 0.75 * (1 - std.exp(-slow / 2.8)));
  const around = d.vec3f(std.cos(spin), 0, std.sin(spin));
  // The cap rolls about a ring: the middle of its tube, and how far out of it a puff lies
  // From `THINS` the cap spreads and flattens as its puffs shrink, so the sky shows between them
  const aged = std.saturate((slow - THINS) / (LIFE - THINS));
  const tube = wide * 0.36 * deep * (1 + 0.6 * aged);
  const ring = origin + around * (wide * 0.66 * (1 + 0.35 * aged)) + d.vec3f(0, high, 0);
  const rolled = around * std.cos(roll) + d.vec3f(0, std.sin(roll) * 0.7 * (1 - 0.45 * aged), 0);
  const foot = std.pow(1 - along, 4);
  // The column's foot goes up to `cut` and what is left of it lifts, the cut rising as it does
  const cut = std.smoothstep(STEM.lets, STEM.gone, slow) * (1 - STEM.top);
  // Above the cut the foot frays: a ragged edge of smaller, fainter puffs falling behind the rise
  const frayed = std.saturate((along - cut + (sized - 0.5) * 0.1) / STEM.frays);
  const fray = std.mix(1, frayed, std.smoothstep(0, 0.05, cut));
  const lifted = along + cut * (1 - along) * 0.5 * (0.55 + 0.45 * fray);
  // The mushroom thins puff by puff, each fading fast at its own time, so the puffs still there
  // stay opaque and hide those behind them: the column's from its foot up, then all in turn
  const dissolved = std.smoothstep(0, 0.12, aged - leaves * leaves * 0.88);
  const gone = std.max(dissolved, std.select(1 - std.smoothstep(0, 0.35, fray), d.f32(0), capped));
  // Downwind, slowly at first, the cap wholly and the column more the higher it reaches
  const drifted = std.max(slow - DRIFT.drifts, 0);
  const drift = d.vec3f(WIND[0], 0, WIND[1]) * (((drifted * drifted) / (drifted + 2)) * scale * DRIFT.speed);
  const stem = origin + around * (scale * (0.22 + 0.75 * foot) * deep) + d.vec3f(0, lifted * (high - wide * 0.2), 0) + drift * lifted;
  const cap = ring + rolled * tube + drift;
  const settled = std.smoothstep(FIREBALL, 1.8, slow);
  // The cap faces out of its tube, lifted, so its top takes the sky; the column faces out of its axis
  const facing = std.select(around + d.vec3f(0, 0.15, 0), std.normalize(rolled) + d.vec3f(0, 0.25, 0), capped);
  // The underside of the cap and the column's core see less of the sky, the column more towards its top
  const under = std.select(0.55 + 0.25 * along, 0.55 + 0.45 * std.saturate(std.sin(roll) + 0.6), capped);
  const big = std.select(
    (0.26 + 0.12 * sized) * (1 + 1.2 * foot) * (0.4 + 0.6 * fray),
    (wide / scale) * (0.3 + 0.18 * sized) * (1 - 0.3 * aged),
    capped,
  );
  // The fire is hottest deep in the ball, and keeps its heat longest there
  const heat = heatOf(t) * std.mix(0.45, 1, deep * deep);
  return Puff({
    position: std.mix(fire, std.select(stem, cap, capped), settled),
    size: scale * std.mix(grown * 0.75 * BALL, big, settled),
    normal: std.normalize(std.mix(std.normalize(ball + d.vec3f(0, 0.3, 0)), facing, settled)),
    open: std.mix(1, under * (0.45 + 0.55 * deep), settled),
    albedo: SMOKE,
    under: std.select(std.smoothstep(1.2, 2.5, slow), d.f32(0), capped),
    heat,
    alpha: (1 - gone) * std.select(0.55 + 0.45 * fray, 1 - 0.5 * std.smoothstep(0, 0.6, aged), capped),
  });
};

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
    open: 1,
    albedo: DUSTY,
    under: 0,
    heat: 0,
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
  /** The puff's sunlight, in the shadow the land and its own cap cast, and its sky light. */
  sun: d.vec3f,
  sky: d.vec3f,
  normal: d.vec3f,
  right: d.vec3f,
  up: d.vec3f,
  /** How hot the puff is, and how far it lies inside its plume, where the last of the heat lingers. */
  heat: d.f32,
  inner: d.f32,
  /** How opaque the puff is, and its seed for the lumps at its edge. */
  alpha: d.f32,
  seed: d.f32,
});
const Seen = d.struct({ color: d.vec4f });
const Facing = d.struct({ right: d.vec3f, up: d.vec3f });
/** A corner of an opaque puff's core, laid into depth before the puffs are drawn. */
const Core = d.struct({ position: d.vec4f, local: d.vec2f });
const CORNERS = tgpu.const(d.arrayOf(d.vec2f, 4), [d.vec2f(-1, -1), d.vec2f(1, -1), d.vec2f(-1, 1), d.vec2f(1, 1)]);

/**
 * Creates the big charges' plumes: `burst` raises one with its ring, `record` places and orders
 * their puffs for the frame, and `drawing` draws them, lit by the day's sun and sky and glowing
 * while hot.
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
  const billows = root.createTexture({ size: [BILLOWS, BILLOWS], format: 'rgba16float' }).$usage('storage', 'sampled');
  const baking = billows.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const billowed = billows.createView(d.texture2d(d.f32));
  const tiled = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  let baked = false;
  /** Bakes the billows: the noise at a point blended with its copies a tile away, so the tile's edges meet, and the blend's gradient. */
  const bake = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= BILLOWS || id.y >= BILLOWS) return;
      const at = ((d.vec2f(id.xy) + 0.5) / BILLOWS) * TILE;
      const t = at / TILE;
      // Each copy's value and gradient in x, y; the blend's weights change across the tile too
      const a = perlin2d.sampleWithGradient(at);
      const b = perlin2d.sampleWithGradient(at - d.vec2f(TILE, 0));
      const c = perlin2d.sampleWithGradient(at - d.vec2f(0, TILE));
      const e = perlin2d.sampleWithGradient(at - TILE);
      const near = std.mix(a, b, t.x);
      const far = std.mix(c, e, t.x);
      const blend = std.mix(near, far, t.y);
      const across = std.mix(b.x - a.x, e.x - c.x, t.y) / TILE;
      const down = (far.x - near.x) / TILE;
      std.textureStore(baking.$, id.xy, d.vec4f(blend.x, blend.y + across, blend.z + down, 0) * 1.4 + d.vec4f(0, 0, 0, 1));
    }),
  });
  /** The billows' noise at a point, in the noise's cells, and its gradient there. */
  const billowAt = (at: d.v2f) => {
    'use gpu';
    return std.textureSampleLevel(billowed.$, tiled.$, at / TILE, 0).xyz;
  };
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
  const sort = sorter.create(root, keys, { values: order, direction: 'descending', range: [0, FARTHEST], keyBits: 16 });
  const bursts = Array.from({ length: PLUMES }, () => ({ origin: d.vec3f(), scale: 1, radius: 0, at: -1e9 }));
  const heights = new Float32Array(RING * PLUMES);
  const ways = new Float32Array(WAYS * STEPS);
  let now = 0;
  let next = 0;
  const shown = () => bursts.some((burst) => now - burst.at <= lastsOf(burst.scale));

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
      open: 1,
      albedo: DUSTY,
      under: 0,
      heat: 0,
      alpha: 0.35 * strength * (1 - behind * 0.8),
    });
  };

  const place = root.pipe(view.inject()).createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= ALL) return;
      const plume = std.intdiv(id.x, EACH);
      const slot = id.x % EACH;
      const nth = d.f32(slot);
      const burst = state.$.bursts[plume];
      const t = state.$.now - burst.at;
      ordered.$[id.x] = id.x;
      let puff = Puff(HIDDEN);
      if (t >= 0 && slot < PUFFS && t * clockOf(burst.scale) <= LIFE) puff = plumed(burst.origin, burst.scale, (nth + 0.5) / PUFFS, t);
      if (t >= 0 && slot >= PUFFS && slot < PUFFS + RING && t <= RINGED) puff = ringed(burst.origin, burst.radius, nth - PUFFS, ground.$[plume * RING + slot - PUFFS], t);
      if (t >= 0 && slot >= PUFFS + RING && shockOf(t) < SHOCKS + 200) puff = shocked(burst.origin, burst.scale, slot - PUFFS - RING, t, plume * WAYS * STEPS);
      // A puff fades as the eye comes into it and is gone before the eye is inside it, so flying
      // through the cloud never fills the view with puffs
      const near = std.smoothstep(0.7, 1.6, std.distance(puff.position, cameras.current.$.position) / std.max(puff.size, 1e-3));
      puff.alpha *= near;
      if (puff.alpha < 0.004) puff.size = 0;
      placed.$[id.x] = Puff(puff);
      keyed.$[id.x] = std.select(d.f32(0), std.distance(puff.position, cameras.current.$.position), puff.size > 0);
    }),
  });

  /**
   * Hides each puff of a plume's mushroom and ring that a nearer puff of its mushroom covers whole
   * with its opaque core, as seen from the eye: under or inside the cloud most of it lies behind
   * the puffs nearest the eye. A puff hidden here may still be read as a cover while it is hidden,
   * which it is fit for: what covers it covers what it covers.
   */
  const hide = root.pipe(view.inject()).createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      const plume = id.y;
      if (id.x >= PUFFS + RING || plume >= PLUMES) return;
      const index = plume * EACH + id.x;
      const puff = placed.$[index];
      if (puff.size <= 0 || puff.alpha <= 0) return;
      const eye = cameras.current.$.position;
      const off = std.distance(puff.position, eye);
      if (off <= puff.size) return;
      const toward = (puff.position - eye) / off;
      const reach = std.atan(puff.size / off);
      for (let n = d.u32(0); n < PUFFS; n++) {
        const cover = placed.$[plume * EACH + n];
        if (cover.alpha < COVERS.alpha || cover.size <= 0) continue;
        const coverOff = std.distance(cover.position, eye);
        if (coverOff >= off || coverOff <= cover.size) continue;
        const apart = std.acos(std.clamp(std.dot(toward, (cover.position - eye) / coverOff), -1, 1));
        if (apart + reach <= std.atan((COVERS.core * cover.size) / coverOff)) {
          placed.$[index].alpha = 0;
          return;
        }
      }
    }),
  });

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const index = drawnOrder.$[instanceIndex];
    const puff = drawnPuffs.$[index];
    const camera = cameras.current.$;
    const corner = CORNERS.$[vertexIndex];
    if (puff.size <= 0 || puff.alpha <= 0) {
      return Corner({ position: NOWHERE, local: corner, sun: d.vec3f(), sky: d.vec3f(), normal: d.vec3f(), right: d.vec3f(), up: d.vec3f(), heat: 0, inner: 0, alpha: 0, seed: 0 });
    }
    const facing = facingFrom(camera.position, puff.position, camera.right);
    const world = puff.position + (facing.right * corner.x + facing.up * corner.y) * puff.size;
    const air = shading.settings();
    // The cap keeps the sun off the column under it as the sun climbs
    const capped = 1 - 0.65 * std.saturate(shading.towardsSun().y * 1.3) * puff.under;
    const share = shading.sunShare(shading.pointAt(puff.position, puff.normal));
    return Corner({
      position: camera.viewProjection * d.vec4f(world, 1),
      local: corner,
      sun: puff.albedo * air.sunColor * (air.sunIntensity * share * capped),
      sky: puff.albedo * environment.irradiance(puff.normal) * puff.open,
      normal: puff.normal,
      right: facing.right,
      up: facing.up,
      heat: puff.heat,
      inner: 1 - puff.open,
      alpha: puff.alpha,
      seed: d.f32(index) * 0.618,
    });
  };

  const pixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const across = std.length(corner.local);
    // Billows: a puff's lumps, larger and smaller, which round its edge and its surface
    const large = billowAt(corner.local * 1.4 + corner.seed);
    const small = billowAt(corner.local * 3.4 + corner.seed * 1.7);
    const lump = large.x;
    const billow = lump * 0.6 + small.x * 0.4;
    // How the billows rise across the puff
    const slope = large.yz * (0.6 * 1.4) + small.yz * (0.4 * 3.4);
    // A thinning puff frays: its billows eat into it, so it goes ragged and holed, not faint and round
    const thin = 1 - corner.alpha;
    const density = std.smoothstep(1, 0.72 - 0.3 * thin, across + (0.2 + 0.9 * thin) * lump + 0.35 * thin);
    if (density <= 0.002) {
      std.discard();
    }
    // Round as a ball facing the eye, bent towards where the puff faces in its plume, and bumped by its billows
    const facingEye = std.cross(corner.right, corner.up);
    const ball = corner.right * corner.local.x + corner.up * corner.local.y + facingEye * std.sqrt(std.max(1 - across * across, 0));
    const bumped = std.clamp(slope, d.vec2f(-3), d.vec2f(3)) * BUMPY;
    const normal = std.normalize(corner.normal + ball * 0.8 - corner.right * bumped.x - corner.up * bumped.y);
    // Smoke lets light wrap a little past its edge; the hollows between billows see less sky
    const sunward = std.saturate((std.dot(normal, shading.towardsSun()) + 0.2) / 1.2);
    const hollow = 0.85 + 0.15 * std.saturate(billow * 2 + 0.5);
    // Rolling fire: white hot where the plume faces the eye, cooling through orange to red on its
    // silhouette and underside, with a dull glow lingering inside it
    const facing = std.sqrt(std.max(1 - across * across, 0));
    const plumeFacing = std.saturate(std.dot(corner.normal, facingEye));
    const core = plumeFacing * plumeFacing * std.mix(0.6, 1, facing) * (1 - 0.6 * std.saturate(-normal.y)) * (0.75 + 0.5 * lump);
    const heat = std.saturate(corner.heat * (0.5 + 4.5 * core));
    const red = std.mix(d.vec3f(0.75, 0.12, 0.02), d.vec3f(1, 0.45, 0.08), std.smoothstep(0.05, 0.3, heat));
    const fire = std.mix(std.mix(red, d.vec3f(1, 0.75, 0.35), std.smoothstep(0.3, 0.6, heat)), d.vec3f(1, 0.95, 0.88), std.smoothstep(0.6, 0.9, heat));
    const glow = fire * (heat * heat * 90 + heat * 3 * (1 + 2 * corner.inner));
    const lit = corner.sun * sunward + corner.sky * hollow + glow;
    const alpha = density * corner.alpha;
    return Seen({ color: d.vec4f(lit * alpha, alpha) });
  };

  /**
   * The cores of the mushrooms' opaque puffs into depth, a little behind each puff's middle: the
   * puffs drawn after them that lie behind a core fail the depth test there before they are
   * shaded, so under the cap, where many cores overlap, few layers are shaded and blended.
   */
  const cores = passes.drawing({
    label: 'plume cores',
    Vertex: Core,
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const puff = drawnPuffs.$[std.intdiv(instanceIndex, PUFFS) * EACH + (instanceIndex % PUFFS)];
      const corner = CORNERS.$[vertexIndex];
      if (puff.size <= 0 || puff.alpha < COVERS.alpha) {
        return Core({ position: NOWHERE, local: corner });
      }
      const camera = cameras.current.$;
      const away = std.normalize(puff.position - camera.position);
      const facing = facingFrom(camera.position, puff.position, camera.right);
      const world = puff.position + away * (puff.size * 0.05) + (facing.right * corner.x + facing.up * corner.y) * (puff.size * COVERS.core);
      return Core({ position: camera.viewProjection * d.vec4f(world, 1), local: corner });
    },
    cutout: (core: d.Infer<typeof Core>) => {
      'use gpu';
      return std.dot(core.local, core.local) > 1;
    },
    // A pass with a colour target asks for a colour, which the mask keeps from it
    pixelOf: () => {
      'use gpu';
      return Seen({ color: d.vec4f() });
    },
    color: passes.shaded,
    writeMask: 0,
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, PUFFS * PLUMES),
  });

  const drawing = passes.drawing({
    label: 'plumes',
    Vertex: Corner,
    at,
    pixelOf,
    color: passes.shaded,
    flat: ['sun', 'sky', 'normal', 'right', 'up', 'heat', 'inner', 'alpha', 'seed'],
    blend: pipelines.blend.over,
    depthStencil: { depthWriteEnabled: false },
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, ALL),
  });

  return {
    cores,
    drawing,
    /** Whether a plume or its ring is in the air. */
    get shown() {
      return shown();
    },

    /**
     * Raises a plume of a blast's `scale` and its ring from the burst at `at` of a crater `radius`
     * wide, in place of the oldest. `heightAt` gives the land's height where the ring's dust
     * rises, or undefined where the land is not known.
     */
    burst(at: readonly number[], scale: number, radius: number, heightAt: (x: number, z: number) => number | undefined) {
      for (let index = 0; index < RING; index++) {
        const angle = index * GOLDEN;
        const front = DUST.ends * ((index + 0.5) / RING) * RING_FRONT.reach * radius;
        heights[next * RING + index] = heightAt(at[0]! + Math.cos(angle) * front, at[2]! + Math.sin(angle) * front) ?? -1e9;
      }
      grounds.write(Array.from(heights));
      for (let way = 0; way < WAYS; way++) {
        const angle = ((way + 0.5) * Math.PI * 2) / WAYS;
        for (let step = 0; step < STEPS; step++) ways[way * STEPS + step] = heightAt(at[0]! + Math.cos(angle) * step * STEP, at[2]! + Math.sin(angle) * step * STEP) ?? -1e9;
      }
      shockHeights.write(ways.buffer, { startOffset: next * WAYS * STEPS * 4, endOffset: (next + 1) * WAYS * STEPS * 4 });
      bursts[next] = { origin: d.vec3f(at[0]!, at[1]!, at[2]!), scale, radius, at: now };
      next = (next + 1) % PLUMES;
    },

    /** Places and orders the puffs for the frame, `dt` on from the last. */
    record(frame: Frame) {
      now += frame.dt;
      if (!shown()) return;
      state.write({ now, bursts });
      const pass = frame.encoder.beginComputePass();
      if (!baked) bake.with(pass).dispatchWorkgroups(BILLOWS / 8, BILLOWS / 8);
      baked = true;
      place.with(pass).dispatchWorkgroups(Math.ceil(ALL / 64));
      hide.with(pass).dispatchWorkgroups(Math.ceil((PUFFS + RING) / 64), PLUMES);
      sort.sort(pass);
      pass.end();
    },

    initAsync: () => Promise.all([sort.initAsync(), place.initAsync(), hide.initAsync(), bake.initAsync()]),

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

export type Plume = ReturnType<typeof create>;
