import { instances, shading, type Frame } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { WIND } from './air.ts';
import type { Boxes } from './boxes.ts';
import { CUBE, lightWith, marchOf } from './clouds.ts';
import type { Row } from './rows.ts';

/**
 * The mushroom a big charge raises, heaped from the clouds' 16-cell cubes and lit as they are: a
 * fireball of glowing cubes that cools from white through orange to the smoke's warm grey, a stem
 * that lets go of the land from its foot up, and a cap that rolls out, drifts downwind and thins
 * cube by cube, whitening into cloud as it goes. Each frame fills a volume of cubes round it from
 * its shape at that moment, on its own clock, and draws the cubes with a face open to the air.
 */

/** The volume's cubes a side and its layers, and how many of them lie under the burst. */
const N = 64;
const LAYERS = 80;
const UNDER = 2;
const DIMS = d.vec3f(N, LAYERS, N);
/**
 * The most cubes facing the air it draws: as many as any moment of its life heaps. Its shape has
 * no seed, so its cubes follow from its clock alone, and a sweep of the clock shows the most.
 */
export const MOST = 32_768;
/**
 * A mushroom's life, and when it starts to thin, on its own clock: a larger one runs slower, as
 * `clockOf` gives, so it rises and hangs as long as its size calls for.
 */
export const LIFE = 14;
const THINS = 7;
/** The scale a mushroom's clock runs at a second a second. */
const CLOCKED = 50;
/** The seconds the fireball takes to swell, and its radius in the blast's scale. */
const FIREBALL = 0.3;
const BALL = 0.52;
/**
 * The stem lets go of the land from its foot up, between `lets` and `gone` on the mushroom's
 * clock, all but its top `top` share; it flares `flares` of the scale wider at its foot.
 */
const STEM = { lets: 0.9, gone: 4.2, top: 0.4, flares: 0.4 };
/** From `drifts` on the cloud drifts downwind at `speed` of its scale for each second of its clock. */
const DRIFT = { drifts: 4.5, speed: 0.23 };
/** The smoke's warm grey, before it whitens into cloud between `whitens` on its clock. */
const SMOKE = d.vec3f(0.6, 0.54, 0.48);
const WHITENS = [3, 11] as const;
/** How far from the eye a cube is always drawn, its far side too, and how near it stops being drawn, in cells. */
const CAVE = 160;
const NEAR_CUT = 1;

/**
 * The fire's heat `t` seconds after the burst, from 1 at the burst to 0 a few seconds on. The
 * fireball glows by it and the burst's light shines by it, so the cloud never glows while nothing
 * lights the land. It runs on the CPU too.
 */
export const heatOf = (t: number) => {
  'use gpu';
  return std.exp(-t / 1.1) * (1 - std.smoothstep(3, 6, t));
};

/** How many seconds a second a mushroom of `scale` lives through: slower the larger it is. */
const clockOf = (scale: number) => 1 / Math.sqrt(scale / CLOCKED);

/** How long the mushroom of a blast of `scale` lasts, in seconds. */
export const lastsOf = (scale: number) => LIFE / clockOf(scale);

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** The mushroom's shape at a moment, worked out on the CPU, in cells from the burst. */
const Shape = d.struct({
  /** The volume's lowest corner and the burst, in the world. */
  low: d.vec3f,
  origin: d.vec3f,
  /** Where the wind has carried the cap, from the burst. */
  drift: d.vec3f,
  /** The eye, in the world. */
  eye: d.vec3f,
  /** The seconds since the burst, and the mushroom's clock then. */
  t: d.f32,
  slow: d.f32,
  scale: d.f32,
  /** The middle of the cap's tube over the burst; its ring's radius, the tube's and how flat it is. */
  head: d.f32,
  ring: d.f32,
  tube: d.f32,
  flat: d.f32,
  /** How far the stem has let go of the land, as a share of its height, and how far the cap has thinned, from 0 to 1. */
  cut: d.f32,
  aged: d.f32,
  /** How far the smoke has whitened into cloud. */
  whiten: d.f32,
});

/** Fire's light at a `heat` from 0 to 1: white hot, cooling through orange, never red. */
const fireOf = (heat: number) => {
  'use gpu';
  const warm = std.mix(d.vec3f(0.95, 0.46, 0.14), d.vec3f(1, 0.74, 0.38), std.smoothstep(0.15, 0.5, heat));
  const fire = std.mix(warm, d.vec3f(1, 0.96, 0.9), std.smoothstep(0.55, 0.9, heat));
  return fire * (heat * heat * 60 + heat * 2.5);
};

/** Creates the mushroom: `burst` raises one, `record` heaps its cubes for the frame once `heavy` is ready, and `renderer` draws them. */
export function create(root: TgpuRoot, { pool, box }: Boxes, heavy: Row) {
  const shape = root.createUniform(Shape);
  /** Each cube's share of cloud and its heat. */
  const volume = root.createTexture({ size: [N, LAYERS, N], dimension: '3d', format: 'rgba8unorm' }).$usage('storage', 'sampled');
  const volumeOut = volume.createView(d.textureStorage3d('rgba8unorm', 'write-only'));
  const volumeIn = volume.createView(d.texture3d(d.f32));
  const clamped = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const list = root.createBuffer(d.arrayOf(d.u32, MOST)).$usage('storage');
  const counted = root.createBuffer(d.atomic(d.u32)).$usage('storage');
  const listed = root.createBuffer(d.struct({ count: d.u32 })).$usage('storage');
  const listOut = list.as('mutable');
  const listIn = list.as('readonly');
  const countedOut = counted.as('mutable');
  const listedIn = listed.as('readonly');

  /** How far inside the mushroom a point lies, in cells, negative outside, and how hot it is there. */
  const insideAt = (at: d.v3f) => {
    'use gpu';
    const s = shape.$;
    const from = at - s.origin;
    const cap = from - s.drift;
    // The cap rolls: its lumps turn out of the tube's middle and rise as it does
    const rolls = perlin3d.sample(cap / 95 + d.vec3f(0, -s.slow * 0.22, 0));
    const boils = perlin3d.sample(cap / 40 + d.vec3f(5.1, s.slow * 0.35, 1.7));
    // A torus about the ring, filled in its middle a little lower, so the cap's top dips
    let across = std.length(cap.xz) - s.ring;
    if (across < 0) across *= 0.2;
    const head = s.tube - std.length(d.vec2f(across, (cap.y - s.head) / s.flat)) + (rolls * 0.6 + boils * 0.35) * std.min(s.tube, 70);
    // The stem leans downwind with the cap, flares at its foot and lets go of the land from there up
    const along = std.saturate(from.y / std.max(s.head, 1));
    const foot = std.pow(1 - along, 4);
    const radius = s.scale * (0.2 + STEM.flares * foot) * std.smoothstep(0.1, 0.9, s.slow);
    const frayed = along - s.cut - boils * 0.08;
    const stem = std.min(std.min(radius - std.length(from.xz - s.drift.xz * along) + boils * radius * 0.3, frayed * s.head * 0.5), s.head - from.y);
    const inside = std.max(head, stem);
    // It thins cube by cube from `THINS` on, some lumps sooner than others, until none is left
    const thins = std.pow(s.aged, 1.3) * s.tube * 2.6 * (0.35 + 0.65 * (perlin3d.sample(cap / 120 + d.vec3f(9.3, 2.1, 4.4)) * 0.5 + 0.5));
    const hot = heatOf(s.t) * std.mix(0.55, 1, std.saturate(inside / std.max(s.tube, 1))) * (0.8 + 0.4 * boils);
    return d.vec2f(inside - thins, hot);
  };

  /** Heaps the volume's cubes from the shape. */
  const fill = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [4, 4, 4], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N || id.y >= LAYERS || id.z >= N) return;
      const at = shape.$.low + (d.vec3f(id) + 0.5) * CUBE;
      let held = d.vec4f(0, 0, 0, 1);
      // Its outermost cubes stay empty, so the light's volume clamps to air
      if (id.x > 0 && id.z > 0 && id.y > 0 && id.x < N - 1 && id.z < N - 1 && id.y < LAYERS - 1) {
        const found = insideAt(at);
        if (found.x > 0) held = d.vec4f(1, std.saturate(found.y), 0, 1);
      }
      std.textureStore(volumeOut.$, id, held);
    }),
  });

  const heldAt = (cube: d.v3i) => {
    'use gpu';
    if (std.any(std.lt(cube, d.vec3i(0))) || std.any(std.ge(cube, d.vec3i(N, LAYERS, N)))) return d.u32(0);
    return d.u32(std.textureLoad(volumeIn.$, cube, 0).x > 0.5);
  };

  /** Lists the cubes with a face open to the air, a cube a thread. */
  const gather = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [4, 4, 4], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N || id.y >= LAYERS || id.z >= N) return;
      const cube = d.vec3i(id);
      if (heldAt(cube) === 0) return;
      // Which of its faces open onto the air: towards -x, +x, -z, +z, below and above
      const faces =
        (heldAt(cube - d.vec3i(1, 0, 0)) ^ 1) |
        ((heldAt(cube + d.vec3i(1, 0, 0)) ^ 1) << 1) |
        ((heldAt(cube - d.vec3i(0, 0, 1)) ^ 1) << 2) |
        ((heldAt(cube + d.vec3i(0, 0, 1)) ^ 1) << 3) |
        ((heldAt(cube - d.vec3i(0, 1, 0)) ^ 1) << 4) |
        ((heldAt(cube + d.vec3i(0, 1, 0)) ^ 1) << 5);
      if (faces === 0) return;
      const slot = std.atomicAdd(countedOut.$, 1);
      if (slot < MOST) listOut.$[slot] = id.x | (id.y << 6) | (id.z << 13) | (faces << 20);
    }),
  });

  /** Where a listed cube's middle lies in the volume's own cells. */
  const middleOf = (packed: number) => {
    'use gpu';
    return (d.vec3f(d.f32(packed & 63), d.f32((packed >>> 6) & 127), d.f32((packed >>> 13) & 63)) + 0.5) * CUBE;
  };
  const Mushroom = instances.define('Mushroom', {
    host: { cell: d.u32 },
    place: (cube) => {
      'use gpu';
      return instances.Placement({ rotation: d.vec4f(0, 0, 0, 1), position: middleOf(listIn.$[cube.cell]) + shape.$.low, scale: d.vec3f(CUBE) });
    },
    visible: (cube) => {
      'use gpu';
      if (cube.cell >= listedIn.$.count) return false;
      const packed = listIn.$[cube.cell];
      const toEye = shape.$.eye - shape.$.low - middleOf(packed);
      const off = std.length(std.max(std.abs(toEye) - CUBE / 2, d.vec3f(0)));
      if (off <= NEAR_CUT) return false;
      if (off < CAVE) return true;
      // Only a cube with an open face turned to the eye shows
      const faces = packed >>> 20;
      const half = CUBE / 2;
      return (
        ((faces & 1) !== 0 && toEye.x < -half) ||
        ((faces & 2) !== 0 && toEye.x > half) ||
        ((faces & 4) !== 0 && toEye.z < -half) ||
        ((faces & 8) !== 0 && toEye.z > half) ||
        ((faces & 16) !== 0 && toEye.y < -half) ||
        ((faces & 32) !== 0 && toEye.y > half)
      );
    },
  });
  const set = instances.create(root, pool, { kind: Mushroom, capacity: MOST });
  for (let cell = 0; cell < MOST; cell++) set.add(box, { cell });
  set.flush();

  /** The volume's sample at a point in its own cells, its cubes blended only near their faces, as the clouds' are. */
  const sampleAt = (at: d.v3f) => {
    'use gpu';
    const texel = at / CUBE - 0.5;
    const whole = std.floor(texel);
    const blend = std.smoothstep(d.vec3f(0.125), d.vec3f(0.875), texel - whole);
    return std.textureSampleLevel(volumeIn.$, clamped.$, (whole + 0.5 + blend) / DIMS, 0);
  };
  const densityAt = (at: d.v3f) => {
    'use gpu';
    return sampleAt(at).x;
  };
  const ceiling = (LAYERS - 0.5) * CUBE;
  const bottom = 0.5 * CUBE;
  const sunMarch = marchOf(10, densityAt, ceiling, bottom);
  const light = lightWith(
    densityAt,
    (from, sun) => {
      'use gpu';
      return sunMarch(from, sun, d.f32(1e6));
    },
    marchOf(6, densityAt, ceiling, bottom),
    (at) => {
      'use gpu';
      // The sky lights the cap's top fully, its underside and the stem less
      const s = shape.$;
      return std.saturate((at.y + s.low.y - s.origin.y - s.head + s.tube) / (2 * s.tube));
    },
    () => {
      'use gpu';
      return d.vec3f(shading.settings().sunColor);
    },
  );
  const shade = (_material: shading.Material, point: shading.Point) => {
    'use gpu';
    const at = point.position - shape.$.low;
    const lit = light(at, point.normal, point.view) * std.mix(SMOKE, d.vec3f(1), shape.$.whiten);
    // Each cube glows with its own heat
    const heat = sampleAt(at - point.normal * (CUBE * 0.5)).y;
    const air = shading.fog.$(point);
    return (lit + fireOf(heat)) * air.through + air.added;
  };
  const renderer = set.renderer({ shade, specularAntialiasing: false, cull: true });

  let now = 0;
  let burst: { origin: readonly number[]; scale: number; at: number } | undefined;
  /** Whether the renderer has culled every cube since the last mushroom went. */
  let empty = false;

  return {
    renderer,
    /** How many cubes with a face open to the air the last heap found, past `MOST` too, for tests. */
    listed,

    /** The seconds since the last burst, while its mushroom stands. */
    get age() {
      return burst && now - burst.at <= lastsOf(burst.scale) ? now - burst.at : undefined;
    },

    /** Raises a mushroom of a blast's `scale` from the burst at `at`, in place of any before it. */
    burst(at: readonly number[], scale: number) {
      burst = { origin: [at[0]!, at[1]!, at[2]!], scale, at: now };
    },

    /** Heaps the mushroom's cubes for the frame, `dt` on from the last, seen from `eye`. */
    record(frame: Frame, eye: readonly number[]) {
      now += frame.dt;
      const t = burst ? now - burst.at : -1;
      const alive = heavy.ready && burst !== undefined && t >= 0 && t <= lastsOf(burst.scale);
      if (!alive) {
        if (empty) return;
        root.unwrap(frame.encoder).clearBuffer(root.unwrap(listed));
        set.flush();
        const pass = frame.encoder.beginComputePass();
        renderer.cull(pass);
        pass.end();
        empty = true;
        return;
      }
      empty = false;
      const { origin, scale } = burst!;
      const slow = t * clockOf(scale);
      const grown = 1 - (1 - Math.min(t / FIREBALL, 1)) ** 3;
      const settled = smoothstep(FIREBALL, 1.8, slow);
      const aged = Math.min(1, Math.max(0, (slow - THINS) / (LIFE - THINS)));
      const high = scale * (0.3 + 4 * (1 - Math.exp(-slow / 3.2)));
      const wide = scale * (0.5 + 0.75 * (1 - Math.exp(-slow / 2.8)));
      const ball = scale * BALL * grown;
      const drifted = Math.max(slow - DRIFT.drifts, 0);
      const away = ((drifted * drifted) / (drifted + 2)) * scale * DRIFT.speed;
      const drift = [WIND[0] * away, 0, WIND[1] * away] as const;
      shape.write({
        low: d.vec3f(origin[0]! + drift[0] - (N / 2) * CUBE, origin[1]! - UNDER * CUBE, origin[2]! + drift[2] - (N / 2) * CUBE),
        origin: d.vec3f(origin[0]!, origin[1]!, origin[2]!),
        drift: d.vec3f(...drift),
        eye: d.vec3f(eye[0]!, eye[1]!, eye[2]!),
        t,
        slow,
        scale,
        head: ball * 0.45 + (high - ball * 0.45) * settled,
        ring: wide * 0.66 * (1 + 0.35 * aged) * settled,
        tube: ball + (wide * 0.3 * (1 + 0.6 * aged) - ball) * settled,
        flat: 1 + (0.75 * (1 - 0.45 * aged) - 1) * settled,
        cut: smoothstep(STEM.lets, STEM.gone, slow) * (1 - STEM.top),
        aged,
        whiten: smoothstep(WHITENS[0], WHITENS[1], slow),
      });
      root.unwrap(frame.encoder).clearBuffer(root.unwrap(counted));
      const heaping = frame.encoder.beginComputePass();
      fill.with(heaping).dispatchWorkgroups(N / 4, LAYERS / 4, N / 4);
      gather.with(heaping).dispatchWorkgroups(N / 4, LAYERS / 4, N / 4);
      heaping.end();
      root.unwrap(frame.encoder).copyBufferToBuffer(root.unwrap(counted), 0, root.unwrap(listed), 0, 4);
      set.flush();
      const pass = frame.encoder.beginComputePass();
      renderer.cull(pass);
      pass.end();
    },

    initAsync: () => Promise.all([fill.initAsync?.(), gather.initAsync?.()]),

    destroy() {
      set.destroy();
      volume.destroy();
      list.destroy();
      counted.destroy();
      listed.destroy();
    },
  };
}
