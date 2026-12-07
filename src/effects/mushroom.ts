import { shading, type Frame } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { WIND } from '../sim/air.ts';
import type { Boxes } from '../render/boxes.ts';
import { CUBE, lightWith, marchOf } from '../render/clouds.ts';
import * as listedOf from '../render/clouds/listed.ts';
import type { Row } from '../app/rows.ts';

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
const THINS = 8.2;
/** The scale a mushroom's clock runs at a second a second. */
const CLOCKED = 75;
/** The seconds the fireball takes to violently snap out, and its radius in the blast's scale. */
const FIREBALL = 0.28;
const BALL = 0.6;
/**
 * The stem stays anchored in the crater through the entire buoyant climb, then lets go of the land
 * from its foot up between `lets` and `gone` on the mushroom's clock; it flares `flares` wider at its foot.
 */
const STEM = { lets: 4.4, gone: 8.8, top: 0.34, flares: 0.52 };
/** From `drifts` on the cloud drifts downwind at `speed` of its scale for each second of its clock. */
const DRIFT = { drifts: 4.8, speed: 0.22 };
/** The volcanic charcoal-ash smoke albedo, before it whitens into high-altitude cloud between `whitens` on its clock. */
const SMOKE = d.vec3f(0.3, 0.27, 0.25);
const WHITENS = [5.5, 12.2] as const;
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
  return std.exp(-t / 2.2) * (1 - std.smoothstep(5.5, 10.5, t));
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

/** Fire's light at a `heat` from 0 to 1: white-hot core cooling through gold to molten magma embers. */
const fireOf = (heat: number) => {
  'use gpu';
  const ember = std.mix(d.vec3f(0.75, 0.14, 0.02), d.vec3f(1.0, 0.48, 0.10), std.smoothstep(0.04, 0.36, heat));
  const warm = std.mix(ember, d.vec3f(1.0, 0.80, 0.36), std.smoothstep(0.34, 0.68, heat));
  const fire = std.mix(warm, d.vec3f(1.0, 0.97, 0.90), std.smoothstep(0.68, 0.94, heat));
  return fire * (heat * heat * 64 + heat * 4.2);
};

/** Creates the mushroom: `burst` raises one, `record` heaps its cubes for the frame once `heavy` is ready, and `renderer` draws them. */
export function create(root: TgpuRoot, boxes: Boxes, heavy: Row) {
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

  /** How far inside the mushroom a point lies, in cells, its heat (.y), and whether it is the voxel condensation skirt (.z). */
  const insideAt = (at: d.v3f) => {
    'use gpu';
    const s = shape.$;
    const from = at - s.origin;
    const cap = from - s.drift;
    // The cap rolls: its lumps turn out of the tube's middle and rise as it does
    const rolls = perlin3d.sample(cap / 95 + d.vec3f(0, -s.slow * 0.26, 0));
    const boils = perlin3d.sample(cap / 40 + d.vec3f(5.1, s.slow * 0.4, 1.7));
    // A torus about the ring, filled in its middle a little lower, so the cap's top domes proudly
    let across = std.length(cap.xz) - s.ring;
    if (across < 0) across *= 0.22;
    const head = s.tube - std.length(d.vec2f(across, (cap.y - s.head) / s.flat)) + (rolls * 0.6 + boils * 0.35) * std.min(s.tube, 70);
    // The stem leans downwind with the cap, flares at its foot and lets go of the land from there up
    const along = std.saturate(from.y / std.max(s.head, 1));
    const foot = std.pow(1 - along, 4);
    const radius = s.scale * (0.21 + STEM.flares * foot) * std.smoothstep(0.15, 1.0, s.slow);
    const frayed = along - s.cut - boils * 0.08;
    const stem = std.min(std.min(radius - std.length(from.xz - s.drift.xz * along) + boils * radius * 0.3, frayed * s.head * 0.5), s.head - from.y);
    const inside = std.max(head, stem);
    // It thins cube by cube from `THINS` on, some lumps sooner than others, until none is left
    const thins = std.pow(s.aged, 1.3) * s.tube * 2.6 * (0.35 + 0.65 * (perlin3d.sample(cap / 120 + d.vec3f(9.3, 2.1, 4.4)) * 0.5 + 0.5));
    const smokeVal = inside - thins;
    const coreHeat = heatOf(s.t) * std.mix(0.55, 1, std.saturate(inside / std.max(s.tube, 1))) * (0.8 + 0.4 * boils);
    // Glowing under-cap magma convection veins and stem throat embers illuminate the rolling crown
    const underCap = std.smoothstep(s.head + s.tube * 0.25, s.head - s.tube * 0.35, cap.y) * std.smoothstep(s.head * 0.3, s.head * 0.72, cap.y);
    const veins = std.smoothstep(-0.15, 0.55, boils) * underCap * (1 - std.smoothstep(2.5, 9.5, s.t)) * 0.58;
    const throat = std.smoothstep(0.7, 0.0, along) * (1 - s.cut) * std.smoothstep(0.05, 0.6, rolls) * (1 - std.smoothstep(1.2, 4.4, s.t)) * 0.34;
    const smokeHeat = std.max(coreHeat, std.max(veins, throat));
    // Pure-voxel Wilson condensation skirt: forms at the atmospheric dew-point layer as the fireball
    // punches through it, expands with the pressure wave, and erodes away cube by cube
    const skirtLife = std.smoothstep(0.32, 0.72, s.t) * (1 - std.smoothstep(1.85, 3.3, s.t));
    let skirt = d.f32(-1e4);
    if (skirtLife > 0.01) {
      const skirtSpread = std.smoothstep(0.32, 3.2, s.t);
      const skirtR = s.scale * (0.72 + 0.48 * skirtSpread);
      const skirtY = s.scale * (0.98 + 0.18 * skirtSpread);
      const radial = std.length(cap.xz) - skirtR;
      const dy = cap.y - skirtY + std.max(radial, 0) * 0.16;
      const halfW = s.scale * (0.15 + 0.05 * skirtSpread);
      const halfH = d.f32(13);
      const ringDist = std.length(d.vec2f(radial / halfW, dy / halfH));
      skirt = (skirtLife * 1.05 - ringDist + boils * 0.42 + rolls * 0.25) * halfH;
    }
    const isSkirt = skirt > smokeVal && skirt > 0;
    return d.vec3f(std.max(smokeVal, skirt), std.select(smokeHeat, d.f32(0), isSkirt), std.select(d.f32(0), d.f32(1), isSkirt));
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
        if (found.x > 0) held = d.vec4f(1, std.saturate(found.y), found.z, 1);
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
  const place = (cell: number) => {
    'use gpu';
    return listedOf.Placed({ middle: middleOf(listIn.$[cell]) + shape.$.low, size: d.vec3f(CUBE) });
  };
  const visible = (cell: number) => {
    'use gpu';
    if (cell >= listedIn.$.count) return false;
    const packed = listIn.$[cell];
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
  };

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
  const shade = (point: shading.Point) => {
    'use gpu';
    const at = point.position - shape.$.low;
    // Each cube carries its own heat (.y) and condensation-vapor flag (.z)
    const sample = sampleAt(at - point.normal * (CUBE * 0.5));
    const smokeAlbedo = std.mix(SMOKE, d.vec3f(1), shape.$.whiten);
    const albedo = std.mix(smokeAlbedo, d.vec3f(1.04, 1.06, 1.08), sample.z);
    const lit = light(at, point.normal, point.view) * albedo;
    const air = shading.fog.$(point);
    return (lit + fireOf(sample.y)) * air.through + air.added;
  };
  const cubes = listedOf.create(root, boxes, { label: 'Mushroom', most: MOST, place, visible, shade });

  let now = 0;
  let burst: { origin: readonly number[]; scale: number; at: number } | undefined;
  /** Whether every description's list has been emptied since the last mushroom went. */
  let empty = false;

  return {
    renderer: cubes.drawing,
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
        // Every description's list, shown this frame or not, so the latch never keeps old cubes
        root.unwrap(frame.encoder).clearBuffer(root.unwrap(listed));
        cubes.clear(frame.encoder);
        empty = true;
        return;
      }
      empty = false;
      const { origin, scale } = burst!;
      const slow = t * clockOf(scale);
      const grown = 1 - (1 - Math.min(t / FIREBALL, 1)) ** 3;
      const settled = smoothstep(0.22, 1.55, slow);
      const aged = Math.min(1, Math.max(0, (slow - THINS) / (LIFE - THINS)));
      const high = scale * (0.42 + 3.65 * (1 - Math.exp(-slow / 1.85)));
      const wide = scale * (0.58 + 0.8 * (1 - Math.exp(-slow / 2.0)));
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
        head: ball * 0.58 + (high - ball * 0.58) * settled,
        ring: wide * 0.68 * (1 + 0.3 * aged) * settled,
        tube: ball + (wide * 0.31 * (1 + 0.45 * aged) - ball) * settled,
        flat: 1 + (0.72 * (1 - 0.38 * aged) - 1) * settled,
        cut: smoothstep(STEM.lets, STEM.gone, slow) * (1 - STEM.top),
        aged,
        whiten: smoothstep(WHITENS[0], WHITENS[1], slow),
      });
      root.unwrap(frame.encoder).clearBuffer(root.unwrap(counted));
      cubes.clear(frame.encoder);
      const heaping = frame.encoder.beginComputePass();
      fill.with(heaping).dispatchWorkgroups(N / 4, LAYERS / 4, N / 4);
      gather.with(heaping).dispatchWorkgroups(N / 4, LAYERS / 4, N / 4);
      heaping.end();
      root.unwrap(frame.encoder).copyBufferToBuffer(root.unwrap(counted), 0, root.unwrap(listed), 0, 4);
      const pass = frame.encoder.beginComputePass();
      cubes.cull(pass);
      pass.end();
    },

    initAsync: () => Promise.all([fill.initAsync?.(), gather.initAsync?.()]),

    destroy() {
      for (const made of [cubes, volume, list, counted, listed]) made.destroy();
    },
  };
}
