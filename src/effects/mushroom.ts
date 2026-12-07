import { shading, type Frame } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { WIND } from '../sim/air.ts';
import type { Boxes } from '../render/boxes.ts';
import { CUBE, lightWith, marchOf } from '../render/clouds.ts';
import * as listedOf from '../render/clouds/listed.ts';
import type { Row } from '../app/rows.ts';

// A big charge's mushroom cloud built from the clouds' 16-cell cubes and lit like them. Each frame
// refills a cube volume from the CPU-computed shape and draws only cubes with a face open to the air

/** Volume size in cubes, with `UNDER` layers below the burst */
const N = 64;
const LAYERS = 80;
const UNDER = 2;
const DIMS = d.vec3f(N, LAYERS, N);
/** Peak open-faced cube count over a lifetime; the shape is unseeded, so a sweep of the clock finds it */
export const MOST = 32_768;
/** Lifetime and thinning start on the mushroom's own clock, which `clockOf` slows for larger blasts */
export const LIFE = 14;
const THINS = 8.2;
/** Blast scale at which the mushroom clock runs in real time */
const CLOCKED = 75;
/** Fireball expansion time in seconds and radius as a fraction of blast scale */
const FIREBALL = 0.28;
const BALL = 0.6;
/** The stem stays anchored through the climb, then detaches from its foot up between `lets` and `gone` */
const STEM = { lets: 4.4, gone: 8.8, top: 0.34, flares: 0.52 };
/** Downwind drift from clock time `drifts`, in blast scale per clock second */
const DRIFT = { drifts: 4.8, speed: 0.22 };
/** Smoke albedo, whitening into cloud over the `WHITENS` clock range */
const SMOKE = d.vec3f(0.3, 0.27, 0.25);
const WHITENS = [5.5, 12.2] as const;
/** Within `CAVE` cells every listed cube draws, including back faces; within `NEAR_CUT` none do */
const CAVE = 160;
const NEAR_CUT = 1;

/** Shared by the fireball glow and the burst light (also on the CPU) so the cloud never glows unlit */
export const heatOf = (t: number) => {
  'use gpu';
  return std.exp(-t / 2.2) * (1 - std.smoothstep(5.5, 10.5, t));
};

/** Mushroom clock seconds per real second, slower for larger blasts */
const clockOf = (scale: number) => 1 / Math.sqrt(scale / CLOCKED);

export const lastsOf = (scale: number) => LIFE / clockOf(scale);

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** Computed on the CPU each frame, in cells relative to the burst unless noted */
const Shape = d.struct({
  /** World-space volume corner and burst */
  low: d.vec3f,
  origin: d.vec3f,
  drift: d.vec3f,
  eye: d.vec3f,
  /** Real seconds since the burst, and the mushroom clock */
  t: d.f32,
  slow: d.f32,
  scale: d.f32,
  /** Cap torus centre height, ring radius, tube radius and vertical squash */
  head: d.f32,
  ring: d.f32,
  tube: d.f32,
  flat: d.f32,
  /** Detached share of the stem height, and cap thinning from 0 to 1 */
  cut: d.f32,
  aged: d.f32,
  whiten: d.f32,
});

/** White hot at full heat, cooling through gold to deep red embers */
const fireOf = (heat: number) => {
  'use gpu';
  const ember = std.mix(d.vec3f(0.75, 0.14, 0.02), d.vec3f(1.0, 0.48, 0.1), std.smoothstep(0.04, 0.36, heat));
  const warm = std.mix(ember, d.vec3f(1.0, 0.8, 0.36), std.smoothstep(0.34, 0.68, heat));
  const fire = std.mix(warm, d.vec3f(1.0, 0.97, 0.9), std.smoothstep(0.68, 0.94, heat));
  return fire * (heat * heat * 64 + heat * 4.2);
};

export function create(root: TgpuRoot, boxes: Boxes, heavy: Row) {
  const shape = root.createUniform(Shape);
  /** Per cube: occupancy, heat and the condensation skirt flag */
  const volume = root.createTexture({ size: [N, LAYERS, N], dimension: '3d', format: 'rgba8unorm' }).$usage('storage', 'sampled');
  const volumeOut = volume.createView(d.textureStorage3d('rgba8unorm', 'write-only'));
  const volumeIn = volume.createView(d.texture3d(d.f32));
  const clamped = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const list = root.createBuffer(d.arrayOf(d.u32, MOST)).$usage('storage');
  const counted = root.createBuffer(d.atomic(d.u32)).$usage('storage');
  const listed = root.createBuffer(d.u32).$usage('storage');
  const listOut = list.as('mutable');
  const listIn = list.as('readonly');
  const countedOut = counted.as('mutable');
  const listedIn = listed.as('readonly');

  /** Signed depth inside in cells (x), heat (y) and condensation skirt flag (z) */
  const insideAt = (at: d.v3f) => {
    'use gpu';
    const s = shape.$;
    const from = at - s.origin;
    const cap = from - s.drift;
    // Cap lumps roll out of the tube's middle as it rises
    const rolls = perlin3d.sample(cap / 95 + d.vec3f(0, -s.slow * 0.26, 0));
    const boils = perlin3d.sample(cap / 40 + d.vec3f(5.1, s.slow * 0.4, 1.7));
    // A torus with a squashed, slightly lower fill inside the ring so the cap's top domes
    let across = std.length(cap.xz) - s.ring;
    if (across < 0) across *= 0.22;
    const head = s.tube - std.length(d.vec2f(across, (cap.y - s.head) / s.flat)) + (rolls * 0.6 + boils * 0.35) * std.min(s.tube, 70);
    // The stem leans downwind with the cap, flares at its foot and detaches from the foot up
    const along = std.saturate(from.y / std.max(s.head, 1));
    const foot = std.pow(1 - along, 4);
    const radius = s.scale * (0.21 + STEM.flares * foot) * std.smoothstep(0.15, 1.0, s.slow);
    const frayed = along - s.cut - boils * 0.08;
    const stem = std.min(
      std.min(radius - std.length(from.xz - s.drift.xz * along) + boils * radius * 0.3, frayed * s.head * 0.5),
      s.head - from.y,
    );
    const inside = std.max(head, stem);
    // Thins cube by cube from `THINS`, some lumps sooner than others
    const thins = std.pow(s.aged, 1.3) * s.tube * 2.6 * (0.35 + 0.65 * (perlin3d.sample(cap / 120 + d.vec3f(9.3, 2.1, 4.4)) * 0.5 + 0.5));
    const smokeVal = inside - thins;
    const coreHeat = heatOf(s.t) * std.mix(0.55, 1, std.saturate(inside / std.max(s.tube, 1))) * (0.8 + 0.4 * boils);
    // Glowing veins under the cap and embers in the stem's throat
    const underCap =
      std.smoothstep(s.head + s.tube * 0.25, s.head - s.tube * 0.35, cap.y) * std.smoothstep(s.head * 0.3, s.head * 0.72, cap.y);
    const veins = std.smoothstep(-0.15, 0.55, boils) * underCap * (1 - std.smoothstep(2.5, 9.5, s.t)) * 0.58;
    const throat =
      std.smoothstep(0.7, 0.0, along) * (1 - s.cut) * std.smoothstep(0.05, 0.6, rolls) * (1 - std.smoothstep(1.2, 4.4, s.t)) * 0.34;
    const smokeHeat = std.max(coreHeat, std.max(veins, throat));
    // Wilson condensation skirt: forms as the fireball punches through, expands with the pressure
    // wave and erodes cube by cube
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
    return d.vec3f(std.max(smokeVal, skirt), std.select(smokeHeat, 0, isSkirt), d.f32(isSkirt));
  };

  const fill = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [4, 4, 4], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N || id.y >= LAYERS || id.z >= N) return;
      const at = shape.$.low + (d.vec3f(id) + 0.5) * CUBE;
      let held = d.vec4f(0, 0, 0, 1);
      // Keep the border empty so lighting samples clamp to air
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

  /** Lists cubes with at least one face open to the air */
  const gather = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [4, 4, 4], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N || id.y >= LAYERS || id.z >= N) return;
      const cube = d.vec3i(id);
      if (heldAt(cube) === 0) return;
      // Open-face bits: -x, +x, -z, +z, -y, +y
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

  /** Volume-local centre of a packed cube */
  const middleOf = (packed: number) => {
    'use gpu';
    return (d.vec3f(packed & 63, (packed >>> 6) & 127, (packed >>> 13) & 63) + 0.5) * CUBE;
  };
  const place = (cell: number) => {
    'use gpu';
    return listedOf.Placed({ middle: middleOf(listIn.$[cell]) + shape.$.low, size: d.vec3f(CUBE) });
  };
  const visible = (cell: number) => {
    'use gpu';
    if (cell >= listedIn.$) return false;
    const packed = listIn.$[cell];
    const toEye = shape.$.eye - shape.$.low - middleOf(packed);
    const off = std.length(std.max(std.abs(toEye) - CUBE / 2, d.vec3f(0)));
    if (off <= NEAR_CUT) return false;
    if (off < CAVE) return true;
    // Beyond `CAVE`, draw only cubes with an open face turned to the eye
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

  /** Blends cubes only near their faces, matching the clouds */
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
      // Sky light falls off from the cap's top towards its underside and the stem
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
    // Sample half a cube inward for heat (y) and the skirt flag (z)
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
  /** Whether every list has been cleared since the last mushroom ended */
  let empty = false;

  return {
    renderer: cubes.drawing,
    /** Open-faced cube count from the last heap, possibly past `MOST`, for tests */
    listed,

    /** Seconds since the last burst while its mushroom stands */
    get age() {
      return burst && now - burst.at <= lastsOf(burst.scale) ? now - burst.at : undefined;
    },

    /** Replaces any standing mushroom */
    burst(at: readonly number[], scale: number) {
      burst = { origin: [at[0]!, at[1]!, at[2]!], scale, at: now };
    },

    record(frame: Frame, eye: readonly number[]) {
      now += frame.dt;
      const t = burst ? now - burst.at : -1;
      const alive = heavy.ready && burst !== undefined && t >= 0 && t <= lastsOf(burst.scale);
      if (!alive) {
        if (empty) return;
        // Clear every list, drawn this frame or not, so the latch never keeps stale cubes
        listed.clear(frame.encoder);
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
        low: [origin[0]! + drift[0] - (N / 2) * CUBE, origin[1]! - UNDER * CUBE, origin[2]! + drift[2] - (N / 2) * CUBE],
        origin: [origin[0]!, origin[1]!, origin[2]!],
        drift,
        eye: [eye[0]!, eye[1]!, eye[2]!],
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
      counted.clear(frame.encoder);
      cubes.clear(frame.encoder);
      const heaping = frame.encoder.beginComputePass();
      fill.with(heaping).dispatchWorkgroups(N / 4, LAYERS / 4, N / 4);
      gather.with(heaping).dispatchWorkgroups(N / 4, LAYERS / 4, N / 4);
      heaping.end();
      listed.copyFrom(counted, frame.encoder);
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
