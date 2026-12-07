import { environment, shading, type Frame } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Row } from '../app/rows.ts';
import type { Boxes } from '../render/boxes.ts';
import * as listedOf from '../render/clouds/listed.ts';

/**
 * Volumetric voxel blast clouds for small charges: up to `SLOTS` (`4`) simultaneous blasts packed
 * into one `64 × 28 × 64` `rgba8unorm` 3D density+heat volume (`32 × 28 × 32` per blast), meshed
 * into crisp axis-aligned world-grid cubes via `listedOf` and shaded from their own 3D volume
 * (sun optical-depth march, powder scattering, Henyey–Greenstein silver lining, sky-filled soft
 * shadow bellies, and incandescent molten interior core) — matching Miplands' clouds and mushroom.
 */

const SLOTS = 4;
const N = 32;
const LAYERS = 28;
const ATLAS_X = N * 2;
const ATLAS_Z = N * 2;
const MOST = 16_384;
const LIFE = 2.45;
/** How dense a full voxel cube is to sunlight and edge-scatter marches. */
const SIGMA = 1.35;
/** Unified painterly ash-to-sandstone cloud palette matching Miplands' clouds without harsh two-tone seams. */
const SMOKE_ASH = d.vec3f(0.42, 0.40, 0.42);
const SMOKE_PUFF = d.vec3f(0.68, 0.63, 0.56);
const WARM_SUN = d.vec3f(1.3, 0.92, 0.56);

/**
 * Seven asymmetric puff lobes `(dirX, dirZ, spread, riseMul)` + `(radiusMul, riseOffset, delay, fireBias)`
 * rotated per blast by `seed * 2π` so every charge bursts into an organic cluster of voxel cloud puffs.
 */
const LOBE_COUNT = 7;
const LOBE_DIR = tgpu.const(d.arrayOf(d.vec4f, LOBE_COUNT), [
  d.vec4f(0.18, 0.12, 0.10, 1.12), // proud buoyant crown cap
  d.vec4f(0.86, 0.51, 0.42, 0.86), // upper right shoulder
  d.vec4f(-0.78, 0.62, 0.45, 0.74), // upper left shoulder
  d.vec4f(0.32, -0.95, 0.60, 0.46), // mid-flank tuft A
  d.vec4f(-0.94, -0.34, 0.63, 0.38), // mid-flank tuft B
  d.vec4f(0.74, -0.67, 0.70, 0.24), // low rim puff A
  d.vec4f(-0.38, 0.92, 0.68, 0.18), // low rim puff B
]);
const LOBE_SHAPE = tgpu.const(d.arrayOf(d.vec4f, LOBE_COUNT), [
  d.vec4f(0.54, 0.36, 0.0, 1.0),
  d.vec4f(0.44, 0.28, 0.04, 0.82),
  d.vec4f(0.42, 0.24, 0.07, 0.78),
  d.vec4f(0.39, 0.18, 0.06, 0.62),
  d.vec4f(0.37, 0.16, 0.09, 0.55),
  d.vec4f(0.33, 0.14, 0.10, 0.38),
  d.vec4f(0.31, 0.12, 0.12, 0.34),
]);

const BlastSlot = d.struct({
  origin: d.vec3f,
  radius: d.f32,
  age: d.f32,
  cube: d.f32,
  seed: d.f32,
  live: d.u32,
});

const State = d.struct({
  eye: d.vec3f,
  pad: d.f32,
  slots: d.arrayOf(BlastSlot, SLOTS),
});

/** Henyey–Greenstein phase lobe matching `clouds/light.ts`. */
const lobe = (cosine: number, g: number) => {
  'use gpu';
  return (1 - g * g) / std.pow(1 + g * g - 2 * g * cosine, 1.5);
};

/** Incandescent blast core colour at normalized heat `0..1` (white-gold -> amber -> ember). */
const blastFire = (heat: number) => {
  'use gpu';
  const ember = std.mix(d.vec3f(0.75, 0.14, 0.02), d.vec3f(1.0, 0.50, 0.10), std.smoothstep(0.06, 0.36, heat));
  const gold = std.mix(ember, d.vec3f(1.0, 0.82, 0.38), std.smoothstep(0.34, 0.68, heat));
  const hot = std.mix(gold, d.vec3f(1.0, 0.97, 0.90), std.smoothstep(0.68, 0.95, heat));
  const g = std.smoothstep(0.10, 0.92, heat);
  return hot * (g * g * 18 + g * 1.1);
};

/**
 * Creates the volumetric voxel blast-cloud renderer: `burst` starts one in the next ring slot,
 * `record` fills and gathers exposed surface cubes while any blast is alive, and `renderer` draws
 * them opaque at full resolution inside `aloft`.
 */
export function create(root: TgpuRoot, boxes: Boxes, heavy: Row) {
  const state = root.createUniform(State);
  /** `x`: density (0/1), `y`: molten core heat (0..1), `z`: dust-skirt share (0=soot crown, 1=earthen dust), `w`: height share in plume. */
  const volume = root.createTexture({ size: [ATLAS_X, LAYERS, ATLAS_Z], dimension: '3d', format: 'rgba8unorm' }).$usage('storage', 'sampled');
  const volumeOut = volume.createView(d.textureStorage3d('rgba8unorm', 'write-only'));
  const volumeIn = volume.createView(d.texture3d(d.f32));
  const clamped = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const list = root.createBuffer(d.arrayOf(d.u32, MOST)).$usage('storage');
  const counted = root.createBuffer(d.atomic(d.u32)).$usage('storage');
  const listed = root.createBuffer(d.struct({ count: d.u32 })).$usage('storage');
  const listOut = list.as('mutable');
  const listIn = list.as('readonly');
  const countedOut = counted.as('mutable');
  const listedOut = listed.as('mutable');
  const listedIn = listed.as('readonly');

  const slots = Array.from({ length: SLOTS }, () => ({
    origin: d.vec3f(),
    radius: 4,
    age: LIFE + 10,
    cube: 0.4,
    seed: 0,
    live: 0,
  }));
  let nextSlot = 0;
  let empty = false;
  let burstCount = 0;

  /** Evaluates the boiling multi-lobe volumetric blast field `(signedDist, heat, puffTone, heightShare)` for local offset `rel`. */
  const insideAt = (rel: d.v3f, radius: number, age: number, seed: number) => {
    'use gpu';
    const norm = age / LIFE;
    const pop = 1 - std.exp(-age / 0.13);
    const spreadEnv = 0.26 + 0.74 * (1 - std.exp(-age / 0.36)) + 0.22 * norm;
    const riseEnv = 1 - std.exp(-age / 0.78) + 0.28 * age;
    const swirl = age * 1.35;
    const nPos = rel / std.max(radius * 0.44, 0.45) + d.vec3f(seed * 7.3, -swirl, seed * 11.1);
    const boil = perlin3d.sample(nPos);
    const fine = perlin3d.sample(nPos * 2.1 + d.vec3f(4.2, -swirl * 1.25, 9.7));
    const turb = boil * 0.65 + fine * 0.35;

    const rot = seed * 6.2831853;
    const cs = std.cos(rot);
    const sn = std.sin(rot);

    let best = d.f32(-1e4);
    let fireAccum = d.f32(0);
    let puffShare = d.f32(0);
    for (let k = 0; k < LOBE_COUNT; k++) {
      const ld = LOBE_DIR.$[k];
      const ls = LOBE_SHAPE.$[k];
      const rx = ld.x * cs - ld.y * sn;
      const rz = ld.x * sn + ld.y * cs;
      const lobePop = std.smoothstep(ls.z, ls.z + 0.16, age);
      const out = ld.z * radius * spreadEnv * (0.65 + 0.35 * lobePop);
      const cy = radius * (ls.y + ld.w * 0.72 * riseEnv);
      const center = d.vec3f(rx * out, cy, rz * out);
      const r = radius * ls.x * (0.42 + 0.58 * pop + 0.16 * std.smoothstep(0.12, 0.82, norm));
      const dLobe = r - std.length(rel - center);
      if (dLobe > best) {
        best = dLobe;
        puffShare = std.saturate(1 - ls.w * 0.85);
      }
      // Early fireball peeks out dramatically across the inner & lower turbulent lobes
      const hotProx = std.saturate((dLobe + r * 0.28) / std.max(r * 0.78, 0.2));
      fireAccum = std.max(fireAccum, hotProx * ls.w);
    }

    // Bold 3D Perlin cloud billowing + crisp voxel-by-voxel breakup as the puffs drift apart
    const cloudVal = best + turb * radius * 0.46;
    const erode = std.pow(std.smoothstep(0.20, 1.0, norm), 1.32) * radius * 1.48 * (0.38 + 0.62 * (boil * 0.5 + 0.5));
    const val = cloudVal - erode;

    // Vivid blazing fireball in the first 0.48s crackling through smoke crevices, cooling cleanly to embers by 0.65s
    const fireEnv = (1 - std.smoothstep(0.06, 0.56, age)) * std.smoothstep(0, 0.025, age);
    const crackle = std.smoothstep(-0.28, 0.45, fine + 0.35 * boil);
    const coreRad = std.saturate(1 - std.length(rel - d.vec3f(0, radius * 0.45, 0)) / std.max(radius * 1.15, 0.5));
    const heat = std.saturate(fireEnv * std.mix(fireAccum * crackle, 1.15, coreRad * 0.75) * (0.72 + 0.45 * crackle));

    const toneMix = std.saturate(puffShare * 0.65 + (boil * 0.5 + 0.5) * 0.45);
    const heightShare = std.saturate((rel.y + radius * 0.25) / std.max(radius * (1.2 + 0.75 * riseEnv), 1));
    return d.vec4f(val, heat, toneMix, heightShare);
  };

  /** Fills all active blast tiles in the `64 × 28 × 64` 3D volume. */
  const fill = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [4, 4, 4], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= ATLAS_X || id.y >= LAYERS || id.z >= ATLAS_Z) return;
      const tileX = id.x >>> 5;
      const tileZ = id.z >>> 5;
      const slotIdx = tileX + tileZ * 2;
      const slot = state.$.slots[slotIdx];
      let out = d.vec4f();
      if (slot.live !== 0) {
        const lx = id.x & 31;
        const ly = id.y;
        const lz = id.z & 31;
        // Keep 1-voxel empty margin around each 32×28×32 tile so trilinear fetches never bleed across tiles
        if (lx > 0 && lx < N - 1 && ly > 0 && ly < LAYERS - 1 && lz > 0 && lz < N - 1) {
          const rel = d.vec3f(d.f32(lx) - N * 0.5 + 0.5, d.f32(ly) - 4.5, d.f32(lz) - N * 0.5 + 0.5) * slot.cube;
          const f = insideAt(rel, slot.radius, slot.age, slot.seed);
          // Smoothly taper density near the tile walls so outer puffs stay organic and never slice flat
          const edgeXZ = std.max(std.abs(d.f32(lx) - (N - 1) * 0.5), std.abs(d.f32(lz) - (N - 1) * 0.5)) / ((N - 2) * 0.5);
          const edgeY = std.max((d.f32(ly) - (LAYERS - 5)) / 4, (3 - d.f32(ly)) / 2.5);
          const keep = f.x - std.smoothstep(0.74, 0.98, std.max(edgeXZ, edgeY)) * slot.radius * 1.1;
          if (keep > 0) out = d.vec4f(1, f.y, f.z, f.w);
        }
      }
      std.textureStore(volumeOut.$, id, out);
    }),
  });

  const occAt = (p: d.v3i) => {
    'use gpu';
    if (p.x < 0 || p.x >= ATLAS_X || p.y < 0 || p.y >= LAYERS || p.z < 0 || p.z >= ATLAS_Z) return d.u32(0);
    return d.u32(std.textureLoad(volumeIn.$, p, 0).x > 0.5);
  };

  /** Gathers every filled voxel with at least one exposed face into `list`. */
  const gather = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [4, 4, 4], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= ATLAS_X || id.y >= LAYERS || id.z >= ATLAS_Z) return;
      const p = d.vec3i(id);
      if (occAt(p) === 0) return;
      const faces =
        (occAt(p - d.vec3i(1, 0, 0)) ^ 1) |
        ((occAt(p + d.vec3i(1, 0, 0)) ^ 1) << 1) |
        ((occAt(p - d.vec3i(0, 0, 1)) ^ 1) << 2) |
        ((occAt(p + d.vec3i(0, 0, 1)) ^ 1) << 3) |
        ((occAt(p - d.vec3i(0, 1, 0)) ^ 1) << 4) |
        ((occAt(p + d.vec3i(0, 1, 0)) ^ 1) << 5);
      if (faces === 0) return;
      const idx = std.atomicAdd(countedOut.$, 1);
      // Pack `(ax: 6b, ay: 5b, az: 6b, faces: 6b)` into one u32
      if (idx < MOST) listOut.$[idx] = id.x | (id.y << 6) | (id.z << 11) | (faces << 17);
    }),
  });

  const latch = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      listedOut.$.count = std.min(std.atomicLoad(countedOut.$), MOST);
    }),
  });

  const worldOf = (packed: number) => {
    'use gpu';
    const ax = packed & 63;
    const ay = (packed >>> 6) & 31;
    const az = (packed >>> 11) & 63;
    const slotIdx = (ax >>> 5) + (az >>> 5) * 2;
    const slot = state.$.slots[slotIdx];
    const lx = d.f32(ax & 31) - N * 0.5 + 0.5;
    const ly = d.f32(ay) - 4.5;
    const lz = d.f32(az & 31) - N * 0.5 + 0.5;
    return d.vec4f(slot.origin + d.vec3f(lx, ly, lz) * slot.cube, slot.cube);
  };

  /** Samples the active blast tile smoothly (edge-blended like `mushroom.ts` and `clouds.ts`) clamped inside its tile. */
  const sampleTile = (slotIdx: number, localTexel: d.v3f) => {
    'use gpu';
    const tileX = d.f32((slotIdx & 1) * N);
    const tileZ = d.f32((slotIdx >>> 1) * N);
    const clampedLocal = std.clamp(localTexel, d.vec3f(0.5), d.vec3f(N - 0.5, LAYERS - 0.5, N - 0.5));
    const tex = clampedLocal - 0.5;
    const whole = std.floor(tex);
    const blend = std.smoothstep(d.vec3f(0.125), d.vec3f(0.875), tex - whole);
    const uvw = (whole + 0.5 + blend + d.vec3f(tileX, 0, tileZ)) / d.vec3f(ATLAS_X, LAYERS, ATLAS_Z);
    return std.textureSampleLevel(volumeIn.$, clamped.$, uvw, 0);
  };

  const cubes = listedOf.create(root, boxes, {
    label: 'BlastPuffs',
    most: MOST,
    place: (i) => {
      'use gpu';
      const w = worldOf(listIn.$[i]);
      return listedOf.Placed({ middle: w.xyz, size: d.vec3f(w.w) });
    },
    floorOf: (i) => {
      'use gpu';
      const packed = listIn.$[i];
      const slotIdx = ((packed & 63) >>> 5) + (((packed >>> 11) & 63) >>> 5) * 2;
      return d.f32(slotIdx);
    },
    visible: (i) => {
      'use gpu';
      if (i >= listedIn.$.count) return false;
      const packed = listIn.$[i];
      const w = worldOf(packed);
      const toEye = state.$.eye - w.xyz;
      const dist = std.length(std.max(std.abs(toEye) - w.w * 0.5, d.vec3f()));
      if (dist <= 0.12) return false;
      if (dist < 1.2) return true;
      const faces = packed >>> 17;
      const half = w.w * 0.5;
      return (
        ((faces & 1) !== 0 && toEye.x < -half) ||
        ((faces & 2) !== 0 && toEye.x > half) ||
        ((faces & 4) !== 0 && toEye.z < -half) ||
        ((faces & 8) !== 0 && toEye.z > half) ||
        ((faces & 16) !== 0 && toEye.y < -half) ||
        ((faces & 32) !== 0 && toEye.y > half)
      );
    },
    shade: (point) => {
      'use gpu';
      const slotIdx = d.u32(std.round(listedOf.heap.$.x));
      const slot = state.$.slots[slotIdx];
      const invCube = 1 / std.max(slot.cube, 0.05);
      // Sample center of the voxel behind this face, plus volumetric coordinates in tile space
      const rel = (point.position - slot.origin) * invCube;
      const local = rel + d.vec3f(N * 0.5, 4.5, N * 0.5);
      const sample = sampleTile(slotIdx, local - point.normal * 0.45);
      const air = shading.settings();
      const sun = shading.towardsSun();
      const share = shading.sunShare(point);

      // 6-step volumetric sun march inside this blast's 3D density volume (exact cloud lighting feel!)
      let sunDepth = d.f32(0);
      let along = d.f32(0.45);
      let step = d.f32(0.65);
      for (let k = 0; k < 6; k++) {
        sunDepth += sampleTile(slotIdx, local + sun * (along + step * 0.5)).x * step;
        along += step;
        step += 0.45;
      }
      const toSun = sunDepth * SIGMA;
      const direct = std.exp(-toSun);
      // Multiple-scattering soft wrap keeps smoke billows luminous instead of harsh concrete shadows
      const through = (direct + 0.34 * std.exp(-toSun * 0.25)) / 1.34;

      // Powder density check (6 taps around surface point): thin outer tufts glow softly while inner crevices deepen
      const r = d.f32(0.9);
      const around =
        sampleTile(slotIdx, local + d.vec3f(r, 0, 0)).x +
        sampleTile(slotIdx, local - d.vec3f(r, 0, 0)).x +
        sampleTile(slotIdx, local + d.vec3f(0, r, 0)).x +
        sampleTile(slotIdx, local - d.vec3f(0, r, 0)).x +
        sampleTile(slotIdx, local + d.vec3f(0, 0, r)).x +
        sampleTile(slotIdx, local - d.vec3f(0, 0, r)).x;
      const powder = std.mix(0.76, 1.0, std.smoothstep(1.2, 3.6, around));

      // Henyey–Greenstein forward-scattering sun rim + subtle face orientation modulation
      const cosine = std.dot(std.neg(point.view), sun);
      const phase = std.mix(1, lobe(cosine, 0.52), 0.35);
      const low = std.saturate(1 - sun.y * 1.6);
      const warmth = std.mix(d.vec3f(1), WARM_SUN, low * std.exp(-toSun * 0.6));
      const faceSoft = 0.86 + 0.14 * std.saturate(std.dot(point.normal, sun) * 0.5 + 0.5);

      const sunlit = air.sunColor * warmth * (air.sunIntensity * share * through * phase * powder * faceSoft * 0.36);

      // Soft sky-filled ambient shade (cool atmospheric blue-slate in shadow, warm ground bounce underneath)
      const high = sample.w;
      const skyUp = environment.irradiance(d.vec3f(0, 1, 0));
      const groundDown = environment.irradiance(d.vec3f(0, -1, 0));
      const over = sampleTile(slotIdx, local + d.vec3f(0, 1.4, 0)).x + sampleTile(slotIdx, local + d.vec3f(0, 3.0, 0)).x;
      const skyLit = skyUp * (std.mix(0.45, 1.0, std.sqrt(high)) * std.exp(-over * 0.28));
      const groundLit = groundDown * ((1 - high) * 0.38);
      const skyFill = std.mix(1.35, 0.55, through);

      // Unified ash-to-sandstone puff albedo, lightening softly into airy mist as the puffs drift and dissolve
      const ageLighten = 0.24 * std.smoothstep(0.18, 0.95, slot.age / LIFE);
      const albedo = std.mix(SMOKE_ASH, SMOKE_PUFF, sample.z) + d.vec3f(ageLighten * 0.42);
      const lit = (sunlit + (skyLit + groundLit) * skyFill) * albedo;
      const glow = blastFire(sample.y);
      const fog = shading.fog.$(point);
      return (lit + glow) * fog.through + fog.added;
    },
  });

  const anyAlive = () => slots.some((s) => s.live !== 0 && s.age <= LIFE);

  return {
    renderer: cubes.drawing,

    /** Starts a new volumetric voxel blast cloud at `at` scaled to blast `radius`. */
    burst(at: readonly number[], radius: number) {
      const s = slots[nextSlot]!;
      s.origin.x = at[0]!;
      s.origin.y = at[1]!;
      s.origin.z = at[2]!;
      s.radius = radius;
      s.age = 0;
      s.cube = Math.max(0.24, (radius * 2.35) / N);
      s.seed = (++burstCount * 0.6180339887) % 1;
      s.live = 1;
      nextSlot = (nextSlot + 1) % SLOTS;
    },

    get active() {
      return heavy.ready && anyAlive();
    },

    record(frame: Frame, eye: readonly number[]) {
      for (const s of slots) {
        if (s.live === 0) continue;
        s.age += frame.dt;
        if (s.age > LIFE) s.live = 0;
      }
      const alive = heavy.ready && anyAlive();
      if (!alive) {
        if (empty) return;
        root.unwrap(frame.encoder).clearBuffer(root.unwrap(listed));
        cubes.clear(frame.encoder);
        empty = true;
        return;
      }
      empty = false;
      state.write({ eye: d.vec3f(eye[0]!, eye[1]!, eye[2]!), pad: 0, slots });
      const raw = root.unwrap(frame.encoder);
      raw.clearBuffer(root.unwrap(counted));
      cubes.clear(frame.encoder);
      const pass = frame.encoder.beginComputePass();
      fill.with(pass).dispatchWorkgroups(ATLAS_X / 4, LAYERS / 4, ATLAS_Z / 4);
      gather.with(pass).dispatchWorkgroups(ATLAS_X / 4, LAYERS / 4, ATLAS_Z / 4);
      latch.with(pass).dispatchWorkgroups(1);
      cubes.cull(pass);
      pass.end();
    },

    initAsync: () => Promise.all([fill.initAsync(), gather.initAsync(), latch.initAsync(), cubes.initAsync()]),

    destroy() {
      cubes.destroy();
      volume.destroy();
      list.destroy();
      counted.destroy();
      listed.destroy();
    },
  };
}
