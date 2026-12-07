import { environment, shading, type Frame } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Row } from '../app/rows.ts';
import type { Boxes } from '../render/boxes.ts';
import * as listedOf from '../render/clouds/listed.ts';

/**
 * The voxel base-surge collar (`128 × 4`) and continuous supersonic shockwave wall (`128 × 7`)
 * raised by a big charge, heaped from axis-aligned world-grid voxel cubes matching the mushroom
 * cloud and sky clouds — shaded with soft volumetric height gradients, wrapped sun scattering,
 * Henyey–Greenstein silver lining, cool sky-filled shadow undersides, and inner fireball heat.
 */

const WAYS = 192;
const RING_ROWS = 4;
const RING = WAYS * RING_ROWS; // 768
const FRONT_ROWS = 7;
const FRONT = WAYS * FRONT_ROWS; // 1344
const EACH = RING + FRONT; // 2112
const RING_STEPS = 16;
const RING_FAN_REACH = 6.5;
const STEPS = 48;
const STEP = 125;
const PLUMES = 2;
const ALL = EACH * PLUMES;

const RINGED = 9.5;
const CLEARS = [5.2, 9.2] as const;
const RING_FRONT = { reach: 6.2, slows: 0.85 };
const SHOCK = { sound: 340, burst: 900, slows: 0.72 };
export const SHOCKS = STEPS * STEP;

const RING_TRAIL = tgpu.const(d.arrayOf(d.f32, RING_ROWS), [0, 0.42, 0.86, 1.28]);
const RING_HEIGHT = tgpu.const(d.arrayOf(d.f32, RING_ROWS), [0.65, 1.05, 1.32, 0.88]);
const SHOCK_HEIGHT = tgpu.const(d.arrayOf(d.f32, FRONT_ROWS), [0.76, 1.16, 1.38, 1.22, 0.96, 0.72, 0.48]);

const SURGE_DARK = d.vec3f(0.38, 0.35, 0.34);
const SURGE_WARM = d.vec3f(0.58, 0.52, 0.45);
const SHOCK_LEAD = d.vec3f(0.90, 0.89, 0.86);
const SHOCK_TRAIL = d.vec3f(0.66, 0.60, 0.53);
const WARM_SUN = d.vec3f(1.3, 0.92, 0.56);

/** Distance a big charge's shock front has run `t` seconds after detonation, in cells. Runs on CPU too. */
export const shockOf = (t: number) => {
  'use gpu';
  return SHOCK.sound * t + SHOCK.burst * (1 - std.exp(-t / SHOCK.slows));
};

/** How strongly a shock front `reach` cells out shows, from 0 to 1. Runs on CPU too. */
export const shockStrength = (reach: number, scale: number) => {
  'use gpu';
  return (std.smoothstep(scale * 0.7, scale * 1.9, reach) * (1 - reach / SHOCKS)) / (1 + reach / 1500);
};

/** How long a blast's base-surge and shockwave cubes last, in seconds. */
export const lastsOf = () => Math.max(RINGED, (SHOCKS + 200 - SHOCK.burst) / SHOCK.sound);

const Cube = d.struct({
  position: d.vec3f,
  heat: d.f32,
  size: d.vec3f,
  ground: d.f32,
  tint: d.vec3f,
  pad: d.f32,
});
const HIDDEN = Cube({ position: d.vec3f(), heat: 0, size: d.vec3f(), ground: 0, tint: d.vec3f(), pad: 0 });
const Burst = d.struct({ origin: d.vec3f, scale: d.f32, radius: d.f32, at: d.f32 });
const Plumes = d.struct({ now: d.f32, bursts: d.arrayOf(Burst, PLUMES) });

const lobe = (cosine: number, g: number) => {
  'use gpu';
  return (1 - g * g) / std.pow(1 + g * g - 2 * g * cosine, 1.5);
};

const surgeFire = (heat: number) => {
  'use gpu';
  const ember = std.mix(d.vec3f(0.75, 0.14, 0.02), d.vec3f(1.0, 0.48, 0.10), std.smoothstep(0.05, 0.36, heat));
  const warm = std.mix(ember, d.vec3f(1.0, 0.80, 0.36), std.smoothstep(0.34, 0.68, heat));
  const hot = std.mix(warm, d.vec3f(1.0, 0.97, 0.90), std.smoothstep(0.68, 0.94, heat));
  const g = std.smoothstep(0.08, 0.95, heat);
  return hot * (g * g * 14 + g * 0.8);
};

/**
 * Creates the big charges' axis-aligned voxel plumes (crater base-surge collar + continuous
 * shockwave wall) shaded like Miplands' clouds and mushroom.
 */
export function create(root: TgpuRoot, boxes: Boxes, heavy: Row) {
  const state = root.createUniform(Plumes);
  const cubesBuf = root.createBuffer(d.arrayOf(Cube, ALL)).$usage('storage');
  const ringHeights = root.createBuffer(d.arrayOf(d.f32, WAYS * RING_STEPS * PLUMES)).$usage('storage');
  const shockHeights = root.createBuffer(d.arrayOf(d.f32, WAYS * STEPS * PLUMES)).$usage('storage');
  const placed = cubesBuf.as('mutable');
  const cubesIn = cubesBuf.as('readonly');
  const ringGround = ringHeights.as('readonly');
  const shockGround = shockHeights.as('readonly');

  const bursts = Array.from({ length: PLUMES }, () => ({ origin: d.vec3f(), scale: 1, radius: 0, at: -1e9 }));
  const ringFan = new Float32Array(WAYS * RING_STEPS);
  const shockFan = new Float32Array(WAYS * STEPS);
  let now = 0;
  let next = 0;
  let empty = false;
  const shown = () => bursts.some((burst) => now - burst.at <= lastsOf());

  const sampleRingGround = (tableStart: number, way: number, along: number) => {
    'use gpu';
    const clamped = std.clamp(along, 0, RING_STEPS - 1.001);
    const step = std.min(d.u32(clamped), RING_STEPS - 2);
    const a = ringGround.$[tableStart + way * RING_STEPS + step];
    const b = ringGround.$[tableStart + way * RING_STEPS + step + 1];
    if (a < -1000 && b < -1000) return d.f32(-1e9);
    if (a < -1000) return b;
    if (b < -1000) return a;
    return std.mix(a, b, std.fract(clamped));
  };

  const sampleShockGround = (tableStart: number, way: number, along: number) => {
    'use gpu';
    const clamped = std.clamp(along, 0, STEPS - 1.001);
    const step = std.min(d.u32(clamped), STEPS - 2);
    const a = shockGround.$[tableStart + way * STEPS + step];
    const b = shockGround.$[tableStart + way * STEPS + step + 1];
    if (a < -1000 && b < -1000) return d.f32(-1e9);
    if (a < -1000) return b;
    if (b < -1000) return a;
    return std.mix(a, b, std.fract(clamped));
  };

  const ringed = (origin: d.v3f, radius: number, slot: number, t: number, tableStart: number) => {
    'use gpu';
    const way = slot % WAYS;
    const row = std.intdiv(slot, WAYS);
    randf.seed(d.f32(slot) * 0.731 + 0.37);
    const maxReach = RING_FRONT.reach * radius;
    const outerReach = maxReach * (1 - std.exp(-t / RING_FRONT.slows));
    const depthScale = std.max(0.32 * radius, 0.045 * outerReach);
    const reach = outerReach - RING_TRAIL.$[row] * depthScale;
    if (reach <= 0.1) return Cube(HIDDEN);

    const stagger = std.select(d.f32(0), d.f32(0.5), (row & 1) === 1);
    const angle = (d.f32(way) + stagger + (randf.sample() * 2 - 1) * 0.1) * (6.2831853 / WAYS);
    const out = d.vec3f(std.cos(angle), 0, std.sin(angle));

    const along = (reach / (RING_FAN_REACH * radius)) * (RING_STEPS - 1);
    const g0 = sampleRingGround(tableStart, way, along);
    const g1 = sampleRingGround(tableStart, (way + 1) % WAYS, along);
    let g = g0;
    if (stagger > 0.25) {
      if (g0 < -1000) g = g1;
      else if (g1 >= -1000) g = (g0 + g1) * 0.5;
    }
    if (g < -1000) return Cube(HIDDEN);

    const grow = std.smoothstep(0, 0.16, t) * std.smoothstep(0, depthScale * 0.35, reach);
    const clear = 1 - std.smoothstep(CLEARS[0] - d.f32(row) * 0.35, CLEARS[1] - d.f32(row) * 0.35, t);
    const env = grow * clear;
    if (env <= 0.02) return Cube(HIDDEN);

    const arcW = (6.2831853 * reach) / WAYS;
    const h = RING_HEIGHT.$[row] * depthScale * (0.72 + 0.56 * randf.sample()) * env;
    if (h < 0.35) return Cube(HIDDEN);
    const rawSpan = std.max(1.32 * arcW, 0.95 * depthScale) * (0.88 + 0.24 * randf.sample()) * std.smoothstep(0, 0.22, env);
    const span = std.min(rawSpan, std.max(h * 1.55, arcW * 1.35));

    const pos = d.vec3f(origin.x, g + h * (0.34 + 0.14 * randf.sample()), origin.z) + out * reach;
    const tint = std.mix(SURGE_DARK, SURGE_WARM, randf.sample());
    const fireEnv = 1 - std.smoothstep(0.35, 3.6, t);
    const heat = fireEnv * (1 - std.smoothstep(0.15, 0.55, reach / std.max(maxReach, 1))) * 0.85;
    return Cube({ position: pos, heat, size: d.vec3f(span, h, span), ground: g, tint, pad: 0 });
  };

  const shocked = (origin: d.v3f, scale: number, slot: number, t: number, tableStart: number) => {
    'use gpu';
    const way = slot % WAYS;
    const row = std.intdiv(slot, WAYS);
    randf.seed(d.f32(slot) * 0.517 + 0.71);
    const front = shockOf(t);
    const wide = 16 + 0.015 * front;
    const reach = front - d.f32(row) * 0.68 * wide;
    const strength = shockStrength(reach, scale);
    if (strength <= 0.015 || reach <= 0) return Cube(HIDDEN);

    const rowCut = d.f32(row) * 0.035;
    const rowStrength = std.saturate((strength - rowCut) / std.max(1 - rowCut, 0.1));
    if (rowStrength <= 0.01) return Cube(HIDDEN);

    const stagger = std.select(d.f32(0), d.f32(0.5), (row & 1) === 1);
    const angle = (d.f32(way) + stagger + (randf.sample() * 2 - 1) * 0.08) * (6.2831853 / WAYS);
    const out = d.vec3f(std.cos(angle), 0, std.sin(angle));

    const along = reach / STEP;
    const g0 = sampleShockGround(tableStart, way, along);
    const g1 = sampleShockGround(tableStart, (way + 1) % WAYS, along);
    let g = g0;
    if (stagger > 0.25) {
      if (g0 < -1000) g = g1;
      else if (g1 >= -1000) g = (g0 + g1) * 0.5;
    }
    if (g < -1000) return Cube(HIDDEN);

    const leadArc = 1.28 * ((6.2831853 * reach) / WAYS);
    const h = SHOCK_HEIGHT.$[row] * wide * std.sqrt(rowStrength) * (0.72 + 0.58 * randf.sample());
    if (h < 0.8) return Cube(HIDDEN);
    const rawSpan = std.max(std.select(leadArc * (0.88 + 0.24 * randf.sample()) * std.smoothstep(0, 0.12, rowStrength), leadArc, row === 0), wide * 0.95);
    const span = std.min(rawSpan, std.max(h * 1.55, leadArc * 1.05));

    const pos = d.vec3f(origin.x, g + h * (0.32 + 0.18 * randf.sample()), origin.z) + out * reach;
    const tint = std.mix(SHOCK_LEAD, SHOCK_TRAIL, d.f32(row) / (FRONT_ROWS - 1));
    return Cube({ position: pos, heat: 0, size: d.vec3f(span, h, span), ground: g, tint, pad: 0 });
  };

  const place = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const plume = std.intdiv(id.x, EACH);
      const slot = id.x % EACH;
      const burst = state.$.bursts[plume];
      const t = state.$.now - burst.at;
      let cube = Cube(HIDDEN);
      if (t >= 0 && slot < RING && t <= RINGED) cube = ringed(burst.origin, burst.radius, slot, t, plume * WAYS * RING_STEPS);
      else if (t >= 0 && slot >= RING && shockOf(t) < SHOCKS + 200) cube = shocked(burst.origin, burst.scale, slot - RING, t, plume * WAYS * STEPS);
      placed.$[id.x] = Cube(cube);
    }),
  });

  const cubes = listedOf.create(root, boxes, {
    label: 'Plume',
    most: ALL,
    place: (i) => {
      'use gpu';
      const c = cubesIn.$[i];
      return listedOf.Placed({ middle: d.vec3f(c.position), size: d.vec3f(c.size) });
    },
    floorOf: (i) => {
      'use gpu';
      return d.f32(i);
    },
    visible: (i) => {
      'use gpu';
      return cubesIn.$[i].size.y > 0.05;
    },
    shade: (point) => {
      'use gpu';
      const c = cubesIn.$[d.u32(std.round(listedOf.heap.$.x))];
      const air = shading.settings();
      const sun = shading.towardsSun();
      const share = shading.sunShare(point);
      // Soft cloud-style volumetric shading: height gradient in the wave + wrapped sun + forward scatter + sky fill
      const high = std.saturate((point.position.y - c.ground) / std.max(c.size.y * 0.9, 1));
      const wrap = std.saturate((std.dot(point.normal, sun) + 0.55) / 1.55);
      const through = std.mix(0.28, 1.0, wrap * (0.55 + 0.45 * high));
      const cosine = std.dot(std.neg(point.view), sun);
      const phase = std.mix(1, lobe(cosine, 0.5), 0.32);
      const low = std.saturate(1 - sun.y * 1.6);
      const warmth = std.mix(d.vec3f(1), WARM_SUN, low * through);
      const sunlit = air.sunColor * warmth * (air.sunIntensity * share * through * phase * 0.42);
      const skyUp = environment.irradiance(d.vec3f(0, 1, 0)) * std.mix(0.52, 1.0, std.sqrt(high));
      const groundDown = environment.irradiance(d.vec3f(0, -1, 0)) * ((1 - high) * 0.35);
      const skyFill = std.mix(1.3, 0.55, through);
      const lit = (sunlit + (skyUp + groundDown) * skyFill) * c.tint;
      const glow = surgeFire(c.heat * (1 - high * 0.5));
      const fog = shading.fog.$(point);
      return (lit + glow) * fog.through + fog.added;
    },
  });

  return {
    renderer: cubes.drawing,

    burst(at: readonly number[], scale: number, radius: number, heightAt: (x: number, z: number) => number | undefined) {
      const ringStep = (RING_FAN_REACH * radius) / (RING_STEPS - 1);
      for (let way = 0; way < WAYS; way++) {
        const angle = ((way + 0.5) * Math.PI * 2) / WAYS;
        const cx = Math.cos(angle);
        const cz = Math.sin(angle);
        for (let step = 0; step < RING_STEPS; step++) {
          ringFan[way * RING_STEPS + step] = heightAt(at[0]! + cx * step * ringStep, at[2]! + cz * step * ringStep) ?? -1e9;
        }
        for (let step = 0; step < STEPS; step++) {
          shockFan[way * STEPS + step] = heightAt(at[0]! + cx * step * STEP, at[2]! + cz * step * STEP) ?? -1e9;
        }
      }
      ringHeights.write(ringFan.buffer, { startOffset: next * ringFan.byteLength, endOffset: (next + 1) * ringFan.byteLength });
      shockHeights.write(shockFan.buffer, { startOffset: next * shockFan.byteLength, endOffset: (next + 1) * shockFan.byteLength });
      bursts[next] = { origin: d.vec3f(at[0]!, at[1]!, at[2]!), scale, radius, at: now };
      next = (next + 1) % PLUMES;
    },

    record(frame: Frame) {
      now += frame.dt;
      const alive = heavy.ready && shown();
      if (!alive) {
        if (empty) return;
        cubes.clear(frame.encoder);
        empty = true;
        return;
      }
      empty = false;
      state.write({ now, bursts });
      cubes.clear(frame.encoder);
      const pass = frame.encoder.beginComputePass();
      place.with(pass).dispatchWorkgroups(ALL / 64);
      cubes.cull(pass);
      pass.end();
    },

    get shown() {
      return heavy.ready && shown();
    },

    initAsync: () => Promise.all([place.initAsync(), cubes.initAsync()]),

    destroy() {
      cubes.destroy();
      cubesBuf.destroy();
      ringHeights.destroy();
      shockHeights.destroy();
    },
  };
}
