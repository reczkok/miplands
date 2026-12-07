import { shading, type Frame, type Injectable, type lighting } from '@typegpu/kit';
import { d, std, tgpu, type StorageFlag, type TgpuBuffer, type TgpuRoot, type TgpuUniform, type UniformFlag } from 'typegpu';
import type { Weather } from '../../render/sheet.ts';
import { Kind, leafy, STOREYS, VOLUME } from '../../world/cells.ts';
import { COLORS } from '../../world/land.ts';
import { MARGIN, type Where } from './layout.ts';

/**
 * Multi-bounce coloured voxel Global Illumination:
 * - Two ping-ponged `128×128×128` `rgba16float` radiance fields locked 1:1 to the editable volume
 *   (texel `(x, z, y)`: `rgb` = radiance in Kit's linear units, `a` = air/transmissive mask).
 * - One 7-point Jacobi transport + surface injection compute kernel that bounces coloured sunlight,
 *   sky light, and torch firelight infinitely around corners and deep into caves with mathematically
 *   zero 1-block wall leaks.
 * - Zero new uniform, storage, or sampler bindings in the terrain fragment shader (`textureLoad`
 *   on the air layer touched by each face, weighted by the alpha air mask with the corner rule).
 */

/** Per-step energy retention, artistic wall reflectance, and open-plane self-bounce calibration. */
const KEPT = 1 - 1 / 384;
const WALL = 0.985;
const DARK = 0.9;
const TINT = 0.14;
export const PLANE = 0.5;
export const GAIN = 2.0;
const MOST = 64;
const LAMP_MOST = 8.5;
const LAMP_BOOST = 0.72;
const LEAF = 0.86;

const FALL = (7 / KEPT - 5 - Math.sqrt((7 / KEPT - 5) ** 2 - 4)) / 2;
const INJECT = (KEPT / 7) * PLANE * (7 / KEPT - 5 - WALL - FALL);

const smoothstepCpu = (a: number, b: number, x: number) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

const EMITS = tgpu.const(d.arrayOf(d.vec3f, COLORS.length), COLORS);
const REFLECTS = tgpu.const(
  d.arrayOf(d.vec3f, COLORS.length),
  COLORS.map((c) => {
    const luma = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
    const base = DARK + (WALL - DARK) * smoothstepCpu(0.01, 0.12, luma);
    const peak = Math.max(c.x, c.y, c.z, 1e-4);
    return d.vec3f(
      base * (1 - TINT + TINT * (c.x / peak)),
      base * (1 - TINT + TINT * (c.y / peak)),
      base * (1 - TINT + TINT * (c.z / peak)),
    );
  }),
);

const WAYS = tgpu.const(d.arrayOf(d.vec3i, 6), [
  d.vec3i(1, 0, 0),
  d.vec3i(-1, 0, 0),
  d.vec3i(0, 1, 0),
  d.vec3i(0, -1, 0),
  d.vec3i(0, 0, 1),
  d.vec3i(0, 0, -1),
]);

const TAPS = tgpu.const(d.arrayOf(d.vec3f, 4), [
  d.vec3f(0.25, 0.25, 0.25),
  d.vec3f(0.25, -0.25, -0.25),
  d.vec3f(-0.25, 0.25, -0.25),
  d.vec3f(-0.25, -0.25, 0.25),
]);

/** Per-dispatch shift in volume cells `(dx, dy, dz)` plus a flag clearing stale history on fresh start. */
const Step = d.struct({ slide: d.vec3i, fresh: d.u32 });

const spreadLayout = tgpu.bindGroupLayout({
  step: { uniform: Step },
  last: { texture: d.texture3d(d.f32) },
  next: { storageTexture: d.textureStorage3d('rgba16float', 'write-only') },
});

const airy = (kind: number) => {
  'use gpu';
  return kind === Kind.air || kind === Kind.lamp || leafy(kind);
};

export interface FieldInputs {
  readonly where: TgpuUniform<typeof Where>;
  /** Allocates full `128³` ping-pong fields when true, or `1×1×1` placeholders on phones/lean mode. */
  readonly allocated: boolean;
}

/**
 * Allocates the two ping-ponged radiance 3D textures and provides the zero-leak `bounceAt` reader
 * bound into the volume terrain fragment shader (identical shader layout whether GI is on or off).
 */
export function createFields(root: TgpuRoot, { where, allocated }: FieldInputs) {
  const size: [number, number, number] = allocated ? [VOLUME, VOLUME, STOREYS] : [1, 1, 1];
  const make = () => root.createTexture({ size, dimension: '3d', format: 'rgba16float' }).$usage('storage', 'sampled');
  const textures = [make(), make()] as const;
  const even = textures[0].createView(d.texture3d(d.f32));
  const odd = textures[1].createView(d.texture3d(d.f32));

  const fieldAt = (cell: d.v3i, from: number) => {
    'use gpu';
    if (cell.x < 0 || cell.x >= VOLUME || cell.y < 0 || cell.y >= STOREYS || cell.z < 0 || cell.z >= VOLUME) return d.vec4f();
    const texel = d.vec3i(cell.x, cell.z, cell.y);
    if (from === 1) return std.textureLoad(odd.$, texel, 0);
    return std.textureLoad(even.$, texel, 0);
  };

  /**
   * Reads smooth multi-bounce irradiance strictly from the in-plane air layer touching a face at
   * `at` with axis-aligned outward normal `facing`, weighting the 4 in-plane texels by their air
   * flag and blocking diagonal corner bleed across touching solid edges.
   */
  const bounceAt = (at: d.v3f, facing: d.v3f, from: number) => {
    'use gpu';
    const origin = d.vec3f(d.f32(where.$.levels[0].x + MARGIN), d.f32(where.$.floor), d.f32(where.$.levels[0].y + MARGIN));
    const point = at + facing * 0.5 - origin;
    const cell = d.vec3i(std.floor(point));
    const off = point - std.floor(point) - 0.5;
    const across = std.select(d.vec3i(1, 0, 0), d.vec3i(0, 1, 0), std.abs(facing.x) > 0.5);
    const along = std.select(d.vec3i(0, 0, 1), d.vec3i(0, 1, 0), std.abs(facing.z) > 0.5);
    const u = std.dot(off, d.vec3f(across));
    const v = std.dot(off, d.vec3f(along));
    const aside = across * std.select(d.i32(-1), d.i32(1), u >= 0);
    const ahead = along * std.select(d.i32(-1), d.i32(1), v >= 0);
    const a = fieldAt(cell, from);
    const b = fieldAt(cell + aside, from);
    const c = fieldAt(cell + ahead, from);
    const e = fieldAt(cell + aside + ahead, from);
    const wu = std.abs(u);
    const wv = std.abs(v);
    const wa = (1 - wu) * (1 - wv) * a.w;
    const wb = wu * (1 - wv) * b.w;
    const wc = (1 - wu) * wv * c.w;
    const we = wu * wv * e.w * std.max(b.w, c.w);
    return (a.xyz * wa + b.xyz * wb + c.xyz * wc + e.xyz * we) / std.max(wa + wb + wc + we, 1e-4);
  };

  return {
    allocated,
    textures,
    bounceAt,
    destroy() {
      textures[0].destroy();
      textures[1].destroy();
    },
  };
}

export type GiFields = ReturnType<typeof createFields>;

export interface SolverInputs {
  readonly fields: GiFields;
  readonly where: TgpuUniform<typeof Where>;
  readonly origins: readonly { readonly x: number; readonly y: number }[];
  readonly floorOf: () => number;
  readonly voxelAt: (p: d.v3i) => number;
  readonly clearTo: (start: d.v3f, toLight: d.v3f, span: number, blocked: number) => number;
  readonly roofs: TgpuBuffer<d.WgslArray<d.Vec2i>> & StorageFlag;
  readonly view: Injectable;
  readonly light: Injectable;
  readonly weather: TgpuBuffer<typeof Weather> & UniformFlag & StorageFlag;
  readonly lamps: lighting.PointLights;
  readonly pointSun: (position: d.v3f) => number;
}

/**
 * Creates the lazily-compiled 7-point Jacobi multi-bounce voxel GI compute solver.
 * Dispatches 2 steady steps/frame (up to 8 while converging after start, scroll, or hour jump)
 * with zero per-frame GPU allocations.
 */
export function createSolver(
  root: TgpuRoot,
  { fields, where, origins, floorOf, voxelAt, clearTo, roofs, view, light, weather, lamps, pointSun }: SolverInputs,
) {
  const roofIn = roofs.as('readonly');
  const weatherIn = weather.as('uniform');
  const movedStep = root.createBuffer(Step, { slide: d.vec3i(), fresh: 1 }).$usage('uniform');
  const stillStep = root.createBuffer(Step, { slide: d.vec3i(), fresh: 0 }).$usage('uniform');

  const views = [
    fields.textures[0].createView(d.texture3d(d.f32)),
    fields.textures[1].createView(d.texture3d(d.f32)),
  ] as const;
  const writes = [
    fields.textures[0].createView(d.textureStorage3d('rgba16float', 'write-only')),
    fields.textures[1].createView(d.textureStorage3d('rgba16float', 'write-only')),
  ] as const;

  // `groups[target][0]` slides history on the frame's first step; `groups[target][1]` steps in place
  const groups = [
    [
      root.createBindGroup(spreadLayout, { step: movedStep, last: views[1], next: writes[0] }),
      root.createBindGroup(spreadLayout, { step: stillStep, last: views[1], next: writes[0] }),
    ],
    [
      root.createBindGroup(spreadLayout, { step: movedStep, last: views[0], next: writes[1] }),
      root.createBindGroup(spreadLayout, { step: stillStep, last: views[0], next: writes[1] }),
    ],
  ] as const;

  const lastAt = (cell: d.v3i) => {
    'use gpu';
    const from = std.clamp(cell + spreadLayout.$.step.slide, d.vec3i(), d.vec3i(VOLUME - 1, STOREYS - 1, VOLUME - 1));
    return std.textureLoad(spreadLayout.$.last, d.vec3i(from.x, from.z, from.y), 0).xyz;
  };

  const spread = root
    .pipe(view.inject())
    .pipe(light.inject())
    .createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [4, 4, 4], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
        'use gpu';
        if (id.x >= VOLUME || id.y >= VOLUME || id.z >= STOREYS) return;
        const cell = d.vec3i(d.i32(id.x), d.i32(id.z), d.i32(id.y));
        const kind = voxelAt(cell);
        if (!airy(kind)) {
          std.textureStore(spreadLayout.$.next, id, d.vec4f());
          return;
        }
        const fresh = spreadLayout.$.step.fresh !== 0;
        let here = lastAt(cell);
        if (fresh) here = d.vec3f();
        let sum = d.vec3f(here);
        const cellOver = roofIn.$[d.u32(cell.z) * VOLUME + d.u32(cell.x)];
        const cellHung = where.$.floor + cell.y < cellOver.x;
        // Direct daytime sky + nocturnal moonlight streaming through open wall holes / cave mouths into roofed air
        const nightPortal = d.vec3f(0.0045, 0.0095, 0.027) * weatherIn.$.night;
        const skyPortal = weatherIn.$.skyUp * 0.56 + nightPortal;
        const walls = d.arrayOf(d.vec3f, 6)();
        let walled = false;
        for (let k = 0; k < 6; k++) {
          const beside = cell + WAYS.$[k];
          if (beside.y < 0 || beside.y >= STOREYS) continue;
          if (beside.x < 0 || beside.x >= VOLUME || beside.z < 0 || beside.z >= VOLUME) {
            sum += here;
            continue;
          }
          const made = voxelAt(beside);
          if (airy(made)) {
            if (!fresh) sum += lastAt(beside);
            if (cellHung) {
              const bOver = roofIn.$[d.u32(beside.z) * VOLUME + d.u32(beside.x)];
              if (where.$.floor + beside.y >= bOver.x) {
                const leafAtten = std.select(d.f32(1), d.f32(0.55), where.$.floor + beside.y < bOver.y);
                sum += skyPortal * leafAtten;
              }
            }
            continue;
          }
          sum += REFLECTS.$[made] * here;
          walls[k] = d.vec3f(EMITS.$[made]);
          walled = true;
        }

        let lit = d.vec3f();
        if (walled) {
          const origin = d.vec3f(d.f32(where.$.levels[0].x + MARGIN), d.f32(where.$.floor), d.f32(where.$.levels[0].y + MARGIN));
          const middle = origin + d.vec3f(cell) + 0.5;
          const air = shading.settings();
          const sun = shading.towardsSun();
          let sunned = d.vec3f();
          for (let k = 0; k < 6; k++) {
            sunned += walls[k] * std.max(-std.dot(d.vec3f(WAYS.$[k]), sun), 0);
          }
          if (air.sunIntensity > 0 && sunned.x + sunned.y + sunned.z > 0) {
            let reaches = d.f32(0);
            for (let n = 0; n < 4; n++) reaches += pointSun(middle + TAPS.$[n]);
            lit += sunned * air.sunColor * (air.sunIntensity * reaches * 0.25);
          }

          if (!cellHung) {
            let skied = d.vec3f();
            for (let k = 0; k < 6; k++) skied += walls[k] * (0.5 - 0.5 * d.f32(WAYS.$[k].y));
            lit += skied * weatherIn.$.skyUp * std.select(d.f32(1), d.f32(0.5), where.$.floor + cell.y < cellOver.y);
          }

          const count = lamps.gpu.span();
          for (let i = d.u32(0); i < count; i++) {
            if (!lamps.gpu.alive(i)) continue;
            const lamp = lamps.gpu.host.$[i];
            if (lamp.intensity <= 0 || lamp.range <= 0 || lamp.range > 40) continue;
            const to = lamp.position - middle;
            const far = std.length(to);
            if (far >= lamp.range) continue;
            const toward = to / std.max(far, 1e-4);
            let faced = d.vec3f();
            for (let k = 0; k < 6; k++) {
              const w = walls[k];
              if (w.x + w.y + w.z <= 0) continue;
              const faceAt = middle + d.vec3f(WAYS.$[k]) * 0.5;
              const toFace = lamp.position - faceAt;
              const faceDist = std.max(std.length(toFace), 1e-4);
              faced += w * std.max(-std.dot(d.vec3f(WAYS.$[k]), toFace / faceDist), 0);
            }
            if (faced.x + faced.y + faced.z <= 0) continue;
            const reaches = clearTo(middle, toward, std.max(far - 0.45, 0), d.f32(0));
            if (reaches <= 0) continue;
            const fall = std.min(lamp.intensity * shading.falloff(std.max(far, 0.75), lamp.range), LAMP_MOST);
            lit += faced * lamp.color * (fall * reaches * LAMP_BOOST);
          }
        }

        let next = sum * (KEPT / 7) + lit * INJECT;
        if (leafy(kind)) next *= LEAF;
        std.textureStore(spreadLayout.$.next, id, d.vec4f(std.clamp(next, d.vec3f(), d.vec3f(MOST)), 1));
      }),
    });

  const at = [Number.NaN, Number.NaN, Number.NaN];
  const stepData = { slide: d.vec3i(), fresh: 0 };
  let latest: 0 | 1 = 0;
  let cold = true;
  let warmAt = -1;
  let owed = 0;

  return {
    /** The compute pipeline, exposed for binding-limit tests. */
    pipeline: spread,
    /** Which ping-pong texture holds the newest radiance field (`0` or `1`). */
    get latest() {
      return latest;
    },
    /** Resets history so the next enabled frame rebuilds cleanly from zero. */
    reset() {
      cold = true;
      owed = 192;
    },
    /** Advances the multi-bounce field into `frame.encoder`, returning the newest texture index. */
    record(frame: Frame, generation: number) {
      const ox = origins[0]!.x + MARGIN;
      const oy = floorOf();
      const oz = origins[0]!.y + MARGIN;
      const dx = ox - at[0]!;
      const dy = oy - at[1]!;
      const dz = oz - at[2]!;
      const fresh = cold || !(Math.abs(dx) < VOLUME && Math.abs(dy) < STOREYS && Math.abs(dz) < VOLUME);
      if (fresh || generation !== warmAt) owed = 192;
      cold = false;
      warmAt = generation;
      at[0] = ox;
      at[1] = oy;
      at[2] = oz;

      stepData.slide.x = fresh ? 0 : dx;
      stepData.slide.y = fresh ? 0 : dy;
      stepData.slide.z = fresh ? 0 : dz;
      stepData.fresh = fresh ? 1 : 0;
      movedStep.write(stepData);

      const extra = Math.min(owed, 6);
      const steps = 2 + extra;
      owed -= extra;

      const pass = frame.encoder.beginComputePass();
      for (let n = 0; n < steps; n++) {
        latest = latest === 0 ? 1 : 0;
        spread.with(groups[latest]![n === 0 ? 0 : 1]!).with(pass).dispatchWorkgroups(VOLUME / 4, VOLUME / 4, STOREYS / 4);
      }
      pass.end();
      return latest;
    },
    initAsync: () => spread.initAsync(),
    destroy() {
      movedStep.destroy();
      stillStep.destroy();
    },
  };
}

export type GiSolver = ReturnType<typeof createSolver>;
