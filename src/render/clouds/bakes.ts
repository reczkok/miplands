import { d, std, tgpu, type TgpuComputePass, type TgpuFixedSampler, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { Weather } from '../sheet.ts';
import { BANDS, BASE_Y, CEILING, CUBE, DIMS, FAR_N, Field, INSIDE, LAYERS, N } from './field.ts';
import { MARCH_REACH, NEAR_REACH, nearSunOf, roughNearSunOf, SIGMA } from './light.ts';

/**
 * Within `BAKED_REACH` the far levels' sun depth past the near steps is baked as the cubes' is;
 * past it, out where the fine level's window ends, it is marched in `FAR_STEPS`.
 */
const FAR_STEPS = 6;
/**
 * The far levels' near steps towards the sun, which the cubes take in `NEAR_STEPS` growing ones:
 * past `NEAR_LEVEL` a step's shadow spans a few pixels, so two even steps stand in for them.
 */
const FAR_NEAR_STEPS = 2;
const BAKED_REACH = [7000, 7800] as const;
const SUN_STEPS = 24;

/** Each sun texel spans two horizontal columns and one vertical layer */
const SUN_FINE = 2;
const SUN_TEXELS = N / SUN_FINE;
const SUN_ROWS = SUN_TEXELS / BANDS;

/** Far sun texels pack four vertical layers in RGBA */
const FAR_SUN_TEXELS = FAR_N / SUN_FINE;
const FAR_SUN_GROUPS = LAYERS / 4;
const FAR_SUN_ROWS = FAR_SUN_TEXELS / BANDS;

/** The land's shadow map: its texels a cube, and its steps up through the field */
const SHADOW_FINE = 2;
const SHADOW_TEXELS = N * SHADOW_FINE;
const SHADOW_ROWS = SHADOW_TEXELS / BANDS;
const SHADOW_STEPS = 40;
const SHADOW_REACH = [2700, 3200] as const;
const SHADE = 0.8;
const LOW_SUN = [0.06, 0.2] as const;
/** The lowest sun the shadow map is baked for: under it the shadow has faded out */
const SHADOW_SUN = LOW_SUN[0];
const LIT_SUN = 0.01;

const LANES = 64;
const STRIDE = 1024;
/** The far levels' sun-depth texels a workgroup bakes, four lanes each */
const TEXELS_A_GROUP = LANES / 4;
const SHADOW_SHIFT = Math.log2(SHADOW_TEXELS);
const SUN_SHIFT = Math.log2(SUN_TEXELS);
const LAYER_SHIFT = Math.log2(LAYERS);
const FAR_SUN_SHIFT = Math.log2(FAR_SUN_TEXELS);

const only = (channel: number) => {
  'use gpu';
  return d.vec4f(d.f32(channel === 0), d.f32(channel === 1), d.f32(channel === 2), d.f32(channel === 3));
};

export interface Sources {
  readonly densityAt: (at: d.v3f) => number;
  readonly farDensityAt: (at: d.v3f) => number;
  /** Repeats across the windows as they wrap, and clamps up and down */
  readonly wrapped: TgpuFixedSampler;
  /** A lane of the first workgroup, which finds where the eye is among the cubes */
  readonly findEye: (lane: number) => void;
}

/**
 * The field's bakes along the sun, a band of rows a frame, or whole once a generation: the sun's
 * depth through the cubes and through the far levels past the march's near steps, and the land's
 * shadow map, all in one dispatch with the search for the eye.
 */
export function create(
  root: TgpuRoot,
  field: TgpuUniform<typeof Field>,
  weather: TgpuUniform<typeof Weather>,
  { densityAt, farDensityAt, wrapped, findEye }: Sources,
) {
  const sunDepths = root
    .createTexture({ size: [SUN_TEXELS, LAYERS, SUN_TEXELS], dimension: '3d', format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const sunDepthsOut = sunDepths.createView(d.textureStorage3d('rgba16float', 'write-only'));
  const sunDepthsIn = sunDepths.createView(d.texture3d(d.f32));

  const farSunDepths = root
    .createTexture({ size: [FAR_SUN_TEXELS, FAR_SUN_GROUPS, FAR_SUN_TEXELS], dimension: '3d', format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const farSunDepthsOut = farSunDepths.createView(d.textureStorage3d('rgba16float', 'write-only'));
  const farSunDepthsIn = farSunDepths.createView(d.texture3d(d.f32));

  const shadows = root.createTexture({ size: [SHADOW_TEXELS, SHADOW_TEXELS], format: 'rgba16float' }).$usage('storage', 'sampled');
  const shadowsOut = shadows.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const shadowsIn = shadows.createView(d.texture2d(d.f32));

  const tiled = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  const layered = tgpu.workgroupVar(d.arrayOf(d.f32, LANES));

  const bakeSun = (i: number) => {
    'use gpu';
    const at = field.$;
    const texel = d.vec3u(i & (SUN_TEXELS - 1), (i >>> SUN_SHIFT) & (LAYERS - 1), at.rows.x + (i >>> (SUN_SHIFT + LAYER_SHIFT)));
    const low = d.vec2f(at.low) * CUBE;
    const span = d.f32(N * CUBE);
    const into = ((d.vec2f(texel.xz) + 0.5) * (CUBE * SUN_FINE) - low) / span;
    const flat = low + (into - std.floor(into)) * span;
    const from = d.vec3f(flat.x, BASE_Y + (d.f32(texel.y) + 0.5) * CUBE, flat.y);
    const sun = at.sun;
    const step = (MARCH_REACH - NEAR_REACH) / SUN_STEPS;
    let depth = d.f32(0);
    for (let k = 0; k < SUN_STEPS; k++) {
      const point = from + sun * (step * (d.f32(k) + 0.5));
      if (point.y > CEILING) break;
      const inside = (point.xz - low) / span;
      if (std.all(std.ge(inside, d.vec2f(0))) && std.all(std.lt(inside, d.vec2f(1)))) depth += densityAt(point);
    }
    std.textureStore(sunDepthsOut.$, texel, d.vec4f(depth * step, 0, 0, 1));
  };

  /** Four lanes share a far texel, one per layer */
  const bakeFarSun = (group: number, lane: number) => {
    'use gpu';
    const at = field.$;
    const i = group * TEXELS_A_GROUP + (lane >>> 2);
    const texel = d.vec3u(i & (FAR_SUN_TEXELS - 1), (i >>> FAR_SUN_SHIFT) & (FAR_SUN_GROUPS - 1), at.rows.y + (i >>> (FAR_SUN_SHIFT + 2)));
    const low = d.vec2f(at.fine) * CUBE;
    const span = d.f32(FAR_N * CUBE);
    const into = ((d.vec2f(texel.xz) + 0.5) * (CUBE * SUN_FINE) - low) / span;
    const flat = low + (into - std.floor(into)) * span;
    const sun = at.sun;
    const step = (MARCH_REACH - NEAR_REACH) / SUN_STEPS;
    const from = d.vec3f(flat.x, BASE_Y + (d.f32(texel.y * 4 + (lane & 3)) + 0.5) * CUBE, flat.y);
    let depth = d.f32(0);
    for (let k = 0; k < SUN_STEPS; k++) {
      const point = from + sun * (step * (d.f32(k) + 0.5));
      if (point.y > CEILING) break;
      depth += farDensityAt(point);
    }
    layered.$[lane] = depth * step;
    std.workgroupBarrier();
    if ((lane & 3) === 0)
      std.textureStore(farSunDepthsOut.$, texel, d.vec4f(layered.$[lane], layered.$[lane + 1], layered.$[lane + 2], layered.$[lane + 3]));
  };

  const bakeShadow = (i: number) => {
    'use gpu';
    const at = field.$;
    const texel = d.vec2u(i & (SHADOW_TEXELS - 1), at.rows.z + (i >>> SHADOW_SHIFT));
    const low = d.vec2f(at.low) * CUBE;
    const span = d.f32(N * CUBE);
    const into = ((d.vec2f(texel) + 0.5) * (CUBE / SHADOW_FINE) - low) / span;
    const floor = low + (into - std.floor(into)) * span;
    const sun = at.sun;
    const step = (LAYERS * CUBE) / sun.y / SHADOW_STEPS;
    let depth = d.f32(0);
    for (let k = 0; k < SHADOW_STEPS; k++) {
      const point = d.vec3f(floor.x, BASE_Y, floor.y) + sun * (step * (d.f32(k) + 0.5));
      const inside = (point.xz - low) / span;
      if (std.all(std.ge(inside, d.vec2f(0))) && std.all(std.lt(inside, d.vec2f(1)))) depth += densityAt(point);
    }
    std.textureStore(shadowsOut.$, texel, d.vec4f((depth * step * SIGMA) / CUBE, 0, 0, 1));
  };

  /** Partition one dispatch across the independent bakes using cumulative group counts */
  const bakes = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [LANES], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(
      ({ wid, lid }) => {
        'use gpu';
        const ends = field.$.split;
        const group = wid.y * STRIDE + wid.x;
        if (group === 0) findEye(lid);
        else if (group < ends.y) bakeSun((group - 1) * LANES + lid);
        else if (group < ends.z) bakeFarSun(group - ends.y, lid);
        else if (group < ends.w) bakeShadow((group - ends.z) * LANES + lid);
      },
    ),
  });

  const nearSun = nearSunOf(densityAt);
  /** The sun's optical depth from a point through the cubes: the near steps marched, the rest baked */
  const sunDepthAt = (from: d.v3f, sun: d.v3f) => {
    'use gpu';
    const on = from + sun * NEAR_REACH;
    const uv = (on - d.vec3f(0, BASE_Y, 0)) / (DIMS * CUBE);
    const rest = std.textureSampleLevel(sunDepthsIn.$, wrapped.$, uv, 0).x;
    return ((nearSun(from, sun) + rest) / CUBE) * SIGMA;
  };

  /** The far levels' baked depth past the near steps from a point, sampled as the cubes' is, a layer's four channels at a time */
  const bakedRest = (from: d.v3f, sun: d.v3f) => {
    'use gpu';
    const on = from + sun * NEAR_REACH;
    const uv = on.xz / (FAR_N * CUBE);
    const layer = std.clamp((on.y - BASE_Y) / CUBE - 0.5, 0, LAYERS - 1);
    const lower = d.u32(layer);
    const upper = std.min(lower + 1, d.u32(LAYERS - 1));
    const a = std.dot(
      std.textureSampleLevel(farSunDepthsIn.$, wrapped.$, d.vec3f(uv.x, (d.f32(lower >>> 2) + 0.5) / FAR_SUN_GROUPS, uv.y), 0),
      only(d.i32(lower & 3)),
    );
    const b = std.dot(
      std.textureSampleLevel(farSunDepthsIn.$, wrapped.$, d.vec3f(uv.x, (d.f32(upper >>> 2) + 0.5) / FAR_SUN_GROUPS, uv.y), 0),
      only(d.i32(upper & 3)),
    );
    return std.mix(a, b, layer - std.floor(layer));
  };
  const marchedRest = (from: d.v3f, sun: d.v3f) => {
    'use gpu';
    const step = (MARCH_REACH - NEAR_REACH) / FAR_STEPS;
    let depth = d.f32(0);
    for (let i = 0; i < FAR_STEPS; i++) {
      const point = from + sun * (NEAR_REACH + step * (d.f32(i) + 0.5));
      if (point.y > CEILING) break;
      depth += farDensityAt(point) * step;
    }
    return depth;
  };
  const farNearSun = roughNearSunOf(farDensityAt, FAR_NEAR_STEPS);
  /** The sun's optical depth from a point through the far levels: the near steps as the cubes take them, the rest baked, or marched past the bake's reach */
  const farSunDepthAt = (from: d.v3f, sun: d.v3f) => {
    'use gpu';
    const out = std.smoothstep(BAKED_REACH[0], BAKED_REACH[1], std.distance(from.xz, field.$.eye.xz));
    let rest = d.f32(0);
    if (out < 1) rest = bakedRest(from, sun);
    if (out > 0) rest = std.mix(rest, marchedRest(from, sun), out);
    return ((farNearSun(from, sun) + rest) / CUBE) * SIGMA;
  };

  /**
   * The share of the sun the field lets through to a point under it. Where the land's shadow map
   * lies rides in the weather's uniform, which the land's pipelines already bind.
   */
  const shadowAt = (position: d.v3f) => {
    'use gpu';
    const sun = weather.$.bankSun.xyz;
    const strength = std.smoothstep(LOW_SUN[0], LOW_SUN[1], sun.y);
    if (strength <= 0 || position.y >= BASE_Y + CUBE) return d.f32(1);
    const drift = weather.$.bankShadow.xy;
    const eye = weather.$.bankShadow.zw;
    const floor = position.xz - drift - (sun.xz / sun.y) * (position.y - BASE_Y);
    const off = std.abs(floor - (eye - drift));
    if (std.max(off.x, off.y) >= INSIDE) return d.f32(1);
    const depth = std.textureSampleLevel(shadowsIn.$, tiled.$, floor / (N * CUBE), 0).x;
    const fades = 1 - std.smoothstep(SHADOW_REACH[0], SHADOW_REACH[1], std.distance(position.xz, eye));
    return 1 - SHADE * strength * fades * (1 - std.exp(-depth));
  };

  /** After a generation change, defer each full bake until its light rises above threshold */
  const owed = { sun: true, far: true, shadow: true };
  let band = 0;
  let warmAt = -1;
  // Reused by every plan, read before the next
  const rows: [number, number, number] = [0, 0, 0];
  const split: [number, number, number, number] = [1, 1, 1, 1];
  const planned = { rows, split, shading: false };

  return {
    shadows,
    sunDepthAt,
    farSunDepthAt,
    shadowAt,

    /**
     * Plans the frame's bakes for the light towards `sun`, a band of rows each, or whole on the
     * first frame of a `generation` its light reaches: the first row each starts at, where each
     * one's workgroups end, and whether the land's shadow is baked at all.
     */
    plan(sun: d.v3f, generation: number) {
      if (warmAt < generation) owed.sun = owed.far = owed.shadow = true;
      warmAt = generation;
      const lit = sun.y > LIT_SUN;
      const shading = sun.y >= SHADOW_SUN;
      const wholeSun = lit && owed.sun;
      const wholeFar = lit && owed.far;
      const wholeShadow = shading && owed.shadow;
      if (wholeSun) owed.sun = false;
      if (wholeFar) owed.far = false;
      if (wholeShadow) owed.shadow = false;
      const sunGroups = lit ? (SUN_TEXELS * LAYERS * (wholeSun ? SUN_TEXELS : SUN_ROWS)) / LANES : 0;
      const farGroups = lit ? (FAR_SUN_TEXELS * FAR_SUN_GROUPS * 4 * (wholeFar ? FAR_SUN_TEXELS : FAR_SUN_ROWS)) / LANES : 0;
      const shadowGroups = shading ? (SHADOW_TEXELS * (wholeShadow ? SHADOW_TEXELS : SHADOW_ROWS)) / LANES : 0;
      rows[0] = wholeSun ? 0 : band * SUN_ROWS;
      rows[1] = wholeFar ? 0 : band * FAR_SUN_ROWS;
      rows[2] = wholeShadow ? 0 : band * SHADOW_ROWS;
      split[1] = 1 + sunGroups;
      split[2] = split[1] + farGroups;
      split[3] = split[2] + shadowGroups;
      planned.shading = shading;
      band = (band + 1) % BANDS;
      return planned;
    },

    /** Records the planned bakes, `split` as `plan` gave it, after the field is written */
    record(pass: TgpuComputePass, split: readonly [number, number, number, number]) {
      const groups = split[3];
      bakes.with(pass).dispatchWorkgroups(Math.min(groups, STRIDE), Math.ceil(groups / STRIDE));
    },

    initAsync: () => bakes.initAsync(),

    destroy() {
      for (const made of [sunDepths, farSunDepths, shadows]) made.destroy();
    },
  };
}
