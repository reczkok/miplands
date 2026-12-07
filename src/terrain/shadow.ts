import { cameras, lighting, passes, targets, type Frame, type shading } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { mat4, vec3 } from 'wgpu-matrix';
import * as horizonOf from './horizon.ts';
import type { Faces } from '../render/faces.ts';
import { SPAN, STEP } from './core/layout.ts';
import type { Terrain } from './terrain.ts';

const CASCADES = 3;
const FAR = 230;
const SPLITS = [0, 1 / 9, 4 / 9, 1] as const;
/**
 * Fade into the horizon over the last FADING cells. The horizon also supplies shadows
 * from casters beyond the reach of the near cascades
 */
const RECEIVE = 240;
const FADING = 48;

/** Match the volume and three finest rings in render/faces/layout.ts */
const CASTING = 4;
const CASTS = ((SPAN / 2) << (CASTING - 2)) - (STEP << (CASTING - 2)) * 0.75;

/** Oversize each cascade so its centre can snap to a whole-texel grid without clipping its view slice */
const HOLD = 1.3;

/** Moving bodies use a separate layer updated every frame */
const MOVING = 2 * CASCADES;
/** Eye displacement in cells that invalidates a layer */
const SLID = 8;
/** Minimum ages in frames before following the camera or redrawing changed terrain, per cascade */
const FOLLOW = [6, 0, 0] as const;
const AGED = [0, 16, 32] as const;
export const AROUND = 40;

/** Normal offset in texels used for depth comparison */
const LIFT = 1.6;

const Layer = d.struct({ clip: d.mat4x4f, texel: d.f32 });
const Sun = d.struct({
  layers: d.arrayOf(Layer, MOVING + 1),
  /** Blend weight of the later sun direction */
  fade: d.f32,
  later: d.u32,
  bodies: d.u32,
});

const Y = [0, 1, 0];
const Z = [0, 0, 1];

interface Aim {
  step: number | undefined;
  sun: [number, number, number];
  right: [number, number, number];
  up: [number, number, number];
}

/** Centre and half-width in light space */
interface Square {
  x: number;
  y: number;
  z: number;
  half: number;
}

/** Placed layers draw this frame. Edits bypass the normal redraw age */
type State = 'cold' | 'placed' | 'drawn' | 'outdated' | 'edited';
interface LayerState extends Square {
  state: State;
  drawn: number;
  eye: [number, number, number];
}

/**
 * Blend between two fixed sun directions so shadow edges move continuously. Static cascades
 * snap to whole texels, moving bodies draw every frame, and the horizon covers distant terrain
 */
export function create(
  root: TgpuRoot,
  eye: cameras.CpuView,
  terrain: Terrain,
  day: { readonly length: number },
  casting: Faces['casting'],
  options: { readonly size?: number; readonly casts?: number } = {},
) {
  const size = options.size ?? 2048;
  const reach = (options.casts ?? CASTS) - RECEIVE;
  /** Reserve a border for the filter footprint and the normal offset */
  const inside = 1 - (2 * (1 + LIFT)) / size;
  /** One real-time second of the day per sun direction */
  const step = 24 / day.length;

  const horizon = horizonOf.create(root, terrain, reach);
  const map = targets.create(root, { width: size, height: size }, { depth: { format: 'depth16unorm', sampled: true, layers: MOVING + 1 } });
  const depth = map.textures.depth.createView(d.textureDepth2dArray());
  const comparison = root.createComparisonSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });
  const views = cameras.layered(root, MOVING + 1);
  const into = passes
    .create(root, map, { depth: passes.depth }, { bias: { constant: 2, slope: 2 }, label: 'sun shadow' })
    .pipe(views.inject());
  const sun = root.createUniform(Sun);

  const Chosen = tgpu.bindGroupLayout({ layer: { uniform: d.u32 } });
  const chosen = Array.from({ length: MOVING }, (_, layer) => root.createBindGroup(Chosen, { layer: root.createUniform(d.u32, layer) }));
  const { lanes } = casting;
  const listCasters = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [lanes],
      in: { workgroup: d.builtin.workgroupId, lane: d.builtin.localInvocationIndex },
    })(({ workgroup, lane }) => {
      'use gpu';
      const row = casting.row(workgroup, lane);
      let group = d.u32(1);
      if (row !== casting.PAST) {
        const sphere = casting.bounds(row);
        const layer = sun.$.layers[Chosen.$.layer];
        const clip = (layer.clip * d.vec4f(sphere.xyz, 1)).xyz;
        const half = layer.texel * (size / 2);
        const across = 1 + sphere.w / half;
        const deep = sphere.w / (2 * half + reach);
        // Cull the face when its normal points away from the light
        const away = (layer.clip * d.vec4f(casting.side(row), 0)).z > 0;
        if (sphere.w >= 0 && !away && std.max(std.abs(clip.x), std.abs(clip.y)) <= across && clip.z >= -deep && clip.z <= 1 + deep)
          group = 0;
      }
      casting.list(group, row);
    }),
  });

  const clipOf = (layer: number, point: shading.Point) => {
    'use gpu';
    const placed = sun.$.layers[layer];
    const lifted = point.position + point.normal * (placed.texel * LIFT);
    return (placed.clip * d.vec4f(lifted, 1)).xyz;
  };
  const holds = (clip: d.v3f) => {
    'use gpu';
    return std.max(std.abs(clip.x), std.abs(clip.y)) < inside && clip.z >= 0 && clip.z <= 1;
  };
  /** Shadow map coordinates of a cascade's clip position */
  const uvOf = (clip: d.v3f) => {
    'use gpu';
    return clip.xy * d.vec2f(0.5, -0.5) + 0.5;
  };
  /** Four filtered depth comparisons for the nearest cascade */
  const litIn = (layer: number, clip: d.v3f) => {
    'use gpu';
    const uv = uvOf(clip);
    let lit = d.f32(0);
    for (const y of tgpu.unroll([-0.5, 0.5])) {
      for (const x of tgpu.unroll([-0.5, 0.5])) {
        lit += std.textureSampleCompareLevel(depth.$, comparison.$, uv + d.vec2f(x, y) / size, layer, clip.z);
      }
    }
    return lit / 4;
  };
  /** One filtered comparison for distant cascades */
  const litOnce = (layer: number, clip: d.v3f) => {
    'use gpu';
    return std.textureSampleCompareLevel(depth.$, comparison.$, uvOf(clip), layer, clip.z);
  };
  /** Blend across each cascade's outer edge, ending in the horizon outside the last one */
  const litFrom = (set: number, point: shading.Point, beyond: number) => {
    'use gpu';
    // Keep the loop rolled to limit driver compile cost in shaders that sample shadows
    for (let k = 0; k < CASCADES; k++) {
      const layer = set * CASCADES + k;
      const clip = clipOf(layer, point);
      if (holds(clip)) {
        let lit = d.f32(0);
        if (k === 0) lit = litIn(layer, clip);
        else lit = litOnce(layer, clip);

        const edge = std.saturate((std.max(std.abs(clip.x), std.abs(clip.y)) / inside - 0.8) * 5);
        if (edge <= 0) return lit;
        let next = beyond;
        if (k < CASCADES - 1) {
          const outer = clipOf(layer + 1, point);
          next = std.select(lit, litOnce(layer + 1, outer), holds(outer));
        }
        return std.mix(lit, next, edge);
      }
    }
    return beyond;
  };

  const sunlit = (point: shading.Point) => {
    'use gpu';
    const land = horizon.sunlit(point.position);
    const off = std.abs(point.position.xz - cameras.current.$.position.xz);
    const outside = std.saturate((std.max(off.x, off.y) - RECEIVE) / FADING + 1);
    let held = land.x;
    if (outside < 1) {
      // Share the cascade call site between the two sun directions
      const later = d.i32(sun.$.later);
      let aimed = d.f32(0);
      for (let n = 0; n < 2; n++) {
        const share = std.select(sun.$.fade, 1 - sun.$.fade, n === 0);
        if (share > 0) aimed += share * litFrom(std.select(later, 1 - later, n === 0), point, land.x);
      }
      held = std.mix(aimed, land.x, outside);
    }
    let bodies = d.f32(1);
    if (sun.$.bodies !== 0) {
      const clip = clipOf(MOVING, point);
      if (holds(clip)) bodies = std.mix(litIn(MOVING, clip), 1, std.saturate((std.max(std.abs(clip.x), std.abs(clip.y)) - 0.75) * 4));
    }
    return std.min(std.min(held, land.y), bodies);
  };

  /** Air samples use a single depth comparison */
  const sunAt = (position: d.v3f) => {
    'use gpu';
    const land = horizon.airlit(position);
    const off = std.abs(position.xz - cameras.current.$.position.xz);
    if (std.max(off.x, off.y) > RECEIVE) return land;
    const set = d.i32(sun.$.later) * CASCADES;
    for (let k = 0; k < CASCADES; k++) {
      const clip = (sun.$.layers[set + k].clip * d.vec4f(position, 1)).xyz;
      if (holds(clip)) {
        return std.min(land, litOnce(set + k, clip));
      }
    }
    return land;
  };

  const aims: Aim[] = [0, 1].map(() => ({ step: undefined, sun: [0, 0, 0], right: [0, 0, 0], up: [0, 0, 0] }));
  const aimOf = (layer: number) => aims[Math.floor(layer / CASCADES)]!;
  const layers = Array.from({ length: MOVING + 1 }, (): LayerState => ({
    state: 'cold',
    x: 0,
    y: 0,
    z: 0,
    half: 0,
    drawn: 0,
    eye: [0, 0, 0],
  }));
  let frames = 0;
  /** Visit nearest cascades first, alternating between sun directions */
  const REDRAWN = Array.from({ length: MOVING }, (_, n) => (n % 2) * CASCADES + Math.floor(n / 2));
  let redrawn = REDRAWN.length - 1;
  /** Bit mask of layers awaiting the new sun direction */
  let due = 0;
  /** Requested placements can wait across frames until their layer gets a redraw */
  const wanted = Array.from({ length: MOVING }, (): Square => ({ x: 0, y: 0, z: 0, half: 0 }));
  const around: Square = { x: 0, y: 0, z: 0, half: AROUND };
  /** Per-layer clip matrices and texel sizes precede the sun blend fields */
  const words = new Float32Array(d.sizeOf(Sun) / 4);
  const flags = new Uint32Array(words.buffer);
  const LAYER = d.sizeOf(Layer) / 4;
  const view = new Float32Array(16);
  const projection = new Float32Array(16);
  const slices = Array.from({ length: CASCADES }, () => ({ x: 0, y: 0, z: 0, radius: 1 }));
  const middle = { origin: [0, 0, 0], direction: [0, 0, 0] };
  const fitting = aims.map((aim) => ({ eye, right: aim.right, up: aim.up, sun: aim.sun, far: FAR, splits: SPLITS, size }));

  function aimAt(aim: Aim, towards: ArrayLike<number>) {
    vec3.normalize(towards as number[], aim.sun);
    vec3.normalize(vec3.cross(Math.abs(aim.sun[1]!) > 0.99 ? Z : Y, aim.sun, aim.right), aim.right);
    vec3.cross(aim.sun, aim.right, aim.up);
  }

  /** Extend the projection toward the sun to include casters outside the view slice */
  function place(layer: number, aim: Aim, { x, y, z, half }: Square) {
    const texel = (2 * half) / size;
    const at = layers[layer]!;
    at.state = 'placed';
    at.x = x;
    at.y = y;
    at.z = z;
    at.half = half;
    const top = z + half + reach;
    const span = 2 * half + reach;
    view.fill(0);
    projection.fill(0);
    for (let i = 0; i < 3; i++) {
      view[i * 4] = aim.right[i]!;
      view[i * 4 + 1] = aim.up[i]!;
      view[i * 4 + 2] = aim.sun[i]!;
    }
    view[12] = -x;
    view[13] = -y;
    view[14] = -top;
    view[15] = 1;
    projection[0] = 1 / half;
    projection[5] = 1 / half;
    projection[10] = -1 / span;
    projection[15] = 1;
    views.write(layer, view, projection);
    mat4.multiply(projection, view, words.subarray(layer * LAYER, layer * LAYER + 16));
    words[layer * LAYER + 16] = texel;
  }

  function fit(set: number) {
    const aim = aims[set]!;
    if (!lighting.fitSlices(fitting[set]!, slices)) return false;
    for (let k = 0; k < CASCADES; k++) {
      const slice = slices[k]!;
      const radius = slice.radius;
      // Eighth-octave widths keep texels stable under small view changes. Leave enough margin for centre snapping
      const half = 2 ** (Math.ceil(Math.log2(radius * HOLD) * 8) / 8);
      const texel = (2 * half) / size;
      const grid = Math.max(texel, Math.floor((2 * (half - radius)) / texel) * texel);
      const x = Math.round(slice.x / grid) * grid;
      const y = Math.round(slice.y / grid) * grid;
      const z = Math.round(slice.z / grid) * grid;
      const layer = set * CASCADES + k;
      Object.assign(wanted[layer]!, { x, y, z, half });
      if (layers[layer]!.state === 'cold') place(layer, aim, wanted[layer]!);
    }
    return true;
  }
  const fitted = (layer: number) => {
    const [at, want] = [layers[layer]!, wanted[layer]!];
    return at.half === want.half && at.x === want.x && at.y === want.y && at.z === want.z;
  };

  return {
    sunlit,
    sunAt,

    add: into.add.bind(into) as typeof into.add,

    /**
     * refilled identifies changed clipmap levels. Rebuilt terrain and player edits invalidate static
     * layers, with edits bypassing the usual age limit. A new generation also resets the horizon
     */
    record(
      frame: Frame,
      hour: number,
      towards: (hour: number) => ArrayLike<number>,
      still: readonly passes.Drawn[],
      bodies: readonly passes.Drawn[],
      bodiesNear: boolean,
      refilled: number,
      rebuilt: boolean,
      edited: boolean,
      generation: number,
    ) {
      const now = Math.floor(hour / step);
      let turned = 0;
      for (let wanted = now; wanted <= now + 1; wanted++) {
        if (aims[0]!.step === wanted || aims[1]!.step === wanted) continue;
        const set = aims[0]!.step !== now && aims[0]!.step !== now + 1 ? 0 : 1;
        const aim = aims[set]!;
        aim.step = wanted;
        aimAt(aim, towards(wanted * step));
        turned |= ((1 << CASCADES) - 1) << (set * CASCADES);
      }

      // Spread ordinary sun updates across frames. Cold layers and jumps that replace both aims need immediate placement
      const spread = turned !== (1 << MOVING) - 1;
      for (let layer = 0; layer < MOVING; layer++) {
        if (((turned >> layer) & 1) === 0) continue;
        if (spread && layers[layer]!.state !== 'cold') due |= 1 << layer;
        else {
          layers[layer]!.state = 'cold';
          due &= ~(1 << layer);
        }
      }
      const later = aims[0]!.step === now + 1 ? 0 : 1;

      // Restart nearest-first only after the previous cycle finishes so fast flight cannot starve the outer cascades
      eye.ray(0, 0, middle);
      const from = middle.origin;
      let settled = true;
      for (let layer = 0; layer < MOVING; layer++) {
        const at = layers[layer]!;
        if (at.state === 'cold') continue;
        if (at.state !== 'drawn') settled = false;
        const slid = Math.hypot(from[0]! - at.eye[0], from[1]! - at.eye[1], from[2]! - at.eye[2]) > SLID;
        if (edited) at.state = 'edited';
        else if (at.state === 'drawn' && (rebuilt || slid)) at.state = 'outdated';
      }
      if (settled && (rebuilt || edited)) redrawn = REDRAWN.length - 1;

      const fits = fit(0) && fit(1);
      if (fits && due) {
        // Finish pending layers once the new aim contributes more than half the shadow
        const urgent = hour / step - now > 0.5;
        for (const layer of REDRAWN) {
          if (((due >> layer) & 1) === 0) continue;
          due &= ~(1 << layer);
          place(layer, aimOf(layer), wanted[layer]!);
          if (!urgent) break;
        }
      } else if (fits && !layers.some((at, layer) => layer < MOVING && at.state === 'placed')) {
        for (let n = 1; n <= REDRAWN.length; n++) {
          const layer = REDRAWN[(redrawn + n) % REDRAWN.length]!;
          const at = layers[layer]!;
          const [age, k] = [frames - at.drawn, layer % CASCADES];
          const inPlace = fitted(layer);
          if (inPlace ? !(at.state === 'edited' || (at.state === 'outdated' && age >= AGED[k]!)) : age < FOLLOW[k]!) continue;
          if (inPlace) at.state = 'placed';
          else place(layer, aimOf(layer), wanted[layer]!);
          redrawn = (redrawn + n) % REDRAWN.length;
          break;
        }
      }

      if (fits) {
        const aim = aims[later]!;
        const texel = (2 * AROUND) / size;
        around.x = Math.round(vec3.dot(aim.right, middle.origin) / texel) * texel;
        around.y = Math.round(vec3.dot(aim.up, middle.origin) / texel) * texel;
        around.z = Math.round(vec3.dot(aim.sun, middle.origin) / texel) * texel;
        place(MOVING, aim, around);
        horizon.record(frame, towards(hour), refilled, generation);
      }
      words[(MOVING + 1) * LAYER] = hour / step - now;
      flags[(MOVING + 1) * LAYER + 1] = later;
      flags[(MOVING + 1) * LAYER + 2] = bodiesNear ? 1 : 0;
      sun.buffer.write(words.buffer);
      frames++;

      for (let layer = 0; layer <= MOVING; layer++) {
        const at = layers[layer]!;
        if (at.state !== 'placed' || (layer === MOVING && !bodiesNear)) continue;
        at.state = 'drawn';
        at.drawn = frames;
        at.eye[0] = from[0]!;
        at.eye[1] = from[1]!;
        at.eye[2] = from[2]!;
        if (layer < MOVING) {
          const pass = frame.encoder.beginComputePass();
          listCasters.with(chosen[layer]!).with(pass).dispatchWorkgroupsIndirect(casting.dispatch);
          casting.finish(pass);
          pass.end();
        }
        into.record(frame, layer === MOVING ? bodies : still, { layer });
      }
    },

    /** The land's horizon casters as its levels last traced them, for tests */
    horizonCasters: horizon.casters,

    initAsync: () => Promise.all([into.initAsync(), horizon.initAsync(), listCasters.initAsync()]),

    destroy() {
      into.destroy();
      map.destroy();
      horizon.destroy();
    },
  };
}
