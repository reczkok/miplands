import { cameras, lighting, passes, targets, type Frame, type shading } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { mat4, vec3 } from 'wgpu-matrix';
import * as horizonOf from './horizon.ts';
import type { Faces } from '../render/faces.ts';
import { SPAN, STEP } from './core/layout.ts';
import type { Terrain } from './terrain.ts';

/** Cascades in each aim, the view distance they cover and where they split it. */
const CASCADES = 3;
const FAR = 230;
const SPLITS = [0, 1 / 9, 4 / 9, 1] as const;
/**
 * The cascades shade points up to `RECEIVE` cells from the eye, by the larger of the two ways
 * across, fading to the horizon's shade over the last `FADING`. Land within `REACH` of such a
 * point casts into them, and every such caster is one the faces cast; the horizon takes the
 * casters farther than that, so near and far points agree on the land's broad shadow.
 */
const RECEIVE = 240;
const FADING = 48;
/** The regions that cast the sun's shadow: the volume and the three finest rings (matches `render/faces/layout.ts`). */
const CASTING = 4;
const CASTS = ((SPAN / 2) << (CASTING - 2)) - (STEP << (CASTING - 2)) * 0.75;
/**
 * A cascade's square is this much wider than the part of the view it covers, so it can stand on a
 * coarse grid of whole texels: it moves, and is drawn again, only when the view crosses a line of
 * the grid, and stands in the same place for the same view however the eye came there.
 */
const HOLD = 1.3;
/** The layer of moving bodies, drawn each frame around the eye, and its half width. */
const MOVING = 2 * CASCADES;
/** How far the eye moves from where a layer was drawn before the layer is outdated. */
const SLID = 8;
/**
 * The frames each cascade waits after it was drawn before it moves after the view, which crosses
 * the nearest's grid fastest, and before it draws again for land that only moved or changed its
 * level under it. An edit or a new aim draws at once.
 */
const FOLLOW = [6, 0, 0] as const;
const AGED = [0, 16, 32] as const;
export const AROUND = 40;
/** How far a shaded point moves out along its normal before its comparison, in texels. */
const LIFT = 1.6;

const Layer = d.struct({ clip: d.mat4x4f, texel: d.f32 });
const Sun = d.struct({
  layers: d.arrayOf(Layer, MOVING + 1),
  /** How far the shade has faded from the set that holds the earlier aim to the later one. */
  fade: d.f32,
  later: d.u32,
  /** Whether any body stands near enough to cast into its layer. */
  bodies: d.u32,
});

const Y = [0, 1, 0];
const Z = [0, 0, 1];

/** An aim of the sun: the step of the day it was taken at, none before the first, and the light's axes then. */
interface Aim {
  step: number | undefined;
  sun: [number, number, number];
  right: [number, number, number];
  up: [number, number, number];
}

/** A layer's square in its aim's light space: its centre and half width. */
interface Square {
  x: number;
  y: number;
  z: number;
  half: number;
}
/**
 * What a layer holds: nothing yet; a square placed this frame, which draws at its end; the square
 * as last drawn; or that square once the land that casts changed under it, `edited` where an edit
 * changed it, which draws again without waiting out `AGED`.
 */
type State = 'cold' | 'placed' | 'drawn' | 'outdated' | 'edited';
/** A layer, the frame it was last drawn in and the eye then. */
interface LayerState extends Square {
  state: State;
  drawn: number;
  eye: [number, number, number];
}

/**
 * Creates the sun's shadow. Two sets of cascades each hold the sun at one step of the day, and the
 * shade fades from the earlier aim to the later as the sun moves between them, so a shadow's edge
 * glides with the sun instead of crawling as its texels turn. Each cascade holds its place while
 * the eye moves within it and moves by whole texels, so it is drawn again only when it moves or
 * the land changes. Moving bodies cast from a layer of their own drawn each frame. Past the
 * cascades, and from casters too far towards the sun for them, the land's horizon shades.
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
  /** A point's comparisons reach this far out from it, the filter's half width and the lift, in clip space. */
  const inside = 1 - (2 * (1 + LIFT)) / size;
  /**
   * Hours between aims: a second of the day, over which the shade fades from one to the next, the
   * sun moving half a degree, about its own width, so the fade still glides.
   */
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

  /** Lists the near rings' casters whose spheres reach into the layer `Chosen` names, before the layer draws. */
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
        // A side turned from the sun, along which the layer's depth grows, draws nothing into it
        const away = (layer.clip * d.vec4f(casting.side(row), 0)).z > 0;
        if (sphere.w >= 0 && !away && std.max(std.abs(clip.x), std.abs(clip.y)) <= across && clip.z >= -deep && clip.z <= 1 + deep) group = 0;
      }
      casting.list(group, row);
    }),
  });

  /** The light-space point a layer's own clip space turns a lifted point into. */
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
  /** The share of light past what a layer holds, from four filtered comparisons a texel apart. */
  const litIn = (layer: number, clip: d.v3f) => {
    'use gpu';
    const uv = clip.xy * d.vec2f(0.5, -0.5) + 0.5;
    let lit = d.f32(0);
    for (const y of tgpu.unroll([-0.5, 0.5])) {
      for (const x of tgpu.unroll([-0.5, 0.5])) {
        lit += std.textureSampleCompareLevel(depth.$, comparison.$, uv + d.vec2f(x, y) / size, layer, clip.z);
      }
    }
    return lit / 4;
  };
  /**
   * The share of light past what a layer holds, from one filtered comparison: enough for the
   * cascades past the first, whose texels the fade between the two aims already softens.
   */
  const litOnce = (layer: number, clip: d.v3f) => {
    'use gpu';
    return std.textureSampleCompareLevel(depth.$, comparison.$, clip.xy * d.vec2f(0.5, -0.5) + 0.5, layer, clip.z);
  };
  /**
   * One aim's share of light: from the first cascade that holds the point, four comparisons in the
   * first near the eye and one past it, fading over its outer part into the next, and past the last
   * into `beyond`.
   */
  const litFrom = (set: number, point: shading.Point, beyond: number) => {
    'use gpu';
    // A loop, not unrolled: every lit shader holds this, and a driver compiles each copy of it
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

  /** The share of sunlight that reaches a point past the land, the trees and the bodies. */
  const sunlit = (point: shading.Point) => {
    'use gpu';
    const land = horizon.sunlit(point.position);
    const off = std.abs(point.position.xz - cameras.current.$.position.xz);
    const outside = std.saturate((std.max(off.x, off.y) - RECEIVE) / FADING + 1);
    let held = land.x;
    if (outside < 1) {
      // The earlier aim's light, fading into the later's, from one call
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

  /**
   * The share of sunlight that reaches a point of the air, from one comparison in the first of the
   * later aim's cascades that holds it, else from the land's horizon: cheap enough for every
   * sample of a volume.
   */
  const sunAt = (position: d.v3f) => {
    'use gpu';
    const land = horizon.airlit(position);
    const off = std.abs(position.xz - cameras.current.$.position.xz);
    if (std.max(off.x, off.y) > RECEIVE) return land;
    const set = d.i32(sun.$.later) * CASCADES;
    for (let k = 0; k < CASCADES; k++) {
      const clip = (sun.$.layers[set + k].clip * d.vec4f(position, 1)).xyz;
      if (holds(clip)) {
        return std.min(land, std.textureSampleCompareLevel(depth.$, comparison.$, clip.xy * d.vec2f(0.5, -0.5) + 0.5, set + k, clip.z));
      }
    }
    return land;
  };

  const aims: Aim[] = [0, 1].map(() => ({ step: undefined, sun: [0, 0, 0], right: [0, 0, 0], up: [0, 0, 0] }));
  const aimOf = (layer: number) => aims[Math.floor(layer / CASCADES)]!;
  const layers = Array.from({ length: MOVING + 1 }, (): LayerState => ({ state: 'cold', x: 0, y: 0, z: 0, half: 0, drawn: 0, eye: [0, 0, 0] }));
  /** Frames recorded, which say how long ago each layer was drawn. */
  let frames = 0;
  /**
   * The order outdated layers are drawn again in, one a frame, each aim's nearest cascade first,
   * and how far along that order the last one drawn was.
   */
  const REDRAWN = Array.from({ length: MOVING }, (_, n) => (n % 2) * CASCADES + Math.floor(n / 2));
  let redrawn = REDRAWN.length - 1;
  /**
   * The layers, a bit each, of an aim the hour turned to its next step that still hold the step
   * before, with its square and matrix: they draw one a frame, nearest first, while the new aim
   * weighs little in the fade, rather than all in one frame every quarter second of the day.
   */
  let due = 0;
  /** Where `fit` would place each still layer; a layer waits there for its turn to draw, keeping its old square. */
  const wanted = Array.from({ length: MOVING }, (): Square => ({ x: 0, y: 0, z: 0, half: 0 }));
  /** The bodies' layer's square around the eye. */
  const around: Square = { x: 0, y: 0, z: 0, half: AROUND };
  /** The uniform's bytes: each layer's clip space and texel, then the fade and the later set. */
  const words = new Float32Array(d.sizeOf(Sun) / 4);
  const flags = new Uint32Array(words.buffer);
  const LAYER = d.sizeOf(Layer) / 4;
  const view = new Float32Array(16);
  const projection = new Float32Array(16);
  /** Each cascade's slice of the view, as `lighting.fitSlices` places it, and the eye's ray through the middle of the view. */
  const slices = Array.from({ length: CASCADES }, () => ({ x: 0, y: 0, z: 0, radius: 1 }));
  const middle = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** What `lighting.fitSlices` fits each aim's cascades from, made once. */
  const fitting = aims.map((aim) => ({ eye, right: aim.right, up: aim.up, sun: aim.sun, far: FAR, splits: SPLITS, size }));

  /** Turns an aim's axes towards a direction. */
  function aimAt(aim: Aim, towards: ArrayLike<number>) {
    vec3.normalize(towards as number[], aim.sun);
    vec3.normalize(vec3.cross(Math.abs(aim.sun[1]!) > 0.99 ? Z : Y, aim.sun, aim.right), aim.right);
    vec3.cross(aim.sun, aim.right, aim.up);
  }

  /** Places a layer as a cube of half width `half` around a light-space point, to draw at the end of the frame. */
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

  /** Places each cascade of an aim on its grid around the slice of the view it covers. */
  function fit(set: number) {
    const aim = aims[set]!;
    if (!lighting.fitSlices(fitting[set]!, slices)) return false;
    for (let k = 0; k < CASCADES; k++) {
      const slice = slices[k]!;
      const radius = slice.radius;
      // Half widths come in eighths of an octave, so a view that widens a little keeps its texels;
      // the grid's step leaves the slice inside the square wherever its centre rounds to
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
  /** Whether a still layer stands where `fit` would place it. */
  const fitted = (layer: number) => {
    const [at, want] = [layers[layer]!, wanted[layer]!];
    return at.half === want.half && at.x === want.x && at.y === want.y && at.z === want.z;
  };

  return {
    sunlit,
    sunAt,

    /** Adds a drawing to what casts, for `record`'s lists. */
    add: into.add.bind(into) as typeof into.add,

    /**
     * Aims and places the cascades for the hour and the eye, and draws the layers that moved, the
     * land into the cascades and the bodies, while `bodiesNear`, into their own layer. `towards`
     * gives the light's direction at an hour; `refilled` has a bit for each level of the land
     * filled again, `rebuilt` says whether the levels that cast moved or the volume's faces
     * changed, and `edited` whether edits or a landed shape changed the land. Either outdates every
     * layer, as does the eye moving `SLID` from where a layer was drawn, and layers that moved or
     * are outdated draw again one a frame, after `FOLLOW` and `AGED` frames. The land's horizon
     * traces whole on the first frame of a `generation`.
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
      // The hour running on turns one aim, which can draw over the next frames; a jump turns both
      // and a layer never drawn has nothing to show, so those place at once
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
      // The land that casts follows the levels and the edits; each layer it outdates draws again in
      // turn, from the nearest cascades when a cycle has finished, so an edit's shadow comes at once
      // and no layer waits behind restarts in fast flight
      eye.ray(0, 0, middle);
      const from = middle.origin;
      let settled = true;
      for (let layer = 0; layer < MOVING; layer++) {
        const at = layers[layer]!;
        if (at.state === 'cold') continue;
        if (at.state !== 'drawn') settled = false;
        // Casters slide by the eye's reach, so a layer drawn from elsewhere is outdated too
        const slid = Math.hypot(from[0]! - at.eye[0], from[1]! - at.eye[1], from[2]! - at.eye[2]) > SLID;
        if (edited) at.state = 'edited';
        else if (at.state === 'drawn' && (rebuilt || slid)) at.state = 'outdated';
      }
      if (settled && (rebuilt || edited)) redrawn = REDRAWN.length - 1;

      const fits = fit(0) && fit(1);
      if (fits && due) {
        // All at once if the new aim is past half its weight, as when the hour runs fast
        const urgent = hour / step - now > 0.5;
        for (const layer of REDRAWN) {
          if (((due >> layer) & 1) === 0) continue;
          due &= ~(1 << layer);
          place(layer, aimOf(layer), wanted[layer]!);
          if (!urgent) break;
        }
      } else if (fits && !layers.some((at, layer) => layer < MOVING && at.state === 'placed')) {
        // One still layer draws a frame, in turn: one the view moved off, placed anew, or one outdated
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
        // The bodies cast along the later aim, so their shadows turn with the land's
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

    /** The land's horizon casters as its levels last traced them, for tests. */
    horizonCasters: horizon.casters,

    initAsync: () => Promise.all([into.initAsync(), horizon.initAsync(), listCasters.initAsync()]),

    destroy() {
      into.destroy();
      map.destroy();
      horizon.destroy();
    },
  };
}
