import { cameras, passes, targets, type Frame, type shading } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { mat4, vec3 } from 'wgpu-matrix';
import * as horizonOf from './horizon.ts';
import { CASTS } from './faces.ts';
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
const REACH = CASTS - RECEIVE;
const SIZE = 2048;
/**
 * A cascade's square is this much wider than the part of the view it covers, so it can stand on a
 * coarse grid of whole texels: it moves, and is drawn again, only when the view crosses a line of
 * the grid, and stands in the same place for the same view however the eye came there.
 */
const HOLD = 1.3;
/** The layer of moving bodies, drawn each frame around the eye, and its half width. */
const MOVING = 2 * CASCADES;
export const AROUND = 40;
/** How far a shaded point moves out along its normal before its comparison, in texels. */
const LIFT = 1.6;
/** A point's comparisons reach this far out from it, the filter's half width and the lift, in clip space. */
const INSIDE = 1 - (2 * (1 + LIFT)) / SIZE;

const Layer = d.struct({ clip: d.mat4x4f, texel: d.f32 });
const Sun = d.struct({
  layers: d.arrayOf(Layer, MOVING + 1),
  /** How far the shade has faded from the set that holds the earlier aim to the later one. */
  fade: d.f32,
  later: d.u32,
  /** Whether any body stands near enough to cast into its layer. */
  bodies: d.u32,
});

const CORNERS = [
  [-1, -1],
  [1, -1],
  [-1, 1],
  [1, 1],
  [0, 0],
] as const;
const Y = [0, 1, 0];
const Z = [0, 0, 1];

/** An aim of the sun: the step of the day it was taken at, and the light's axes then. */
interface Aim {
  step: number;
  sun: Float32Array;
  right: Float32Array;
  up: Float32Array;
}

/**
 * Creates the sun's shadow. Two sets of cascades each hold the sun at one step of the day, and the
 * shade fades from the earlier aim to the later as the sun moves between them, so a shadow's edge
 * glides with the sun instead of crawling as its texels turn. Each cascade holds its place while
 * the eye moves within it and moves by whole texels, so it is drawn again only when it moves or
 * the land changes. Moving bodies cast from a layer of their own drawn each frame. Past the
 * cascades, and from casters too far towards the sun for them, the land's horizon shades.
 */
export function create(root: TgpuRoot, eye: cameras.CpuView, terrain: Terrain, day: { readonly length: number }) {
  /** Hours between aims: a quarter of a second of the day, over which the shade fades from one to the next. */
  const step = (24 * 0.25) / day.length;
  const horizon = horizonOf.create(root, terrain, REACH);
  const map = targets.create(root, { width: SIZE, height: SIZE }, { depth: { format: 'depth16unorm', sampled: true, layers: MOVING + 1 } });
  const depth = map.textures.depth.createView(d.textureDepth2dArray());
  const comparison = root.createComparisonSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });
  const views = cameras.layered(root, MOVING + 1);
  const into = passes
    .create(root, map, { depth: passes.depth }, { bias: { constant: 2, slope: 2 }, label: 'sun shadow' })
    .pipe(views.inject());
  const sun = root.createUniform(Sun);

  /** The light-space point a layer's own clip space turns a lifted point into. */
  const clipOf = (layer: number, point: shading.Point) => {
    'use gpu';
    const placed = sun.$.layers[layer];
    const lifted = point.position + point.normal * (placed.texel * LIFT);
    return (placed.clip * d.vec4f(lifted, 1)).xyz;
  };
  const holds = (clip: d.v3f) => {
    'use gpu';
    return std.max(std.abs(clip.x), std.abs(clip.y)) < INSIDE && clip.z >= 0 && clip.z <= 1;
  };
  /** The share of light past what a layer holds, from four filtered comparisons a texel apart. */
  const litIn = (layer: number, clip: d.v3f) => {
    'use gpu';
    const uv = clip.xy * d.vec2f(0.5, -0.5) + 0.5;
    let lit = d.f32(0);
    for (const y of tgpu.unroll([-0.5, 0.5])) {
      for (const x of tgpu.unroll([-0.5, 0.5])) {
        lit += std.textureSampleCompareLevel(depth.$, comparison.$, uv + d.vec2f(x, y) / SIZE, layer, clip.z);
      }
    }
    return lit / 4;
  };
  /**
   * One aim's share of light: from the first cascade that holds the point, fading over its outer
   * part into the next, and past the last into `beyond`.
   */
  const litFrom = (set: number, point: shading.Point, beyond: number) => {
    'use gpu';
    for (const k of tgpu.unroll([0, 1, 2])) {
      const layer = set * CASCADES + k;
      const clip = clipOf(layer, point);
      if (holds(clip)) {
        const lit = litIn(layer, clip);
        const edge = std.saturate((std.max(std.abs(clip.x), std.abs(clip.y)) / INSIDE - 0.8) * 5);
        if (edge <= 0) return lit;
        let next = beyond;
        if (k < CASCADES - 1) {
          const outer = clipOf(layer + 1, point);
          next = std.select(lit, litIn(layer + 1, outer), holds(outer));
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
      const later = d.i32(sun.$.later);
      held = std.mix(std.mix(litFrom(1 - later, point, land.x), litFrom(later, point, land.x), sun.$.fade), land.x, outside);
    }
    let bodies = d.f32(1);
    const clip = clipOf(MOVING, point);
    if (sun.$.bodies !== 0 && holds(clip)) {
      bodies = std.mix(litIn(MOVING, clip), 1, std.saturate((std.max(std.abs(clip.x), std.abs(clip.y)) - 0.75) * 4));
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
    const land = horizon.sunlit(position).x;
    const off = std.abs(position.xz - cameras.current.$.position.xz);
    if (std.max(off.x, off.y) > RECEIVE) return land;
    const set = d.i32(sun.$.later) * CASCADES;
    for (const k of tgpu.unroll([0, 1, 2])) {
      const clip = (sun.$.layers[set + k].clip * d.vec4f(position, 1)).xyz;
      if (holds(clip)) {
        return std.min(land, std.textureSampleCompareLevel(depth.$, comparison.$, clip.xy * d.vec2f(0.5, -0.5) + 0.5, set + k, clip.z));
      }
    }
    return land;
  };

  const aims: Aim[] = [0, 1].map(() => ({
    step: Number.NaN,
    sun: new Float32Array(3),
    right: new Float32Array(3),
    up: new Float32Array(3),
  }));
  /**
   * Where each layer was placed in its aim's light space, its half width, whether it waits to be
   * drawn, and whether the land changed under it since it was.
   */
  const placed = Array.from({ length: MOVING + 1 }, () => ({ x: Number.NaN, y: 0, z: 0, half: 0, stale: true, edited: false }));
  /**
   * The order layers are drawn again in after edits, one a frame, each aim's nearest cascade
   * first, and how far along that order the last one drawn was.
   */
  const REDRAWN = Array.from({ length: MOVING }, (_, n) => (n % 2) * CASCADES + Math.floor(n / 2));
  let redrawn = REDRAWN.length - 1;
  /** The uniform's bytes: each layer's clip space and texel, then the fade and the later set. */
  const words = new Float32Array(d.sizeOf(Sun) / 4);
  const flags = new Uint32Array(words.buffer);
  const LAYER = d.sizeOf(Layer) / 4;
  const view = new Float32Array(16);
  const projection = new Float32Array(16);
  const rays = CORNERS.map(() => ({ origin: [0, 0, 0], direction: [0, 0, 0] }));
  const axis = rays[4]!;

  /** Turns an aim's axes towards a direction. */
  function aimAt(aim: Aim, towards: ArrayLike<number>) {
    vec3.normalize(towards as number[], aim.sun);
    vec3.normalize(vec3.cross(Math.abs(aim.sun[1]!) > 0.99 ? Z : Y, aim.sun, aim.right), aim.right);
    vec3.cross(aim.sun, aim.right, aim.up);
  }

  /** Places a layer as a cube of half width `half` around a light-space point. */
  function place(layer: number, aim: Aim, x: number, y: number, z: number, half: number) {
    const texel = (2 * half) / SIZE;
    const at = placed[layer]!;
    at.x = x;
    at.y = y;
    at.z = z;
    at.half = half;
    at.stale = true;
    const top = z + half + REACH;
    const span = 2 * half + REACH;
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

  /** How far the view's corners lie from its axis at `depth` from the eye, squared. */
  function across(depth: number) {
    let widest = 0;
    for (let c = 0; c < 4; c++) {
      const { origin, direction } = rays[c]!;
      const along = depth / vec3.dot(direction, axis.direction);
      let squared = 0;
      for (let i = 0; i < 3; i++) {
        const offset = origin[i]! + direction[i]! * along - (axis.origin[i]! + axis.direction[i]! * depth);
        squared += offset * offset;
      }
      widest = Math.max(widest, squared);
    }
    return widest;
  }

  /** Places each cascade of an aim on its grid around the slice of the view it covers. */
  function fit(set: number) {
    const aim = aims[set]!;
    for (let k = 0; k < CASCADES; k++) {
      const near = FAR * SPLITS[k]!;
      const farther = FAR * SPLITS[k + 1]!;
      const nearWidth = across(near);
      const farWidth = across(farther);
      const middle = Math.min(Math.max((near + farther) / 2 + (farWidth - nearWidth) / (2 * (farther - near)), near), farther);
      const radius = Math.sqrt(Math.max((middle - near) ** 2 + nearWidth, (farther - middle) ** 2 + farWidth));
      const centre = vec3.addScaled(axis.origin, axis.direction, middle);
      // Half widths come in eighths of an octave, so a view that widens a little keeps its texels;
      // the grid's step leaves the slice inside the square wherever its centre rounds to
      const half = 2 ** (Math.ceil(Math.log2(radius * HOLD) * 8) / 8);
      const texel = (2 * half) / SIZE;
      const grid = Math.max(texel, Math.floor((2 * (half - radius)) / texel) * texel);
      const [x, y, z] = [aim.right, aim.up, aim.sun].map((way) => Math.round(vec3.dot(way, centre) / grid) * grid) as [number, number, number];
      const at = placed[set * CASCADES + k]!;
      if (at.half !== half || at.x !== x || at.y !== y || at.z !== z) place(set * CASCADES + k, aim, x, y, z, half);
    }
  }

  return {
    sunlit,
    sunAt,
    horizon,

    /** Adds a drawing to what casts, for `record`'s lists. */
    add: into.add.bind(into) as typeof into.add,

    /**
     * Aims and places the cascades for the hour and the eye, and draws the layers that moved, the
     * land into the cascades and the bodies, while `bodiesNear`, into their own layer. `towards` gives the light's
     * direction at an hour; `refilled` has a bit for each level of the land filled again,
     * `rebuilt` says whether the levels that cast moved, and `edited` whether the player's edits
     * changed the volume's faces, which the layers take one a frame.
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
    ) {
      const now = Math.floor(hour / step);
      for (const wanted of [now, now + 1]) {
        if (aims.some((aim) => aim.step === wanted)) continue;
        const set = aims.findIndex((aim) => aim.step !== now && aim.step !== now + 1);
        const aim = aims[set]!;
        aim.step = wanted;
        aimAt(aim, towards(wanted * step));
        for (let k = 0; k < CASCADES; k++) placed[set * CASCADES + k]!.x = Number.NaN;
      }
      const later = aims.findIndex((aim) => aim.step === now + 1);
      // The land that casts follows the levels, so every cascade draws it again when it changes
      if (rebuilt) for (let layer = 0; layer < MOVING; layer++) placed[layer]!.stale = true;
      if (edited) for (let layer = 0; layer < MOVING; layer++) placed[layer]!.edited = true;
      for (let n = 1; n <= REDRAWN.length; n++) {
        const layer = REDRAWN[(redrawn + n) % REDRAWN.length]!;
        if (!placed[layer]!.edited || placed[layer]!.stale) continue;
        placed[layer]!.stale = true;
        redrawn = (redrawn + n) % REDRAWN.length;
        break;
      }

      for (let c = 0; c < CORNERS.length; c++) eye.ray(CORNERS[c]![0], CORNERS[c]![1], rays[c]!);
      if (vec3.lengthSq(axis.direction) > 0) {
        fit(0);
        fit(1);
        // The bodies cast along the later aim, so their shadows turn with the land's
        const aim = aims[later]!;
        const texel = (2 * AROUND) / SIZE;
        const [x, y, z] = [aim.right, aim.up, aim.sun].map((way) => Math.round(vec3.dot(way, axis.origin) / texel) * texel) as [number, number, number];
        place(MOVING, aim, x, y, z, AROUND);
        horizon.record(frame, towards(hour), refilled);
      }
      words[(MOVING + 1) * LAYER] = hour / step - now;
      flags[(MOVING + 1) * LAYER + 1] = later;
      flags[(MOVING + 1) * LAYER + 2] = bodiesNear ? 1 : 0;
      sun.buffer.write(words.buffer);

      for (let layer = 0; layer <= MOVING; layer++) {
        const at = placed[layer]!;
        if (!at.stale || (layer === MOVING && !bodiesNear)) continue;
        at.stale = false;
        at.edited = false;
        into.record(frame, layer === MOVING ? bodies : still, { layer });
      }
    },

    initAsync: () => Promise.all([into.initAsync(), horizon.initAsync()]),

    destroy() {
      into.destroy();
      map.destroy();
      horizon.destroy();
    },
  };
}

export type Shadow = ReturnType<typeof create>;
