import { cameras, materials, shading } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { GROVE, trunkOf } from './land.ts';
import { SPAN } from './leaftile.ts';

/**
 * Leaves' light, one function for every layer that draws them, so a crown reads the same whatever
 * draws a place of it: the painted faces, the fringe's shell and the sprays.
 *
 * A leaf is thin. The sun lights it on its own side, wrapping a little past edge on, and through
 * the crown on its far side when the crown's sunward side is lit; the sky lights it by the crown's
 * way out at its place, less what the crown hides of it.
 */

/** The way the wind blows over the land, and how hard, by `gustAt`. */
export const WIND = d.vec2f(0.8, 0.6);
/** How hard the wind gusts at `xz` at `time` seconds, about 0.35: gusts crossing a canopy as they cross a lawn. */
export const gustAt = (xz: d.v2f, time: number) => {
  'use gpu';
  return perlin2d.sample(xz * 0.05 + time * 0.3 * WIND) * 0.5 + 0.35;
};

/** How far sunlight wraps round a leaf past edge on. */
export const WRAP = 0.25;
/**
 * A crown's plain painted block stands for many leaves turned every way: sunlight wraps much
 * further round it than round one leaf, and it shows the leaves less the depth between them.
 */
export const BLOCK = { wrap: 1, share: 0.85 } as const;
/**
 * Light through a lit crown: the glow towards the eye looking into the sun through its leaves,
 * and the share its leaves pass on to the faces turned from the sun.
 */
const BACK = { glow: 0.5, far: 0.06 } as const;
/** Light through a leaf comes out yellower than it went in: SpeedTree's tint, by the leaf's green. */
const THROUGH = d.vec3f(0.9, 1, 0.2);
/**
 * A leaf's tone about its crown's colour, and the crown's depth seen between leaves, as shares of
 * it; all at a level that keeps a lit crown at the land's brightness, as the painted crowns were.
 */
const LEVEL = 0.9;
const TONES = [0.82 * LEVEL, 1.18 * LEVEL] as const;
const DEEP = 0.45 * LEVEL;
/** How far a leaf's colour greys towards its own level: a leaf's waxy sheen, as the land's surfaces have. */
const GREY = 0.25;
/** The sun's share on a leaf against the sky's, so a crown sits in the land's light at noon and at dusk alike. */
const SUN = 0.65;

/**
 * The colour of a leaf of a crown coloured `crown`, of tone `tone` in the leaf tile, where
 * `covered` says it is a leaf rather than a gap, `shape` its light across it from `ribOf` or `domeOf`.
 */
export const leafColorOf = (crown: d.v3f, tone: number, covered: number, shape: number) => {
  'use gpu';
  const leaf = crown * std.mix(DEEP, std.mix(TONES[0], TONES[1], tone) * shape, covered);
  return std.mix(leaf, d.vec3f(std.dot(leaf, d.vec3f(0.2126, 0.7152, 0.0722))), GREY);
};

/** A modelled leaf's light, `across` it from -1 to 1 and `along` from its stalk at 0 to its tip at 1: a midrib, darker edges, a lighter tip. */
export const ribOf = (across: number, along: number) => {
  'use gpu';
  return (1 - 0.25 * across * across + 0.1 * std.saturate(1 - std.abs(across) * 6)) * (0.9 + 0.2 * along);
};

/**
 * A painted leaf's light from the leaf tile's texel `tile`: lighter at its middle, darker to its
 * edge, evening out by the tile's level `lod` as the tile's centres average away.
 */
export const domeOf = (tile: d.v4f, lod: number) => {
  'use gpu';
  const out = std.length(bulgeOf(tile));
  return std.mix(1, 1.1 - 0.3 * std.min(out * out, 1), std.saturate(1 - lod * 0.4));
};

/** Where a texel of the leaf tile lies in its leaf, in half its length from its middle. */
export const bulgeOf = (tile: d.v4f) => {
  'use gpu';
  return (tile.zw - 0.5) * (-2 * SPAN / 0.22);
};

/** The crown's way out at a face turned `normal`, `height` up the crown from 0 to 1: up near its top, down under it. */
export const wayOf = (normal: d.v3f, height: number) => {
  'use gpu';
  return std.normalize(normal + d.vec3f(0, std.mix(-0.7, 0.45, std.smoothstep(0, 0.45, height)), 0));
};

/** The trunk of the `n`th of the four groves round `xz`. */
export const trunkAround = (xz: d.v2f, n: number) => {
  'use gpu';
  const k = d.u32(n);
  return d.vec2f(trunkOf((d.vec2i(std.floor(xz / GROVE - 0.5)) + d.vec2i(d.i32(k & 1), d.i32(k >>> 1))) * GROVE)) + 0.5;
};
/** Which of the four groves round `xz` has the nearest trunk: the crown a place of leaves belongs to. */
export const aroundNear = (xz: d.v2f) => {
  'use gpu';
  let best = d.u32(0);
  let near = std.distance(trunkAround(xz, 0), xz);
  for (let n = d.u32(1); n < 4; n++) {
    const far = std.distance(trunkAround(xz, n), xz);
    if (far < near) {
      near = far;
      best = n;
    }
  }
  return best;
};
/** The trunk nearest `xz` of the four groves round it. */
export const trunkNear = (xz: d.v2f) => {
  'use gpu';
  return trunkAround(xz, aroundNear(xz));
};

/**
 * The crown's way out at `world`, `height` up the crown round `trunk`, for every layer alike: out
 * from the trunk's column, a fifth of the place's own `normal` kept, so light turns round the
 * crown, not at a face's corner.
 */
export const crownWayAt = (world: d.v3f, trunk: d.v2f, normal: d.v3f, height: number) => {
  'use gpu';
  const out = world.xz - trunk;
  const across = out / std.max(std.length(out), 0.75);
  return wayOf(d.vec3f(across.x, 0, across.y) * 0.8 + normal * 0.2, height);
};
/** {@link crownWayAt}, its trunk the nearest to `world`. */
export const crownWayOf = (world: d.v3f, normal: d.v3f, height: number) => {
  'use gpu';
  return crownWayAt(world, trunkNear(world.xz), normal, height);
};

/** The share of the sky a leaf `height` up its crown sees, `shelter` being what reaches the crown there. */
export const skyOf = (height: number, shelter: number) => {
  'use gpu';
  return shelter * std.mix(0.15, 1, std.smoothstep(0, 1, height));
};

/**
 * Leaves this near the eye light by the sky their air sees, easing over the last `CLOSE[1]` to
 * their crown's height. Near the eye a crown is many drawings' leaves, each on its own face, and
 * the sky the air sees runs smoothly through the crown where those faces' heights jump; further
 * off a crown's height keeps its lit cap and dark underside.
 */
export const CLOSE = [42, 16] as const;
/**
 * Where a leaf at `world` lies in its crown for its light, `height` up the crown by its drawing's
 * measure and `shelter` the sky the air there sees: the height its way turns by, and its sky.
 */
export const placeOf = (world: d.v3f, height: number, shelter: number) => {
  'use gpu';
  const close = std.saturate((CLOSE[0] - std.distance(world, cameras.current.$.position)) / CLOSE[1]);
  return d.vec2f(std.mix(height, shelter, close), std.mix(skyOf(height, shelter), shelter, close));
};

/**
 * The sun on a leaf of the crown cell centred at `cell`, the face it shows turned `out`, `top` cells
 * under the crown's top: on the cell, half a cell out past the face, and on the crown as a whole,
 * over its top. Every layer that draws the cell asks the same two places.
 */
export const sunOf = (cell: d.v3f, out: d.v3f, top: number) => {
  'use gpu';
  return d.vec2f(cellSunOf(cell, out), crownSun.$(cell, top));
};
/** {@link sunOf}'s read on the cell alone, for a layer that reads the crown's once for many cells. */
export const cellSunOf = (cell: d.v3f, out: d.v3f) => {
  'use gpu';
  return shading.sunShare(shading.pointAt(cell + out, out));
};

/** The sun on the crown over the cell centred at `cell`, `top` cells under the crown's top there. */
export type CrownSunHook = (cell: d.v3f, top: number) => number;
/** The sun on a crown, for the light through it: the scene fills it with its read at `overOf`, one for the crown. */
export const crownSun = tgpu.slot<CrownSunHook>();

/** One place over the crown the cell centred at `cell` belongs to, `top` cells under its top: over its trunk. */
export const overOf = (cell: d.v3f, top: number) => {
  'use gpu';
  const trunk = d.vec2f(trunkOf(d.vec2i(std.floor(cell.xz / GROVE)) * GROVE));
  return d.vec3f(trunk.x + 0.5, cell.y + top + 4, trunk.y + 0.5);
};

/**
 * A leaf of colour `color` at `world`, lit as its crown: `way` the crown's way out there, `bend`
 * the leaf's own tilt from it, `sun` from `sunOf` and `sky` from `skyOf`. Fogged, ready to show.
 */
/** The share of the sun the sunlit ground throws back up onto what faces it. */
const BOUNCE = 0.14;
/** The light the sunlit ground throws onto a surface of `color` turned `normal`, most onto the side facing down. */
export const groundLight = (color: d.v3f, normal: d.v3f) => {
  'use gpu';
  const air = shading.settings();
  return color * air.sunColor * (air.sunIntensity * std.max(shading.towardsSun().y, 0) * BOUNCE * (1 - std.normalize(normal).y) * 0.5);
};

export const leafLit = (color: d.v3f, world: d.v3f, way: d.v3f, bend: d.v3f, sun: d.v2f, sky: number, wrap: number) => {
  'use gpu';
  return leafLitIn(color, world, way, bend, sun, sky, wrap, shading.fog.$(shading.pointAt(world, std.normalize(way + bend))));
};
/** {@link leafLit} seen through `air`, for a layer that reads the air once for many leaves. */
export const leafLitIn = (color: d.v3f, world: d.v3f, way: d.v3f, bend: d.v3f, sun: d.v2f, sky: number, wrap: number, air: shading.Air) => {
  'use gpu';
  const toSun = shading.towardsSun();
  const normal = std.normalize(way + bend);
  const env = shading.settings();
  const sunlight = env.sunColor * env.sunIntensity;
  // On the leaf's own side a wrapped cosine; through the crown when it stands in the sun, a
  // yellow glow looking into the sun and a little on the faces turned from it
  const facing = std.dot(normal, toSun);
  // The crown's own shadow falls only on its side turned from the sun: there the cell's read, where
  // the light has already let go; on its sunward side the crown's, which still sees hills and trees
  const shade = std.mix(sun.x, sun.y, std.smoothstep(-0.7, 0.3, facing));
  const front = std.saturate((facing + wrap) / (1 + wrap)) * shade;
  const toEye = std.normalize(cameras.current.$.position - world);
  const glow = std.pow(std.saturate(-std.dot(toEye, toSun)), 4) * BACK.glow;
  const through = (THROUGH * (color.y * glow) + color * (std.saturate(-0.6 * facing + 0.4) * BACK.far)) * sun.y;
  // The sky and the light off the land around, as the scene's ambient gives it, by the crown's way
  const point = shading.pointAt(world, normal);
  const material = materials.matte(color);
  material.occlusion = sky;
  return std.min((shading.ambient.$(material, point) + (color * front + through) * (sunlight * SUN)) * air.through + air.added, d.vec3f(65504));
};
