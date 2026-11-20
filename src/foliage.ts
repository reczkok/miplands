import { cameras, materials, shading } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { GROVE, trunkOf } from './land.ts';

/**
 * Leaves' light, for the crowns' blocks and what falls from them.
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
/** A leaf's colour as a share of its crown's: the level that keeps a lit crown at the land's brightness. */
const LEVEL = 0.9;
/** How far a leaf's colour greys towards its own level: a leaf's waxy sheen, as the land's surfaces have. */
const GREY = 0.25;
/** The sun's share on a leaf against the sky's, so a crown sits in the land's light at noon and at dusk alike. */
const SUN = 0.65;

/** The colour of a leaf of a crown coloured `crown`, painted `shade` by the leaf tile. */
export const leafColorOf = (crown: d.v3f, shade: number) => {
  'use gpu';
  const leaf = crown * (LEVEL * shade);
  return std.mix(leaf, d.vec3f(std.dot(leaf, d.vec3f(0.2126, 0.7152, 0.0722))), GREY);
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

/**
 * The crown's way out at `world`, `height` up the crown round `trunk`: out
 * from the trunk's column, a fifth of the place's own `normal` kept, so light turns round the
 * crown, not at a face's corner.
 */
export const crownWayAt = (world: d.v3f, trunk: d.v2f, normal: d.v3f, height: number) => {
  'use gpu';
  const out = world.xz - trunk;
  const across = out / std.max(std.length(out), 0.75);
  return wayOf(d.vec3f(across.x, 0, across.y) * 0.8 + normal * 0.2, height);
};

/** The share of the sky a leaf `height` up its crown sees, `shelter` being what reaches the crown there. */
export const skyOf = (height: number, shelter: number) => {
  'use gpu';
  return shelter * std.mix(0.15, 1, std.smoothstep(0, 1, height));
};

/**
 * Leaves this near the eye light by the sky their air sees, easing over the last `CLOSE[1]` to
 * their crown's height. Near the eye a crown's faces, through its holes too, jump in height from
 * block to block, where the sky the air sees runs smoothly through the crown; further off a
 * crown's height keeps its lit cap and dark underside.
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
 * The sun on a leaf at `at` of the crown cell centred at `cell`, the face it shows turned `out`,
 * `top` cells under the crown's top: at the leaf itself, so the light through the leaves in front
 * of it dapples it, and on the crown as a whole, over its top.
 */
export const sunOf = (at: d.v3f, cell: d.v3f, out: d.v3f, top: number) => {
  'use gpu';
  return d.vec3f(shading.sunShare(shading.pointAt(at, out)), crownSun.$(cell, top), std.exp(-THICK * top));
};
/** How much of the light through a crown each cell of its leaves holds back. */
const THICK = 0.45;
/**
 * The sky a leaf's air sees over which its crown counts as open, lit as one mass on its sunward
 * side: under it a leaf is under the canopy, and only the sun its own place sees lights it.
 */
const OPEN = [0.35, 0.7] as const;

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

/** The share of the sun the sunlit ground throws back up onto what faces it. */
const BOUNCE = 0.14;
/** The light the sunlit ground throws onto a surface of `color` turned `normal`, most onto the side facing down. */
export const groundLight = (color: d.v3f, normal: d.v3f) => {
  'use gpu';
  const air = shading.settings();
  return color * air.sunColor * (air.sunIntensity * std.max(shading.towardsSun().y, 0) * BOUNCE * (1 - std.normalize(normal).y) * 0.5);
};

/** How much of the sunlit ground's light a leaf with `sky` from `placeOf` sees: under the canopy the ground is shaded too. */
export const groundSeen = (sky: number) => {
  'use gpu';
  return std.mix(0.2, 1, std.smoothstep(OPEN[0], OPEN[1], sky));
};

/**
 * A leaf block of colour `color` at `world`, lit as its crown: `way` the crown's way out there,
 * `sun` from `sunOf` and `sky` from `placeOf`. Fogged, ready to show.
 */
export const leafLit = (color: d.v3f, world: d.v3f, way: d.v3f, sun: d.v3f, sky: number) => {
  'use gpu';
  const normal = std.normalize(way);
  const air = shading.fog.$(shading.pointAt(world, normal));
  const toSun = shading.towardsSun();
  const env = shading.settings();
  const sunlight = env.sunColor * env.sunIntensity;
  // On the leaf's own side a wrapped cosine; through the crown when it stands in the sun, a
  // yellow glow looking into the sun and a little on the faces turned from it
  const facing = std.dot(normal, toSun);
  // The crown's own shadow falls only on its side turned from the sun: there the cell's read, where
  // the light has already let go; on its sunward side the crown's, which still sees hills and trees
  // Under the canopy no crown is lit as a mass: the sun its own place sees, and through it what
  // the leaves over it let pass
  const open = std.smoothstep(OPEN[0], OPEN[1], sky);
  const passed = std.max(sun.x, sun.y * sun.z);
  const shade = std.mix(sun.x, sun.y, std.smoothstep(-0.7, 0.3, facing) * open);
  const front = std.saturate((facing + BLOCK.wrap) / (1 + BLOCK.wrap)) * shade;
  const toEye = std.normalize(cameras.current.$.position - world);
  const glow = std.pow(std.saturate(-std.dot(toEye, toSun)), 4) * BACK.glow;
  const through = (THROUGH * (color.y * glow) + color * (std.saturate(-0.6 * facing + 0.4) * BACK.far)) * passed;
  // The sky and the light off the land around, as the scene's ambient gives it, by the crown's way
  const point = shading.pointAt(world, normal);
  const material = materials.matte(color);
  material.occlusion = sky;
  return std.min((shading.ambient.$(material, point) + (color * front + through) * (sunlight * SUN)) * air.through + air.added, d.vec3f(65504));
};

