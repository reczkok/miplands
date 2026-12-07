import { cameras, materials, shading, tone } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { GROVE, trunkOf } from '../world/land.ts';

export const WIND = d.vec2f(0.8, 0.6);
export const gustAt = (xz: d.v2f, time: number) => {
  'use gpu';
  return perlin2d.sample(xz * 0.05 + time * 0.3 * WIND) * 0.5 + 0.35;
};

/** A painted crown block represents leaves facing many directions, so sunlight wraps around it */
export const BLOCK = { wrap: 1, share: 0.85 } as const;
const BACK = { glow: 0.5, far: 0.06 } as const;
/** Transmitted light shifts towards yellow with the green channel of the leaf */
const THROUGH = d.vec3f(0.9, 1, 0.2);
const LEVEL = 0.9;
const GREY = 0.25;
const SUN = 0.65;

/** Optical thickness per cell of leaves */
const THICK = 0.45;
/** Sky exposure over which the crown receives sunlight as a single mass */
const OPEN = [0.35, 0.7] as const;

export const leafColorOf = (crown: d.v3f, shade: number) => {
  'use gpu';
  const leaf = crown * (LEVEL * shade);
  return std.mix(leaf, d.vec3f(tone.luminance(leaf)), GREY);
};

const wayOf = (normal: d.v3f, height: number) => {
  'use gpu';
  return std.normalize(normal + d.vec3f(0, std.mix(-0.7, 0.45, std.smoothstep(0, 0.45, height)), 0));
};

export const trunkAround = (xz: d.v2f, n: number) => {
  'use gpu';
  const k = d.u32(n);
  return d.vec2f(trunkOf((d.vec2i(std.floor(xz / GROVE - 0.5)) + d.vec2i(k & 1, k >>> 1)) * GROVE)) + 0.5;
};

/** Bias the normal out from the trunk so light turns continuously around block corners */
export const crownWayAt = (world: d.v3f, trunk: d.v2f, normal: d.v3f, height: number) => {
  'use gpu';
  const out = world.xz - trunk;
  const across = out / std.max(std.length(out), 0.75);
  return wayOf(d.vec3f(across.x, 0, across.y) * 0.8 + normal * 0.2, height);
};

const skyOf = (height: number, shelter: number) => {
  'use gpu';
  return shelter * std.mix(0.15, 1, std.smoothstep(0, 1, height));
};

/** Use local sky exposure up close, where holes interrupt the crown. At distance crown height preserves the lit cap */
const CLOSE = [42, 16] as const;
/** Returns the height used for the crown normal and the visible fraction of sky */
export const placeOf = (world: d.v3f, height: number, shelter: number) => {
  'use gpu';
  const close = std.saturate((CLOSE[0] - std.distance(world, cameras.current.$.position)) / CLOSE[1]);
  return d.vec2f(std.mix(height, shelter, close), std.mix(skyOf(height, shelter), shelter, close));
};

type CrownSunHook = (cell: d.v3f, top: number) => number;
/** The scene supplies the sun sample above the crown at overOf */
export const crownSun = tgpu.slot<CrownSunHook>();
/** Single sun sample including cascades, horizon and clouds */
export const pointSun = tgpu.slot<(position: d.v3f) => number>();

export const overOf = (cell: d.v3f, top: number) => {
  'use gpu';
  const trunk = d.vec2f(trunkOf(d.vec2i(std.floor(cell.xz / GROVE)) * GROVE));
  return d.vec3f(trunk.x + 0.5, cell.y + top + 4, trunk.y + 0.5);
};

/** Pack sunlight at the leaf, sunlight over the crown and transmittance through the leaves above */
export const sunOf = (at: d.v3f, cell: d.v3f, out: d.v3f, top: number) => {
  'use gpu';
  return d.vec3f(shading.sunShare(shading.pointAt(at, out)), crownSun.$(cell, top), std.exp(-THICK * top));
};

const BOUNCE = 0.14;
export const groundLight = (color: d.v3f, normal: d.v3f) => {
  'use gpu';
  const air = shading.settings();
  return color * air.sunColor * (air.sunIntensity * std.max(shading.towardsSun().y, 0) * BOUNCE * (1 - std.normalize(normal).y) * 0.5);
};

/** The canopy also shades the ground that would reflect light back onto the leaf */
export const groundSeen = (sky: number) => {
  'use gpu';
  return std.mix(0.2, 1, std.smoothstep(OPEN[0], OPEN[1], sky));
};

export const leafLit = (color: d.v3f, world: d.v3f, way: d.v3f, sun: d.v3f, sky: number) => {
  'use gpu';
  const normal = std.normalize(way);
  const air = shading.fog.$(shading.pointAt(world, normal));
  const toSun = shading.towardsSun();
  const env = shading.settings();
  const sunlight = env.sunColor * env.sunIntensity;

  const facing = std.dot(normal, toSun);
  // Use local shadow on the back of the crown and under the canopy. An exposed sunward face sees the crown sample
  const open = std.smoothstep(OPEN[0], OPEN[1], sky);
  const passed = std.max(sun.x, sun.y * sun.z);
  const shade = std.mix(sun.x, sun.y, std.smoothstep(-0.7, 0.3, facing) * open);
  const front = std.saturate((facing + BLOCK.wrap) / (1 + BLOCK.wrap)) * shade;

  const toEye = std.normalize(cameras.current.$.position - world);
  const glow = std.pow(std.saturate(-std.dot(toEye, toSun)), 4) * BACK.glow;
  const through = (THROUGH * (color.y * glow) + color * (std.saturate(-0.6 * facing + 0.4) * BACK.far)) * passed;

  const point = shading.pointAt(world, normal);
  const material = materials.matte(color);
  material.occlusion = sky;
  return std.min(
    (shading.ambient.$(material, point) + (color * front + through) * (sunlight * SUN)) * air.through + air.added,
    d.vec3f(65504),
  );
};
