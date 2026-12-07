import { pigment } from '../world/pigment.ts';
import { cameras, materials, passes, shading } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { TREE_SHIFT } from '../world/cells.ts';
import { heightOf, kindOf, pebbleOf, strewnOf, unpackLook } from '../world/land.ts';
import { GAIN as GI_GAIN, PLANE as GI_PLANE } from '../terrain/core/gi.ts';
import { SPAN, type Terrain } from '../terrain/terrain.ts';
import type { Shown } from './lod.ts';
import { surfaceSun } from './surface.ts';

/** Pebbles lie on the cells this near the eye, shrinking away over the last quarter. */
export const REACH = 20;
const SIDE = REACH * 2;
/** Places for a pebble on each cell, filled as thickly as the ground strews them. */
const PER = 4;
/**
 * The share of the ground pebbles cover where they lie thickest, which the land takes on in their
 * colour as they shrink away.
 */
export const COVER = 0.25;

/** The footprint and cleft top of a Bracken pebble. */
const CORNERS = tgpu.const(d.arrayOf(d.vec3f, 10), [
  d.vec3f(-0.94, -0.04, -0.30), d.vec3f(-0.55, -0.04, -0.90), d.vec3f(0.45, -0.04, -0.93),
  d.vec3f(1, -0.04, 0.06), d.vec3f(0.54, -0.04, 0.87), d.vec3f(-0.46, -0.04, 0.85),
  d.vec3f(-0.58, 0.55, -0.22), d.vec3f(0.34, 0.62, -0.56),
  d.vec3f(0.55, 0.62, 0.20), d.vec3f(-0.20, 0.44, 0.56),
]);
// A broad cleft top rests on an irregular, six-sided footprint. The buried base needs no triangles.
const VERTICES = 36;
const FACES = tgpu.const(d.arrayOf(d.u32, VERTICES), [
  6,8,7, 6,9,8, 0,6,1, 1,6,7, 1,7,2, 2,7,3, 3,7,8, 3,8,4, 4,8,9, 4,9,5, 5,9,0, 0,9,6,
]);

/**
 * A corner of a pebble stretched by `stretch`, turned about the vertical by the angle whose cosine
 * and sine `turn` holds, and set at `middle`.
 */
const cornerOf = (corner: number, stretch: d.v3f, turn: d.v2f, middle: d.v3f) => {
  'use gpu';
  const p = CORNERS.$[corner] * stretch;
  return middle + d.vec3f(p.x * turn.x - p.z * turn.y, p.y, p.x * turn.y + p.z * turn.x);
};

const SHALE = pigment('shale');
const FLINT = pigment('flint');
const IRON = pigment('iron');

const Pebble = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /** The normal of the pebble's face, the same at its three corners. */
  normal: d.vec3f,
  color: d.vec3f,
  uv: d.vec2f,
  /** How much of the sky the pebble sees. */
  sky: d.f32,
});
const Seen = d.struct({ color: d.vec4f });
const NOWHERE = d.vec4f(0, 0, 2, 1);

/**
 * Creates the pebbles: small stones strewn on the beaches, under the cliffs and over stony floors
 * near the eye, placed in the vertex shader from level 0's columns and looks like the grass.
 */
export function create(terrain: Terrain, propInk: (uv: d.v2f) => d.v4f, shown: TgpuUniform<typeof Shown>) {
  const map = terrain.maps.as('readonly');
  const looked = terrain.looks.as('readonly');
  const { where, shelterAt, clearTo, bounceAt, fieldIn } = terrain;

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const view = cameras.current.$;
    const tile = std.intdiv(instanceIndex, PER);
    const cell = d.vec2i(std.floor(view.position.xz)) + d.vec2i(d.i32(tile % SIDE), d.i32(std.intdiv(tile, SIDE))) - REACH;
    const local = d.vec2u(cell - where.$.levels[0].xy);
    const column = map.$[local.y * SPAN + local.x];
    const kind = kindOf(column);
    const top = d.f32(heightOf(column));
    randf.seed3(d.vec3f(d.vec2f(cell), d.f32(instanceIndex % PER) + 0.25));
    const chance = randf.sample();
    const spot = d.vec2f(randf.sample(), randf.sample()) * 0.8 + 0.1;
    const centre = d.vec2f(cell) + spot;
    const away = std.distance(centre, view.position.xz);
    const look = unpackLook(looked.$[local.y * SPAN + local.x]);
    const strewn = strewnOf(kind, top, look.rock);
    const shown = std.saturate((REACH - away) / (REACH * 0.25));
    if (chance >= strewn || shown <= 0 || column >>> TREE_SHIFT !== 0) {
      return Pebble({ position: NOWHERE, world: d.vec3f(), normal: d.vec3f(), color: d.vec3f(), uv: d.vec2f(), sky: 0 });
    }

    // Mostly gravel, a few stones; each flattened, turned and sunk half into the ground
    const grade = randf.sample();
    const size = (0.05 + 0.2 * grade * grade * grade) * shown;
    const angle = randf.sample() * 6.2832;
    const turn = d.vec2f(std.cos(angle), std.sin(angle));
    const stretch = d.vec3f(1 + 0.5 * randf.sample(), 0.3 + 0.2 * randf.sample(), 0.8) * size;
    const tone = 0.72 + 0.56 * randf.sample();
    const middle = d.vec3f(centre.x, top, centre.y);
    const first = std.intdiv(vertexIndex, 3) * 3;
    const a = cornerOf(FACES.$[first], stretch, turn, middle);
    const b = cornerOf(FACES.$[first + 1], stretch, turn, middle);
    const c = cornerOf(FACES.$[first + 2], stretch, turn, middle);
    const world = cornerOf(FACES.$[vertexIndex], stretch, turn, middle);
    let normal = std.normalize(std.cross(b - a, c - a));
    if (std.dot(normal, (a + b + c) / 3 - middle) < 0) normal = std.neg(normal);
    let color = pebbleOf(kind, look.color) * tone;
    const stone = std.select(std.mix(FLINT, SHALE, grade), IRON, chance < strewn * 0.19);
    color = std.mix(stone, color, 0.18);
    const localUV = CORNERS.$[FACES.$[vertexIndex]].xz * 0.46 + 0.5;
    return Pebble({
      position: view.viewProjection * d.vec4f(world, 1),
      world,
      normal,
      color,
      uv: d.vec2f(localUV),
      sky: shelterAt(middle + d.vec3f(0, 0.5, 0), d.f32(1)),
    });
  };

  const pixelOf = (pebble: d.Infer<typeof Pebble>) => {
    'use gpu';
    let color = d.vec3f(pebble.color);
    let surface = std.normalize(pebble.normal);
    const chip = propInk(pebble.uv).w;
    color *= 0.58 + chip * 0.90;
    // A shallow mineral lip changes the lit surface at the boundary of a painted chip.
    const raised = pebble.world + surface * (chip * 0.007);
    const slope = std.cross(std.dpdx(raised), std.dpdy(raised));
    let cut = std.normalize(std.select(surface, slope, std.dot(slope, slope) > 0));
    if (std.dot(cut, surface) < 0) cut = std.neg(cut);
    surface = std.normalize(surface + cut * 0.6 + d.vec3f(0, 0.28, 0));
    const material = materials.matte(color);
    material.roughness = 0.9;
    material.occlusion = pebble.sky;
    let lit = shading.shade(material, shading.pointAt(pebble.world, surface));
    if (shown.$.gi > 0) {
      const bounced = shown.$.gi * fieldIn(pebble.world);
      if (bounced > 0) {
        const air = shading.settings();
        const own = air.sunColor * (air.sunIntensity * std.max(shading.towardsSun().y, 0) * std.max(surfaceSun.$, 0));
        const around = std.max(bounceAt(pebble.world, d.vec3f(0, 1, 0), shown.$.giFrom) - color * own * GI_PLANE, d.vec3f());
        lit += color * around * (GI_GAIN * bounced * 0.9);
      }
    }
    return Seen({ color: d.vec4f(lit, 1) });
  };

  /** GI-gated voxel occlusion for point lights on pebbles. */
  const pointReach: shading.AttenuationHook = (point, toLight, distance, range, _slot) => {
    'use gpu';
    if (std.dot(point.normal, toLight) <= 0) return d.f32(0);
    const fall = shading.falloff(distance, range);
    if (fall <= 0) return d.f32(0);
    if (shown.$.gi <= 0 || distance <= 0.35 || range > 40) return fall;
    return fall * clearTo(point.position + d.vec3f(0, 0.10, 0), toLight, std.max(distance - 0.04, 0), d.f32(0));
  };

  return {
    drawing: passes.drawing({
      label: 'pebbles',
      Vertex: Pebble,
      at,
      pixelOf,
      color: passes.shaded,
      inject: () => (cfg) => cfg.with(shading.attenuation, pointReach),
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      draw: (pass) => pass.draw(VERTICES, SIDE * SIDE * PER),
    }),
  };
}
