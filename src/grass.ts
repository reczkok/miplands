import { cameras, materials, passes, shading } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { Kind, TREE_SHIFT } from './cells.ts';
import type { Shown } from './faces.ts';
import { bladeOf, BLOOMING, bloomOf, clumpOf, dryOf, heightOf, kindOf, LAWN, unpackLook } from './land.ts';
import { SPAN, type Terrain } from './terrain.ts';

/** Blades grow on the cells this near the eye, thinning towards the edge. */
export const REACH = 40;
const SIDE = REACH * 2;
/** A thick lawn grows on the cells this near the eye, and a thinner one beyond. */
const NEAR = LAWN;
const NEAR_SIDE = NEAR * 2;
const NEAR_BLADES = 28;
const FAR_BLADES = 7;
const BLADES = NEAR_SIDE * NEAR_SIDE * NEAR_BLADES + SIDE * SIDE * FAR_BLADES;

/** A blade's vertices as a strip, across it from -1 to 1 and along it from 0 to 1: five triangles narrowing to a tip. */
const SHAPE = tgpu.const(d.arrayOf(d.vec2f, 7), [
  d.vec2f(-1, 0),
  d.vec2f(1, 0),
  d.vec2f(-0.85, 0.35),
  d.vec2f(0.85, 0.38),
  d.vec2f(-0.55, 0.7),
  d.vec2f(0.5, 0.72),
  d.vec2f(0.05, 1),
]);
/** The eye of a flower's head. */
const EYE = d.vec3f(0.22, 0.14, 0.03);
/** The share of a lawn under crowns over which its flowers thin out and are gone: a wood's floor has none. */
const SHADY = [0.1, 0.3] as const;
/** How far a blade's normal turns across it, so it reads as folded along its middle rather than flat. */
const FOLD = 0.45;
/** The way the wind blows, and how far it leans a blade of unit height. */
const WIND = d.vec2f(0.8, 0.6);

const Blade = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  color: d.vec3f,
  /** How far up the blade, from 0 to 1, and across it, from -1 to 1. */
  up: d.f32,
  side: d.f32,
  /** The blade's normal, from its curve and the fold across it, on one of its two sides. */
  normal: d.vec3f,
  /** The flower's colour, if the blade carries one. */
  petal: d.vec3f,
  /** How deep in the lawn the blade's foot stands, from 0 to 1: how dark its roots are. */
  deep: d.f32,
  /** The share of sunlight that reaches the blade, read once for all of it. */
  sunlit: d.f32,
  /** How much of the sky the blade's foot sees. */
  sky: d.f32,
});
const Seen = d.struct({ color: d.vec4f });
/** Off the screen, where a blade that does not grow puts its vertices. */
const NOWHERE = d.vec4f(0, 0, 2, 1);

/** The blade's share of sunlight while its pixel shades, for the lighting's sun shadow to read. */
const bladeSunlit = tgpu.privateVar(d.f32);
const shadeBlade = tgpu
  .fn([shading.Material, shading.Point], d.vec3f)((material, point) => {
    'use gpu';
    return shading.shade(material, point);
  })
  .with(shading.sunShadow, () => {
    'use gpu';
    return bladeSunlit.$;
  });

/**
 * Creates the grass: thin blades on every cell of turf near the eye, placed in the vertex shader
 * from level 0's columns, so turf dug away or built over loses its blades with its column.
 */
export function create(terrain: Terrain, time: TgpuUniform<d.F32>, shown: TgpuUniform<typeof Shown>) {
  const map = terrain.maps.as('readonly');
  const looked = terrain.looks.as('readonly');
  const { where, shelterAt } = terrain;

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const view = cameras.current.$;
    // The first blades fill the near square thickly, the rest the wider square thinly
    const near = instanceIndex < NEAR_SIDE * NEAR_SIDE * NEAR_BLADES;
    const index = std.select(instanceIndex - NEAR_SIDE * NEAR_SIDE * NEAR_BLADES, instanceIndex, near);
    const per = std.select(d.u32(FAR_BLADES), d.u32(NEAR_BLADES), near);
    const side = std.select(d.u32(SIDE), d.u32(NEAR_SIDE), near);
    const tile = std.intdiv(index, per);
    const placed = d.vec2i(d.i32(tile % side), d.i32(std.intdiv(tile, side))) - d.i32(std.intdiv(side, 2));
    const cell = d.vec2i(std.floor(view.position.xz)) + placed;
    const local = d.vec2u(cell - where.$.levels[0].xy);
    const column = map.$[local.y * SPAN + local.x];
    const centre = d.vec3f(d.f32(cell.x) + 0.5, d.f32(heightOf(column)), d.f32(cell.y) + 0.5);
    const toward = centre - view.position;
    // Only turf in sight grows blades: a cell outside the view's cone costs no more than this
    const turf = kindOf(column) === Kind.grass && column >>> TREE_SHIFT === 0;
    const seen = std.dot(toward, cameras.forwardOf(view)) > std.length(toward) * 0.55 - 1.5;
    if (!turf || !seen) {
      return Blade({ position: NOWHERE, world: centre, color: d.vec3f(), up: 0, side: 0, petal: d.vec3f(), deep: 0, sunlit: 0, sky: 0, normal: d.vec3f() });
    }

    randf.seed3(d.vec3f(d.vec2f(cell), d.f32(index % per) + std.select(0.5, 0, near)));
    const spot = d.vec2f(randf.sample(), randf.sample());
    const turn = randf.sample() * 6.2832;
    const tall = 0.3 + randf.sample() * randf.sample() * 0.75;
    const bend = 0.15 + randf.sample() * 0.45;
    // Neighbouring tufts share a hue, each blade varying a little from it
    const shade = std.mix(std.saturate(perlin2d.sample(d.vec2f(cell) * 0.23 + 5.1) * 0.8 + 0.5), randf.sample(), 0.45);
    const far = randf.sample();
    const blooms = randf.sample();
    // Clumps: a slow noise thins some cells to a few blades and lets others stand thick
    const thick = clumpOf(d.vec2f(cell));

    const foot = centre + d.vec3f(spot.x - 0.5, 0, spot.y - 0.5);
    const away = std.distance(foot.xz, view.position.xz);
    // Fewer blades stand further out, and the thick lawn thins out over the thin one
    const reach = std.select(REACH * (0.3 + 0.7 * far), NEAR * (0.45 + 0.55 * far), near);
    const grown = std.saturate((reach - away) * 0.3) * std.saturate((thick - shade * 0.5) * 3);
    if (grown <= 0) {
      return Blade({ position: NOWHERE, world: foot, color: d.vec3f(), up: 0, side: 0, petal: d.vec3f(), deep: 0, sunlit: 0, sky: 0, normal: d.vec3f() });
    }

    // Only the few blades that might flower look for their colony, out from under the crowns
    const look = unpackLook(looked.$[local.y * SPAN + local.x]);
    let bloom = d.vec4f();
    if (blooms < BLOOMING) bloom = bloomOf(foot.xz);
    const shady = std.smoothstep(SHADY[0], SHADY[1], look.canopy);
    const flower = blooms < bloom.w * BLOOMING * (1 - dryOf(column)) * (1 - shady);
    const shape = SHAPE.$[vertexIndex];
    const gust = perlin2d.sample(foot.xz * 0.05 + time.$ * 0.3 * WIND) * 0.5 + 0.35;
    const flutter = perlin2d.sample(foot.xz * 0.8 + time.$ * 1.9) * 0.07;
    // Wide enough to cover a pixel however far it stands; a flower's stalk opens into its head
    const wide = (0.055 + away * 0.0016) * std.select(d.f32(1), 0.4 + shape.y * 1.2, flower);
    const height = tall * grown * std.select(d.f32(1), d.f32(1.3), flower) * (0.6 + 0.4 * thick);
    // The blade arcs over its face away from the middle of its tuft, and the wind leans it on:
    // its tip reaches out `arc` for each cell it stands, along a curve that keeps its length
    const across = d.vec3f(std.cos(turn), 0, std.sin(turn));
    const facing = d.vec2f(-across.z, across.x);
    const outward = facing * std.select(d.f32(-1), d.f32(1), std.dot(facing, spot - 0.5) >= 0);
    const arc = outward * bend + WIND * (gust * 0.4 + flutter);
    const rise = 1 - 0.5 * bend * bend;
    const up = shape.y;
    const world = foot + across * (shape.x * wide) + d.vec3f(arc.x * up * up, rise * up, arc.y * up * up) * height;
    const along = d.vec3f(arc.x * 2 * up, rise, arc.y * 2 * up);
    return Blade({
      position: view.viewProjection * d.vec4f(world, 1),
      world,
      color: bladeOf(look.color, dryOf(column), shade),
      up,
      side: shape.x,
      normal: std.normalize(std.normalize(std.cross(along, across)) + across * (shape.x * FOLD)),
      petal: std.select(d.vec3f(), bloom.xyz, flower),
      deep: std.saturate(thick - 0.35) * std.select(0.5, 1, near),
      // Half way up the blade, where a shadow's edge crosses it
      sunlit: shading.sunShare(shading.pointAt(foot + d.vec3f(0, height * 0.5, 0), d.vec3f(0, 1, 0))),
      sky: shelterAt(foot + d.vec3f(0, 0.5, 0), d.f32(1)),
    });
  };

  const pixelOf = (blade: d.Infer<typeof Blade>) => {
    'use gpu';
    // A blade is dark where the others hide its foot, the more so in a thick clump, and glows
    // when the sun shines through it
    const open = std.pow(std.saturate(blade.up), 0.7);
    // A light midrib and darker edges, so a blade seen from above reads as a leaf, not a shard
    const rib = 1 - 0.3 * blade.side * blade.side + 0.12 * std.saturate(1 - std.abs(blade.side) * 5);
    const darkened = std.mix(std.mix(0.4, 0.16, blade.deep), 1.05, open);
    let color = blade.color * darkened * rib;
    if (blade.petal.x > 0 && blade.up > 0.7) {
      // A flower's head: a dark eye ringed by petals, deeper towards their tips, shaded as its blade
      const ring = std.length(d.vec2f(blade.side * 1.4, (blade.up - 0.83) * 7));
      color = std.mix(EYE, blade.petal * (1.1 - 0.35 * std.saturate(ring - 0.5)), std.smoothstep(0.25, 0.4, ring)) * darkened;
    }
    const sun = shading.towardsSun();
    // A blade is thin enough that the sun lights both its sides: it shades as its side towards the
    // sun, lifted a little towards the sky as a lawn is lit, so a blade edge-on to the sun is dark
    let side = std.copy(blade.normal);
    if (std.dot(side, sun) < 0) side = std.neg(side);
    const point = shading.pointAt(blade.world, std.normalize(side + d.vec3f(0, 0.6, 0)));
    const air = shading.settings();
    const through = std.pow(std.saturate(-std.dot(point.view, sun)), 4) * blade.up * blade.sunlit;
    const material = materials.matte(color);
    material.occlusion = (0.25 + 0.75 * open) * blade.sky;
    bladeSunlit.$ = blade.sunlit;
    let lit = shadeBlade(material, point) + color * air.sunColor * (air.sunIntensity * through * 0.22);
    if (shown.$.levels === 1) lit = d.vec3f(0.9 * (0.3 + 0.7 * blade.up));
    return Seen({ color: d.vec4f(lit, 1) });
  };

  return {
    drawing: passes.drawing({
      label: 'grass',
      Vertex: Blade,
      at,
      pixelOf,
      color: passes.shaded,
      primitive: { topology: 'triangle-strip', cullMode: 'none' },
      draw: (pass) => pass.draw(7, BLADES),
    }),
  };
}
