import { cameras, materials, passes, shading } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { turfOf } from './faces.ts';
import { Kind, TREE_SHIFT } from './cells.ts';
import { clumpOf, dryOf, heightOf, kindOf, LAWN } from './land.ts';
import { SPAN, type Terrain } from './terrain.ts';

/** Blades grow on the cells this near the eye, thinning towards the edge. */
const REACH = 40;
const SIDE = REACH * 2;
/** A thick lawn grows on the cells this near the eye, and a thinner one beyond. */
const NEAR = LAWN;
const NEAR_SIDE = NEAR * 2;
const NEAR_BLADES = 28;
const FAR_BLADES = 7;
const BLADES = NEAR_SIDE * NEAR_SIDE * NEAR_BLADES + SIDE * SIDE * FAR_BLADES;
/** One blade in this many carries a flower. */
const FLOWERS = 300;

/** A blade's vertices as a strip, across it from -1 to 1 and up it from 0 to 1: three triangles. */
const SHAPE = tgpu.const(d.arrayOf(d.vec2f, 5), [
  d.vec2f(-1, 0),
  d.vec2f(1, 0),
  d.vec2f(-0.8, 0.5),
  d.vec2f(0.75, 0.55),
  d.vec2f(0.1, 1),
]);
const PETALS = tgpu.const(d.arrayOf(d.vec3f, 3), [
  d.vec3f(0.85, 0.82, 0.7),
  d.vec3f(0.9, 0.6, 0.08),
  d.vec3f(0.45, 0.25, 0.75),
]);
/** Blades vary between these, and towards straw where the land is dry. */
const LUSH = d.vec3f(0.04, 0.125, 0.02);
const YOUNG = d.vec3f(0.12, 0.19, 0.028);
/** The way the wind blows, and how far it leans a blade of unit height. */
const WIND = d.vec2f(0.8, 0.6);

const Blade = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  color: d.vec3f,
  /** How far up the blade, from 0 to 1. */
  up: d.f32,
  /** The flower's colour, if the blade carries one. */
  petal: d.vec3f,
  /** How deep in the lawn the blade's foot stands, from 0 to 1: how dark its roots are. */
  deep: d.f32,
  /** The share of sunlight that reaches the blade, read once for all of it. */
  sunlit: d.f32,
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
export function create(terrain: Terrain, time: TgpuUniform<d.F32>, showLevels: TgpuUniform<d.U32>) {
  const map = terrain.maps.as('readonly');
  const { where } = terrain;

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
      return Blade({ position: NOWHERE, world: centre, color: d.vec3f(), up: 0, petal: d.vec3f(), deep: 0, sunlit: 0 });
    }

    randf.seed3(d.vec3f(d.vec2f(cell), d.f32(index % per) + std.select(0.5, 0, near)));
    const spot = d.vec2f(randf.sample(), randf.sample());
    const turn = randf.sample() * 6.2832;
    const tall = 0.3 + randf.sample() * randf.sample() * 0.75;
    const shade = randf.sample();
    const far = randf.sample();
    const pick = d.u32(randf.sample() * FLOWERS * 3);
    // Clumps: a slow noise thins some cells to a few blades and lets others stand thick
    const thick = clumpOf(d.vec2f(cell));

    const foot = centre + d.vec3f(spot.x - 0.5, 0, spot.y - 0.5);
    const away = std.distance(foot.xz, view.position.xz);
    // Fewer blades stand further out, and the thick lawn thins out over the thin one
    const reach = std.select(REACH * (0.3 + 0.7 * far), NEAR * (0.45 + 0.55 * far), near);
    const grown = std.saturate((reach - away) * 0.3) * std.saturate((thick - shade * 0.5) * 3);
    if (grown <= 0) {
      return Blade({ position: NOWHERE, world: foot, color: d.vec3f(), up: 0, petal: d.vec3f(), deep: 0, sunlit: 0 });
    }

    const flower = pick < 3;
    const shape = SHAPE.$[vertexIndex];
    const gust = perlin2d.sample(foot.xz * 0.05 + time.$ * 0.3 * WIND) * 0.5 + 0.35;
    const flutter = perlin2d.sample(foot.xz * 0.8 + time.$ * 1.9) * 0.07;
    const lean = WIND * (gust * 0.4 + flutter) * shape.y * shape.y;
    // Wide enough to cover a pixel however far it stands; a flower's stalk opens into its head
    const wide = (0.055 + away * 0.0016) * std.select(d.f32(1), 0.4 + shape.y * 1.2, flower);
    const height = tall * grown * std.select(d.f32(1), d.f32(1.3), flower) * (0.6 + 0.4 * thick);
    const world =
      foot +
      d.vec3f(std.cos(turn), 0, std.sin(turn)) * (shape.x * wide) +
      d.vec3f(lean.x, shape.y, lean.y) * height;
    return Blade({
      position: view.viewProjection * d.vec4f(world, 1),
      world,
      color: std.mix(std.mix(LUSH, YOUNG, shade), turfOf(dryOf(column)), 0.3 + dryOf(column) * 0.7),
      up: shape.y,
      petal: std.select(d.vec3f(), PETALS.$[pick], flower),
      deep: std.saturate(thick - 0.35) * std.select(0.5, 1, near),
      // Half way up the blade, where a shadow's edge crosses it
      sunlit: shading.sunShare(shading.pointAt(foot + d.vec3f(0, height * 0.5, 0), d.vec3f(0, 1, 0))),
    });
  };

  const pixelOf = (blade: d.Infer<typeof Blade>) => {
    'use gpu';
    // A blade is dark where the others hide its foot, the more so in a thick clump, and glows
    // when the sun shines through it
    const open = std.pow(std.saturate(blade.up), 0.7);
    let color = blade.color * std.mix(std.mix(0.4, 0.16, blade.deep), 1.15, open);
    if (blade.petal.x > 0 && blade.up > 0.7) color = d.vec3f(blade.petal);
    const sun = shading.towardsSun();
    const normal = std.normalize(d.vec3f(0, 1, 0) + sun * (0.3 * blade.up));
    const point = shading.pointAt(blade.world, normal);
    const air = shading.settings();
    const through = std.pow(std.saturate(-std.dot(point.view, sun)), 4) * blade.up * blade.sunlit;
    const material = materials.matte(color);
    material.occlusion = 0.25 + 0.75 * open;
    bladeSunlit.$ = blade.sunlit;
    let lit = shadeBlade(material, point) + color * air.sunColor * (air.sunIntensity * through * 0.22);
    if (showLevels.$ === 1) lit = d.vec3f(0.9 * (0.3 + 0.7 * blade.up));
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
      draw: (pass) => pass.draw(5, BLADES),
    }),
  };
}
