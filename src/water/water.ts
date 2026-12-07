import { cameras, passes, shading } from '@typegpu/kit';
import { d, std, type TgpuBuffer, type TgpuRoot, type TgpuUniform, type UniformFlag } from 'typegpu';
import type { Shown } from '../render/faces.ts';
import type { Weather } from '../render/sheet.ts';
import type { Terrain } from '../terrain/terrain.ts';
import * as beneathOf from './beneath.ts';
import type { Caustics } from './caustics.ts';
import { waveOf, type Fluid } from './fluid.ts';
import * as heldOf from './held.ts';
import * as opticsOf from './optics.ts';
import * as planeOf from './plane.ts';
import * as surfaceOf from './surface.ts';

export { kindOf, kindWord, RUN_FIELDS, RunKind } from './surface.ts';

/** Clamp HDR input before TAA and bloom can spread an overflow to neighbouring pixels */
const BRIGHTEST = 4096;
const Seen = d.struct({ color: d.vec4f });
const Corner = d.struct({ position: d.vec4f, uv: d.vec2f, eye: d.vec2f });

/** Inspect exponent bits so fast-math optimisations cannot fold the finite check away */
const finite = (value: number) => {
  'use gpu';
  return (std.bitcastF32toU32(value) & 0x7f800000) !== 0x7f800000;
};

/** Alpha carries moving-water coverage into TAA. Filter nonfinite colour before bloom can spread it */
const seen = (color: d.v3f, moving: number) => {
  'use gpu';
  const kept = finite(color.x) && finite(color.y) && finite(color.z);
  return Seen({ color: d.vec4f(std.select(d.vec3f(), std.clamp(color, d.vec3f(), d.vec3f(BRIGHTEST)), kept), moving) });
};

/** Composite the sea against the land depth and the nearest surface drawn into the waterline */
export function create(
  root: TgpuRoot,
  land: opticsOf.Land,
  terrain: Terrain,
  time: TgpuUniform<d.F32>,
  clouds: {
    readonly mirrored: (from: d.v3f, direction: d.v3f) => d.v4f;
    /** The clouds before a pixel's land, by its place and depth, as light and what they let through */
    readonly over: (uv: d.v2f, depth: number) => d.v4f;
    readonly weather: TgpuBuffer<typeof Weather> & UniformFlag;
  },
  fluid: Fluid,
  shown: TgpuUniform<typeof Shown>,
  faces: {
    /** The finer and coarser levels whose land a pixel may draw at a depth, with the nearest depth its fades laid */
    readonly levelsAt: (pixel: d.v2f, land: number, nearer: number) => d.v2i;
  },
  caustics: Caustics,
  {
    shafts = true,
  }: {
    /** Hangs shafts of sunlight in the water under its surface. Default on. */
    shafts?: boolean;
  } = {},
) {
  const maps = heldOf.create(terrain, fluid, shown);
  const surface = surfaceOf.create(root, land, terrain, fluid, maps, faces);
  const plane = planeOf.create(fluid, maps);
  const under = beneathOf.create(fluid, maps, caustics, time, clouds.weather, shown, shafts);
  const over = opticsOf.create(land, terrain, time, clouds, fluid, shown, faces, maps, plane);
  const { scenery } = opticsOf;

  const pixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const view = cameras.current.$;
    const ndc = d.vec2f(corner.uv.x * 2 - 1, 1 - corner.uv.y * 2);
    const ray = cameras.rayOf(view, ndc);
    const pixel = d.vec2i(corner.position.xy);
    const depth = std.textureLoad(scenery.$.depth, pixel, 0);
    const landed = std.textureLoad(scenery.$.land, pixel, 0);
    const reach = cameras.distanceOf(view, depth) / std.dot(ray.direction, cameras.forwardOf(view));
    const wave = waveOf(std.textureLoad(scenery.$.waterline, pixel, 0));
    const lens = under.lensAt(ray, depth, reach, wave.distance, corner.eye);
    const meniscus = beneathOf.meniscusAt(lens.meniscus);
    if (lens.sunken) {
      return seen(
        under.beneath(ray.origin, ray.direction, landed.xyz, depth === cameras.farDepth(), reach, lens.surface, ndc) * meniscus,
        1,
      );
    }
    let color = d.vec3f(landed.xyz);
    let covered = d.f32(0);

    // From an eye just under the water, the ray rose through the surface before the near plane
    if (view.position.y >= lens.over) {
      const water = over.above(ray, corner.position.xy, depth, landed, reach, wave);
      color = d.vec3f(water.color);
      covered = water.covered;
    }
    const cloud = clouds.over(corner.uv, depth);
    return seen((color * cloud.w + cloud.xyz) * meniscus, covered * cloud.w);
  };

  return {
    part: over.part,
    /** Draw surface depth after compositing against the land depth. TAA uses the resulting depth */
    surface: surface.surface,
    beds: surface.beds,
    /** Draw far boxes into the waterline with their own depth attachment */
    tops: surface.tops,
    topsDepth: surface.topsDepth,
    record: surface.record,
    runs: surface.runs,
    heldIn: maps.heldIn,
    initAsync: surface.initAsync,
    destroy: surface.destroy,
    drawing: passes.drawing({
      label: 'sea',
      Vertex: Corner,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        const corner = passes.fullScreen.at(vertexIndex, instanceIndex);
        return Corner({ position: corner.position, uv: corner.uv, eye: under.eyeOver() });
      },
      pixelOf,
      flat: ['eye'],
      color: passes.shaded,
      inject: () => (cfg) =>
        cfg.with(shading.ambient, over.mirror).with(shading.reflect, over.glint).with(shading.attenuation, over.pointReach),
      draw: (pass) => pass.draw(3),
    }),
  };
}
