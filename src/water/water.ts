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

/**
 * The brightest a channel of the picture TAA and bloom read may be: a value past what a half
 * float holds would spread through them as a blot.
 */
const BRIGHTEST = 4096;
const Seen = d.struct({ color: d.vec4f });
/** A corner of the screen's triangle, as `passes.fullScreen` lays it, with the water over the eye, the same for every pixel. */
const Corner = d.struct({ position: d.vec4f, uv: d.vec2f, eye: d.vec2f });

/** Whether a float is a number, read from its bits, which fast maths cannot fold away. */
const finite = (value: number) => {
  'use gpu';
  return (std.bitcastF32toU32(value) & 0x7f800000) !== 0x7f800000;
};

/**
 * The colour the picture holds for a pixel: one that is not finite, which no surface should
 * make, turns black, and a brighter one stops at `BRIGHTEST`. Its alpha holds how much of the
 * pixel moving water covers, over which translucent drawings blend their own cover, for TAA.
 */
const seen = (color: d.v3f, moving: number) => {
  'use gpu';
  const kept = finite(color.x) && finite(color.y) && finite(color.z);
  return Seen({ color: d.vec4f(std.select(d.vec3f(), std.clamp(color, d.vec3f(), d.vec3f(BRIGHTEST)), kept), moving) });
};

/**
 * Creates the water: over the window, the surface the fluid's columns hold, drawn into the
 * waterline; beyond it, what the maps' water words hold, from the level the land there is drawn
 * from: one plane at sea level where they hold the sea, and tops over the cells into the waterline
 * where they hold water at another height. Either is laid over the finished land wherever the
 * land's depth lies under it. Seen from under the surface, the water tints and dims everything.
 */
export function create(
  root: TgpuRoot,
  land: opticsOf.Land,
  terrain: Terrain,
  time: TgpuUniform<d.F32>,
  clouds: {
    /** The clouds a ray from a point meets, as light and cover, for the sea to mirror. */
    readonly mirrored: (from: d.v3f, direction: d.v3f) => d.v4f;
    /** The clouds before a pixel's land, by its place and depth, as light and what they let through. */
    readonly over: (uv: d.v2f, depth: number) => d.v4f;
    /** The weather, for how far the night has come. */
    readonly weather: TgpuBuffer<typeof Weather> & UniformFlag;
  },
  fluid: Fluid,
  shown: TgpuUniform<typeof Shown>,
  faces: {
    /** The finer and coarser levels whose land a pixel may draw at a depth, with the nearest depth its fades laid. */
    readonly levelsAt: (pixel: d.v2f, land: number, nearer: number) => d.v2i;
  },
  caustics: Caustics,
  { shafts = true }: {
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

  /**
   * The land at a pixel with the water over it, if any: seen from under the surface, the water
   * tints and dims it and no cloud lies before it; from over it, the clouds lie over the land and
   * the sea alike, and water under a veil of cloud keeps its history as the cloud does.
   */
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
      return seen(under.beneath(ray.origin, ray.direction, landed.xyz, depth === cameras.farDepth(), reach, lens.surface, ndc) * meniscus, 1);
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
    /** The land's targets the sea reads, for the pass that draws it to share and to replace on a resize. */
    part: over.part,
    /**
     * The sea's surface in the depth buffer, drawn after the sea, which reads the land's depth: TAA
     * then moves a water pixel's history with the water, not with the bed under it.
     */
    surface: surface.surface,
    /** The land's depth the far water's boxes read, for their pass to share and to replace on a resize. */
    beds: surface.beds,
    /**
     * The far water as boxes into the waterline the sea reads, in a pass of their own whose depth
     * starts clear, so the nearest box's fragment holds each pixel; each drops behind the land.
     */
    tops: surface.tops,
    /** The boxes in depth alone, as the sea's surface is. */
    topsDepth: surface.topsDepth,
    /** Lists the far water's boxes again where the terrain or the window changed them, as `surface.record` says. */
    record: surface.record,
    /**
     * The run list, read back: how many runs the draws read, the room it has, and how many runs
     * found no room since the sea was made, none, or its water may break.
     */
    runs: surface.runs,
    /** What the cell at an index of the levels' maps holds, its ground the stretch its water lies on. */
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
      inject: () => (cfg) => cfg.with(shading.ambient, over.mirror).with(shading.reflect, over.glint).with(shading.attenuation, over.pointReach),
      draw: (pass) => pass.draw(3),
    }),
  };
}
