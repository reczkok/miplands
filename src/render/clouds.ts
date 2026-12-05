import { exposure, shading, type Frame, type Inject } from '@typegpu/kit';
import { d, std, tgpu, type TgpuBuffer, type TgpuComputePipeline, type TgpuRoot, type UniformFlag } from 'typegpu';
import type { Boxes } from './boxes.ts';
import * as bakesOf from './clouds/bakes.ts';
import * as farOf from './clouds/far.ts';
import { BASE_Y, CUBE, FAR_N, FAR_SNAP, FAR_STRAY, Field, N, SNAP, STRAY, WIND, windowFor, type Window } from './clouds/field.ts';
import { EYE_STEPS, FAR_EYE_STEPS, heapFloorAt, highOver, lightWith, marchOf, SIGMA } from './clouds/light.ts';
import * as listedOf from './clouds/listed.ts';
import * as nearOf from './clouds/near.ts';
import type { Banks, Weather } from './sheet.ts';

export { BASE_Y, CUBE } from './clouds/field.ts';
export { groundUnderCloud, lightWith, marchOf, skyOverCloud } from './clouds/light.ts';

/**
 * Low heaped cloud over the land: a field of 16-cell cubes around the eye, grown on the GPU from
 * seeds scattered by how cloudy a region is, drifting with the wind. Its cubes that face the air
 * draw as raster boxes, so their stepped outline is exact at full resolution, and each is shaded
 * from the field's volume rather than its faces. Past the cubes two far levels draw the same
 * columns as one box each, out to the land's edge.
 */

/**
 * The most the field lists: cubes facing the air, and the fine and the coarse level's columns.
 * Each is a budget: past it the rest go unlisted until the next gather, and `capacity` reports
 * them.
 */
export const ROOMS = { cubes: 80_000, fine: 200_000, coarse: 200_000 } as const;
export type Rooms = { readonly [K in keyof typeof ROOMS]: number };

/**
 * The veil of being inside a cloud: none until the eye is in a cube, thickening as it goes deeper
 * over `VEIL_DEEP` cells to at most `VEIL_MOST`, the cloud's light inside it dimmed by `VEIL_DIM`
 * and greyed by `VEIL_GREY`.
 */
const VEIL_MOST = 0.7;
const VEIL_DIM = 0.8;
const VEIL_GREY = 0.35;
/**
 * From inside a cloud, or near enough a cube that the camera's near plane, at most 3 cells out,
 * may cut its face away, the most the cloud between the eye and a cube's face veils it, over how
 * many steps.
 */
const WALLS_NEAR = 4;
const WALLS_MOST = 0.6;
const WALL_STEPS = 8;
const LUMA = d.vec3f(0.2126, 0.7152, 0.0722);

/**
 * Creates the field round the eye, its lists as big as `rooms` says: its kernels, its drawings,
 * which shade the cubes and the far columns from the field's volume, and the share of the sun
 * they let through to the land under them. Where the land's shadow lies rides in `weather`.
 */
export function create(root: TgpuRoot, weather: TgpuBuffer<typeof Weather> & UniformFlag, boxes: Boxes, rooms: Rooms = ROOMS) {
  const field = root.createUniform(Field);
  const held = weather.as('uniform');
  const near = nearOf.create(root, field, rooms.cubes);
  const far = farOf.create(root, field, [rooms.fine, rooms.coarse]);
  const bakes = bakesOf.create(root, field, held, { densityAt: near.densityAt, farDensityAt: far.densityAt, wrapped: near.wrapped, findEye: near.findEye });

  /** The sun's colour on the banks, which see it set after the land, and the sky's light over and under them, found where the sky is baked. */
  const heapSun = () => {
    'use gpu';
    return d.vec3f(held.$.heapSun);
  };
  const skyOf = () => {
    'use gpu';
    return d.vec3f(held.$.heapSky);
  };
  const groundOf = () => {
    'use gpu';
    return d.vec3f(held.$.heapGround);
  };
  /** How high in its heap a point of the box being shaded stands, from the floor its list gave. */
  const highOf = (at: d.v3f) => {
    'use gpu';
    return highOver(at, listedOf.heap.$.x);
  };
  /** A far column's cloud at a height over its floor, from 0 to 1, its top blended over a few cells as the far levels' density blends it. */
  const underTop = (layer: number) => {
    'use gpu';
    const top = (listedOf.heap.$.y - BASE_Y) / CUBE;
    return 1 - std.smoothstep(top - 0.375, top + 0.375, layer);
  };
  /**
   * The far levels' cloud round a point, from its columns and its own column's floor and top rather
   * than six samples: what the cloud is lit from 2 km out and further.
   */
  const farAround = (at: d.v3f, _normal: d.v3f) => {
    'use gpu';
    const layer = (at.y - BASE_Y) / CUBE;
    const floor = (listedOf.heap.$.x - BASE_Y) / CUBE;
    const under = std.smoothstep(floor - 0.375, floor + 0.375, layer - 0.8);
    return far.fillAt(at) + underTop(layer + 0.8) + under;
  };
  /** The far levels' cloud over a point, from its own column's top: half of it on a side face, which lies between the column and the air. */
  const farOver = (at: d.v3f, normal: d.v3f) => {
    'use gpu';
    const layer = (at.y - BASE_Y) / CUBE;
    const share = std.select(d.f32(0.5), d.f32(1), std.abs(normal.y) > 0.5);
    return (underTop(layer + 1.2) + underTop(layer + 2.6) + underTop(layer + 4.5)) * share;
  };
  const nearLight = lightWith(near.densityAt, bakes.sunDepthAt, marchOf(EYE_STEPS, near.densityAt), highOf, heapSun, { skyOf, groundOf });
  const farLight = lightWith(far.densityAt, bakes.farSunDepthAt, marchOf(FAR_EYE_STEPS, far.densityAt), highOf, heapSun, { skyOf, groundOf, aroundOf: farAround, overOf: farOver });
  /** A light under the air between it and the eye. */
  const hazed = (lit: d.v3f, point: shading.Point) => {
    'use gpu';
    const air = shading.fog.$(point);
    return lit * air.through + air.added;
  };
  /**
   * The cloud's light inside it at the eye, before exposure: at its faces as they are lit, greying
   * and darkening as the eye goes deeper. A kernel finds it once a frame, for `veil` and the cubes'
   * walls to read.
   */
  const inside = root.createBuffer(d.vec4f).$usage('storage');
  const insideOut = inside.as('mutable');
  const insideIn = inside.as('readonly');
  const insideLight = () => {
    'use gpu';
    return insideIn.$.xyz;
  };
  /** The kernel that lights the inside, once `light` is given the scene's light. */
  let lightsInside: TgpuComputePipeline | undefined;
  const shade = (point: shading.Point) => {
    'use gpu';
    const at = point.position - field.$.drift;
    let lit = nearLight(at, point.normal, point.view);
    // From inside a cloud the cloud between the eye and a cube's face veils it in the cloud's
    // light where the eye is, so the faces past the one the eye came through carry on its light
    if (near.closest() < WALLS_NEAR) {
      const toEye = field.$.eye - at;
      const step = std.length(toEye) / WALL_STEPS;
      let depth = d.f32(0);
      for (let i = 0; i < WALL_STEPS; i++) depth += near.densityAt(at + toEye * ((d.f32(i) + 0.5) / WALL_STEPS));
      lit = std.mix(lit, insideLight(), WALLS_MOST * (1 - std.exp(-(depth * step * SIGMA) / CUBE)));
    }
    return hazed(lit, point);
  };
  const farShade = (point: shading.Point) => {
    'use gpu';
    return hazed(farLight(point.position - field.$.drift, point.normal, point.view), point);
  };
  const cubes = listedOf.create(root, boxes, { label: 'cloud cubes', most: rooms.cubes, ...near.drawn, shade });
  // Both far levels in one list, the fine level's entries first, so one pipeline shades them
  const columns = listedOf.create(root, boxes, { label: 'far clouds', most: rooms.fine + rooms.coarse, ...far.columns, shade: farShade });
  const lists = [cubes, columns] as const;

  /**
   * Veils the exposed picture with the cloud's light inside it while the eye is in a cube,
   * thicker the deeper in it is, never so thick that what lies past it hides.
   */
  const veil = (color: d.v3f) => {
    'use gpu';
    const deep = near.deep();
    if (deep <= 0) return d.vec3f(color);
    return std.mix(color, insideLight() * exposure.current.$, VEIL_MOST * std.smoothstep(0, nearOf.VEIL_DEEP, deep));
  };

  /** The windows' lowest columns, the cubes', the fine level's and the coarse level's. */
  let windows: { low: Window; fine: Window; coarse: Window } | undefined;
  let drift: readonly [number, number] = [0, 0];

  return {
    /**
     * Makes the kernel that lights the cloud round the eye once a frame, filled by `inject`, the
     * scene's light: made after the clouds, as it reads their shadow. Call it once, before the
     * clouds compile; until then `veil` and the cubes' walls read no light.
     */
    light(inject: Inject) {
      lightsInside ??= root.pipe(inject).createComputePipeline({
        compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
          'use gpu';
          // The cubes' own light at the eye, on a side face seen across the sun, in the heap over its column
          const eye = field.$.eye;
          listedOf.heap.$ = d.vec2f(heapFloorAt(std.floor(eye.xz / CUBE)), 0);
          const sun = shading.towardsSun();
          const across = std.normalize(d.vec3f(sun.z, 0, -sun.x) + d.vec3f(1e-4, 0, 0));
          const deeper = std.smoothstep(0, nearOf.VEIL_DEEP, near.deep());
          const lit = nearLight(eye, across, across) * std.mix(1, VEIL_DIM, deeper);
          insideOut.$ = d.vec4f(std.mix(lit, d.vec3f(std.dot(lit, LUMA)), VEIL_GREY * deeper), 1);
        }),
      });
    },
    /** The cubes near the eye, then the fine and the coarse level's columns past them. */
    renderers: [cubes.drawing, columns.drawing] as const,
    shadowAt: bakes.shadowAt,
    veil,
    /** Each column's layers as bits, for tests to look the field over. */
    columns: near.columns,
    /** The land's shadow map, for tests. */
    shadows: bakes.shadows,
    /** How many cubes face the air, as last read back. */
    get count() {
      return near.count;
    },
    /**
     * Each list's room, as last read back: the cubes facing the air, and the fine and the coarse
     * level's columns, each with what its list lost past its room and the room it has.
     */
    get capacity() {
      const room = (wanted: number, most: number) => ({ wanted, lost: Math.max(0, wanted - most), room: most });
      const [fineCount, coarseCount] = far.count;
      return { cubes: room(near.count, rooms.cubes), fine: room(fineCount, rooms.fine), coarse: room(coarseCount, rooms.coarse) };
    },

    /** How far the wind has carried the field, in cells along x and z, as of the last frame recorded. */
    get drift() {
      return drift;
    },

    /** How many columns the fine and the coarse level list, as last read back. */
    get farCount(): readonly [number, number] {
      return far.count;
    },

    /** How deep in a cloud the eye is, in cells, 0 outside one, as last read back. */
    get inside() {
      return near.inside;
    },

    /** How much the veil covers the picture, as last read back. */
    get veiled() {
      const deep = near.inside;
      const t = Math.min(1, Math.max(0, deep / nearOf.VEIL_DEEP));
      return deep > 0 ? VEIL_MOST * t * t * (3 - 2 * t) : 0;
    },

    /**
     * Moves the field with the wind and the eye at `eye`, grows the columns it scrolls in, bakes a
     * band of the land's shadow and the sun's depths for the light towards `sun`, all of them on
     * the first frame of a `generation` that light reaches, and lists what each pass may see.
     */
    record(frame: Frame, sun: d.v3f, eye: readonly number[], generation: number) {
      drift = [WIND[0] * frame.time, WIND[1] * frame.time];
      const own = [eye[0]! - drift[0], eye[1]!, eye[2]! - drift[1]] as const;
      const column = [Math.floor(own[0] / CUBE), Math.floor(own[2] / CUBE)] as const;
      const was = windows;
      windows = {
        low: windowFor(was?.low, column, N, STRAY, SNAP),
        fine: windowFor(was?.fine, column, FAR_N, FAR_STRAY, FAR_SNAP),
        coarse: windowFor(was?.coarse, [Math.floor(own[0] / (2 * CUBE)), Math.floor(own[2] / (2 * CUBE))], FAR_N, FAR_STRAY, FAR_SNAP),
      };
      const { low, fine: fineAt, coarse: coarseAt } = windows;
      const scrolls = low !== was?.low;
      const fineScrolls = fineAt !== was?.fine;
      const coarseScrolls = coarseAt !== was?.coarse;
      const plan = bakes.plan(sun, generation);
      field.write({
        drift: d.vec3f(drift[0], 0, drift[1]),
        low: d.vec2i(...low),
        was: d.vec2i(...(was?.low ?? low)),
        all: was ? 0 : 1,
        sun: d.vec3f(sun.x, sun.y, sun.z),
        eye: d.vec3f(...own),
        fine: d.vec2i(...fineAt),
        fineWas: d.vec2i(...(was?.fine ?? fineAt)),
        coarse: d.vec2i(...coarseAt),
        coarseWas: d.vec2i(...(was?.coarse ?? coarseAt)),
        split: plan.split,
        rows: plan.rows,
      });
      // A sun too low for the shadow map turns the land's shadow off
      weather.patch({
        bankSun: plan.shading ? d.vec4f(sun.x, sun.y, sun.z, 0) : d.vec4f(0, -1, 0, 0),
        bankShadow: d.vec4f(drift[0], drift[1], eye[0]!, eye[2]!),
      } satisfies Banks);
      if (scrolls || fineScrolls || coarseScrolls) {
        const growth = frame.encoder.beginComputePass();
        if (scrolls) near.grow(growth);
        far.grow(growth, fineScrolls, coarseScrolls);
        growth.end();
        if (scrolls) near.grown(frame.encoder);
        far.grown(frame.encoder, fineScrolls, coarseScrolls);
        const listing = frame.encoder.beginComputePass();
        if (scrolls) near.gather(listing);
        far.gather(listing, fineScrolls, coarseScrolls);
        listing.end();
        if (scrolls) near.gathered(frame);
        if (fineScrolls || coarseScrolls) far.gathered(frame);
      }
      for (const list of lists) list.clear(frame.encoder);
      const pass = frame.encoder.beginComputePass();
      bakes.record(pass, plan.split);
      // After the search for the eye, which the light inside reads
      lightsInside?.with(pass).dispatchWorkgroups(1);
      if (scrolls) cubes.size(pass);
      if (fineScrolls || coarseScrolls) columns.size(pass);
      for (const list of lists) list.cull(pass);
      pass.end();
      near.found(frame);
    },

    initAsync: () => Promise.all([near.initAsync(), far.initAsync(), bakes.initAsync(), lightsInside?.initAsync(), ...lists.map((list) => list.initAsync())]).then(() => undefined),

    destroy() {
      for (const made of [...lists, near, far, bakes, inside]) made.destroy();
    },
  };
}
