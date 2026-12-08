import { exposure, shading, tone, type Frame, type Inject } from '@typegpu/kit';
import { d, std, tgpu, type TgpuBuffer, type TgpuComputePipeline, type TgpuRoot, type UniformFlag } from 'typegpu';
import type { Boxes } from './boxes.ts';
import * as bakesOf from './clouds/bakes.ts';
import * as farOf from './clouds/far.ts';
import { BASE_Y, CUBE, FAR_N, FAR_SNAP, FAR_STRAY, Field, N, SNAP, STRAY, WIND, windowFor, type Window } from './clouds/field.ts';
import { EYE_STEPS, FAR_EYE_STEPS, heapFloorAt, highOver, lightWith, marchOf, SIGMA } from './clouds/light.ts';
import * as listedOf from './clouds/listed.ts';
import * as nearOf from './clouds/near.ts';
import type { Weather } from './sheet.ts';

export { BASE_Y, CUBE } from './clouds/field.ts';
export { groundUnderCloud, lightWith, marchOf, skyOverCloud } from './clouds/light.ts';

/** List budgets cap drawing work. The gather still counts every visible entry */
export const ROOMS = { cubes: 80_000, fine: 200_000, coarse: 200_000 } as const;
export type Rooms = { readonly [K in keyof typeof ROOMS]: number };

/** Cloud cover thickens over VEIL_DEEP cells and leaves some of the scene visible even at full depth */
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

/** Near cubes and far columns share lighting in cloud-field coordinates */
export function create(root: TgpuRoot, weather: TgpuBuffer<typeof Weather> & UniformFlag, boxes: Boxes, rooms: Rooms = ROOMS) {
  const field = root.createUniform(Field);
  const held = weather.as('uniform');
  const near = nearOf.create(root, field, rooms.cubes);
  const far = farOf.create(root, field, [rooms.fine, rooms.coarse]);
  const bakes = bakesOf.create(root, field, held, {
    densityAt: near.densityAt,
    farDensityAt: far.densityAt,
    wrapped: near.wrapped,
    findEye: near.findEye,
  });

  /** The sun's colour on the banks, which see it set after the land, and the sky's light over and under them, found where the sky is baked */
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
  const highOf = (at: d.v3f) => {
    'use gpu';
    return highOver(at, listedOf.heap.$.x);
  };
  /** A far column's cloud at a height over its floor, from 0 to 1, its top blended over a few cells as the far levels' density blends it */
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
  /** The far levels' cloud over a point, from its own column's top: half of it on a side face, which lies between the column and the air */
  const farOver = (at: d.v3f, normal: d.v3f) => {
    'use gpu';
    const layer = (at.y - BASE_Y) / CUBE;
    const share = std.select(0.5, 1, std.abs(normal.y) > 0.5);
    return (underTop(layer + 1.2) + underTop(layer + 2.6) + underTop(layer + 4.5)) * share;
  };
  const nearLight = lightWith(near.densityAt, bakes.sunDepthAt, marchOf(EYE_STEPS, near.densityAt), highOf, heapSun, { skyOf, groundOf });
  const farLight = lightWith(far.densityAt, bakes.farSunDepthAt, marchOf(FAR_EYE_STEPS, far.densityAt), highOf, heapSun, {
    skyOf,
    groundOf,
    aroundOf: farAround,
    overOf: farOver,
  });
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
  let lightsInside: TgpuComputePipeline | undefined;
  const shade = (point: shading.Point) => {
    'use gpu';
    const at = point.position - field.$.drift;
    let lit = nearLight(at, point.normal, point.view);
    // Sample light near the eye when the near plane can cut away the face between the eye and the cloud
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

  /** Use the light measured at the eye to veil the exposed scene inside a cloud */
  const veil = (color: d.v3f) => {
    'use gpu';
    const deep = near.deep();
    if (deep <= 0) return d.vec3f(color);
    return std.mix(color, insideLight() * exposure.current.$, VEIL_MOST * std.smoothstep(0, nearOf.VEIL_DEEP, deep));
  };

  let windows: { low: Window; fine: Window; coarse: Window } | undefined;
  let drift: readonly [number, number] = [0, 0];
  let blast: { cx: number; cz: number; dy: number; scale: number; age: number } | undefined;
  let blastHeld: readonly [number, number, number, number] = [0, 0, 0, 0];
  const idle = [0, 0, 0, 0] as const;
  // Scratch the per-frame writes fill in place
  const drifted: [number, number, number] = [0, 0, 0];
  const bankSun: [number, number, number, number] = [0, -1, 0, 0];
  const bankShadow: [number, number, number, number] = [0, 0, 0, 0];
  const banks = { bankSun, bankShadow };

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
          const across = std.normalize(d.vec3f(sun.z + 1e-4, 0, -sun.x));
          const deeper = std.smoothstep(0, nearOf.VEIL_DEEP, near.deep());
          const lit = nearLight(eye, across, across) * std.mix(1, VEIL_DIM, deeper);
          insideOut.$ = d.vec4f(std.mix(lit, d.vec3f(tone.luminance(lit)), VEIL_GREY * deeper), 1);
        }),
      });
    },
    renderers: [cubes.drawing, columns.drawing] as const,
    shadowAt: bakes.shadowAt,
    veil,
    columns: near.columns,
    shadows: bakes.shadows,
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

    /** How far the wind has carried the field, in cells along x and z, as of the last frame recorded */
    get drift() {
      return drift;
    },

    get farCount(): readonly [number, number] {
      return far.count;
    },

    /** How deep in a cloud the eye is, in cells, 0 outside one, as last read back */
    get inside() {
      return near.inside;
    },

    get veiled() {
      const deep = near.inside;
      const t = Math.min(1, Math.max(0, deep / nearOf.VEIL_DEEP));
      return deep > 0 ? VEIL_MOST * t * t * (3 - 2 * t) : 0;
    },

    /** Parts clouds round a big blast and lets them drift back as the mushroom clears */
    blast(at: readonly number[], scale: number) {
      blast = { cx: (at[0]! - drift[0]) / CUBE, cz: (at[2]! - drift[1]) / CUBE, dy: Math.max(BASE_Y - at[1]!, 0), scale, age: 0 };
    },

    record(frame: Frame, sun: d.v3f, eye: readonly number[], generation: number, dt = frame.dt) {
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

      let blastNow: readonly [number, number, number, number] = idle;
      if (blast) {
        blast.age += dt;
        const { cx, cz, dy, scale, age } = blast;
        // Match the mushroom's lifetime scaling and shock arrival at the cloud base
        const life = 14 * Math.sqrt(scale / 75);
        const end = life * 1.75;
        if (age >= end) {
          blast = undefined;
        } else {
          const front = 340 * age + 900 * (1 - Math.exp(-age / 0.72));
          const hit = Math.min(1, Math.max(0, (front - dy) / (scale * 4.2)));
          const open = hit * hit * (3 - 2 * hit);
          const holdEnd = life * 0.55;
          const closing = Math.min(1, Math.max(0, (age - holdEnd) / (end - holdEnd)));
          const heal = 1 - closing * closing * (3 - 2 * closing);
          const env = open * heal;
          blastNow = [cx, cz, ((scale * 1.9) / CUBE) * env, ((scale * 1.05) / CUBE) * env];
        }
      }
      const clearing = blastNow[2] > 0 || blastNow[3] > 0;
      const hadBlast = blastHeld[2] > 0 || blastHeld[3] > 0;
      const blastChanged =
        clearing !== hadBlast ||
        (clearing &&
          (Math.hypot(blastNow[0] - blastHeld[0], blastNow[1] - blastHeld[1]) > 0.5 ||
            Math.hypot(blastNow[2] - blastHeld[2], blastNow[3] - blastHeld[3]) >= 0.25));
      const blastActive = blastChanged ? blastNow : blastHeld;
      const blastPrev: readonly [number, number, number, number] = blastChanged ? blastHeld : idle;
      if (blastChanged) blastHeld = blastNow;

      const plan = bakes.plan(sun, generation);
      drifted[0] = drift[0];
      drifted[2] = drift[1];
      field.write({
        drift: drifted,
        low,
        was: was?.low ?? low,
        all: was ? 0 : 1,
        sun,
        eye: own,
        fine: fineAt,
        fineWas: was?.fine ?? fineAt,
        coarse: coarseAt,
        coarseWas: was?.coarse ?? coarseAt,
        split: plan.split,
        rows: plan.rows,
        blast: blastActive,
        blastWas: blastPrev,
      });
      if (plan.shading) {
        bankSun[0] = sun.x;
        bankSun[1] = sun.y;
        bankSun[2] = sun.z;
      } else {
        bankSun[0] = 0;
        bankSun[1] = -1;
        bankSun[2] = 0;
      }
      bankShadow[0] = drift[0];
      bankShadow[1] = drift[1];
      bankShadow[2] = eye[0]!;
      bankShadow[3] = eye[2]!;
      weather.patch(banks);

      const nearDirty = scrolls || blastChanged;
      const fineDirty = fineScrolls || blastChanged;
      const coarseDirty = coarseScrolls || blastChanged;
      if (nearDirty || fineDirty || coarseDirty) {
        const growth = frame.encoder.beginComputePass();
        if (nearDirty) near.grow(growth);
        far.grow(growth, fineDirty, coarseDirty);
        growth.end();
        if (nearDirty) near.grown(frame.encoder);
        far.grown(frame.encoder, fineDirty, coarseDirty);

        const listing = frame.encoder.beginComputePass();
        if (nearDirty) near.gather(listing);
        far.gather(listing, fineDirty, coarseDirty);
        listing.end();
        if (nearDirty) near.gathered(frame);
        if (fineDirty || coarseDirty) far.gathered(frame);
      }

      for (const list of lists) list.clear(frame.encoder);
      const pass = frame.encoder.beginComputePass();
      bakes.record(pass, plan.split);
      // The bake locates the eye before this kernel samples light there
      lightsInside?.with(pass).dispatchWorkgroups(1);
      if (nearDirty) cubes.size(pass);
      if (fineDirty || coarseDirty) columns.size(pass);
      for (const list of lists) list.cull(pass);
      pass.end();
      near.found(frame);
    },

    initAsync: () =>
      Promise.all([
        near.initAsync(),
        far.initAsync(),
        bakes.initAsync(),
        lightsInside?.initAsync(),
        ...lists.map((list) => list.initAsync()),
      ]).then(() => undefined),

    destroy() {
      for (const made of [...lists, near, far, bakes, inside]) made.destroy();
    },
  };
}
