import { readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { columnAt, floorOf, heldIn, runOf, topOf } from './columns.ts';
import { BASE_Y, CUBE, FAR_EDGE, FAR_N, FAR_SNAP, FAR_STRAY, farHeldAt, Field, LAYERS, MORPH, NEAR_LEVEL } from './field.ts';
import { Placed } from './listed.ts';

/**
 * The bands each far level lists, out of which the eye strays no further than their margin
 * before the level gathers again: the fine level's by distance, the coarse level's by distance
 * and out to its edge along x and z, as the land's edge lies.
 */
const FINE_BAND = [NEAR_LEVEL - 2 * (FAR_STRAY + FAR_SNAP) * CUBE, MORPH[1] + 2 * CUBE + 2 * (FAR_STRAY + FAR_SNAP) * CUBE] as const;
const COARSE_BAND = [MORPH[1] - 4 * (FAR_STRAY + FAR_SNAP) * CUBE, FAR_EDGE + 4 * (FAR_STRAY + FAR_SNAP) * CUBE] as const;
/** Where each level's listed columns start in their shared list, after the two counts. */
const FINE_LIST = 2;
const GROUPS = FAR_N / 8;

/**
 * The field's far levels: each column's run in a window of `FAR_N` a side, the fine level's
 * columns a cube wide and the coarse level's two, as textures, so one gather reads the four
 * columns a point blends between; and the columns each lists for its drawing, out to the land's edge.
 */
export function create(root: TgpuRoot, field: TgpuUniform<typeof Field>, most: readonly [number, number]) {
  const COARSE_LIST = FINE_LIST + most[0];
  const runsOf = () => root.createTexture({ size: [FAR_N, FAR_N], format: 'r32uint' }).$usage('storage', 'sampled');
  const fineRuns = runsOf();
  const coarseRuns = runsOf();
  const fineRunsOut = fineRuns.createView(d.textureStorage2d('r32uint', 'write-only'));
  const fineRunsIn = fineRuns.createView(d.texture2d(d.u32));
  const coarseRunsOut = coarseRuns.createView(d.textureStorage2d('r32uint', 'write-only'));
  const coarseRunsIn = coarseRuns.createView(d.texture2d(d.u32));
  const repeated = root.createSampler({ magFilter: 'nearest', minFilter: 'nearest', addressModeU: 'repeat', addressModeV: 'repeat' });
  // How many columns each lists, then the fine level's columns and the coarse level's: a vertex
  // stage binds few storage buffers, so the lists share one
  const list = root.createBuffer(d.arrayOf(d.u32, COARSE_LIST + most[1])).$usage('storage');
  const counted = root.createBuffer(d.arrayOf(d.atomic(d.u32), 2)).$usage('storage');
  const listOut = list.as('mutable');
  const listIn = list.as('readonly');
  const countedOut = counted.as('mutable');
  const tally = readback.create(root, counted, { bytes: true, hz: 2, decode: (bytes: ArrayBuffer) => [...new Uint32Array(bytes)] as [number, number] });

  /** A far level's texel for a column. */
  const texelOf = (x: number, z: number) => {
    'use gpu';
    return d.vec2i(x & (FAR_N - 1), z & (FAR_N - 1));
  };
  const fineRunAt = (x: number, z: number) => {
    'use gpu';
    return std.textureLoad(fineRunsIn.$, texelOf(x, z), 0).x;
  };
  const coarseRunAt = (x: number, z: number) => {
    'use gpu';
    return std.textureLoad(coarseRunsIn.$, texelOf(x, z), 0).x;
  };
  /** The coarse level's run over a fine column. */
  const parentOf = (column: d.v2i) => {
    'use gpu';
    return coarseRunAt(column.x >> 1, column.y >> 1);
  };
  /** The runs of the four columns round a texel corner, in a texture's coordinates, in a gather's order. */
  const fineRunsAround = (corner: d.v2f) => {
    'use gpu';
    return std.textureGather(0, fineRunsIn.$, repeated.$, corner);
  };
  const coarseRunsAround = (corner: d.v2f) => {
    'use gpu';
    return std.textureGather(0, coarseRunsIn.$, repeated.$, corner);
  };

  /** Grows the fine level's columns the window has newly taken in. */
  const growFine = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= FAR_N || id.y >= FAR_N) return;
      const at = field.$;
      const x = farHeldAt(d.i32(id.x), at.fine.x);
      const z = farHeldAt(d.i32(id.y), at.fine.y);
      if (at.all === 0 && x === farHeldAt(d.i32(id.x), at.fineWas.x) && z === farHeldAt(d.i32(id.y), at.fineWas.y)) return;
      std.textureStore(fineRunsOut.$, id.xy, d.vec4u(runOf(columnAt(d.vec2f(d.f32(x), d.f32(z)))), 0, 0, 0));
    }),
  });

  /**
   * Grows the coarse level's columns the window has newly taken in: cloud where two or more of the
   * four columns under it hold some, from their mean floor to their mean top.
   */
  const growCoarse = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= FAR_N || id.y >= FAR_N) return;
      const at = field.$;
      const x = farHeldAt(d.i32(id.x), at.coarse.x);
      const z = farHeldAt(d.i32(id.y), at.coarse.y);
      if (at.all === 0 && x === farHeldAt(d.i32(id.x), at.coarseWas.x) && z === farHeldAt(d.i32(id.y), at.coarseWas.y)) return;
      const low = d.vec2f(d.f32(x), d.f32(z)) * 2;
      // A loop rather than four calls, so the column's shape is inlined once
      let count = d.f32(0);
      let floors = d.f32(0);
      let tops = d.f32(0);
      for (let n = 0; n < 4; n++) {
        const under = runOf(columnAt(low + d.vec2f(d.f32(n & 1), d.f32(n >> 1))));
        if (under !== 0) {
          count += 1;
          floors += floorOf(under);
          tops += topOf(under);
        }
      }
      let run = d.u32(0);
      if (count >= 2) run = d.u32(std.round((floors / count) * 8)) | (d.u32(std.round((tops / count) * 8)) << 8);
      std.textureStore(coarseRunsOut.$, id.xy, d.vec4u(run, 0, 0, 0));
    }),
  });

  /**
   * Lists the fine level's columns that hold cloud or grow into some, in the band it may draw
   * while the eye strays from where it was gathered.
   */
  const gatherFine = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= FAR_N || id.y >= FAR_N) return;
      const at = field.$;
      const column = d.vec2i(farHeldAt(d.i32(id.x), at.fine.x), farHeldAt(d.i32(id.y), at.fine.y));
      if (std.textureLoad(fineRunsIn.$, d.vec2i(id.xy), 0).x === 0 && parentOf(column) === 0) return;
      const off = std.distance((d.vec2f(column) + 0.5) * CUBE, at.eye.xz);
      if (off < FINE_BAND[0] || off > FINE_BAND[1]) return;
      const slot = std.atomicAdd(countedOut.$[0], 1);
      if (slot < most[0]) listOut.$[FINE_LIST + slot] = id.x | (id.y << 10);
    }),
  });

  /** Lists the coarse level's columns that hold cloud, out to its edge. */
  const gatherCoarse = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= FAR_N || id.y >= FAR_N) return;
      if (std.textureLoad(coarseRunsIn.$, d.vec2i(id.xy), 0).x === 0) return;
      const at = field.$;
      const column = d.vec2i(farHeldAt(d.i32(id.x), at.coarse.x), farHeldAt(d.i32(id.y), at.coarse.y));
      const off = (d.vec2f(column) + 0.5) * (2 * CUBE) - at.eye.xz;
      if (std.length(off) < COARSE_BAND[0] || std.max(std.abs(off.x), std.abs(off.y)) > COARSE_BAND[1]) return;
      const slot = std.atomicAdd(countedOut.$[1], 1);
      if (slot < most[1]) listOut.$[COARSE_LIST + slot] = id.x | (id.y << 10);
    }),
  });

  /** A far level's density at a point, as the cubes' volume blends them, from its columns' runs. */
  const runsDensityOf = (runsAround: (corner: d.v2f) => d.v4u, wide: number) => (at: d.v3f) => {
    'use gpu';
    const layer = (at.y - BASE_Y) / CUBE;
    if (layer < 0 || layer > LAYERS) return d.f32(0);
    const texel = at.xz / wide - 0.5;
    const whole = std.floor(texel);
    const blend = std.smoothstep(d.vec2f(0.125), d.vec2f(0.875), texel - whole);
    // The gather's corner between the column and the next ones along x and z, which it reads as
    // (x, z + 1), (x + 1, z + 1), (x + 1, z) and (x, z)
    const around = runsAround((whole + 1) / FAR_N);
    const a = heldIn(around.w, layer);
    const b = heldIn(around.z, layer);
    const c = heldIn(around.x, layer);
    const e = heldIn(around.y, layer);
    return std.mix(std.mix(a, b, blend.x), std.mix(c, e, blend.x), blend.y);
  };
  /**
   * A far level's cloud at a point's height in the four columns round it, unblended, from 0 to 4:
   * about what four samples of the density beside the point find, from one gather.
   */
  const runsFillOf = (runsAround: (corner: d.v2f) => d.v4u, wide: number) => (at: d.v3f) => {
    'use gpu';
    const layer = (at.y - BASE_Y) / CUBE;
    if (layer < 0 || layer > LAYERS) return d.f32(0);
    const around = runsAround((std.floor(at.xz / wide - 0.5) + 1) / FAR_N);
    return heldIn(around.x, layer) + heldIn(around.y, layer) + heldIn(around.z, layer) + heldIn(around.w, layer);
  };
  /** How far a point lies into the band where the fine level's columns grow into the coarse level's, from 0 to 1. */
  const coarseShare = (at: d.v3f) => {
    'use gpu';
    return std.smoothstep(MORPH[0], MORPH[1] - 4 * CUBE, std.distance(at.xz, field.$.eye.xz));
  };
  /** A sample of the fine level's and of the coarse level's, blended as the fine columns grow into the coarse ones. */
  const levelsOf = (fine: (at: d.v3f) => number, coarse: (at: d.v3f) => number) => (at: d.v3f) => {
    'use gpu';
    const share = coarseShare(at);
    if (share <= 0) return fine(at);
    if (share >= 1) return coarse(at);
    return std.mix(fine(at), coarse(at), share);
  };
  /** The far levels' density at a point: the fine level's, giving way to the coarse one's as the fine columns grow into it. */
  const densityAt = levelsOf(runsDensityOf(fineRunsAround, CUBE), runsDensityOf(coarseRunsAround, 2 * CUBE));
  /** The far levels' cloud at a point's height in the columns round it, as `runsFillOf` finds it, blended as `densityAt` is. */
  const fillAt = levelsOf(runsFillOf(fineRunsAround, CUBE), runsFillOf(coarseRunsAround, 2 * CUBE));

  /** A listed column from its texel in a level's window. */
  const columnOf = (packed: number, low: d.v2i) => {
    'use gpu';
    return d.vec2i(farHeldAt(d.i32(packed & (FAR_N - 1)), low.x), farHeldAt(d.i32((packed >>> 10) & (FAR_N - 1)), low.y));
  };
  const fineColumnOf = (cell: number) => {
    'use gpu';
    return columnOf(listIn.$[FINE_LIST + cell], field.$.fine);
  };
  const coarseColumnOf = (cell: number) => {
    'use gpu';
    return columnOf(listIn.$[COARSE_LIST + cell], field.$.coarse);
  };
  /**
   * A fine column's floor and top, in layers, as it grows into its coarse column's: from its own
   * to that column's over `MORPH`, an empty one from or into nothing at its middle.
   */
  const morphedRun = (column: d.v2i) => {
    'use gpu';
    const own = fineRunAt(column.x, column.y);
    const parent = parentOf(column);
    const middle = (d.vec2f(d.f32(column.x >> 1), d.f32(column.y >> 1)) + 0.5) * (2 * CUBE);
    const grows = std.smoothstep(MORPH[0], MORPH[1], std.distance(middle, field.$.eye.xz));
    let from = d.vec2f(floorOf(own), topOf(own));
    let to = d.vec2f(floorOf(parent), topOf(parent));
    if (own === 0) from = d.vec2f((to.x + to.y) / 2);
    if (parent === 0) to = d.vec2f((from.x + from.y) / 2);
    return std.mix(from, to, grows);
  };
  /** A far column's box for its run, `wide` cells across. */
  const columnBox = (column: d.v2i, run: d.v2f, wide: number) => {
    'use gpu';
    const middle = (d.vec2f(column) + 0.5) * wide;
    return Placed({
      middle: d.vec3f(middle.x, BASE_Y + (run.x + run.y) * (CUBE / 2), middle.y) + field.$.drift,
      size: d.vec3f(wide, (run.y - run.x) * CUBE, wide),
    });
  };

  /** The fine level's listed columns, drawn past `NEAR_LEVEL` until the coarse column each grows into takes over. */
  const finePlace = (cell: number) => {
    'use gpu';
    const column = fineColumnOf(cell);
    return columnBox(column, morphedRun(column), d.f32(CUBE));
  };
  const fineVisible = (cell: number) => {
    'use gpu';
    if (cell >= listIn.$[0]) return false;
    const column = fineColumnOf(cell);
    const eye = field.$.eye.xz;
    if (std.distance((d.vec2f(column) + 0.5) * CUBE, eye) < NEAR_LEVEL) return false;
    const middle = (d.vec2f(d.f32(column.x >> 1), d.f32(column.y >> 1)) + 0.5) * (2 * CUBE);
    if (std.distance(middle, eye) >= MORPH[1]) return false;
    const run = morphedRun(column);
    return run.y - run.x > 1e-3;
  };
  /** The coarse level's listed columns, out to its edge. */
  const coarsePlace = (cell: number) => {
    'use gpu';
    const column = coarseColumnOf(cell);
    const run = coarseRunAt(column.x, column.y);
    return columnBox(column, d.vec2f(floorOf(run), topOf(run)), d.f32(2 * CUBE));
  };
  const coarseVisible = (cell: number) => {
    'use gpu';
    if (cell >= listIn.$[1]) return false;
    const column = coarseColumnOf(cell);
    const off = (d.vec2f(column) + 0.5) * (2 * CUBE) - field.$.eye.xz;
    return std.length(off) >= MORPH[1] && std.max(std.abs(off.x), std.abs(off.y)) <= FAR_EDGE;
  };

  return {
    densityAt,
    fillAt,
    /**
     * Both levels' listed columns as one list, for one drawing: the fine level's `most[0]` entries,
     * then the coarse level's.
     */
    columns: {
      place: (cell: number) => {
        'use gpu';
        if (cell < most[0]) return finePlace(cell);
        return coarsePlace(cell - most[0]);
      },
      visible: (cell: number) => {
        'use gpu';
        if (cell < most[0]) return fineVisible(cell);
        return coarseVisible(cell - most[0]);
      },
      /** The fine level's columns held, then the coarse level's. */
      held: {
        count: () => {
          'use gpu';
          return std.min(listIn.$[0], most[0]) + std.min(listIn.$[1], most[1]);
        },
        entry: (lane: number) => {
          'use gpu';
          const fine = std.min(listIn.$[0], most[0]);
          return std.select(lane + most[0] - fine, lane, lane < fine);
        },
      },
    },
    /** How many columns the fine and the coarse level list, as last read back. */
    get count(): readonly [number, number] {
      return tally.latest ?? [0, 0];
    },

    /** Grows the columns each level's window scrolled in. */
    grow(pass: TgpuComputePass, fine: boolean, coarse: boolean) {
      if (fine) growFine.with(pass).dispatchWorkgroups(GROUPS, GROUPS);
      if (coarse) growCoarse.with(pass).dispatchWorkgroups(GROUPS, GROUPS);
    },
    /** Empties the lists of the levels that gather again. */
    grown(encoder: TgpuCommandEncoder, fine: boolean, coarse: boolean) {
      const raw = root.unwrap(encoder);
      if (fine) raw.clearBuffer(root.unwrap(counted), 0, 4);
      if (coarse) raw.clearBuffer(root.unwrap(counted), 4, 4);
    },
    gather(pass: TgpuComputePass, fine: boolean, coarse: boolean) {
      if (fine) gatherFine.with(pass).dispatchWorkgroups(GROUPS, GROUPS);
      if (coarse) gatherCoarse.with(pass).dispatchWorkgroups(GROUPS, GROUPS);
    },
    /** Hands the gathers' counts to the drawings, and reads them back. */
    gathered(frame: Frame) {
      root.unwrap(frame.encoder).copyBufferToBuffer(root.unwrap(counted), 0, root.unwrap(list), 0, 8);
      tally.request();
      tally.capture(frame);
    },

    initAsync: () => Promise.all([growFine, growCoarse, gatherFine, gatherCoarse].map((kernel) => kernel.initAsync())).then(() => undefined),

    destroy() {
      for (const made of [fineRuns, coarseRuns, list, counted, tally]) made.destroy();
    },
  };
}
