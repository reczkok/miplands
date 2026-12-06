import { liveLists, readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRenderCommands, type TgpuRoot } from 'typegpu';
import { STOREYS, VOLUME } from '../../world/cells.ts';
import { MARGIN, SPAN, type Terrain } from '../../terrain/terrain.ts';
import { TURNS } from '../lod.ts';
import type { Corners } from './corners.ts';
import type { Cull } from './cull.ts';
import { CASTING, CHUNK, Corner, PAGE, POOL_PAGES, RING_TILES, STARTS, WIDE } from './layout.ts';
import { baseOf, directionOf, PAST, regionOf, towards, upOf } from './pack.ts';
import type { Rings } from './rings.ts';

/**
 * The near rings' faces that cast into one layer of the sun's shadow, listed again before each
 * layer draws: a layer holds a small part of the rings, and every face drawn runs its corners.
 */
export function createCasters(root: TgpuRoot, terrain: Terrain, corners: Corners, rings: Rings, cull: Cull, poolPages = POOL_PAGES) {
  const lastCastPage = poolPages - 1;
  const { where } = terrain;
  const { listed } = corners;
  const { pages } = rings;
  const clustersRead = rings.clusters.as('readonly');
  /**
   * Whether a ring's face leaves its shadow to finer land: a ring casts only outside the finer
   * level's square, and level 0's outside the volume or over or under it, so what casts is the
   * finest land wherever it stands.
   */
  const castsFiner = (index: number, region: number) => {
    'use gpu';
    const face = listed.$[index];
    // A side facing the positive way lies on the far side of its cell
    const lifted = std.max(towards(directionOf(face.shape)).xz, d.vec2i()) * (d.i32(1) << d.u32(region - 1));
    let low = where.$.levels[0].xy + MARGIN;
    let side = d.i32(VOLUME);
    if (region > 1) {
      low = where.$.levels[region - 2].xy;
      side = d.i32(SPAN) << d.u32(region - 2);
    }
    const cell = d.vec2i(face.x, face.z) - lifted - low;
    // Level 0's face casts where it reaches past the volume's floor or top
    const foot = d.i32(baseOf(face.shade));
    const held = region > 1 || (foot >= where.$.floor && foot + upOf(face.shape) <= where.$.floor + STOREYS);
    return held && std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(side)));
  };
  // As many as the pool holds, the most casting faces there can be, where a live list holds that
  // many: its compaction runs 256 rows a workgroup along one dimension. Past that, at a far View,
  // the list is a budget, and `capacity` reports what a layer lost.
  const castersIn = liveLists.create(root, {
    capacity: Math.floor(Math.min(poolPages * PAGE, root.device.limits.maxComputeWorkgroupsPerDimension * 256) / CHUNK) * CHUNK,
    label: 'casters in layer',
  });
  if (castersIn.workgroupSize !== PAGE) throw new Error(`A workgroup of the casters is a page, ${PAGE} faces, not ${castersIn.workgroupSize}.`);
  /**
   * The near rings' filled pages, listed again whenever they list, and the casters' dispatch over
   * them, a workgroup a page in rows of `WIDE`, with how many there are; and the most casters
   * a layer has listed and the most it has lost past the list's capacity.
   */
  const castPages = root.createBuffer(d.arrayOf(d.u32, poolPages)).$usage('storage');
  const castCount = root.createBuffer(d.atomic(d.u32)).$usage('storage');
  const castPlan = root.createBuffer(d.struct({ dispatch: d.vec3u, pages: d.u32, listed: d.u32, lost: d.u32 })).$usage('storage', 'indirect');
  const castCounted = readback.create(root, castPlan, { bytes: true, decode: (bytes) => new Uint32Array(bytes.slice(0)) });
  const castPagesOut = castPages.as('mutable');
  const castPagesRead = castPages.as('readonly');
  const castCounter = castCount.as('mutable');
  const castPlanOut = castPlan.as('mutable');
  const castPlanRead = castPlan.as('readonly');
  /** Lists the filled pages of the near rings' tiles, a lane a tile. */
  const listCastingPages = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const index = id.x;
      if (index >= 2 * (CASTING - 1) * RING_TILES) return;
      const paged = clustersRead.$[index].paged;
      if (paged === 0) return;
      const first = std.atomicAdd(castCounter.$, paged);
      let page = clustersRead.$[index].first;
      for (let k = d.u32(0); k < paged; k++) {
        castPagesOut.$[first + k] = page;
        page = pages.$.next[page];
      }
    }),
  });
  const sealCasting = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const listedPages = std.atomicLoad(castCounter.$);
      castPlanOut.$.dispatch = d.vec3u(std.min(listedPages, WIDE), std.intdiv(listedPages + WIDE - 1, WIDE), 1);
      castPlanOut.$.pages = listedPages;
      std.atomicStore(castCounter.$, 0);
    }),
  });
  /** Draws the listed casters in runs, as the rings' faces in view draw. */
  const castDraw = root.createBuffer(d.arrayOf(d.u32, 5), [CHUNK * 6, 0, 0, 0, 0]).$usage('storage', 'indirect');
  const castRuns = castDraw.as('mutable');
  const castSlots = castersIn.slots.as('mutable');
  const countCasters = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const wanted = castersIn.count(0);
      const count = std.min(wanted, castersIn.capacity);
      const runs = std.intdiv(count + CHUNK - 1, CHUNK);
      if (id.x === 0) {
        castRuns.$[1] = runs;
        castPlanOut.$.listed = std.max(castPlanOut.$.listed, wanted);
        castPlanOut.$.lost = std.max(castPlanOut.$.lost, wanted - count);
      }
      const row = count + id.x;
      if (row < runs * CHUNK && row < castersIn.capacity) castSlots.$[row] = PAST;
    }),
  });
  /**
   * The sphere a near ring's caster `row` stays in as its corners turn, its centre and radius; the
   * radius is below 0 for a row past its ring's faces or a face that leaves its shadow to finer land.
   */
  const castBounds = (row: number) => {
    'use gpu';
    const index = STARTS[1]! + row;
    if ((row & (PAGE - 1)) >= pages.$.fills[row >>> 6] || castsFiner(index, d.i32(regionOf(listed.$[index].shade)))) return d.vec4f(0, 0, 0, -1);
    const box = cull.boxOf(index);
    return d.vec4f(box.low + box.extent * 0.5, std.length(box.extent) * 0.5 + box.cell * TURNS);
  };

  return {
    /** The most casters a layer of the sun's shadow listed and lost, of the room its list has. */
    get capacity() {
      const cast = castCounted.latest;
      return { listed: cast?.[4] ?? 0, lost: cast?.[5] ?? 0, room: castersIn.capacity };
    },
    /** The listed casters' corners, drawn in runs. */
    geometry: {
      Vertex: Corner,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        return corners.ringCorner(castersIn.slot(0, instanceIndex * CHUNK + (vertexIndex >>> 2)), vertexIndex);
      },
      primitive: { cullMode: 'back' },
      indices: corners.chunkIndices,
      draw: (pass: TgpuRenderCommands) => pass.drawIndexedIndirect(castDraw, 0),
    } as const,
    /**
     * The near rings' casters, which a layer of the sun's shadow lists before it draws `casters`:
     * a kernel of `lanes` a workgroup, dispatched indirectly from `dispatch`, takes its lane's
     * `row`, `PAST` for none, tests the row's sphere from `bounds`, below 0 for one that casts
     * nothing, and its `side`'s normal, calls `list` once in every invocation, with group 0 for a
     * row that casts into the layer and 1 for one that doesn't, and `finish` records after it.
     */
    casting: {
      list: castersIn.list,
      lanes: castersIn.workgroupSize,
      dispatch: castPlan,
      row: (workgroup: d.v3u, lane: number) => {
        'use gpu';
        const at = workgroup.y * WIDE + workgroup.x;
        return std.select(castPagesRead.$[std.min(at, lastCastPage)] * PAGE + lane, d.u32(PAST), at >= castPlanRead.$.pages);
      },
      PAST,
      bounds: castBounds,
      side: (row: number) => {
        'use gpu';
        return cull.sideOf(STARTS[1]! + row);
      },
      finish(pass: TgpuComputePass) {
        castersIn.finish(pass);
        countCasters.with(pass).dispatchWorkgroups(CHUNK / 64);
      },
    },
    /** Lists the near rings' filled pages again where `regions` names one of them. */
    record(pass: TgpuComputePass, regions: number) {
      if ((regions & ((1 << CASTING) - 2)) === 0) return;
      listCastingPages.with(pass).dispatchWorkgroups((2 * (CASTING - 1) * RING_TILES) / 64);
      sealCasting.with(pass).dispatchWorkgroups(1);
    },
    capture(frame: Frame) {
      castCounted.request();
      castCounted.capture(frame);
    },
    pipelines: [listCastingPages, sealCasting, castersIn, countCasters],
    destroy() {
      for (const made of [castersIn, castDraw, castPages, castCount, castPlan, castCounted]) made.destroy();
    },
  };
}
