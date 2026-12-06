import { cameras, readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type Configurable, type TgpuComputePass, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { leafy } from '../../world/cells.ts';
import { Water } from '../../world/land.ts';
import { HANDLES, levelReach, LEVELS, SPAN, WATERS, type Terrain } from '../../terrain/terrain.ts';
import { FADE, FADING, HANDOVER, REGIONS, Shown, SLIDING, TURNS } from '../lod.ts';
import type { Columns } from './columns.ts';
import type { Corners } from './corners.ts';
import { CAPTURES } from './fades.ts';
import {
  BY_FACE,
  CHUNK,
  CLEAR,
  CLUSTERS,
  clusterRegion,
  DRAWS,
  FADE_BIT,
  FADES,
  GROUPS,
  LEAVES,
  NO_LEAVES,
  PAGE,
  POOL_PAGES,
  RICH_BIT,
  RICHER,
  RICHER_LEAVES,
  ROW_MASK,
  STARTS,
  TILE,
  TILES,
  WIDE,
} from './layout.ts';
import { axisOf, directionOf, extentOf, faceKindOf, flagged, HUNG, lowOf, PAST, regionOf, towards } from './pack.ts';
import type { Rings } from './rings.ts';

/** How many tiles each way a tile's stretches and lakes reach the faces they class. */
const SPREAD = 2;
/** A face's place in the rings' faces in view: its group from this bit, and its place in the group below it. */
const PLACE_BITS = 29;
const PLACE_MASK = (1 << PLACE_BITS) - 1;
const NOT_LISTED = 0xffffffff;
if (POOL_PAGES * PAGE > ROW_MASK + 1) throw new Error(`The rings' pool of ${POOL_PAGES * PAGE} faces outgrows a face in view's row bits`);
/** Each draw's first and last group of the rings' faces in view, as `DRAWS` starts them, whose runs start where the list's word of its first group says. */
const DRAW_FIRST = tgpu.const(d.arrayOf(d.u32, DRAWS.length), [...DRAWS]);
const DRAW_LAST = tgpu.const(
  d.arrayOf(d.u32, DRAWS.length),
  DRAWS.map((_, draw) => (DRAWS[draw + 1] ?? GROUPS) - 1),
);
/** The group a drawing of the rings' faces in view starts at, as its fill sets it. */
const RING_GROUP = tgpu.accessor(d.u32);
/**
 * What the rings' faces in view were last listed for: the eye's view, whether every face was
 * listed, as the coverage test's `unculled` capture asks, and the regions drawn. A frame that
 * finds the same, the same runs opened and no ring listed again, keeps the last list.
 */
const Watched = d.struct({ viewProjection: d.mat4x4f, position: d.vec3f, unculled: d.u32, drawn: d.u32 });
/** A ring's face's box: its low corner, how far it reaches along each axis, and its cell. */
export const Box = d.struct({ low: d.vec3f, extent: d.vec3f, cell: d.f32 });

/**
 * The rings' faces in view, listed again every frame by whether they fade: placing a corner reads
 * the land around it, and most of each ring lies out of view. The tiles that may show open runs of
 * a page of faces each; the faces of those runs that may show are counted by group, then written
 * where their group starts, a whole run past the last.
 */
export function createCull(
  root: TgpuRoot,
  terrain: Terrain,
  columns: Columns,
  corners: Corners,
  rings: Rings,
  shown: TgpuUniform<typeof Shown>,
  eye: cameras.CameraBase,
  poolPages = POOL_PAGES,
) {
  const { map, cellUnder } = columns;
  const { listed } = corners;
  const { pages } = rings;
  const clustersRead = rings.clusters.as('readonly');
  /** The regions drawn, a bit each: a ring the eye stands too high over to see is left out. */
  const drawn = root.createUniform(d.u32, (1 << REGIONS) - 1);
  let drawnNow = (1 << REGIONS) - 1;
  // A word a tile of each level's map: whether it holds stretches or a lake's cell, then whether one within `SPREAD` tiles does
  const marks = root.createBuffer(d.arrayOf(d.u32, LEVELS * TILES * TILES)).$usage('storage');
  const spread = root.createBuffer(d.arrayOf(d.u32, LEVELS * TILES * TILES)).$usage('storage');
  const marked = marks.as('mutable');
  const nearOut = spread.as('mutable');
  const nearRead = spread.as('readonly');

  /** Marks each tile of each level's map that holds a column of stretches or a lake's cell. */
  const markTiles = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8, 1], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= TILES || id.y >= TILES || id.z >= LEVELS) return;
      let held = d.u32(0);
      for (let n = d.u32(0); n < TILE * TILE; n++) {
        const at = (id.z * SPAN + id.y * TILE + std.intdiv(n, TILE)) * SPAN + id.x * TILE + (n % TILE);
        if (map.$[HANDLES + at] !== 0 || (map.$[WATERS + at] & 3) === Water.pool) held = 1;
      }
      marked.$[(id.z * TILES + id.y) * TILES + id.x] = held;
    }),
  });
  /** Spreads the marks `SPREAD` tiles each way, as far as a face's corners look from its tile. */
  const spreadTiles = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8, 1], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= TILES || id.y >= TILES || id.z >= LEVELS) return;
      let held = d.u32(0);
      for (let z = -SPREAD; z <= SPREAD; z++) {
        for (let x = -SPREAD; x <= SPREAD; x++) {
          const tile = std.clamp(d.vec2i(id.xy) + d.vec2i(x, z), d.vec2i(), d.vec2i(TILES - 1));
          held = held | marked.$[(id.z * TILES + d.u32(tile.y)) * TILES + d.u32(tile.x)];
        }
      }
      nearOut.$[(id.z * TILES + id.y) * TILES + id.x] = held;
    }),
  });

  const boxOf = (index: number) => {
    'use gpu';
    const face = listed.$[index];
    return Box({ low: d.vec3f(lowOf(face)), extent: d.vec3f(extentOf(face.shape)), cell: d.f32(d.u32(1) << (regionOf(face.shade) - 1)) });
  };
  /**
   * A ring's side's outward normal, or none for a top or an underside. Near the eye a side's plane
   * stays as its corners slide, apart from wood's inset, which moves it in under a cell, so a side
   * whose back is to the sun casts nothing; tops and undersides tilt. Out where land smooths, a
   * wall's top may sink under its foot and show its back, so the eye's view tests no side.
   */
  const sideOf = (index: number) => {
    'use gpu';
    const direction = directionOf(listed.$[index].shape);
    return std.select(d.vec3f(towards(direction)), d.vec3f(), axisOf(direction) === 1);
  };
  /**
   * How far a ring's face lies from the eye, as high and as low as its corners may turn: its
   * nearest and farthest for the levels, then its nearest and farthest by the largest of its three ways.
   */
  const reachesOf = (box: d.Infer<typeof Box>) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const turns = d.vec3f(0, box.cell * TURNS, 0);
    const low = box.low - turns;
    const high = box.low + box.extent + turns;
    const nearest = std.max(std.max(low - eye, eye - high), d.vec3f());
    const farthest = std.max(std.abs(low - eye), std.abs(high - eye));
    return d.vec4f(levelReach(nearest), levelReach(farthest), std.max(std.max(nearest.x, nearest.z), nearest.y), std.max(std.max(farthest.x, farthest.z), farthest.y));
  };
  /** Whether a box of `region` at `reach` lies wholly past where its level has faded out, or wholly where the finer level or the volume stands alone. */
  const outOfReach = (region: number, reach: d.v4f, cell: number) => {
    'use gpu';
    if (region < REGIONS - 1 && reach.x >= (FADE + FADING) * cell) return true;
    return std.select(reach.y * 2 <= FADE * cell, reach.w <= HANDOVER[0], region === 1);
  };
  /**
   * Whether a ring's face is listed this frame: it holds a face, and the face may show to the eye.
   * One out of reach, or wholly out of view, as far as its land may turn towards smoother and
   * coarser land, is not; nor is a side with its back to the eye, short of the rings that smooth,
   * where a wall's top may sink under its foot and show its back.
   */
  const listedInView = (index: number, region: number) => {
    'use gpu';
    if (shown.$.levels >= CAPTURES.unculled) return true;
    const box = boxOf(index);
    if (outOfReach(region, reachesOf(box), box.cell)) return false;
    // A side's plane stays as its corners slide, but for wood's inset, under a cell
    const direction = directionOf(listed.$[index].shape);
    if (region < SLIDING && axisOf(direction) !== 1 && std.dot(cameras.current.$.position - box.low, d.vec3f(towards(direction))) < -box.cell) return false;
    return cameras.sees(cameras.current.$, box.low + box.extent * 0.5, std.length(box.extent) * 0.5 + box.cell * TURNS);
  };
  /**
   * The group a ring's face in view draws in: whether any of it lies where its level fades, out
   * towards the coarser level or in from the finer one or the volume, as those faces dither and
   * the rest keep early depth tests; and, clear of the fades, whether its corners read stretches
   * or a lake, and whether it is leaves.
   */
  const groupOf = (index: number) => {
    'use gpu';
    const face = listed.$[index];
    const region = regionOf(face.shade);
    const box = boxOf(index);
    const reach = reachesOf(box);
    const fadesOut = region < REGIONS - 1 && reach.y > FADE * box.cell;
    const comesIn = std.select(reach.x * 2 < (FADE + FADING) * box.cell, reach.z < HANDOVER[1], region === 1);
    if (fadesOut || comesIn) return d.u32(FADES);
    // Near stretches or a lake, at its level or the coarser one it slides and turns to, a face's
    // corners read them; a hung face stands on stretches
    const kind = faceKindOf(face.shade);
    let rich = flagged(face.shape, kind, HUNG);
    const level = d.i32(region) - 1;
    for (let l = level; l < std.min(level + 2, LEVELS); l++) {
      for (let end = 0; end < 2; end++) {
        const tile = std.clamp(std.bitShiftRight(cellUnder(l, box.low.xz + box.extent.xz * d.f32(end)), d.vec2u(2)), d.vec2i(), d.vec2i(TILES - 1));
        if (nearRead.$[(d.u32(l) * TILES + d.u32(tile.y)) * TILES + d.u32(tile.x)] !== 0) rich = true;
      }
    }
    if (leafy(kind)) return std.select(d.u32(LEAVES), d.u32(RICHER_LEAVES), rich);
    return std.select(d.u32(CLEAR), d.u32(RICHER), rich);
  };
  /**
   * Whether any face of a ring's tile `index` may show to the eye: as `listedInView` asks of a
   * face, of the tile's bounds, and whether a direction the tile's faces face may face the eye.
   */
  const tileInView = (index: number, region: number) => {
    'use gpu';
    const tile = clustersRead.$[index];
    if (tile.count === 0) return false;
    if (shown.$.levels >= CAPTURES.unculled) return true;
    const cell = d.f32(d.u32(1) << (region - 1));
    const eye = cameras.current.$.position;
    const low = d.vec3f(tile.low);
    const high = d.vec3f(tile.high);
    if (outOfReach(region, reachesOf(Box({ low, extent: high - low, cell })), cell)) return false;
    // A side faces the eye only from a cell behind its plane or nearer, and the tile's planes lie in its bounds
    const facing =
      (tile.sides & 0b1100) !== 0 ||
      ((tile.sides & 1) !== 0 && eye.x >= low.x - cell) ||
      ((tile.sides & 2) !== 0 && eye.x <= high.x + cell) ||
      ((tile.sides & 16) !== 0 && eye.z >= low.z - cell) ||
      ((tile.sides & 32) !== 0 && eye.z <= high.z + cell);
    if (!facing) return false;
    // Its corners turn up and down, and wood's inset moves a side under a cell
    const turns = d.vec3f(0, cell * TURNS, 0);
    return cameras.sees(cameras.current.$, (low + high) * 0.5, std.length(high - low + turns * 2) * 0.5 + cell);
  };

  /**
   * The runs of `PAGE` faces of the tiles that may show, as a tile and the page of its faces the
   * run lists, as many as the pool's pages, which no two tiles' chains share. Then their dispatch,
   * a workgroup a run in rows of `WIDE`; how many there are and the most a frame has opened; and
   * how many faces each group listed.
   */
  const viewChunks = root.createBuffer(d.arrayOf(d.vec2u, poolPages)).$usage('storage');
  const viewCount = root.createBuffer(d.atomic(d.u32)).$usage('storage');
  const viewPlan = root.createBuffer(d.struct({ dispatch: d.vec3u, chunks: d.u32, most: d.u32, fresh: d.u32, counts: d.arrayOf(d.u32, GROUPS) })).$usage('storage', 'indirect');
  const viewCounted = readback.create(root, viewPlan, { bytes: true, decode: (bytes) => new Uint32Array(bytes.slice(0)) });
  const chunksOut = viewChunks.as('mutable');
  const chunksRead = viewChunks.as('readonly');
  const chunkCount = viewCount.as('mutable');
  const planOut = viewPlan.as('mutable');
  const planRead = viewPlan.as('readonly');
  /** Each draw's indexed draw of its runs, as `DRAWS` lists them. */
  const viewDraws = root.createBuffer(d.arrayOf(d.u32, DRAWS.length * 5), Array.from({ length: DRAWS.length * 5 }, (_, word) => (word % 5 === 0 ? CHUNK * 6 : 0))).$usage('storage', 'indirect');
  const viewRuns = viewDraws.as('mutable');
  /**
   * One list holds every group's faces in view, as a face lists in one group at most: its first
   * `GROUPS` words where each group starts, then the groups, each draw's rounded up to whole runs.
   */
  const viewList = root.createBuffer(d.arrayOf(d.u32, GROUPS + poolPages * PAGE + DRAWS.length * CHUNK)).$usage('storage');
  const viewSlots = viewList.as('mutable');
  const viewSlotsRead = viewList.as('readonly');
  /** Each of the pool's faces' group and place in it, or `NOT_LISTED`. */
  const viewPlaces = root.createBuffer(d.arrayOf(d.u32, poolPages * PAGE)).$usage('storage');
  const placesOut = viewPlaces.as('mutable');
  const placesRead = viewPlaces.as('readonly');
  const viewGroups = root.createBuffer(d.arrayOf(d.atomic(d.u32), GROUPS)).$usage('storage');
  /** What the list was last made for, zero until the first frame, so it lists. */
  const viewWatch = root.createBuffer(Watched).$usage('storage');
  const watchOut = viewWatch.as('mutable');
  const groupCounts = viewGroups.as('mutable');
  /** Each group's faces a workgroup lists, and where they start in the group. */
  const localCounts = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), GROUPS));
  const localBase = tgpu.workgroupVar(d.arrayOf(d.u32, GROUPS));

  /** Opens the tiles that may show, a lane a tile, into runs of faces for `listInView`. */
  const planInView = root.pipe(eye.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const index = id.x;
      if (index >= CLUSTERS) return;
      const region = clusterRegion(index);
      if (((drawn.$ >>> region) & 1) === 0 || !tileInView(index, region)) return;
      const runs = clustersRead.$[index].paged;
      const first = std.atomicAdd(chunkCount.$, runs);
      let page = clustersRead.$[index].first;
      for (let run = d.u32(0); run < runs; run++) {
        chunksOut.$[first + run] = d.vec2u(index, page);
        page = pages.$.next[page];
      }
    }),
  });
  /**
   * Dispatches a workgroup a run, and starts the next frame's count. A frame that opens as many
   * runs as the last, for the same view, regions and captures, with no ring listed again since,
   * lists the same faces: it dispatches none and keeps the last list, as a still eye does.
   */
  const sealInView = root.pipe(eye.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const chunks = std.atomicLoad(chunkCount.$);
      const view = cameras.current.$;
      const unculled = std.select(d.u32(0), d.u32(1), shown.$.levels >= CAPTURES.unculled);
      let same = chunks === planOut.$.chunks && watchOut.$.drawn === drawn.$ && watchOut.$.unculled === unculled && std.allEq(watchOut.$.position, view.position);
      for (let column = 0; column < 4; column++) same = same && std.allEq(watchOut.$.viewProjection.columns[column]!, view.viewProjection.columns[column]!);
      watchOut.$.viewProjection = d.mat4x4f(view.viewProjection);
      watchOut.$.position = d.vec3f(view.position);
      watchOut.$.unculled = unculled;
      watchOut.$.drawn = drawn.$;
      planOut.$.dispatch = std.select(d.vec3u(std.min(chunks, WIDE), std.intdiv(chunks + WIDE - 1, WIDE), 1), d.vec3u(0, 1, 1), same);
      planOut.$.chunks = chunks;
      planOut.$.most = std.max(planOut.$.most, chunks);
      planOut.$.fresh = std.select(d.u32(1), d.u32(0), same);
      std.atomicStore(chunkCount.$, 0);
    }),
  });
  /** Counts the rings' faces in view by group, a workgroup a run of a tile that may show, and keeps each face's group and place in it. */
  const listInView = root.pipe(eye.inject()).createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [PAGE],
      in: { workgroup: d.builtin.workgroupId, lane: d.builtin.localInvocationIndex },
    })(({ workgroup, lane }) => {
      'use gpu';
      const at = workgroup.y * WIDE + workgroup.x;
      if (at >= planRead.$.chunks) return;
      const chunk = chunksRead.$[at];
      // A run is a page of the tile's faces
      const row = chunk.y * PAGE + lane;
      const index = STARTS[1]! + row;
      let group = d.u32(GROUPS);
      if (lane < pages.$.fills[chunk.y] && listedInView(index, clusterRegion(chunk.x))) group = groupOf(index);
      let local = d.u32(0);
      if (group < GROUPS) local = std.atomicAdd(localCounts.$[group], 1);
      std.workgroupBarrier();
      if (lane < GROUPS) localBase.$[lane] = std.atomicAdd(groupCounts.$[lane], std.atomicLoad(localCounts.$[lane]));
      std.workgroupBarrier();
      let place = d.u32(NOT_LISTED);
      if (group < GROUPS) place = (group << PLACE_BITS) | (localBase.$[group] + local);
      placesOut.$[row] = place;
    }),
  });
  /**
   * Starts each group where the one before it ends, each draw's first a whole run past the last
   * draw's, and starts the next frame's counts.
   */
  const countInView = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      if (planOut.$.fresh === 0) return;
      let start = d.u32(GROUPS);
      for (let draw = d.u32(0); draw < DRAWS.length; draw++) {
        const opened = start;
        for (let group = DRAW_FIRST.$[draw]!; group <= DRAW_LAST.$[draw]!; group++) {
          const count = std.atomicLoad(groupCounts.$[group]!);
          std.atomicStore(groupCounts.$[group]!, 0);
          planOut.$.counts[group] = count;
          viewSlots.$[group] = start;
          start += count;
        }
        // Each draw's instance count is its second word
        const runs = std.intdiv(start - opened + CHUNK - 1, CHUNK);
        viewRuns.$[draw * 5 + 1] = runs;
        start = opened + runs * CHUNK;
      }
    }),
  });
  /** Writes each face in view where its group starts, a workgroup a run. */
  const placeInView = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [PAGE],
      in: { workgroup: d.builtin.workgroupId, lane: d.builtin.localInvocationIndex },
    })(({ workgroup, lane }) => {
      'use gpu';
      const at = workgroup.y * WIDE + workgroup.x;
      if (at >= planRead.$.chunks) return;
      const row = chunksRead.$[at].y * PAGE + lane;
      const place = placesRead.$[row];
      if (place === NOT_LISTED) return;
      // Faces near stretches or lakes read them, and the fades' faces are all drawn as those are
      const group = place >>> PLACE_BITS;
      let slot = row;
      if (group === RICHER || group === RICHER_LEAVES || group === FADES) slot = slot | RICH_BIT;
      if (group === FADES) slot = slot | FADE_BIT;
      viewSlots.$[viewSlots.$[group] + (place & d.u32(PLACE_MASK))] = slot;
    }),
  });
  /** Marks the rows of each draw's last run past its faces, which draw nothing. */
  const padInView = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (planRead.$.fresh === 0) return;
      const start = viewSlots.$[DRAW_FIRST.$[id.y]!]!;
      const last = DRAW_LAST.$[id.y]!;
      const count = viewSlots.$[last]! + planRead.$.counts[last]! - start;
      const row = count + id.x;
      if (row < std.intdiv(count + CHUNK - 1, CHUNK) * CHUNK) viewSlots.$[start + row] = PAST;
    }),
  });

  /**
   * The fill and the draw of the rings' faces in view of `DRAWS[draw]`, each drawing's fill its
   * own uniform over one shader: the leaves' and the fades' share theirs, and the plain faces'
   * compiles out the leaves' shading.
   */
  const drawingOf = (draw: number, leaves: boolean) => {
    const first = root.createUniform(d.u32, DRAWS[draw]).$name('ringGroup');
    return {
      first,
      inject: () => (cfg: Configurable) => cfg.with(BY_FACE, true).with(NO_LEAVES, !leaves).with(RING_GROUP, first),
      draw: (pass: TgpuRenderCommands) => pass.drawIndexedIndirect(viewDraws, draw * 20),
    };
  };
  const drawings = [drawingOf(0, false), drawingOf(1, true), drawingOf(2, true)] as const;
  const [plainDrawing, leafyDrawing, fadingDrawing] = drawings;

  /** A corner of the rings' faces in view from the group the drawing's fill starts it at, and the corner's place on its face. */
  const ringAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    return corners.viewCorner(viewSlotsRead.$[viewSlotsRead.$[RING_GROUP.$] + instanceIndex * CHUNK + (vertexIndex >>> 2)], vertexIndex);
  };

  return {
    boxOf,
    sideOf,
    viewChunks,
    viewDraws,
    /** The most runs of the rings' faces in view a frame opened, as last read back. */
    get most() {
      return viewCounted.latest?.[4] ?? 0;
    },
    /** A corner of the rings' faces in view, of those its drawing draws as `plain`, `leafy` or `fading` fills it. */
    ringAt,
    /** The fill and the draw of the rings' faces in view clear of where their levels fade but their leaves. */
    plain: { inject: plainDrawing.inject, draw: plainDrawing.draw },
    /** The fill and the draw of the rings' leaves in view clear of where their levels fade, the same shader as `fading`'s. */
    leafy: { inject: leafyDrawing.inject, draw: leafyDrawing.draw },
    /** The fill and the draw of the rings' faces in view where their levels fade, each level's set a little further back. */
    fading: { inject: fadingDrawing.inject, draw: fadingDrawing.draw },
    /**
     * Leaves out a ring the eye at `x, y, z` stands higher over than where it has faded out, over
     * all its land that could be that near.
     */
    update(x: number, y: number, z: number) {
      let shown = (1 << REGIONS) - 1;
      for (let region = 1; region < REGIONS - 1; region++) {
        const level = region - 1;
        const out = (FADE + FADING) << level;
        const highest = terrain.highestWithin(level, x, z, out);
        if (highest !== undefined && y - highest - (TURNS << level) > out) shown &= ~(1 << region);
      }
      if (shown !== drawnNow) drawn.write((drawnNow = shown));
    },
    /**
     * Lists the rings' faces in view, after marking the tiles near stretches and lakes again where
     * `marking`, as when a ring listed its faces again, which lists them in view whatever the eye did.
     */
    record(pass: TgpuComputePass, marking: boolean) {
      if (marking) {
        viewWatch.patch({ drawn: NOT_LISTED });
        markTiles.with(pass).dispatchWorkgroups(TILES / 8, TILES / 8, LEVELS);
        spreadTiles.with(pass).dispatchWorkgroups(TILES / 8, TILES / 8, LEVELS);
      }
      planInView.with(pass).dispatchWorkgroups(CLUSTERS / 64);
      sealInView.with(pass).dispatchWorkgroups(1);
      listInView.with(pass).dispatchWorkgroupsIndirect(viewPlan);
      countInView.with(pass).dispatchWorkgroups(1);
      placeInView.with(pass).dispatchWorkgroupsIndirect(viewPlan);
      padInView.with(pass).dispatchWorkgroups(CHUNK / 64, DRAWS.length);
    },
    capture(frame: Frame) {
      viewCounted.request();
      viewCounted.capture(frame);
    },
    pipelines: [markTiles, spreadTiles, planInView, sealInView, listInView, countInView, placeInView, padInView],
    destroy() {
      for (const made of [marks, spread, viewChunks, viewCount, viewPlan, viewCounted, viewDraws, viewList, viewPlaces, viewGroups, viewWatch, ...drawings.map((drawing) => drawing.first.buffer)]) made.destroy();
    },
  };
}

export type Cull = ReturnType<typeof createCull>;
