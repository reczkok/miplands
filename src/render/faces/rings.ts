import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { heightOf, kindOf, GROVE, Water } from '../../world/land.ts';
import { bottomOf, topKindOf, topOf, underKindOf } from '../../world/runs.ts';
import { groundKind, LEVELS, SPAN, type Terrain } from '../../terrain/terrain.ts';
import { QUARTERED, SLIDING, SMOOTH } from '../lod.ts';
import type { Columns } from './columns.ts';
import {
  Cluster,
  CLUSTERS,
  clusterRegion,
  firstTileOf,
  PAGE,
  PAGE_SHIFT,
  pagesOf,
  POOL_PAGES,
  RING_SIDE,
  RING_TILES,
  STAGE,
  STAGED_PAGES,
  STARTS,
  wrapRing,
} from './layout.ts';
import type { Mesher } from './mesher.ts';
import {
  AXES,
  axisOf,
  cornerShade,
  directionOf,
  dryBits,
  extentOf,
  Face,
  FLAT,
  GROUND,
  HUNG,
  lowOf,
  NO_TRUNK,
  occlusionOf,
  OPEN,
  ROOF,
  sidesOf,
  towards,
  wallShade,
} from './pack.ts';
import { Claim, createTrees, RingCell } from './trees.ts';

/** Only levels up to one grove wide list individual trees */
const TREE_LEVELS = Math.log2(GROVE) + 1;
const LANES = 64;
/**
 * What the rings list this time: the regions that list, a bit each, and of those the ones that
 * list again only some tiles; the levels that scrolled; the first level that lists, which the
 * dispatches start from; and of each level, the cells whose faces list again where the lays laid
 * them, from x and y to z and w
 */
const Relist = d.struct({ regions: d.u32, partial: d.u32, scrolled: d.u32, first: d.u32, rects: d.arrayOf(d.vec4i, LEVELS) });
/**
 * A lane's part of its tile's list: the bounds and sides of the faces it staged and how many, and
 * past the stage, where its next face goes in the tile's pages, `STAGING` while it stages
 */
const Listing = d.struct({ low: d.vec3i, high: d.vec3i, sides: d.u32, staged: d.u32, placed: d.u32 });
const STAGING = 0xffffffff;

/** The first level the regions `regions` names list, a level's ring a region past the volume */
const firstLevelOf = (regions: number) => {
  const rings = regions >> 1;
  return rings === 0 ? 0 : 31 - Math.clz32(rings & -rings);
};
/** How many levels from the first one the regions `regions` names list */
const levelCountOf = (regions: number) => {
  const rings = regions >> 1;
  return rings === 0 ? 0 : 32 - Math.clz32(rings) - firstLevelOf(regions);
};

/** Cells from `x0, z0` up to `x1, z1` */
type Rect = [number, number, number, number];
/** Grows `rect` to take in the cells from `x0, z0` up to `x1, z1`, unless they are none */
const take = (rect: Rect, x0: number, z0: number, x1: number, z1: number) => {
  if (x0 >= x1 || z0 >= z1) return;
  rect[0] = Math.min(rect[0], x0);
  rect[1] = Math.min(rect[1], z0);
  rect[2] = Math.max(rect[2], x1);
  rect[3] = Math.max(rect[3], z1);
};

/**
 * The rings' faces: each level's map lists its tiles of 8×8 cells into whole pages of faces, with
 * their bounds, so the faces in view are found tile by tile and a scrolled ring keeps the tiles it
 * kept. A tile's faces gather in workgroup memory, and one reservation takes its pages off the
 * pool. A tile with more faces than its stage holds lists them again straight into its pages, each
 * lane after the lanes before it
 */
export function createRings(root: TgpuRoot, terrain: Terrain, columns: Columns, mesher: Mesher, poolPages = POOL_PAGES) {
  const { where } = terrain;
  const { columnAt, waterAt, blockAt, countIn, runIn, cellUnder, skyUnder, topNear, topOver, sweptShade } = columns;
  const { faces, counts, faceOf } = mesher;
  const relist = root.createUniform(Relist);
  const touchedRects = Array.from({ length: LEVELS }, (): Rect => [0, 0, 0, 0]);
  const invalidates = { land: true };

  const clusters = root.createBuffer(d.arrayOf(Cluster, CLUSTERS)).$usage('storage');
  const clustersOut = clusters.as('mutable');
  const pagesBuffer = root
    .createBuffer(pagesOf(poolPages), (buffer) => {
      const stack = new Uint32Array(poolPages);
      for (let n = 0; n < poolPages; n++) stack[n] = poolPages - 1 - n;
      // Mapped buffers start zeroed, which leaves `fills` and `next` empty
      buffer.patch({ free: poolPages, stack, cut: -1 });
    })
    .$usage('storage');
  const pages = pagesBuffer.as('mutable');

  const staged = tgpu.workgroupVar(d.arrayOf(Face, STAGE));
  const stagedCount = tgpu.workgroupVar(d.atomic(d.u32));
  const stagedTotal = tgpu.workgroupVar(d.u32);
  const stagedLow = tgpu.workgroupVar(d.arrayOf(d.atomic(d.i32), 3));
  const stagedHigh = tgpu.workgroupVar(d.arrayOf(d.atomic(d.i32), 3));
  const stagedSides = tgpu.workgroupVar(d.atomic(d.u32));

  /**
   * The tile's first pages, for its staged faces; where its pages lie on the pool's stack and how
   * many it took, page `k` at `tileBase + tileTaken - 1 - k`; and how many faces they hold, all or none
   */
  const tilePages = tgpu.workgroupVar(d.arrayOf(d.u32, STAGED_PAGES));
  const tileBase = tgpu.workgroupVar(d.u32);
  const tileTaken = tgpu.workgroupVar(d.u32);
  const tileWanting = tgpu.workgroupVar(d.u32);
  const spanFits = tgpu.workgroupVar(d.u32);

  const lanesBefore = tgpu.workgroupVar(d.arrayOf(d.u32, LANES));
  const listing = tgpu.privateVar(
    Listing,
    Listing({ low: d.vec3i(0x7fffffff), high: d.vec3i(-0x7fffffff), sides: 0, staged: 0, placed: STAGING }),
  );

  const pageRow = (at: number) => {
    'use gpu';
    return STARTS[1]! + pages.$.stack[tileBase.$ + tileTaken.$ - 1 - (at >>> PAGE_SHIFT)] * PAGE + (at & (PAGE - 1));
  };

  const stage = (made: d.Infer<typeof Face>) => {
    'use gpu';
    if (listing.$.placed !== STAGING) {
      const at = listing.$.placed;
      listing.$.placed += 1;
      if (at < spanFits.$) faces.$[pageRow(at)] = Face(made);
      return;
    }
    const low = lowOf(made);
    listing.$.staged += 1;
    listing.$.low = std.min(listing.$.low, low);
    listing.$.high = std.max(listing.$.high, low + extentOf(made.shape));
    listing.$.sides |= d.u32(1) << directionOf(made.shape);
    const local = std.atomicAdd(stagedCount.$, 1);
    if (local < STAGE) staged.$[local] = Face(made);
  };

  const emit = tgpu.fn([d.u32, d.vec3i, d.u32, d.vec2i, d.u32, d.u32])((region, corner, direction, size, kind, shade) => {
    'use gpu';
    stage(faceOf(region, corner, direction, size, kind, shade, d.vec2i(NO_TRUNK)));
  });
  const box = tgpu.fn([d.u32, d.vec3i, d.vec3i, d.u32, d.u32, d.u32, d.vec2i])((region, low, size, sides, kind, shade, trunk) => {
    'use gpu';
    for (let direction = d.u32(0); direction < 6; direction++) {
      if (((sides >>> direction) & 1) === 0) continue;
      const axis = axisOf(direction);
      const along = sidesOf(direction);
      const lift = std.select(size[axis], 0, (direction & 1) === 1);
      stage(faceOf(region, low + AXES.$[axis] * lift, direction, d.vec2i(size[along.x], size[along.y]), kind, shade, trunk));
    }
  });

  const trees = createTrees(terrain, box);

  /**
   * Lists the land's faces of a cell of `level`'s map: its top, the tops and undersides of its
   * stretches, its walls down to the columns beside it and the risers that hide a side as the
   * levels part
   */
  const listLandOf = (level: number, cell: d.v2i, ground: d.Infer<typeof RingCell>) => {
    'use gpu';
    const region = level + 1;
    const spacing = d.i32(1) << level;
    const column = ground.column;
    const top = ground.top;
    const kind = ground.kind;
    const at = ground.at;
    const low = d.vec3i(at.x, top, at.y);
    const dry = dryBits(column);

    const around = d.arrayOf(d.i32, 9)();
    for (let n = 0; n < 9; n++) {
      around[n] = heightOf(columnAt(level, cell + d.vec2i(n % 3, std.intdiv(n, 3)) - 1));
    }
    const occlusion = occlusionOf(
      cornerShade(around[1] > top, around[3] > top, around[0] > top),
      cornerShade(around[7] > top, around[3] > top, around[6] > top),
      cornerShade(around[1] > top, around[5] > top, around[2] > top),
      cornerShade(around[7] > top, around[5] > top, around[8] > top),
    );

    // A column of stretches lists the tops and undersides of those under its highest top as
    // plain blocks; its highest top hangs where open air lies under it
    const block = blockAt(level, cell);
    const count = countIn(block, top);
    const hung = std.select(d.u32(0), HUNG, block !== 0 && bottomOf(runIn(block, column, count - 1)) > 0);

    // A far cell of a lake's, or beside one, lies in quarters, so the lake's shore can cross it
    let quartered = false;
    if (level >= QUARTERED) {
      for (let n = 0; n < 9; n++) {
        if ((waterAt(level, cell + d.vec2i((n % 3) - 1, std.intdiv(n, 3) - 1)) & 3) === Water.pool) quartered = true;
      }
    }
    if (quartered) {
      const half = spacing >> 1;
      for (let q = 0; q < 4; q++) {
        emit(region, low + d.vec3i((q & 1) * half, 0, (q >> 1) * half), 2 | hung, d.vec2i(half), kind, occlusion | dry | GROUND);
      }
    } else {
      emit(region, low, 2 | hung, d.vec2i(spacing), kind, occlusion | dry | GROUND);
    }

    // Roofed faces store sky visibility in the corner byte
    const middle = d.vec2f(at) + d.f32(spacing) * 0.5;
    if (block !== 0) {
      for (let i = d.u32(0); i < count; i++) {
        const run = runIn(block, column, i);
        if (bottomOf(run) > 0) {
          const sky = skyUnder(level, d.vec3f(middle.x, d.f32(bottomOf(run)) - 0.5, middle.y));
          emit(
            region,
            d.vec3i(at.x, bottomOf(run), at.y),
            d.u32(3 | FLAT | ROOF),
            d.vec2i(spacing),
            underKindOf(run),
            d.u32(std.round(sky * 255)) | dry,
          );
        }
        if (i + 1 < count) {
          const sky = skyUnder(level, d.vec3f(middle.x, d.f32(topOf(run)) + 0.5, middle.y));
          emit(
            region,
            d.vec3i(at.x, topOf(run), at.y),
            d.u32(2 | FLAT | ROOF),
            d.vec2i(spacing),
            topKindOf(run),
            d.u32(std.round(sky * 255)) | dry,
          );
        }
      }
    }

    for (let side = d.u32(0); side < 4; side++) {
      const direction = side + (side & 2);
      const out = towards(direction).xz;
      const beside = cell + out;
      const lift = out * spacing * d.i32(1 - (direction & 1));
      const base = d.vec3i(at.x + lift.x, 0, at.y + lift.y);
      const upright = sidesOf(direction).x === 1;

      // At the map's edge a skirt drops under the side to the bottom, apart from it, so the
      // side shades as any other
      const outer = std.any(std.lt(beside, d.vec2i())) || std.any(std.ge(beside, d.vec2i(SPAN)));
      const foot = std.min(around[out.x + 1 + (out.y + 1) * 3], top);
      const turn = std.abs(out.yx);
      const before = around[out.x - turn.x + 1 + (out.y - turn.y + 1) * 3];
      const after = around[out.x + turn.x + 1 + (out.y + turn.y + 1) * 3];

      // Where a column here or next door has stretches, walls where a stretch here meets open air
      // next door, past the map's edge too: the highest stretch's up to its top over all the
      // land next door is the wall a top alone would have, hung where its stretch starts over
      // that land, and the rest are plain
      const near = std.select(blockAt(level, beside), 0, outer);
      const swept = block !== 0 || near !== 0;
      if (swept) {
        const there = columnAt(level, beside);
        const reach = std.select(countIn(near, heightOf(there)), 0, outer);
        const above = std.select(heightOf(there), 0, outer);
        for (let i = d.u32(0); i < count; i++) {
          const run = runIn(block, column, i);
          const ceiling = topOf(run);
          let from = bottomOf(run);
          for (let j = d.u32(0); j <= reach && from < ceiling; j++) {
            let to = ceiling;
            let past = ceiling;
            if (j < reach) {
              const other = runIn(near, there, j);
              to = std.min(bottomOf(other), ceiling);
              past = topOf(other);
            }
            if (to > from) {
              let flags = d.u32(FLAT);
              if (i + 1 === count && to === ceiling && above <= ceiling) flags = std.select(d.u32(0), HUNG, from > above);
              const size = std.select(d.vec2i(spacing, to - from), d.vec2i(to - from, spacing), upright);
              const shade = sweptShade(level, beside - turn, beside, beside + turn, from, to, upright);
              const surface = std.select(topKindOf(run), kind, i + 1 === count);
              emit(region, d.vec3i(base.x, from, base.z), direction | flags, size, groundKind(surface, ceiling - to), shade | dry);
            }
            from = std.max(from, past);
          }
        }
      }

      if (block === 0 && outer && foot > 0) {
        emit(region, base, direction, std.select(d.vec2i(spacing, foot), d.vec2i(foot, spacing), upright), kind, d.u32(OPEN) | dry);
      }

      // A top with the land in front standing at it or over it hides a side a cell high, which
      // grows as the two part: listed where this top ends higher than the top over it in front,
      // the highest of a column at the coarser level's top nearest it and any other where it is
      if (level < SLIDING - 1) {
        for (let i = d.u32(0); i < count; i++) {
          const run = runIn(block, column, i);
          const ceiling = topOf(run);
          const over = topOver(level, beside, ceiling - 1);
          if (over < ceiling) continue;
          const highest = i + 1 === count;
          const here = std.select(d.f32(ceiling), topNear(level + 1, cellUnder(level + 1, d.vec2f(at)), d.f32(ceiling)), highest);
          const there = std.select(
            d.f32(over),
            topNear(level + 1, cellUnder(level + 1, d.vec2f(at + out * spacing)), d.f32(over)),
            over === heightOf(columnAt(level, beside)),
          );
          const across = std.select(d.vec2i(spacing, 1), d.vec2i(1, spacing), upright);
          if (here > there)
            emit(
              region,
              d.vec3i(base.x, ceiling - 1, base.z),
              direction | std.select(d.u32(FLAT), 0, highest),
              across,
              std.select(topKindOf(run), kind, highest),
              d.u32(OPEN) | dry,
            );
        }
      }

      if (swept || foot >= top) continue;
      const size = std.select(d.vec2i(spacing, top - foot), d.vec2i(top - foot, spacing), upright);
      emit(region, d.vec3i(base.x, foot, base.z), direction, size, kind, wallShade(before, after, foot, top, upright) | dry);
    }
  };

  const slotOf = (level: number, tile: d.v2i) => {
    'use gpu';
    const world = firstTileOf(where.$.levels[level].xy, level) + tile;
    return d.u32(wrapRing(world.y)) * RING_SIDE + d.u32(wrapRing(world.x));
  };

  /**
   * Whether a level's map tile keeps the faces it listed as the level scrolls: its columns, and
   * the columns round them its faces read, a roofed face's cover 12 cells off, kept their places
   * and none filled again
   */
  const keepsTile = (level: number, tile: d.v2i) => {
    'use gpu';
    const spacing = d.i32(1) << level;
    const margin = std.max(1, std.intdiv(12 + spacing - 1, spacing));
    const low = tile * 8 - margin;
    const high = tile * 8 + 8 + margin;
    const redone = where.$.redone[level];
    if (redone.x < redone.z && redone.y < redone.w && std.all(std.lt(low, redone.zw)) && std.all(std.gt(high, redone.xy))) return false;
    const touched = relist.$.rects[level];
    if (touched.x < touched.z && touched.y < touched.w && std.all(std.lt(low, touched.zw)) && std.all(std.gt(high, touched.xy)))
      return false;
    // A ring that did not scroll kept every tile the lays left alone
    if (((relist.$.scrolled >>> level) & 1) === 0) return true;
    const kept = where.$.kept[level];
    const alongX = (kept.x === 0 && kept.z === SPAN) || (low.x >= kept.x && high.x <= kept.z);
    const alongZ = (kept.y === 0 && kept.w === SPAN) || (low.y >= kept.y && high.y <= kept.w);
    return alongX && alongZ;
  };

  /**
   * The tile takes all the pages its faces fill off the pool, or none and keeps its last list.
   * Safari 27.2 cannot compile a compare-exchange, so a refused take stays subtracted and every
   * later one is refused too: the takes given tile the stack down to the first refused one's top,
   * which `settlePages` makes the free count again
   */
  const takePages = (level: number, at: number, tile: d.v2i) => {
    'use gpu';
    const region = level + 1;
    const total = std.atomicLoad(stagedCount.$);
    const wanted = std.intdiv(total + PAGE - 1, PAGE);
    let top = d.i32(0);
    if (wanted > 0) top = std.atomicSub(pages.$.free, d.i32(wanted));
    const taken = top >= d.i32(wanted);
    if (!taken) std.atomicMax(pages.$.cut, top);
    clustersOut.$[at].at = firstTileOf(where.$.levels[level].xy, level) + tile;
    stagedTotal.$ = total;
    tileBase.$ = d.u32(top) - wanted;
    tileTaken.$ = 0;
    spanFits.$ = 0;
    if (!taken) {
      std.atomicAdd(counts.$[region].lost, total);
      std.atomicAdd(counts.$[region].kept, 1);
      clustersOut.$[at].wanting = 1;
      return;
    }
    tileTaken.$ = wanted;
    spanFits.$ = total;
    std.atomicAdd(counts.$[region].vertexCount, total * 6);
    std.atomicAdd(counts.$[region].pages, wanted);
    const cluster = clustersOut.$[at];
    clustersOut.$[at].retired = cluster.first;
    clustersOut.$[at].retiredPaged = cluster.paged;
    clustersOut.$[at].retiredCount = cluster.count;
    clustersOut.$[at].first = 0;
    if (wanted > 0) clustersOut.$[at].first = pages.$.stack[d.u32(top) - 1];
    clustersOut.$[at].low = d.vec3i(std.atomicLoad(stagedLow.$[0]), std.atomicLoad(stagedLow.$[1]), std.atomicLoad(stagedLow.$[2]));
    clustersOut.$[at].high = d.vec3i(std.atomicLoad(stagedHigh.$[0]), std.atomicLoad(stagedHigh.$[1]), std.atomicLoad(stagedHigh.$[2]));
    clustersOut.$[at].paged = wanted;
    clustersOut.$[at].count = total;
    clustersOut.$[at].sides = std.atomicLoad(stagedSides.$);
    clustersOut.$[at].wanting = 0;
  };

  /**
   * Lists the rings' faces in the levels `relist` names, as two pipelines from one definition: the
   * land's with `listsTrees` false, then the trees'. The land takes its room first, so a ring that
   * runs out of room drops trees, never ground
   */
  const ringsOf = (listsTrees: boolean) => {
    // Each ring's land, then its trees, so the nearer rings' crowns lay their depth before farther land draws
    const kind = listsTrees ? RING_TILES : 0;
    return root
      .createComputePipeline({
        compute: tgpu.computeFn({
          workgroupSize: [8, 8],
          in: { id: d.builtin.globalInvocationId, tile: d.builtin.workgroupId, lane: d.builtin.localInvocationIndex },
        })(({ id, tile, lane }) => {
          'use gpu';
          const level = tile.z + relist.$.first;
          if (((relist.$.regions >>> (level + 1)) & 1) === 0) return;
          // A level that only scrolled lists again only the tiles whose columns it did not keep
          const at = kind + level * 2 * RING_TILES + slotOf(level, d.vec2i(tile.xy));
          if (((relist.$.partial >>> (level + 1)) & 1) !== 0) {
            // A tile the pool could not hold whole lists again with its ring
            if (lane === 0) tileWanting.$ = clustersOut.$[at].wanting;
            if (std.workgroupUniformLoad(tileWanting.$) === 0 && keepsTile(level, d.vec2i(tile.xy))) return;
          }

          if (lane === 0) {
            for (let k = 0; k < 3; k++) {
              std.atomicStore(stagedLow.$[k], 0x7fffffff);
              std.atomicStore(stagedHigh.$[k], -0x7fffffff);
            }
            if (listsTrees) trees.start();
          }
          std.workgroupBarrier();

          const cell = d.vec2i(id.xy);
          const column = columnAt(level, cell);
          const ground = RingCell({
            at: where.$.levels[level].xy + cell * (d.i32(1) << level),
            column,
            top: heightOf(column),
            kind: kindOf(column),
          });
          let claimed = Claim({ word: 0, job: 0 });
          if (listsTrees) claimed = trees.claim(level, ground);

          // Replay the listing into allocated pages only when the workgroup stage overflowed
          for (let pass = 0; pass < 2; pass++) {
            if (pass === 1) {
              lanesBefore.$[lane] = listing.$.staged;
              std.workgroupBarrier();
              if (lane === 0) {
                let sum = d.u32(0);
                for (let i = 0; i < LANES; i++) {
                  const n = lanesBefore.$[i];
                  lanesBefore.$[i] = sum;
                  sum += n;
                }
              }
              std.workgroupBarrier();
              listing.$.placed = lanesBefore.$[lane];
            }
            if (listsTrees) {
              trees.list(level, ground, claimed);
              std.workgroupBarrier();
              trees.listGrown(level, lane, LANES);
            } else listLandOf(level, cell, ground);
            if (pass === 1) break;

            for (let k = 0; k < 3; k++) {
              std.atomicMin(stagedLow.$[k], listing.$.low[k]);
              std.atomicMax(stagedHigh.$[k], listing.$.high[k]);
            }
            std.atomicOr(stagedSides.$, listing.$.sides);
            std.workgroupBarrier();
            if (lane === 0) takePages(level, at, d.vec2i(tile.xy));

            const total = std.workgroupUniformLoad(stagedTotal.$);
            const taken = std.workgroupUniformLoad(tileTaken.$);
            for (let k = lane; k < taken; k += LANES) {
              const page = pages.$.stack[tileBase.$ + taken - 1 - k];
              if (k + 1 < taken) pages.$.next[page] = pages.$.stack[tileBase.$ + taken - 2 - k];
              pages.$.fills[page] = std.min(total - k * PAGE, PAGE);
              if (k < STAGED_PAGES) tilePages.$[k] = page;
            }
            std.workgroupBarrier();

            if (total <= STAGE || taken === 0) {
              for (let i = lane; i < spanFits.$; i += LANES)
                faces.$[STARTS[1]! + tilePages.$[i >>> PAGE_SHIFT] * PAGE + (i & (PAGE - 1))] = Face(staged.$[i]);
              break;
            }
          }
        }),
      })
      .$name(listsTrees ? 'listTrees' : 'listLand');
  };

  const listLand = ringsOf(false);
  const listTrees = ringsOf(true);

  /** Gives back to the pool a chain of `paged` pages from `first`, and the ring's faces and pages they held */
  const giveBack = (region: number, first: number, paged: number, count: number) => {
    'use gpu';
    const top = d.u32(std.atomicAdd(pages.$.free, d.i32(paged)));
    let page = first;
    for (let k = d.u32(0); k < paged; k++) {
      pages.$.stack[top + k] = page;
      pages.$.fills[page] = 0;
      page = pages.$.next[page];
    }
    std.atomicSub(counts.$[region].vertexCount, count * 6);
    std.atomicSub(counts.$[region].pages, paged);
  };

  const listedCluster = (lane: number) => {
    'use gpu';
    return lane + relist.$.first * 2 * RING_TILES;
  };

  /**
   * Empties, before the rings list, the clusters of a listing ring whose slot now holds another
   * tile of the world, a lane each, as a scroll or a jump moved the ring
   */
  const freeTiles = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const index = listedCluster(id.x);
      if (index >= CLUSTERS) return;
      const region = clusterRegion(index);
      if (((relist.$.regions >>> region) & 1) === 0) return;
      const level = region - 1;
      const slot = d.vec2i(index % RING_SIDE, std.intdiv(index, RING_SIDE) % RING_SIDE);
      const first = firstTileOf(where.$.levels[level].xy, level);
      const world = first + d.vec2i(wrapRing(slot.x - first.x), wrapRing(slot.y - first.y));
      const cluster = clustersOut.$[index];
      if (std.all(std.eq(cluster.at, world))) return;
      giveBack(region, cluster.first, cluster.paged, cluster.count);
      clustersOut.$[index].at = d.vec2i(world);
      clustersOut.$[index].paged = 0;
      clustersOut.$[index].count = 0;
      clustersOut.$[index].sides = 0;
    }),
  });

  /** Gives the pool back the pages taken past the first refused tile, from one thread after the rings list */
  const settlePages = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const cut = std.atomicExchange(pages.$.cut, -1);
      if (cut >= 0) std.atomicStore(pages.$.free, cut);
    }),
  });

  /** Gives back, after the rings list, the chains their tiles' new lists replaced, a lane a cluster */
  const retireTiles = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const index = listedCluster(id.x);
      if (index >= CLUSTERS) return;
      const cluster = clustersOut.$[index];
      if (cluster.retiredPaged === 0 && cluster.retiredCount === 0) return;
      giveBack(clusterRegion(index), cluster.retired, cluster.retiredPaged, cluster.retiredCount);
      clustersOut.$[index].retiredPaged = 0;
      clustersOut.$[index].retiredCount = 0;
    }),
  });

  return {
    clusters,
    pagesBuffer,
    pages,
    invalidates,

    /**
     * Which regions list this time, of `regions` that list whole or, as `scrolled` has a bit for
     * each ring that scrolled, only the tiles whose columns their level did not keep. A ring not
     * listed again whole lists again the tiles about the cells `laid` names, the terrain's
     * `touched`, and the tiles that the pool last could not hold whole, as `wanting` has a bit for
     * each ring that holds one
     */
    plan(regions: number, scrolled: number, wanting: number, laid?: ArrayLike<number>) {
      const scrolledRings = (scrolled << 1) & regions & ~1;
      let partial = scrolledRings;
      const whole = regions & ~partial;
      let touched = 0;

      for (let level = LEVELS - 1; level >= 0; level--) {
        const rect = touchedRects[level]!;
        rect[0] = rect[1] = SPAN;
        rect[2] = rect[3] = 0;
        if (laid && invalidates.land) take(rect, laid[level * 4]!, laid[level * 4 + 1]!, laid[level * 4 + 2]!, laid[level * 4 + 3]!);
        // Include parent edits because the finer ring reads parent heights for hidden sides
        const parent = touchedRects[level + 1];
        if (parent && level < SMOOTH - 2 && parent[0] < parent[2]) {
          // The parent's cells in this level's, whose map starts elsewhere
          const finer = terrain.origins[level]!;
          const coarser = terrain.origins[level + 1]!;
          const ox = (coarser.x - finer.x) >> level;
          const oz = (coarser.y - finer.y) >> level;
          take(rect, parent[0] * 2 + ox - 2, parent[1] * 2 + oz - 2, parent[2] * 2 + ox + 2, parent[3] * 2 + oz + 2);
        }
        if (rect[0] < rect[2] && rect[1] < rect[3]) touched |= 1 << (level + 1);
        else rect.fill(0);
      }

      touched = (touched | wanting) & ~whole;
      regions |= touched;
      partial |= touched;
      if (regions !== 0)
        relist.write({ regions, partial, scrolled: scrolledRings >> 1, first: firstLevelOf(regions), rects: touchedRects });
      return regions;
    },
    /** Lists the rings `regions` names, as `plan` gave them, dispatching only from the first level that lists to the last */
    record(pass: TgpuComputePass, regions: number) {
      const levels = levelCountOf(regions);
      if (levels === 0) return;
      const first = firstLevelOf(regions);
      const tiles = Math.ceil((levels * 2 * RING_TILES) / 64);
      freeTiles.with(pass).dispatchWorkgroups(tiles);
      listLand.with(pass).dispatchWorkgroups(RING_SIDE, RING_SIDE, levels);
      const treed = Math.min(first + levels, TREE_LEVELS) - first;
      if (treed > 0) listTrees.with(pass).dispatchWorkgroups(RING_SIDE, RING_SIDE, treed);
      settlePages.with(pass).dispatchWorkgroups(1);
      retireTiles.with(pass).dispatchWorkgroups(tiles);
    },

    pipelines: [listLand, listTrees, freeTiles, settlePages, retireTiles],
    destroy() {
      for (const made of [clusters, pagesBuffer]) made.destroy();
    },
  };
}

export type Rings = ReturnType<typeof createRings>;
