import { d, std, tgpu, type Configurable } from 'typegpu';
import { VIEW } from '../../app/reach.ts';
import { LEVELS, SPAN, STEP } from '../../terrain/terrain.ts';
import { REGIONS } from '../lod.ts';
import { Face } from './pack.ts';

/** Faces a page of the rings' list holds: a ring's tile lists its faces into a chain of pages from the rings' one pool. */
export const PAGE = 64;
/**
 * Faces each region can hold, the volume then each level's ring. The volume's faces past its part
 * are not listed but counted as lost; the rings' parts add up to one pool of pages that any ring's
 * tiles take from. Rings 0 to 3 hold a recipe oak's baked wood and crown boxes over a ring's worth
 * of woods, level 3's the most: each the densest woods' peak plus a quarter. The volume leaves room
 * for the faces behind leaves, a wood's twice its others, and for what the player builds and digs,
 * its peak plus a quarter too.
 */
const CAPACITIES = [9 << 15, 9 << 15, 13 << 15, 25 << 15, 45 << 15, 1 << 18, 1 << 18, 1 << 18, 1 << 18].map(
  // A ring's tile fills whole pages, half its last one left empty on average
  (count, region) => (region === 0 ? count : Math.ceil((count * VIEW * VIEW) / PAGE) * PAGE + (SPAN / 8) ** 2 * PAGE),
);
/** Where each region's faces start in the list: the volume's from 0. */
export const STARTS = CAPACITIES.map((_, region) => CAPACITIES.slice(0, region).reduce((sum: number, count) => sum + count, 0));
export const VOLUME_FACES = CAPACITIES[0]!;
export const LISTED = STARTS[REGIONS - 1]! + CAPACITIES[REGIONS - 1]!;
/** The rings' pages, one pool from level 0's ring's first face: page `p` holds the faces from `STARTS[1] + p * PAGE`. */
export const POOL_PAGES = (LISTED - STARTS[1]!) / PAGE;
/** The largest buffer the land binds, its list, which a far View distance takes past WebGPU's default limits. */
export const LARGEST_BINDING = LISTED * d.sizeOf(Face);

/**
 * The rings' one pool of pages: how many are free, the free ones' stack, then each page's faces,
 * 0 for a free one, and the next page of its tile's chain; and the free count a tile was first
 * refused at since the last settle, -1 if none.
 */
export const pagesOf = (poolPages: number) =>
  d.struct({
    free: d.atomic(d.i32),
    stack: d.arrayOf(d.u32, poolPages),
    fills: d.arrayOf(d.u32, poolPages),
    next: d.arrayOf(d.u32, poolPages),
    cut: d.atomic(d.i32),
  });
export const Pages = pagesOf(POOL_PAGES);

/**
 * A region's draw; how many faces it lost when last listed, the volume's past its part and a
 * ring's of the tiles the pool could not hold whole; how many tiles kept their last list; and the
 * pool's pages a ring holds.
 */
export const Draw = d.struct({
  vertexCount: d.atomic(d.u32),
  instanceCount: d.u32,
  firstVertex: d.u32,
  firstInstance: d.u32,
  lost: d.atomic(d.u32),
  kept: d.atomic(d.u32),
  pages: d.atomic(d.u32),
});
export const DRAW = d.sizeOf(Draw);

/** How many tiles of 8×8 cells a side, and in all, each ring's map holds. */
export const RING_SIDE = SPAN / 8;
export const RING_TILES = RING_SIDE * RING_SIDE;
/** The tiles' lists of every ring, a level's land's then its trees'. */
export const CLUSTERS = 2 * LEVELS * RING_TILES;
/**
 * The faces a ring's tile listed: their bounds, how many, the directions they face, a bit each,
 * and the first of the chain of pages they fill and its length; the world tile they belong to; the
 * chain a new list replaced, for `retireTiles` to free; and whether the pool could not hold the
 * tile's list whole, when it keeps its last list in place, or none where it moved.
 */
export const Cluster = d.struct({
  low: d.vec3i,
  paged: d.u32,
  high: d.vec3i,
  count: d.u32,
  at: d.vec2i,
  sides: d.u32,
  first: d.u32,
  retired: d.u32,
  retiredPaged: d.u32,
  retiredCount: d.u32,
  wanting: d.u32,
});
/** The region a tile's list belongs to. */
export const clusterRegion = (index: number) => {
  'use gpu';
  return std.intdiv(index, 2 * RING_TILES) + 1;
};
/** A tile's place along a ring's side, wrapped as a scroll keeps it: by a mask while the side is a power of two. */
export const wrapRing =
  (RING_SIDE & (RING_SIDE - 1)) === 0
    ? (along: number) => {
        'use gpu';
        return along & (RING_SIDE - 1);
      }
    : (along: number) => {
        'use gpu';
        return ((along % RING_SIDE) + RING_SIDE) % RING_SIDE;
      };
/** The world tile a level's map starts at, from its origin. */
export const firstTileOf = (origin: d.v2i, level: number) => {
  'use gpu';
  return d.vec2i(std.intdiv(origin.x, d.i32(8) << level), std.intdiv(origin.y, d.i32(8) << level));
};
/** How many faces a ring's tile gathers before it lists them, and the pages they fill. */
export const STAGE = 768;
export const STAGED_PAGES = STAGE / PAGE;

/** The regions that cast the sun's shadow: the volume and the three finest rings. */
export const CASTING = 4;
/**
 * Every column within this many cells of the eye, by the larger of its two ways, casts from one
 * of those regions wherever the levels stand: the coarsest ring's half side, less how far its
 * centre strays from the eye.
 */
export const CASTS = ((SPAN / 2) << (CASTING - 2)) - (STEP << (CASTING - 2)) * 0.75;

/**
 * What a corner of a face hands its pixels. Every value a corner carries costs the draw bandwidth
 * between its stages, so its pixels work out the rest: the world point from `near` and the eye,
 * and how far under a ring's side's top from `across` and the face's size.
 */
export const Corner = d.struct({
  position: d.vec4f,
  /**
   * The point from the eye. Its change across a pixel keeps its precision where the world
   * position, thousands of cells out, changes by only a few steps of a float.
   */
  near: d.vec3f,
  /** Where the pixel lies between the face's corners, in cells from its first. */
  across: d.vec2f,
  shape: d.u32,
  /** The face's shade, then its region. */
  shade: d.u32,
  /**
   * A leaf face's trunk: the nearest to the middle of its cell, which is the crown's it belongs to.
   * Thin wood's: where its middle lies across its pattern, and 1 or 2 as its length runs down or
   * along the pattern; nothing on other faces.
   */
  trunk: d.vec2f,
});
export const Seen = d.struct({ color: d.vec4f });

/** Faces a run of a drawing draws, four corners a face that its two triangles share by index. */
export const CHUNK = 4096;
/** Workgroups a row of a dispatch over the pool's pages, a workgroup a page, takes. */
export const WIDE = 32768;

/** Cells a side of the tiles the rings' faces are classed by, and how many tiles a side a level's map holds. */
export const TILE = 4;
export const TILES = SPAN / TILE;

/**
 * The groups of the rings' faces in view: those clear of the fades, `RICHER` past them for the
 * faces near stretches or a lake, `LEAVES` for the leaves away from them and `RICHER_LEAVES` for
 * the leaves near them, and those in the fades. They draw in three, as `DRAWS` starts them: the
 * groups of plain faces together, then the leaves', then the fades, each draw in runs of its own
 * faces, so a draw's corners take one branch together where it reads stretches.
 */
export const [CLEAR, RICHER, LEAVES, RICHER_LEAVES, FADES] = [0, 1, 2, 3, 4];
export const GROUPS = 5;
/**
 * The group each draw of the rings' faces in view starts at: the plain faces, whose shader holds
 * no leaves' shading, then the leaves and the fades, which share one shader.
 */
export const DRAWS = [CLEAR, LEAVES, FADES] as const;
/**
 * A ring's face in view as the list of faces in view holds it: its row of the pool's faces, under
 * `ROW_MASK`, with `RICH_BIT` where its corners read the columns' stretches and the lakes around
 * them, and `FADE_BIT` where its level fades, which sets it a little further back.
 */
export const RICH_BIT = 0x40000000;
export const FADE_BIT = 0x20000000;
export const ROW_MASK = FADE_BIT - 1;
/**
 * Whether a drawing of faces reads the columns' stretches and the lakes around its corners. A
 * vertex shader that holds those lookups runs slower everywhere, even where they find nothing, so
 * the faces away from stretches and lakes draw with this false, which compiles the lookups to what
 * they find there.
 */
export const RICH = tgpu.slot(true);
/**
 * Whether a drawing of the rings' faces in view leaves `RICH` to each face, as `richFace` holds
 * it from the face's `RICH_BIT`: the faces a draw takes together all read alike, so the lookups
 * cost a branch rather than a pipeline.
 */
export const BY_FACE = tgpu.slot(false);
export const richFace = tgpu.privateVar(d.bool, true);
/**
 * Whether a drawing of the rings' faces in view holds no leaves, as the plain faces' draw does, so
 * its shading compiles out the crowns', the leaves' and their glow: a pixel of bare land runs
 * leaner and more of them run at once.
 */
export const NO_LEAVES = tgpu.slot(false);
/** Whether a drawing draws only the volume's faces, region 0, so its shading compiles out the rings'. */
export const ONLY_VOLUME = tgpu.slot(false);
/** Fills a drawing of faces that never stands near stretches or lakes. */
export const plainly = () => (cfg: Configurable) => cfg.with(RICH, false);
/** Fills a drawing of the volume's faces alone. */
export const volumeAlone = () => (cfg: Configurable) => cfg.with(RICH, false).with(ONLY_VOLUME, true);
