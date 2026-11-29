import { brackenFaces, brackenTiles } from './bracken.ts';
import { bracken, drawn as drawnArt, drawnCount, drawnSlots, hewn, strata, reliefArt, printArt, endGrain, faceLayers, layer as artLayer, layerCount, direction as artDirection, painted, texels } from './art.ts';
import * as foliage from './foliage.ts';
import {
  bindings,
  cameras,
  images,
  liveLists,
  materials,
  passes,
  readback,
  shading,
  type Frame,
} from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type Configurable, type TgpuComputePass, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { barky, DRY_MASK, DRY_SHIFT, floored, Kind, SEA, STOREYS, VOLUME, woody } from './cells.ts';
import { bladesAt, FAR_BLADES } from './grass.ts';
import { COVER, REACH as PEBBLES } from './pebbles.ts';
import type { Stands } from './stands.ts';
import { broadleafOf, standColorOf, standing, standsAt, tonedTreeColorOf, ALPINE, alpineToneOf, bareSlopeAt, clumpOf, FLOOR, GROVE, GULLIES, gulliesAt, PALM_TALL, STRATA, stratumOf, colorOf, heightOf, kept, kindOf, LAWN, lawnOf, leafy, Look, mixLooks, pebbleOf, roughnessOf, groveBox, SHAPE_BOXES, shapeBox, SNOW, snowLineAt, STEEP, strewnOf, surfaceOf, treeOf, trunkOf, turfOf, turnOf, unpackLook, Water } from './land.ts';
import { groundKind, HANDLES, hiddenBy, LEVELS, levelReach, LOOKS, MARGIN, overhead, SPAN, STEP, type Terrain, WATERS } from './terrain.ts';
import { bottomOf, runOf, topKindOf, topOf, underKindOf } from './runs.ts';
import { BRIGHTEST, leafTile, PIXELS } from './leaftile.ts';
import { VIEW } from './reach.ts';
import * as recipesOf from './recipes.ts';
import { off } from './suspects.ts';

/** The volume, then each level's ring. */
export const REGIONS = LEVELS + 1;
const TREE_LEVELS = Math.log2(GROVE) + 1;
/**
 * From this region out the land is drawn as one surface rather than blocks: each top's corners
 * meet the tops beside it that differ from it by no more than `GENTLE` of the level's cells.
 */
const SMOOTH = 5;
const GENTLE = 1.5;
/** From level 4 out, where cliffs are narrower than a cell, slopes up to this many cells a cell smooth, so a range's flanks never stand in blocks. */
const FLANKS = 4;
/**
 * How far from a far lake's surface its shore's land stands, in its level's cells: under it where
 * the lake's cells wet the land, over it where they leave it dry.
 */
const SHORE = 1 / 16;
/** How wet a lake's cells' blend leaves the land where its shore runs, a little over half so a straight shore lies just inside its cells. */
const EDGE = 0.55;
/** The first level whose lakes' shores cross its cells: its cells by a lake's lie in quarters. */
export const QUARTERED = SMOOTH - 2;
/** The most a corner moves, in its region's cells, as it smooths into the land and turns into the coarser level's: `FLANKS` of its own and of the coarser level's cells twice over. */
export const TURNS = FLANKS * 3;
/** Faces a page of a ring's list holds, and the most pages a tile holds: a tile's faces fill pages its region keeps free. */
export const PAGE = 64;
const TILE_PAGES = 32;
/**
 * Faces each region can hold, the volume then each level's ring, and where its part of the list
 * starts. A face past its region's part is not listed but counted as lost. Rings 0 to 3 hold a
 * recipe oak's baked wood and crown boxes over a ring's worth of woods, level 3's the most: each
 * the densest woods' peak plus a quarter. The volume leaves room for the faces behind leaves, a
 * wood's twice its others, and for what the player builds and digs, its peak plus a quarter too.
 */
const CAPACITIES = [9 << 15, 9 << 15, 13 << 15, 25 << 15, 45 << 15, 1 << 18, 1 << 18, 1 << 18, 1 << 18].map(
  // A ring's tile fills whole pages, half its last one left empty on average
  (count, region) => (region === 0 ? count : Math.ceil((count * VIEW * VIEW) / PAGE) * PAGE + (SPAN / 8) ** 2 * PAGE),
);
/** Where each region's faces start in the list. */
export const STARTS = CAPACITIES.map((_, region) => CAPACITIES.slice(0, region).reduce((sum: number, count) => sum + count, 0));
const LISTED = STARTS[REGIONS - 1]! + CAPACITIES[REGIONS - 1]!;
const STARTS_AT = tgpu.const(d.arrayOf(d.u32, REGIONS), STARTS);
const CAPACITIES_AT = tgpu.const(d.arrayOf(d.u32, REGIONS), [...CAPACITIES]);
/** Where each region's pages start, from level 0's ring's first, then the rings' pages in all. */
export const PAGES_OF = [...STARTS.map((start) => Math.max(start - STARTS[1]!, 0) / PAGE), (LISTED - STARTS[1]!) / PAGE];
const RING_PAGES = PAGES_OF[REGIONS]!;
const PAGES_FROM = tgpu.const(d.arrayOf(d.u32, REGIONS + 1), PAGES_OF);
/** The regions that cast the sun's shadow: the volume and the three finest rings. */
const CASTING = 4;
/**
 * Every column within this many cells of the eye, by the larger of its two ways, casts from one
 * of those regions wherever the levels stand: the coarsest ring's half side, less how far its
 * centre strays from the eye.
 */
export const CASTS = ((SPAN / 2) << (CASTING - 2)) - (STEP << (CASTING - 2)) * 0.75;
/**
 * Each level's ring covers its whole map, under the finer ones too, and from `FADE` of the finer
 * level's cells from the eye for `FADING` more the two trade pixels: whichever way the levels
 * have stepped, both are there across the band.
 */
export const FADE = 96 * VIEW;
export const FADING = 18 * VIEW;
/** How far out, in cells, the far land turns from its maps' blocks to one smooth surface. */
const SMOOTH_FROM = 6000;
/**
 * The first region drawn as one surface. Far land keeps its blocks, each level's sliding to the
 * coarser level's as they fade, out to the first map that begins at or past `SMOOTH_FROM` cells,
 * never nearer than `SMOOTH`.
 */
const SMOOTH_AT = (() => {
  let region = SMOOTH;
  while (region < REGIONS && FADE * 2 ** (region - 2) < SMOOTH_FROM) region++;
  return region;
})();
/** The first region whose blocks do not slide as they fade: the one that turns into one surface. */
const SLIDING = SMOOTH_AT - 1;
/** How far out, in cells, the land shows a crown: past it every pixel is the smooth far land's. */
export const CROWNS_REACH = FADE * 2 ** (SLIDING - 1);
/**
 * How far land `reach` from the eye has faded out of `level` towards the next coarser, 0 to 1:
 * the two trade pixels between. The land's rings and the water's levels both read it.
 */
export const fadeOf = (level: number, reach: number) => {
  'use gpu';
  return std.saturate((reach / d.f32(d.u32(1) << d.u32(level)) - FADE) / FADING);
};
/**
 * What the land's colour carries in its alpha past its light: this plus the level its land was
 * drawn from, so the passes after it read the level each pixel kept rather than choosing it again.
 *
 * The contract on `hdr`'s alpha, which the water reads through `keptOf`: 16 to 16 + `LEVELS` - 1,
 * whole, is a level the land drew; anything else means no land of the levels drew the pixel, and
 * the water chooses its level from the depth there. Nothing reads the alpha as coverage. Any opaque
 * drawing into `hdr` before the water writes an alpha below 16, such as 1, or leaves it untouched.
 */
const KEPT = 16;
/** The level the land drawn at a pixel came from, from its colour's alpha, or -1 where none of the land's drawings drew it alone. */
export const keptOf = (alpha: number) => {
  'use gpu';
  const level = alpha - KEPT;
  return std.select(d.i32(-1), d.i32(level), level >= 0 && level < LEVELS && std.fract(level) === 0);
};
/**
 * Level 0's ring lies under the whole volume, and the volume gives way to it over this band of
 * distances from the eye, in cells, by the largest of their three ways: well inside the volume's
 * side, top and floor wherever it stands, so the hand-over stays where it is when the volume moves.
 */
export const HANDOVER = [40, 50] as const;
/**
 * The world's recipe trees listed near the eye: at most this many the volume reaches, over the
 * grove squares `WOODS_SQUARES` each way of the volume's middle, by a workgroup of `WOODS_LANES`.
 */
const WOODS_SQUARES = Math.ceil((HANDOVER[1] + GROVE * 2) / 8);
const WOODS_ACROSS = WOODS_SQUARES * 2 + 1;
const WOODS_LANES = 256;
export const WOODS_NEAR = Math.ceil(WOODS_ACROSS ** 2 / WOODS_LANES) * WOODS_LANES;
const NEAR_SHARE = WOODS_NEAR / WOODS_LANES;
/**
 * A world tree's fine twigs fade out between `TWIGS_FADE` cells from the eye, each run at its own
 * distance, counting its height only where it lies under the eye, so a giant's high limbs show over
 * an eye that stands near it; the thin wood that carries its masses, and a palm's, stand as far as
 * the volume reaches.
 */
const TWIGS_FADE = [24, 32] as const;
/** The highest a world tree's thin wood reaches over the land under it: an eye this far over the volume's reach sees none. */
const TWIGS_OVER = 48;
/** A listed near tree's word bit: it stands past the twigs' fade, so only its stem and carrying wood are drawn. */
const CARRYING_ONLY = 1 << 16;
/** How far a blob's one box reaches past the finest ring, as the rings' wood leaves room for it. */
const MASS_REACH = d.vec3f(...recipesOf.MASS_REACH);
/** No world tree's trunk: the faces listed find their crowns themselves. */
const NO_TRUNK = -0x40000000;
const WoodDraw = d.struct({ vertexCount: d.u32, instanceCount: d.u32, firstVertex: d.u32, firstInstance: d.u32 });
/**
 * The depth of the nearest land where levels fade, laid undithered before the fades: the two
 * representations a pixel trades between fade from that land's point on its ray, so one of them
 * keeps the pixel. A face farther or nearer than that point by more than `APART` of its own
 * distance lies behind other land or in front of it, and fades from its own point.
 */
const Nearest = bindings.layout({ nearest: { texture: d.textureDepth2d() } });
export const APART = 0.25;
/**
 * How much further back each level's fading faces lie than the level before, as a share of their
 * reversed depth, so the step scales as a float's ulp does: 512 ulps of 1.0, a few cells at the
 * farthest level. It lets the fades' colour pass go without a cutout: where two levels' land lies
 * level, both would pass its `equal` test, their depths differing there by up to a hundred ulps.
 */
const PUSH = 2 ** -14;
/** How far, in cells, a face's pattern stands out of it up close. */
const BUMP = artDirection === 'crisp' ? 0.006 : artDirection === 'smooth' ? 0.0065 : 0.05;
/** Bedrock's three tones, linear, which even out to its colour far off, and the least light it shows them in. */
const ROCK = { black: d.vec3f(0.01), charcoal: d.vec3f(0.045), pale: d.vec3f(0.22), least: 0.6 } as const;
/** Loose grey-brown rock under the bare heights. */
const SCREE = d.vec3f(0.17, 0.15, 0.12);
/**
 * The far land's relief in cells: its slow roll, patches at two finer scales on its slopes, and
 * the strata's ledges on its steep faces, as a share of a band; and how far each stratum's tone
 * strays from the rock's. Each is fixed in the world and the same from every side.
 */
const RELIEF = { roll: 10, patches: 5, grain: 2, ledges: 0.12, tones: 0.12 } as const;
/**
 * Woods far off: their crowns' size, their groves', their stands', how far their edge wanders, how high they
 * stand over the meadow and how much a crown bulges; conifers take over from broadleaf between
 * the heights `conifers` gives.
 */
const CANOPY = { crown: 7, grove: 26, stand: 110, ragged: 60, tall: 3, bulge: 1.5, conifers: [SEA + 140, SEA + 420] } as const;
/** The far land's colour and how far out of its surface it stands, its relief. */
const FarLand = d.struct({ color: d.vec3f, relief: d.f32 });
/**
 * Woods on the coarse maps from region `CROWNS.from` out, the width-16 map's, stand as
 * block crowns half a map cell across over their meadow and the tops of their raised columns:
 * clumped in groves, each `CROWNS.rise` of its width a step up to `CROWNS.steps` steps, with gaps
 * to the floor. A pixel marches its ray through them up to `CROWNS.march` crowns, so a crown shows
 * its wall towards the eye, and each is shaded by the crown towards the sun.
 */
const CROWNS = { from: 5, rise: 0.375, steps: 3, march: 8 } as const;
/** Where a pixel's ray meets the far crowns: its point, over the face, the way it faces, the crown's step and place. */
const Crown = d.struct({ at: d.vec3f, normal: d.vec3f, step: d.f32, cell: d.vec2f });
/** A riser shades as the slope it makes as it narrows from this many pixels tall to one. */
const RISER = 2;
/** The steepest slope relief turns a normal by, and how near edge-on a face shows none. */
const [TILT, EDGE_ON] = [0.6, 0.05];

/**
 * A rectangle: the column of its least corner; then its shape, its two sizes less one in 12 bits
 * each and its direction; then its shade, the occlusion of its four corners in 8 bits, its
 * dryness in 3, its kind in 5, its region in 4, whether it is the
 * land's own top, and its least corner's height in 11.
 */
const Face = d.struct({ x: d.i32, z: d.i32, shape: d.u32, shade: d.u32 });
/** The faces a ring's tile of 8×8 cells listed: the pages they fill in its region, their bounds and the directions they face, a bit each. */
const Cluster = d.struct({ low: d.vec3i, paged: d.u32, high: d.vec3i, count: d.u32, sides: d.u32, pages: d.arrayOf(d.u32, TILE_PAGES) });
/** How many tiles a side, and in all, each ring's map holds. */
const RING_SIDE = SPAN / 8;
const RING_TILES = RING_SIDE * RING_SIDE;
/** A tile's place along a ring's side, wrapped as a scroll keeps it: by a mask while the side is a power of two. */
const wrapRing =
  (RING_SIDE & (RING_SIDE - 1)) === 0
    ? (along: number) => {
        'use gpu';
        return along & (RING_SIDE - 1);
      }
    : (along: number) => {
        'use gpu';
        return ((along % RING_SIDE) + RING_SIDE) % RING_SIDE;
      };
/** How many faces a ring's tile gathers before it lists them, and whether a kernel gathers them. */
const STAGE = 768;
/** How many world trees a ring's tile lists across its lanes. */
const GROWN = 32;
const NO_JOB = 0xffffffff;
/** A world tree a ring's tile lists: its template's runs and clusters to list, where and how it stands. */
const Grown = d.struct({ trunk: d.vec2i, foot: d.vec3i, top: d.i32, turn: d.u32, leaf: d.u32, start: d.u32, runs: d.u32, first: d.u32, count: d.u32, crown: d.vec2i });
/** The cells a world tree's run covers before it reaches down to the land, and whether it is thin. */
const RunCells = d.struct({ low: d.vec3i, size: d.vec3i, thin: d.u32 });
const STAGED = tgpu.slot(false);
/** The most runs of faces in view a frame opens, one workgroup each. */
const VIEW_CHUNKS = 65535;
/** The rings' faces in view are listed in this many groups. */
const IN_VIEW_GROUPS = 6;
/**
 * Faces each group of the rings' faces in view holds: all a frame can list, a page from each of
 * `VIEW_CHUNKS` runs, or every ring's face where the rings hold fewer.
 */
export const IN_VIEW = Math.min(LISTED - STARTS[1]!, VIEW_CHUNKS * PAGE);
/** The largest buffer the land binds, its list or its rings' faces in view, which a far View distance takes past WebGPU's default limits. */
export const LARGEST_BINDING = Math.max(LISTED * d.sizeOf(Face), IN_VIEW_GROUPS * IN_VIEW * 4);
const SIZE_MASK = 0xfff;
export const DIRECTION_SHIFT = 24;
/**
 * A leaf face's crown: below `TURNED` its grove of the four round its middle, as
 * `emit` picks it; from it a recipe cluster's, the way out from its middle to the
 * face's in sixteenths of a turn; from `OAKEN` a world oak's, on the grove's trunk.
 */
const GROVE_SHIFT = 27;
const TURNED = 4;
/** A world oak's leaf face: its trunk is the grove's of the four round it, the crown less this. */
const OAKEN = 20;
/** Whether a leaf face of `shape` is a recipe tree's. */
const grownLeaf = (shape: number) => {
  'use gpu';
  return shape >>> GROVE_SHIFT >= TURNED;
};
/** The trunk a leaf face of `shape` at `at` turns out from: its grove's or world oak's, or for a recipe cluster's a point back towards its middle. */
const leafTrunk = (shape: number, at: d.v2f) => {
  'use gpu';
  const crown = shape >>> GROVE_SHIFT;
  const turned = (d.f32(crown - TURNED) / 16) * 2 * Math.PI;
  if (crown >= OAKEN) return foliage.trunkAround(at, crown - OAKEN);
  return std.select(foliage.trunkAround(at, crown), at - d.vec2f(std.cos(turned), std.sin(turned)) * 4, crown >= TURNED);
};
const DRY_AT = 8;
const KIND_AT = 11;
const REGION_AT = 16;
export const HEIGHT_AT = 21;
/** A region's draw, and how many faces it lost to its capacity when last listed. */
const Draw = d.struct({
  vertexCount: d.atomic(d.u32),
  instanceCount: d.u32,
  firstVertex: d.u32,
  firstInstance: d.u32,
  lost: d.atomic(d.u32),
});
const DRAW = d.sizeOf(Draw);

export const AXES = tgpu.const(d.arrayOf(d.vec3i, 3), [d.vec3i(1, 0, 0), d.vec3i(0, 1, 0), d.vec3i(0, 0, 1)]);
/** Occlusion of a face whose corners are all open. */
const OPEN = 0xff;
/** A face's shade has this bit when it is the land's own top, which shades from its cell's look. */
export const GROUND = 1 << 20;
/** How much of burnt ground its bare trunks and their shadows darken from afar, where they stand thickest. */
const TRUNKS = 0.8;
/**
 * A leaf face's corner bits say where it sits in its crown instead: the leaf cells under it and
 * over it, 0 to 7 each.
 */
const crownBits = (under: number, over: number) => {
  'use gpu';
  return d.u32(std.min(under, 7)) | (d.u32(std.min(over, 7)) << 3);
};
/** How much light a crown lets through towards the eye against a low sun. */
const GLOW = 0.7;
/**
 * A recipe tree's bark under its crown sees at least this much of the sky by day, less as the sun
 * sets, and the sunlit ground lights it from under, so no side of its wood goes black; under a
 * canopy both fall as its leaves' ground light does, by `foliage.groundSeen`.
 */
const SHELTERED = 0.6;
/**
 * A leaf block is cut out of its leaf tile in the volume, its holes closing as a pixel of the tile
 * shrinks from `SHARP[0]` pixels of the drawn picture to `SHARP[1]`, and at the latest from
 * `CUT[0]` cells from the eye to `CUT[1]`, by the largest of the three ways as the hand-over
 * measures: past it a crown is its plain blocks, and the faces behind its leaves, which show only
 * through the holes, go undrawn.
 */
const SHARP = [4, 2] as const;
const CUT = [28, 38] as const;
/**
 * The volume lists a face behind leaves too, up to this many leaf cells deep, so the holes show
 * what lies behind them; the deepest leaf face it lists is whole, so a thick crown hides what is
 * past it. A leaf face's depth rides over its crown bits; a face of anything else behind leaves
 * carries `BEHIND`.
 */
const INNER = 2;
const DEPTH_AT = 6;
const BEHIND = 1 << 3;
/** How much darker a leaf face is a leaf cell deeper into its crown. */
const DEEPER = 0.82;
/**
 * A ring's tree is boxes that overlap, its own and its neighbours', so two of its faces can lie in
 * one plane: each face sinks into its box by its own share of this, in cells of its level, and the
 * same one of the two shows on every frame. Past `GROVE` a crown is the land's own raised column,
 * whose top meets the walls of the columns beside it, so its faces stay where they are.
 */
const INSET = 0.03;
/** How many leaf cells deep a volume face of `kind` lies behind a crown's surface, its leaves' or what they grow from. */
const depthOf = (shape: number, shade: number, kind: number) => {
  'use gpu';
  return std.select(std.select(d.u32(0), d.u32(1), (shape & (d.u32(BEHIND) << DIRECTION_SHIFT)) !== 0), (shade >>> DEPTH_AT) & 3, leafy(kind));
};
/** Where a point `at` lies on the plane of a face along `axis`, in cells: its pattern's place. */
const planeOf = (at: d.v3f, axis: number) => {
  'use gpu';
  return std.select(std.select(d.vec2f(at.x, -at.y), d.vec2f(at.x, at.z), axis === 1), d.vec2f(at.z, -at.y), axis === 0);
};
/**
 * Where a face's pixel at `at`, lying at `uv` on the face's plane, falls on its block's leaf tile:
 * each block's face turns, mirrors and shifts the tile its own way, so the tile never repeats from
 * block to block. The tile's place, and its two ways along the face's.
 */
const LeafTile = d.struct({ uv: d.vec2f, x: d.vec2f, y: d.vec2f });
const leafTileOf = (at: d.v3f, uv: d.v2f, facing: d.v3f) => {
  'use gpu';
  randf.seed4(d.vec4f(std.floor(at - facing * 0.5), std.dot(facing, d.vec3f(1, 2, 3))));
  const turn = d.u32(randf.sample() * 8);
  const shift = std.floor(d.vec2f(randf.sample(), randf.sample()) * texels) / texels;
  const flip = std.select(d.f32(1), d.f32(-1), (turn & 4) !== 0);
  const x = std.select(d.vec2f(1, 0), d.vec2f(0, 1), (turn & 1) !== 0) * std.select(d.f32(1), d.f32(-1), (turn & 2) !== 0);
  const y = d.vec2f(-x.y, x.x) * flip;
  const local = std.fract(uv) - 0.5;
  return LeafTile({ uv: x * local.x + y * local.y + 0.5 + shift, x, y });
};
/**
 * Over this many of its cells before a level starts to fade into the next, its land's look turns
 * to the coarser level's, so the two trade pixels that look alike.
 */
const PARENT = 24 * VIEW;

/** How far a smooth region's land at `reach` from the eye has turned into the coarser level's before it fades, the last region apart. */
export const turnedIn = (region: number, reach: number) => {
  'use gpu';
  if (region < SLIDING) return d.f32(0);
  const cell = d.f32(d.u32(1) << d.u32(std.max(d.i32(region) - 1, 0)));
  return std.saturate((reach / cell - FADE + PARENT) / PARENT) * std.select(d.f32(0), d.f32(1), region < REGIONS - 1);
};
/** How far a region's land at `reach` from the eye has turned from blocks to one surface: the last region of blocks turns over the cells before it fades. */
export const smoothedIn = (region: number, reach: number) => {
  'use gpu';
  const turning = turnedIn(region, reach) * std.select(d.f32(0), d.f32(1), region === SLIDING);
  return std.select(turning, d.f32(1), region >= SMOOTH_AT);
};

/**
 * Flags a ring's face carries over its direction. A flat face belongs to a column's stretches
 * under its highest top: a flat top or underside neither smooths nor slides. A hung face belongs
 * to the highest stretch over open air: its top keeps over its underside, and its wall's top over
 * its foot. A roofed face has rock over the air in front of it, which sees the sky under that
 * rock as the volume's air does: in the rings an underside or a top under another stretch, in the
 * volume any face whose air a stretch hangs over.
 */
export const FLAT = 1 << 5;
export const HUNG = 1 << 6;
export const ROOF = 1 << 7;
/** Whether a face of `kind` carries `flag`: a leaf face's bits there hold its crown instead. */
const flagged = (shape: number, kind: number, flag: number) => {
  'use gpu';
  return !leafy(kind) && (shape & (d.u32(flag) << DIRECTION_SHIFT)) !== 0;
};
/** A face's direction from its shape, and its region from its corner's shade. */
const directionOf = (shape: number) => {
  'use gpu';
  return (shape >>> DIRECTION_SHIFT) & 7;
};
const regionOf = (shade: number) => {
  'use gpu';
  return (shade >>> REGION_AT) & 0xf;
};
/** A place on a face's pattern turned and stretched for its second reading, which never lines up with the cells. */
const rotated = (uv: d.v2f) => {
  'use gpu';
  return d.vec2f(uv.x * 0.8 - uv.y * 0.6, uv.x * 0.6 + uv.y * 0.8);
};
/** Noise at a place, weighted by how much of it survives the pixel, and not sampled where none does. */
const keptNoise = (at: d.v2f, weight: number) => {
  'use gpu';
  if (weight <= 0) return d.f32(0);
  return perlin2d.sample(at) * weight;
};
/** A column's dryness as a face's shade holds it. */
const dryBits = (column: number) => {
  'use gpu';
  return ((column >>> DRY_SHIFT) & DRY_MASK) << DRY_AT;
};

/** A direction's axis: x, y or z. Even directions face along it, odd ones against it. */
const axisOf = tgpu.fn([d.u32], d.u32)((direction) => {
  'use gpu';
  return direction >>> 1;
});

/** The unit step a direction faces along. */
export const towards = tgpu.fn([d.u32], d.vec3i)((direction) => {
  'use gpu';
  return AXES.$[direction >>> 1] * (1 - 2 * d.i32(direction & 1));
});

/** The axes a face's two sides run along, turning anticlockwise seen from outside. */
export const sidesOf = tgpu.fn([d.u32], d.vec2u)((direction) => {
  'use gpu';
  const against = direction & 1;
  return d.vec2u((axisOf(direction) + 1 + against) % 3, (axisOf(direction) + 2 - against) % 3);
});

/** Where a rectangle's vertex lies along its two sides, from 0 to 1: six vertices, two triangles. */
export const cornerOf = tgpu.fn([d.u32], d.vec2f)((vertex) => {
  'use gpu';
  const corner = vertex % 6;
  return d.vec2f(d.f32((d.u32(0x32) >>> corner) & 1), d.f32((d.u32(0x2c) >>> corner) & 1));
});

/** Occlusion of a corner from the cells beside it: 0 in a closed corner to 3 in the open. */
const cornerShade = tgpu.fn([d.bool, d.bool, d.bool], d.u32)((a, b, diagonal) => {
  'use gpu';
  if (a && b) return d.u32(0);
  return 3 - d.u32(a) - d.u32(b) - d.u32(diagonal);
});

/** A side face's corner shades, from its foot's two to its top's, in the order its sides run. */
/** A wall's shade from its foot to its top, as the columns in front to either side of it shade its corners as cells would. */
const wallShade = (before: number, after: number, foot: number, top: number, upright: boolean) => {
  'use gpu';
  return sideShade(
    cornerShade(before > foot, true, before > foot - 1),
    cornerShade(after > foot, true, after > foot - 1),
    cornerShade(before >= top, false, before > top),
    cornerShade(after >= top, false, after > top),
    upright,
  );
};
const sideShade = tgpu.fn([d.u32, d.u32, d.u32, d.u32, d.bool], d.u32)((footBefore, footAfter, topBefore, topAfter, upright) => {
  'use gpu';
  return std.select(
    footBefore | (footAfter << 2) | (topBefore << 4) | (topAfter << 6),
    footBefore | (topBefore << 2) | (footAfter << 4) | (topAfter << 6),
    upright,
  );
});


const TINTS = tgpu.const(d.arrayOf(d.vec3f, REGIONS), [
  d.vec3f(0.9, 0.9, 0.9),
  d.vec3f(1, 0.25, 0.2),
  d.vec3f(1, 0.75, 0.1),
  d.vec3f(0.2, 0.9, 0.3),
  d.vec3f(0.15, 0.6, 1),
  d.vec3f(0.7, 0.3, 1),
  d.vec3f(1, 0.4, 0.75),
  d.vec3f(0.9, 0.9, 0.35),
  d.vec3f(0.35, 0.9, 0.9),
]);

/**
 * What the faces show: `levels` 1 tints each level its own colour, 2 and 3 fill the bands between
 * levels with the finer or the coarser alone; `frame` counts the frames TAA blends; `drawn` is
 * the size of the picture drawn, in pixels, and `resolved` its width over the picture TAA
 * resolves, which turns a drawn pixel's measures into a shown one's; `world` the share of each
 * side of the preset's picture the world is drawn at, which turns a drawn pixel's measures into
 * the preset's, so no switch measured in pixels comes nearer as it shrinks; `focal` is in the
 * preset's pixels; and a depth lies
 * `depths.y / (depths.x - depth)` ahead of the eye, from the projection's near and far planes on
 * the CPU, which keeps the far land's distance as exact as its depth; `twigs` 1 draws the recipe
 * trees' fine twigs, 0 only the wood that carries a mass.
 */
export const Shown = d.struct({ levels: d.u32, frame: d.u32, drawn: d.vec2f, focal: d.f32, depths: d.vec2f, resolved: d.f32, twigs: d.u32, world: d.f32 });

/**
 * What a corner of a face hands its pixels. Every value a corner carries costs the draw bandwidth
 * between its stages, so its pixels work out the rest: the world point from `near` and the eye,
 * and how far under a ring's side's top from `across` and the face's size.
 */
const Corner = d.struct({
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
const Seen = d.struct({ color: d.vec4f });
const Box = d.struct({ low: d.vec3f, extent: d.vec3f, cell: d.f32 });
/**
 * The groups of the rings' faces in view: those clear of the fades, and those in them, each
 * again `RICHER` on for the faces near stretches or a lake, and `LEAVES` on for the leaves away
 * from them.
 */
const [CLEAR, FADES, RICHER, LEAVES] = [0, 1, 2, 4];
/**
 * Whether a drawing of faces reads the columns' stretches and the lakes around its corners. A
 * vertex shader that holds those lookups runs slower everywhere, even where they find nothing, so
 * the faces away from stretches and lakes draw from the same definition with this false, which
 * compiles the lookups to what they find there.
 */
const RICH = tgpu.slot(true);
/**
 * Whether a drawing of the rings' faces away from stretches and lakes draws only leaves, or none,
 * as `LEAVES` groups them, so neither pipeline carries the other's shading.
 */
const SPLIT = tgpu.slot(false);
const LEAFY = tgpu.slot(false);
/** Fills a drawing of faces that never stands near stretches or lakes. */
const plainly = () => (cfg: Configurable) => cfg.with(RICH, false);
/** Cells a side of the tiles the rings' faces are classed by, and how many tiles a side a level's map holds. */
const TILE = 4;
const TILES = SPAN / TILE;
/** How many tiles each way a tile's stretches and lakes reach the faces they class. */
const SPREAD = 2;
/**
 * Layers of patterns: one for each kind up to bark, the grass side in place of air, then the
 * trunk's ends. Ash and clay borrow stone's and sand's.
 */
const SIDES = Kind.bark + 1;
/**
 * Then the ground's crisp layers, sixteen texels a side as the voxel games' are: a wood's
 * litter, moss, coarse dirt, gravel and turf, each turning to its kind's second colour where its
 * blue says, by these over the face's own: ochre leaves, yellow tufts, grey stones, the earth
 * between stones and dry blades.
 */
const CRISP = SIDES + 1;
export const PATTERNS = bracken ? brackenTiles.length + 1 : painted ? layerCount + (drawnArt ? drawnCount + 1 : reliefArt ? layerCount : strata ? 1 : 0) : CRISP + 5;
const ART_FACES = tgpu.const(d.arrayOf(d.vec2i, faceLayers.length), faceLayers.map(([top, side]) => d.vec2i(top, side)));
const BRACKEN_FACES = tgpu.const(d.arrayOf(d.vec3i, brackenFaces.length), brackenFaces.map(([top, side, base]) => d.vec3i(top, side, base)));
const DRAWN_SLOTS = tgpu.const(d.arrayOf(d.i32, layerCount), drawnSlots);
const ART_GRASS = artLayer('grass');
const SOIL_POCKET = artLayer('soil-pocket');
const STONE_SHELF = artLayer('stone-shelf');
const CUT_END = d.vec3f(...endGrain);
const FACE_VARIATION = painted ? 0.22 : 0.3;
const CRISP_TINTS = tgpu.const(d.arrayOf(d.vec3f, 5), [
  d.vec3f(1.2, 1.12, 0.55),
  d.vec3f(1.45, 1.4, 0.85),
  d.vec3f(1.35, 1.6, 1.9),
  d.vec3f(0.9, 0.85, 0.75),
  d.vec3f(1.4, 1.2, 0.85),
]);
const PLAIN = Array.from({ length: PATTERNS }, () => ({ width: 1, height: 1, pixels: new Uint8Array([128, 0, 0, 255]) }));

/**
 * Creates the terrain's faces: kernels that list every exposed rectangle of the volume and of
 * each level's ring, with the occlusion of its corners, and the drawing that pulls its vertices
 * from the list.
 */
export function create(
  root: TgpuRoot,
  terrain: Terrain,
  shown: TgpuUniform<typeof Shown>,
  /**
   * The eye the rings are drawn for, which keeps only the faces it may see and places the land
   * in every pass, the sun's shadow too, as it sees it.
   */
  eye: cameras.CameraBase,
  /** The depth target the fading land's nearest depth is laid into, as it stands now. */
  nearest: Parameters<typeof Nearest.bind>[0]['nearest'],
  /** The stands round the eye, which the crowns take their colours from. */
  stands: Stands,
  /** The faces' patterns, `PATTERNS` layers of `public/blocks.png`. Default plain. */
  blocks: readonly images.Picture[] = PLAIN,
) {
  // The leaf tile rides as one more layer, after the patterns
  const LEAF_LAYER = bracken ? brackenTiles.length : painted ? artLayer('leaf') : blocks.length;
  const texture = images.array(root, painted ? blocks : [...blocks, blocks === PLAIN ? PLAIN[0]! : leafTile()], { color: 'linear', mips: blocks !== PLAIN });
  const patterns = texture.createView(d.texture2dArray(d.f32));
  const smooth = images.sampler(root, { anisotropy: 8 });
  const pixelated = images.sampler(root, { filter: 'nearest' });
  const laid = Nearest.bind({ nearest }, { unshared: 'The fades read the nearest depth: give their passes `shared: { nearest: faces.nearest }`.' });
  const list = root.createBuffer(d.arrayOf(Face, LISTED)).$usage('storage');
  const draws = root.createBuffer(d.arrayOf(Draw, REGIONS)).$usage('storage', 'indirect');
  // A word a tile of each level's map: whether it holds stretches or a lake's cell, then whether one within `SPREAD` tiles does
  const marks = root.createBuffer(d.arrayOf(d.u32, LEVELS * TILES * TILES)).$usage('storage');
  const spread = root.createBuffer(d.arrayOf(d.u32, LEVELS * TILES * TILES)).$usage('storage');
  const stale = root.createUniform(d.u32);
  /**
   * Of each level, the cells whose faces list again where the lays laid them, from x and y to z
   * and w, and a bit for each ring that scrolled, whose tiles also list again where it kept none.
   */
  const touches = root.createUniform(d.struct({ rects: d.arrayOf(d.vec4i, LEVELS), scrolled: d.u32 }));
  const touchedRects = Array.from({ length: LEVELS }, () => d.vec4i());
  const invalidates = { land: true };
  /** The regions drawn, a bit each: a ring the eye stands too high over to see is left out. */
  const drawn = root.createUniform(d.u32, (1 << REGIONS) - 1);
  let drawnNow = (1 << REGIONS) - 1;
  const counted = readback.create(root, draws, {
    bytes: true,
    // The bytes are mapped only for this call
    decode: (bytes) => new Uint32Array(bytes.slice(0)),
  });
  const faces = list.as('mutable');
  const marked = marks.as('mutable');
  const near = spread.as('mutable');
  const nearRead = spread.as('readonly');
  const counts = draws.as('mutable');
  const listed = list.as('readonly');
  const map = terrain.maps.as('readonly');
  const looked = terrain.looks.as('readonly');
  const { where, voxelAt, uneditedAt, shelterAt, fieldIn, recipes } = terrain;
  /** The trunk of the world tree whose boxes are being listed, whose leaves turn out from it, or `NO_TRUNK`. */
  const listedTrunk = tgpu.privateVar(d.vec2i, d.vec2i(NO_TRUNK));
  /**
   * The rings list each tile of 8×8 cells into whole pages of faces, with its bounds, so the faces
   * in view are found tile by tile and a scrolled ring keeps the tiles it kept: a tile's faces
   * gather in workgroup memory, and one reservation takes its pages. A tile with more faces than
   * its stage holds lists them again straight into its pages, each lane after the lanes before it.
   */
  const staged = tgpu.workgroupVar(d.arrayOf(Face, STAGE));
  const stagedCount = tgpu.workgroupVar(d.atomic(d.u32));
  const stagedTotal = tgpu.workgroupVar(d.u32);
  const stagedLow = tgpu.workgroupVar(d.arrayOf(d.atomic(d.i32), 3));
  const stagedHigh = tgpu.workgroupVar(d.arrayOf(d.atomic(d.i32), 3));
  const stagedSides = tgpu.workgroupVar(d.atomic(d.u32));
  /** This lane's staged faces' bounds and sides, joined into the tile's once it has listed them. */
  const laneLow = tgpu.privateVar(d.vec3i, d.vec3i(0x7fffffff));
  const laneHigh = tgpu.privateVar(d.vec3i, d.vec3i(-0x7fffffff));
  const laneSides = tgpu.privateVar(d.u32);
  const tilePages = tgpu.workgroupVar(d.arrayOf(d.u32, TILE_PAGES));
  const spanFits = tgpu.workgroupVar(d.u32);
  const lanesBefore = tgpu.workgroupVar(d.arrayOf(d.u32, 64));
  /** Whether this lane lists straight into its tile's pages, after the tile overflowed its stage, and its next place there. */
  const placing = tgpu.privateVar(d.u32);
  const placedAt = tgpu.privateVar(d.u32);
  /** How many faces this lane listed into the stage. */
  const mine = tgpu.privateVar(d.u32);
  /**
   * The world trees a ring's tile lists, whose boxes its lanes share, as their trunk cells named
   * them, and this lane's place among them: past `GROWN` a lane lists its tree alone.
   */
  const grownJobs = tgpu.workgroupVar(d.arrayOf(Grown, GROWN));
  const grownCount = tgpu.workgroupVar(d.atomic(d.u32));
  const ownJob = tgpu.privateVar(d.u32, NO_JOB);
  /**
   * Each world tree's faces and this lane's share of others', so a tile that drops faces places
   * them as each tree's own lane listed it alone, and drops the same ones.
   */
  const grownTotals = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), GROWN));
  const sharedFaces = tgpu.privateVar(d.u32);
  const serialTile = tgpu.workgroupVar(d.u32);
  const ownWord = tgpu.privateVar(d.u32);
  const clusters = root.createBuffer(d.arrayOf(Cluster, 2 * LEVELS * RING_TILES)).$usage('storage');
  const clustersOut = clusters.as('mutable');
  const clustersRead = clusters.as('readonly');
  /**
   * The rings' pages: how many each region keeps free, then each region's free pages, as pages
   * from its first, then how many faces each page holds, 0 for a free one.
   */
  const Pages = d.struct({ free: d.arrayOf(d.atomic(d.i32), 16), stack: d.arrayOf(d.u32, RING_PAGES), fills: d.arrayOf(d.u32, RING_PAGES) });
  const pagesBuffer = root.createBuffer(Pages).$usage('storage');
  const pages = pagesBuffer.as('mutable');
  /** Lists a ring's face into its tile's stage, or straight into its pages. */
  const stage = (region: number, corner: d.v3i, direction: number, size: d.v2i, made: d.Infer<typeof Face>) => {
    'use gpu';
    if (placing.$ !== 0) {
      const at = placedAt.$;
      placedAt.$ += 1;
      if (at < spanFits.$) faces.$[STARTS_AT.$[region] + tilePages.$[at >>> 6] * PAGE + (at & (PAGE - 1))] = Face(made);
      return;
    }
    mine.$ += 1;
    const along = sidesOf(direction & 7);
    const high = corner + AXES.$[along.x] * size.x + AXES.$[along.y] * size.y;
    laneLow.$ = std.min(laneLow.$, corner);
    laneHigh.$ = std.max(laneHigh.$, high);
    laneSides.$ |= d.u32(1) << (direction & 7);
    const local = std.atomicAdd(stagedCount.$, 1);
    if (local < STAGE) staged.$[local] = Face(made);
  };
  const emit = tgpu.fn([d.u32, d.vec3i, d.u32, d.vec2i, d.u32, d.u32])((region, corner, direction, size, kind, shade) => {
    'use gpu';
    let slot = d.u32(0);
    if (!STAGED.$) {
      slot = std.intdiv(std.atomicAdd(counts.$[region].vertexCount, 6), 6);
      if (slot >= CAPACITIES_AT.$[region]) {
        std.atomicSub(counts.$[region].vertexCount, 6);
        std.atomicAdd(counts.$[region].lost, 1);
        return;
      }
    }
    const sizes = d.vec2u(size - 1);
    let grove = d.u32(0);
    if (leafy(kind)) {
      const along = sidesOf(direction & 7);
      const middle = d.vec2f(corner.xz) + d.vec3f(AXES.$[along.x]).xz * (d.f32(size.x) * 0.5) + d.vec3f(AXES.$[along.y]).xz * (d.f32(size.y) * 0.5) - d.vec3f(towards(direction & 7)).xz * 0.5;
      // A listed world tree's leaves name its trunk among the four groves round the face
      const listed = listedTrunk.$;
      if (listed.x !== NO_TRUNK) {
        const off = std.clamp(std.bitShiftRight(listed, d.vec2u(3)) - d.vec2i(std.floor(middle / GROVE - 0.5)), d.vec2i(), d.vec2i(1));
        grove = d.u32(off.x + off.y * 2) + std.select(d.u32(0), d.u32(OAKEN), kind === Kind.leaf || kind === Kind.rust);
      }
      // Otherwise the nearest trunk of the four groves round the face, and the nearest world
      // oak's: most often the same, so the others are read only where it is none
      let near = d.f32(1e9);
      for (let n = d.u32(0); n < std.select(d.u32(4), d.u32(0), listed.x !== NO_TRUNK); n++) {
        const far = std.distance(foliage.trunkAround(middle, n), middle);
        if (far < near) {
          near = far;
          grove = n;
        }
      }
      let oaken = d.u32(0);
      if (listed.x === NO_TRUNK && (kind === Kind.leaf || kind === Kind.rust)) {
        let oak = d.f32(1e9);
        for (let k = d.u32(0); k < 4; k++) {
          const n = (grove + k) % 4;
          const trunk = foliage.trunkAround(middle, n);
          const far = std.distance(trunk, middle);
          if (far >= oak) continue;
          const held = std.clamp(d.vec2i(std.floor(trunk)) - where.$.levels[0].xy, d.vec2i(), d.vec2i(SPAN - 1));
          if (recipes.replaces(map.$[d.u32(held.y) * SPAN + d.u32(held.x)])) {
            oak = far;
            oaken = OAKEN + n;
            if (k === 0) break;
          }
        }
      }
      let out = d.vec2f();
      if (listed.x === NO_TRUNK) out = middle - recipes.centreNear(d.vec3f(middle.x, d.f32(corner.y) + 0.5, middle.y), d.vec2f(middle));
      // A bench tree's leaves turn out from its cluster's middle; a world oak's from its trunk
      if (std.dot(out, out) > 0) grove = TURNED + (d.u32(std.round((std.atan2(out.y, out.x) / (2 * Math.PI)) * 16 + 16)) % 16);
      else if (oaken !== 0) grove = oaken;
    }
    const made = Face({
      x: corner.x,
      z: corner.z,
      shape: sizes.x | (sizes.y << 12) | (std.select(direction, direction & 7, leafy(kind)) << DIRECTION_SHIFT) | (grove << GROVE_SHIFT),
      shade: shade | (kind << KIND_AT) | (region << REGION_AT) | (d.u32(corner.y) << HEIGHT_AT),
    });
    if (STAGED.$) {
      stage(region, corner, direction, size, made);
      return;
    }
    faces.$[STARTS_AT.$[region] + slot] = Face(made);
  });

  /** Lists the faces of a box that `sides` names, a bit per direction. */
  const box = tgpu.fn([d.u32, d.vec3i, d.vec3i, d.u32, d.u32, d.u32])((region, low, size, sides, kind, shade) => {
    'use gpu';
    for (let direction = d.u32(0); direction < 6; direction++) {
      if (((sides >>> direction) & 1) === 0) continue;
      const axis = axisOf(direction);
      const along = sidesOf(direction);
      const lift = std.select(size[axis], d.i32(0), (direction & 1) === 1);
      const across = d.vec2i(size[along.x], size[along.y]);
      emit(region, low + AXES.$[axis] * lift, direction, across, kind, shade);
    }
  });

  const mapIndex = tgpu.fn([d.u32, d.vec2i], d.u32)((level, cell) => {
    'use gpu';
    const held = std.clamp(cell, d.vec2i(), d.vec2i(SPAN - 1));
    return (level * SPAN + d.u32(held.y)) * SPAN + d.u32(held.x);
  });
  const columnAt = tgpu.fn([d.u32, d.vec2i], d.u32)((level, cell) => {
    'use gpu';
    return map.$[mapIndex(level, cell)];
  });
  /** The water word of a far level's map cell. */
  const waterAt = (level: number, cell: d.v2i) => {
    'use gpu';
    return map.$[WATERS + mapIndex(d.u32(level), cell)];
  };

  /** The block of runs a cell of `level`'s map holds, or 0 where its column is its top alone. */
  const handleAt = (level: number, cell: d.v2i) => {
    'use gpu';
    return map.$[HANDLES + mapIndex(d.u32(level), cell)];
  };
  /** The block a ring's face shapes by, 0 where `RICH` is off, as the faces away from stretches need none. */
  const blockAt = (level: number, cell: d.v2i) => {
    'use gpu';
    if (!RICH.$) return d.u32(0);
    return handleAt(level, cell);
  };
  /** How many runs a cell's column holds, from its block or, where it has none, its top. */
  const countIn = (block: number, top: number) => {
    'use gpu';
    if (block === 0) return std.select(d.u32(0), d.u32(1), top > 0);
    // A column holds a run a storey at most; a broken block's count would loop on
    return std.min(map.$[block] & 0xffff, STOREYS);
  };
  /** Run `i` of a cell's column, from its block or its top and kind alone. */
  const runIn = (block: number, column: number, i: number) => {
    'use gpu';
    if (block === 0) {
      const kind = kindOf(column);
      return runOf(0, heightOf(column), kind, kind);
    }
    return map.$[block + 1 + i];
  };
  /** The cell of `level`'s map under `xz`. */
  const cellUnder = (level: number, xz: d.v2f) => {
    'use gpu';
    return std.bitShiftRight(d.vec2i(std.floor(xz)) - where.$.levels[level].xy, d.vec2u(d.u32(level)));
  };
  /**
   * The rock a cell's column holds against air at height `eye`, as the volume's air reads it: the
   * highest top of its stretches that start under the eye, the bottom of the lowest one over it,
   * 1e4 for none, and its top.
   */
  const coverIn = (level: number, cell: d.v2i, eye: number) => {
    'use gpu';
    // Read whatever `RICH` is: the volume's roofed faces see the sky through it
    const block = handleAt(level, cell);
    const column = columnAt(level, cell);
    const top = d.f32(heightOf(column));
    if (block === 0) return d.vec3f(top, 1e4, top);
    let wall = d.f32(0);
    let lid = d.f32(1e4);
    const count = map.$[block] & 0xffff;
    for (let i = d.u32(1); i <= count; i++) {
      const run = map.$[block + i];
      const bottom = d.f32(bottomOf(run));
      if (bottom < eye) wall = std.max(wall, d.f32(topOf(run)));
      else lid = std.min(lid, bottom);
    }
    return d.vec3f(wall, lid, top);
  };
  /**
   * The sky a point's air sees under rock hanging over it, by `level`'s columns, as the volume's
   * shelter field sees it near the eye: what hangs over it hides the sky down to where it ends
   * each way, or the last look it reaches.
   */
  const skyUnder = (level: number, point: d.v3f) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const cell = cellUnder(level, point.xz);
    const eye = point.y;
    const own = coverIn(level, cell, eye);
    let open = d.f32(0);
    for (let way = 0; way < 8; way++) {
      const angle = (d.f32(way) * Math.PI) / 4;
      const toward = d.vec2f(std.cos(angle), std.sin(angle));
      let rock = d.f32(0);
      let covered = own.y < 1e4;
      let reach = std.max(spacing * 0.5, 1);
      for (let step = 0; step < 4; step++) {
        const far = LOOKS.$[step];
        const cover = coverIn(level, cell + d.vec2i(std.round((toward * far) / spacing)), eye);
        rock = std.max(rock, hiddenBy(cover, eye, far));
        if (covered && cover.y < 1e4) reach = std.max(reach, far);
        else covered = false;
      }
      if (own.y < 1e4) rock = std.max(rock, overhead(reach, own.y - eye));
      open += 1 - rock;
    }
    return open / 8;
  };
  /** Of a cell's column, the top nearest `y`. */
  const topNear = (level: number, cell: d.v2i, y: number) => {
    'use gpu';
    const column = columnAt(d.u32(level), cell);
    const block = blockAt(level, cell);
    let near = d.f32(heightOf(column));
    if (block === 0) return near;
    const count = countIn(block, 0);
    for (let i = d.u32(0); i + 1 < count; i++) {
      const top = d.f32(topOf(map.$[block + 1 + i]));
      if (std.abs(top - y) < std.abs(near - y)) near = top;
    }
    return near;
  };
  /** Of a cell's column, the top of the stretch that holds `y`, or `y` where it is air. */
  const topOver = (level: number, cell: d.v2i, y: number) => {
    'use gpu';
    const column = columnAt(d.u32(level), cell);
    const block = blockAt(level, cell);
    if (block === 0) return std.select(y, heightOf(column), y < heightOf(column));
    const count = countIn(block, 0);
    for (let i = d.u32(0); i < count; i++) {
      const run = map.$[block + 1 + i];
      if (y >= bottomOf(run) && y < topOf(run)) return topOf(run);
    }
    return y;
  };
  /** Whether a cell of `level`'s map is solid at `y`. */
  const solidIn = (level: number, cell: d.v2i, y: number) => {
    'use gpu';
    return topOver(level, cell, y) > y;
  };

  /** A wall's shade from `foot` to `top` facing the cell `front`, as the cells of `level` in front to either side, `before` and `after`, and `front` under its foot and over its top shade its corners. */
  const sweptShade = (level: number, before: d.v2i, front: d.v2i, after: d.v2i, foot: number, top: number, upright: boolean) => {
    'use gpu';
    const under = solidIn(level, front, foot - 1);
    const over = solidIn(level, front, top);
    return sideShade(
      cornerShade(solidIn(level, before, foot), under, solidIn(level, before, foot - 1)),
      cornerShade(solidIn(level, after, foot), under, solidIn(level, after, foot - 1)),
      cornerShade(solidIn(level, before, top - 1), over, solidIn(level, before, top)),
      cornerShade(solidIn(level, after, top - 1), over, solidIn(level, after, top)),
      upright,
    );
  };

  /**
   * The corner shade, from 0 to 1, that the coarser level's block over `middle` gives the point
   * `at` of its face facing `direction`, as `listRings` shades that block's faces.
   */
  const coarserShadeAt = (level: number, direction: number, middle: d.v2f, at: d.v3f) => {
    'use gpu';
    const coarser = d.u32(level + 1);
    const spacing = d.f32(d.i32(1) << coarser);
    const origin = where.$.levels[coarser].xy;
    const cell = std.bitShiftRight(d.vec2i(std.floor(middle)) - origin, d.vec2u(coarser));
    const local = std.saturate((at.xz - d.vec2f(origin + cell * d.i32(spacing))) / spacing);
    const top = heightOf(columnAt(coarser, cell));
    if (direction === 2) {
      const lowX = heightOf(columnAt(coarser, cell + d.vec2i(-1, 0))) > top;
      const highX = heightOf(columnAt(coarser, cell + d.vec2i(1, 0))) > top;
      const lowZ = heightOf(columnAt(coarser, cell + d.vec2i(0, -1))) > top;
      const highZ = heightOf(columnAt(coarser, cell + d.vec2i(0, 1))) > top;
      const near = std.mix(d.f32(cornerShade(lowZ, lowX, heightOf(columnAt(coarser, cell + d.vec2i(-1, -1))) > top)), d.f32(cornerShade(lowZ, highX, heightOf(columnAt(coarser, cell + d.vec2i(1, -1))) > top)), local.x);
      const far = std.mix(d.f32(cornerShade(highZ, lowX, heightOf(columnAt(coarser, cell + d.vec2i(-1, 1))) > top)), d.f32(cornerShade(highZ, highX, heightOf(columnAt(coarser, cell + d.vec2i(1, 1))) > top)), local.x);
      return std.mix(near, far, local.y) / 3;
    }
    const out = towards(direction).xz;
    const turn = std.abs(out.yx);
    const foot = heightOf(columnAt(coarser, cell + out));
    if (foot >= top) return d.f32(1);
    const before = heightOf(columnAt(coarser, cell + out - turn));
    const after = heightOf(columnAt(coarser, cell + out + turn));
    const along = std.dot(local, d.vec2f(turn));
    const up = std.saturate((at.y - d.f32(foot)) / std.min(d.f32(top - foot), spacing));
    const low = std.mix(d.f32(cornerShade(before > foot, true, before > foot - 1)), d.f32(cornerShade(after > foot, true, after > foot - 1)), along);
    const high = std.mix(d.f32(cornerShade(before >= top, false, before > top)), d.f32(cornerShade(after >= top, false, after > top)), along);
    return std.mix(low, high, up) / 3;
  };

  /**
   * Whether a cell of the volume is filled, from its corner and floor, or one just beside, over or
   * under it, as level 0's columns say.
   */
  const solidAt = tgpu.fn([d.vec3i], d.bool)((p) => {
    'use gpu';
    const y = p.y + where.$.floor;
    if (y < 0) return true;
    if (std.any(std.lt(p, d.vec3i())) || std.any(std.ge(p, d.vec3i(VOLUME, STOREYS, VOLUME)))) return solidIn(0, p.xz + MARGIN, y);
    return voxelAt(p) !== 0;
  });

  const listVolume = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8, 4],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME || id.z >= STOREYS) return;
      const p = d.vec3i(d.i32(id.x), d.i32(id.z), d.i32(id.y));
      const kind = voxelAt(p);
      if (kind === 0) return;
      const volume = where.$.levels[0].xy + MARGIN;
      const corner = d.vec3i(volume.x, where.$.floor, volume.y);
      const column = columnAt(0, p.xz + MARGIN);
      const dry = dryBits(column);
      // A leaf's faces carry its place in the crown: how far its crown's leaves reach under and
      // over it, past the gaps and limbs between them, which would otherwise shade the leaves just
      // over them as the crown's underside
      let crowned = d.u32(OPEN);
      if (leafy(kind)) {
        let under = d.i32(0);
        let over = d.i32(0);
        for (let n = 1; n <= 7; n++) {
          if (p.y - n >= 0 && leafy(voxelAt(p - d.vec3i(0, n, 0)))) under = n;
          if (p.y + n < STOREYS && leafy(voxelAt(p + d.vec3i(0, n, 0)))) over = n;
        }
        crowned = crownBits(under, over);
      }
      for (let direction = d.u32(0); direction < 6; direction++) {
        const axis = axisOf(direction);
        const step = towards(direction);
        const front = p + step;
        const along = sidesOf(direction);
        const u = AXES.$[along.x];
        const v = AXES.$[along.y];
        // A face shows through leaves as deep as `INNER` of them in front of it, out to the air;
        // the ground's and blocks' faces also where one of those leaves meets the air beside it, as
        // a leaf set into the ground does, whose holes show the walls round it
        let depth = d.u32(0);
        let hidden = false;
        let through = d.vec3i(front);
        for (let n = 0; n <= INNER; n++) {
          if (!solidAt(through)) break;
          const inside = std.all(std.ge(through, d.vec3i())) && std.all(std.lt(through, d.vec3i(VOLUME, STOREYS, VOLUME)));
          if (n === INNER || !inside || !leafy(voxelAt(through))) {
            hidden = true;
            break;
          }
          depth += 1;
          if (!woody(kind) && !(solidAt(through + u) && solidAt(through - u) && solidAt(through + v) && solidAt(through - v))) break;
          through += step;
        }
        if (hidden) continue;
        const lowU = solidAt(front - u);
        const highU = solidAt(front + u);
        const lowV = solidAt(front - v);
        const highV = solidAt(front + v);
        const occlusion =
          cornerShade(lowU, lowV, solidAt(front - u - v)) |
          (cornerShade(highU, lowV, solidAt(front + u - v)) << 2) |
          (cornerShade(lowU, highV, solidAt(front - u + v)) << 4) |
          (cornerShade(highU, highV, solidAt(front + u + v)) << 6);
        const least = corner + p + AXES.$[axis] * d.i32(1 - (direction & 1));
        // A face whose air has a stretch of level 0's over it reads the sky under it out of the field
        const air = d.f32(corner.y + front.y) + 0.5;
        let roofed = d.u32(0);
        const block = blockAt(0, front.xz + MARGIN);
        if (block !== 0 && !leafy(kind)) {
          const count = map.$[block] & 0xffff;
          for (let i = d.u32(1); i <= count; i++) {
            if (d.f32(bottomOf(map.$[block + i])) > air) roofed = ROOF;
          }
        }
        // A column's top shades as the land's look only where it is of the kind the land made
        // there: a block placed on the lawn, a dug top or the bedrock keeps its own
        const ground = direction === 2 && corner.y + p.y + 1 === heightOf(column) && kind === kindOf(column) && kind === kindOf(uneditedAt(corner.xz + p.xz));
        // Leaves shade as the rings' crowns do, so a tree looks the same in either
        const behind = std.select(d.u32(0), d.u32(BEHIND), depth > 0 && !leafy(kind));
        const leaves = crowned | (depth << DEPTH_AT);
        emit(0, least, direction | roofed | behind, d.vec2i(1), kind, std.select(occlusion, leaves, leafy(kind)) | dry | std.select(d.u32(0), d.u32(GROUND), ground));
      }
    }),
  });

  /**
   * Lists a recipe tree's boxes as the volume grows it, from its foot `foot` in a ring's cell
   * `spacing` wide over ground `top` high: the whole wood and the clusters' bodies of its template
   * `template`, turned by `turn`, its leaves of the kind `leaf`; the wood alone where it stands `bare`.
   * World trees use baked wood and fewer crown boxes at each step. Bench trees use their own
   * wood runs, leaving thin wood to the twig drawing at spacing 1.
   */
  const grownBoxes = (region: number, template: number, foot: d.v3i, turn: number, leaf: number, spacing: number, top: number, bare: boolean, bench: boolean) => {
    'use gpu';
    const grown = recipes.table.$.templates[template];
    // A world tree's wood as its template baked it for the ring, but a bare one's, which no
    // leaves hide: its runs the rings draw, which come first
    const ringed = !bench && !bare;
    const baked = grown.rings[region - 1];
    const from = std.select(grown.runs.x, baked.x, ringed);
    const runs = std.select(std.min(grown.boxed, grown.runs.y), baked.y, ringed);
    let last = d.vec3i(1 << 30);
    let lastSize = d.vec3i();
    for (let n = d.u32(0); n < runs; n++) {
      const run = recipes.table.$.runs[from + n];
      let low = d.vec3f(run.low);
      let high = d.vec3f(run.high);
      const thin = run.radius < recipesOf.FULL;
      if (thin) {
        // Thin wood that carries, past the twigs' reach, a cell across where it is thinner than one
        if (bench && spacing === 1) continue;
        const narrow = std.lt(high - low, d.vec3f(1));
        const middle = std.floor((low + high) * 0.5);
        low = std.select(low, middle, narrow);
        high = std.select(high, middle + 1, narrow);
      }
      const turned = recipes.turnedBounds(low, high, turn);
      const cells = recipes.cellsOf(turned.low, turned.high);
      let first = foot + cells.low;
      let size = d.vec3i(cells.size);
      // A rod's boxes overlap, so most fall in the cell its last one took
      if (thin && std.all(std.eq(first, last)) && std.all(std.eq(size, lastSize))) continue;
      if (thin) {
        last = d.vec3i(first);
        lastSize = d.vec3i(size);
      }
      // Wood standing on the foot reaches down to the cell's top
      if (cells.low.y === 0 && top < foot.y) {
        size = size + d.vec3i(0, foot.y - top, 0);
        first = d.vec3i(first.x, top, first.z);
      }
      // Under its crown, darker than a grove's trunk in the open
      box(region, first, size, 0x3f, run.kind, 0x55);
    }
    if (bare) return;
    const far = !bench && spacing > 2 && grown.far.y > 0;
    let first = grown.clusters.x;
    let count = grown.clusters.y;
    if (far) {
      first = std.select(grown.far.x, grown.far.x + (grown.far.y & 0xff), spacing >= GROVE);
      count = std.select(grown.far.y & 0xff, grown.far.y >>> 8, spacing >= GROVE);
    }
    for (let n = d.u32(0); n < count; n++) {
      const cluster = recipes.table.$.clusters[first + n];
      for (let c = d.u32(0); c < recipesOf.LAYERS; c++) {
        // A world tree's blob in the finest ring keeps its wide base and its tall core
        if ((cluster.box === 1 || spacing > 1 || (!bench && c === 1)) && c > 0) continue;
        let bounds = recipes.layerOf(cluster, c);
        if (spacing > 1) bounds = recipesOf.Bounds({ low: cluster.centre - cluster.half * MASS_REACH, high: cluster.centre + cluster.half * MASS_REACH });
        if (cluster.box === 1) bounds = recipesOf.Bounds({ low: cluster.centre - cluster.half, high: cluster.centre + cluster.half });
        const turned = recipes.turnedBounds(bounds.low, bounds.high, turn);
        const cells = recipes.cellsOf(turned.low, turned.high);
        const size = cells.size;
        if (std.any(std.le(size, d.vec3i()))) continue;
        const placed = crownBits(cells.low.y - grown.crown.x, grown.crown.y - cells.low.y - size.y);
        box(region, foot + cells.low, size, 0x3f, std.select(cluster.kind, leaf, cluster.kind === Kind.leaf), placed);
      }
    }
  };
  /** A ring's world tree as `grownBoxes` lists it, for the tile's lanes to share. */
  const grownJob = (region: number, template: number, foot: d.v3i, turn: number, leaf: number, spacing: number, top: number, bare: boolean, trunk: d.v2i) => {
    'use gpu';
    const grown = recipes.table.$.templates[template];
    const baked = grown.rings[region - 1];
    let first = grown.clusters.x;
    let count = grown.clusters.y;
    if (spacing > 2 && grown.far.y > 0) {
      first = std.select(grown.far.x, grown.far.x + (grown.far.y & 0xff), spacing >= GROVE);
      count = std.select(grown.far.y & 0xff, grown.far.y >>> 8, spacing >= GROVE);
    }
    return Grown({
      trunk,
      foot,
      top,
      turn,
      leaf,
      start: std.select(baked.x, grown.runs.x, bare),
      runs: std.select(baked.y, std.min(grown.boxed, grown.runs.y), bare),
      first,
      count: std.select(count, d.u32(0), bare),
      crown: grown.crown,
    });
  };
  const runCells = (job: d.Infer<typeof Grown>, n: number) => {
    'use gpu';
    const run = recipes.table.$.runs[job.start + n];
    let low = d.vec3f(run.low);
    let high = d.vec3f(run.high);
    const thin = run.radius < recipesOf.FULL;
    if (thin) {
      const narrow = std.lt(high - low, d.vec3f(1));
      const middle = std.floor((low + high) * 0.5);
      low = std.select(low, middle, narrow);
      high = std.select(high, middle + 1, narrow);
    }
    const turned = recipes.turnedBounds(low, high, job.turn);
    const cells = recipes.cellsOf(turned.low, turned.high);
    return RunCells({ low: cells.low, size: d.vec3i(cells.size), thin: std.select(d.u32(0), d.u32(1), thin) });
  };
  /**
   * Lists box `n` of a world tree for a tile's lane: its runs, then its clusters, as `grownBoxes`
   * lists them one after another. A thin run falling in the cells of the thin run before it is
   * left out, as there.
   */
  const grownItem = (region: number, job: d.Infer<typeof Grown>, n: number, spacing: number) => {
    'use gpu';
    if (n < job.runs) {
      const own = runCells(job, n);
      if (own.thin === 1) {
        let k = d.i32(n) - 1;
        while (k >= 0 && runCells(job, d.u32(k)).thin === 0) k--;
        if (k >= 0) {
          const before = runCells(job, d.u32(k));
          if (std.all(std.eq(before.low, own.low)) && std.all(std.eq(before.size, own.size))) return;
        }
      }
      let first = job.foot + own.low;
      let size = d.vec3i(own.size);
      if (own.low.y === 0 && job.top < job.foot.y) {
        size = size + d.vec3i(0, job.foot.y - job.top, 0);
        first = d.vec3i(first.x, job.top, first.z);
      }
      box(region, first, size, 0x3f, recipes.table.$.runs[job.start + n].kind, 0x55);
      return;
    }
    const cluster = recipes.table.$.clusters[job.first + n - job.runs];
    for (let c = d.u32(0); c < recipesOf.LAYERS; c++) {
      if ((cluster.box === 1 || spacing > 1 || c === 1) && c > 0) continue;
      let bounds = recipes.layerOf(cluster, c);
      if (spacing > 1) bounds = recipesOf.Bounds({ low: cluster.centre - cluster.half * MASS_REACH, high: cluster.centre + cluster.half * MASS_REACH });
      if (cluster.box === 1) bounds = recipesOf.Bounds({ low: cluster.centre - cluster.half, high: cluster.centre + cluster.half });
      const turned = recipes.turnedBounds(bounds.low, bounds.high, job.turn);
      const cells = recipes.cellsOf(turned.low, turned.high);
      const size = cells.size;
      if (std.any(std.le(size, d.vec3i()))) continue;
      const placed = crownBits(cells.low.y - job.crown.x, job.crown.y - cells.low.y - size.y);
      box(region, job.foot + cells.low, size, 0x3f, std.select(cluster.kind, job.leaf, cluster.kind === Kind.leaf), placed);
    }
  };
  /** The tile's world trees, their boxes shared out over its lanes. */
  const listGrown = (region: number, spacing: number, lane: number, lanes: number) => {
    'use gpu';
    const jobs = std.min(std.atomicLoad(grownCount.$), GROWN);
    for (let j = d.u32(0); j < jobs; j++) {
      const job = Grown(grownJobs.$[j]);
      listedTrunk.$ = d.vec2i(job.trunk);
      const before = mine.$;
      for (let n = lane; n < job.runs + job.count; n += d.u32(lanes)) grownItem(region, job, n, spacing);
      sharedFaces.$ += mine.$ - before;
      std.atomicAdd(grownTotals.$[j], mine.$ - before);
      listedTrunk.$ = d.vec2i(NO_TRUNK);
    }
  };
  /**
   * Lists the trees of a ring's cell at `at`, `spacing` wide, over the land `column` holds, `top`
   * high and of `kind`: a world recipe tree, the land's own tree in a few boxes, and the bench's
   * trees whose foot stands in it.
   */
  const ringTrees = (region: number, spacing: number, column: number, at: d.v2i, top: number, kind: number) => {
    'use gpu';
    const low = d.vec3i(at.x, top, at.y);
    const tree = treeOf(column);
    if (recipes.replaces(column)) {
      // A world recipe tree, as the volume grows it, on its foot at the grove's trunk
      const trunk = trunkOf(at);
      // Its word once, as a palm's reads the ground round it, kept for the tile's second pass
      if (placing.$ === 0) ownWord.$ = recipes.wordOf(trunk, column);
      const word = ownWord.$;
      const foot = low.y + tree.rise;
      // Its thin wood that carries a mass, a palm's trunk too, stands a cell across in every ring,
      // as far as its leaves
      const footAt = d.vec3i(trunk.x, foot, trunk.y);
      // The tile's lanes share the tree's boxes, as many trees as it has room for
      if (placing.$ === 0) {
        ownJob.$ = std.atomicAdd(grownCount.$, 1);
        if (ownJob.$ < GROWN) grownJobs.$[ownJob.$] = grownJob(region, word & 0xff, footAt, (word >>> 8) & 7, (word >>> 11) & 0x1f, spacing, top, kind === Kind.ash, d.vec2i(trunk));
      }
      if (ownJob.$ < GROWN && (placing.$ === 0 || serialTile.$ === 0)) return;
      listedTrunk.$ = d.vec2i(trunk);
      grownBoxes(region, word & 0xff, footAt, (word >>> 8) & 7, (word >>> 11) & 0x1f, spacing, top, kind === Kind.ash, false);
      listedTrunk.$ = d.vec2i(NO_TRUNK);
    } else if (tree.tall > 0) {
      const offset = std.select(tree.offset, tree.offset * 2 + 1, spacing === GROVE);
      const foot = low + d.vec3i(offset.x, tree.rise, offset.y);
      // The crowns of `land.treeAt` in a few boxes each, on a trunk that reaches down to the
      // cell's top where the cell lies under the tree's own column
      const tall = tree.tall;
      const leaf = tree.leaf;
      const sunk = std.max(tree.rise, 0);
      const trunk = d.vec3i(foot.x, top + std.min(tree.rise, 0), foot.z);
      // A tree on burnt ground stands bare, its trunk alone
      const bare = kind === Kind.ash;
      const bark = std.select(d.u32(Kind.wood), d.u32(Kind.bark), leaf === Kind.birch);
      if (bare) {
        const part = shapeBox(leaf, tall, turnOf(foot.xz), 0);
        box(region, trunk, part.size + d.vec3i(0, sunk, 0), 0x33, bark, 0xaa);
      } else if (spacing < GROVE) {
        // The tree's shape, box for box as the volume grows it
        const turn = turnOf(foot.xz);
        // The crown's height, for each box's place in it
        let crownLow = d.i32(64);
        let crownHigh = d.i32(-64);
        for (let n = d.u32(1); n < SHAPE_BOXES; n++) {
          const part = shapeBox(leaf, tall, turn, n);
          if (part.size.y <= 0) continue;
          crownLow = std.min(crownLow, part.low.y);
          crownHigh = std.max(crownHigh, part.low.y + part.size.y);
        }
        for (let n = d.u32(0); n < SHAPE_BOXES; n++) {
          const part = shapeBox(leaf, tall, turn, n);
          if (part.size.y <= 0) continue;
          if (n === 0) box(region, trunk, part.size + d.vec3i(0, sunk, 0), 0x33, bark, 0xaa);
          else if (n === 3) {
            // The cross's second box stands as its two arms past the first, which would otherwise
            // list its top and bottom twice over where they cross
            const placed = crownBits(part.low.y - crownLow, crownHigh - part.low.y - part.size.y);
            const across = shapeBox(leaf, tall, turn, 2);
            const near = across.low.z - part.low.z;
            const far = part.low.z + part.size.z - across.low.z - across.size.z;
            if (near > 0) box(region, foot + part.low, d.vec3i(part.size.x, part.size.y, near), 0x2f, leaf, placed);
            if (far > 0) box(region, foot + d.vec3i(part.low.x, part.low.y, across.low.z + across.size.z), d.vec3i(part.size.x, part.size.y, far), 0x1f, leaf, placed);
          } else {
            const placed = crownBits(part.low.y - crownLow, crownHigh - part.low.y - part.size.y);
            box(region, foot + part.low, part.size, 0x3f, leaf, placed);
          }
        }
      } else {
        // A grove's cell holds its tree in two boxes, its trunk under its crown or a fir's two tiers
        const turn = turnOf(foot.xz);
        for (let n = d.u32(0); n < 2; n++) {
          const part = groveBox(leaf, tall, turn, n);
          const trunked = n === 0 && leaf !== Kind.fir;
          const kind = std.select(leaf, bark, trunked);
          const low = std.select(foot + part.low, trunk, trunked);
          const size = part.size + d.vec3i(0, std.select(d.i32(0), sunk, trunked), 0);
          box(region, low, size, std.select(d.u32(0x37), d.u32(0x33), trunked), kind, std.select(crownBits(0, 0), d.u32(0xaa), trunked));
        }
      }
    }

    // The bench's trees whose foot stands in this cell
    const ids = recipes.idsAt(at);
    for (let k = 0; k < recipesOf.SLOTS; k++) {
      const id = ids[k];
      if (id < 0) break;
      const foot = recipes.table.$.trees[id].foot;
      if (std.any(std.lt(foot.xz, at)) || std.any(std.ge(foot.xz, at + spacing))) continue;
      grownBoxes(region, d.u32(id), foot, d.u32(0), d.u32(Kind.leaf), spacing, top, kind === Kind.ash, true);
    }
  };
  /** A level's map tile's place among its tiles' clusters, by its place in the world, so a scroll keeps the places of the tiles it keeps. */
  const slotOf = (level: number, tile: d.v2i) => {
    'use gpu';
    const origin = where.$.levels[level].xy;
    const world = d.vec2i(std.intdiv(origin.x, d.i32(8) << level), std.intdiv(origin.y, d.i32(8) << level)) + tile;
    return d.u32(wrapRing(world.y)) * RING_SIDE + d.u32(wrapRing(world.x));
  };
  /**
   * Whether a level's map tile keeps the faces it listed as the level scrolls: its columns, and
   * the columns round them its faces read, a roofed face's cover 12 cells off, kept their places
   * and none filled again.
   */
  const keepsTile = (level: number, tile: d.v2i) => {
    'use gpu';
    const spacing = d.i32(1) << level;
    const margin = std.max(d.i32(1), std.intdiv(12 + spacing - 1, spacing));
    const low = tile * 8 - margin;
    const high = tile * 8 + 8 + margin;
    const redone = where.$.redone[level];
    if (redone.x < redone.z && redone.y < redone.w && std.all(std.lt(low, redone.zw)) && std.all(std.gt(high, redone.xy))) return false;
    const touched = touches.$.rects[level];
    if (touched.x < touched.z && touched.y < touched.w && std.all(std.lt(low, touched.zw)) && std.all(std.gt(high, touched.xy))) return false;
    // A ring that did not scroll kept every tile the lays left alone
    if (((touches.$.scrolled >>> level) & 1) === 0) return true;
    const kept = where.$.kept[level];
    const alongX = (kept.x === 0 && kept.z === SPAN) || (low.x >= kept.x && high.x <= kept.z);
    const alongZ = (kept.y === 0 && kept.w === SPAN) || (low.y >= kept.y && high.y <= kept.w);
    return alongX && alongZ;
  };
  /**
   * Lists the rings' faces in the levels `stale` names, as two pipelines from one definition: the
   * land's with `trees` false, then the trees'. The land takes its room first, so a ring that runs
   * out of room drops trees, never ground.
   */
  const ringsOf = (trees: boolean) => {
    /** Lists the faces of one cell of a ring's map. */
    const ringCell = (id: d.v3u) => {
      'use gpu';
      const level = id.z;
      const cell = d.vec2i(id.xy);

      const region = level + 1;
      const spacing = d.i32(1) << level;
      const column = columnAt(level, cell);
      const top = heightOf(column);
      const kind = kindOf(column);
      const at = where.$.levels[level].xy + cell * spacing;
      if (trees) {
        ringTrees(region, spacing, column, at, top, kind);
        return;
      }
      const low = d.vec3i(at.x, top, at.y);
      const dry = dryBits(column);

      // The heights around the cell, by x then z, its own in the middle
      const around = d.arrayOf(d.i32, 9)();
      for (let n = 0; n < 9; n++) {
        around[n] = heightOf(columnAt(level, cell + d.vec2i(n % 3, std.intdiv(n, 3)) - 1));
      }
      const occlusion =
        cornerShade(around[1] > top, around[3] > top, around[0] > top) |
        (cornerShade(around[7] > top, around[3] > top, around[6] > top) << 2) |
        (cornerShade(around[1] > top, around[5] > top, around[2] > top) << 4) |
        (cornerShade(around[7] > top, around[5] > top, around[8] > top) << 6);
      // A column of stretches lists the tops and undersides of those under its highest top as
      // plain blocks; its highest top hangs where open air lies under it
      const block = blockAt(level, cell);
      const count = countIn(block, top);
      const hung = std.select(d.u32(0), d.u32(HUNG), block !== 0 && bottomOf(runIn(block, column, count - 1)) > 0);
      // A far cell of a lake's, or beside one, lies in quarters, so the lake's shore can cross it
      let quartered = false;
      if (level >= QUARTERED) {
        for (let n = 0; n < 9; n++) {
          const there = std.clamp(cell + d.vec2i(n % 3 - 1, std.intdiv(n, 3) - 1), d.vec2i(), d.vec2i(SPAN - 1));
          if ((map.$[WATERS + (level * SPAN + d.u32(there.y)) * SPAN + d.u32(there.x)] & 3) === Water.pool) quartered = true;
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
      // A roofed face keeps the sky its air sees in its corners' byte
      const middle = d.vec2f(at) + d.f32(spacing) * 0.5;
      for (let i = d.u32(0); i < count && block !== 0; i++) {
        const run = runIn(block, column, i);
        if (bottomOf(run) > 0) {
          const sky = skyUnder(level, d.vec3f(middle.x, d.f32(bottomOf(run)) - 0.5, middle.y));
          emit(region, d.vec3i(at.x, bottomOf(run), at.y), d.u32(3 | FLAT | ROOF), d.vec2i(spacing), underKindOf(run), d.u32(std.round(sky * 255)) | dry);
        }
        if (i + 1 < count) {
          const sky = skyUnder(level, d.vec3f(middle.x, d.f32(topOf(run)) + 0.5, middle.y));
          emit(region, d.vec3i(at.x, topOf(run), at.y), d.u32(2 | FLAT | ROOF), d.vec2i(spacing), topKindOf(run), d.u32(std.round(sky * 255)) | dry);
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
        // The columns in front to either side shade a wall's corners
        const turn = std.abs(out.yx);
        const before = around[out.x - turn.x + 1 + (out.y - turn.y + 1) * 3];
        const after = around[out.x + turn.x + 1 + (out.y + turn.y + 1) * 3];
        // Where a column here or next door has stretches, walls where a stretch here meets open air
        // next door, past the map's edge too: the highest stretch's up to its top over all the
        // land next door is the wall a top alone would have, hung where its stretch starts over
        // that land, and the rest are plain
        const near = std.select(blockAt(level, beside), d.u32(0), outer);
        const swept = block !== 0 || near !== 0;
        if (swept) {
          const there = columnAt(level, beside);
          const reach = std.select(countIn(near, heightOf(there)), d.u32(0), outer);
          const above = std.select(heightOf(there), d.i32(0), outer);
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
                if (i + 1 === count && to === ceiling && above <= ceiling) flags = std.select(d.u32(0), d.u32(HUNG), from > above);
                const size = std.select(d.vec2i(spacing, to - from), d.vec2i(to - from, spacing), upright);
                const shade = sweptShade(level, beside - turn, beside, beside + turn, from, to, upright);
                // A wall under its stretch's top shows what lies that deep, as one from the top would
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
        for (let i = d.u32(0); i < count && level < SLIDING - 1; i++) {
          const run = runIn(block, column, i);
          const ceiling = topOf(run);
          const over = topOver(level, beside, ceiling - 1);
          if (over < ceiling) continue;
          const highest = i + 1 === count;
          const here = std.select(d.f32(ceiling), topNear(level + 1, cellUnder(level + 1, d.vec2f(at)), d.f32(ceiling)), highest);
          const there = std.select(d.f32(over), topNear(level + 1, cellUnder(level + 1, d.vec2f(at + out * spacing)), d.f32(over)), over === heightOf(columnAt(level, beside)));
          const across = std.select(d.vec2i(spacing, 1), d.vec2i(1, spacing), upright);
          if (here > there) emit(region, d.vec3i(base.x, ceiling - 1, base.z), direction | std.select(d.u32(FLAT), d.u32(0), highest), across, std.select(topKindOf(run), kind, highest), d.u32(OPEN) | dry);
        }
        if (swept || foot >= top) continue;

        const size = std.select(d.vec2i(spacing, top - foot), d.vec2i(top - foot, spacing), upright);
        emit(region, d.vec3i(base.x, foot, base.z), direction, size, kind, wallShade(before, after, foot, top, upright) | dry);
      }
    };
    // Each ring's land, then its trees, so the nearer rings' crowns lay their depth before farther land draws
    const listed = trees ? RING_TILES : 0;
    // One lane a cell, whose lanes also share the tile's world trees' boxes
    const lanes = 64;
    return root.with(STAGED, true).createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [8, 8],
        in: { id: d.builtin.globalInvocationId, tile: d.builtin.workgroupId, lane: d.builtin.localInvocationIndex },
      })(({ id, tile, lane }) => {
        'use gpu';
        const level = tile.z;
        if (((stale.$ >>> (level + 1)) & 1) === 0) return;
        // A level that only scrolled lists again only the tiles whose columns it did not keep
        if (((stale.$ >>> (level + 17)) & 1) !== 0 && keepsTile(level, d.vec2i(tile.xy))) return;
        if (lane === 0) {
          for (let k = 0; k < 3; k++) {
            std.atomicStore(stagedLow.$[k], 0x7fffffff);
            std.atomicStore(stagedHigh.$[k], -0x7fffffff);
          }
          if (trees) {
            std.atomicStore(grownCount.$, 0);
            for (let j = 0; j < GROWN; j++) std.atomicStore(grownTotals.$[j], 0);
          }
        }
        std.workgroupBarrier();
        const region = level + 1;
        // The cells list into the stage, and list again, placed, if the stage overflowed: from one
        // call, as phone compilers inline each call
        let serial = d.u32(0);
        for (let pass = 0; pass < 2; pass++) {
          if (pass === 1) {
            lanesBefore.$[lane] = mine.$;
            if (serial !== 0) lanesBefore.$[lane] = mine.$ - sharedFaces.$ + std.select(d.u32(0), std.atomicLoad(grownTotals.$[std.min(ownJob.$, GROWN - 1)]), ownJob.$ < GROWN);
            std.workgroupBarrier();
            if (lane === 0) {
              let sum = d.u32(0);
              for (let i = 0; i < lanes; i++) {
                const n = lanesBefore.$[i];
                lanesBefore.$[i] = sum;
                sum += n;
              }
            }
            std.workgroupBarrier();
            placing.$ = 1;
            placedAt.$ = lanesBefore.$[lane];
          }
          if (lane < 64) ringCell(d.vec3u(id.xy, level));
          if (trees && serial === 0) {
            std.workgroupBarrier();
            listGrown(region, d.i32(1) << level, lane, lanes);
          }
          if (pass === 1) break;
          for (let k = 0; k < 3; k++) {
            std.atomicMin(stagedLow.$[k], laneLow.$[k]);
            std.atomicMax(stagedHigh.$[k], laneHigh.$[k]);
          }
          std.atomicOr(stagedSides.$, laneSides.$);
          std.workgroupBarrier();
          if (lane === 0) {
            // The tile takes whole pages off its region's free ones, as many as are left
            const total = std.atomicLoad(stagedCount.$);
            const wanted = std.min(std.intdiv(total + PAGE - 1, PAGE), TILE_PAGES);
            const top = std.atomicSub(pages.$.free[region], d.i32(wanted));
            const got = d.u32(std.clamp(top, 0, d.i32(wanted)));
            const fits = std.min(total, got * PAGE);
            if (fits > 0) std.atomicAdd(counts.$[region].vertexCount, fits * 6);
            if (total > fits) std.atomicAdd(counts.$[region].lost, total - fits);
            stagedTotal.$ = total;
            spanFits.$ = fits;
            if (trees) serialTile.$ = std.select(d.u32(0), d.u32(1), total > fits);
            const at = listed + level * 2 * RING_TILES + slotOf(level, d.vec2i(tile.xy));
            const base = PAGES_FROM.$[region];
            for (let k = d.u32(0); k < got; k++) {
              const page = pages.$.stack[base + d.u32(top) - 1 - k];
              tilePages.$[k] = page;
              pages.$.fills[base + page] = std.min(fits - k * PAGE, PAGE);
              clustersOut.$[at].pages[k] = page;
            }
            clustersOut.$[at].low = d.vec3i(std.atomicLoad(stagedLow.$[0]), std.atomicLoad(stagedLow.$[1]), std.atomicLoad(stagedLow.$[2]));
            clustersOut.$[at].high = d.vec3i(std.atomicLoad(stagedHigh.$[0]), std.atomicLoad(stagedHigh.$[1]), std.atomicLoad(stagedHigh.$[2]));
            clustersOut.$[at].paged = got;
            clustersOut.$[at].count = fits;
            clustersOut.$[at].sides = std.atomicLoad(stagedSides.$);
          }
          const total = std.workgroupUniformLoad(stagedTotal.$);
          serial = std.workgroupUniformLoad(serialTile.$);
          if (total <= STAGE && serial === 0) {
            for (let i = lane; i < spanFits.$; i += d.u32(lanes)) faces.$[STARTS_AT.$[region] + tilePages.$[i >>> 6] * PAGE + (i & (PAGE - 1))] = Face(staged.$[i]);
            break;
          }
        }
      }),
    }).$name(trees ? 'listTrees' : 'listLand');
  };
  const listLand = ringsOf(false);
  const listTrees = ringsOf(true);
  /** Frees every page of the rings that list again whole, in a lane a page. */
  const resetPages = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const page = id.x;
      if (page >= RING_PAGES) return;
      let region = d.u32(1);
      while (region < REGIONS - 1 && page >= PAGES_FROM.$[region + 1]) region++;
      if (((stale.$ >>> region) & 1) === 0 || ((stale.$ >>> (region + 16)) & 1) !== 0) return;
      const local = page - PAGES_FROM.$[region];
      pages.$.stack[page] = local;
      pages.$.fills[page] = 0;
      if (local === 0) std.atomicStore(pages.$.free[region], d.i32(PAGES_FROM.$[region + 1] - PAGES_FROM.$[region]));
    }),
  });
  /** Empties the clusters of the tiles that list again, a lane each, giving a scrolled ring's tiles' pages back. */
  const freeTiles = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const index = id.x;
      if (index >= 2 * LEVELS * RING_TILES) return;
      const region = std.intdiv(index, 2 * RING_TILES) + 1;
      if (((stale.$ >>> region) & 1) === 0) return;
      if (((stale.$ >>> (region + 16)) & 1) !== 0) {
        // The tile in the world this slot holds, as the map now lies
        const level = region - 1;
        const origin = where.$.levels[level].xy;
        const slot = d.vec2i(d.i32(index % RING_SIDE), d.i32(std.intdiv(index, RING_SIDE) % RING_SIDE));
        const first = d.vec2i(std.intdiv(origin.x, d.i32(8) << level), std.intdiv(origin.y, d.i32(8) << level));
        const tile = d.vec2i(wrapRing(slot.x - first.x), wrapRing(slot.y - first.y));
        if (keepsTile(level, tile)) return;
        const base = PAGES_FROM.$[region];
        for (let k = d.u32(0); k < clustersOut.$[index].paged; k++) {
          const page = clustersOut.$[index].pages[k];
          pages.$.stack[base + d.u32(std.atomicAdd(pages.$.free[region], 1))] = page;
          pages.$.fills[base + page] = 0;
        }
        std.atomicSub(counts.$[region].vertexCount, clustersOut.$[index].count * 6);
      }
      clustersOut.$[index].paged = 0;
      clustersOut.$[index].count = 0;
      clustersOut.$[index].sides = 0;
    }),
  });
  /** Leaves no region short of pages below none, after its tiles took more than it had. */
  const sealPages = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      for (let region = 1; region < REGIONS; region++) {
        if (std.atomicLoad(pages.$.free[region]) < 0) std.atomicStore(pages.$.free[region], 0);
      }
    }),
  });

  /** The near trees' feet, template words and first runs in the indirect twig draw. */
  const Woods = d.struct({
    near: d.u32,
    nearTrees: d.arrayOf(d.vec4i, WOODS_NEAR),
    nearFirst: d.arrayOf(d.u32, WOODS_NEAR),
  });
  const woods = root.createBuffer(Woods).$usage('storage');
  const woodsRead = woods.as('readonly');
  const woodsListing = woods.as('mutable');
  const twigDraws = root.createBuffer(WoodDraw).$usage('storage', 'indirect');
  const twigDrawing = twigDraws.as('mutable');
  const nearCount = tgpu.workgroupVar(d.atomic(d.u32));
  const sums = tgpu.workgroupVar(d.arrayOf(d.u32, WOODS_LANES));
  /** The first of each lane's `mine` over the workgroup's lanes before it, and their whole sum at `sums`' last. */
  const scanned = (lid: number, mine: number) => {
    'use gpu';
    sums.$[lid] = mine;
    std.workgroupBarrier();
    for (let step = d.u32(1); step < WOODS_LANES; step *= 2) {
      const before = std.select(d.u32(0), sums.$[std.max(lid, step) - step], lid >= step);
      std.workgroupBarrier();
      sums.$[lid] += before;
      std.workgroupBarrier();
    }
    return sums.$[lid] - mine;
  };
  /** The near tree whose runs hold `instance`. */
  const woodOf = (instance: number) => {
    'use gpu';
    let low = d.u32(0);
    let high = woodsRead.$.near;
    for (let k = 0; k < 12; k++) {
      if (high - low <= 1) break;
      const middle = std.intdiv(low + high, 2);
      const first = woodsRead.$.nearFirst[middle];
      if (first <= instance) low = middle;
      else high = middle;
    }
    return low;
  };
  /** How many of its runs a listed near tree draws: all, or past the twigs' fade its stem and carrying wood, which come first. */
  const listedRuns = (word: number) => {
    'use gpu';
    const template = recipes.table.$.templates[word & 0xff];
    return std.select(template.runs.y, std.min(template.boxed, template.runs.y), (word & CARRYING_ONLY) !== 0);
  };
  const listWoods = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [WOODS_LANES], in: { lid: d.builtin.localInvocationIndex } })(({ lid }) => {
      'use gpu';
      if (lid === 0) std.atomicStore(nearCount.$, 0);
      std.workgroupBarrier();
      const volume = where.$.levels[0].xy + MARGIN;
      const centre = d.vec2f(volume) + VOLUME / 2;
      const from = std.bitShiftRight(d.vec2i(std.floor(centre)), d.vec2u(3)) - WOODS_SQUARES;
      for (let i = lid; i < WOODS_ACROSS * WOODS_ACROSS; i += WOODS_LANES) {
        const square = from + d.vec2i(d.i32(i % WOODS_ACROSS), d.i32(std.intdiv(i, WOODS_ACROSS)));
        const trunk = trunkOf(square * GROVE);
        // The scan fits inside level 0's map on every side of the volume centre
        const column = columnAt(0, trunk - where.$.levels[0].xy);
        if (!recipes.replaces(column)) continue;
        const tree = treeOf(column);
        const off = std.abs(d.vec2f(trunk) + 0.5 - centre);
        const palm = tree.leaf === Kind.leaf && tree.tall === PALM_TALL;
        const fine = shown.$.twigs !== 0 && (palm || std.length(off) < TWIGS_FADE[1] + GROVE * 2);
        // A felled tree's word is 0: nothing stands there to list
        const grown = recipes.wordOf(trunk, column);
        if (grown === 0) continue;
        const word = d.i32(grown) | std.select(d.i32(CARRYING_ONLY), d.i32(0), fine);
        const at = std.atomicAdd(nearCount.$, 1);
        woodsListing.$.nearTrees[at] = d.vec4i(trunk.x, heightOf(column) + tree.rise, trunk.y, word);
      }
      std.workgroupBarrier();
      std.storageBarrier();
      const near = std.atomicLoad(nearCount.$);
      // The near trees' runs, a lane's share of trees in turn
      let runs = d.u32(0);
      for (let k = d.u32(0); k < NEAR_SHARE; k++) {
        const t = lid * NEAR_SHARE + k;
        if (t < near) runs += listedRuns(d.u32(woodsListing.$.nearTrees[t].w));
      }
      let first = scanned(lid, runs);
      for (let k = d.u32(0); k < NEAR_SHARE; k++) {
        const t = lid * NEAR_SHARE + k;
        if (t >= near) continue;
        woodsListing.$.nearFirst[t] = first;
        first += listedRuns(d.u32(woodsListing.$.nearTrees[t].w));
      }
      if (lid === WOODS_LANES - 1) twigDrawing.$ = WoodDraw({ vertexCount: 36, instanceCount: sums.$[lid], firstVertex: 0, firstInstance: 0 });
      if (lid === 0) woodsListing.$.near = near;
    }),
  });

  /** Marks each tile of each level's map that holds a column of stretches or a lake's cell. */
  const markTiles = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8, 1],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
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
    compute: tgpu.computeFn({
      workgroupSize: [8, 8, 1],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= TILES || id.y >= TILES || id.z >= LEVELS) return;
      let held = d.u32(0);
      for (let z = -SPREAD; z <= SPREAD; z++) {
        for (let x = -SPREAD; x <= SPREAD; x++) {
          const tile = std.clamp(d.vec2i(id.xy) + d.vec2i(x, z), d.vec2i(), d.vec2i(TILES - 1));
          held = held | marked.$[(id.z * TILES + d.u32(tile.y)) * TILES + d.u32(tile.x)];
        }
      }
      near.$[(id.z * TILES + id.y) * TILES + id.x] = held;
    }),
  });

  /** The land at a corner of `level`'s cells, `corner` half cells from its origin, as the land there stands at about `y`: the mean of the cells around it that rise or fall gently from there. */
  const cornerGround = (level: number, corner: d.v2i, y: number) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const first = std.bitShiftRight(corner, d.vec2u(1)) - 1;
    let sum = d.f32(0);
    let count = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const height = topNear(level, first + d.vec2i(n & 1, n >> 1), y);
      if (std.abs(height - y) <= std.select(GENTLE, FLANKS, level >= 4) * spacing) {
        sum += height;
        count += 1;
      }
    }
    return std.select(y, sum / count, count > 0);
  };
  /**
   * A far level's land at a point of its grid of half cells, `half` of them from its origin, as
   * the land there stands at about `y`. At a corner of its cells it is the mean of the cells around
   * that rise or fall gently from there, so gentle slopes join into one surface while a cliff keeps
   * its edge and wall, and between corners it runs straight. Within a cell of a lake's or beside
   * one, the lake's cells wet the grid as their centres blend across it, and the land stands under
   * the lake where they wet it more than half and over it elsewhere, so the shore runs across the
   * cells as the water lies in them. With how much the lake's cells wet the point, which is more
   * than none at a corner of every cell a lake's shore can cross.
   */
  const landAt = (level: number, half: d.v2i, y: number) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    // The one, two or four cells whose centres blend at the point
    const low = std.bitShiftRight(half - 1, d.vec2u(1));
    const high = std.bitShiftRight(half, d.vec2u(1));
    let wet = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const cell = std.select(low, high, d.vec2b((n & 1) === 1, (n >> 1) === 1));
      wet += std.select(d.f32(0), d.f32(0.25), (waterAt(level, cell) & 3) === Water.pool);
    }
    // Straight between the corners, as a whole cell's top beside a quartered one runs
    const odd = half - std.bitShiftLeft(high, d.vec2u(1));
    let ground = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const step = d.vec2i(n & 1, n >> 1);
      if (std.any(std.gt(step, odd))) continue;
      ground += cornerGround(level, half - odd + step * 2, y);
    }
    ground /= d.f32((1 + odd.x) * (1 + odd.y));
    // A corner no lake's cell touches lies a cell or more from every lake
    if (wet === 0 && odd.x + odd.y === 0) return d.vec2f(ground, wet);
    if (!RICH.$) return d.vec2f(ground, wet);
    // The highest lake within two half cells, and how far the nearest of its cells lies, in half cells
    let lake = d.f32(-1);
    let near = d.f32(2);
    for (let n = 0; n < 16; n++) {
      const cell = low - 1 + d.vec2i(n % 4, std.intdiv(n, 4));
      if (std.any(std.gt(cell, high + 1))) continue;
      const word = waterAt(level, cell);
      if ((word & 3) !== Water.pool) continue;
      lake = std.max(lake, surfaceOf(word));
      near = std.min(near, std.length(d.vec2f(std.max(std.max(cell * 2 - half, half - cell * 2 - 2), d.vec2i()))));
    }
    // Land standing over the lake, a roof or a deck over it, keeps its own height
    if (lake < 0 || y > lake + 1) return d.vec2f(ground, wet);
    // Through the shore the land runs from under the lake to over it with the wet, and the land's
    // own rise and fall comes back away from the shore, so the land's crossing of the surface is a
    // line wherever it falls in a quarter. The bank holds over the lake for a half cell around its
    // cells, then falls to the land by a cell out, so the lake never shows over lower ground
    const margin = SHORE * spacing;
    const shore = lake + margin * 2 * (EDGE - wet);
    const over = std.saturate((EDGE - wet) / EDGE) * std.max(ground - lake - margin * 2 * EDGE, 0);
    const under = std.saturate((wet - EDGE) / (1 - EDGE)) * std.min(ground - lake + margin * 2 * (1 - EDGE), 0);
    return d.vec2f(std.mix(ground, shore + over + under, std.saturate(2 - near)), wet);
  };
  /** Where a point lies on `level`'s grid of half cells. */
  const halfOf = (level: number, xz: d.v2f) => {
    'use gpu';
    return (xz - d.vec2f(where.$.levels[level].xy)) * (2 / d.f32(d.i32(1) << d.u32(level)));
  };

  /**
   * A level's surface at `xz`, as its land there stands at about `y`: blended from the corners of
   * the cell around it, or of its quarter where a lake's shore crosses the cell, so the finer level
   * can turn into it before it fades.
   */
  const surfaceOver = (level: number, xz: d.v2f, y: number) => {
    'use gpu';
    const p = halfOf(level, xz);
    const cell = d.vec2i(std.floor(p * 0.5));
    let t = p * 0.5 - d.vec2f(cell);
    const a = landAt(level, cell * 2, y);
    const b = landAt(level, cell * 2 + d.vec2i(2, 0), y);
    const c = landAt(level, cell * 2 + d.vec2i(0, 2), y);
    const e = landAt(level, cell * 2 + 2, y);
    // A lake's cells wet a corner of every cell its shore can cross
    if (a.y + b.y + c.y + e.y === 0) return std.mix(std.mix(a.x, b.x, t.x), std.mix(c.x, e.x, t.x), t.y);
    const first = d.vec2i(std.floor(p));
    t = p - d.vec2f(first);
    const near = std.mix(landAt(level, first, y).x, landAt(level, first + d.vec2i(1, 0), y).x, t.x);
    const far = std.mix(landAt(level, first + d.vec2i(0, 1), y).x, landAt(level, first + 1, y).x, t.x);
    return std.mix(near, far, t.y);
  };

  /**
   * The height `level`'s block of `height` under `xz` slides to as it fades to the coarser block's
   * by `morph`, climbing at most `TURNS` of its cells, as the culling allows.
   */
  const slidFrom = (level: number, xz: d.v2f, height: number, morph: number) => {
    'use gpu';
    const most = d.f32(d.i32(1) << d.u32(level)) * TURNS;
    return height + morph * std.clamp(topNear(level + 1, cellUnder(level + 1, xz), height) - height, -most, most);
  };

  /** How far from the eye a point lies for the levels. */
  const reachFrom = (point: d.v3f) => {
    'use gpu';
    return levelReach(std.abs(point - cameras.current.$.position));
  };
  /** How far from the eye a point lies for the volume's hand-over, the largest of its three ways. */
  const handReachFrom = (point: d.v3f) => {
    'use gpu';
    const off = std.abs(point - cameras.current.$.position);
    return std.max(std.max(off.x, off.z), off.y);
  };
  /** How far a ring at `reach` has faded out to the coarser level, the last ring apart. */
  const fadedOf = (region: number, reach: number) => {
    'use gpu';
    return fadeOf(std.max(d.i32(region) - 1, 0), reach) * std.select(d.f32(0), d.f32(1), region > 0 && region < REGIONS - 1);
  };

  /** A face's two sizes, from its shape. */
  const sizeOf = (shape: number) => {
    'use gpu';
    return d.vec2i(d.i32(shape & SIZE_MASK), d.i32((shape >>> 12) & SIZE_MASK)) + 1;
  };
  /** How far a face reaches up, from its shape: its height for a side, nothing for a top or bottom. */
  const upOf = (shape: number) => {
    'use gpu';
    const along = sidesOf(directionOf(shape));
    const size = sizeOf(shape);
    return std.select(std.select(d.i32(0), size.y, along.y === 1), size.x, along.x === 1);
  };

  /** The corner `uv` of face `index` in the list, from 0 to 1 along each of its sides. */
  const cornerAt = (index: number, uv: d.v2f) => {
    'use gpu';
    const face = listed.$[index];
    const size = d.vec2f(sizeOf(face.shape));
    const direction = directionOf(face.shape);
    const along = sidesOf(direction);
    let world =
      d.vec3f(d.f32(face.x), d.f32(face.shade >>> HEIGHT_AT), d.f32(face.z)) +
      d.vec3f(AXES.$[along.x]) * (uv.x * size.x) +
      d.vec3f(AXES.$[along.y]) * (uv.y * size.y);
    const region = regionOf(face.shade);
    const cell = d.f32(d.u32(1) << d.u32(std.max(d.i32(region) - 1, 0)));
    // Up a ring's side, how far each corner lies under its top
    const tall = std.select(size.y, size.x, along.x === 1);
    const up = std.select(uv.y, uv.x, along.x === 1);
    const side = region > 0 && axisOf(direction) !== 1;
    // From the eye in every pass, so the sun's shadow casts the land as the eye sees it
    const reach = levelReach(std.abs(world - eye.uniform.$.position));
    const smoothed = smoothedIn(region, reach);
    // A corner rides the surface it lies on: a column's highest top smooths and slides, a lower top
    // or underside stays. A wall's top lies on its own block and its foot on the top over it in
    // front, or its own underside; a hung top keeps over its underside, a hung wall's top its foot
    const kind = (face.shade >>> KIND_AT) & 0x1f;
    const flat = flagged(face.shape, kind, FLAT);
    const hung = flagged(face.shape, kind, HUNG);
    // Past a grove's size a crown is the land's own raised column, so its sides stand as walls do
    const wall = side && (!woody(kind) || cell > GROVE);
    const level = std.max(d.i32(region) - 1, 0);
    const out = d.vec3f(towards(direction));
    // The middle of the block the face belongs to
    const middle = d.vec3f(d.f32(face.x), 0, d.f32(face.z)) + d.vec3f(AXES.$[along.x]) * (size.x * 0.5) + d.vec3f(AXES.$[along.y]) * (size.y * 0.5) - out * 0.5;
    const low = d.f32(face.shade >>> HEIGHT_AT);
    let floor = low + 1;
    if (hung && !side) {
      const block = blockAt(level, cellUnder(level, d.vec2f(d.f32(face.x), d.f32(face.z))));
      floor = d.f32(bottomOf(map.$[block + (map.$[block] & 0xffff)]) + 1);
    }
    let foot = low;
    let lifts = false;
    let seated = false;
    if (wall && low > 0) {
      lifts = low + tall === d.f32(heightOf(columnAt(d.u32(level), cellUnder(level, middle.xz))));
      const front = cellUnder(level, middle.xz + out.xz);
      foot = std.max(d.f32(topOver(level, front, d.i32(low) - 1)), low);
      seated = foot === d.f32(heightOf(columnAt(d.u32(level), front)));
    }
    const rides = std.select(!flat, std.select(seated, lifts, up > 0), wall);
    const morph = fadedOf(region, reach);
    if (rides && smoothed > 0 && world.y > 0) {
      const own = world.y;
      world.y = std.mix(world.y, landAt(level, d.vec2i(std.round(halfOf(level, world.xz))), world.y).x, smoothed);
      // Before the level fades, its land turns into the coarser level's, so the two it dithers
      // between stand alike. A corner reads the coarser land as the coarser column it lies on
      // stands, a wall's foot the one in front, so a wall's top and foot meet where the coarser
      // level's surfaces join, however steep the slope
      const turned = turnedIn(region, reach);
      if (turned > 0) {
        const on = cellUnder(d.i32(region), middle.xz + std.select(d.vec2f(), out.xz, wall && up === 0));
        world.y = std.mix(world.y, surfaceOver(d.i32(region), world.xz, topNear(d.i32(region), on, own)), turned);
      }
    } else if (region > 0 && region < SLIDING && morph > 0 && (wall || (rides && world.y > 0))) {
      // As a level of blocks fades, each top slides to the coarser block's under it, so the two
      // levels the dither trades between stand alike, and a tree rides on its block. A wall stands
      // from its foot's surface to its top's, folded flat on its foot where its top slides under it
      if (wall) {
        const raised = std.select(world.y, slidFrom(level, middle.xz, world.y, morph), lifts);
        const footing = std.select(foot, slidFrom(level, middle.xz + out.xz, foot, morph), seated);
        world.y = std.select(footing, std.max(raised, footing), up > 0);
      } else {
        const own = topNear(level, cellUnder(level, middle.xz), world.y + std.select(d.f32(0), (1 - up) * tall, side));
        world.y += slidFrom(level, middle.xz, own, morph) - own;
      }
    }
    if (hung && (up > 0 || !side)) world.y = std.max(world.y, floor);
    if (region > 0 && cell <= GROVE && woody(kind)) {
      randf.seed4(d.vec4f(d.f32(face.x), low, d.f32(face.z), d.f32(face.shape & 0xffffff)));
      world -= out * (randf.sample() * INSET * cell);
    }
    let trunk = d.vec2f();
    if (leafy(kind)) trunk = leafTrunk(face.shape, middle.xz);
    return Corner({
      position: cameras.current.$.viewProjection * d.vec4f(world, 1),
      near: world - cameras.current.$.position,
      // Corners shade a cell's width of the face, so a tall side darkens only at its foot
      across: (uv * size) / std.min(size, d.vec2f(cell)),
      shape: face.shape,
      shade: face.shade,
      trunk,
    });
  };

  /** A ring's face's box: its low corner, how far it reaches along each axis, and its cell. */
  const boxOf = (index: number) => {
    'use gpu';
    const face = listed.$[index];
    const size = d.vec2f(sizeOf(face.shape));
    const along = sidesOf(directionOf(face.shape));
    const low = d.vec3f(d.f32(face.x), d.f32(face.shade >>> HEIGHT_AT), d.f32(face.z));
    const extent = d.vec3f(AXES.$[along.x]) * size.x + d.vec3f(AXES.$[along.y]) * size.y;
    return Box({ low, extent, cell: d.f32(d.u32(1) << (regionOf(face.shade) - 1)) });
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
  /**
   * Whether a ring's face is listed this frame: it holds a face, and the face may show to the eye.
   * One wholly past where its level has faded out, wholly where the finer level or the volume
   * stands alone, or wholly out of view, as far as its land may turn towards smoother and coarser
   * land, is not; nor is a side with its back to the eye, short of the rings that smooth, where
   * a wall's top may sink under its foot and show its back.
   */
  const listedInView = (index: number, region: number) => {
    'use gpu';
    const box = boxOf(index);
    const reach = reachesOf(box);
    if (region < REGIONS - 1 && reach.x >= (FADE + FADING) * box.cell) return false;
    if (std.select(reach.y * 2 <= FADE * box.cell, reach.w <= HANDOVER[0], region === 1)) return false;
    // A side's plane stays as its corners slide, but for wood's inset, under a cell
    const direction = directionOf(listed.$[index].shape);
    if (region < SLIDING && axisOf(direction) !== 1 && std.dot(cameras.current.$.position - box.low, d.vec3f(towards(direction))) < -box.cell) return false;
    return cameras.sees(cameras.current.$, box.low + box.extent * 0.5, std.length(box.extent) * 0.5 + box.cell * TURNS);
  };
  /**
   * Whether any of a ring's face lies where its level fades: out towards the coarser level, or in
   * from the finer one or the volume. Those faces dither; the rest keep early depth tests.
   */
  const fadingOf = (index: number) => {
    'use gpu';
    const face = listed.$[index];
    const region = regionOf(face.shade);
    const box = boxOf(index);
    const reach = reachesOf(box);
    const fadesOut = region < REGIONS - 1 && reach.y > FADE * box.cell;
    const comesIn = std.select(reach.x * 2 < (FADE + FADING) * box.cell, reach.z < HANDOVER[1], region === 1);
    // Near stretches or a lake, at its level or the coarser one it slides and turns to, a face's
    // corners read them; a hung face stands on stretches
    let rich = flagged(face.shape, (face.shade >>> KIND_AT) & 0x1f, HUNG);
    const level = d.i32(region) - 1;
    for (let l = level; l < std.min(level + 2, LEVELS); l++) {
      for (let end = 0; end < 2; end++) {
        const tile = std.clamp(std.bitShiftRight(cellUnder(l, box.low.xz + box.extent.xz * d.f32(end)), d.vec2u(2)), d.vec2i(), d.vec2i(TILES - 1));
        if (nearRead.$[(d.u32(l) * TILES + d.u32(tile.y)) * TILES + d.u32(tile.x)] !== 0) rich = true;
      }
    }
    return std.select(d.u32(CLEAR), d.u32(FADES), fadesOut || comesIn) + std.select(d.u32(0), d.u32(RICHER), rich);
  };
  /**
   * The rings' faces the eye may see, listed again every frame by whether they fade: placing a
   * corner reads the land around it, and most of each ring lies out of view.
   */
  const inView = liveLists.create(root, {
    // `lean` keeps half, as no view sees half of them
    capacity: IN_VIEW / (off.has('lean') ? 2 : 1),
    groups: IN_VIEW_GROUPS,
    label: 'rings in view',
  });
  const lanes = inView.workgroupSize;
  if (lanes !== PAGE) throw new Error(`A run of the rings' faces in view is a page, ${PAGE} faces, not ${lanes}.`);
  const groups = inView.groups;
  /**
   * Whether any face of a ring's tile `index` may show to the eye: as `listedInView` asks of a
   * face, of the tile's bounds, and whether a direction the tile's faces face may face the eye.
   */
  const tileInView = (index: number, region: number) => {
    'use gpu';
    const tile = clustersRead.$[index];
    if (tile.count === 0) return false;
    const cell = d.f32(d.u32(1) << (region - 1));
    const eye = cameras.current.$.position;
    const low = d.vec3f(tile.low);
    const high = d.vec3f(tile.high);
    const reach = reachesOf(Box({ low, extent: high - low, cell }));
    if (region < REGIONS - 1 && reach.x >= (FADE + FADING) * cell) return false;
    if (std.select(reach.y * 2 <= FADE * cell, reach.w <= HANDOVER[0], region === 1)) return false;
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
  /** The runs of `lanes` faces of the tiles that may show, as a tile and its first face in the run, and how many. */
  const viewChunks = root.createBuffer(d.arrayOf(d.vec2u, VIEW_CHUNKS)).$usage('storage');
  const viewCount = root.createBuffer(d.atomic(d.u32)).$usage('storage');
  const viewDispatch = root.createBuffer(d.vec3u).$usage('storage', 'indirect');
  const chunksOut = viewChunks.as('mutable');
  const chunksRead = viewChunks.as('readonly');
  const chunkCount = viewCount.as('mutable');
  const dispatch = viewDispatch.as('mutable');
  /** Opens the tiles that may show, a lane a tile, into runs of faces for `listInView`. */
  const planInView = root.pipe(eye.inject()).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const index = id.x;
      if (index >= 2 * LEVELS * RING_TILES) return;
      const region = std.intdiv(index, 2 * RING_TILES) + 1;
      if (((drawn.$ >>> region) & 1) === 0 || !tileInView(index, region)) return;
      const runs = std.intdiv(clustersRead.$[index].count + lanes - 1, lanes);
      const first = std.atomicAdd(chunkCount.$, runs);
      for (let run = d.u32(0); run < runs && first + run < VIEW_CHUNKS; run++) chunksOut.$[first + run] = d.vec2u(index, run * lanes);
    }),
  });
  /** Dispatches a workgroup a run, and starts the next frame's count. */
  const sealInView = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      dispatch.$ = d.vec3u(std.min(std.atomicLoad(chunkCount.$), VIEW_CHUNKS), 1, 1);
      std.atomicStore(chunkCount.$, 0);
    }),
  });
  /** Lists the rings' faces in view, a workgroup a run of a tile that may show. */
  const listInView = root.pipe(eye.inject()).createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [lanes],
      in: { workgroup: d.builtin.workgroupId, lane: d.builtin.localInvocationIndex },
    })(({ workgroup, lane }) => {
      'use gpu';
      const chunk = chunksRead.$[workgroup.x];
      const region = std.intdiv(chunk.x, 2 * RING_TILES) + 1;
      const row = chunk.y + lane;
      // A run is a page of the tile's faces
      const index = STARTS_AT.$[region] + clustersRead.$[chunk.x].pages[chunk.y >>> 6] * PAGE + lane;
      let group = d.u32(groups);
      if (row < clustersRead.$[chunk.x].count && listedInView(index, region)) {
        group = fadingOf(index);
        if (group < RICHER && leafy((listed.$[index].shade >>> KIND_AT) & 0x1f)) group += LEAVES;
      }
      inView.list(group, index - STARTS[1]!);
    }),
  });
  /**
   * Draws each group of the rings' faces in view in runs of `CHUNK` faces, four corners a face
   * that its two triangles share by index, rather than an instance a face.
   */
  const CHUNK = 4096;
  const chunkIndices = root
    .createBuffer(d.arrayOf(d.u32, CHUNK * 6), Array.from({ length: CHUNK * 6 }, (_, i) => Math.floor(i / 6) * 4 + [0, 1, 2, 2, 1, 3][i % 6]!))
    .$usage('index');
  const viewDraws = root.createBuffer(d.arrayOf(d.u32, groups * 5), Array.from({ length: groups * 5 }, (_, word) => (word % 5 === 0 ? CHUNK * 6 : 0))).$usage('storage', 'indirect');
  const viewRuns = viewDraws.as('mutable');
  const viewSlots = inView.slots.as('mutable');
  /** Marks a row of a group's last run past its faces, which draws nothing. */
  const PAST = 0xffffffff;
  const countInView = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const group = id.y;
      const count = std.min(inView.count(group), inView.capacity);
      const runs = std.intdiv(count + CHUNK - 1, CHUNK);
      if (id.x === 0) viewRuns.$[group * 5 + 1] = runs;
      const row = count + id.x;
      if (row < runs * CHUNK && row < inView.capacity) viewSlots.$[group * inView.capacity + row] = PAST;
    }),
  });
  /** A corner's place on its face, of the four its run shares by index. */
  const runUv = (vertexIndex: number) => {
    'use gpu';
    return d.vec2f(d.f32(vertexIndex & 1), d.f32((vertexIndex >>> 1) & 1));
  };
  /** A corner that draws nothing. */
  const nowhere = () => {
    'use gpu';
    return Corner({ position: d.vec4f(2, 2, 2, 1), near: d.vec3f(), across: d.vec2f(), shape: 0, shade: 0, trunk: d.vec2f() });
  };
  /** The corner of a listed face, `slot` the face's row in the list or `PAST`, which draws nothing. */
  const listedCorner = (slot: number, vertexIndex: number) => {
    'use gpu';
    if (slot === PAST) return nowhere();
    return cornerAt(STARTS[1]! + slot, runUv(vertexIndex));
  };
  /** The ring's face in view of `group` a corner belongs to, and the corner's place on it. */
  const viewCorner = (group: number, vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    return listedCorner(inView.slot(group, instanceIndex * CHUNK + (vertexIndex >>> 2)), vertexIndex);
  };
  /**
   * The volume's faces draw in runs too, past its count marked `PAST` in their shape: the run
   * count, then the marks, written each frame after any relisting.
   */
  const volumeRuns = root.createBuffer(d.arrayOf(d.u32, 5), [CHUNK * 6, 0, 0, 0, 0]).$usage('storage', 'indirect');
  const volumeRunsOut = volumeRuns.as('mutable');
  const padVolume = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const count = std.min(std.intdiv(std.atomicLoad(counts.$[0].vertexCount), 6), CAPACITIES_AT.$[0]);
      const runs = std.intdiv(count + CHUNK - 1, CHUNK);
      if (id.x === 0) volumeRunsOut.$[1] = runs;
      const row = count + id.x;
      if (row < runs * CHUNK) faces.$[row].shape = PAST;
    }),
  });
  /** The volume's face a corner belongs to, and the face's index in the list, `PAST` past its faces. */
  const volumeFace = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    return instanceIndex * CHUNK + (vertexIndex >>> 2);
  };
  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const index = volumeFace(vertexIndex, instanceIndex);
    if (listed.$[index].shape === PAST) return nowhere();
    return cornerAt(index, runUv(vertexIndex));
  };
  /** The group of the rings' faces in view a drawing of `group` draws, as `RICH` fills it. */
  const classOf = (group: number) => {
    'use gpu';
    return d.u32(group) + std.select(d.u32(0), d.u32(RICHER), RICH.$) + std.select(d.u32(0), d.u32(LEAVES), LEAFY.$);
  };
  const clearAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    return viewCorner(classOf(CLEAR), vertexIndex, instanceIndex);
  };
  const fadingAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corner = viewCorner(classOf(FADES), vertexIndex, instanceIndex);
    corner.position.z *= 1 - d.f32(regionOf(corner.shade)) * PUSH;
    return corner;
  };

  /**
   * A normal turned as if the surface stood `height` out along it, from how the height changes
   * across the pixel, whose sides are `dx` and `dy`, after Mikkelsen's bump mapping of
   * unparametrized surfaces. A face seen nearly edge-on keeps its normal, and the turn stops at
   * `TILT`.
   */
  const bumped = (dx: d.v3f, dy: d.v3f, normal: d.v3f, height: number) => {
    'use gpu';
    const across = std.cross(dy, normal);
    const down = std.cross(normal, dx);
    const det = std.dot(dx, across);
    const edgeOn = std.abs(det) <= EDGE_ON * std.length(dx) * std.length(dy);
    const slope = (across * std.dpdx(height) + down * std.dpdy(height)) / std.select(det, d.f32(1), edgeOn);
    const steep = std.length(slope);
    return std.normalize(normal - slope * std.select(std.min(1, TILT / std.max(steep, 1e-6)), d.f32(0), edgeOn));
  };

  /** A far crown's step over the land, 0 in its gaps, by its place `q` among crowns `size` wide, in woods `canopy` covers. */
  const crownStepOf = (q: d.v2f, size: number, canopy: number) => {
    'use gpu';
    const c = (q + 0.5) * size;
    randf.seed2(c * 0.731 + 0.17);
    const own = randf.sample();
    randf.seed2(std.floor((c + size * 1.5) / (size * 4)) + 41.7);
    const grove = randf.sample();
    randf.seed2(std.floor(c / (size * 2)) + 13.1);
    const clump = randf.sample();
    const cover = std.saturate(canopy * 1.6) + 0.3 * (grove * 2 - 1) + 0.2 * (clump * 2 - 1) + 0.12 * (own * 2 - 1) - 0.38;
    return std.select(d.f32(0), 1 + std.floor(std.saturate(0.15 + 0.5 * clump + 0.45 * own) * (CROWNS.steps - 0.001)), cover > 0);
  };
  /**
   * The far crown a pixel's ray meets on its way to the face at `at`, from where the ray stands
   * as high as the tallest crown, or `CROWNS.march` crowns back, crossing one crown at a time.
   */
  const crownMet = (at: d.v3f, toEye: d.v3f, size: number, canopy: number) => {
    'use gpu';
    const level = std.max(std.length(toEye.xz), 1e-4);
    const k = toEye.y / level;
    const way = std.neg(toEye.xz) / level;
    const dir = std.select(way, d.vec2f(1e-5), std.lt(std.abs(way), d.vec2f(1e-5)));
    const rise = size * CROWNS.rise;
    const total = std.min((rise * CROWNS.steps) / std.max(k, 1e-3), size * (CROWNS.march - 0.5));
    const start = at.xz - dir * total;
    const g = start / size;
    let cell = std.floor(g);
    const step = std.sign(dir);
    const delta = std.abs(1 / dir);
    let tMax = (cell + std.max(step, d.vec2f()) - g) / dir;
    const end = total / size;
    let t = d.f32(0);
    let crossed = d.vec2f();
    let met = Crown({ at: d.vec3f(at.x, 0, at.z), normal: d.vec3f(0, 1, 0), step: 0, cell: std.floor(at.xz / size) });
    for (let i = 0; i < CROWNS.march; i++) {
      const out = std.min(std.min(tMax.x, tMax.y), end);
      const h = crownStepOf(cell, size, canopy);
      const top = h * rise;
      const into = (total - t * size) * k;
      if (h > 0 && i > 0 && into <= top) {
        const point = start + dir * (t * size);
        met = Crown({ at: d.vec3f(point.x, into, point.y), normal: d.vec3f(-crossed.x, 0, -crossed.y), step: h, cell: d.vec2f(cell) });
        break;
      }
      if ((total - out * size) * k <= top) {
        const point = start + dir * std.max(total - top / std.max(k, 1e-3), t * size);
        met = Crown({ at: d.vec3f(point.x, top, point.y), normal: d.vec3f(0, 1, 0), step: h, cell: d.vec2f(cell) });
        break;
      }
      if (out >= end) break;
      if (tMax.x < tMax.y) {
        t = tMax.x;
        crossed = d.vec2f(step.x, 0);
        cell = cell + crossed;
        tMax = tMax + d.vec2f(delta.x, 0);
      } else {
        t = tMax.y;
        crossed = d.vec2f(0, step.y);
        cell = cell + crossed;
        tMax = tMax + d.vec2f(0, delta.y);
      }
    }
    return met;
  };
  /** How much of the sun the crown next towards it hides from the point `met` meets. */
  const crownShadowOf = (met: d.Infer<typeof Crown>, size: number, canopy: number) => {
    'use gpu';
    const sun = shading.towardsSun();
    if (sun.y <= 0 || std.dot(met.normal, sun) <= 0) return d.f32(1);
    const across = std.abs(sun.x) > std.abs(sun.z);
    const along = std.select(sun.z, sun.x, across);
    const toward = std.select(d.vec2f(0, std.sign(sun.z)), d.vec2f(std.sign(sun.x), 0), across);
    const edge = (std.select(met.cell.y, met.cell.x, across) + std.select(d.f32(0), d.f32(1), along > 0)) * size;
    const gap = std.abs(edge - std.select(met.at.z, met.at.x, across));
    const over = crownStepOf(met.cell + toward, size, canopy) * size * CROWNS.rise;
    return std.select(d.f32(0), d.f32(1), over > met.at.y + (sun.y * gap) / std.max(std.abs(along), 1e-3));
  };
  /** A far crown's part lit as `normal` faces, in the sun but for `shadow`, fogged at the face's point `at`. */
  const crownLit = (color: d.v3f, roughness: number, occlusion: number, at: d.v3f, normal: d.v3f, shadow: number) => {
    'use gpu';
    const material = shading.Material({ color, roughness, emission: d.vec3f(), metallic: 0, occlusion });
    const point = shading.pointAt(at, normal);
    const air = shading.settings();
    const radiance = air.sunColor * (air.sunIntensity * shading.sunShare(point) * (1 - shadow));
    const lit = shading.ambient.$(material, point) + shading.reflect.$(material, point, shading.towardsSun(), radiance);
    const fogged = shading.fog.$(point);
    return std.min(lit * fogged.through + fogged.added, d.vec3f(65504));
  };

  /** The look of a level's cell. */
  const lookIn = (level: number, cell: d.v2i) => {
    'use gpu';
    return unpackLook(looked.$[mapIndex(d.u32(level), cell)]);
  };
  /** The look of the cell of a level a point lies over. */
  const lookAt = (level: number, xz: d.v2f) => {
    'use gpu';
    return lookIn(level, d.vec2i(std.floor((xz - d.vec2f(where.$.levels[level].xy)) / d.f32(d.i32(1) << d.u32(level)))));
  };
  /** The look of a level at a point, blended from the four cells around it, so it has no edges. */
  const lookOver = (level: number, xz: d.v2f) => {
    'use gpu';
    const p = (xz - d.vec2f(where.$.levels[level].xy)) / d.f32(d.i32(1) << d.u32(level)) - 0.5;
    const cell = d.vec2i(std.floor(p));
    const t = p - std.floor(p);
    const near = mixLooks(lookIn(level, cell), lookIn(level, cell + d.vec2i(1, 0)), t.x);
    const far = mixLooks(lookIn(level, cell + d.vec2i(0, 1)), lookIn(level, cell + d.vec2i(1, 1)), t.x);
    return mixLooks(near, far, t.y);
  };
  /** A level's look at a point: its cell's, blending into the edgeless one by `smoothing`. */
  const lookSmoothed = (level: number, xz: d.v2f, smoothing: number) => {
    'use gpu';
    const look = lookAt(level, xz);
    if (smoothing <= 0) return look;
    return mixLooks(look, lookOver(level, xz), smoothing);
  };

  /**
   * The far land at a pixel, from its own height and the slope of the land's edgeless look
   * rather than from its cell, so zones break along the land and not along the cells: patches
   * over its slopes and ledges across its faces, scree under the bare heights, rock where it
   * stands steep and snow over the line on slopes it holds to. Colour greys with distance.
   * Every pattern lies fixed in the world, round rather than turned to the slope, and fades
   * before it is finer than a few pixels: `footprint` is the cells a pixel spans, `climb` how far
   * the height changes across one, `away` its reach and `cell` its level's spacing. The gullies
   * finer than the level's cells, which its heights leave out, cut its slopes here instead.
   * `strata` is how much the strata stand out as ledges: a block's wall that stays a wall already
   * stands for them.
   */
  const farLandOf = (look: d.Infer<typeof Look>, kind: number, dry: number, at: d.v3f, footprint: number, climb: number, away: number, cell: number, canopyChange: number, strata: number) => {
    'use gpu';
    const normal = look.normal;
    const flat = std.max(normal.y, 0.05);
    const slope = std.length(normal.xz) / flat;
    const sunward = std.clamp((2 * normal.z) / flat, -1, 1);
    const steep = std.smoothstep(0.25, 1.2, slope);
    const blur = footprint * 3;
    const roll = keptNoise(at.xz / 150 + 5.3, kept(150, blur));
    const patches = keptNoise(at.xz / 45 + 2.1, kept(45, blur));
    const grain = keptNoise(at.xz / 16 + 9.1, kept(16, blur));
    // Strata of uneven thickness, each a ledge under a cliff over its top and its own tone, fading
    // before a band is thinner than a few pixels; a cliff's edge widens to the height eight pixels
    // climb, so from afar it shades softly rather than as a dark line
    const holding = bareSlopeAt(at.y);
    const bare = std.max(std.smoothstep(0.3, 0.6, (look.rock * STEEP) / holding + grain * 0.1), std.smoothstep(holding * 0.75, holding * 1.1, slope + grain * 0.2));
    const scree = std.smoothstep(ALPINE.bare - 200, ALPINE.bare - 80, at.y + roll * 60) * std.smoothstep(STEEP * SNOW.scree * 0.7, STEEP * SNOW.scree, slope);
    let color = std.mix(look.color, SCREE, scree);
    // Each part below is worked out only where it can show: strata on rock, snow near its line,
    // crowns where woods grow
    let ledge = d.f32(0);
    if (bare > 0) {
      const tread = stratumOf(at.y, at.xz);
      const banded = kept(STRATA.band, climb * 3) * bare;
      const through = std.fract(tread);
      ledge = (std.smoothstep(1 - std.max(0.2, (climb * 8) / STRATA.band), 1, through) - through) * STRATA.band * RELIEF.ledges * banded * strata;
      randf.seed2(d.vec2f(std.floor(tread), 9.3));
      const tone = (randf.sample() - 0.5) * 2 * RELIEF.tones;
      const stone = colorOf(Kind.stone) * alpineToneOf(at.y, tread, climb * 3) * (1 + tone * banded);
      color = std.mix(color, std.select(stone, colorOf(kind), kind === Kind.clay || kind === Kind.ash), bare);
    }
    let snow = d.f32(0);
    if (at.y > SNOW.line - SNOW.aspect - SNOW.ragged - 50) {
      const line = snowLineAt(at.xz, sunward) + 30 * patches;
      const holds = STEEP * SNOW.holds;
      snow = std.smoothstep(line - 10, line + 10, at.y) * (1 - std.smoothstep(holds * 0.8, holds * 1.25, slope + grain * 0.15));
      color = std.mix(color, colorOf(Kind.snow), snow);
    }
    // Woods: crowns a few cells across, lit tops over dark gaps, inside an edge cut per pixel
    // against the land's cover, ragged and fixed in the world, standing a few cells over the
    // meadow so the edge catches the light
    let woods = d.f32(0);
    // Burnt ground's bare trunks, thinner than a pixel from afar, darken it as they and their
    // shadows do near, over the share of it they stand on; soil lies bare only where land burnt or under water
    if (kind === Kind.ash || kind === Kind.soil) color = color * (1 - TRUNKS * look.canopy * std.smoothstep(0.3, 1, footprint));
    else if (look.canopy > 0.04 && bare < 1 && snow < 1) {
      const crowns = keptNoise(at.xz / CANOPY.crown + 4.4, kept(CANOPY.crown, blur));
      const groves = keptNoise(at.xz / CANOPY.grove + 3.3, kept(CANOPY.grove, blur));
      const ragged = keptNoise(at.xz / CANOPY.ragged + 7.2, kept(CANOPY.ragged, blur));
      const cover = std.saturate(look.canopy * 1.6) + 0.3 * ragged + 0.15 * groves + 0.12 * crowns - 0.38;
      // The edge spans what the cover changes across the pixel: the canopy's own change, measured,
      // and each pattern's steepest
      const edge =
        0.005 + 1.6 * canopyChange +
        footprint * (((2 * Math.PI * 0.3) / CANOPY.ragged) * kept(CANOPY.ragged, blur) + ((2 * Math.PI * 0.15) / CANOPY.grove) * kept(CANOPY.grove, blur) + ((2 * Math.PI * 0.12) / CANOPY.crown) * kept(CANOPY.crown, blur));
      const wooded = std.smoothstep(-edge, edge, cover) * (1 - bare) * (1 - snow);
      // Stands of conifer and broadleaf, darker and lighter, with conifers taking over up the slopes
      const stands = keptNoise(at.xz / CANOPY.stand + 8.8, kept(CANOPY.stand, blur));
      const broadleaf = std.saturate(patches + 0.5 + 1.2 * stands - 1.3 * std.smoothstep(CANOPY.conifers[0], CANOPY.conifers[1], at.y + roll * 60));
      let leaves = std.mix(colorOf(Kind.fir), colorOf(Kind.leaf), broadleaf) * (0.85 + 0.4 * stands) * (0.75 + 0.5 * crowns) * (0.65 + 0.75 * groves - 0.35 * std.smoothstep(-0.15, -0.5, groves));
      // The far woods take the stands' colours the crowns nearer take
      const stand = standsAt(at.xz, blur);
      leaves = standColorOf(leaves, stand, std.max(broadleaf, stand.x));
      color = std.mix(color, leaves, wooded);
      woods = wooded * (CANOPY.tall + (crowns + 3 * groves) * CANOPY.bulge);
    }
    // Past a few kilometres every hue fades towards grey before the haze lies over it, so it
    // mutes rather than turns pastel; red rock fades soonest
    const red = std.saturate((color.x - color.y) * 6 - 0.2);
    const grey = d.vec3f(std.dot(color, d.vec3f(0.3, 0.55, 0.15))) * d.vec3f(1.05, 1, 0.94);
    color = std.mix(color, grey, std.max(red * std.smoothstep(1500, 6000, away) * 0.7, std.smoothstep(4000, 12000, away) * 0.6));
    const fall = normal.xz / std.max(std.length(normal.xz), 1e-4);
    // Gullies cut hard into rock, the heights and dry country; on low and wooded hills only the
    // broadest show, faintly. A bump turns with its slope, so each fades while it is still eight
    // pixels long
    let gullies = d.f32(0);
    if (slope > 0.03) {
      const hard = std.max(std.max(bare, std.smoothstep(ALPINE.treeline - 300, ALPINE.treeline, at.y)), dry * 0.8) * (1 - 0.5 * std.saturate(look.canopy * 2));
      let wavelength = d.f32(GULLIES.longest);
      for (let octave = 0; octave < GULLIES.octaves; octave++) {
        const shown = kept(wavelength, footprint * 8) * (1 - kept(wavelength, cell)) * std.select(hard, d.f32(1), octave < 2);
        if (shown > 0) gullies += gulliesAt(at.xz, wavelength, d.vec2f(-fall.y, fall.x)).x * wavelength * shown;
        wavelength *= 0.5;
      }
      gullies *= std.mix(GULLIES.soft, 1, hard);
    }
    const relief =
      roll * RELIEF.roll + (patches * RELIEF.patches + grain * RELIEF.grain) * steep + ledge + woods +
      (gullies * GULLIES.relief * std.smoothstep(0.03, 0.3, slope)) / (1 + GULLIES.damped * slope * slope);
    return FarLand({ color, relief });
  };

  /**
   * How far a leaf block at `at` has closed its holes, from 0 to 1, where a drawn pixel spans
   * `spread` cells of its face the most: by the pixels a pixel of its tile spans, and at the latest
   * by its reach from the eye.
   */
  const closingAt = (at: d.v3f, spread: number) => {
    'use gpu';
    const off = std.abs(at - eye.uniform.$.position);
    const sharp = 1 / (spread * PIXELS);
    return std.saturate(std.max((SHARP[0] - sharp) / (SHARP[0] - SHARP[1]), (std.max(std.max(off.x, off.z), off.y) - CUT[0]) / (CUT[1] - CUT[0])));
  };
  /** How far a face's pixel spans its plane at `uv`, in cells, the most of its two ways. */
  const spreadOf = (uv: d.v2f) => {
    'use gpu';
    return std.max(std.length(std.dpdx(uv)), std.length(std.dpdy(uv)));
  };
  /** A corner's pixel's point in the world. */
  const worldOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return corner.near + cameras.current.$.position;
  };
  /** How far a pixel lies under the top of a ring's side, nothing on other faces. */
  const belowOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const direction = directionOf(corner.shape);
    const region = regionOf(corner.shade);
    if (region === 0 || axisOf(direction) === 1) return d.f32(0);
    const size = d.vec2f(sizeOf(corner.shape));
    const cell = d.f32(d.u32(1) << (region - 1));
    const upright = sidesOf(direction).x === 1;
    const tall = std.select(size.y, size.x, upright);
    return tall - std.select(corner.across.y, corner.across.x, upright) * std.min(tall, cell);
  };
  /** Whether a pixel of the volume at `uv` on its face falls in a hole of its leaf block's tile, closed as far as `closing`. */
  const holeAt = (corner: d.Infer<typeof Corner>, uv: d.v2f, closing: number) => {
    'use gpu';
    const kind = (corner.shade >>> KIND_AT) & 0x1f;
    if (!leafy(kind) || depthOf(corner.shape, corner.shade, kind) >= INNER) return false;
    const tile = leafTileOf(worldOf(corner), uv, d.vec3f(towards(directionOf(corner.shape))));
    return std.textureSampleLevel(patterns.$, pixelated.$, tile.uv, LEAF_LAYER, 0).y > closing + 1 / 512;
  };
  /** The leaves' cut-out as the eye sees it, its holes closing as their pixels shrink on the screen. */
  const holeIn = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const at = worldOf(corner);
    const uv = planeOf(at, axisOf(directionOf(corner.shape)));
    return holeAt(corner, uv, closingAt(at, spreadOf(uv) * shown.$.world));
  };
  /** The leaves' cut-out in the sun's shadow, its holes closing by their distance from the eye. */
  const castHoleIn = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const at = worldOf(corner);
    const uv = planeOf(at, axisOf(directionOf(corner.shape)));
    return holeAt(corner, uv, closingAt(at, std.distance(at, eye.uniform.$.position) / shown.$.focal));
  };
  /** Whether a face of `kind` is leaves, as the drawing's group says where it splits them. */
  const leafHere = (kind: number) => {
    'use gpu';
    if (SPLIT.$) return LEAFY.$;
    return leafy(kind);
  };
  const pixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const direction = directionOf(corner.shape);
    const axis = axisOf(direction);
    const region = regionOf(corner.shade);
    const level = std.max(d.i32(region) - 1, 0);
    const cell = d.f32(d.i32(1) << d.u32(level));
    const at = worldOf(corner);
    const away = std.length(corner.near.xz);
    const dx = std.dpdx(corner.near);
    const dy = std.dpdy(corner.near);
    // What a shown pixel spans, however much smaller than the shown picture the land is drawn, so
    // the land's look keeps one tone at every factor
    const resolved = shown.$.resolved;
    const footprint = std.length(std.abs(dx) + std.abs(dy)) * resolved;
    const climb = (std.abs(dx.y) + std.abs(dy.y)) * resolved;
    // Where a cell shrinks to a few pixels, its faces shade as the land they make, so a far
    // mountain shows its form rather than stripes of lit tops and dark sides; a level about to
    // fade measures its cells as the coarser level's, and the volume smooths as level 0 does only
    // where it hands over
    const reach = reachFrom(at);
    const parent = std.saturate((reach / cell - FADE + PARENT) / PARENT) * std.select(d.f32(0), d.f32(1), region > 0 && region < REGIONS - 1);
    let smoothing = std.saturate(3 - (cell * (1 + parent)) / footprint) * std.select(handing(handReachFrom(at)), d.f32(1), region > 0);
    // A step's riser thinner than a pixel or two shades as the slope it makes, or a gentle slope
    // in shade draws its contour lines, shimmering as they come and go
    let kind = (corner.shade >>> KIND_AT) & 0x1f;
    const riser = d.f32(upOf(corner.shape));
    if (riser > 0 && !leafHere(kind)) smoothing = std.max(smoothing, std.saturate(RISER - riser / footprint));
    const sized = smoothing;
    const smoothed = smoothedIn(region, reach);
    smoothing = std.max(smoothing, smoothed);
    // A stretch's underside faces down whatever the land over it does
    if (direction === 3 && flagged(corner.shape, kind, FLAT)) smoothing = 0;
    // The cell's look, edgeless as it smooths, turning to the coarser level's before this one fades
    let look = lookSmoothed(level, at.xz, smoothing);
    if (parent > 0) look = mixLooks(look, lookSmoothed(level + 1, at.xz, smoothing), parent);
    const canopyChange = std.fwidth(look.canopy) * resolved;
    const facing = d.vec3f(towards(direction));
    // A top turning into the smooth land tilts as its corners climb onto it, so it shades as the
    // slope it makes only as far as it lies on it, never lit flat ahead of its own shape
    const tilting = direction === 2 && smoothed > sized;
    const tilted = std.normalize(d.vec3f(look.normal.x * smoothed, look.normal.y, look.normal.z * smoothed));
    const normal = std.normalize(std.select(std.mix(facing, look.normal, smoothing), std.mix(tilted, look.normal, sized), tilting));
    // A ring's side shows what a column holds under its top: soil, then stone
    if (kind < Kind.lamp || kind === Kind.snow || floored(kind)) {
      const below = belowOf(corner);
      if (below > 4) kind = Kind.stone;
      else if (below > 1 && (kind === Kind.grass || floored(kind))) kind = Kind.soil;
    }

    // Far off, tops and sides blend into the land they make, and a cliff's tall sides take on
    // the far land's rock, strata and snow; where they take it whole the block's own material is
    // not worked out, nor its pattern once the pattern's bump has faded but for a lamp's glow
    const earthen = kind < Kind.lamp || kind === Kind.snow || (kind >= Kind.ash && kind <= Kind.basalt) || floored(kind);
    const cliff = std.select(d.f32(0), std.saturate(footprint * 2 - 0.5), axis !== 1 && earthen);
    const FAR_SHARE = std.max(smoothing, cliff);
    const bumping = std.saturate(1.5 - footprint * 6);
    const nearMaterial = FAR_SHARE < 1;

    // The pattern of a block's face, a cell of it to a world cell; a grass cell's sides and a
    // trunk's ends have patterns of their own
    let uv = planeOf(at, axis);
    // Thin wood's pattern runs along it, centred across it, as its corners say
    if (!leafHere(kind) && corner.trunk.y > 0.5) uv = std.select(d.vec2f(uv.x - corner.trunk.x + 0.5, uv.y), d.vec2f(uv.y - corner.trunk.x + 0.5, uv.x), corner.trunk.y > 1.5);
    let layer = d.i32(kind);
    if (kind === Kind.ash || kind === Kind.glass || kind === Kind.basalt || kind === Kind.bedrock) layer = Kind.stone;
    if (kind === Kind.clay) layer = Kind.sand;
    if (kind === Kind.grass && axis !== 1) layer = 0;
    if (kind === Kind.wood && axis === 1) layer = SIDES;
    if (barky(kind)) layer = std.select(d.i32(Kind.wood), d.i32(Kind.bark), kind === Kind.palmBark);
    if (kind === Kind.frond) layer = Kind.fir;
    if (kind === Kind.spring) layer = Kind.stone;
    // A drain is a grate in a lamp's frame
    if (kind === Kind.drain) layer = Kind.lamp;
    // The ground's tops and its dirt's and gravel's sides are crisp texels; litter and moss show
    // the turf side's fringe over soil
    const crisp = (floored(kind) && (axis === 1 || kind >= Kind.coarse)) || (kind === Kind.grass && axis === 1);
    if (crisp) layer = CRISP + std.select(d.i32(kind) - Kind.podzol, d.i32(4), kind === Kind.grass);
    else if (floored(kind)) layer = 0;
    // Ground and leaves blend two turned, stretched readings of their pattern, so it never
    // repeats from block to block; turf sides, lamps and bark keep theirs to the cell. The
    // pattern is read with the gradients its place has across the pixel, taken here where every
    // pixel takes them
    const turned = rotated(uv);
    // At the mip bias TAA's resolve asks for, log2(drawn / shown) - 1, as gradients scaled by
    // 2 to that power; it changes little here, since the patterns fade before they shrink
    const across = std.dpdx(uv) * (resolved * 0.5);
    const down = std.dpdy(uv) * (resolved * 0.5);
    const spread = spreadOf(uv);
    const aligned = layer === 0 || kind === Kind.lamp || kind === Kind.drain || kind === Kind.wood || kind === Kind.bark || barky(kind);
    let pattern = d.vec4f();
    let detail = d.f32(1);
    let chipLight = d.f32(1);
    const drawnFace = bracken || (drawnArt && (kind === Kind.grass || kind === Kind.soil || kind === Kind.stone || kind === Kind.sand || kind === Kind.gravel || kind === Kind.coarse));
    let pigment = d.vec3f(1);
    let reference = d.vec3f(1);
    if (painted) {
      layer = std.select(ART_FACES.$[kind].y, ART_FACES.$[kind].x, axis === 1);
      if (!bracken && kind === Kind.grass && axis === 1 && ((corner.shade >>> DRY_AT) & DRY_MASK) === 0) layer = ART_GRASS;
      if (bracken) {
        const face = BRACKEN_FACES.$[kind];
        layer = std.select(std.select(face.y, face.x, direction === 2), face.z, direction === 3);
      }
      if (nearMaterial || bumping > 0 || kind === Kind.lamp || kind === Kind.drain) {
        let tile = LeafTile({ uv: d.vec2f(uv), x: d.vec2f(1, 0), y: d.vec2f(0, 1) });
        if (kind !== Kind.lamp && kind !== Kind.drain && !(bracken && kind === Kind.spring) && !(kind === Kind.wood && axis === 1)) {
          if (axis === 1 || (bracken && leafHere(kind))) tile = leafTileOf(at, uv, facing);
          else {
            // Strata stay level, bark stays upright and the turf fringe stays at the top.
            randf.seed3(std.floor(at - facing * 0.5));
            if (randf.sample() < 0.4 && !bracken) {
              if (kind === Kind.soil) layer = SOIL_POCKET;
              if (kind === Kind.stone) layer = STONE_SHELF;
            }
            const flip = std.select(d.f32(1), d.f32(-1), randf.sample() < 0.5);
            const shift = std.floor(d.vec2f(randf.sample(), randf.sample()) * texels) / texels;
            const lip = kind === Kind.grass || kind === Kind.moss || kind === Kind.podzol;
            tile = LeafTile({ uv: d.vec2f(uv.x * flip + shift.x, uv.y + std.select(shift.y, d.f32(0), lip)), x: d.vec2f(flip, 0), y: d.vec2f(0, 1) });
          }
        }
        let sampleAt = d.vec2f(tile.uv);
        if (reliefArt && !leafHere(kind) && kind !== Kind.glass && kind !== Kind.lamp && kind !== Kind.drain && spread < 0.045 && away < 32) {
          const visible = (1 - std.smoothstep(0.009, 0.045, spread)) * (1 - std.smoothstep(20, 32, away));
          const heightLayer = layer + layerCount;
          const eye = std.normalize(std.neg(corner.near));
          const sun = shading.towardsSun();
          const toward = planeOf(eye, axis);
          const ray = (tile.x * toward.x + tile.y * toward.y) * (0.058 * visible / std.max(0.42, std.dot(eye, facing)));
          // Intersect three slabs from the high chips down to the base, on a stable local grid.
          const cap = std.textureSampleLevel(patterns.$, pixelated.$, tile.uv + ray * 0.8, heightLayer, 0).x;
          const middle = std.textureSampleLevel(patterns.$, pixelated.$, tile.uv + ray * 0.42, heightLayer, 0).x;
          const rise = std.select(std.select(d.f32(0.1), d.f32(0.42), middle >= 0.4), d.f32(0.8), cap >= 0.79);
          sampleAt = tile.uv + ray * rise;
          const slope = planeOf(sun, axis);
          const lightWay = tile.x * slope.x + tile.y * slope.y;
          const height = std.textureSampleLevel(patterns.$, pixelated.$, sampleAt, heightLayer, 0).x;
          const ridge = std.textureSampleLevel(patterns.$, pixelated.$, sampleAt + lightWay * (1.2 / 32), heightLayer, 0).x;
          const occluded = std.saturate((ridge - height) * 2.2 - std.max(0.0, std.dot(sun, facing)) * 0.28);
          chipLight = 1 + (0.47 * (height - 0.42) - occluded * 0.55) * visible;
        }
        const du = tile.x * across.x + tile.y * across.y;
        const dv = tile.x * down.x + tile.y * down.y;
        if (drawnFace) {
          reference = colorOf(kind);
          const luma = d.vec3f(0.2126, 0.7152, 0.0722);
          if (bracken) {
            const paint = std.textureSampleGrad(patterns.$, smooth.$, sampleAt, layer, du, dv);
            pigment = d.vec3f(paint.xyz);
            detail = paint.w * 2;
            if (kind === Kind.grass && direction !== 2) {
              pattern.y = std.select(paint.w, d.f32(0), direction === 3);
              reference = std.mix(colorOf(Kind.soil), reference, pattern.y);
              if (axis !== 1) detail = std.dot(pigment, luma) / std.dot(reference, luma);
            }
            if (kind === Kind.lamp) pattern.y = std.select(paint.w, d.f32(0), direction === 3);
          } else {
            const slot = DRAWN_SLOTS.$[layer];
            pigment = std.textureSampleGrad(patterns.$, smooth.$, sampleAt, layerCount + slot, du, dv).xyz;
            if (kind === Kind.grass && axis !== 1) {
              pattern.y = std.textureSampleGrad(patterns.$, smooth.$, sampleAt, layerCount + drawnCount, du, dv).x;
              reference = std.mix(colorOf(Kind.soil), reference, pattern.y);
            }
            detail = std.dot(pigment, luma) / std.max(0.01, std.dot(reference, luma));
          }
        } else {
          pattern = std.textureSampleGrad(patterns.$, smooth.$, sampleAt, layer, du, dv);
          detail = pattern.x * 2;
        }
      }
    } else if (crisp && (nearMaterial || bumping > 0)) {
      // Each block's face turns, mirrors and shifts its texels its own way, as a leaf block's do
      const tile = leafTileOf(at, uv, facing);
      pattern = std.textureSampleGrad(patterns.$, smooth.$, tile.uv, layer, tile.x * across.x + tile.y * across.y, tile.x * down.x + tile.y * down.y);
      detail = pattern.x * 2;
    } else if (nearMaterial || bumping > 0 || kind === Kind.lamp || kind === Kind.drain) {
      pattern = std.textureSampleGrad(patterns.$, smooth.$, uv, layer, across, down);
      const loose =
        std.textureSampleGrad(patterns.$, smooth.$, uv * 0.43 + 0.31, layer, across * 0.43, down * 0.43).x +
        std.textureSampleGrad(patterns.$, smooth.$, turned * 0.71, layer, rotated(across) * 0.71, rotated(down) * 0.71).x;
      detail = std.select(loose, pattern.x * 2, aligned);
    }

    const dry = d.f32((corner.shade >>> DRY_AT) & DRY_MASK) / DRY_MASK;
    // A grove's crown colour, worked out once for the three places below that read it
    const square = std.floor(at.xz / GROVE);
    let crown = tonedTreeColorOf(kind, square);
    if (standing(kind)) crown = standColorOf(crown, stands.at(square), broadleafOf(kind));
    let color = d.vec3f();
    if (nearMaterial) {
      color = std.copy(crown);
      if (kind === Kind.stone) color = color * alpineToneOf(at.y, stratumOf(at.y, at.xz), std.max(cell, climb * 3));
      if ((corner.shade & GROUND) !== 0) {
        // A snowfield's look holds the ground under it, for the far land to lay its own snow over
        color = std.select(look.color, colorOf(Kind.snow), kind === Kind.snow);
        if (bracken && kind >= Kind.ash && kind <= Kind.basalt) color = colorOf(kind);
        if (kind === Kind.grass) {
          // Turf near the eye lies bare under the blades, darker in their shade where the lawn is
          // thick; out where they thin away it takes on the colour they gave the lawn
          const near = std.saturate((LAWN - away) / (LAWN * 0.4));
          const bare = color * (1 - 0.55 * near * std.saturate(clumpOf(std.floor(at.xz)) - 0.35));
          color = std.mix(bare, lawnOf(color, dry, at.xz, away), 1 - bladesAt(away) / FAR_BLADES);
        }
        // Where pebbles shrink away, the ground takes on their colour
        const strewn = strewnOf(kind, at.y, look.rock) * std.saturate((away / PEBBLES - 0.6) / 0.4);
        color = std.mix(color, pebbleOf(kind, look.color), strewn * COVER);
      } else if (kind === Kind.grass) {
        // A grass cell's sides show the soil under a fringe of its turf
        color = std.mix(colorOf(Kind.soil), turfOf(dry), pattern.y);
      } else if (!bracken && (kind === Kind.podzol || kind === Kind.moss)) {
        color = std.mix(colorOf(Kind.soil), colorOf(kind), pattern.y);
      }
      // A wood's banks darken with its floor
      if ((corner.shade & GROUND) === 0 && (kind === Kind.grass || kind === Kind.soil || kind === Kind.podzol || kind === Kind.moss)) {
        color = std.mix(color, FLOOR, std.saturate(look.canopy * 2.5) * 0.7);
      }
      if (!bracken && painted && kind === Kind.wood && axis === 1) color = d.vec3f(CUT_END);
      if (!bracken && kind === Kind.lamp) color = std.mix(colorOf(Kind.wood), color, pattern.y);
      if (!bracken && kind === Kind.drain) {
        // Bars across the frame's opening, four a cell each way
        const slot = std.fract(uv * 4);
        const open = std.select(d.f32(0), d.f32(1), slot.x > 0.3 && slot.y > 0.3);
        color = std.mix(color, d.vec3f(0.004), pattern.y * open);
      }
      if (kind === Kind.clay || (kind === Kind.stone && axis !== 1)) {
        // Rock lies in bands a few cells thick, each its own shade, red rock's from rust to pale,
        // evening out to their mean before a band is thinner than a few pixels
        randf.seed2(d.vec2f(std.floor(at.y / 3 - facing.y * 0.1), std.floor(at.x / 61 + at.z / 89)));
        const clay = kind === Kind.clay;
        const band = std.select(0.85 + 0.25 * randf.sample(), 0.6 + 0.65 * randf.sample(), clay);
        color *= std.mix(std.select(d.f32(0.975), 0.925, clay), band, kept(6, footprint * 3));
      }
      // A crown takes its grain from its painted leaves, not the pattern's
      const calm = std.select(d.f32(1), d.f32(0), leafHere(kind));
      // Crisp texels carry their own contrast and their second colour, both about their mean
      if (!drawnFace && painted && !crisp && (kind === Kind.soil || kind === Kind.stone || kind === Kind.sand)) {
        const grain = std.select(std.select(d.vec3f(1.10, 1.05, 0.92), d.vec3f(1.15, 1.09, 0.96), kind === Kind.stone), d.vec3f(1.08, 1.14, 1.24), kind === Kind.soil);
        color *= 1 + (grain - 1) * (pattern.z * 2 - 1);
      }
      if (crisp && !drawnFace) {
        const tint = std.select(d.i32(kind) - Kind.podzol, d.i32(4), kind === Kind.grass);
        color *= 1 + (CRISP_TINTS.$[tint] - 1) * (pattern.z * 2 - 1);
      }
      if (drawnFace) color *= pigment / reference;
      else color *= std.max(1 + (detail - 1) * (std.select(std.select(2.8, 2.2, aligned), d.f32(1), crisp || painted) * calm), 0.35);
      // Bedrock is charcoal in chunks of black and pale grey, half a cell, a quarter and an eighth
      // across, each size of them evening out before it is finer than a pixel on screen
      if (!painted && kind === Kind.bedrock) {
        const plane = std.dot(std.floor(at - facing * 0.5), std.abs(facing)) + d.f32(axis) * 1000;
        randf.seed3(d.vec3f(std.floor(uv * 2), plane));
        const coarse = randf.sample();
        randf.seed3(d.vec3f(std.floor(uv * 4), plane + 0.25));
        const middle = randf.sample();
        randf.seed3(d.vec3f(std.floor(uv * 8), plane + 0.5));
        const fine = std.mix(middle, middle * 0.6 + randf.sample() * 0.4, kept(0.25, footprint));
        const rock = std.mix(coarse, coarse * 0.5 + fine * 0.5, kept(0.5, footprint));
        // Charcoal over three fifths of it, black over a fifth and pale grey under one
        const tone = std.select(std.select(ROCK.charcoal, ROCK.pale, rock > 0.675), ROCK.black, rock < 0.35);
        color = std.mix(colorOf(Kind.bedrock), tone, kept(1, footprint));
        detail = 1 + (rock - 0.5) * 0.06;
      }
      // Each block of the volume and the finest ring differs a little in tone from the next
      randf.seed3(std.floor(at - facing * 0.5));
      color *= 1 + (randf.sample() - 0.5) * 0.08 * (1 - parent) * std.select(d.f32(0), d.f32(1), level === 0);
    }
    let farRelief = d.f32(0);
    if (FAR_SHARE > 0) {
      // Coarse far land's walls stay walls, so their strata draw no ledges of their own
      const strata = std.select(d.f32(1), smoothing, axis !== 1);
      const far = farLandOf(look, kind, dry, at, footprint, climb, away, cell * (1 + parent), canopyChange, strata);
      color = std.mix(color, far.color, FAR_SHARE);
      farRelief = far.relief * FAR_SHARE;
    }
    // Each ground block of every ring differs in tone from the next, near or far, until it
    // shrinks under a few pixels
    if (earthen) {
      randf.seed3(std.floor((at - facing * 0.5) / cell) + 0.37);
      color *= 1 + (randf.sample() - 0.5) * FACE_VARIATION * kept(cell, footprint) * (1 - parent);
    }

    if (reliefArt) color *= chipLight;
    if (hewn && !leafHere(kind) && kind !== Kind.glass && spread < 0.075 && away < 48) {
      // Both faces of an exposed corner round toward the same normal; touching blocks keep a fine joint.
      const q = std.fract(planeOf(at, axis));
      const edge = std.min(q, 1 - q);
      const dist = std.min(edge.x, edge.y);
      const sign = std.select(d.vec2f(-1), d.vec2f(1), std.ge(q, d.vec2f(0.5)));
      const u = std.select(d.vec3f(1, 0, 0), d.vec3f(0, 0, 1), axis === 0);
      const v = std.select(d.vec3f(0, -1, 0), d.vec3f(0, 0, 1), axis === 1);
      const side = std.select(v * sign.y, u * sign.x, edge.x < edge.y);
      const block = std.floor(at - facing * 0.5);
      randf.seed3(block + 14.5);
      const stain = randf.sample() - 0.5;
      const fade = (1 - std.smoothstep(0.025, 0.075, spread)) * (1 - std.smoothstep(31, 48, away));
      const loose = kind === Kind.sand || kind === Kind.snow;
      const cut = std.select(d.f32(1), d.f32(0.57), loose);
      color *= 1 + d.vec3f(0.46, 0.13, -0.30) * stain * fade * cut;
      const width = 0.060 + 0.022 * std.saturate(detail - 0.55);
      if (dist < width) {
        const neighbor = block + side;
        const shared = solidIn(0, cellUnder(0, neighbor.xz), d.i32(neighbor.y));
        const bevel = 1 - std.smoothstep(width * 0.48, width, dist);
        const crease = 1 - std.smoothstep(0.003, 0.017 + spread * 0.20, dist);
        const sun = shading.towardsSun();
        const roll = std.dot(side - facing, sun);
        const lip = std.select(0.19 + 0.70 * roll, 0.06 + 0.30 * roll, shared);
        color *= 1 + (bevel * lip - crease * std.select(0.12, 0.46, shared)) * fade * cut;
      }
    }
    if (printArt && !leafHere(kind) && spread < 0.035 && away < 45) {
      const q = std.fract(planeOf(at, axis));
      const edges = std.min(q, 1 - q);
      const distance = std.min(edges.x, edges.y);
      const width = 1 / 32;
      if (distance < width) {
        const u = std.select(d.vec3f(1, 0, 0), d.vec3f(0, 0, 1), axis === 0);
        const v = std.select(d.vec3f(0, -1, 0), d.vec3f(0, 0, 1), axis === 1);
        const out = std.select(v * std.sign(q.y - 0.5), u * std.sign(q.x - 0.5), edges.x < edges.y);
        const neighbor = std.floor(at - facing * 0.5) + out;
        if (!solidIn(0, cellUnder(0, neighbor.xz), d.i32(neighbor.y))) {
          const coverage = (1 - std.smoothstep(width * 0.46, width, distance)) * (1 - std.smoothstep(0.010, 0.035, spread));
          color = std.mix(color, color * d.vec3f(0.27, 0.34, 0.53), coverage * (1 - std.smoothstep(30, 45, away)));
        }
      }
    }
    if (strata && earthen && away < 530) {
      const ground = kind === Kind.grass || kind === Kind.moss || kind === Kind.podzol;
      const soil = kind === Kind.soil || kind === Kind.coarse || (ground && axis !== 1);
      const stone = kind === Kind.stone || kind === Kind.basalt || kind === Kind.clay || kind === Kind.gravel;
      if (soil || stone || kind === Kind.sand) {
        const depth = std.max(0, d.f32(heightOf(columnAt(d.u32(level), cellUnder(level, at.xz - facing.xz * 0.5)))) - at.y);
        // One section plane cuts all three faces. Beds fold and pinch along strike.
        const strike = std.dot(at.xz, d.vec2f(0.83, 0.55));
        const dip = std.dot(at.xz, d.vec2f(-0.081, 0.125));
        const warp = 0.55 * std.sin(strike * 0.23 + dip * 0.92) + 0.24 * std.sin(dip * 1.53);
        const section = d.vec2f(strike / 9.7, (at.y + dip + warp) / 3.8);
        const du = d.vec2f(std.dot(dx.xz, d.vec2f(0.83, 0.55)) / 9.7, (dx.y + std.dot(dx.xz, d.vec2f(-0.081, 0.125))) / 3.8);
        const dv = d.vec2f(std.dot(dy.xz, d.vec2f(0.83, 0.55)) / 9.7, (dy.y + std.dot(dy.xz, d.vec2f(-0.081, 0.125))) / 3.8);
        const bed = std.textureSampleGrad(patterns.$, smooth.$, section, layerCount, du, dv);
        let pigment = d.vec3f(1);
        if (stone) {
          pigment = std.mix(d.vec3f(0.66, 0.86, 1.02), d.vec3f(1.58, 0.85, 0.53), bed.x);
          pigment = std.mix(pigment, d.vec3f(1.73, 1.55, 1.23), bed.y) * (1 - 0.58 * bed.z);
          const broken = std.smoothstep(0.62, 1.21, detail);
          pigment = std.mix(d.vec3f(0.93, 0.95, 0.98), pigment, 0.41 + 0.59 * broken);
          if (kind === Kind.gravel) pigment = std.mix(d.vec3f(0.78, 0.87, 0.95), d.vec3f(1.43, 1.17, 0.89), std.saturate((detail - 0.73) * 1.8));
        } else if (soil) {
          const subsoil = std.smoothstep(0.32, 2.4, depth + warp * 0.4);
          pigment = std.mix(d.vec3f(0.72, 0.70, 0.67), d.vec3f(1.52, 0.78, 0.49), subsoil);
          pigment *= 0.88 + bed.y * 0.39 + bed.x * 0.36;
        } else pigment = std.mix(d.vec3f(1.03, 0.92, 0.72), d.vec3f(1.22, 1.11, 0.97), bed.y + bed.x * 0.46);
        if (ground) pigment = std.mix(pigment, d.vec3f(1), pattern.y);
        color *= std.mix(d.vec3f(1), pigment, 1 - std.smoothstep(260, 530, away));
      }
    }

    // Foliage: clumps of leaves about a cell across that bulge towards the light with hollows
    // between, and broader masses past them, each fading before it is finer than a pixel
    let bent = d.vec3f();
    // A crown near the eye shades by its place in the crown, as its faces say
    const crowned = leafHere(kind) && region <= 4;
    let height = d.f32(1);
    let thin = d.f32(0);
    // A broadleaf's leaf block is lit as its leaves
    let leafing = false;
    let albedo = d.vec3f();
    let leafWay = d.vec3f(0, 1, 0);
    let leafTop = d.f32(0);
    let leafCell = d.vec3f();
    if (leafHere(kind)) {
      if (crowned) {
        // The leaf tile, its pixels sharp where its holes are cut and its tones blended past, where
        // its closed holes show the crown's depth, deeper still on a face deeper in the crown
        let leafTone = std.pow(DEEPER, d.f32(depthOf(corner.shape, corner.shade, kind)));
        if (!bracken) {
          const tile = leafTileOf(at, uv, facing);
          const sharp = std.textureSampleLevel(patterns.$, pixelated.$, tile.uv, LEAF_LAYER, 0).x;
          const blended = std.textureSampleGrad(patterns.$, smooth.$, tile.uv, LEAF_LAYER, tile.x * across.x + tile.y * across.y, tile.x * down.x + tile.y * down.y).x;
          const closing = std.select(d.f32(1), closingAt(at, spread * shown.$.world), region === 0);
          leafTone *= std.mix(sharp, blended, closing) * (painted ? 2 : BRIGHTEST);
        }
        color *= leafTone;

        // Dark under the crown and deep in it, lit at its cap: the leaves under a face and over
        // it say how high up the crown the pixel lies
        const bits = corner.shade & 0xff;
        const under = d.f32(bits & 7);
        const over = d.f32((bits >>> 3) & 7);
        const sides = d.vec2f(d.f32((corner.shape & SIZE_MASK) + 1), d.f32(((corner.shape >>> 12) & SIZE_MASK) + 1));
        const upright = sidesOf(direction).x === 1;
        const up = std.select(corner.across.y, corner.across.x, upright);
        const tall = std.select(sides.y, sides.x, upright);
        height = (under + up) / (under + tall + over);
        if (axis === 1) height = std.select(under / (under + 1 + over), (under + 1) / (under + 1 + over), facing.y > 0);
        // A fir's plates catch less light at its cap than a broadleaf's crown, so a wood of them
        // stays deep green from above; a palm's fronds are thin, and light under them as over them
        const frond = kind === Kind.frond;
        const fir = kind === Kind.fir || frond;
        const cap = std.select(std.select(d.f32(1), std.select(d.f32(1.12), d.f32(1.04), fir), facing.y > 0.5), std.select(d.f32(0.7), d.f32(0.92), frond), facing.y < -0.5);
        const shaded = std.mix(std.select(d.f32(0.5), d.f32(0.8), frond), std.select(d.f32(1.2), d.f32(1.08), fir), std.smoothstep(0, 1, height)) * cap;
        color *= shaded;
        thin = std.saturate(1 - over / 2) * (0.3 + 0.7 * height);
        if (!fir) {
          // The crown's blocks, painted with the leaf tile and lit as its leaves
          leafing = true;
          albedo = foliage.leafColorOf(bracken ? crown * (pigment / reference) : crown, leafTone) * foliage.BLOCK.share;
          leafCell = std.floor(at - facing * 0.5) + 0.5;
          leafTop = (1 - height) * (under + tall + over);
        }
      } else {
        const near = std.saturate(2 - footprint * 2.5);
        const far = std.saturate(2 - footprint * 0.5) * (1 - smoothing * 0.5);
        const calm = d.f32(0.4);
        const fine = perlin2d.sampleWithGradient(uv * 1.1 + 7.7);
        const broad = perlin2d.sampleWithGradient(turned * 0.3 + 3.1);
        color *= std.max(0.88 + 0.45 * calm * fine.x * near + 0.4 * calm * broad.x * far, 0.4);
        color *= std.select(std.select(d.f32(1), d.f32(1.12), facing.y > 0.5), d.f32(0.55), facing.y < -0.5);
        const tilt = fine.yz * (0.4 * near * calm) + broad.yz * (0.4 * far * calm);
        const sideways = std.select(d.vec3f(1, 0, 0), d.vec3f(0, 0, 1), axis === 0);
        const up = std.select(d.vec3f(0, -1, 0), d.vec3f(0, 0, 1), axis === 1);
        bent = sideways * tilt.x + up * tilt.y;
      }
    }

    // A ring's roofed face is open at its corners, its byte holding its sky
    const roofed = flagged(corner.shape, kind, ROOF);
    const baked = roofed && region > 0;
    const shade = std.select(corner.shade, corner.shade | OPEN, baked);
    let t = std.saturate(corner.across);
    const pixelLight = 1 - std.smoothstep(0.013, 0.050, spread);
    let lightAt = d.vec3f(at);
    if (printArt) {
      t = std.mix(t, (std.floor(t * 32) + 0.5) / 32, pixelLight);
      const center = (std.floor(at * 32) + 0.5) / 32;
      lightAt += (center - at) * (1 - std.abs(facing)) * pixelLight;
    }
    let open =
      std.mix(
        std.mix(d.f32(shade & 3), d.f32((shade >>> 2) & 3), t.x),
        std.mix(d.f32((shade >>> 4) & 3), d.f32((shade >>> 6) & 3), t.x),
        t.y,
      ) / 3;
    // A sliding block stands where the coarser block stands, so it eases to that block's corner
    // shade, worked out here at the pixel: the coarser level darkens only a cell up its walls
    const slid = std.select(fadedOf(region, reach), d.f32(0), region >= SLIDING);
    if (slid > 0 && !woody(kind)) {
      open = std.mix(open, coarserShadeAt(level, direction, (at - facing * 0.5).xz, at), slid);
    }
    if (crowned) open = 1;
    const creased = std.mix(open, 0.8, smoothing);
    // The sky the volume's air sees, or out in the rings the open the land's look gives earth;
    // deep in a crown leaves darken by it
    let outside = std.select(1, look.open, earthen);
    if (baked) outside *= d.f32(corner.shade & 0xff) / 255;
    else if (roofed && fieldIn(at) < 1) outside *= skyUnder(d.u32(level), at + normal * 0.5);
    let sky = shelterAt(at + normal * 0.5, outside);
    // Under a canopy wood sees the shaded ground and sky its leaves see, so it keeps their shade
    const seen = foliage.groundSeen(sky);
    if (barky(kind)) sky = std.max(sky, SHELTERED * std.mix(0.35, 1, std.smoothstep(0.05, 0.35, shading.towardsSun().y)) * seen);
    if (crowned) color *= std.mix(0.7, 1, sky);
    const material = materials.matte(color * (0.78 + 0.22 * creased));
    // Up close the pattern stands out of the face a little, fading before its grain is finer than
    // a pixel; the roughness widens where the normal changes faster than a pixel can show
    const relief = (detail - 1) * BUMP * bumping * std.select(d.f32(1), d.f32(0), kind === Kind.lamp || leafHere(kind)) + farRelief;
    const shaded = std.normalize(bumped(dx, dy, normal, relief) - bent);
    const changing = (std.dot(std.dpdx(shaded), std.dpdx(shaded)) + std.dot(std.dpdy(shaded), std.dpdy(shaded))) * resolved * resolved;
    const rough = std.mix(roughnessOf(kind), 0.9, smoothing);
    material.roughness = std.sqrt(std.min(rough * rough + std.min(changing * 0.5, 0.18), 1));
    material.occlusion = (0.22 + 0.78 * creased * creased) * sky;
    if (kind === Kind.lamp) material.emission = d.vec3f(1.1, 0.48, 0.12) * (0.1 + pattern.y);
    let lit = d.vec3f();
    let leafSky = d.f32(1);
    if (leafing) {
      const place = foliage.placeOf(at, height, sky);
      leafSky = place.y;
      leafWay = foliage.crownWayAt(at, corner.trunk, facing, place.x);
      lit = foliage.leafLit(albedo, at, leafWay, foliage.sunOf(at, leafCell, facing, leafTop), place.y);
    } else {
      lit = shading.shade(material, shading.pointAt(lightAt, shaded));
      if (printArt && !leafHere(kind)) {
        const luma = d.vec3f(0.213, 0.715, 0.072);
        const gain = std.dot(lit, luma) / std.max(0.001, std.dot(material.color, luma));
        const root = std.sqrt(std.max(gain, 0.001));
        const plate = std.max(0.09, std.floor(root * 5 + 0.5) / 5);
        lit *= std.mix(d.f32(1), plate * plate / std.max(gain, 0.001), pixelLight * 0.73);
      }
      // Far woods stand as block crowns over their meadow and their raised columns' tops
      const column = leafHere(kind);
      if (region >= CROWNS.from && axis === 1 && facing.y > 0 && smoothing < 1 && (column || (kind === Kind.grass && look.canopy > 0.04))) {
        const size = cell * 0.5;
        const canopy = std.select(look.canopy, d.f32(1), column);
        const met = crownMet(at, std.normalize(std.neg(corner.near)), size, canopy);
        const c = (met.cell + 0.5) * size;
        randf.seed2(c * 0.731 + 0.17);
        const own = randf.sample();
        randf.seed2(std.floor((c + size * 1.5) / (size * 4)) + 41.7);
        const broad = std.saturate(randf.sample() * 1.6 - 0.3 - 1.3 * std.smoothstep(CANOPY.conifers[0], CANOPY.conifers[1], at.y));
        const leaves = std.select(std.mix(colorOf(Kind.fir), colorOf(Kind.leaf), broad), crown, column) * (0.8 + 0.35 * own) * (0.85 + 0.1 * met.step);
        const floor = std.select(std.mix(material.color, FLOOR, 0.5 * std.saturate(canopy * 2)), leaves * 0.45, column);
        const wall = met.normal.y < 0.5;
        const tone = std.select(std.select(leaves, floor, met.step === 0), leaves * 0.9, wall);
        const occlusion = std.select(std.select(0.6 + 0.13 * met.step, std.mix(1, 0.45, std.saturate(canopy * 2)), met.step === 0), d.f32(0.55), wall) * material.occlusion;
        const crowns = crownLit(tone, material.roughness, occlusion, at, met.normal, crownShadowOf(met, size, canopy));
        // Crowns fade before they are two pixels across, the way the eye sees them least foreshortened
        const across = std.min(std.length(dx), std.length(dy)) * resolved;
        lit = std.mix(lit, crowns, std.saturate((size / across) * 0.5 - 1) * (1 - smoothing));
      }
    }
    // Bedrock stays grey in the sky's blue light, and shows its chunks however little light
    // reaches it, at the foot of a shaft as at a crater's floor
    if (kind === Kind.bedrock) lit = std.max(std.mix(lit, d.vec3f(std.dot(lit, d.vec3f(0.2126, 0.7152, 0.0722))), 0.85), material.color * ROCK.least);
    // Wood takes the crown's bounce on its tops as on its sides, or a shaded top keeps only the
    // blue sky, and on its undersides no stronger, so a limb's steps never read as bands
    if (barky(kind)) lit += foliage.groundLight(material.color, d.vec3f(1, std.min(shaded.y, 0), 0)) * (1 + std.min(shaded.y, 0) * 0.5) * seen;
    if (kind === Kind.frond) lit += foliage.groundLight(material.color, shaded) * (1 + std.min(shaded.y, 0) * 0.5);
    if (leafing && grownLeaf(corner.shape)) lit += foliage.groundLight(albedo, leafWay) * foliage.groundSeen(leafSky);
    if (crowned && !leafing) {
      // A low sun behind a crown glows through its thin upper edges towards the eye
      const sun = shading.towardsSun();
      const behind = std.pow(std.saturate(std.dot(std.normalize(corner.near), sun)), 8);
      if (behind * thin > 0.03) {
        const air = shading.settings();
        const through = shading.sunShare(shading.pointAt(at + sun * 2.5, sun));
        lit += air.sunColor * (air.sunIntensity * through * behind * thin * GLOW) * color;
      }
    }
    if (shown.$.levels === 1) {
      const toward = std.max(0.35, std.dot(facing, std.normalize(d.vec3f(0.4, 0.8, 0.45))));
      lit = TINTS.$[region] * ((0.2 + 0.8 * open) * toward);
    }
    return Seen({ color: d.vec4f(lit, d.f32(KEPT + level)) });
  };

  /**
   * Whether a pixel drops where `out` of the face fades out and `1 - into` has yet to fade in, by
   * one threshold per pixel that every pair of levels shares, and that moves on each frame TAA
   * takes so its history blends the pair. It is drawn from the pixel and the frame as integers,
   * so the pass that lays a fade's depth and the pass that shades it drop the same pixels. With
   * `levels` at 2 the finer level fills each band alone, at 3 the coarser.
   */
  const dropped = (corner: d.Infer<typeof Corner>, out: number, into: number) => {
    'use gpu';
    const pattern = patternAt(corner.position.xy);
    return pattern < shownFade(out) || pattern >= shownFade(into);
  };
  /** A fade as the `levels` view shows it. */
  const shownFade = (fade: number) => {
    'use gpu';
    if (shown.$.levels === 2) return std.select(d.f32(0), 1, fade >= 1);
    if (shown.$.levels === 3) return std.select(d.f32(0), 1, fade > 0);
    return fade;
  };
  /** The threshold a pixel's fades share on this frame. */
  const patternAt = (pixel: d.v2f) => {
    'use gpu';
    randf.seed3(d.vec3f(std.floor(pixel), d.f32(shown.$.frame)));
    return randf.sample();
  };
  /** How far ahead of the eye a depth lies. */
  const aheadOf = (depth: number) => {
    'use gpu';
    return shown.$.depths.y / (shown.$.depths.x - depth);
  };
  /** The point along a pixel's ray `ahead` of the eye. */
  const alongRay = (pixel: d.v2f, ahead: number) => {
    'use gpu';
    const view = cameras.current.$;
    const across = (pixel / shown.$.drawn) * 2 - 1;
    const ray = cameras.rayOf(view, d.vec2f(across.x, -across.y));
    return view.position + ray.direction * (ahead / std.dot(ray.direction, cameras.forwardOf(view)));
  };
  /**
   * Where a pixel fades from, at the depth `own` of what it draws and `nearer` of the nearest
   * fading land: that land's point along its ray, or its own. It reads only the pixel's place and depth, which every pass draws
   * alike, so the passes that lay a fade's depth and shade it drop the same pixels.
   */
  const anchorAt = (pixel: d.v2f, own: number, nearer: number) => {
    'use gpu';
    const ahead = aheadOf(own);
    const nearest = aheadOf(nearer);
    return alongRay(pixel, std.select(ahead, nearest, std.abs(nearest - ahead) <= ahead * APART));
  };
  /**
   * How far `level` has faded at a pixel drawing at depth `own`, from its anchor `from`. Past where
   * the level's faces are culled no face of it draws the pixel, so there it has faded wholly,
   * whatever the anchor says.
   */
  const fadedAt = (level: number, from: d.v3f, pixel: d.v2f, own: number) => {
    'use gpu';
    return std.select(fadeOf(level, reachFrom(from)), 1, fadeOf(level, reachFrom(alongRay(pixel, aheadOf(own)))) >= 1);
  };
  const fadingFrom = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return anchorAt(corner.position.xy, corner.position.z, std.textureLoad(Nearest.$.nearest, d.vec2i(corner.position.xy), 0));
  };
  /**
   * The levels whose rings may keep the land a pixel draws at depth `land`, with `nearer` the
   * nearest depth the fades laid there, from the anchor its fades take: the finer and the coarser,
   * one level twice outside a band. The far water draws both there, so whichever the land keeps,
   * the water over its bed is drawn.
   */
  const levelsAt = (pixel: d.v2f, land: number, nearer: number) => {
    'use gpu';
    const from = anchorAt(pixel, land, nearer);
    let octave = d.i32(std.floor(std.log2(std.max(reachFrom(from), 1) / FADE)));
    // Land a third further than its anchor may lie past where the next level's faces are culled
    if (fadeOf(octave + 1, reachFrom(alongRay(pixel, aheadOf(land)))) >= 1) octave += 1;
    if (octave < 0) return d.vec2i(0, 0);
    if (octave >= LEVELS - 1) return d.vec2i(LEVELS - 1, LEVELS - 1);
    const faded = shownFade(fadedAt(octave, from, pixel, land));
    return d.vec2i(octave + std.select(d.i32(0), 1, faded >= 1), octave + std.select(d.i32(0), 1, faded > 0));
  };
  const handing = (reach: number) => {
    'use gpu';
    return std.saturate((reach - HANDOVER[0]) / (HANDOVER[1] - HANDOVER[0]));
  };

  /** How far the volume's pixel has given way to level 0's ring, as `dropped` takes it: out and into. */
  const volumeFade = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return d.vec2f(handing(handReachFrom(fadingFrom(corner))), 1);
  };
  /** Whether the volume's pixel has given way to level 0's ring, over the hand-over band. */
  const volumeDropped = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const fade = volumeFade(corner);
    return dropped(corner, fade.x, fade.y);
  };

  /**
   * The volume's corners, of the faces nearer than the hand-over or of those in and past it. A
   * face the drawing leaves out is dropped before its corners are placed.
   */
  const volumeAt = (band: boolean) => (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const face = listed.$[volumeFace(vertexIndex, instanceIndex)];
    const least = d.vec3i(face.x, d.i32(face.shade >>> HEIGHT_AT), face.z);
    const reach = handReachFrom(d.vec3f(least) + 0.5);
    // A face behind leaves shows only through their holes, which have closed past `CUT`
    const kind = (face.shade >>> KIND_AT) & 0x1f;
    const behind = depthOf(face.shape, face.shade, kind) > 0 && reach >= CUT[1] + 1;
    if (face.shape === PAST || behind || std.select(reach >= HANDOVER[0], reach < HANDOVER[0] - 2, band)) return nowhere();
    return at(vertexIndex, instanceIndex);
  };

  /** Whether level 0's map holds the four columns `groundUnder` reads round `xz`. */
  const groundHeld = (xz: d.v2f) => {
    'use gpu';
    const cell = d.vec2i(std.floor(xz - 0.5)) - d.vec2i(where.$.levels[0].xy);
    return std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(SPAN - 1)));
  };
  /** The generated ground's height under `xz`, read smoothly between the columns' middles of level 0's map. */
  const groundUnder = (xz: d.v2f) => {
    'use gpu';
    const corner = std.floor(xz - 0.5);
    const t = xz - 0.5 - corner;
    const cell = d.vec2i(corner) - d.vec2i(where.$.levels[0].xy);
    const a = d.f32(heightOf(columnAt(0, cell)));
    const b = d.f32(heightOf(columnAt(0, cell + d.vec2i(1, 0))));
    const c = d.f32(heightOf(columnAt(0, cell + d.vec2i(0, 1))));
    const e = d.f32(heightOf(columnAt(0, cell + d.vec2i(1, 1))));
    return std.mix(std.mix(a, b, t.x), std.mix(c, e, t.x), t.y);
  };

  /**
   * A corner of the recipes' thin wood: a run under a cell thick is a box of six faces, open at
   * every corner and lit as the volume's wood, drawn as far as the volume hands over. Sunken stems
   * follow the ground down where it falls away from the trunk.
   */
  const twigCorner = (vertexIndex: number, foot: d.v3f, low: d.v3f, high: d.v3f, thin: boolean, kind: number) => {
    'use gpu';
    const direction = d.u32(std.intdiv(vertexIndex, 6));
    const along = sidesOf(direction);
    const uv = cornerOf(vertexIndex);
    const size = high - low;
    const out = d.vec3f(AXES.$[axisOf(direction)]);
    const wayX = d.vec3f(AXES.$[along.x]);
    const wayY = d.vec3f(AXES.$[along.y]);
    const lift = std.select(std.dot(out, size), d.f32(0), (direction & 1) === 1);
    let world = foot + low + out * lift + wayX * (uv.x * std.dot(wayX, size)) + wayY * (uv.y * std.dot(wayY, size));
    // Each corner follows the ground under it, so the plates' tops slope with it and meet
    // unstepped; past level 0's map the root keeps its own shape
    if (thin && low.y < -1 && groundHeld(world.xz) && groundHeld(foot.xz + 0.5)) world = world + d.vec3f(0, std.min(groundUnder(world.xz) - groundUnder(foot.xz + 0.5), 0), 0);
    let position = cameras.current.$.viewProjection * d.vec4f(world, 1);
    if (!thin) position = d.vec4f(2, 2, 2, 1);
    // Thin wood lays its bark centred across it, and along it where it runs twice as long one way
    // on the face, so the pattern's edges, a cell's sides, never cross its face
    const middle = planeOf(foot + (low + high) * 0.5, axisOf(direction));
    const extent = std.abs(planeOf(size, axisOf(direction)));
    const grain = std.select(d.vec2f(middle.x, 1), d.vec2f(middle.y, 2), extent.x > extent.y * 2);
    return Corner({
      position,
      near: world - cameras.current.$.position,
      across: uv,
      shape: direction << DIRECTION_SHIFT,
      shade: OPEN | (kind << KIND_AT) | (d.u32(std.max(world.y, 0)) << HEIGHT_AT),
      trunk: std.select(d.vec2f(), grain, !leafy(kind)),
    });
  };
  const twigAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const run = recipes.table.$.runs[instanceIndex];
    const template = recipes.table.$.templates[run.tree];
    const foot = d.vec3f(recipes.table.$.trees[run.tree].foot);
    // Thin wood as far as the finest ring reaches; past it the coarser rings draw it a cell across
    const held = foot.xz - d.vec2f(where.$.levels[0].xy);
    // A template's wood that carries a mass comes first; a palm's fronds are its leaves
    const carried = instanceIndex - template.runs.x < template.boxed || run.kind === Kind.frond || shown.$.twigs !== 0;
    const thin = run.radius < recipesOf.FULL && carried && std.all(std.ge(held, d.vec2f())) && std.all(std.lt(held, d.vec2f(SPAN)));
    return twigCorner(vertexIndex, foot, run.low, run.high, thin, run.kind);
  };
  /** A corner of the thin wood of the world's recipe trees the volume reaches, turned as each tree turns its template. */
  /** Whether the eye stands near enough the land for the world trees' thin wood to show. */
  let twigged = true;
  const woodTwigAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const t = woodOf(instanceIndex);
    const wood = woodsRead.$.nearTrees[t];
    const word = d.u32(wood.w);
    const template = recipes.table.$.templates[word & 0xff];
    const index = instanceIndex - woodsRead.$.nearFirst[t];
    const run = recipes.table.$.runs[template.runs.x + index];
    const turned = recipes.turnedBounds(run.low, run.high, (word >>> 8) & 7);
    const foot = d.vec3f(wood.xyz);
    const middle = foot + (turned.low + turned.high) * 0.5;
    randf.seed3(std.floor(middle * 4));
    const gone = std.mix(TWIGS_FADE[0], TWIGS_FADE[1], randf.sample());
    const eye = cameras.current.$.position;
    const away = d.vec3f(middle.x - eye.x, std.max(eye.y - middle.y, 0), middle.z - eye.z);
    const shown = ((word >>> 11) & 0x1f) === Kind.frond || index < template.boxed || std.length(away) < gone;
    return twigCorner(vertexIndex, foot, turned.low, turned.high, run.radius < recipesOf.FULL && shown, run.kind);
  };

  /**
   * How far a ring's pixel has faded out towards the coarser level and in from the finer one, or
   * from the volume, as `dropped` takes it.
   */
  const ringFade = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const region = d.i32(regionOf(corner.shade));
    const from = fadingFrom(corner);
    const out = std.select(d.f32(0), fadedAt(region - 1, from, corner.position.xy, corner.position.z), region < REGIONS - 1);
    const into = std.select(handing(handReachFrom(from)), fadedAt(std.max(region - 2, 0), from, corner.position.xy, corner.position.z), region > 1);
    return d.vec2f(out, into);
  };
  /** Whether a ring's pixel drops as its level fades; TAA blends the two levels into one picture. */
  const ringDropped = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const fade = ringFade(corner);
    return dropped(corner, fade.x, fade.y);
  };
  /** Whether a pixel lies where its land fades, from its fade's out and into. */
  const fadingIn = (fade: d.v2f) => {
    'use gpu';
    return fade.x < 1 && fade.y > 0 && (fade.x > 0 || fade.y < 1);
  };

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
    const foot = d.i32(face.shade >>> HEIGHT_AT);
    const held = region > 1 || (foot >= where.$.floor && foot + upOf(face.shape) <= where.$.floor + STOREYS);
    return held && std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(side)));
  };
  /**
   * The near rings' faces that cast into one layer of the sun's shadow, listed again before each
   * layer draws: a layer holds a small part of the rings, and every face drawn runs its corners.
   */
  const castersIn = liveLists.create(root, { capacity: STARTS[CASTING]! - STARTS[1]!, label: 'casters in layer' });
  /** Draws the listed casters in runs, as the rings' faces in view draw. */
  const castDraw = root.createBuffer(d.arrayOf(d.u32, 5), [CHUNK * 6, 0, 0, 0, 0]).$usage('storage', 'indirect');
  const castRuns = castDraw.as('mutable');
  const castSlots = castersIn.slots.as('mutable');
  const countCasters = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const count = std.min(castersIn.count(0), castersIn.capacity);
      const runs = std.intdiv(count + CHUNK - 1, CHUNK);
      if (id.x === 0) castRuns.$[1] = runs;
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
    let region = d.u32(1);
    while (region < CASTING - 1 && index >= STARTS_AT.$[region + 1]) region++;
    const local = index - STARTS_AT.$[region];
    if ((local & (PAGE - 1)) >= pages.$.fills[PAGES_FROM.$[region] + (local >>> 6)] || castsFiner(index, d.i32(region))) return d.vec4f(0, 0, 0, -1);
    const box = boxOf(index);
    return d.vec4f(box.low + box.extent * 0.5, std.length(box.extent) * 0.5 + box.cell * TURNS);
  };
  const castAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    return listedCorner(castersIn.slot(0, instanceIndex * CHUNK + (vertexIndex >>> 2)), vertexIndex);
  };

  /**
   * A drawing of the rings' faces in view of `group`, as three pipelines from its one definition:
   * two draw the faces away from stretches and lakes with `RICH` false, their leaves apart from
   * the rest, and the third the faces near them.
   */
  const classed = <P>(drawing: Omit<passes.Drawing<typeof Corner, P>, 'draw' | 'inject'>, group: number): passes.Compound<P, d.Infer<typeof Corner>> => ({
    build(into) {
      const drawn = (
        [
          [false, true, false],
          [false, true, true],
          [true, false, false],
        ] as const
      ).map(([full, split, leaves]) =>
        into.add({
          ...drawing,
          inject: () => (cfg: Configurable) => cfg.with(RICH, full).with(SPLIT, split).with(LEAFY, leaves),
          indices: chunkIndices,
          draw: (pass: TgpuRenderCommands) => pass.drawIndexedIndirect(viewDraws, (group + (full ? RICHER : 0) + (leaves ? LEAVES : 0)) * 20),
        } as passes.Drawing<typeof Corner, P>),
      );
      return {
        draw(pass) {
          for (const one of drawn) one.draw(pass);
        },
        initAsync: async () => {
          await Promise.all(drawn.map((one) => one.initAsync()));
        },
        destroy() {
          for (const one of drawn) one.destroy();
        },
      };
    },
  });
  const primitive = { cullMode: 'back' } as const;
  /** Whether a face is a tree's: its wood or its leaves. */
  const treeFace = (shade: number) => {
    'use gpu';
    const kind = (shade >>> KIND_AT) & 0x1f;
    return leafy(kind) || woody(kind);
  };
  /** The coverage test's mark for a fragment of `region`: 1 in the channel of its place among each four. */
  const markOf = (region: number) => {
    'use gpu';
    const place = region % 4;
    return d.vec4f(std.select(d.f32(0), d.f32(1), place === 0), std.select(d.f32(0), d.f32(1), place === 1), std.select(d.f32(0), d.f32(1), place === 2), std.select(d.f32(0), d.f32(1), place === 3));
  };
  const volumeGeometry = { Vertex: Corner, primitive, indices: chunkIndices, draw: (pass: TgpuRenderCommands) => pass.drawIndexedIndirect(volumeRuns, 0) };
  const handoverGeometry = { ...volumeGeometry, at: volumeAt(true), invariant: true, inject: plainly };
  const fadingGeometry = { Vertex: Corner, at: fadingAt, invariant: true, primitive };
  const benchWood = {
    Vertex: Corner,
    at: twigAt,
    primitive,
    draw: (pass: TgpuRenderCommands) => {
      if (recipes.runCount) pass.draw(36, recipes.runCount);
    },
  };
  const worldWood = {
    Vertex: Corner,
    at: woodTwigAt,
    primitive,
    draw: (pass: TgpuRenderCommands) => {
      if (twigged) pass.drawIndirect(twigDraws);
    },
  };

  draws.write(
    Array.from({ length: REGIONS }, (_, region) => ({
      vertexCount: 0,
      instanceCount: 1,
      firstVertex: STARTS[region]! * 6,
      firstInstance: 0,
      lost: 0,
    })),
  );

  return {
    /** How many faces each region held when its list was last read back. */
    get counts() {
      const words = counted.latest;
      return Array.from({ length: REGIONS }, (_, region) => (words?.[(region * DRAW) / 4] ?? 0) / 6);
    },
    /** How many faces each region lost to its capacity when its list was last read back. */
    get lost() {
      const words = counted.latest;
      return Array.from({ length: REGIONS }, (_, region) => words?.[(region * DRAW) / 4 + 4] ?? 0);
    },
    /**
     * Every region's faces from where `STARTS` says, for tests that read what was listed: the
     * volume's as many as `counts` read, a ring's in pages of `PAGE` from `PAGES_OF`, each holding
     * as many as its fill in `pages`.
     */
    list,
    /** The rings' free pages, 16 words, then their stack and each page's fill, a word a page. */
    pages: pagesBuffer,
    waterAt,
    /** The volume's faces near the eye. */
    /**
     * The volume's faces near the eye in depth alone, their leaves' holes cut, for `drawing` to
     * shade only the face each pixel keeps.
     */
    depth: passes.drawing({
      label: 'faces depth',
      ...volumeGeometry,
      at: volumeAt(false),
      cutout: holeIn,
      invariant: true,
      inject: plainly,
    }),
    drawing: passes.drawing({
      label: 'faces',
      ...volumeGeometry,
      at: volumeAt(false),
      pixelOf,
      color: passes.shaded,
      invariant: true,
      inject: plainly,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
    }),
    /** The recipes' thin wood near the eye, as the volume's wood. */
    twigs: passes.drawing({
      label: 'twigs',
      ...benchWood,
      pixelOf,
      color: passes.shaded,
      inject: plainly,
    }),
    /** The world's recipe trees' thin wood where the volume reaches them. */
    woodTwigs: passes.drawing({
      label: 'wood twigs',
      ...worldWood,
      pixelOf,
      color: passes.shaded,
      inject: plainly,
    }),
    /** The world's recipe trees the volume reaches. */
    woods: { read: woodsRead },
    /** The nearest depth of the land where levels fade, which the passes that fade read. */
    nearest: laid,
    levelsAt,
    /** The faces where levels fade, as depth alone and whole, laying that nearest depth. */
    nearestDepth: [
      passes.drawing({
        label: 'nearest handover depth',
        ...handoverGeometry,
      }),
      classed(
        {
          label: 'nearest fading depth',
          ...fadingGeometry,
        },
        FADES,
      ),
    ] as const,
    /**
     * The volume's faces out where it gives way to level 0's ring, as the rings' fading faces
     * draw: their depth, then their colour where it stands.
     */
    handoverDepth: passes.drawing({
      label: 'handover depth',
      ...handoverGeometry,
      cutout: volumeDropped,
    }),
    handover: passes.drawing({
      label: 'handover',
      ...handoverGeometry,
      cutout: volumeDropped,
      pixelOf,
      color: passes.shaded,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
    }),
    /** The rings' faces in view that stand clear of where their levels fade. */
    rings: classed(
      {
        label: 'rings',
        Vertex: Corner,
        at: clearAt,
        pixelOf,
        color: passes.shaded,
        invariant: true,
        primitive,
      },
      CLEAR,
    ),
    /**
     * The rings' faces in view where their levels fade from each into the next, in two drawings:
     * first the depth of the pixels each keeps, then their colour where that depth stands, so no
     * pixel behind nearer land is shaded, as it would be behind faces that drop pixels. The colour
     * pass drops nothing itself: `equal` passes only the kept depth, and `PUSH` keeps two levels'
     * level land from sharing it.
     */
    fadingDepth: classed(
      {
        label: 'fading ring depth',
        ...fadingGeometry,
        cutout: ringDropped,
      },
      FADES,
    ),
    fading: classed(
      {
        label: 'fading rings',
        ...fadingGeometry,
        pixelOf,
        color: passes.shaded,
        depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
      },
      FADES,
    ),
    /**
     * For the coverage test, drawn after the scene over its depth. `nearest` keeps, as the largest
     * `1 / distance`, the fading land at or behind each pixel's depth in red and the part of it a
     * level keeps in green, and of that, the trees' faces in blue and alpha; `counted` marks, in the channel of its region's place among each four,
     * each region whose fading fragment passes `equal` there, as the colour passes draw them, so a
     * pixel two regions shade has two channels marked and one region's faces meeting have one.
     */
    coverage: {
      nearest: [
        classed(
          {
            label: 'coverage, nearest fading rings',
            ...fadingGeometry,
            pixelOf: (corner: d.Infer<typeof Corner>) => {
              'use gpu';
              const near = std.select(d.f32(0), 1 / std.length(corner.near), fadingIn(ringFade(corner)));
              const kept = std.select(d.f32(0), near, !ringDropped(corner));
              const tree = treeFace(corner.shade);
              return Seen({ color: d.vec4f(near, kept, std.select(d.f32(0), near, tree), std.select(d.f32(0), kept, tree)) });
            },
            color: passes.shaded,
            blend: { color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' }, alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' } },
            depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
          },
          FADES,
        ),
        passes.drawing({
          label: 'coverage, nearest hand-over',
          ...handoverGeometry,
          pixelOf: (corner: d.Infer<typeof Corner>) => {
            'use gpu';
            const near = std.select(d.f32(0), 1 / std.length(corner.near), fadingIn(volumeFade(corner)));
            const kept = std.select(d.f32(0), near, !volumeDropped(corner));
            const tree = treeFace(corner.shade);
            return Seen({ color: d.vec4f(near, kept, std.select(d.f32(0), near, tree), std.select(d.f32(0), kept, tree)) });
          },
          color: passes.shaded,
          blend: { color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' }, alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' } },
          depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
        }),
      ] as const,
      counted: [
        classed(
          {
            label: 'coverage, fading rings drawn',
            ...fadingGeometry,
            pixelOf: (corner: d.Infer<typeof Corner>) => {
              'use gpu';
              return Seen({ color: markOf(regionOf(corner.shade)) });
            },
            color: passes.shaded,
            blend: { color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' }, alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' } },
            depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
          },
          FADES,
        ),
        passes.drawing({
          label: 'coverage, hand-over drawn',
          ...handoverGeometry,
          cutout: volumeDropped,
          pixelOf: () => {
            'use gpu';
            return Seen({ color: markOf(0) });
          },
          color: passes.shaded,
          blend: { color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' }, alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' } },
          depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
        }),
      ] as const,
    },
    /** The near regions alone, for the sun's shadow: the volume's, through its leaves' holes, and the rings'. */
    casters: [
      passes.drawing({
        label: 'volume shadows',
        ...volumeGeometry,
        at,
        cutout: castHoleIn,
      }),
      passes.drawing({
        label: 'face shadows',
        Vertex: Corner,
        at: castAt,
        primitive,
        indices: chunkIndices,
        draw: (pass: TgpuRenderCommands) => pass.drawIndexedIndirect(castDraw, 0),
      }),
    ] as const,
    /**
     * The near rings' casters, which a layer of the sun's shadow lists before it draws `casters`:
     * a kernel of `lanes` a workgroup over `rows` tests each row's sphere from `bounds`, below 0 for
     * one that casts nothing, and its `side`'s normal, calls `list` once in every invocation, with
     * group 0 for a row that casts into the layer and 1 for one that doesn't, and `finish` records after it.
     */
    casting: {
      list: castersIn.list,
      lanes: castersIn.workgroupSize,
      rows: castersIn.capacity,
      bounds: castBounds,
      side: (row: number) => {
        'use gpu';
        return sideOf(STARTS[1]! + row);
      },
      finish(pass: TgpuComputePass) {
        castersIn.finish(pass);
        countCasters.with(pass).dispatchWorkgroups(CHUNK / 64);
      },
    },
    twigCaster: passes.drawing({
      label: 'twig shadows',
      ...benchWood,
    }),
    woodTwigCaster: passes.drawing({
      label: 'wood twig shadows',
      ...worldWood,
    }),

    /** Whether the lays list the faces over the land they laid again, which a probe of stale faces switches off. */
    invalidates,

    /**
     * Lists the faces of the regions `regions` has a bit for, after the terrain's own passes, and
     * every frame the rings' faces in view, leaving out a ring the eye at `x, y, z` stands higher
     * over than where it has faded out, over all its land that could be that near. The tiles near
     * stretches and lakes are marked again where a ring's maps or water words changed, as `wet`
     * has a bit for each ring whose water changed. A ring lists again the tiles about the cells
     * `laid` names, the terrain's `touched`.
     */
    record(frame: Frame, regions: number, scrolled: number, wet: number, x: number, y: number, z: number, laid?: ArrayLike<number>) {
      // A ring that only scrolled lists again only the tiles whose columns its level did not keep
      const scrolledRings = (scrolled << 1) & regions & ~1;
      let partial = scrolledRings;
      // A ring not listed again whole lists again the tiles about the cells the lays laid land
      // over; a finer ring's hidden sides read its parent's tops
      const whole = regions & ~partial;
      let touched = 0;
      for (let level = LEVELS - 1; level >= 0; level--) {
        const rect = touchedRects[level]!;
        rect.x = rect.y = SPAN;
        rect.z = rect.w = 0;
        const take = (x0: number, z0: number, x1: number, z1: number) => {
          if (x0 >= x1 || z0 >= z1) return;
          [rect.x, rect.y, rect.z, rect.w] = [Math.min(rect.x, x0), Math.min(rect.y, z0), Math.max(rect.z, x1), Math.max(rect.w, z1)];
        };
        if (laid && invalidates.land) take(laid[level * 4]!, laid[level * 4 + 1]!, laid[level * 4 + 2]!, laid[level * 4 + 3]!);
        const parent = touchedRects[level + 1];
        if (parent && level < SMOOTH - 2 && parent.x < parent.z) {
          // The parent's cells in this level's, whose map starts elsewhere
          const [finer, coarser] = [terrain.origins[level]!, terrain.origins[level + 1]!];
          const [ox, oz] = [(coarser.x - finer.x) >> level, (coarser.y - finer.y) >> level];
          take(parent.x * 2 + ox - 2, parent.y * 2 + oz - 2, parent.z * 2 + ox + 2, parent.w * 2 + oz + 2);
        }
        if (rect.x < rect.z && rect.y < rect.w) touched |= 1 << (level + 1);
        else rect.x = rect.y = rect.z = rect.w = 0;
      }
      touched &= ~whole;
      regions |= touched;
      partial |= touched;
      if (regions !== 0) {
        stale.write(regions | (partial << 16));
        touches.write({ rects: touchedRects, scrolled: scrolledRings >> 1 });
      }
      const land = terrain.landAt(x, z);
      twigged = land === undefined || y - land < VOLUME / 2 + TWIGS_OVER;
      let shown = (1 << REGIONS) - 1;
      for (let region = 1; region < REGIONS - 1; region++) {
        const level = region - 1;
        const out = (FADE + FADING) << level;
        const highest = terrain.highestWithin(level, x, z, out);
        if (highest !== undefined && y - highest - (TURNS << level) > out) shown &= ~(1 << region);
      }
      if (shown !== drawnNow) drawn.write((drawnNow = shown));
      for (let region = 0; region < REGIONS; region++) {
        if ((regions >> region) & 1) draws.patch({ [region]: (partial >> region) & 1 ? { lost: 0 } : { vertexCount: 0, lost: 0 } });
      }
      const pass = frame.encoder.beginComputePass();
      if ((regions & ~partial) >> 1) resetPages.with(pass).dispatchWorkgroups(Math.ceil(RING_PAGES / 64));
      if (regions >> 1) freeTiles.with(pass).dispatchWorkgroups((2 * LEVELS * RING_TILES) / 64);
      if (regions & 1) listVolume.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8, STOREYS / 4);
      if (regions >> 1) listLand.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
      if ((regions >> 1) & ((1 << TREE_LEVELS) - 1)) listTrees.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, TREE_LEVELS);
      if (regions >> 1) sealPages.with(pass).dispatchWorkgroups(1);
      // The near list rebuilds when the volume or either of the two finest rings relists
      if (regions & 0b111) listWoods.with(pass).dispatchWorkgroups(1);
      if ((regions | wet) >> 1) {
        markTiles.with(pass).dispatchWorkgroups(TILES / 8, TILES / 8, LEVELS);
        spreadTiles.with(pass).dispatchWorkgroups(TILES / 8, TILES / 8, LEVELS);
      }
      planInView.with(pass).dispatchWorkgroups((2 * LEVELS * RING_TILES) / 64);
      sealInView.with(pass).dispatchWorkgroups(1);
      listInView.with(pass).dispatchWorkgroupsIndirect(viewDispatch);
      inView.finish(pass);
      countInView.with(pass).dispatchWorkgroups(CHUNK / 64, groups);
      padVolume.with(pass).dispatchWorkgroups(CHUNK / 64);
      pass.end();
      if (regions === 0) return;
      counted.request();
      counted.capture(frame);
    },

    initAsync: () => Promise.all([listVolume.initAsync(), listLand.initAsync(), listTrees.initAsync(), resetPages.initAsync(), freeTiles.initAsync(), sealPages.initAsync(), markTiles.initAsync(), spreadTiles.initAsync(), planInView.initAsync(), sealInView.initAsync(), listInView.initAsync(), inView.initAsync(), countInView.initAsync(), padVolume.initAsync(), castersIn.initAsync(), countCasters.initAsync(), listWoods.initAsync()]),

    destroy() {
      for (const made of [list, draws, marks, spread, counted, texture, inView, castersIn, castDraw, viewDraws, chunkIndices, volumeRuns, clusters, pagesBuffer, viewChunks, viewCount, viewDispatch, woods, twigDraws]) made.destroy();
    },
  };
}

export type Faces = ReturnType<typeof create>;
