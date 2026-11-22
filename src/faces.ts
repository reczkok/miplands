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
import { d, std, tgpu, type Configurable, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { barky, built, DRY_MASK, DRY_SHIFT, Kind, SEA, STOREYS, VOLUME, woody } from './cells.ts';
import { REACH as BLADES } from './grass.ts';
import { COVER, REACH as PEBBLES } from './pebbles.ts';
import { ALPINE, alpineToneOf, bareSlopeAt, clumpOf, FLOOR, GROVE, GULLIES, gulliesAt, PALM_TALL, STRATA, stratumOf, colorOf, heightOf, kept, kindOf, LAWN, lawnOf, leafy, Look, mixLooks, pebbleOf, roughnessOf, groveBox, SHAPE_BOXES, shapeBox, SNOW, snowLineAt, STEEP, strewnOf, surfaceOf, treeColorOf, treeOf, trunkOf, turfOf, turnOf, unpackLook, Water } from './land.ts';
import { groundKind, HANDLES, hiddenBy, LEVELS, levelReach, LOOKS, MARGIN, overhead, SPAN, STEP, type Terrain, WATERS } from './terrain.ts';
import { bottomOf, runOf, topKindOf, topOf, underKindOf } from './runs.ts';
import { BRIGHTEST, leafTile, PIXELS } from './leaftile.ts';
import * as recipesOf from './recipes.ts';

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
/**
 * Faces each region can hold, the volume then each level's ring, and where its part of the list
 * starts. A face past its region's part is not listed but counted as lost. Rings 0 to 3 hold a
 * recipe oak's baked wood and crown boxes over a ring's worth of woods, level 3's the most: each
 * the densest woods' peak plus a quarter. The volume leaves room for the faces behind leaves, a
 * wood's twice its others, and for what the player builds and digs, its peak plus a quarter too.
 */
const CAPACITIES = [9 << 15, 9 << 15, 13 << 15, 25 << 15, 45 << 15, 1 << 18, 1 << 18, 1 << 18, 1 << 18] as const;
/** Where each region's faces start in the list. */
export const STARTS = CAPACITIES.map((_, region) => CAPACITIES.slice(0, region).reduce((sum: number, count) => sum + count, 0));
const LISTED = STARTS[REGIONS - 1]! + CAPACITIES[REGIONS - 1];
const STARTS_AT = tgpu.const(d.arrayOf(d.u32, REGIONS), STARTS);
const CAPACITIES_AT = tgpu.const(d.arrayOf(d.u32, REGIONS), [...CAPACITIES]);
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
export const FADE = 96;
export const FADING = 18;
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
const BUMP = 0.05;
/** The bare soil's moss, as a share of its colour, and the straw strewn over it. */
const MOSS = d.vec3f(0.62, 0.8, 0.5);
const STRAW = d.vec3f(0.36, 0.3, 0.16);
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
const GROUND = 1 << 20;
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
  const shift = std.floor(d.vec2f(randf.sample(), randf.sample()) * 16) / 16;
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
const PARENT = 24;

/** How far a smooth region's land at `reach` from the eye has turned into the coarser level's before it fades, the last region apart. */
export const turnedIn = (region: number, reach: number) => {
  'use gpu';
  const cell = d.f32(d.u32(1) << d.u32(std.max(d.i32(region) - 1, 0)));
  return std.saturate((reach / cell - FADE + PARENT) / PARENT) * std.select(d.f32(0), d.f32(1), region < REGIONS - 1);
};
/** How far a region's land at `reach` from the eye has turned from blocks to one surface: the last region of blocks turns over the cells before it fades. */
export const smoothedIn = (region: number, reach: number) => {
  'use gpu';
  const turning = turnedIn(region, reach) * std.select(d.f32(0), d.f32(1), region === SMOOTH - 1);
  return std.select(turning, d.f32(1), region >= SMOOTH);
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

/** The most houses the shader knows, for their wear and their households' lit windows. */
export const DWELLINGS = 48;
/** A house as the shader knows it. */
export const Dwelling = d.struct({
  /** Its plot's front left corner, x and z, its floor and its eaves' height. */
  place: d.vec4f,
  /** Its across and back directions, x and z each. */
  axes: d.vec4f,
  /** Its width and depth, its age from 0 to 1, and its household's warmth. */
  size: d.vec4f,
  /** A number of its own from 0 to 1, the row of its roof that was mended, and its lit windows, a bit each. */
  seed: d.f32,
  mended: d.f32,
  lit: d.u32,
});
/** The town's houses, the looks on as `look.ts` numbers them, and how bright a lit window burns with the night looks. */
export const Dwellings = d.struct({ count: d.u32, looks: d.u32, level: d.f32, homes: d.arrayOf(Dwelling, DWELLINGS) });
/**
 * What the faces show: `levels` 1 tints each level its own colour, 2 and 3 fill the bands between
 * levels with the finer or the coarser alone; `frame` counts the frames TAA blends; `drawn` is
 * the size of the picture drawn, in pixels, and `resolved` its width over the picture TAA
 * resolves, which turns a drawn pixel's measures into a shown one's; and a depth lies
 * `depths.y / (depths.x - depth)` ahead of the eye, from the projection's near and far planes on
 * the CPU, which keeps the far land's distance as exact as its depth; `twigs` 1 draws the recipe
 * trees' fine twigs, 0 only the wood that carries a mass; `windows` how brightly the town's
 * windows are lit from within, from 0 by day to 1 after dusk.
 */
export const Shown = d.struct({ levels: d.u32, frame: d.u32, drawn: d.vec2f, focal: d.f32, depths: d.vec2f, resolved: d.f32, twigs: d.u32, windows: d.f32, dwellings: Dwellings });

const Corner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /**
   * The point from the eye. Its change across a pixel keeps its precision where the world
   * position, thousands of cells out, changes by only a few steps of a float.
   */
  near: d.vec3f,
  /** Where the pixel lies between the face's corners, in cells from its first. */
  across: d.vec2f,
  /** How far the pixel lies under the top of a ring's side. */
  below: d.f32,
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
 * again `RICHER` on for the faces near stretches or a lake.
 */
const [CLEAR, FADES, RICHER] = [0, 1, 2];
/**
 * Whether a drawing of faces reads the columns' stretches and the lakes around its corners. A
 * vertex shader that holds those lookups runs slower everywhere, even where they find nothing, so
 * the faces away from stretches and lakes draw from the same definition with this false, which
 * compiles the lookups to what they find there.
 */
const RICH = tgpu.slot(true);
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
/** The warm brown at the edges of charcoal's top faces. */
const EMBERED = d.vec3f(0.07, 0.032, 0.012);
const SIDES = Kind.bark + 1;
/** The town's patterns after the trunk's ends, one for each of its kinds but the window and the path, in their order. */
const TOWN = SIDES + 1;
export const PATTERNS = TOWN + Kind.shingle - Kind.plank - 1;
/** A lit window's light, at full dusk. */
const WINDOW_LIGHT = d.vec3f(0.75, 0.465, 0.25);
/** The looks' bits the shader reads, in `look.ts`'s order. */
const WEAR = 1 << 2;
const NIGHTS = (1 << 4) | (1 << 5);
/** Old timber's silver and moss's green on an old roof. */
const SILVER = d.vec3f(0.34, 0.32, 0.29);
const MOSSED = d.vec3f(0.16, 0.19, 0.08);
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
  /** The faces' patterns, `PATTERNS` layers of `public/blocks.png`. Default plain. */
  blocks: readonly images.Picture[] = PLAIN,
) {
  // The leaf tile rides as one more layer, after the patterns
  const LEAF_LAYER = blocks.length;
  const texture = images.array(root, [...blocks, blocks === PLAIN ? PLAIN[0]! : leafTile()], { color: 'linear', mips: blocks !== PLAIN });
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
  /** The regions drawn, a bit each: a ring the eye stands too high over to see is left out. */
  const drawn = root.createUniform(d.u32, (1 << REGIONS) - 1);
  /** The house a cell of the volume or the finest ring stands in, its roof's overhang included, or -1. */
  const homeAt = (cell: d.v3f) => {
    'use gpu';
    let found = d.i32(-1);
    const count = std.min(shown.$.dwellings.count, DWELLINGS);
    for (let n = d.u32(0); n < count; n++) {
      const home = shown.$.dwellings.homes[n]!;
      const dx = cell.x - home.place.x;
      const dz = cell.z - home.place.y;
      const u = dx * home.axes.x + dz * home.axes.y;
      const v = dx * home.axes.z + dz * home.axes.w;
      if (u >= -1 && v >= -1 && u <= home.size.x && v <= home.size.y && cell.y >= home.place.z - 4 && cell.y <= home.place.w + home.size.x) found = d.i32(n);
    }
    return found;
  };
  /** Whether a cell is roofing, which keeps its house's tone of age even far off. */
  const roofing = (kind: number) => {
    'use gpu';
    return kind === Kind.thatch || kind === Kind.tile || kind === Kind.slate || kind === Kind.shingle;
  };
  /**
   * A roof's tone by its house's age, in three steps as a village's roofs are of a few ages: new
   * thatch golden and new shingle or slate bright, the oldest greyed down.
   */
  const roofAged = (kind: number, age: number) => {
    'use gpu';
    const thatch = kind === Kind.thatch;
    const young = std.select(d.vec3f(1.05, 1.05, 1.08), d.vec3f(1.16, 1.07, 0.8), thatch);
    const old = std.select(d.vec3f(0.66, 0.69, 0.68), d.vec3f(0.52, 0.51, 0.47), thatch);
    return std.mix(young, old, std.floor(std.min(age, 0.999) * 3) / 2);
  };
  /**
   * A house's cell weathered by its age: rain splash dark along its foot, old timber silvered and
   * old daub yellowed with a patch of fresh plaster, new work clean; an old roof greyed and mossed
   * low down, with one row mended. The marks soften to their mean before they are finer than a pixel.
   */
  const weathered = (color: d.v3f, kind: number, at: d.v3f, axis: number, n: number, footprint: number) => {
    'use gpu';
    const home = shown.$.dwellings.homes[n]!;
    const age = home.size.z;
    const fine = std.saturate(1.5 - footprint * 5);
    const uv = planeOf(at, axis);
    const rise = at.y - home.place.z;
    let out = d.vec3f(color);
    if (axis !== 1 && (kind === Kind.plank || kind === Kind.daub || kind === Kind.cobble || kind === Kind.window || kind === Kind.adobe)) {
      // Rain splash darkens a plinth's height of the wall's foot, its top edge ragged
      const edge = 1.05 + 0.35 * perlin2d.sample(d.vec2f(uv.x * 1.3, home.seed * 31)) * fine;
      const splash = 1 - std.smoothstep(edge - std.mix(0.5, 0.2, fine), edge, rise);
      out = std.mix(out, out * std.select(d.vec3f(0.34, 0.29, 0.22), d.vec3f(0.62, 0.52, 0.42), kind === Kind.adobe), splash * (0.8 + 0.2 * age));
    }
    if (kind === Kind.plank) {
      const grey = std.dot(out, d.vec3f(0.3, 0.55, 0.15));
      out = std.mix(out * std.mix(1.12, 0.8, age), SILVER * (grey / 0.31), age * 0.75);
    }
    if (kind === Kind.daub || kind === Kind.adobe) {
      out = std.mix(out * 1.12, out * d.vec3f(0.78, 0.66, 0.46), age);
      // Patches of fresh plaster on an old wall, clustered, their edges sharp where the pixels are fine
      const patch = perlin2d.sample(d.vec2f(uv.x * 0.3 + home.seed * 57, uv.y * 0.42 + home.seed * 13));
      const fresh = std.smoothstep(0.16, 0.16 + std.mix(0.25, 0.03, fine), patch) * std.select(d.f32(0), d.f32(1), age > 0.35);
      out = std.mix(out, color * d.vec3f(1.3, 1.3, 1.3), fresh);
      // Rain runs down from under the eaves
      const drip = std.smoothstep(home.place.w - 1.4, home.place.w, at.y) * (0.5 + 0.5 * perlin2d.sample(d.vec2f(uv.x * 2.1, 3.3 + home.seed * 7))) * fine;
      out = out * (1 - drip * 0.4 * age);
    }
    if (roofing(kind)) {
      const row = std.floor(at.y - home.place.w + 0.001);
      const thatch = kind === Kind.thatch;
      const young = out * roofAged(kind, d.f32(0));
      out = out * roofAged(kind, age);
      const low = 1 - std.smoothstep(1, 3, row);
      const moss = std.saturate(perlin2d.sample(d.vec2f(at.x * 0.45 + home.seed * 9, at.z * 0.45)) * 2 + 0.2) * low * age;
      out = std.mix(out, MOSSED * std.select(d.f32(0.9), d.f32(1.2), thatch), moss * 0.85);
      // The mended row stands out fresh on an old roof
      out = std.select(out, young * 1.06, row === home.mended && age > 0.4);
    }
    return out;
  };
  /**
   * Cobbles on a square as stone sets, three to a cell in courses offset by half, each its own tone,
   * dark joints between them; they even out to their mean before a set is finer than a pixel.
   */
  const setsOf = (color: d.v3f, xz: d.v2f, footprint: number) => {
    'use gpu';
    const fine = std.saturate(1.5 - footprint * 12);
    const course = std.floor(xz.y * 3);
    const along = xz.x * 3 + std.select(d.f32(0), d.f32(0.5), course % 2 === 1);
    const set = d.vec2f(std.floor(along), course);
    const inside = d.vec2f(along - set.x, xz.y * 3 - course);
    randf.seed2(set + 0.37);
    const tone = 0.62 + 0.62 * randf.sample();
    const edge = std.min(std.min(inside.x, 1 - inside.x), std.min(inside.y, 1 - inside.y));
    const joint = std.smoothstep(0.04, 0.13, edge);
    // A set's face domes a little, lighter at its middle
    const dome = 0.9 + 0.18 * std.saturate(edge * 4);
    const laid = color * tone * dome * std.mix(0.3, 1, joint);
    return std.mix(color * 0.82, laid, fine);
  };
  /** How a lit window of a house burns with the night looks on: dark where its room is, else its household's warmth. */
  const litAt = (cell: d.v3f, n: number) => {
    'use gpu';
    const home = shown.$.dwellings.homes[n]!;
    const dx = cell.x - home.place.x;
    const dz = cell.z - home.place.y;
    const u = d.i32(dx * home.axes.x + dz * home.axes.y);
    const v = d.i32(dx * home.axes.z + dz * home.axes.w);
    const course = d.i32(cell.y - home.place.z);
    const bit = (((u * 7 + v * 13 + course * 5) % 32) + 32) % 32;
    const on = d.f32((home.lit >>> d.u32(bit)) & 1);
    const warmth = home.size.w;
    return d.vec3f(1, 1.12 - 0.3 * warmth, 1.25 - 0.6 * warmth) * (on * shown.$.dwellings.level);
  };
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
  const { where, voxelAt, shelterAt, fieldIn, recipes } = terrain;
  /** The trunk of the world tree whose boxes are being listed, whose leaves turn out from it, or `NO_TRUNK`. */
  const listedTrunk = tgpu.privateVar(d.vec2i, d.vec2i(NO_TRUNK));
  const emit = tgpu.fn([d.u32, d.vec3i, d.u32, d.vec2i, d.u32, d.u32])((region, corner, direction, size, kind, shade) => {
    'use gpu';
    const slot = std.intdiv(std.atomicAdd(counts.$[region].vertexCount, 6), 6);
    if (slot >= CAPACITIES_AT.$[region]) {
      std.atomicSub(counts.$[region].vertexCount, 6);
      std.atomicAdd(counts.$[region].lost, 1);
      return;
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
    faces.$[STARTS_AT.$[region] + slot] = Face({
      x: corner.x,
      z: corner.z,
      shape: sizes.x | (sizes.y << 12) | (std.select(direction, direction & 7, leafy(kind)) << DIRECTION_SHIFT) | (grove << GROVE_SHIFT),
      shade: shade | (kind << KIND_AT) | (region << REGION_AT) | (d.u32(corner.y) << HEIGHT_AT),
    });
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
    return map.$[block] & 0xffff;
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
        // A face shows through leaves as deep as `INNER` of them in front of it, out to the air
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
          through += step;
        }
        if (hidden) continue;
        const along = sidesOf(direction);
        const u = AXES.$[along.x];
        const v = AXES.$[along.y];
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
        // Leaves shade as the rings' crowns do, so a tree looks the same in either
        const ground = direction === 2 && corner.y + p.y + 1 === heightOf(column) && kind === kindOf(column);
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
  const grownBoxes = (region: number, template: number, foot: d.v3i, turn: number, leaf: number, spacing: number, top: number, bare: boolean, bench: boolean, charred: boolean) => {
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
      // A charred tree keeps its trunk and thickest limbs
      if (charred && run.radius < recipesOf.KEPT) continue;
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
      box(region, first, size, 0x3f, std.select(run.kind, d.u32(Kind.char), charred), 0x55);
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
      const word = recipes.wordOf(trunk, column);
      const foot = low.y + tree.rise;
      // Its thin wood that carries a mass, a palm's trunk too, stands a cell across in every ring,
      // as far as its leaves
      listedTrunk.$ = d.vec2i(trunk);
      grownBoxes(region, word & 0xff, d.vec3i(trunk.x, foot, trunk.y), (word >>> 8) & 7, (word >>> 11) & 0x1f, spacing, top, kind === Kind.ash, false, (word & recipesOf.CHARRED) !== 0);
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
      grownBoxes(region, d.u32(id), foot, d.u32(0), d.u32(Kind.leaf), spacing, top, kind === Kind.ash, true, false);
    }
  };
  /**
   * Lists the rings' faces in the levels `stale` names, as two pipelines from one definition: the
   * land's with `trees` false, then the trees'. The land takes its room first, so a ring that runs
   * out of room drops trees, never ground.
   */
  const ringsOf = (trees: boolean) => root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      const level = id.z;
      if (id.x >= SPAN || id.y >= SPAN || level >= LEVELS) return;
      if (((stale.$ >>> (level + 1)) & 1) === 0) return;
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
          emit(region, d.vec3i(at.x, bottomOf(run), at.y), 3 | FLAT | ROOF, d.vec2i(spacing), underKindOf(run), d.u32(std.round(sky * 255)) | dry);
        }
        if (i + 1 < count) {
          const sky = skyUnder(level, d.vec3f(middle.x, d.f32(topOf(run)) + 0.5, middle.y));
          emit(region, d.vec3i(at.x, topOf(run), at.y), 2 | FLAT | ROOF, d.vec2i(spacing), topKindOf(run), d.u32(std.round(sky * 255)) | dry);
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
        for (let i = d.u32(0); i < count && level < SMOOTH - 2; i++) {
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
    }),
  });
  const listLand = ringsOf(false);
  const listTrees = ringsOf(true);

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
    const wall = side && !woody(kind);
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
      world.y = std.mix(world.y, landAt(level, d.vec2i(std.round(halfOf(level, world.xz))), world.y).x, smoothed);
      // Before the level fades, its land turns into the coarser level's, so the two it dithers
      // between stand alike
      const turned = turnedIn(region, reach);
      if (turned > 0) world.y = std.mix(world.y, surfaceOver(d.i32(region), world.xz, world.y), turned);
    } else if (region > 0 && region < SMOOTH - 1 && morph > 0 && (wall || (rides && world.y > 0))) {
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
      world,
      near: world - cameras.current.$.position,
      // Corners shade a cell's width of the face, so a tall side darkens only at its foot
      across: (uv * size) / std.min(size, d.vec2f(cell)),
      below: std.select(d.f32(0), tall * (1 - up), side),
      shape: face.shape,
      shade: face.shade,
      trunk,
    });
  };
  const at = (vertexIndex: number, _instanceIndex: number) => {
    'use gpu';
    return cornerAt(std.intdiv(vertexIndex, 6), cornerOf(vertexIndex));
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
   * land, is not.
   */
  const listedInView = (index: number, region: number) => {
    'use gpu';
    const box = boxOf(index);
    const reach = reachesOf(box);
    if (region < REGIONS - 1 && reach.x >= (FADE + FADING) * box.cell) return false;
    if (std.select(reach.y * 2 <= FADE * box.cell, reach.w <= HANDOVER[0], region === 1)) return false;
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
    capacity: LISTED - STARTS[1]!,
    draws: [{ vertexCount: 4 }, { vertexCount: 4 }, { vertexCount: 4 }, { vertexCount: 4 }],
    label: 'rings in view',
  });
  const lanes = inView.workgroupSize;
  const groups = inView.groups;
  // Each ring ends at a workgroup boundary, so the dispatch can skip empty and hidden rings.
  const viewSpans = root.createBuffer(d.arrayOf(d.vec2u, REGIONS)).$usage('storage');
  const viewDispatch = root.createBuffer(d.vec3u).$usage('storage', 'indirect');
  const spans = viewSpans.as('mutable');
  const spanRead = viewSpans.as('readonly');
  const dispatch = viewDispatch.as('mutable');
  const planInView = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      let end = d.u32(0);
      spans.$[0] = d.vec2u();
      for (let region = d.u32(1); region < REGIONS; region++) {
        let count = d.u32(0);
        if (((drawn.$ >>> region) & 1) !== 0) {
          count = std.min(std.intdiv(std.atomicLoad(counts.$[region].vertexCount), 6), CAPACITIES_AT.$[region]);
        }
        end += std.intdiv(count + lanes - 1, lanes);
        spans.$[region] = d.vec2u(end, count);
      }
      dispatch.$ = d.vec3u(end, 1, 1);
    }),
  });
  const listInView = root.pipe(eye.inject()).createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [lanes],
      in: { workgroup: d.builtin.workgroupId, lane: d.builtin.localInvocationIndex },
    })(({ workgroup, lane }) => {
      'use gpu';
      let region = d.u32(1);
      while (workgroup.x >= spanRead.$[region].x) region++;
      const row = (workgroup.x - spanRead.$[region - 1].x) * lanes + lane;
      const index = STARTS_AT.$[region] + row;
      let group = d.u32(groups);
      if (row < spanRead.$[region].y && listedInView(index, region)) group = fadingOf(index);
      inView.list(group, index - STARTS[1]!);
    }),
  });
  /** The corners of a ring's face in view, one face to an instance, as a strip of two triangles. */
  const stripOf = (vertexIndex: number) => {
    'use gpu';
    return d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
  };
  /** The group of the rings' faces in view a drawing of `group` draws, as `RICH` fills it. */
  const classOf = (group: number) => {
    'use gpu';
    return d.u32(group) + std.select(d.u32(0), d.u32(RICHER), RICH.$);
  };
  const clearAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    return cornerAt(STARTS[1]! + inView.slot(classOf(CLEAR), instanceIndex), stripOf(vertexIndex));
  };
  const fadingAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corner = cornerAt(STARTS[1]! + inView.slot(classOf(FADES), instanceIndex), stripOf(vertexIndex));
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
   */
  const farLandOf = (look: d.Infer<typeof Look>, kind: number, dry: number, at: d.v3f, footprint: number, climb: number, away: number, cell: number, canopyChange: number) => {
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
      ledge = (std.smoothstep(1 - std.max(0.2, (climb * 8) / STRATA.band), 1, through) - through) * STRATA.band * RELIEF.ledges * banded;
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
      const leaves = std.mix(colorOf(Kind.fir), colorOf(Kind.leaf), broadleaf) * (0.85 + 0.4 * stands) * (0.75 + 0.5 * crowns) * (0.65 + 0.75 * groves - 0.35 * std.smoothstep(-0.15, -0.5, groves));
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
  /** Whether a pixel of the volume at `uv` on its face falls in a hole of its leaf block's tile, closed as far as `closing`. */
  const holeAt = (corner: d.Infer<typeof Corner>, uv: d.v2f, closing: number) => {
    'use gpu';
    const kind = (corner.shade >>> KIND_AT) & 0x1f;
    if (!leafy(kind) || depthOf(corner.shape, corner.shade, kind) >= INNER) return false;
    const tile = leafTileOf(corner.world, uv, d.vec3f(towards(directionOf(corner.shape))));
    return std.textureSampleLevel(patterns.$, pixelated.$, tile.uv, LEAF_LAYER, 0).y > closing + 1 / 512;
  };
  /** The leaves' cut-out as the eye sees it, its holes closing as their pixels shrink on the screen. */
  const holeIn = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const uv = planeOf(corner.world, axisOf(directionOf(corner.shape)));
    return holeAt(corner, uv, closingAt(corner.world, spreadOf(uv)));
  };
  /** The leaves' cut-out in the sun's shadow, its holes closing by their distance from the eye. */
  const castHoleIn = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const uv = planeOf(corner.world, axisOf(directionOf(corner.shape)));
    return holeAt(corner, uv, closingAt(corner.world, std.distance(corner.world, eye.uniform.$.position) / shown.$.focal));
  };
  const pixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const direction = directionOf(corner.shape);
    const axis = axisOf(direction);
    const region = regionOf(corner.shade);
    const level = std.max(d.i32(region) - 1, 0);
    const cell = d.f32(d.i32(1) << d.u32(level));
    const at = corner.world;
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
    smoothing = std.max(smoothing, smoothedIn(region, reach));
    // A step's riser thinner than a pixel or two shades as the slope it makes, or a gentle slope
    // in shade draws its contour lines, shimmering as they come and go
    let kind = (corner.shade >>> KIND_AT) & 0x1f;
    const riser = d.f32(upOf(corner.shape));
    if (riser > 0 && !leafy(kind)) smoothing = std.max(smoothing, std.saturate(RISER - riser / footprint));
    // A stretch's underside faces down whatever the land over it does
    if (direction === 3 && flagged(corner.shape, kind, FLAT)) smoothing = 0;
    // The cell's look, edgeless as it smooths, turning to the coarser level's before this one fades
    let look = lookSmoothed(level, at.xz, smoothing);
    if (parent > 0) look = mixLooks(look, lookSmoothed(level + 1, at.xz, smoothing), parent);
    const canopyChange = std.fwidth(look.canopy) * resolved;
    const facing = d.vec3f(towards(direction));
    const normal = std.normalize(std.mix(facing, look.normal, smoothing));
    // A ring's side shows what a column holds under its top: soil, then stone
    if (kind < Kind.lamp || kind === Kind.snow) {
      if (corner.below > 4) kind = Kind.stone;
      else if (corner.below > 1 && kind === Kind.grass) kind = Kind.soil;
    }

    // Far off, tops and sides blend into the land they make, and a cliff's tall sides take on
    // the far land's rock, strata and snow; where they take it whole the block's own material is
    // not worked out, nor its pattern once the pattern's bump has faded but for a lamp's glow
    const earthen = kind < Kind.lamp || kind === Kind.snow || (kind >= Kind.ash && kind <= Kind.basalt);
    const cliff = std.select(d.f32(0), std.saturate(footprint * 2 - 0.5), axis !== 1 && earthen);
    // A town's work keeps its own materials however far: the land's look would paint a roof as turf
    const FAR_SHARE = std.select(std.max(smoothing, cliff), d.f32(0), built(kind));
    const bumping = std.saturate(1.5 - footprint * 6);
    const nearMaterial = FAR_SHARE < 1;

    // The pattern of a block's face, a cell of it to a world cell; a grass cell's sides and a
    // trunk's ends have patterns of their own
    let uv = planeOf(at, axis);
    // Thin wood's pattern runs along it, centred across it, as its corners say
    if (!leafy(kind) && corner.trunk.y > 0.5) uv = std.select(d.vec2f(uv.x - corner.trunk.x + 0.5, uv.y), d.vec2f(uv.y - corner.trunk.x + 0.5, uv.x), corner.trunk.y > 1.5);
    let layer = d.i32(kind);
    if (kind === Kind.ash || kind === Kind.glass || kind === Kind.basalt) layer = Kind.stone;
    if (kind === Kind.char) layer = Kind.bark;
    if (kind === Kind.clay) layer = Kind.sand;
    if (kind === Kind.grass && axis !== 1) layer = 0;
    if (kind === Kind.wood && axis === 1) layer = SIDES;
    if (barky(kind)) layer = std.select(d.i32(Kind.wood), d.i32(Kind.bark), kind === Kind.palmBark);
    if (kind === Kind.frond) layer = Kind.fir;
    if (built(kind)) layer = TOWN + d.i32(kind) - Kind.plank - std.select(0, 1, kind > Kind.window) - std.select(0, 1, kind > Kind.path);
    if (kind === Kind.window) layer = Kind.lamp;
    if (kind === Kind.path) layer = Kind.soil;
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
    const aligned = layer === 0 || kind === Kind.lamp || kind === Kind.wood || kind === Kind.bark || barky(kind) || built(kind);
    let pattern = d.vec4f();
    let detail = d.f32(1);
    if (nearMaterial || bumping > 0 || kind === Kind.lamp || kind === Kind.window) {
      pattern = std.textureSampleGrad(patterns.$, smooth.$, uv, layer, across, down);
      const loose =
        std.textureSampleGrad(patterns.$, smooth.$, uv * 0.43 + 0.31, layer, across * 0.43, down * 0.43).x +
        std.textureSampleGrad(patterns.$, smooth.$, turned * 0.71, layer, rotated(across) * 0.71, rotated(down) * 0.71).x;
      detail = std.select(loose, pattern.x * 2, aligned);
    }

    // The house a town's cell stands in, for its wear and its household's windows
    const homeCell = std.floor(at - facing * 0.5);
    let home = d.i32(-1);
    if (built(kind) && (region <= 1 || (region <= 2 && roofing(kind))) && shown.$.dwellings.count > 0 && (shown.$.dwellings.looks & (WEAR | NIGHTS)) !== 0) home = homeAt(homeCell);
    const dry = d.f32((corner.shade >>> DRY_AT) & DRY_MASK) / DRY_MASK;
    let color = d.vec3f();
    if (nearMaterial) {
      color = treeColorOf(kind, std.floor(at.xz / GROVE));
      if (kind === Kind.stone) color = color * alpineToneOf(at.y, stratumOf(at.y, at.xz), std.max(cell, climb * 3));
      if ((corner.shade & GROUND) !== 0 && !built(kind)) {
        // A snowfield's look holds the ground under it, for the far land to lay its own snow over
        color = std.select(look.color, colorOf(Kind.snow), kind === Kind.snow);
        if (kind === Kind.grass) {
          // Turf near the eye lies bare under the blades, darker in their shade where the lawn is
          // thick; out where they thin away it takes on the colour they gave the lawn
          const near = std.saturate((LAWN - away) / (LAWN * 0.4));
          let bare = color * (1 - 0.55 * near * std.saturate(clumpOf(std.floor(at.xz)) - 0.35));
          // Close under the blades it shows what it grows from: patches of bare soil and of darker
          // moss, strewn with straw, fading before they are finer than a pixel
          const fine = near * std.saturate(1.5 - footprint * 10);
          if (fine > 0) {
            const patches = perlin2d.sample(at.xz * 1.3);
            const flecks = perlin2d.sample(at.xz * 7.1 + 11.7);
            bare = std.mix(bare, colorOf(Kind.soil) * 0.8, std.saturate(patches * 1.8 - 0.2) * 0.8 * fine);
            bare = std.mix(bare, bare * MOSS, std.saturate(-patches * 1.8 - 0.1) * 0.7 * fine);
            bare = std.mix(bare, STRAW * (0.5 + 0.5 * flecks), std.saturate(flecks * 3 - 1.4) * 0.55 * fine);
          }
          color = std.mix(bare, lawnOf(color, dry, at.xz, away), std.saturate((away / BLADES - 0.3) / 0.7));
        }
        // Where pebbles shrink away, the ground takes on their colour
        const strewn = strewnOf(kind, at.y, look.rock) * std.saturate((away / PEBBLES - 0.6) / 0.4);
        color = std.mix(color, pebbleOf(kind, look.color), strewn * COVER);
      } else if (kind === Kind.grass) {
        // A grass cell's sides show the soil under a fringe of its turf
        color = std.mix(colorOf(Kind.soil), turfOf(dry), pattern.y);
      }
      // A wood's banks darken with its floor
      if ((corner.shade & GROUND) === 0 && (kind === Kind.grass || kind === Kind.soil)) {
        color = std.mix(color, FLOOR, std.saturate(look.canopy * 2.5) * 0.7);
      }
      if (kind === Kind.lamp) color = std.mix(colorOf(Kind.wood), color, pattern.y);
      if (kind === Kind.window) color = std.mix(colorOf(Kind.plank), color, pattern.y);
      if (kind === Kind.char && facing.y > 0.5) {
        // Charcoal's top faces keep a faint warm-brown edge
        const f = std.fract(uv);
        const edge = 1 - 2 * std.min(std.min(f.x, 1 - f.x), std.min(f.y, 1 - f.y));
        color = std.mix(color, EMBERED, std.smoothstep(0.55, 1, edge) * 0.7);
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
      const calm = std.select(d.f32(1), d.f32(0), leafy(kind));
      color *= std.max(1 + (detail - 1) * (std.select(2.8, 2.2, aligned) * calm), 0.35);
      if (kind === Kind.cobble && axis === 1 && facing.y > 0) color = setsOf(color, at.xz, footprint);
      // Each block of the volume and the finest ring differs a little in tone from the next
      randf.seed3(std.floor(at - facing * 0.5));
      color *= 1 + (randf.sample() - 0.5) * 0.08 * (1 - parent) * std.select(d.f32(0), d.f32(1), level === 0);
      if (home >= 0 && (shown.$.dwellings.looks & WEAR) !== 0) color = weathered(color, kind, at, axis, home, footprint);
    }
    let farRelief = d.f32(0);
    if (FAR_SHARE > 0) {
      const far = farLandOf(look, kind, dry, at, footprint, climb, away, cell * (1 + parent), canopyChange);
      let farColor = d.vec3f(far.color);
      if (home >= 0 && roofing(kind) && (shown.$.dwellings.looks & WEAR) !== 0) farColor = farColor * roofAged(kind, shown.$.dwellings.homes[home]!.size.z);
      color = std.mix(color, farColor, FAR_SHARE);
      farRelief = far.relief * FAR_SHARE;
    }

    // Foliage: clumps of leaves about a cell across that bulge towards the light with hollows
    // between, and broader masses past them, each fading before it is finer than a pixel
    let bent = d.vec3f();
    // A crown near the eye shades by its place in the crown, as its faces say
    const crowned = leafy(kind) && region <= 4;
    let height = d.f32(1);
    let thin = d.f32(0);
    // A broadleaf's leaf block is lit as its leaves
    let leafing = false;
    let albedo = d.vec3f();
    let leafWay = d.vec3f(0, 1, 0);
    let leafTop = d.f32(0);
    let leafCell = d.vec3f();
    if (leafy(kind)) {
      if (crowned) {
        // The leaf tile, its pixels sharp where its holes are cut and its tones blended past, where
        // its closed holes show the crown's depth, deeper still on a face deeper in the crown
        const tile = leafTileOf(at, uv, facing);
        const sharp = std.textureSampleLevel(patterns.$, pixelated.$, tile.uv, LEAF_LAYER, 0).x;
        const blended = std.textureSampleGrad(patterns.$, smooth.$, tile.uv, LEAF_LAYER, tile.x * across.x + tile.y * across.y, tile.x * down.x + tile.y * down.y).x;
        const closing = std.select(d.f32(1), closingAt(at, spread), region === 0);
        const painted = std.mix(sharp, blended, closing) * BRIGHTEST * std.pow(DEEPER, d.f32(depthOf(corner.shape, corner.shade, kind)));
        color *= painted;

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
          albedo = foliage.leafColorOf(treeColorOf(kind, std.floor(at.xz / GROVE)), painted) * foliage.BLOCK.share;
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
    const t = std.saturate(corner.across);
    let open =
      std.mix(
        std.mix(d.f32(shade & 3), d.f32((shade >>> 2) & 3), t.x),
        std.mix(d.f32((shade >>> 4) & 3), d.f32((shade >>> 6) & 3), t.x),
        t.y,
      ) / 3;
    // A sliding block stands where the coarser block stands, so it eases to that block's corner
    // shade, worked out here at the pixel: the coarser level darkens only a cell up its walls
    const slid = std.select(fadedOf(region, reach), d.f32(0), region >= SMOOTH - 1);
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
    const relief = (detail - 1) * BUMP * bumping * std.select(d.f32(1), d.f32(0), kind === Kind.lamp || kind === Kind.window || leafy(kind)) + farRelief;
    const shaded = std.normalize(bumped(dx, dy, normal, relief) - bent);
    const changing = (std.dot(std.dpdx(shaded), std.dpdx(shaded)) + std.dot(std.dpdy(shaded), std.dpdy(shaded))) * resolved * resolved;
    const rough = std.mix(roughnessOf(kind), 0.9, smoothing);
    material.roughness = std.sqrt(std.min(rough * rough + std.min(changing * 0.5, 0.18), 1));
    material.occlusion = (0.22 + 0.78 * creased * creased) * sky;
    if (kind === Kind.lamp) material.emission = d.vec3f(1.1, 0.48, 0.12) * (0.1 + pattern.y);
    // Far off a window's frame and panes blend to its mean glow
    if (kind === Kind.window) {
      let household = d.vec3f(1);
      if (home >= 0 && (shown.$.dwellings.looks & NIGHTS) !== 0) household = litAt(homeCell, home);
      material.emission = WINDOW_LIGHT * household * (shown.$.windows * std.mix(0.55, pattern.y, bumping));
    }
    let lit = d.vec3f();
    let leafSky = d.f32(1);
    if (leafing) {
      const place = foliage.placeOf(at, height, sky);
      leafSky = place.y;
      leafWay = foliage.crownWayAt(at, corner.trunk, facing, place.x);
      lit = foliage.leafLit(albedo, at, leafWay, foliage.sunOf(at, leafCell, facing, leafTop), place.y);
    } else {
      lit = shading.shade(material, shading.pointAt(at, shaded));
    }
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
    const face = listed.$[std.intdiv(vertexIndex, 6)];
    const least = d.vec3i(face.x, d.i32(face.shade >>> HEIGHT_AT), face.z);
    const reach = handReachFrom(d.vec3f(least) + 0.5);
    // A face behind leaves shows only through their holes, which have closed past `CUT`
    const kind = (face.shade >>> KIND_AT) & 0x1f;
    const behind = depthOf(face.shape, face.shade, kind) > 0 && reach >= CUT[1] + 1;
    if (behind || std.select(reach >= HANDOVER[0], reach < HANDOVER[0] - 2, band)) {
      return Corner({ position: d.vec4f(2, 2, 2, 1), world: d.vec3f(), near: d.vec3f(), across: d.vec2f(), below: 0, shape: 0, shade: 0, trunk: d.vec2f() });
    }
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
      world,
      near: world - cameras.current.$.position,
      across: uv,
      below: 0,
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
    const charred = (word & recipesOf.CHARRED) !== 0;
    const shown = (((word >>> 11) & 0x1f) === Kind.frond || index < template.boxed || std.length(away) < gone) && (!charred || run.radius >= recipesOf.KEPT);
    return twigCorner(vertexIndex, foot, turned.low, turned.high, run.radius < recipesOf.FULL && shown, std.select(run.kind, d.u32(Kind.char), charred));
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
   * A face's corner for the sun's shadow. A ring casts only outside the finer level's square, and
   * level 0's outside the volume or over or under it, so what casts is the finest land wherever it
   * stands.
   */
  const casterAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corner = at(vertexIndex, instanceIndex);
    const region = d.i32(regionOf(corner.shade));
    if (region > 0) {
      const face = listed.$[std.intdiv(vertexIndex, 6)];
      // A side facing the positive way lies on the far side of its cell
      const lifted = std.max(towards(directionOf(face.shape)).xz, d.vec2i()) * (d.i32(1) << d.u32(region - 1));
      let low = where.$.levels[0].xy + MARGIN;
      let side = d.i32(VOLUME);
      if (region > 1) {
        low = where.$.levels[region - 2].xy;
        side = SPAN << d.u32(region - 2);
      }
      const cell = d.vec2i(face.x, face.z) - lifted - low;
      // Level 0's face casts where it reaches past the volume's floor or top
      const foot = d.i32(face.shade >>> HEIGHT_AT);
      const held = region > 1 || (foot >= where.$.floor && foot + upOf(face.shape) <= where.$.floor + STOREYS);
      if (held && std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(side)))) {
        corner.position = d.vec4f(2, 2, 2, 1);
      }
    }
    return corner;
  };

  const drawRegions = (first: number, end: number) => (pass: TgpuRenderCommands) => {
    for (let region = first; region < end; region++) pass.drawIndirect(draws, region * DRAW);
  };
  /**
   * A drawing of the rings' faces in view of `group`, as two pipelines from its one definition:
   * one draws the faces away from stretches and lakes with `RICH` false, the other the rest.
   */
  const classed = <P>(drawing: Omit<passes.Drawing<typeof Corner, P>, 'draw' | 'inject'>, group: number): passes.Compound<P, d.Infer<typeof Corner>> => ({
    build(into) {
      const [plain, rich] = [false, true].map((full) =>
        into.add({
          ...drawing,
          inject: () => (cfg: Configurable) => cfg.with(RICH, full),
          draw: (pass: TgpuRenderCommands) => inView.draw(pass, group + (full ? RICHER : 0)),
        } as passes.Drawing<typeof Corner, P>),
      ) as [passes.Drawn, passes.Drawn];
      return {
        draw(pass) {
          plain.draw(pass);
          rich.draw(pass);
        },
        initAsync: async () => {
          await Promise.all([plain.initAsync(), rich.initAsync()]);
        },
        destroy() {
          plain.destroy();
          rich.destroy();
        },
      };
    },
  });
  const primitive = { cullMode: 'back' } as const;
  const strip = { topology: 'triangle-strip', cullMode: 'back' } as const;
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
  const volumeGeometry = { Vertex: Corner, primitive, draw: drawRegions(0, 1) };
  const handoverGeometry = { ...volumeGeometry, at: volumeAt(true), invariant: true, inject: plainly };
  const fadingGeometry = { Vertex: Corner, at: fadingAt, invariant: true, primitive: strip };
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
    /** Every region's faces from where `STARTS` says, as many as `counts` read, for tests that read what was listed. */
    list,
    waterAt,
    /** The volume's faces near the eye. */
    drawing: passes.drawing({
      label: 'faces',
      ...volumeGeometry,
      at: volumeAt(false),
      cutout: holeIn,
      pixelOf,
      color: passes.shaded,
      invariant: true,
      inject: plainly,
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
        primitive: strip,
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
        at: casterAt,
        cutout: castHoleIn,
      }),
      passes.drawing({
        label: 'face shadows',
        Vertex: Corner,
        at: casterAt,
        primitive,
        draw: drawRegions(1, CASTING),
      }),
    ] as const,
    twigCaster: passes.drawing({
      label: 'twig shadows',
      ...benchWood,
    }),
    woodTwigCaster: passes.drawing({
      label: 'wood twig shadows',
      ...worldWood,
    }),

    /**
     * Lists the faces of the regions `regions` has a bit for, after the terrain's own passes, and
     * every frame the rings' faces in view, leaving out a ring the eye at `x, y, z` stands higher
     * over than where it has faded out, over all its land that could be that near. The tiles near
     * stretches and lakes are marked again where a ring's maps or water words changed, as `wet`
     * has a bit for each ring whose water changed.
     */
    record(frame: Frame, regions: number, wet: number, x: number, y: number, z: number) {
      if (regions !== 0) stale.write(regions);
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
        if ((regions >> region) & 1) draws.patch({ [region]: { vertexCount: 0, lost: 0 } });
      }
      const pass = frame.encoder.beginComputePass();
      if (regions & 1) listVolume.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8, STOREYS / 4);
      if (regions >> 1) listLand.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
      if ((regions >> 1) & ((1 << TREE_LEVELS) - 1)) listTrees.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, TREE_LEVELS);
      // The near list rebuilds when the volume or either of the two finest rings relists
      if (regions & 0b111) listWoods.with(pass).dispatchWorkgroups(1);
      if ((regions | wet) >> 1) {
        markTiles.with(pass).dispatchWorkgroups(TILES / 8, TILES / 8, LEVELS);
        spreadTiles.with(pass).dispatchWorkgroups(TILES / 8, TILES / 8, LEVELS);
      }
      planInView.with(pass).dispatchWorkgroups(1);
      listInView.with(pass).dispatchWorkgroupsIndirect(viewDispatch);
      inView.finish(pass);
      pass.end();
      if (regions === 0) return;
      counted.request();
      counted.capture(frame);
    },

    initAsync: () => Promise.all([listVolume.initAsync(), listLand.initAsync(), listTrees.initAsync(), markTiles.initAsync(), spreadTiles.initAsync(), planInView.initAsync(), listInView.initAsync(), inView.initAsync(), listWoods.initAsync()]),

    destroy() {
      for (const made of [list, draws, marks, spread, counted, texture, inView, viewSpans, viewDispatch, woods, twigDraws]) made.destroy();
    },
  };
}

export type Faces = ReturnType<typeof create>;
