import { d, std, tgpu } from 'typegpu';
import { DRY_MASK, DRY_SHIFT, leafy } from '../../world/cells.ts';
import * as foliage from '../foliage.ts';

/**
 * A rectangle the terrain lists: the column of its least corner, its shape and its shade.
 *
 * Its shape holds its two sizes less one in 12 bits each from bit 0, its direction in 3 from
 * `DIRECTION_SHIFT` and flags over that; a leaf face holds its crown in the flags' place, from
 * `GROVE_SHIFT`.
 *
 * Its shade holds the occlusion of its four corners in 2 bits each, its dryness in 3 from `DRY_AT`,
 * its kind in 5 from `KIND_AT`, its region in 4 from `REGION_AT`, whether it is the land's own top
 * at `GROUND`, and its least corner's height in 11 from `HEIGHT_AT`. A leaf face's corner bits hold
 * its place in its crown instead, and a roofed ring face's the sky its air sees.
 */
export const Face = d.struct({ x: d.i32, z: d.i32, shape: d.u32, shade: d.u32 });

const SIZE_BITS = 12;
export const SIZE_MASK = (1 << SIZE_BITS) - 1;
export const DIRECTION_SHIFT = 24;
export const GROVE_SHIFT = 27;
export const DRY_AT = 8;
const KIND_AT = 11;
export const REGION_AT = 16;
export const GROUND = 1 << 20;
export const HEIGHT_AT = 21;
/** A face's row that draws nothing, or a shape past the volume's faces. */
export const PAST = 0xffffffff;

/**
 * Flags a face carries over its direction. A flat face belongs to a column's stretches under its
 * highest top: a flat top or underside neither smooths nor slides. A hung face belongs to the
 * highest stretch over open air: its top keeps over its underside, and its wall's top over its
 * foot. A roofed face has rock over the air in front of it, which sees the sky under that rock as
 * the volume's air does: in the rings an underside or a top under another stretch, in the volume
 * any face whose air a stretch hangs over. A face behind leaves is the volume's face of anything
 * but leaves that shows through them.
 */
export const BEHIND = 1 << 3;
export const FLAT = 1 << 5;
export const HUNG = 1 << 6;
export const ROOF = 1 << 7;

export const AXES = tgpu.const(d.arrayOf(d.vec3i, 3), [d.vec3i(1, 0, 0), d.vec3i(0, 1, 0), d.vec3i(0, 0, 1)]);

/** A direction's axis: x, y or z. Even directions face along it, odd ones against it. */
export const axisOf = tgpu.fn([d.u32], d.u32)((direction) => {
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

/** Where a point `at` lies on the plane of a face along `axis`, in cells: its pattern's place. */
export const planeOf = (at: d.v3f, axis: number) => {
  'use gpu';
  return std.select(std.select(d.vec2f(at.x, -at.y), d.vec2f(at.x, at.z), axis === 1), d.vec2f(at.z, -at.y), axis === 0);
};

/** A face's shape: its sizes, its direction with its flags, which a leaf's `crown` takes the place of. */
export const shapeOf = (size: d.v2i, direction: number, kind: number, crown: number) => {
  'use gpu';
  const sizes = d.vec2u(size - 1);
  return sizes.x | (sizes.y << SIZE_BITS) | (std.select(direction, direction & 7, leafy(kind)) << DIRECTION_SHIFT) | (crown << GROVE_SHIFT);
};
export const directionOf = (shape: number) => {
  'use gpu';
  return (shape >>> DIRECTION_SHIFT) & 7;
};
export const sizeOf = (shape: number) => {
  'use gpu';
  return d.vec2i(d.i32(shape & SIZE_MASK), d.i32((shape >>> SIZE_BITS) & SIZE_MASK)) + 1;
};
/** How far a face reaches along each axis. */
export const extentOf = (shape: number) => {
  'use gpu';
  const along = sidesOf(directionOf(shape));
  const size = sizeOf(shape);
  return AXES.$[along.x] * size.x + AXES.$[along.y] * size.y;
};
/** How far a face reaches up: its height for a side, nothing for a top or bottom. */
export const upOf = (shape: number) => {
  'use gpu';
  const along = sidesOf(directionOf(shape));
  const size = sizeOf(shape);
  return std.select(std.select(d.i32(0), size.y, along.y === 1), size.x, along.x === 1);
};
/** Whether a face of `kind` carries `flag`: a leaf face's bits there hold its crown instead. */
export const flagged = (shape: number, kind: number, flag: number) => {
  'use gpu';
  return !leafy(kind) && (shape & (d.u32(flag) << DIRECTION_SHIFT)) !== 0;
};

/** A face's shade: its corners' bits, and its kind, region and least corner's `height` over them. */
export const shadeOf = (corners: number, kind: number, region: number, height: number) => {
  'use gpu';
  return corners | kindShade(kind) | (region << REGION_AT) | (height << HEIGHT_AT);
};
export const kindShade = (kind: number) => {
  'use gpu';
  return d.u32(kind) << KIND_AT;
};
export const faceKindOf = (shade: number) => {
  'use gpu';
  return (shade >>> KIND_AT) & 0x1f;
};
export const regionOf = (shade: number) => {
  'use gpu';
  return (shade >>> REGION_AT) & 0xf;
};
/** The height of a face's least corner. */
export const baseOf = (shade: number) => {
  'use gpu';
  return shade >>> HEIGHT_AT;
};
export const lowOf = (face: d.Infer<typeof Face>) => {
  'use gpu';
  return d.vec3i(face.x, d.i32(baseOf(face.shade)), face.z);
};
/** A column's dryness as a face's shade holds it, and the shade's as a share. */
export const dryBits = (column: number) => {
  'use gpu';
  return ((column >>> DRY_SHIFT) & DRY_MASK) << DRY_AT;
};
export const dryOf = (shade: number) => {
  'use gpu';
  return d.f32((shade >>> DRY_AT) & DRY_MASK) / DRY_MASK;
};

/** Occlusion of a face whose corners are all open. */
export const OPEN = 0xff;
/** Occlusion of a corner from the cells beside it: 0 in a closed corner to 3 in the open. */
export const cornerShade = tgpu.fn([d.bool, d.bool, d.bool], d.u32)((a, b, diagonal) => {
  'use gpu';
  if (a && b) return d.u32(0);
  return 3 - d.u32(a) - d.u32(b) - d.u32(diagonal);
});
/** A face's corner shades, first along its first side, then along it again a side further. */
export const occlusionOf = (first: number, second: number, third: number, fourth: number) => {
  'use gpu';
  return first | (second << 2) | (third << 4) | (fourth << 6);
};
/** A side face's corner shades, from its foot's two to its top's, in the order its sides run. */
export const sideShade = tgpu.fn([d.u32, d.u32, d.u32, d.u32, d.bool], d.u32)((footBefore, footAfter, topBefore, topAfter, upright) => {
  'use gpu';
  return std.select(occlusionOf(footBefore, footAfter, topBefore, topAfter), occlusionOf(footBefore, topBefore, footAfter, topAfter), upright);
});
/** A wall's shade from its foot to its top, as the columns in front to either side of it shade its corners as cells would. */
export const wallShade = (before: number, after: number, foot: number, top: number, upright: boolean) => {
  'use gpu';
  return sideShade(
    cornerShade(before > foot, true, before > foot - 1),
    cornerShade(after > foot, true, after > foot - 1),
    cornerShade(before >= top, false, before > top),
    cornerShade(after >= top, false, after > top),
    upright,
  );
};
/** How open a face's shade leaves it at `t` across it, blended from its corners, from 0 to 1. */
export const openAt = (shade: number, t: d.v2f) => {
  'use gpu';
  const near = std.mix(d.f32(shade & 3), d.f32((shade >>> 2) & 3), t.x);
  const far = std.mix(d.f32((shade >>> 4) & 3), d.f32((shade >>> 6) & 3), t.x);
  return std.mix(near, far, t.y) / 3;
};

/**
 * A leaf face's corner bits say where it sits in its crown: the leaf cells under it and over it,
 * 0 to 7 each. Over them, a volume's leaf face holds how many leaf cells deep it lies, to `INNER`;
 * a face of anything else behind leaves carries `BEHIND`.
 */
export const crownBits = (under: number, over: number) => {
  'use gpu';
  return d.u32(std.min(under, 7)) | (d.u32(std.min(over, 7)) << 3);
};
export const crownPlaceOf = (shade: number) => {
  'use gpu';
  return d.vec2f(d.f32(shade & 7), d.f32((shade >>> 3) & 7));
};
export const INNER = 2;
export const DEPTH_AT = 6;
/**
 * A leaf block is cut out of its leaf tile in the volume, its holes closing as a pixel of the tile
 * shrinks from `SHARP[0]` pixels of the drawn picture to `SHARP[1]`, and at the latest from
 * `CUT[0]` cells from the eye to `CUT[1]`, by the largest of the three ways as the hand-over
 * measures: past it a crown is its plain blocks, and the faces behind its leaves, which show only
 * through the holes, go undrawn.
 */
export const SHARP = [4, 2] as const;
export const CUT = [28, 38] as const;
/** How many leaf cells deep a volume face of `kind` lies behind a crown's surface, its leaves' or what they grow from. */
export const depthOf = (shape: number, shade: number, kind: number) => {
  'use gpu';
  return std.select(std.select(d.u32(0), d.u32(1), (shape & (d.u32(BEHIND) << DIRECTION_SHIFT)) !== 0), (shade >>> DEPTH_AT) & 3, leafy(kind));
};

/**
 * A leaf face's crown: below `TURNED` its grove of the four round its middle, as `foliage`
 * places their trunks; from it a recipe cluster's, the way out from its middle to the face's in
 * sixteenths of a turn; from `OAKEN` a world oak's, on the grove's trunk.
 */
export const TURNED = 4;
export const OAKEN = 20;
/** No world tree's trunk: a face listed with it finds its crown itself. */
export const NO_TRUNK = -0x40000000;
const groveOf = (shape: number) => {
  'use gpu';
  return shape >>> GROVE_SHIFT;
};
/** The crown of a recipe cluster's leaf face, `out` the way from the cluster's middle to it. */
export const turnedCrown = (out: d.v2f) => {
  'use gpu';
  return TURNED + (d.u32(std.round((std.atan2(out.y, out.x) / (2 * Math.PI)) * 16 + 16)) % 16);
};
/** Whether a leaf face is a recipe tree's. */
export const grownLeaf = (shape: number) => {
  'use gpu';
  return groveOf(shape) >= TURNED;
};
/** The trunk a leaf face at `at` turns out from: its grove's or world oak's, or for a recipe cluster's a point back towards its middle. */
export const leafTrunk = (shape: number, at: d.v2f) => {
  'use gpu';
  const crown = groveOf(shape);
  const turned = (d.f32(crown - TURNED) / 16) * 2 * Math.PI;
  if (crown >= OAKEN) return foliage.trunkAround(at, crown - OAKEN);
  return std.select(foliage.trunkAround(at, crown), at - d.vec2f(std.cos(turned), std.sin(turned)) * 4, crown >= TURNED);
};
