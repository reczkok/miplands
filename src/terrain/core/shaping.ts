import { d, std, tgpu } from 'typegpu';
import { barky, DRY_MASK, DRY_SHIFT, HEIGHT_MASK, Kind, KIND_MASK, KIND_SHIFT, turfy } from '../../world/cells.ts';
import { ALPINE, bareSlopeAt, GROVE, heightOf, kindOf, SNOW, snowLineAt, STEEP, treeAt, treeOf } from '../../world/land.ts';
import * as perlin from '../../world/perlin.ts';

/**
 * The kind of a ground cell `depth` cells under a surface of `surface`: snow lies four cells deep,
 * as a ring's side shows it, so a snowfield's steps are snow to their foot.
 */
export const groundKind = tgpu.fn([d.u32, d.i32], d.u32)((surface, depth) => {
  'use gpu';
  if (depth === 0) return surface;
  if (surface === Kind.ash || surface === Kind.clay || (surface === Kind.snow && depth <= 4)) return surface;
  if (depth > 3 || surface === Kind.stone || surface === Kind.snow) return d.u32(Kind.stone);
  return std.select(d.u32(Kind.soil), d.u32(Kind.sand), surface === Kind.sand);
});

/** The slopes, in cells per cell, over which turf wears to coarse dirt and to gravel, ragged by `ragged` either way. */
const SLOPES = { coarse: 1.7, gravel: 2.6, ragged: 0.8 };

/**
 * A column of a level's map `spacing` wide as shaping leaves it, from its neighbours' heights by x
 * then z and its steepest drop to one that is not a crown: snow over the heights, and rock bared on
 * cliffs and high slopes. A column whose kind changes loses its tree.
 */
export const shapedColumn = (column: number, around: d.v4i, drop: number, xz: d.v2f, spacing: number) => {
  'use gpu';
  const kind = kindOf(column);
  const top = heightOf(column);
  const steep = d.f32(drop) / d.f32(spacing);
  // How far the slope faces the noon sun, towards +z
  const sunward = std.clamp(d.f32(around.z - around.w) / d.f32(spacing), -1, 1);
  const line = snowLineAt(xz, sunward);
  let laid = kind;
  if (turfy(kind) || kind === Kind.gravel || kind === Kind.stone || kind === Kind.snow) {
    laid = std.select(kind, d.u32(Kind.snow), d.f32(top) > line && steep < STEEP * SNOW.holds);
    const scree = d.f32(top) > ALPINE.bare - 140 && steep > STEEP * SNOW.scree;
    if (steep > bareSlopeAt(d.f32(top)) || (scree && laid !== Kind.snow)) laid = Kind.stone;
  }
  // Where the ground varies, open turf on a slope wears to coarse dirt, and steeper to gravel, in
  // patches; a tree on it stands
  if (kind === Kind.grass && laid === kind) {
    const patches = perlin.sample(xz / 19 + 2.7);
    if (steep > SLOPES.coarse + SLOPES.ragged * patches) laid = Kind.coarse;
    if (steep > SLOPES.gravel + SLOPES.ragged * 0.6 * patches) laid = Kind.gravel;
    if (laid !== kind) return (column & ~(d.u32(KIND_MASK) << KIND_SHIFT)) | (laid << KIND_SHIFT);
  }
  if (laid === kind) return column;
  return (column & d.u32(HEIGHT_MASK | (DRY_MASK << DRY_SHIFT))) | (laid << KIND_SHIFT);
};

/**
 * The first of the four groves whose trees can reach a word of four cells from column `at`, and the
 * ways to the other three along x and z: a word's cells share a grove, and a trunk off the lattice
 * reaches across its square's edge, so the nearest three beside it are read too.
 */
export const grovesNear = (at: d.v2i) => {
  'use gpu';
  const square = std.bitShiftRight(at, d.vec2u(3));
  const within = at - square * GROVE;
  return d.vec4i(square, std.select(1, -1, within.x < 4), std.select(1, -1, within.y < 4));
};

/**
 * What a cell over the ground at column `at`, `y` high, holding `have` from the trees before,
 * takes from the tree of the shaped column `under` whose trunk stands at `trunk`: a trunk's wood
 * over any leaves, and leaves only into air, none on burnt ground.
 */
export const grownFrom = (have: number, at: d.v2i, y: number, trunk: d.v2i, under: number) => {
  'use gpu';
  const tree = treeOf(under);
  if (tree.tall === 0) return have;
  const kind = treeAt(d.vec3i(at.x - trunk.x, y - heightOf(under), at.y - trunk.y), tree, trunk);
  const wooden = kind === Kind.wood || kind === Kind.bark || barky(kind);
  if (kind !== 0 && (wooden || kindOf(under) !== Kind.ash) && (have === 0 || wooden)) return kind;
  return have;
};
