import { randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { GROVE_LEAVES, Kind, leafPlaceOf, leafy } from '../cells.ts';
import * as perlin from '../perlin.ts';
import { GROVE } from './groves.ts';
import { colorOf } from './materials.ts';
import { kept, SEED } from './relief.ts';

/**
 * Stands of trees and their colours: the fields that turn a hillside's aspens gold or its woods
 * deep or light, and the colour of a tree's every part.
 */

/**
 * The stands a world point lies in, each 0 or 1 but for a cell or two at its edge,
 * from fields 140 to 230 cells across, so a hillside holds a few and they read from afar: in x a
 * stand of aspens turned gold, in y a deep green one, in z a light green one of young trees, and
 * in w a stand of spires.
 */
const STANDS = { autumn: 230, tone: 170, spires: 140, broken: 55, edge: 0.03 };
export const standsAt = (xz: d.v2f, blur: number) => {
  'use gpu';
  const p = xz + SEED;
  // Far off, the edges' breaks fade and each edge widens to the pixel, so no stand flickers
  const broken = kept(STANDS.broken, blur);
  const edge = STANDS.edge + blur * 0.03;
  let autumn = perlin.sample(p / STANDS.autumn + 41.3);
  let tone = perlin.sample(p / STANDS.tone + 17.9);
  let spires = perlin.sample(p / STANDS.spires + 61.1);
  // The breaks are read only where they still show
  if (broken > 0) {
    autumn += 0.3 * perlin.sample(p / STANDS.broken + 9.9) * broken;
    tone += 0.25 * perlin.sample(p / STANDS.broken + 2.2) * broken;
    spires += 0.25 * perlin.sample(p / STANDS.broken + 5.4) * broken;
  }
  const gold = std.smoothstep(0.14 - edge, 0.14 + edge, autumn);
  const spired = std.smoothstep(0.18 - edge, 0.18 + edge, spires) * (1 - gold);
  return d.vec4f(
    gold,
    std.max(1 - std.smoothstep(-0.15 - edge, -0.15 + edge, tone), spired) * (1 - gold),
    std.smoothstep(0.15 - edge, 0.15 + edge, tone) * (1 - gold) * (1 - spired),
    spired,
  );
};
/** The gold of a turned aspen's leaves, and how a deep or a light stand changes a crown's green. */
const GOLD = d.vec3f(0.3, 0.19, 0.01);
const DEEP = d.vec3f(0.5, 0.66, 0.8);
const LIGHT = d.vec3f(1.75, 1.5, 0.85);
const lumaOf = (color: d.v3f) => {
  'use gpu';
  return std.dot(color, d.vec3f(0.2126, 0.7152, 0.0722));
};
/**
 * A crown's colour `color` in the stands `stand`, as `standsAt` gives them, as
 * far as it is `broad`leaf: gold at its own lightness where aspens turn, darker in a deep stand
 * and lighter in a young one.
 */
export const standColorOf = (color: d.v3f, stand: d.v4f, broad: number) => {
  'use gpu';
  const gold = GOLD * (lumaOf(color) / lumaOf(colorOf(Kind.leaf)));
  const turned = std.mix(color, gold, stand.x * broad);
  return turned * std.mix(d.vec3f(1), DEEP, stand.y) * std.mix(d.vec3f(1), LIGHT, stand.z);
};

/** The trees' colours: their leaves' by their place in `GROVE_LEAVES`, then their wood's. */
const LEAVES = tgpu.const(d.arrayOf(d.vec3f, GROVE_LEAVES.length + 1), [
  d.vec3f(0.042, 0.112, 0.024),
  d.vec3f(0.02, 0.072, 0.03),
  d.vec3f(0.095, 0.165, 0.035),
  d.vec3f(0.19, 0.11, 0.03),
  d.vec3f(0.055, 0.036, 0.022),
]);

/**
 * A tree part's colour: leaves take the stands' palette and every trunk but a birch's dark bark;
 * the tree in grove `square` moves its value up to 12% either way, and its stand carries a slight
 * tone of its own.
 */
export const treeColorOf = (kind: number, square: d.v2f) => {
  'use gpu';
  const toned = tonedTreeColorOf(kind, square);
  if (!standing(kind)) return toned;
  // The grove's stand, read at its middle, so a crown takes its stand's colour on every level
  return standColorOf(toned, standsAt(square * GROVE + GROVE / 2, d.f32(0)), broadleafOf(kind));
};
/** Whether `treeColorOf` gives `kind` its stand's colour. */
export const standing = (kind: number) => {
  'use gpu';
  return leafy(kind) && kind !== Kind.frond;
};
/** How far a crown of `kind` turns gold with its stand. */
export const broadleafOf = (kind: number) => {
  'use gpu';
  return std.select(d.f32(0), d.f32(1), kind === Kind.leaf || kind === Kind.birch);
};
/** A tree part's colour before its stand's, as `treeColorOf` starts from it. */
export const tonedTreeColorOf = (kind: number, square: d.v2f) => {
  'use gpu';
  if (!(leafy(kind) || kind === Kind.wood) || kind === Kind.frond) return colorOf(kind);
  randf.seed2(square + 0.5);
  const value = 1 + (randf.sample() - 0.5) * 0.24;
  const tone = perlin.sample((square * GROVE + SEED) / 160 + 7.7) * 0.12;
  const color = LEAVES.$[std.select(leafPlaceOf(kind), d.u32(GROVE_LEAVES.length), kind === Kind.wood)];
  return color * value * d.vec3f(1 + tone, 1, 1 - tone);
};
