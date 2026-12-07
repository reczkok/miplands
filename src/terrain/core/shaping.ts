import { d, std, tgpu } from 'typegpu';
import { barky, DRY_MASK, DRY_SHIFT, HEIGHT_MASK, Kind, KIND_MASK, KIND_SHIFT, turfy } from '../../world/cells.ts';
import { ALPINE, bareSlopeAt, GROVE, heightOf, kindOf, SNOW, snowLineAt, STEEP, treeAt, treeOf } from '../../world/land.ts';
import * as perlin from '../../world/perlin.ts';

/** Keep four cells of snow under the surface to match the sides drawn by the rings */
export const groundKind = tgpu.fn(
  [d.u32, d.i32],
  d.u32,
)((surface, depth) => {
  'use gpu';
  if (depth === 0) return surface;
  if (surface === Kind.ash || surface === Kind.clay || (surface === Kind.snow && depth <= 4)) return surface;
  if (depth > 3 || surface === Kind.stone || surface === Kind.snow) return d.u32(Kind.stone);
  return std.select(d.u32(Kind.soil), Kind.sand, surface === Kind.sand);
});

const SLOPES = { coarse: 1.7, gravel: 2.6, ragged: 0.8 };

/** drop excludes neighbouring crowns. around holds the four neighbour heights along x then z */
export const shapedColumn = (column: number, around: d.v4i, drop: number, xz: d.v2f, spacing: number) => {
  'use gpu';
  const kind = kindOf(column);
  const top = heightOf(column);
  const steep = d.f32(drop) / d.f32(spacing);
  // The noon sun faces +z
  const sunward = std.clamp(d.f32(around.z - around.w) / d.f32(spacing), -1, 1);
  const line = snowLineAt(xz, sunward);

  let laid = kind;
  if (turfy(kind) || kind === Kind.gravel || kind === Kind.stone || kind === Kind.snow) {
    laid = std.select(kind, Kind.snow, d.f32(top) > line && steep < STEEP * SNOW.holds);
    const scree = d.f32(top) > ALPINE.bare - 140 && steep > STEEP * SNOW.scree;
    if (steep > bareSlopeAt(d.f32(top)) || (scree && laid !== Kind.snow)) laid = Kind.stone;
  }

  // Eroding grass preserves its tree bits. Snow and bare rock clear them
  if (kind === Kind.grass && laid === kind) {
    const patches = perlin.sample(xz / 19 + 2.7);
    if (steep > SLOPES.coarse + SLOPES.ragged * patches) laid = Kind.coarse;
    if (steep > SLOPES.gravel + SLOPES.ragged * 0.6 * patches) laid = Kind.gravel;
    if (laid !== kind) return (column & ~(d.u32(KIND_MASK) << KIND_SHIFT)) | (laid << KIND_SHIFT);
  }
  if (laid === kind) return column;
  return (column & d.u32(HEIGHT_MASK | (DRY_MASK << DRY_SHIFT))) | (laid << KIND_SHIFT);
};

/** All four cells in a packed word share a grove. Trees can cross its edges from three neighbours */
export const grovesNear = (at: d.v2i) => {
  'use gpu';
  const square = std.bitShiftRight(at, d.vec2u(3));
  const within = at - square * GROVE;
  return d.vec4i(square, std.select(1, -1, within.x < 4), std.select(1, -1, within.y < 4));
};

/** Wood takes precedence over leaves. Leaves fill only air and cannot grow from ash */
export const grownFrom = (have: number, at: d.v2i, y: number, trunk: d.v2i, under: number) => {
  'use gpu';
  const tree = treeOf(under);
  if (tree.tall === 0) return have;
  const kind = treeAt(d.vec3i(at.x - trunk.x, y - heightOf(under), at.y - trunk.y), tree, trunk);
  const wooden = kind === Kind.wood || kind === Kind.bark || barky(kind);
  if (kind !== 0 && (wooden || kindOf(under) !== Kind.ash) && (have === 0 || wooden)) return kind;
  return have;
};
