import { d, std } from 'typegpu';
import { VIEW } from '../app/reach.ts';
import { LEVELS } from '../terrain/terrain.ts';

/** The volume, then each level's ring. */
export const REGIONS = LEVELS + 1;
/**
 * From this region out the land is drawn as one surface rather than blocks: each top's corners
 * meet the tops beside it that differ from it by no more than `GENTLE` of the level's cells.
 */
export const SMOOTH = 5;
export const GENTLE = 1.5;
/** From level 4 out, where cliffs are narrower than a cell, slopes up to this many cells a cell smooth, so a range's flanks never stand in blocks. */
export const FLANKS = 4;
/** The first level whose lakes' shores cross its cells: its cells by a lake's lie in quarters. */
export const QUARTERED = SMOOTH - 2;
/** The most a corner moves, in its region's cells, as it smooths into the land and turns into the coarser level's: `FLANKS` of its own and of the coarser level's cells twice over. */
export const TURNS = FLANKS * 3;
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
export const SMOOTH_AT = (() => {
  let region = SMOOTH;
  while (region < REGIONS && FADE * 2 ** (region - 2) < SMOOTH_FROM) region++;
  return region;
})();
/** The first region whose blocks do not slide as they fade: the one that turns into one surface. */
export const SLIDING = SMOOTH_AT - 1;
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
export const KEPT = 16;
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

export const Shown = d.struct({
  levels: d.u32,
  frame: d.u32,
  drawn: d.vec2f,
  focal: d.f32,
  depths: d.vec2f,
  resolved: d.f32,
  twigs: d.u32,
  world: d.f32,
  gi: d.f32,
  giFrom: d.u32,
  /** Live stained-glass jewel tint `(r, g, b, prismMode)`. */
  stain: d.vec4f,
  /** Live architectural metal alloy `(r, g, b, roughness)` for `Kind.gold` (Gold / Iron / Chrome / Copper). */
  metal: d.vec4f,
});
