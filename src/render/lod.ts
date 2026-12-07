import { d, std } from 'typegpu';
import { VIEW } from '../app/reach.ts';
import { LEVELS, spacingOf } from '../terrain/terrain.ts';

/** The volume plus one ring per level */
export const REGIONS = LEVELS + 1;
/** From this region out, tops join neighbours within `GENTLE` cells into one smooth surface */
export const SMOOTH = 5;
export const GENTLE = 1.5;
/** From level 4 out cliffs are narrower than a cell, so slopes up to this many cells per cell smooth too */
export const FLANKS = 4;
/** First level whose lake shores cross its cells, so cells next to lakes split into quarters */
export const QUARTERED = SMOOTH - 2;
/** Max corner travel in region cells while smoothing and morphing into the coarser level */
export const TURNS = FLANKS * 3;
/**
 * Each ring covers its whole map, under the finer rings too. Past `FADE` finer-level cells from
 * the eye the two levels dither across a `FADING` band, so both exist whichever way they stepped
 */
export const FADE = 96 * VIEW;
export const FADING = 18 * VIEW;
/** Distance in cells where far land switches from blocks to one smooth surface */
const SMOOTH_FROM = 6000;
/** First region drawn as one surface: the first whose map starts at or past `SMOOTH_FROM`, never nearer than `SMOOTH` */
export const SMOOTH_AT = (() => {
  let region = SMOOTH;
  while (region < REGIONS && FADE * 2 ** (region - 2) < SMOOTH_FROM) region++;
  return region;
})();
/** First region whose blocks do not slide as they fade */
export const SLIDING = SMOOTH_AT - 1;
/** Past this many cells every pixel belongs to the smooth far land */
export const CROWNS_REACH = FADE * 2 ** (SLIDING - 1);
/** 0..1 fade of land at `reach` from `level` towards the next coarser one. Read by both land rings and water levels */
export const fadeOf = (level: number, reach: number) => {
  'use gpu';
  return std.saturate((reach / spacingOf(level) - FADE) / FADING);
};
/**
 * `hdr` alpha contract read by water through `keptOf`: a whole value in `KEPT..KEPT + LEVELS - 1`
 * is the level the land drew. Anything else means no land level drew the pixel alone and water picks
 * its level from depth. Alpha is never coverage, so any other opaque pass writes below 16 (e.g. 1)
 * or leaves it untouched
 */
export const KEPT = 16;
/** Level the land at a pixel came from, or -1 */
export const keptOf = (alpha: number) => {
  'use gpu';
  const level = alpha - KEPT;
  return std.select(-1, d.i32(level), level >= 0 && level < LEVELS && std.fract(level) === 0);
};
/**
 * Distance band in cells where the volume hands over to level 0's ring, measured as the max over
 * side, top and floor. It sits well inside the volume so the hand-over stays put as the volume moves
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
  /** Bit 0: the world holds at least one `Kind.stained` block. Fits in the padding before `stain` */
  flags: d.u32,
  stain: d.vec4f,
  metal: d.vec4f,
});
