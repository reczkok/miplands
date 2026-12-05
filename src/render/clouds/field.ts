import { d } from 'typegpu';
import { PHONE } from '../../app/reach.ts';

/** A cube's side in cells. */
export const CUBE = 16;
/**
 * The field's columns a side, wrapped round as the eye moves, and its layers of cubes; where its
 * lowest layer lies, in cells. The lowest and highest layers stay empty, so the light's volume
 * clamps to air.
 */
export const N = 512;
export const LAYERS = 16;
export const BASE_Y = 584;
/** The heights the field's cloud stays between, its blend at the faces included, in cells. */
export const CEILING = BASE_Y + (LAYERS - 0.5) * CUBE;
export const BOTTOM = BASE_Y + 0.5 * CUBE;
/** The field's size in texels of its light's volume: a texel a cube. */
export const DIMS = d.vec3f(N, LAYERS, N);
/** How far from the window's middle the eye strays before it scrolls, and the steps it scrolls by, in cubes. */
export const STRAY = 16;
export const SNAP = 16;
/** The furthest the eye's surely inside the window, in cells: the march of the light stays inside it from any cube drawn. */
export const INSIDE = (N / 2 - STRAY - SNAP) * CUBE;
/**
 * The field's levels of detail, out to the land's own edge, where the air turns everything into the
 * haze under the horizon. The cubes draw out to `NEAR_LEVEL`; past it the fine level draws the same
 * columns as one box each, lit as the cubes are from its columns' runs. Over `MORPH` each two by
 * two of its columns grows into the shape of the coarse level's one column for them, which takes
 * over at the band's end, where the two draw the same.
 */
export const NEAR_LEVEL = 2000;
export const MORPH = [4800, 6400] as const;
/** How far the coarse level reaches, at the end of the band where the land fades into the haze. */
export const FAR_EDGE = 14_800;
/** The far levels' columns a side, how far the eye strays from their middle and by how much they move. */
export const FAR_N = 1024;
export const FAR_STRAY = 8;
export const FAR_SNAP = 8;
/** The wind the field drifts with, in cells a second. */
export const WIND = [3.2, 1.4] as const;
/**
 * How many frames the bakes take to go round the field once, a band of rows a frame: a phone's
 * bands are a quarter as wide, a row of the sun's depth each. It divides every bake's rows.
 */
export const BANDS = PHONE ? 256 : 64;

/** What the field's kernels and drawings read each frame. */
export const Field = d.struct({
  /** Where the wind has carried the field: a point of it lies this far off in the world. */
  drift: d.vec3f,
  /** The window's lowest column, in cubes, and the last frame's. */
  low: d.vec2i,
  was: d.vec2i,
  /** Whether every column grows, as on the first frame: columns follow from where they lie alone, so after that only those scrolled in do. */
  all: d.u32,
  sun: d.vec3f,
  /** The eye, in the field's own cells. */
  eye: d.vec3f,
  /** The far levels' lowest columns, and the last frames'. */
  fine: d.vec2i,
  fineWas: d.vec2i,
  coarse: d.vec2i,
  coarseWas: d.vec2i,
  /** Where each of the bakes' parts ends, in workgroups of one dispatch: the eye's nearest cube, the sun's depth, the far levels' and the land's shadow. */
  split: d.vec4u,
  /** The first row each bake bakes this frame, the sun's depth's, the far levels' and the land shadow's: its band's, or 0 for a bake that goes whole. */
  rows: d.vec3u,
});

/** The window's column that a texel column holds, in cubes, along one axis. */
export const heldAt = (texel: number, low: number) => {
  'use gpu';
  return low + ((texel - low) & (N - 1));
};

/** The far levels' column that a texel column holds, along one axis. */
export const farHeldAt = (texel: number, low: number) => {
  'use gpu';
  return low + ((texel - low) & (FAR_N - 1));
};

export type Window = readonly [number, number];
/** A window's lowest column for the eye at `column`: moved by `snap` once the eye strays past `stray` from its middle. */
export const windowFor = (was: Window | undefined, column: Window, n: number, stray: number, snap: number): Window => {
  if (was && Math.abs(column[0] - (was[0] + n / 2)) <= stray && Math.abs(column[1] - (was[1] + n / 2)) <= stray) return was;
  return [Math.round(column[0] / snap) * snap - n / 2, Math.round(column[1] / snap) * snap - n / 2];
};
