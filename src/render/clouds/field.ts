import { d } from 'typegpu';
import { PHONE } from '../../app/reach.ts';

export const CUBE = 16;
/** The first and last layers stay empty so vertical texture clamping samples air */
export const N = 512;
export const LAYERS = 16;
export const BASE_Y = 584;
export const CEILING = BASE_Y + (LAYERS - 0.5) * CUBE;
export const BOTTOM = BASE_Y + 0.5 * CUBE;
export const DIMS = d.vec3f(N, LAYERS, N);

/** Scroll in whole cubes when the eye passes the threshold */
export const STRAY = 16;
export const SNAP = 16;
/** Light rays from any drawn cube must stay inside the field */
export const INSIDE = (N / 2 - STRAY - SNAP) * CUBE;

/** Four fine columns morph into one coarse box. Their shapes match where the coarse level takes over */
export const NEAR_LEVEL = 2000;
export const MORPH = [4800, 6400] as const;
export const FAR_EDGE = 14_800;
export const FAR_N = 1024;
export const FAR_STRAY = 8;
export const FAR_SNAP = 8;

/** The wind the field drifts with, in cells a second */
export const WIND = [3.2, 1.4] as const;
/** Width of the pushed-out cloud collar round a big blast's cleared eye, in cubes */
export const BLAST_RING = 20;
/** Each frame updates one band. BANDS must divide the row count of every bake */
export const BANDS = PHONE ? 256 : 64;

export const Field = d.struct({
  drift: d.vec3f,
  /** The window's lowest column, in cubes, and the last frame's */
  low: d.vec2i,
  was: d.vec2i,
  /** The first frame grows all columns. Later frames grow only newly exposed columns */
  all: d.u32,
  sun: d.vec3f,
  /** The eye, in the field's own cells */
  eye: d.vec3f,
  fine: d.vec2i,
  fineWas: d.vec2i,
  coarse: d.vec2i,
  coarseWas: d.vec2i,
  /** Cumulative workgroup counts for eye search, near sun, far sun and ground shadow */
  split: d.vec4u,
  /** Starting rows for the near sun, far sun and ground shadow bakes */
  rows: d.vec3u,
  /** Active big-blast clearing in field-cube coordinates: (cx, cz, clearRadius, push) */
  blast: d.vec4f,
  /** Previous blast footprint so columns vacated as the eye heals grow back */
  blastWas: d.vec4f,
});

/** The window's column that a texel column holds, in cubes, along one axis */
export const heldAt = (texel: number, low: number) => {
  'use gpu';
  return low + ((texel - low) & (N - 1));
};

export const farHeldAt = (texel: number, low: number) => {
  'use gpu';
  return low + ((texel - low) & (FAR_N - 1));
};

const hitsBlast = (x: number, z: number, width: number, height: number, blast: d.v4f) => {
  'use gpu';
  if (blast.z <= 0 && blast.w <= 0) return false;
  const reach = blast.z + BLAST_RING + 5;
  return (
    d.f32(x + width) >= blast.x - reach &&
    d.f32(x) <= blast.x + reach &&
    d.f32(z + height) >= blast.y - reach &&
    d.f32(z) <= blast.y + reach
  );
};

/** Whether a column span `[x, x + width) × [z, z + height)` overlaps the current or previous blast footprint */
export const touchesBlast = (x: number, z: number, width: number, height: number, blast: d.v4f, was: d.v4f) => {
  'use gpu';
  return hitsBlast(x, z, width, height, blast) || hitsBlast(x, z, width, height, was);
};

export type Window = readonly [number, number];
/** A window's lowest column for the eye at `column`: moved by `snap` once the eye strays past `stray` from its middle */
export const windowFor = (was: Window | undefined, column: Window, n: number, stray: number, snap: number): Window => {
  if (was && Math.abs(column[0] - (was[0] + n / 2)) <= stray && Math.abs(column[1] - (was[1] + n / 2)) <= stray) return was;
  return [Math.round(column[0] / snap) * snap - n / 2, Math.round(column[1] / snap) * snap - n / 2];
};
