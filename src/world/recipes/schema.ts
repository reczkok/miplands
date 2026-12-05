import { d, tgpu } from 'typegpu';

/**
 * The recipe trees' tables as the GPU reads them, and the words that name a tree: its template,
 * turn and leaves, packed into the bits the volume, the rings and the twigs share.
 */

/**
 * A template of the library: a recipe built once, which the bench's trees and the world's stand as,
 * turned. Its cells' bounds from the foot, its runs and clusters by first and count, its leaves'
 * lowest and highest cell, its wood's kind, its stamp's first word, how many of its runs, first,
 * the rings draw, its wood as each ring
 * past the finest draws it, by first and count, and its leaves in a few boxes for the rings past the
 * finest, followed by fewer for the farthest: where they start, then how many of each, the first in
 * its low byte. A world tree's runs come thickest first, its trunk first of all.
 */
export const Template = d.struct({
  low: d.vec3i,
  high: d.vec3i,
  runs: d.vec2u,
  clusters: d.vec2u,
  crown: d.vec2i,
  wood: d.u32,
  stamp: d.u32,
  boxed: d.u32,
  rings: d.arrayOf(d.vec2u, 4),
  far: d.vec2u,
});

/**
 * One of the bench's trees: its foot in the world, and its word, as `kindIn` takes it; then its
 * template's bounds, clusters, crown top and the distance at which it clears grove trees.
 */
export const Recipe = d.struct({
  foot: d.vec3i,
  word: d.u32,
  low: d.vec3i,
  high: d.vec3i,
  clusters: d.vec2u,
  crownTop: d.i32,
  clear: d.f32,
});

/** A run of wood, or a vine: a box from the tree's foot, its radius in sixteenths of a cell, its tree and kind. */
export const Run = d.struct({ low: d.vec3f, high: d.vec3f, radius: d.f32, tree: d.u32, kind: d.u32 });
/** A cluster of leaves: a blob round `centre` as wide as `half` each way, or a solid box, and its kind. */
export const Cluster = d.struct({ centre: d.vec3f, half: d.vec3f, box: d.u32, kind: d.u32 });

/** How many trees a square of the index holds at most. */
export const SLOTS = 8;

/** A box from `low` to `high`. */
export const Bounds = d.struct({ low: d.vec3f, high: d.vec3f });
/** A box of whole cells: its first cell and how many it spans each way. */
export const CellBox = d.struct({ low: d.vec3i, size: d.vec3i });

/** How many of the bench's trees the table holds at most. */
export const MAX_TREES = 32;

/** A stamp holds a cell in two bits, sixteen to a word: air, wood, leaf, or a leaf the dents may take. */
export const [WOODEN, LEAFY, DENTED] = [1, 2, 3];

/** How many templates a tree's word can name, in its 8 bits. */
export const TEMPLATES = 1 << 8;
/**
 * A tree's word packs its template in 8 bits, its turn and mirror over that in 3 and its leaves'
 * kind in 5. A listed near tree sets `CARRYING_ONLY`, and `treeAt` packs its template's top over
 * its foot from `TOP_SHIFT`.
 */
export const treeWordOf = (template: number, turn: number, leaves: number) => {
  'use gpu';
  return d.u32(template) | (d.u32(turn) << 8) | (d.u32(leaves) << 11);
};
/** A listed near tree's word bit: it stands past the twigs' fade, so only its stem and carrying wood are drawn. */
export const CARRYING_ONLY = 1 << 16;
export const TOP_SHIFT = 17;
export const treeTemplateOf = (word: number) => {
  'use gpu';
  return word & 0xff;
};
export const treeTurnOf = (word: number) => {
  'use gpu';
  return (word >>> 8) & 7;
};
/** The kind of a tree's leaves, its crown, from its word. */
export const crownOf = (word: number) => {
  'use gpu';
  return (word >>> 11) & 0x1f;
};
/** A tree's template's top over its foot, from the word `treeAt` gives. */
export const treeTopOf = (word: number) => {
  'use gpu';
  return d.i32(d.u32(word) >>> TOP_SHIFT);
};

/** Wood this thick and over fills whole cells. */
export const FULL = 8;

/**
 * The world's trees felled, by the grove square their trunk stands in, each square's tree its own:
 * a bit for each square `FELLED_SQUARES` across round the square `centre`, which the farthest
 * level the volume's trees fill reaches, at its place modulo `FELLED_SQUARES`, so a recentre
 * rewrites the bits and moves none.
 */
export const FELLED_SQUARES = 256;
export const FELLED_HALF = FELLED_SQUARES / 2;
export const Felled = d.struct({ centre: d.vec2i, bits: d.arrayOf(d.u32, (FELLED_SQUARES * FELLED_SQUARES) / 32) });

/** A blob's body is this many boxes, each this far out along each axis, in its half sizes. */
export const LAYERS = 3;
export const LAYER_REACHES = [[1, 0.45, 1], [0.78, 0.7, 0.78], [0.48, 0.95, 0.48]] as const;
export const LAYER_REACH = tgpu.const(d.arrayOf(d.vec3f, LAYERS), LAYER_REACHES.map(([x, y, z]) => d.vec3f(x, y, z)));
