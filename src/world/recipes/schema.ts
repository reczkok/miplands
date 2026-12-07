import { d, tgpu } from 'typegpu';

/**
 * Template bounds are relative to the foot. Run and cluster ranges store (first, count).
 * far points to the leaf boxes and packs both counts into bytes, nearer boxes first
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

/** Bench instance. clear is the exclusion radius for generated grove trees */
export const Recipe = d.struct({
  foot: d.vec3i,
  word: d.u32,
  low: d.vec3i,
  high: d.vec3i,
  clusters: d.vec2u,
  crownTop: d.i32,
  clear: d.f32,
});

/** Bounds are relative to the tree's foot. Radius is in sixteenths of a cell */
export const Run = d.struct({ low: d.vec3f, high: d.vec3f, radius: d.f32, tree: d.u32, kind: d.u32 });
export const Cluster = d.struct({ centre: d.vec3f, half: d.vec3f, box: d.u32, kind: d.u32 });

export const Bounds = d.struct({ low: d.vec3f, high: d.vec3f });
export const CellBox = d.struct({ low: d.vec3i, size: d.vec3i });

/** Tree slots per spatial index square */
export const SLOTS = 8;

export const MAX_TREES = 32;

/** Two bits per stamp cell. Zero is air, DENTED is a leaf eligible for removal */
export const [WOODEN, LEAFY, DENTED] = [1, 2, 3];

export const TEMPLATES = 1 << 8;
/** Outside the twig fade, render only the stem and the branches supporting the crown */
export const CARRYING_ONLY = 1 << 16;
export const TOP_SHIFT = 17;
/** Low to high: 8 template bits, 3 rotation and mirror bits, then 5 leaf-kind bits */
export const treeWordOf = (template: number, turn: number, leaves: number) => {
  'use gpu';
  return d.u32(template) | (d.u32(turn) << 8) | (d.u32(leaves) << 11);
};
export const treeTemplateOf = (word: number) => {
  'use gpu';
  return word & 0xff;
};
export const treeTurnOf = (word: number) => {
  'use gpu';
  return (word >>> 8) & 7;
};
export const crownOf = (word: number) => {
  'use gpu';
  return (word >>> 11) & 0x1f;
};
export const treeTopOf = (word: number) => {
  'use gpu';
  return d.i32(d.u32(word) >>> TOP_SHIFT);
};

/** At this radius wood fills whole cells */
export const FULL = 8;

/** One bit per grove square. Modulo addressing keeps bit positions stable when the window recentres */
export const FELLED_SQUARES = 256;
export const FELLED_HALF = FELLED_SQUARES / 2;
export const Felled = d.struct({ centre: d.vec2i, bits: d.arrayOf(d.u32, (FELLED_SQUARES * FELLED_SQUARES) / 32) });

export const LAYERS = 3;
export const LAYER_REACHES = [
  [1, 0.45, 1],
  [0.78, 0.7, 0.78],
  [0.48, 0.95, 0.48],
] as const;
export const LAYER_REACH = tgpu.const(
  d.arrayOf(d.vec3f, LAYERS),
  LAYER_REACHES.map(([x, y, z]) => d.vec3f(x, y, z)),
);
