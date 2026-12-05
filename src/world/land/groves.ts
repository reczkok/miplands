import { randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { Kind, leafKindOf, TREE_SHIFT } from '../cells.ts';

/**
 * The grid of groves, one tree to a square, and the shape of a grove's tree: its packed word in a
 * column, its fir or birch crown cell by cell, and the boxes the far rings draw it with.
 */

/** One tree may stand in each square of `GROVE` columns, its crown inside the square: `1 << GROVE_SHIFT`. */
export const GROVE_SHIFT = 3;
export const GROVE = 1 << GROVE_SHIFT;

/**
 * A column's tree: `tall` trunk cells, 0 for none, standing `offset` columns into its cell and
 * `rise` cells over its top, on the ground of its trunk's own column, so every level draws a
 * grove's tree as the same tree.
 */
const Tree = d.struct({ tall: d.i32, leaf: d.u32, offset: d.vec2i, rise: d.i32 });

/** A box of a tree's shape, from its foot. */
const Part = d.struct({ low: d.vec3i, size: d.vec3i });
/** How many boxes a tree's shape is made of, the trunk first: enough for the tallest fir's tiers and spike. */
export const SHAPE_BOXES = 8;
/**
 * A grove's tree's rolls, from its trunk's column: in its low two bits which way its crown leans,
 * and over them a birch's crown start, whether it grows a lobe, and on which side.
 */
export const turnOf = (trunk: d.v2i) => {
  'use gpu';
  randf.seed2(d.vec2f(std.bitShiftRight(trunk, d.vec2u(GROVE_SHIFT))) + 0.25);
  const lean = d.u32(randf.sample() * 3.99);
  return lean | (d.u32(randf.sample() * 63.99) << 2);
};

/** How high a fir's lowest skirt stands over its foot. */
const PLATE_BASE = 2;
/** The radius of a fir's lowest skirt: 2 on a sapling, 3 to 5 as it grows. */
export const firRadius = (tall: number) => {
  'use gpu';
  return std.clamp(d.i32(std.round(d.f32(tall) * 0.6)), 2, 5);
};
/**
 * A fir's tier `k` of a fir whose lowest skirt has `radius`: its skirt spreads `radius - k` out, and
 * its top a cell over it two less, so every skirt overhangs the top of the tier under it.
 */
const skirtOf = (radius: number, k: number) => {
  'use gpu';
  return std.max(radius - k, 1);
};
const tierTopOf = (radius: number, k: number) => {
  'use gpu';
  return std.max(radius - k - 2, 1);
};
/** Whether a fir's layer `r` out holds the cell `x`, `z` from its trunk: a diamond with its points cut. */
const firHolds = (x: number, z: number, r: number) => {
  'use gpu';
  return std.max(x, z) <= r && x + z <= r + (r >> 1);
};
const Crown = d.struct({ centre: d.vec3f, wide: d.f32, high: d.f32 });
export const birchCrown = (tall: number, turn: number) => {
  'use gpu';
  const lean = d.vec2f(d.f32(turn & 1) * 2 - 1, d.f32((turn >>> 1) & 1) * 2 - 1);
  const grown = std.clamp(d.f32(tall) * 0.2, 1.2, 2.2);
  const wide = std.min(grown * 1.5, 3.6);
  const high = wide * 1.6;
  const trunk = high * 2 * (0.45 / 0.55);
  const bottom = trunk * (0.6 + 0.15 * d.f32((turn >>> 2) & 3));
  const reach = high + (trunk - bottom) / 2;
  const pushed = lean * (wide * 0.12);
  return Crown({ centre: d.vec3f(0.5 + pushed.x, bottom + reach, 0.5 + pushed.y), wide, high: reach });
};
/**
 * One birch in four grows a lobe off the side of its crown.
 */
const lobeOf = (tall: number, turn: number) => {
  'use gpu';
  const crown = birchCrown(tall, turn);
  const side = d.f32((turn >>> 7) & 1) * 2 - 1;
  const out = std.select(d.vec2f(0, side), d.vec2f(side, 0), ((turn >>> 6) & 1) === 1) * crown.wide;
  const grows = ((turn >>> 4) & 3) === 0;
  const centre = crown.centre + d.vec3f(out.x, -crown.high * 0.35, out.y);
  return Crown({ centre, wide: std.select(d.f32(0), 1.6, grows), high: std.select(d.f32(0), 1.2, grows) });
};
/** The first cell and the count of cells whose middles lie within `half` of `centre`. */
const spanOf = (centre: number, half: number) => {
  'use gpu';
  const low = d.i32(std.ceil(centre - half - 0.5));
  return d.vec2i(low, std.max(d.i32(std.floor(centre + half - 0.5)) - low + 1, 1));
};

/**
 * The kind of a tree's cell `offset` from its foot, standing on `trunk`: bark, leaf or air. A fir
 * is a cone of tiers on a trunk, each a wide skirt under a narrower top that the next skirt
 * overhangs, every skirt a diamond whose rim breaks into unequal boughs, some drooping a cell, up
 * to a two-cell spike. A birch fills its crown's boxes and the cells of its ellipsoid, a third
 * of those on its surface rolled out
 * and a few just outside rolled in, per tree and cell. Its boxes, `shapeBox`, are what `faces`
 * draws a far tree with, so a tree keeps its shape when the volume takes it over from a ring.
 */
export const treeAt = tgpu.fn([d.vec3i, Tree, d.vec2i], d.u32)((offset, tree, trunk) => {
  'use gpu';
  const centred = offset.x === 0 && offset.z === 0;
  if (tree.leaf === Kind.fir) {
    const radius = firRadius(tree.tall);
    const top = PLATE_BASE + 2 * radius + 1;
    if (centred && offset.y >= 0) return std.select(std.select(d.u32(0), tree.leaf, offset.y <= top + 2), d.u32(Kind.wood), offset.y <= top);
    const k = offset.y - PLATE_BASE;
    if (k < -1 || k > top - PLATE_BASE) return d.u32(0);
    const x = std.abs(offset.x);
    const z = std.abs(offset.z);
    randf.seed4(d.vec4f(d.vec2f(trunk), d.f32(offset.y), d.f32(offset.x * 16 + offset.z)));
    const roll = randf.sample();
    const bough = x === 0 || z === 0 || x === z;
    if ((k & 1) === 0) {
      // A skirt's rim breaks into unequal boughs: a few of its cells give way to daylight, and
      // along the axes and diagonals some boughs reach a cell past it
      const r = skirtOf(radius, k >> 1);
      const held = firHolds(x, z, r);
      if (r < 2 || firHolds(x, z, r - 1)) return std.select(d.u32(0), tree.leaf, held);
      if (!firHolds(x, z, r + 1)) return d.u32(0);
      if (held) return std.select(tree.leaf, d.u32(0), roll < 0.3);
      return std.select(d.u32(0), tree.leaf, bough && roll < 0.55);
    }
    // Between two skirts: the top of the tier under, and the tips of the skirt over that droop
    const over = skirtOf(radius, (k + 1) >> 1);
    const droops = over >= 2 && firHolds(x, z, over) && !firHolds(x, z, over - 1) && bough && roll < 0.5;
    return std.select(d.u32(0), tree.leaf, (k >= 1 && firHolds(x, z, tierTopOf(radius, (k - 1) >> 1))) || droops);
  }
  const turn = turnOf(trunk);
  const crown = birchCrown(tree.tall, turn);
  if (centred && offset.y >= 0 && d.f32(offset.y) < crown.centre.y) return d.u32(Kind.bark);
  // The crown's boxes are its body, full, as the rings draw it far off
  for (let n = 1; n <= 5; n++) {
    const part = shapeBox(tree.leaf, tree.tall, turn, n);
    if (std.all(std.ge(offset, part.low)) && std.all(std.lt(offset, part.low + part.size))) return tree.leaf;
  }
  const off = (d.vec3f(offset) + 0.5 - crown.centre) / d.vec3f(crown.wide, crown.high, crown.wide);
  const q = std.dot(off, off);
  const lobe = lobeOf(tree.tall, turn);
  const aside = (d.vec3f(offset) + 0.5 - lobe.centre) / std.max(d.vec3f(lobe.wide, lobe.high, lobe.wide), d.vec3f(1e-3));
  const inLobe = lobe.wide > 0 && std.dot(aside, aside) <= 1;
  if (q > 1.35 && !inLobe) return d.u32(0);
  randf.seed4(d.vec4f(d.vec2f(trunk), d.f32(offset.y), d.f32(offset.x * 16 + offset.z)));
  const roll = randf.sample();
  const inner = 1 - 1 / std.min(crown.wide, crown.high);
  if (q <= 1) return std.select(tree.leaf, d.u32(0), q > inner * inner && roll < 0.33);
  if (inLobe) return std.select(tree.leaf, d.u32(0), roll < 0.33);
  return std.select(d.u32(0), tree.leaf, roll < 0.15);
});

/**
 * Box `n` of a tree of `leaf`, `tall` and `turn`, an empty one past its last: a fir's trunk, then
 * one box per tier up to the spike; a birch's trunk, then its crown's hull: a narrow box, a cross of two at its widest, a narrow box over
 * them, and a birch's lobe.
 */
export const shapeBox = (leaf: number, tall: number, turn: number, n: number) => {
  'use gpu';
  let part = Part({ low: d.vec3i(), size: d.vec3i() });
  if (leaf === Kind.fir) {
    const radius = firRadius(tall);
    const tiers = radius + 1;
    const top = PLATE_BASE + 2 * radius + 1;
    const k = d.i32(n) - 1;
    if (n === 0) part = Part({ low: d.vec3i(0, 0, 0), size: d.vec3i(1, top + 1, 1) });
    if (n >= 1 && k < tiers) {
      const r = skirtOf(radius, k);
      part = Part({ low: d.vec3i(-r, PLATE_BASE + 2 * k, -r), size: d.vec3i(2 * r + 1, 2, 2 * r + 1) });
    }
    if (k === tiers) part = Part({ low: d.vec3i(0, top + 1, 0), size: d.vec3i(1, 2, 1) });
    return part;
  }
  const crown = birchCrown(tall, turn);
  const across = spanOf(crown.centre.x, crown.wide);
  const along = spanOf(crown.centre.z, crown.wide);
  const narrowX = spanOf(crown.centre.x, crown.wide * 0.7);
  const narrowZ = spanOf(crown.centre.z, crown.wide * 0.7);
  const up = spanOf(crown.centre.y, crown.high);
  const low = up.x + d.i32(std.round(d.f32(up.y) * 0.25));
  const high = up.x + d.i32(std.round(d.f32(up.y) * 0.75));
  if (n === 0) part = Part({ low: d.vec3i(0, 0, 0), size: d.vec3i(1, d.i32(std.ceil(crown.centre.y)), 1) });
  if (n === 1) part = Part({ low: d.vec3i(narrowX.x, up.x, narrowZ.x), size: d.vec3i(narrowX.y, low - up.x, narrowZ.y) });
  if (n === 2) part = Part({ low: d.vec3i(across.x, low, narrowZ.x), size: d.vec3i(across.y, high - low, narrowZ.y) });
  if (n === 3) part = Part({ low: d.vec3i(narrowX.x, low, along.x), size: d.vec3i(narrowX.y, high - low, along.y) });
  if (n === 4) part = Part({ low: d.vec3i(narrowX.x, high, narrowZ.x), size: d.vec3i(narrowX.y, up.x + up.y - high, narrowZ.y) });
  const lobe = lobeOf(tall, turn);
  if (n === 5 && lobe.wide > 0) {
    const x = spanOf(lobe.centre.x, lobe.wide * 0.65);
    const y = spanOf(lobe.centre.y, lobe.high * 0.6);
    const z = spanOf(lobe.centre.z, lobe.wide * 0.65);
    part = Part({ low: d.vec3i(x.x, y.x, z.x), size: d.vec3i(x.y, y.y, z.y) });
  }
  return part;
};
/**
 * Box `n` of a grove's tree as the coarsest ring that draws trees takes it, an empty one past its
 * last: a birch's trunk, then its crown's hull, as wide as its widest box; a fir's
 * tiers in two boxes from the ground, each as wide as its middle skirt, the upper to the spike.
 */
export const groveBox = (leaf: number, tall: number, turn: number, n: number) => {
  'use gpu';
  let part = Part({ low: d.vec3i(), size: d.vec3i() });
  if (leaf === Kind.fir) {
    const radius = firRadius(tall);
    const tiers = radius + 1;
    const split = tiers >> 1;
    const middle = PLATE_BASE + 2 * split;
    const r = skirtOf(radius, std.select(split + ((tiers - split) >> 1), split >> 1, n === 0));
    if (n === 0) part = Part({ low: d.vec3i(-r, 0, -r), size: d.vec3i(2 * r + 1, middle, 2 * r + 1) });
    if (n === 1) part = Part({ low: d.vec3i(-r, middle, -r), size: d.vec3i(2 * r + 1, PLATE_BASE + 2 * radius + 4 - middle, 2 * r + 1) });
    return part;
  }
  let low = d.vec3i(64);
  let high = d.vec3i(-64);
  for (let k = d.u32(1); k < SHAPE_BOXES; k++) {
    const box = shapeBox(leaf, tall, turn, k);
    if (box.size.y <= 0) continue;
    low = std.min(low, box.low);
    high = std.max(high, box.low + box.size);
  }
  if (n === 0) part = shapeBox(leaf, tall, turn, 0);
  if (n === 1) part = Part({ low, size: high - low });
  return part;
};
/** The tree of a packed column. */
export const treeOf = tgpu.fn([d.u32], Tree)((column) => {
  'use gpu';
  const bits = column >>> TREE_SHIFT;
  const tall = d.i32(bits & 0x7);
  return Tree({
    tall: std.select(d.i32(0), tall + 3, tall > 0),
    leaf: leafKindOf((bits >>> 3) & 0x3),
    offset: d.vec2i(d.i32((bits >>> 5) & 0x3), d.i32((bits >>> 7) & 0x3)),
    rise: d.i32(column) >> 28,
  });
});
