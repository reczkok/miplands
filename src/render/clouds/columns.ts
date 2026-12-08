import { perlin2d, randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { BLAST_RING, LAYERS } from './field.ts';

/** Regions of cloud: how broad they are, in cubes, and how their noise maps to clear sky (0) through scattered puffs to dense fields (1) */
const REGION = 300;
const CLEAR = -0.1;
const DENSE = 0.35;
const FLOOR_WAVE = 420;
/** The heaps' and puffs' seed lattices, in cubes */
const HEAP = 16;
const PUFF = 5;
const CLUMP = 70;
/** How round a heap stands, from 1 for a dome stepping down in even rings to lower for steeper sides and a broader top; how broad its top's lumps are, in cubes */
const BULGE = 0.6;
const LUMPS = 4.5;

const coverAt = (at: d.v2f) => {
  'use gpu';
  const broad = perlin2d.sample(at / REGION);
  const detail = perlin2d.sample(at * (3.1 / REGION) + d.vec2f(17.3, 4.1));
  return std.smoothstep(CLEAR, DENSE, broad + detail * 0.3);
};

export const floorAt = (column: d.v2f) => {
  'use gpu';
  return std.clamp(std.round(2 + perlin2d.sample(column / FLOOR_WAVE + d.vec2f(5.3, 9.1)) * 2.4), 1, 3);
};

/** Normalised elliptical radius is zero at the centre and one at the rim */
const ellipse = (column: d.v2f, middle: d.v2f, radius: number, stretch: number, turn: number) => {
  'use gpu';
  const off = column - middle;
  const c = std.cos(turn);
  const s = std.sin(turn);
  return std.length(d.vec2f(off.x * c + off.y * s, (off.y * c - off.x * s) / stretch)) / radius;
};

/** Flatten the 3×3 seed neighbourhood to avoid nested constant loops on drivers that fully unroll them */
const aroundOf = (i: number) => {
  'use gpu';
  return d.vec2f((i % 3) - 1, std.intdiv(i, 3) - 1);
};

/** How many layers of heaped cloud stand on a column, in cubes, from the heaps whose seeds lie round it */
const heapsAt = (column: d.v2f) => {
  'use gpu';
  const cell = std.floor(column / HEAP);
  const at = column + 0.5;
  let height = d.f32(0);
  for (let i = 0; i < 9; i++) {
    const seed = cell + aroundOf(i);
    const middleOf = (seed + 0.5) * HEAP;
    // Heaps gather into banks and leave gaps between them, even where the sky is densest
    const clump = std.smoothstep(-0.25, 0.2, perlin2d.sample(middleOf / CLUMP + d.vec2f(3.3, 12.7)));
    const cover = coverAt(middleOf) * std.mix(0.25, 1.15, clump);
    randf.seed2(seed * 0.7311 + d.vec2f(0.17, 0.53));
    for (let k = 0; k < 2; k++) {
      const born = randf.sample();
      const middle = (seed + 0.1 + d.vec2f(randf.sample(), randf.sample()) * 0.8) * HEAP;
      let radius = std.mix(0.25, 0.6, randf.sample()) * HEAP * std.mix(0.45, 1.1, cover);
      const stretch = std.mix(0.62, 1, randf.sample());
      const turn = randf.sample() * Math.PI;
      let top = std.min(radius * std.mix(0.65, 1.1, randf.sample()), 11);
      if (randf.sample() < 0.1 * cover) {
        radius *= 0.55;
        top *= 1.8;
      }
      const side = randf.sample() * Math.PI * 2;
      const spread = std.mix(1.6, 2.6, randf.sample());
      if (born < cover * (0.95 - 0.4 * d.f32(k))) {
        const far = ellipse(at, middle, radius, stretch, turn);
        if (far < 1) height = std.max(height, top * std.pow(1 - far * far, BULGE));
        for (let lump = 0; lump < 2; lump++) {
          const angle = side + d.f32(lump) * spread;
          const off = d.vec2f(std.cos(angle), std.sin(angle)) * (radius * 0.75);
          const near = std.length(at - middle - off) / (radius * 0.5);
          if (near < 1) height = std.max(height, top * 0.7 * std.pow(1 - near * near, BULGE));
        }
      }
    }
  }
  return height;
};

/** How many layers of small puffs stand on a column: one to three cubes across, where the sky is fair */
const puffsAt = (column: d.v2f) => {
  'use gpu';
  const cell = std.floor(column / PUFF);
  let height = d.f32(0);
  for (let i = 0; i < 9; i++) {
    const seed = cell + aroundOf(i);
    const cover = coverAt((seed + 0.5) * PUFF);
    const flock = std.smoothstep(0.05, 0.35, perlin2d.sample(seed / 9 + d.vec2f(41.2, 7.9)));
    const fair = 0.3 * flock * std.smoothstep(0.02, 0.2, cover) * (1 - std.smoothstep(0.45, 0.8, cover));
    randf.seed2(seed * 1.913 + d.vec2f(3.71, 0.29));
    const born = randf.sample();
    const middle = (seed + 0.2 + d.vec2f(randf.sample(), randf.sample()) * 0.6) * PUFF;
    const radius = std.mix(0.6, 1.7, randf.sample());
    const top = std.mix(0.8, 2.2, randf.sample());
    const far = std.length(column + 0.5 - middle) / radius;
    if (born < fair && far < 1) height = std.max(height, top * (1 - far * far));
  }
  return height;
};

/** Which layers of a column hold cloud, as bits: heaps whose height steps down to a ragged rim on a mostly flat floor, and puffs */
export const columnAt = (column: d.v2f) => {
  'use gpu';
  randf.seed2(column * 0.389 + d.vec2f(7.7, 1.3));
  let height = heapsAt(column);
  height *=
    1 + perlin2d.sample(column / LUMPS + d.vec2f(23.1, 5.7)) * 0.45 + perlin2d.sample(column / (LUMPS * 0.45) + d.vec2f(2.9, 31.3)) * 0.3;
  height = height * (0.85 + randf.sample() * 0.3) + (randf.sample() - 0.5) * (1.5 + height * 0.22);
  if (height < 1.5) height = 0;
  const layers = std.max(std.round(height), std.round(puffsAt(column)));
  const floor = d.u32(floorAt(column));
  const top = std.min(floor + d.u32(layers), d.u32(LAYERS - 1));
  if (top <= floor) return d.u32(0);
  return ((d.u32(1) << top) - 1) & ~((d.u32(1) << floor) - 1);
};

/** Clears a ragged eye round a big blast and shoves neighbouring cloud radially outward */
export const blastedColumn = (column: d.v2f, blast: d.v4f) => {
  'use gpu';
  if (blast.z <= 0 && blast.w <= 0) return columnAt(column);
  const off = column + 0.5 - blast.xy;
  const r = std.length(off);
  const outer = blast.z + BLAST_RING;
  if (r >= outer + 4) return columnAt(column);
  const wobble = perlin2d.sample(column / 10 + d.vec2f(11.3, 4.7)) * 3.2;
  const re = r + wobble;
  if (re < blast.z) return d.u32(0);
  const u = std.saturate((re - blast.z) / BLAST_RING);
  const shift = (1 - u) * (1 - u) * blast.w;
  const dir = off / std.max(r, 1e-4);
  // Snap the advected sample to integer columns so pushed heaps keep their hashes across frames
  const mask = columnAt(std.floor(column - dir * shift + 0.5));
  if (mask === 0 || u > 0.25) return mask;
  const keep = std.smoothstep(0, 0.25, u);
  const low = std.countTrailingZeros(mask);
  const high = 32 - std.countLeadingZeros(mask);
  const layers = d.u32(std.round(d.f32(high - low) * keep));
  if (layers === 0) return d.u32(0);
  return ((d.u32(1) << (low + layers)) - 1) & ~((d.u32(1) << low) - 1);
};

/**
 * A column's run of layers, from the lowest it holds to the one over its highest, in eighths of a
 * layer, a byte each; an empty run is 0
 */
export const runOf = (mask: number) => {
  'use gpu';
  if (mask === 0) return d.u32(0);
  return (std.countTrailingZeros(mask) * 8) | (((32 - std.countLeadingZeros(mask)) * 8) << 8);
};
export const floorOf = (run: number) => {
  'use gpu';
  return d.f32(run & 255) / 8;
};
export const topOf = (run: number) => {
  'use gpu';
  return d.f32((run >>> 8) & 255) / 8;
};
/** A far column's share of cloud at a layer's height, its floor and top blended as the cubes' are */
export const heldIn = (run: number, layer: number) => {
  'use gpu';
  if (run === 0) return d.f32(0);
  return (
    std.smoothstep(floorOf(run) - 0.375, floorOf(run) + 0.375, layer) * (1 - std.smoothstep(topOf(run) - 0.375, topOf(run) + 0.375, layer))
  );
};
