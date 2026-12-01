import { environment, exposure, instances, readback, shading, type Frame } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuBuffer, type TgpuRoot, type UniformFlag } from 'typegpu';
import type { Boxes } from './boxes.ts';
import type { Weather } from './sheet.ts';

/**
 * Low heaped cloud over the land: a field of 16-cell cubes around the eye, grown on the GPU from
 * seeds scattered by how cloudy a region is, drifting with the wind. Its cubes that face the air
 * draw as raster boxes, so their stepped outline is exact at full resolution, and each is shaded
 * from the field's volume rather than its faces: by how deep a point lies in the cloud towards the
 * sun, how high it stands in its heap, and how thin the cloud is along the ray at its edges.
 */

/** A cube's side in cells. */
export const CUBE = 16;
/**
 * The field's columns a side, wrapped round as the eye moves, and its layers of cubes; where its
 * lowest layer lies, in cells. The lowest and highest layers stay empty, so the light's volume
 * clamps to air.
 */
const N = 512;
/** The words of four columns' bytes across the field. */
const WORDS = N / 4;
const LAYERS = 16;
export const BASE_Y = 584;
/** How far from the window's middle the eye strays before it scrolls, and the steps it scrolls by, in cubes. */
const STRAY = 16;
const SNAP = 16;
/** The furthest the eye's surely inside the window, in cells: the march of the light stays inside it from any cube drawn. */
const INSIDE = (N / 2 - STRAY - SNAP) * CUBE;
/**
 * The field's levels of detail, out to the land's own edge, where the air turns everything into the
 * haze under the horizon. The cubes draw out to `NEAR_LEVEL`; past it the fine level draws the same
 * columns as one box each, lit as the cubes are from its columns' runs. Over `MORPH` each two by
 * two of its columns grows into the shape of the coarse level's one column for them, which takes
 * over at the band's end, where the two draw the same.
 */
const NEAR_LEVEL = 2000;
const MORPH = [4800, 6400] as const;
/** How far the coarse level reaches, at the end of the band where the land fades into the haze. */
const FAR_EDGE = 14_800;
/** The far levels' columns a side, how far the eye strays from their middle and by how much they move. */
const FAR_N = 1024;
const FAR_STRAY = 8;
const FAR_SNAP = 8;
/**
 * The bands each far level lists, out of which the eye strays no further than their margin
 * before the level gathers again: the fine level's by distance, the coarse level's by distance
 * and out to its edge along x and z, as the land's edge lies.
 */
const FINE_BAND = [NEAR_LEVEL - 2 * (FAR_STRAY + FAR_SNAP) * CUBE, MORPH[1] + 2 * CUBE + 2 * (FAR_STRAY + FAR_SNAP) * CUBE] as const;
const COARSE_BAND = [MORPH[1] - 4 * (FAR_STRAY + FAR_SNAP) * CUBE, FAR_EDGE + 4 * (FAR_STRAY + FAR_SNAP) * CUBE] as const;
/**
 * Within `BAKED_REACH` the far levels' sun depth past the near steps is baked as the cubes' is;
 * past it, out where the fine level's window ends, it is marched in `FAR_STEPS`.
 */
const FAR_STEPS = 6;
const BAKED_REACH = [7000, 7800] as const;
/** The land's shadow's reach. */
const SHADOW_REACH = [2700, 3200] as const;
/**
 * The most the field lists: cubes facing the air, and the fine and the coarse level's columns.
 * Each is a budget: past it the rest go unlisted until the next gather, and `capacity` reports
 * them.
 */
export const ROOMS = { cubes: 80_000, fine: 200_000, coarse: 200_000 } as const;
export type Rooms = { readonly [K in keyof typeof ROOMS]: number };
/** The wind the field drifts with, in cells a second. */
const WIND = [3.2, 1.4] as const;

/** Regions of cloud: how broad they are, in cubes, and how their noise maps to clear sky (0) through scattered puffs to dense fields (1). */
const REGION = 300;
const CLEAR = -0.1;
const DENSE = 0.35;
/** How broad the floor's rises are, in cubes. */
const FLOOR_WAVE = 420;
/** The heaps' and puffs' seed lattices, in cubes. */
const HEAP = 16;
const PUFF = 5;
/** How broad the banks heaps gather into are, in cubes. */
const CLUMP = 70;
/** How round a heap stands, from 1 for a dome stepping down in even rings to lower for steeper sides and a broader top; how broad its top's lumps are, in cubes. */
const BULGE = 0.6;
const LUMPS = 4.5;

/** The sun's warmth on what it reaches through little cloud when low, and the zenith's blue the sky lends the shade. */
const WARM = d.vec3f(1.35, 0.9, 0.52);
const BLUE = 0.7;
/**
 * A high sun's light scattered on into the cloud, as a share of the direct light, and how fast it
 * fades with depth: it carries a noon cloud's flanks, so its sky fill drops away there, while the
 * belly, deep under the whole column, stays grey. It grows in as the sun climbs between the
 * heights `HIGH_SUN`, so a low sun's look keeps none of it.
 */
const SCATTERED = 1.6;
/** How much brighter a high sun lights the cloud, as `NOON_LIT` does the sheet, so a noon cloud stands white beside the brighter land. */
const NOON_LIT = 1.5;
const SCATTER_THINS = 0.12;
const HIGH_SUN = [0.35, 0.75] as const;
/** The share of the sun a full shadow takes from the land, and the sun's heights over which it fades in. */
const SHADE = 0.8;
const LOW_SUN = [0.06, 0.2] as const;
/** The land's shadow map: its texels a cube, its steps up through the field, and how many frames it takes to bake it whole. */
const SHADOW_FINE = 2;
const SHADOW_TEXELS = N * SHADOW_FINE;
const SHADOW_STEPS = 40;
const BANDS = 64;
/** The lowest sun the shadow map is baked for: under it the shadow has faded out. */
const SHADOW_SUN = LOW_SUN[0];
/**
 * How near the eye a cube stops being drawn, and how near every cube draws, its far side too, so
 * from inside a heap its walls show round the eye, in cells.
 */
const NEAR_CUT = 1;
const CAVE = 160;
/**
 * The veil of being inside a cloud: none until the eye is in a cube, thickening as it goes deeper
 * over `VEIL_DEEP` cells to at most `VEIL_MOST`, the cloud's light inside it dimmed by `VEIL_DIM`
 * and greyed by `VEIL_GREY`.
 */
const VEIL_DEEP = 48;
const VEIL_MOST = 0.7;
/**
 * From inside a cloud, or near enough a cube that the camera's near plane, at most 3 cells out,
 * may cut its face away, the most the cloud between the eye and a cube's face veils it, over how
 * many steps.
 */
const WALLS_NEAR = 4;
const WALLS_MOST = 0.6;
const WALL_STEPS = 8;
const VEIL_DIM = 0.8;
const VEIL_GREY = 0.35;
/** The sun's light a lone cube's corner sends back, as a share of a broad heap's. */
const POWDER = 0.72;
/** How thick a full cube is, per cube, to the sun's light and to the eye's. */
const SIGMA = 1.3;
const SEEN = 0.8;
/** The steps of the march towards the sun: the first's length in cubes, and how much longer each next one is. */
const STEPS = 20;
/** The steps of the march towards the eye, reaching as far as `STEPS` would. */
const EYE_STEPS = 10;
/** The heights the field's cloud stays between, its blend at the faces included, in cells. */
const CEILING = BASE_Y + (LAYERS - 0.5) * CUBE;
const BOTTOM = BASE_Y + 0.5 * CUBE;
/** How deep, in cells of full cloud, the march towards the eye goes before the thin edges' light it finds is too faint to see. */
const OPAQUE = 8 * CUBE;
const FIRST = 0.15;
const GROWS = 0.1;
/**
 * The sun's optical depth through the field, baked a texel each two columns and each layer: past
 * the march's first `NEAR_STEPS`, which stay per pixel so a step's shadow falls crisp on the faces
 * under it, a point reads the rest of the march from there, baked in `SUN_STEPS` even steps.
 */
const SUN_FINE = 2;
const SUN_TEXELS = N / SUN_FINE;
const NEAR_STEPS = 6;
const SUN_STEPS = 24;
/** The far levels' baked sun depth: its texels a side, its texels of four layers each, and the rows each band bakes. */
const FAR_SUN_TEXELS = FAR_N / SUN_FINE;
const FAR_SUN_GROUPS = LAYERS / 4;
const FAR_SUN_ROWS = FAR_SUN_TEXELS / BANDS;
/** The bakes' lanes a workgroup, and the workgroups a row of their dispatch; the sizes' powers of two, to index by. */
const BAKE_LANES = 64;
const BAKE_STRIDE = 1024;
/** The far levels' sun-depth texels a workgroup bakes, four lanes each. */
const TEXELS_A_GROUP = BAKE_LANES / 4;
const SHADOW_SHIFT = Math.log2(SHADOW_TEXELS);
const SUN_SHIFT = Math.log2(SUN_TEXELS);
const LAYER_SHIFT = Math.log2(LAYERS);
const FAR_SUN_SHIFT = Math.log2(FAR_SUN_TEXELS);
const NEAR_REACH = CUBE * (NEAR_STEPS * FIRST + (GROWS * NEAR_STEPS * (NEAR_STEPS - 1)) / 2);
const MARCH_REACH = CUBE * (STEPS * FIRST + (GROWS * STEPS * (STEPS - 1)) / 2);
/** How much of the sun's light and the sky's a cloud sends back, in the land's exposure. */
const ALBEDO = 0.3;
/** The sky's light a cloud sends back where the sun lights it and where the sun is hidden: the shade fills with the sky's blue. */
const SKY_LIT = 0.45;
const SKY_SHADE = 1.5;
/** The sky's light at a heap's floor, as a share of its light `TOP_Y` cells over it. */
const FLOOR = 0.42;
const TOP_Y = 8 * CUBE;

/** What the field's kernels and drawing read each frame. */
const Field = d.struct({
  /** Where the wind has carried the field: a point of it lies this far off in the world. */
  drift: d.vec3f,
  /** The window's lowest column, in cubes, and the last frame's. */
  low: d.vec2i,
  was: d.vec2i,
  /** Whether every column grows again, as on the first frame. */
  all: d.u32,
  /** The rows of the shadow map this frame bakes, as a share of `BANDS`. */
  band: d.u32,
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
});

/**
 * A column's run of layers, from the lowest it holds to the one over its highest, in eighths of a
 * layer, a byte each; an empty run is 0.
 */
const runOf = (mask: number) => {
  'use gpu';
  if (mask === 0) return d.u32(0);
  return (std.countTrailingZeros(mask) * 8) | (((32 - std.countLeadingZeros(mask)) * 8) << 8);
};
const floorOf = (run: number) => {
  'use gpu';
  return d.f32(run & 255) / 8;
};
const topOf = (run: number) => {
  'use gpu';
  return d.f32((run >>> 8) & 255) / 8;
};
/** A far column's share of cloud at a layer's height, its floor and top blended as the cubes' are. */
const heldIn = (run: number, layer: number) => {
  'use gpu';
  if (run === 0) return d.f32(0);
  return std.smoothstep(floorOf(run) - 0.375, floorOf(run) + 0.375, layer) * (1 - std.smoothstep(topOf(run) - 0.375, topOf(run) + 0.375, layer));
};

/** A Henyey–Greenstein lobe at a cosine to the light, 1 for light scattered evenly. */
const lobe = (cosine: number, g: number) => {
  'use gpu';
  return (1 - g * g) / std.pow(1 + g * g - 2 * g * cosine, 1.5);
};

/** How cloudy the region round a point is, from 0 for clear sky to 1 for a dense field, its point in cubes. */
const coverAt = (at: d.v2f) => {
  'use gpu';
  const broad = perlin2d.sample(at / REGION);
  const detail = perlin2d.sample(at * (3.1 / REGION) + d.vec2f(17.3, 4.1));
  return std.smoothstep(CLEAR, DENSE, broad + detail * 0.3);
};

/** The layer a column's cloud rests on, rising and falling a cube or two across broad regions. */
const floorAt = (column: d.v2f) => {
  'use gpu';
  return std.clamp(std.round(2 + perlin2d.sample(column / FLOOR_WAVE + d.vec2f(5.3, 9.1)) * 2.4), 1, 3);
};

/** How far into a heap's ellipse a column stands, 0 at its middle and 1 at its rim, its seed's rolls drawn. */
const ellipse = (column: d.v2f, middle: d.v2f, radius: number, stretch: number, turn: number) => {
  'use gpu';
  const off = column - middle;
  const c = std.cos(turn);
  const s = std.sin(turn);
  return std.length(d.vec2f(off.x * c + off.y * s, (off.y * c - off.x * s) / stretch)) / radius;
};

/** How many layers of heaped cloud stand on a column, in cubes, from the heaps whose seeds lie round it. */
const heapsAt = (column: d.v2f) => {
  'use gpu';
  const cell = std.floor(column / HEAP);
  const at = column + 0.5;
  let height = d.f32(0);
  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      const seed = cell + d.vec2f(d.f32(dx), d.f32(dz));
      const middleOf = (seed + 0.5) * HEAP;
      // Heaps gather into banks and leave gaps between them, even where the sky is densest
      const clump = std.smoothstep(-0.25, 0.2, perlin2d.sample(middleOf / CLUMP + d.vec2f(3.3, 12.7)));
      const cover = coverAt(middleOf) * std.mix(0.25, 1.15, clump);
      randf.seed2(seed * 0.7311 + d.vec2f(0.17, 0.53));
      // Up to two heaps a seed's cell, more of them the denser the region
      for (let k = 0; k < 2; k++) {
        const born = randf.sample();
        const middle = (seed + 0.1 + d.vec2f(randf.sample(), randf.sample()) * 0.8) * HEAP;
        let radius = std.mix(0.25, 0.6, randf.sample()) * HEAP * std.mix(0.45, 1.1, cover);
        const stretch = std.mix(0.62, 1, randf.sample());
        const turn = randf.sample() * Math.PI;
        let top = std.min(radius * std.mix(0.65, 1.1, randf.sample()), 11);
        // A few heaps tower, narrow and tall
        if (randf.sample() < 0.1 * cover) {
          radius *= 0.55;
          top *= 1.8;
        }
        // Two lumps grow off each heap's flank, lower, so no heap is a plain ellipse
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
  }
  return height;
};

/** How many layers of small puffs stand on a column: one to three cubes across, where the sky is fair. */
const puffsAt = (column: d.v2f) => {
  'use gpu';
  const cell = std.floor(column / PUFF);
  let height = d.f32(0);
  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      const seed = cell + d.vec2f(d.f32(dx), d.f32(dz));
      const cover = coverAt((seed + 0.5) * PUFF);
      // Puffs come in loose flocks where the sky is fair, never evenly sown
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
  }
  return height;
};

/** Which layers of a column hold cloud, as bits: heaps whose height steps down to a ragged rim on a mostly flat floor, and puffs. */
const columnAt = (column: d.v2f) => {
  'use gpu';
  randf.seed2(column * 0.389 + d.vec2f(7.7, 1.3));
  // Columns step up and down by a cube or two, so heaps break into towers and notches
  let height = heapsAt(column);
  // Tops boil up in lumps a few cubes across, more the taller the heap, so they never step down in rings
  height *= 1 + perlin2d.sample(column / LUMPS + d.vec2f(23.1, 5.7)) * 0.45 + perlin2d.sample(column / (LUMPS * 0.45) + d.vec2f(2.9, 31.3)) * 0.3;
  height = height * (0.85 + randf.sample() * 0.3) + (randf.sample() - 0.5) * (1.5 + height * 0.22);
  if (height < 1.5) height = 0;
  const layers = std.max(std.round(height), std.round(puffsAt(column)));
  const floor = d.u32(floorAt(column));
  const top = std.min(floor + d.u32(layers), d.u32(LAYERS - 1));
  if (top <= floor) return d.u32(0);
  return ((d.u32(1) << top) - 1) & ~((d.u32(1) << floor) - 1);
};

/**
 * The optical depth of cloud of a density from a point along a direction, over `steps` growing
 * steps that reach as far as the full march's `STEPS` do, up to its `ceiling` and down to its
 * `bottom`.
 */
export const marchOf = (steps: number, densityOf: (at: d.v3f) => number, ceiling: number = CEILING, bottom: number = BOTTOM) => {
  const grows = (GROWS * STEPS * (STEPS - 1) + FIRST * (STEPS - steps) * 2) / (steps * (steps - 1));
  return (from: d.v3f, direction: d.v3f, enough: number) => {
    'use gpu';
    let depth = d.f32(0);
    let along = d.f32(CUBE * FIRST * 0.5);
    let step = d.f32(CUBE * FIRST);
    for (let i = 0; i < steps; i++) {
      const point = from + direction * (along + step * 0.5);
      // Past the field's top or under its floor the march meets no more cloud, and past
      // `enough` no more that shows
      if ((direction.y > 0 && point.y > ceiling) || (direction.y < 0 && point.y < bottom) || depth > enough) break;
      depth += densityOf(point) * step;
      along += step;
      step += CUBE * grows;
    }
    return (depth / CUBE) * SIGMA;
  };
};
/**
 * The light of cloud at a point `at` on its face, from its density, the sun's optical depth and the
 * eye's optical depth through it, and how high in its heap the point stands, from 0 at its floor
 * to 1 at its top.
 */
export const lightWith = (
  densityOf: (at: d.v3f) => number,
  sunDepthOf: (from: d.v3f, sun: d.v3f) => number,
  thinOf: (from: d.v3f, direction: d.v3f, enough: number) => number,
  highOf: (at: d.v3f) => number,
  sunColorOf: () => d.v3f,
) => (at: d.v3f, normal: d.v3f, view: d.v3f) => {
  'use gpu';
  const air = shading.settings();
  const sunColor = sunColorOf();
  const sun = shading.towardsSun();
  // The sun, through the cloud towards it, its deeper scattered orders letting more through;
  // a high sun's light scatters on into the flanks
  const toSun = sunDepthOf(at, sun);
  const direct = std.exp(-toSun);
  // Never onto the belly's undersides, which a noon cloud keeps grey
  // From under the cloud a noon cloud keeps its dark belly and its rims as they are, so the lift
  // fades out as the eye drops below the point it sees
  const rising = std.smoothstep(HIGH_SUN[0], HIGH_SUN[1], sun.y) * std.saturate(1 + normal.y * 1.5) * (1 - std.smoothstep(0.25, 0.55, -view.y));
  const lifted = SCATTERED * rising;
  const carried = std.exp(-toSun * SCATTER_THINS);
  const through = (direct + 0.2 * std.exp(-toSun * 0.25) + lifted * carried) / (1.2 + lifted);
  const cosine = std.dot(std.neg(view), sun);
  const phase = std.mix(1, lobe(cosine, 0.55), 0.35);
  const low = std.saturate(1 - sun.y * 1.6);
  const warmth = std.mix(d.vec3f(1), WARM, low * std.exp(-toSun * 0.6));
  // Light scatters out of a cloud less where little cloud lies around a point: its outer
  // corners and thin towers dim, the middle of a broad heap glows
  const reach = CUBE * 0.8;
  const around =
    densityOf(at + d.vec3f(reach, 0, 0)) + densityOf(at - d.vec3f(reach, 0, 0)) +
    densityOf(at + d.vec3f(0, reach, 0)) + densityOf(at - d.vec3f(0, reach, 0)) +
    densityOf(at + d.vec3f(0, 0, reach)) + densityOf(at - d.vec3f(0, 0, reach));
  const powder = std.mix(POWDER, 1, std.smoothstep(1.2, 3.2, around));
  const sunlit = sunColor * warmth * (air.sunIntensity * through * phase * powder * ALBEDO * std.mix(1, NOON_LIT, rising));
  // The sky's light by height in the heap, cool under it, less where the cloud stands over it
  const high = highOf(at);
  const over = densityOf(at + d.vec3f(0, CUBE * 1.2, 0)) + densityOf(at + d.vec3f(0, CUBE * 2.6, 0)) + densityOf(at + d.vec3f(0, CUBE * 4.5, 0));
  const skyUp = environment.irradiance(d.vec3f(0, 1, 0));
  const zenith = environment.backdrop(d.vec3f(0, 1, 0));
  const luma = d.vec3f(0.2126, 0.7152, 0.0722);
  const blued = std.mix(skyUp, zenith * (std.dot(skyUp, luma) / std.max(std.dot(zenith, luma), 1e-4)), BLUE);
  const skyLit = blued * (std.mix(FLOOR, 1, std.sqrt(high)) * std.exp(-over * 0.35));
  const groundLit = environment.irradiance(d.vec3f(0, -1, 0)) * ((1 - high) * 0.35);
  // Thin edges along the ray let the sun through from behind them
  const thin = std.exp(-thinOf(at, std.neg(view), d.f32(OPAQUE)) * (SEEN / SIGMA));
  const glow = sunColor * (air.sunIntensity * thin * lobe(cosine, 0.7) * 0.12 * std.exp(-toSun * 0.3));
  // The shade fills with the sky's blue where the sun is hidden, less where a high sun's
  // scattered light carries a flank
  const filled = std.mix(std.mix(SKY_SHADE, SKY_LIT, through), SKY_LIT, (lifted / SCATTERED) * carried);
  return sunlit + glow + (skyLit + groundLit) * filled;
};
/** How high in its heap a point of the field stands. */
const highInHeap = (at: d.v3f) => {
  'use gpu';
  const floor = BASE_Y + floorAt(std.floor(at.xz / CUBE)) * CUBE;
  return std.saturate((at.y - floor) / TOP_Y);
};

/** The far levels' column that a texel column holds, along one axis. */
const farHeldAt = (texel: number, low: number) => {
  'use gpu';
  return low + ((texel - low) & (FAR_N - 1));
};

/** The window's column that a texel column holds, in cubes, along one axis. */
const heldAt = (texel: number, low: number) => {
  'use gpu';
  return low + ((texel - low) & (N - 1));
};

/** A vector holding 1 in its `channel`'s place. */
const only = (channel: number) => {
  'use gpu';
  return d.vec4f(d.f32(channel === 0), d.f32(channel === 1), d.f32(channel === 2), d.f32(channel === 3));
};

/** The field's size in texels of its light's volume: a texel a cube. */
const DIMS = d.vec3f(N, LAYERS, N);

/**
 * Creates the field round the eye: its kernels, the cubes facing the air as a
 * set of instances whose renderer shades them from the field's volume, and the share of the sun
 * they let through to the land under them. Where the land's shadow lies rides in `weather`.
 */
/** Creates the field, its lists as big as `rooms` says. */
export function create(root: TgpuRoot, weather: TgpuBuffer<typeof Weather> & UniformFlag, { pool, box }: Boxes, rooms: Rooms = ROOMS) {
  const MOST = rooms.cubes;
  const FAR_MOST = [rooms.fine, rooms.coarse] as const;
  const field = root.createUniform(Field);
  const fieldOf = field;
  /** Each column's layers as bits, a texel column each. */
  const columns = root.createBuffer(d.arrayOf(d.u32, N * N)).$usage('storage');
  /** The light's volume as bytes, four columns a word, laid out as the volume's texture is, to copy there. */
  const staged = root.createBuffer(d.arrayOf(d.u32, N * N * LAYERS / 4)).$usage('storage');
  const volume = root.createTexture({ size: [N, LAYERS, N], dimension: '3d', format: 'r8unorm' }).$usage('sampled');
  const volumeView = volume.createView(d.texture3d(d.f32));
  const wrapped = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'clamp-to-edge', addressModeW: 'repeat' });
  /** The cubes facing the air: their texel, packed; how many there are, and the same for the drawing to read. */
  const list = root.createBuffer(d.arrayOf(d.u32, MOST)).$usage('storage');
  const counted = root.createBuffer(d.atomic(d.u32)).$usage('storage');
  /**
   * How many cubes the drawing reads; how far the eye is from the nearest cube, and how deep inside
   * the cloud it is, in cells. One buffer, as a vertex stage binds few storage buffers.
   */
  const listed = root.createBuffer(d.struct({ count: d.u32, closest: d.f32, deep: d.f32 })).$usage('storage');

  const columnsOut = columns.as('mutable');
  const columnsIn = columns.as('readonly');
  const stagedOut = staged.as('mutable');
  const listOut = list.as('mutable');
  const listIn = list.as('readonly');
  const countedOut = counted.as('mutable');
  const listedIn = listed.as('readonly');
  const nearestOut = listed.as('mutable');

  /** Grows the columns the window has newly taken in, four to a thread, and stages their layers for the light's volume. */
  const grow = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= WORDS || id.y >= N) return;
      const at = fieldOf.$;
      const first = d.i32(id.x * 4);
      const row = d.i32(id.y);
      const x = heldAt(first, at.low.x);
      const z = heldAt(row, at.low.y);
      if (at.all === 0 && x === heldAt(first, at.was.x) && z === heldAt(row, at.was.y)) return;
      const base = id.y * N + id.x * 4;
      const a = columnAt(d.vec2f(d.f32(x), d.f32(z)));
      const b = columnAt(d.vec2f(d.f32(x + 1), d.f32(z)));
      const c = columnAt(d.vec2f(d.f32(x + 2), d.f32(z)));
      const e = columnAt(d.vec2f(d.f32(x + 3), d.f32(z)));
      columnsOut.$[base] = a;
      columnsOut.$[base + 1] = b;
      columnsOut.$[base + 2] = c;
      columnsOut.$[base + 3] = e;
      for (let y = d.u32(0); y < LAYERS; y++) {
        const word = ((a >>> y) & 1) | (((b >>> y) & 1) << 8) | (((c >>> y) & 1) << 16) | (((e >>> y) & 1) << 24);
        stagedOut.$[(id.y * LAYERS + y) * WORDS + id.x] = word * 255;
      }
    }),
  });

  /** Lists the cubes facing the air within reach of the eye, a column a thread. */
  const gather = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= N || id.y >= N) return;
      const mask = columnsIn.$[id.y * N + id.x];
      if (mask === 0) return;
      const left = columnsIn.$[id.y * N + ((id.x + N - 1) & (N - 1))];
      const right = columnsIn.$[id.y * N + ((id.x + 1) & (N - 1))];
      const back = columnsIn.$[((id.y + N - 1) & (N - 1)) * N + id.x];
      const front = columnsIn.$[((id.y + 1) & (N - 1)) * N + id.x];
      const shut = left & right & back & front & (mask << 1) & (mask >>> 1);
      const open = mask & ~shut;
      if (open === 0) return;
      const at = fieldOf.$;
      const middle = (d.vec2f(d.f32(heldAt(d.i32(id.x), at.low.x)), d.f32(heldAt(d.i32(id.y), at.low.y))) + 0.5) * CUBE;
      if (std.distance(middle, at.eye.xz) > NEAR_LEVEL + CUBE + (STRAY + SNAP) * CUBE) return;
      let slot = std.atomicAdd(countedOut.$, std.countOneBits(open));
      for (let y = d.u32(0); y < LAYERS; y++) {
        if (((open >>> y) & 1) === 0) continue;
        // Which of its faces open onto the air: towards -x, +x, -z, +z, below and above
        const faces =
          (((left >>> y) & 1) ^ 1) |
          ((((right >>> y) & 1) ^ 1) << 1) |
          ((((back >>> y) & 1) ^ 1) << 2) |
          ((((front >>> y) & 1) ^ 1) << 3) |
          ((((mask << 1) >>> y) & 1 ^ 1) << 4) |
          ((((mask >>> 1) >>> y) & 1 ^ 1) << 5);
        if (slot < MOST) listOut.$[slot] = id.x | (y << 9) | (id.y << 13) | (faces << 22);
        slot += 1;
      }
    }),
  });

  /** The field's density at a point in its own cells, from 0 in clear air to 1 deep in a cube: its cubes' texels blended only near their faces, as a finer volume's blur would. */
  const densityAt = (at: d.v3f) => {
    'use gpu';
    const texel = d.vec3f(at.x, at.y - BASE_Y, at.z) / CUBE - 0.5;
    const whole = std.floor(texel);
    const blend = std.smoothstep(d.vec3f(0.125), d.vec3f(0.875), texel - whole);
    return std.textureSampleLevel(volumeView.$, wrapped.$, (whole + 0.5 + blend) / DIMS, 0).x;
  };

  /** Bakes a band of the land's shadow map: the field's optical depth up along the sun from each point of its floor's level. */
  const shadows = root.createTexture({ size: [SHADOW_TEXELS, SHADOW_TEXELS], format: 'rgba16float' }).$usage('storage', 'sampled');
  const shadowsOut = shadows.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const shadowsIn = shadows.createView(d.texture2d(d.f32));
  const tiled = root.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  const ROWS = SHADOW_TEXELS / BANDS;
  /** Bakes the `i`th texel of this frame's band of the land's shadow map, or of all of it on a frame that bakes whole. */
  const bakeShadow = (i: number) => {
    'use gpu';
    {
      const at = fieldOf.$;
      const row = i >>> SHADOW_SHIFT;
      const texel = d.vec2u(i & (SHADOW_TEXELS - 1), std.select(at.band * ROWS + row, row, at.all === 1));
      const low = d.vec2f(at.low) * CUBE;
      const span = d.f32(N * CUBE);
      // The window's point the texel holds, at the floor's level
      const into = ((d.vec2f(texel) + 0.5) * (CUBE / SHADOW_FINE) - low) / span;
      const floor = low + (into - std.floor(into)) * span;
      const sun = at.sun;
      const step = (LAYERS * CUBE) / sun.y / SHADOW_STEPS;
      let depth = d.f32(0);
      for (let i = 0; i < SHADOW_STEPS; i++) {
        const point = d.vec3f(floor.x, BASE_Y, floor.y) + sun * (step * (d.f32(i) + 0.5));
        const inside = (point.xz - low) / span;
        if (std.all(std.ge(inside, d.vec2f(0))) && std.all(std.lt(inside, d.vec2f(1)))) depth += densityAt(point);
      }
      std.textureStore(shadowsOut.$, texel, d.vec4f((depth * step * SIGMA) / CUBE, 0, 0, 1));
    }
  };

  /** Bakes a band of the sun's optical depth through the field, from each texel's middle on along the sun past the per-pixel march. */
  const sunDepths = root.createTexture({ size: [SUN_TEXELS, LAYERS, SUN_TEXELS], dimension: '3d', format: 'rgba16float' }).$usage('storage', 'sampled');
  const sunDepthsOut = sunDepths.createView(d.textureStorage3d('rgba16float', 'write-only'));
  const sunDepthsIn = sunDepths.createView(d.texture3d(d.f32));
  const SUN_ROWS = SUN_TEXELS / BANDS;
  /** Bakes the `i`th texel of this frame's band of the sun's depth, or of the whole volume on the first frame. */
  const bakeSun = (i: number) => {
    'use gpu';
    {
      const at = fieldOf.$;
      const row = i >>> (SUN_SHIFT + LAYER_SHIFT);
      const texel = d.vec3u(i & (SUN_TEXELS - 1), (i >>> SUN_SHIFT) & (LAYERS - 1), std.select(at.band * SUN_ROWS + row, row, at.all === 1));
      const low = d.vec2f(at.low) * CUBE;
      const span = d.f32(N * CUBE);
      const into = ((d.vec2f(d.f32(texel.x), d.f32(texel.z)) + 0.5) * (CUBE * SUN_FINE) - low) / span;
      const flat = low + (into - std.floor(into)) * span;
      const from = d.vec3f(flat.x, BASE_Y + (d.f32(texel.y) + 0.5) * CUBE, flat.y);
      const sun = at.sun;
      const step = (MARCH_REACH - NEAR_REACH) / SUN_STEPS;
      let depth = d.f32(0);
      for (let i = 0; i < SUN_STEPS; i++) {
        const point = from + sun * (step * (d.f32(i) + 0.5));
        if (point.y > CEILING) break;
        const inside = (point.xz - low) / span;
        if (std.all(std.ge(inside, d.vec2f(0))) && std.all(std.lt(inside, d.vec2f(1)))) depth += densityAt(point);
      }
      std.textureStore(sunDepthsOut.$, texel, d.vec4f(depth * step, 0, 0, 1));
    }
  };

  /**
   * Finds how far the eye is from the nearest cube round it, and, in a cube, how far from the
   * nearest clear cube it is.
   */
  const nearest = tgpu.workgroupVar(d.atomic(d.u32));
  const clearest = tgpu.workgroupVar(d.atomic(d.u32));
  const REACH = Math.ceil(VEIL_DEEP / CUBE);
  const AROUND = 2 * REACH + 1;
  /** One of a workgroup's lanes, each looking a column round the eye over. */
  const near = (lane: number) => {
    'use gpu';
    if (lane === 0) {
      std.atomicStore(nearest.$, std.bitcastF32toU32(d.f32(1e9)));
      std.atomicStore(clearest.$, std.bitcastF32toU32(d.f32(VEIL_DEEP)));
    }
    std.workgroupBarrier();
    const eye = fieldOf.$.eye;
    const local = d.vec3f(eye.x, eye.y - BASE_Y, eye.z) / CUBE;
    const middle = d.vec2i(std.floor(local.xz));
    if (lane < AROUND * AROUND) {
      const dz = d.i32(std.floor(d.f32(lane) / AROUND));
      const x = middle.x + d.i32(lane) - dz * AROUND - REACH;
      const z = middle.y + dz - REACH;
      const mask = columnsIn.$[d.u32(z & (N - 1)) * N + d.u32(x & (N - 1))];
      let closest = d.f32(1e9);
      let clear = d.f32(VEIL_DEEP);
      for (let y = d.u32(0); y < LAYERS; y++) {
        // The distance from the eye to this cube, 0 inside it
        const corner = d.vec3f(d.f32(x), d.f32(y), d.f32(z));
        const off = std.length(std.clamp(local, corner, corner + 1) - local) * CUBE;
        if (((mask >>> y) & 1) === 1) closest = std.min(closest, off);
        else clear = std.min(clear, off);
      }
      // Distances are never negative, so their bits order as they do
      std.atomicMin(nearest.$, std.bitcastF32toU32(closest));
      std.atomicMin(clearest.$, std.bitcastF32toU32(clear));
    }
    std.workgroupBarrier();
    if (lane === 0) {
      const own = d.i32(std.floor(local.y));
      const ownMask = columnsIn.$[d.u32(middle.y & (N - 1)) * N + d.u32(middle.x & (N - 1))];
      const inside = own >= 0 && own < LAYERS && ((ownMask >>> d.u32(own)) & 1) === 1;
      // Over the top layer and under the lowest lies clear air too
      const clear = std.min(std.bitcastU32toF32(std.atomicLoad(clearest.$)), std.min(LAYERS - local.y, local.y) * CUBE);
      nearestOut.$.closest = std.bitcastU32toF32(std.atomicLoad(nearest.$));
      nearestOut.$.deep = std.select(d.f32(0), clear, inside);
    }
  };
  const seen = readback.create(root, listed, { decode: (value: { deep: number }) => value.deep });
  const tally = readback.create(root, counted, { bytes: true, hz: 2, decode: (bytes: ArrayBuffer) => new Uint32Array(bytes)[0]! });

  // The far levels: each column's run in a window of `FAR_N` a side, the fine level's columns a
  // cube wide and the coarse level's two, as textures, so one gather reads the four columns a
  // point blends between; and how many columns each lists, then the fine level's columns and the
  // coarse level's. A vertex stage binds few storage buffers, so the lists share one
  const runsOf = () => root.createTexture({ size: [FAR_N, FAR_N], format: 'r32uint' }).$usage('storage', 'sampled');
  const fineRuns = runsOf();
  const coarseRuns = runsOf();
  const fineRunsOut = fineRuns.createView(d.textureStorage2d('r32uint', 'write-only'));
  const fineRunsIn = fineRuns.createView(d.texture2d(d.u32));
  const coarseRunsOut = coarseRuns.createView(d.textureStorage2d('r32uint', 'write-only'));
  const coarseRunsIn = coarseRuns.createView(d.texture2d(d.u32));
  const repeated = root.createSampler({ magFilter: 'nearest', minFilter: 'nearest', addressModeU: 'repeat', addressModeV: 'repeat' });
  const farList = root.createBuffer(d.arrayOf(d.u32, 2 + FAR_MOST[0] + FAR_MOST[1])).$usage('storage');
  const farCounted = root.createBuffer(d.arrayOf(d.atomic(d.u32), 2)).$usage('storage');
  const farListOut = farList.as('mutable');
  const farListIn = farList.as('readonly');
  /** Where the coarse level's listed columns start. */
  const FINE_LIST = 2;
  const COARSE_LIST = FINE_LIST + FAR_MOST[0];
  const farCountedOut = farCounted.as('mutable');
  const farTally = readback.create(root, farCounted, { bytes: true, hz: 2, decode: (bytes: ArrayBuffer) => [...new Uint32Array(bytes)] as [number, number] });

  /** A far level's texel for a column. */
  const farTexel = (x: number, z: number) => {
    'use gpu';
    return d.vec2i(x & (FAR_N - 1), z & (FAR_N - 1));
  };
  /** The fine level's run for a column, and the coarse level's. */
  const fineRunAt = (x: number, z: number) => {
    'use gpu';
    return std.textureLoad(fineRunsIn.$, farTexel(x, z), 0).x;
  };
  const coarseRunAt = (x: number, z: number) => {
    'use gpu';
    return std.textureLoad(coarseRunsIn.$, farTexel(x, z), 0).x;
  };
  /** The runs of the four columns round a texel corner, in a texture's coordinates, in a gather's order. */
  const fineRunsAround = (corner: d.v2f) => {
    'use gpu';
    return std.textureGather(0, fineRunsIn.$, repeated.$, corner);
  };
  const coarseRunsAround = (corner: d.v2f) => {
    'use gpu';
    return std.textureGather(0, coarseRunsIn.$, repeated.$, corner);
  };
  /** The coarse level's run over a fine column. */
  const parentOf = (column: d.v2i) => {
    'use gpu';
    return coarseRunAt(column.x >> 1, column.y >> 1);
  };

  /** Grows the fine level's columns the window has newly taken in. */
  const growFine = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= FAR_N || id.y >= FAR_N) return;
      const at = fieldOf.$;
      const x = farHeldAt(d.i32(id.x), at.fine.x);
      const z = farHeldAt(d.i32(id.y), at.fine.y);
      if (at.all === 0 && x === farHeldAt(d.i32(id.x), at.fineWas.x) && z === farHeldAt(d.i32(id.y), at.fineWas.y)) return;
      std.textureStore(fineRunsOut.$, id.xy, d.vec4u(runOf(columnAt(d.vec2f(d.f32(x), d.f32(z)))), 0, 0, 0));
    }),
  });

  /**
   * Grows the coarse level's columns the window has newly taken in: cloud where two or more of the
   * four columns under it hold some, from their mean floor to their mean top.
   */
  const growCoarse = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= FAR_N || id.y >= FAR_N) return;
      const at = fieldOf.$;
      const x = farHeldAt(d.i32(id.x), at.coarse.x);
      const z = farHeldAt(d.i32(id.y), at.coarse.y);
      if (at.all === 0 && x === farHeldAt(d.i32(id.x), at.coarseWas.x) && z === farHeldAt(d.i32(id.y), at.coarseWas.y)) return;
      const low = d.vec2f(d.f32(x), d.f32(z)) * 2;
      const a = runOf(columnAt(low));
      const b = runOf(columnAt(low + d.vec2f(1, 0)));
      const c = runOf(columnAt(low + d.vec2f(0, 1)));
      const e = runOf(columnAt(low + d.vec2f(1, 1)));
      const held = d.vec4f(d.f32(a !== 0), d.f32(b !== 0), d.f32(c !== 0), d.f32(e !== 0));
      const count = std.dot(held, d.vec4f(1));
      let run = d.u32(0);
      if (count >= 2) {
        const floor = std.dot(held, d.vec4f(floorOf(a), floorOf(b), floorOf(c), floorOf(e))) / count;
        const top = std.dot(held, d.vec4f(topOf(a), topOf(b), topOf(c), topOf(e))) / count;
        run = d.u32(std.round(floor * 8)) | (d.u32(std.round(top * 8)) << 8);
      }
      std.textureStore(coarseRunsOut.$, id.xy, d.vec4u(run, 0, 0, 0));
    }),
  });

  /**
   * Lists the fine level's columns that hold cloud or grow into some, in the band it may draw
   * while the eye strays from where it was gathered.
   */
  const gatherFine = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= FAR_N || id.y >= FAR_N) return;
      const at = fieldOf.$;
      const column = d.vec2i(farHeldAt(d.i32(id.x), at.fine.x), farHeldAt(d.i32(id.y), at.fine.y));
      if (std.textureLoad(fineRunsIn.$, d.vec2i(id.xy), 0).x === 0 && parentOf(column) === 0) return;
      const off = std.distance((d.vec2f(column) + 0.5) * CUBE, at.eye.xz);
      if (off < FINE_BAND[0] || off > FINE_BAND[1]) return;
      const slot = std.atomicAdd(farCountedOut.$[0], 1);
      if (slot < FAR_MOST[0]) farListOut.$[FINE_LIST + slot] = id.x | (id.y << 10);
    }),
  });

  /** Lists the coarse level's columns that hold cloud, out to its edge. */
  const gatherCoarse = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= FAR_N || id.y >= FAR_N) return;
      if (std.textureLoad(coarseRunsIn.$, d.vec2i(id.xy), 0).x === 0) return;
      const at = fieldOf.$;
      const column = d.vec2i(farHeldAt(d.i32(id.x), at.coarse.x), farHeldAt(d.i32(id.y), at.coarse.y));
      const off = (d.vec2f(column) + 0.5) * (2 * CUBE) - at.eye.xz;
      if (std.length(off) < COARSE_BAND[0] || std.max(std.abs(off.x), std.abs(off.y)) > COARSE_BAND[1]) return;
      const slot = std.atomicAdd(farCountedOut.$[1], 1);
      if (slot < FAR_MOST[1]) farListOut.$[COARSE_LIST + slot] = id.x | (id.y << 10);
    }),
  });

  /** A far level's density at a point, as `densityAt` blends the cubes, from its columns' runs. */
  const runsDensityOf = (runsAround: (corner: d.v2f) => d.v4u, wide: number) => (at: d.v3f) => {
    'use gpu';
    const layer = (at.y - BASE_Y) / CUBE;
    if (layer < 0 || layer > LAYERS) return d.f32(0);
    const texel = at.xz / wide - 0.5;
    const whole = std.floor(texel);
    const blend = std.smoothstep(d.vec2f(0.125), d.vec2f(0.875), texel - whole);
    // The gather's corner between the column and the next ones along x and z, which it reads as
    // (x, z + 1), (x + 1, z + 1), (x + 1, z) and (x, z)
    const around = runsAround((whole + 1) / FAR_N);
    const a = heldIn(around.w, layer);
    const b = heldIn(around.z, layer);
    const c = heldIn(around.x, layer);
    const e = heldIn(around.y, layer);
    return std.mix(std.mix(a, b, blend.x), std.mix(c, e, blend.x), blend.y);
  };
  const fineAt = runsDensityOf(fineRunsAround, CUBE);
  const coarseAt = runsDensityOf(coarseRunsAround, 2 * CUBE);
  /** The far levels' density at a point: the fine level's, giving way to the coarse one's as the fine columns grow into it. */
  const farDensityAt = (at: d.v3f) => {
    'use gpu';
    const coarse = std.smoothstep(MORPH[0], MORPH[1] - 4 * CUBE, std.distance(at.xz, fieldOf.$.eye.xz));
    if (coarse <= 0) return fineAt(at);
    if (coarse >= 1) return coarseAt(at);
    return std.mix(fineAt(at), coarseAt(at), coarse);
  };

  /** A fine column from its listed texel. */
  const fineColumnOf = (packed: number) => {
    'use gpu';
    const at = fieldOf.$;
    return d.vec2i(farHeldAt(d.i32(packed & (FAR_N - 1)), at.fine.x), farHeldAt(d.i32((packed >>> 10) & (FAR_N - 1)), at.fine.y));
  };
  /** A coarse column from its listed texel. */
  const coarseColumnOf = (packed: number) => {
    'use gpu';
    const at = fieldOf.$;
    return d.vec2i(farHeldAt(d.i32(packed & (FAR_N - 1)), at.coarse.x), farHeldAt(d.i32((packed >>> 10) & (FAR_N - 1)), at.coarse.y));
  };
  /**
   * A fine column's floor and top, in layers, as it grows into its coarse column's: from its own
   * to that column's over `MORPH`, an empty one from or into nothing at its middle.
   */
  const morphedRun = (column: d.v2i) => {
    'use gpu';
    const own = fineRunAt(column.x, column.y);
    const parent = parentOf(column);
    const middle = (d.vec2f(d.f32(column.x >> 1), d.f32(column.y >> 1)) + 0.5) * (2 * CUBE);
    const grows = std.smoothstep(MORPH[0], MORPH[1], std.distance(middle, fieldOf.$.eye.xz));
    let from = d.vec2f(floorOf(own), topOf(own));
    let to = d.vec2f(floorOf(parent), topOf(parent));
    if (own === 0) from = d.vec2f((to.x + to.y) / 2);
    if (parent === 0) to = d.vec2f((from.x + from.y) / 2);
    return std.mix(from, to, grows);
  };
  /** A far column's box for its run, `wide` cells across. */
  const columnBox = (column: d.v2i, run: d.v2f, wide: number) => {
    'use gpu';
    const middle = (d.vec2f(column) + 0.5) * wide;
    return instances.Placement({
      rotation: d.vec4f(0, 0, 0, 1),
      position: d.vec3f(middle.x, BASE_Y + (run.x + run.y) * (CUBE / 2), middle.y) + fieldOf.$.drift,
      scale: d.vec3f(wide, (run.y - run.x) * CUBE, wide),
    });
  };
  // The fine level draws a column past `NEAR_LEVEL` until the coarse column it grows into takes over
  const FineCloud = instances.define('FineCloud', {
    host: { cell: d.u32 },
    place: (cloud) => {
      'use gpu';
      const column = fineColumnOf(farListIn.$[FINE_LIST + cloud.cell]);
      return columnBox(column, morphedRun(column), d.f32(CUBE));
    },
    visible: (cloud) => {
      'use gpu';
      if (cloud.cell >= farListIn.$[0]) return false;
      const column = fineColumnOf(farListIn.$[FINE_LIST + cloud.cell]);
      const eye = fieldOf.$.eye.xz;
      if (std.distance((d.vec2f(column) + 0.5) * CUBE, eye) < NEAR_LEVEL) return false;
      const middle = (d.vec2f(d.f32(column.x >> 1), d.f32(column.y >> 1)) + 0.5) * (2 * CUBE);
      if (std.distance(middle, eye) >= MORPH[1]) return false;
      const run = morphedRun(column);
      return run.y - run.x > 1e-3;
    },
  });
  const CoarseCloud = instances.define('CoarseCloud', {
    host: { cell: d.u32 },
    place: (cloud) => {
      'use gpu';
      const column = coarseColumnOf(farListIn.$[COARSE_LIST + cloud.cell]);
      const run = coarseRunAt(column.x, column.y);
      return columnBox(column, d.vec2f(floorOf(run), topOf(run)), d.f32(2 * CUBE));
    },
    visible: (cloud) => {
      'use gpu';
      if (cloud.cell >= farListIn.$[1]) return false;
      const column = coarseColumnOf(farListIn.$[COARSE_LIST + cloud.cell]);
      const off = (d.vec2f(column) + 0.5) * (2 * CUBE) - fieldOf.$.eye.xz;
      return std.length(off) >= MORPH[1] && std.max(std.abs(off.x), std.abs(off.y)) <= FAR_EDGE;
    },
  });

  /** Where a listed cube's middle lies in the field's own cells. */
  const middleOf = (packed: number) => {
    'use gpu';
    const at = fieldOf.$;
    const x = heldAt(d.i32(packed & (N - 1)), at.low.x);
    const z = heldAt(d.i32((packed >>> 13) & (N - 1)), at.low.y);
    const y = d.f32((packed >>> 9) & (LAYERS - 1));
    return (d.vec3f(d.f32(x), y, d.f32(z)) + 0.5) * CUBE + d.vec3f(0, BASE_Y, 0);
  };
  // Nothing about a cube discards its pixels, so each pixel shades once behind the depth test;
  // past `NEAR_LEVEL` the far levels draw its column instead
  const Cloud = instances.define('Cloud', {
    host: { cell: d.u32 },
    place: (cloud) => {
      'use gpu';
      const middle = middleOf(listIn.$[cloud.cell]);
      return instances.Placement({ rotation: d.vec4f(0, 0, 0, 1), position: middle + fieldOf.$.drift, scale: d.vec3f(CUBE) });
    },
    visible: (cloud) => {
      'use gpu';
      if (cloud.cell >= listedIn.$.count) return false;
      const packed = listIn.$[cloud.cell];
      const toEye = fieldOf.$.eye - middleOf(packed);
      if (std.length(toEye.xz) >= NEAR_LEVEL) return false;
      const off = std.length(std.max(std.abs(toEye) - CUBE / 2, d.vec3f(0)));
      if (off <= NEAR_CUT) return false;
      if (off < CAVE) return true;
      // Only a cube with an open face turned to the eye shows
      const faces = packed >>> 22;
      const half = CUBE / 2;
      const sees =
        ((faces & 1) !== 0 && toEye.x < -half) ||
        ((faces & 2) !== 0 && toEye.x > half) ||
        ((faces & 4) !== 0 && toEye.z < -half) ||
        ((faces & 8) !== 0 && toEye.z > half) ||
        ((faces & 16) !== 0 && toEye.y < -half) ||
        ((faces & 32) !== 0 && toEye.y > half);
      return sees;
    },
  });
  const set = instances.create(root, pool, { kind: Cloud, capacity: MOST });
  for (let cell = 0; cell < MOST; cell++) set.add(box, { cell });
  set.flush();
  const fineSet = instances.create(root, pool, { kind: FineCloud, capacity: FAR_MOST[0] });
  for (let cell = 0; cell < FAR_MOST[0]; cell++) fineSet.add(box, { cell });
  fineSet.flush();
  const coarseSet = instances.create(root, pool, { kind: CoarseCloud, capacity: FAR_MOST[1] });
  for (let cell = 0; cell < FAR_MOST[1]; cell++) coarseSet.add(box, { cell });
  coarseSet.flush();

  /** The march's first `NEAR_STEPS` towards the sun through a density, as the full march takes them. */
  const nearSunOf = (densityOf: (at: d.v3f) => number) => (from: d.v3f, sun: d.v3f) => {
    'use gpu';
    let depth = d.f32(0);
    let along = d.f32(CUBE * FIRST * 0.5);
    let step = d.f32(CUBE * FIRST);
    for (let i = 0; i < NEAR_STEPS; i++) {
      const point = from + sun * (along + step * 0.5);
      if (point.y > CEILING) break;
      depth += densityOf(point) * step;
      along += step;
      step += CUBE * GROWS;
    }
    return depth;
  };
  const nearSun = nearSunOf(densityAt);
  /** The sun's optical depth from a point through the field: the near steps marched, the rest baked. */
  const sunDepthAt = (from: d.v3f, sun: d.v3f) => {
    'use gpu';
    const on = from + sun * NEAR_REACH;
    const uv = d.vec3f(on.x / (N * CUBE), (on.y - BASE_Y) / (LAYERS * CUBE), on.z / (N * CUBE));
    const rest = std.textureSampleLevel(sunDepthsIn.$, wrapped.$, uv, 0).x;
    return ((nearSun(from, sun) + rest) / CUBE) * SIGMA;
  };
  const eyeMarch = marchOf(EYE_STEPS, densityAt);

  const held = weather.as('uniform');
  /** The sun's colour on the banks, which see it set after the land. */
  const heapSun = () => {
    'use gpu';
    return d.vec3f(held.$.heapSun);
  };
  const nearLight = lightWith(densityAt, sunDepthAt, eyeMarch, highInHeap, heapSun);
  // The sun's depth through the far levels past the near steps, baked as the cubes' is over the
  // fine level's window, four layers to a texel
  const farSunDepths = root.createTexture({ size: [FAR_SUN_TEXELS, FAR_SUN_GROUPS, FAR_SUN_TEXELS], dimension: '3d', format: 'rgba16float' }).$usage('storage', 'sampled');
  const farSunDepthsOut = farSunDepths.createView(d.textureStorage3d('rgba16float', 'write-only'));
  const farSunDepthsIn = farSunDepths.createView(d.texture3d(d.f32));
  const layered = tgpu.workgroupVar(d.arrayOf(d.f32, BAKE_LANES));
  /**
   * Bakes a workgroup's share of this frame's band of the far levels' sun depth, or of all of it
   * on the first frame: its `group`th run of texels, a lane each of a texel's four layers.
   */
  const bakeFarSun = (group: number, lane: number) => {
    'use gpu';
    {
      const at = fieldOf.$;
      const i = group * d.u32(TEXELS_A_GROUP) + (lane >>> 2);
      const row = i >>> (FAR_SUN_SHIFT + 2);
      const texel = d.vec3u(i & (FAR_SUN_TEXELS - 1), (i >>> FAR_SUN_SHIFT) & (FAR_SUN_GROUPS - 1), std.select(at.band * FAR_SUN_ROWS + row, row, at.all === 1));
      const low = d.vec2f(at.fine) * CUBE;
      const span = d.f32(FAR_N * CUBE);
      const into = ((d.vec2f(d.f32(texel.x), d.f32(texel.z)) + 0.5) * (CUBE * SUN_FINE) - low) / span;
      const flat = low + (into - std.floor(into)) * span;
      const sun = at.sun;
      const step = (MARCH_REACH - NEAR_REACH) / SUN_STEPS;
      const from = d.vec3f(flat.x, BASE_Y + (d.f32(texel.y * 4 + (lane & 3)) + 0.5) * CUBE, flat.y);
      let depth = d.f32(0);
      for (let k = 0; k < SUN_STEPS; k++) {
        const point = from + sun * (step * (d.f32(k) + 0.5));
        if (point.y > CEILING) break;
        depth += farDensityAt(point);
      }
      layered.$[lane] = depth * step;
      std.workgroupBarrier();
      if ((lane & 3) === 0) std.textureStore(farSunDepthsOut.$, texel, d.vec4f(layered.$[lane], layered.$[lane + 1], layered.$[lane + 2], layered.$[lane + 3]));
    }
  };

  /**
   * The frame's bakes in one dispatch, so they run side by side rather than one after another:
   * the first workgroup finds the eye's nearest cube, then runs of workgroups bake the sun's
   * depth, the far levels' and the land's shadow, as the field's `split` divides them.
   */
  const bakes = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [BAKE_LANES], in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex } })(({ wid, lid }) => {
      'use gpu';
      const ends = fieldOf.$.split;
      const group = wid.y * BAKE_STRIDE + wid.x;
      if (group === 0) near(lid);
      else if (group < ends.y) bakeSun((group - 1) * BAKE_LANES + lid);
      else if (group < ends.z) bakeFarSun(group - ends.y, lid);
      else if (group < ends.w) bakeShadow((group - ends.z) * BAKE_LANES + lid);
    }),
  });
  /** The baked depth past the near steps from a point, sampled as the cubes' is, a layer's four channels at a time. */
  const bakedRest = (from: d.v3f, sun: d.v3f) => {
    'use gpu';
    const on = from + sun * NEAR_REACH;
    const uv = on.xz / (FAR_N * CUBE);
    const layer = std.clamp((on.y - BASE_Y) / CUBE - 0.5, 0, LAYERS - 1);
    const lower = d.u32(layer);
    const upper = std.min(lower + 1, d.u32(LAYERS - 1));
    const a = std.dot(std.textureSampleLevel(farSunDepthsIn.$, wrapped.$, d.vec3f(uv.x, (d.f32(lower >>> 2) + 0.5) / FAR_SUN_GROUPS, uv.y), 0), only(d.i32(lower & 3)));
    const b = std.dot(std.textureSampleLevel(farSunDepthsIn.$, wrapped.$, d.vec3f(uv.x, (d.f32(upper >>> 2) + 0.5) / FAR_SUN_GROUPS, uv.y), 0), only(d.i32(upper & 3)));
    return std.mix(a, b, layer - std.floor(layer));
  };
  /** The marched depth past the near steps from a point, in a few even steps. */
  const marchedRest = (from: d.v3f, sun: d.v3f) => {
    'use gpu';
    const step = (MARCH_REACH - NEAR_REACH) / FAR_STEPS;
    let depth = d.f32(0);
    for (let i = 0; i < FAR_STEPS; i++) {
      const point = from + sun * (NEAR_REACH + step * (d.f32(i) + 0.5));
      if (point.y > CEILING) break;
      depth += farDensityAt(point) * step;
    }
    return depth;
  };
  const farNearSun = nearSunOf(farDensityAt);
  /** The sun's optical depth from a point through the far levels: the near steps as the cubes take them, the rest baked, or marched past the bake's reach. */
  const farSun = (from: d.v3f, sun: d.v3f) => {
    'use gpu';
    const out = std.smoothstep(BAKED_REACH[0], BAKED_REACH[1], std.distance(from.xz, fieldOf.$.eye.xz));
    let rest = d.f32(0);
    if (out < 1) rest = bakedRest(from, sun);
    if (out > 0) rest = std.mix(rest, marchedRest(from, sun), out);
    return ((farNearSun(from, sun) + rest) / CUBE) * SIGMA;
  };
  const farLight = lightWith(farDensityAt, farSun, marchOf(EYE_STEPS, farDensityAt), highInHeap, heapSun);
  /** A light under the air between it and the eye. */
  const hazed = (lit: d.v3f, point: shading.Point) => {
    'use gpu';
    const air = shading.fog.$(point);
    return lit * air.through + air.added;
  };
  /**
   * The cloud's light inside it at the eye, before exposure: at its faces as they are lit, greying
   * and darkening as the eye goes deeper.
   */
  const insideLight = () => {
    'use gpu';
    // The cubes' own light at the eye, on a side face seen across the sun
    const sun = shading.towardsSun();
    const across = std.normalize(d.vec3f(sun.z, 0, -sun.x) + d.vec3f(1e-4, 0, 0));
    const deeper = std.smoothstep(0, VEIL_DEEP, listedIn.$.deep);
    const inside = nearLight(fieldOf.$.eye, across, across) * std.mix(1, VEIL_DIM, deeper);
    return std.mix(inside, d.vec3f(std.dot(inside, d.vec3f(0.2126, 0.7152, 0.0722))), VEIL_GREY * deeper);
  };
  const shade = (_material: shading.Material, point: shading.Point) => {
    'use gpu';
    const at = point.position - fieldOf.$.drift;
    let lit = nearLight(at, point.normal, point.view);
    // From inside a cloud the cloud between the eye and a cube's face veils it in the cloud's
    // light where the eye is, so the faces past the one the eye came through carry on its light
    if (listedIn.$.closest < WALLS_NEAR) {
      const toEye = fieldOf.$.eye - at;
      const step = std.length(toEye) / WALL_STEPS;
      let depth = d.f32(0);
      for (let i = 0; i < WALL_STEPS; i++) depth += densityAt(at + toEye * ((d.f32(i) + 0.5) / WALL_STEPS));
      lit = std.mix(lit, insideLight(), WALLS_MOST * (1 - std.exp(-(depth * step * SIGMA) / CUBE)));
    }
    return hazed(lit, point);
  };
  const farShade = (_material: shading.Material, point: shading.Point) => {
    'use gpu';
    return hazed(farLight(point.position - fieldOf.$.drift, point.normal, point.view), point);
  };
  const renderers = [
    set.renderer({ shade, specularAntialiasing: false, cull: true }),
    fineSet.renderer({ shade: farShade, specularAntialiasing: false, cull: true }),
    coarseSet.renderer({ shade: farShade, specularAntialiasing: false, cull: true }),
  ] as const;

  /**
   * Veils the exposed picture with the cloud's light inside it while the eye is in a cube,
   * thicker the deeper in it is, never so thick that what lies past it hides.
   */
  const veil = (color: d.v3f) => {
    'use gpu';
    const deep = listedIn.$.deep;
    if (deep <= 0) return d.vec3f(color);
    return std.mix(color, insideLight() * exposure.current.$, VEIL_MOST * std.smoothstep(0, VEIL_DEEP, deep));
  };

  // Where the land's shadow map lies rides in the weather's uniform, which the land's pipelines already bind
  const shadowing = weather.as('uniform');
  /** The share of the sun the field lets through to a point under it. */
  const shadowAt = (position: d.v3f) => {
    'use gpu';
    const sun = shadowing.$.bankSun.xyz;
    const strength = std.smoothstep(LOW_SUN[0], LOW_SUN[1], sun.y);
    if (strength <= 0 || position.y >= BASE_Y + CUBE) return d.f32(1);
    const drift = shadowing.$.bankShadow.xy;
    const eye = shadowing.$.bankShadow.zw;
    // Down along the sun to the field's floor's level, inside the window round the eye
    const floor = position.xz - drift - (sun.xz / sun.y) * (position.y - BASE_Y);
    const off = std.abs(floor - (eye - drift));
    if (std.max(off.x, off.y) >= INSIDE) return d.f32(1);
    const depth = std.textureSampleLevel(shadowsIn.$, tiled.$, floor / (N * CUBE), 0).x;
    const fades = 1 - std.smoothstep(SHADOW_REACH[0], SHADOW_REACH[1], std.distance(position.xz, eye));
    return 1 - SHADE * strength * fades * (1 - std.exp(-depth));
  };

  let low: [number, number] | undefined;
  let fine: [number, number] | undefined;
  let coarse: [number, number] | undefined;
  /** A window's lowest column for the eye at `column`: moved by `snap` once the eye strays past `stray` from its middle. */
  const windowFor = (was: [number, number] | undefined, column: readonly [number, number], n: number, stray: number, snap: number): [number, number] => {
    if (was && Math.abs(column[0] - (was[0] + n / 2)) <= stray && Math.abs(column[1] - (was[1] + n / 2)) <= stray) return was;
    return [Math.round(column[0] / snap) * snap - n / 2, Math.round(column[1] / snap) * snap - n / 2];
  };
  const farGroups = FAR_N / 8;

  let drift: readonly [number, number] = [0, 0];
  let band = 0;
  /** The generation the bakes last went whole for. */
  let warmAt = -1;
  const growing = Math.ceil(N / 4 / 8);
  const gathering = N / 8;

  return {
    /** The cubes near the eye, then the fine and the coarse level's columns past them. */
    renderers,
    shadowAt,
    veil,
    /** Each column's layers as bits, for tests to look the field over. */
    columns,
    /** The land's shadow map, for tests. */
    shadows,
    /** How many cubes face the air, as last read back. */
    get count() {
      return tally.latest ?? 0;
    },
    /**
     * Each list's room, as last read back: the cubes facing the air, and the fine and the coarse
     * level's columns, each with what its list lost past its room and the room it has.
     */
    get capacity() {
      const room = (wanted: number, most: number) => ({ wanted, lost: Math.max(0, wanted - most), room: most });
      const [fine, coarse] = farTally.latest ?? [0, 0];
      return { cubes: room(tally.latest ?? 0, MOST), fine: room(fine, FAR_MOST[0]), coarse: room(coarse, FAR_MOST[1]) };
    },

    /** How far the wind has carried the field, in cells along x and z, as of the last frame recorded. */
    get drift() {
      return drift;
    },

    /** How many columns the fine and the coarse level list, as last read back. */
    get farCount(): readonly [number, number] {
      return farTally.latest ?? [0, 0];
    },

    /** How deep in a cloud the eye is, in cells, 0 outside one, as last read back. */
    get inside() {
      return seen.latest ?? 0;
    },

    /** How much the veil covers the picture, as last read back. */
    get veiled() {
      const deep = seen.latest ?? 0;
      const t = Math.min(1, Math.max(0, deep / VEIL_DEEP));
      return deep > 0 ? VEIL_MOST * t * t * (3 - 2 * t) : 0;
    },

    /**
     * Moves the field with the wind and the eye at `eye`, grows the columns it scrolls in, bakes a
     * band of the land's shadow and the sun's depths for the light towards `sun`, all of them on
     * the first frame of a `generation`, and lists what each pass may see.
     */
    record(frame: Frame, sun: d.v3f, eye: readonly number[], generation: number) {
      const whole = warmAt < generation;
      warmAt = generation;
      drift = [WIND[0] * frame.time, WIND[1] * frame.time];
      const own = [eye[0]! - drift[0], eye[1]!, eye[2]! - drift[1]] as const;
      const column = [Math.floor(own[0] / CUBE), Math.floor(own[2] / CUBE)] as const;
      const was = low;
      low = windowFor(was, column, N, STRAY, SNAP);
      const scrolls = low !== was;
      const fineWas = fine;
      fine = windowFor(fineWas, column, FAR_N, FAR_STRAY, FAR_SNAP);
      const fineScrolls = fine !== fineWas;
      const coarseWas = coarse;
      coarse = windowFor(coarseWas, [Math.floor(own[0] / (2 * CUBE)), Math.floor(own[2] / (2 * CUBE))], FAR_N, FAR_STRAY, FAR_SNAP);
      const coarseScrolls = coarse !== coarseWas;
      const baking = sun.y >= SHADOW_SUN;
      const lit = sun.y > 0.01;
      const sunGroups = lit ? (SUN_TEXELS * LAYERS * (whole ? SUN_TEXELS : SUN_ROWS)) / BAKE_LANES : 0;
      const farSunGroups = lit ? (FAR_SUN_TEXELS * FAR_SUN_GROUPS * 4 * (whole ? FAR_SUN_TEXELS : FAR_SUN_ROWS)) / BAKE_LANES : 0;
      const shadowGroups = baking ? (SHADOW_TEXELS * (whole ? SHADOW_TEXELS : ROWS)) / BAKE_LANES : 0;
      const split = [1, 1 + sunGroups, 1 + sunGroups + farSunGroups, 1 + sunGroups + farSunGroups + shadowGroups] as const;
      field.write({
        drift: d.vec3f(drift[0], 0, drift[1]),
        low: d.vec2i(...low),
        was: d.vec2i(...(was ?? low)),
        fine: d.vec2i(...fine),
        fineWas: d.vec2i(...(fineWas ?? fine)),
        coarse: d.vec2i(...coarse),
        coarseWas: d.vec2i(...(coarseWas ?? coarse)),
        all: whole ? 1 : 0,
        band,
        split: d.vec4u(...split),
        sun: d.vec3f(sun.x, sun.y, sun.z),
        eye: d.vec3f(...own),
      });
      if (baking) weather.patch({ bankSun: d.vec4f(sun.x, sun.y, sun.z, 0), bankShadow: d.vec4f(drift[0], drift[1], eye[0]!, eye[2]!) });
      else weather.patch({ bankSun: d.vec4f(0, -1, 0, 0) });
      const raw = root.unwrap(frame.encoder);
      if (scrolls || fineScrolls || coarseScrolls) {
        const growth = frame.encoder.beginComputePass();
        if (scrolls) grow.with(growth).dispatchWorkgroups(growing, N / 8);
        if (fineScrolls) growFine.with(growth).dispatchWorkgroups(farGroups, farGroups);
        if (coarseScrolls) growCoarse.with(growth).dispatchWorkgroups(farGroups, farGroups);
        growth.end();
        if (scrolls) {
          raw.copyBufferToTexture({ buffer: root.unwrap(staged), bytesPerRow: N, rowsPerImage: LAYERS }, { texture: root.unwrap(volume) }, [N, LAYERS, N]);
          raw.clearBuffer(root.unwrap(counted));
        }
        if (fineScrolls) raw.clearBuffer(root.unwrap(farCounted), 0, 4);
        if (coarseScrolls) raw.clearBuffer(root.unwrap(farCounted), 4, 4);
        const listing = frame.encoder.beginComputePass();
        if (scrolls) gather.with(listing).dispatchWorkgroups(gathering, gathering);
        if (fineScrolls) gatherFine.with(listing).dispatchWorkgroups(farGroups, farGroups);
        if (coarseScrolls) gatherCoarse.with(listing).dispatchWorkgroups(farGroups, farGroups);
        listing.end();
        if (scrolls) {
          raw.copyBufferToBuffer(root.unwrap(counted), 0, root.unwrap(listed), 0, 4);
          tally.request();
          tally.capture(frame);
        }
        if (fineScrolls || coarseScrolls) {
          raw.copyBufferToBuffer(root.unwrap(farCounted), 0, root.unwrap(farList), 0, 8);
          farTally.request();
          farTally.capture(frame);
        }
      }
      set.flush();
      fineSet.flush();
      coarseSet.flush();
      const pass = frame.encoder.beginComputePass();
      bakes.with(pass).dispatchWorkgroups(Math.min(split[3], BAKE_STRIDE), Math.ceil(split[3] / BAKE_STRIDE));
      band = (band + 1) % BANDS;
      for (const drawn of renderers) drawn.cull(pass);
      pass.end();
      seen.request();
      seen.capture(frame);
    },

    initAsync: () =>
      Promise.all([grow, gather, growFine, growCoarse, gatherFine, gatherCoarse, bakes].map((kernel) => kernel.initAsync?.())).then(() => undefined),

    destroy() {
      set.destroy();
      fineSet.destroy();
      coarseSet.destroy();
      fineRuns.destroy();
      coarseRuns.destroy();
      farList.destroy();
      farCounted.destroy();
      farTally.destroy();
      volume.destroy();
      shadows.destroy();
      sunDepths.destroy();
      farSunDepths.destroy();
      columns.destroy();
      staged.destroy();
      list.destroy();
      counted.destroy();
      listed.destroy();
      seen.destroy();
      tally.destroy();
    },
  };
}
