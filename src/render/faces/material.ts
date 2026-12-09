import { cameras, images, materials, shading, tone } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { barky, floored, Kind, layered, leafy, luminous, metallic, rocky, woody } from '../../world/cells.ts';
import { spacingOf } from '../../terrain/core/layout.ts';
import { GAIN as GI_GAIN, PLANE as GI_PLANE } from '../../terrain/core/gi.ts';
import {
  alpineToneOf,
  broadleafOf,
  clumpOf,
  colorOf,
  FLOOR,
  GROVE,
  kept,
  LAWN,
  lawnOf,
  mixLooks,
  pebbleOf,
  roughnessOf,
  standColorOf,
  standing,
  stratumOf,
  strewnOf,
  tonedTreeColorOf,
  turfOf,
} from '../../world/land.ts';
import type { Terrain } from '../../terrain/terrain.ts';
import { brackenFaces, brackenTiles, brackenWidths, flowerLayer } from '../bracken.ts';
import * as foliage from '../foliage.ts';
import { bladesAt, FAR_BLADES } from '../grass.ts';
import { CROWN_CLOSING_TEXELS } from '../leaftile.ts';
import { FADE, KEPT, REGIONS, Shown, SLIDING } from '../lod.ts';
import { stainRadiance } from '../../world/stain.ts';
import { COVER, REACH as PEBBLES } from '../pebbles.ts';
import type { Stands } from '../stands.ts';
import { bounceShare, lightTint, sunFace, surfaceSun } from '../surface.ts';
import type { Columns } from './columns.ts';
import { fadedOf, handing, handReachFrom, PARENT, reachFrom, smoothedIn } from './fades.ts';
import { CROWNS, farCrownsLit, farLandOf } from './farland.ts';
import { createGlass } from './glass.ts';
import { Corner, Felled, FELLED, NO_LEAVES, ONLY_VOLUME, Seen, worldOf } from './layout.ts';
import {
  axisOf,
  crownPlaceOf,
  CUT,
  DEPTH_AT,
  depthOf,
  directionOf,
  dryOf,
  faceKindOf,
  FLAT,
  flagged,
  GROUND,
  grownLeaf,
  INNER,
  OPEN,
  openAt,
  planeOf,
  regionOf,
  ROOF,
  SHARP,
  sidesOf,
  sizeOf,
  towards,
  upOf,
} from './pack.ts';

const CROWN_LAYER = brackenTiles.length;
/** Layers of `public/blocks.png`: the block patterns plus the leaf tile */
export const PATTERNS = CROWN_LAYER + 1;
// Entries store the first layer, with up to three extra variants in the two low bits
const faceEntry = (slot: number) => slot * 4 + brackenWidths[slot]! - 1;
const BRACKEN_FACES = tgpu.const(
  d.arrayOf(d.vec3i, brackenFaces.length),
  brackenFaces.map(([top, side, base]) => d.vec3i(faceEntry(top), faceEntry(side), faceEntry(base))),
);
const PLAIN = Array.from({ length: PATTERNS }, (_, i) => ({
  width: 1,
  height: 1,
  pixels: new Uint8Array(i === CROWN_LAYER ? [128, 0, 128, 128] : [128, 0, 0, 255]),
}));

const FACE_VARIATION = 0.22;
/** Near bump height in cells */
const BUMP = 0.014;
const BEDROCK_LIGHT = 0.6;
/** Risers shade as a slope as they narrow from this many pixels tall to one */
const RISER = 2;
/** Max relief tilt, and the edge-on threshold below which faces get none */
const [TILT, EDGE_ON] = [0.6, 0.05];
/** Backlit crown transmission against a low sun */
const GLOW = 0.7;
/**
 * Minimum daytime sky for recipe-tree bark under its crown, so no side of the wood goes black.
 * Lower at dusk, and scaled under canopy by `foliage.groundSeen` like the leaves' ground light
 */
const SHELTERED = 0.6;
/** Darkening per leaf cell of depth into the crown */
const DEEPER = 0.82;
/** Debug level tints for `levels === 1` */
const TINTS = tgpu.const(d.arrayOf(d.vec3f, REGIONS), [
  d.vec3f(0.9),
  d.vec3f(1, 0.25, 0.2),
  d.vec3f(1, 0.75, 0.1),
  d.vec3f(0.2, 0.9, 0.3),
  d.vec3f(0.15, 0.6, 1),
  d.vec3f(0.7, 0.3, 1),
  d.vec3f(1, 0.4, 0.75),
  d.vec3f(0.9, 0.9, 0.35),
  d.vec3f(0.35, 0.9, 0.9),
]);

/** Compile-time switches that strip ring or leaf shading from a pipeline */
const volumeOnly = tgpu.comptime(() => ONLY_VOLUME.$);
const noLeaves = tgpu.comptime(() => NO_LEAVES.$);
/** Near crown leaf shading: tone, placement light, relative height, thinness above, and leaf cells above */
const CrownShade = d.struct({ tone: d.f32, shaded: d.f32, height: d.f32, thin: d.f32, top: d.f32 });

/** Whether a full cell of `kind` shows its wood's rings rather than bark on a face looking in `direction`: a trunk's cut ends */
const ringed = (kind: number, direction: number) => {
  'use gpu';
  const trunk = kind === Kind.bark || kind === Kind.oakBark || kind === Kind.giantBark || kind === Kind.palmBark;
  return trunk && (direction === 2 || direction === 3);
};
/** The kind whose pattern and reference colour a full cell's face takes, `Kind.wood`'s rings on a trunk's cut ends */
const inkOf = (kind: number, direction: number) => {
  'use gpu';
  return std.select(kind, d.u32(Kind.wood), ringed(kind, direction));
};
/** The heartwood colour of a trunk's rings, by its bark: a birch's pale cream, an oak's golden tan, a giant's cedar, a palm's fibrous tan */
const heartwoodOf = (kind: number) => {
  'use gpu';
  let color = d.vec3f(0.46, 0.37, 0.24);
  if (kind === Kind.oakBark) color = d.vec3f(0.26, 0.17, 0.095);
  if (kind === Kind.giantBark) color = d.vec3f(0.22, 0.125, 0.075);
  if (kind === Kind.palmBark) color = d.vec3f(0.3, 0.21, 0.115);
  return color;
};

/**
 * Mikkelsen's bump mapping for unparametrized surfaces, from screen derivatives of `height`.
 * Near edge-on faces keep their normal, and the tilt is capped at `TILT`
 */
const bumped = (dx: d.v3f, dy: d.v3f, normal: d.v3f, height: number) => {
  'use gpu';
  const across = std.cross(dy, normal);
  const down = std.cross(normal, dx);
  const det = std.dot(dx, across);
  const edgeOn = std.abs(det) <= EDGE_ON * std.length(dx) * std.length(dy);
  const slope = (across * std.dpdx(height) + down * std.dpdy(height)) / std.select(det, 1, edgeOn);
  const steep = std.length(slope);
  return std.normalize(normal - slope * std.select(std.min(1, TILT / std.max(steep, 1e-6)), 0, edgeOn));
};
/** `rough` widened where the shading normal changes faster than a pixel */
const widened = (rough: number, shaded: d.v3f, resolved: number) => {
  'use gpu';
  const changing = (std.dot(std.dpdx(shaded), std.dpdx(shaded)) + std.dot(std.dpdy(shaded), std.dpdy(shaded))) * resolved * resolved;
  return std.sqrt(std.min(rough * rough + std.min(changing * 0.5, 0.18), 1));
};

// Keeps branches continuous across cells. Each crown plane shifts by half a spray so gaps never line up into a tunnel
const crownUv = (at: d.v3f, uv: d.v2f, facing: d.v3f) => {
  'use gpu';
  const plane = d.i32(std.round(std.dot(at, std.abs(facing))));
  return uv * 0.5 + d.vec2f(plane & 1, (plane >> 1) & 1) * 0.5;
};
/** Thin wood's pattern `uv` turned to run along the branch and centred across it, as its `trunk` lays it */
const alongWood = (uv: d.v2f, trunk: d.v2f) => {
  'use gpu';
  return std.select(d.vec2f(uv.x - trunk.x + 0.5, uv.y), d.vec2f(uv.y - trunk.x + 0.5, uv.x), trunk.y > 1.5);
};
/** Pixel footprint on the face plane in cells, the larger axis */
const spreadOf = (uv: d.v2f) => {
  'use gpu';
  return std.max(std.length(std.dpdx(uv)), std.length(std.dpdy(uv)));
};
/** Depth below the top of a ring's side, 0 on other faces */
const belowOf = (corner: d.Infer<typeof Corner>) => {
  'use gpu';
  const direction = directionOf(corner.shape);
  const region = regionOf(corner.shade);
  if (region === 0 || axisOf(direction) === 1) return d.f32(0);
  const size = d.vec2f(sizeOf(corner.shape));
  const cell = spacingOf(region - 1);
  const upright = sidesOf(direction).x === 1;
  const tall = std.select(size.y, size.x, upright);
  return tall - std.select(corner.across.y, corner.across.x, upright) * std.min(tall, cell);
};

/** Low sun glowing through thin upper crown edges towards the eye, `near` the point from it */
const glowOf = (near: d.v3f, at: d.v3f, thin: number, color: d.v3f) => {
  'use gpu';
  const sun = shading.towardsSun();
  const behind = std.pow(std.saturate(std.dot(std.normalize(near), sun)), 8);
  if (behind * thin <= 0.03) return d.vec3f();
  const air = shading.settings();
  const through = foliage.pointSun.$(at + sun * 2.5);
  return air.sunColor * (air.sunIntensity * through * behind * thin * GLOW) * color;
};
const barkSkyOf = (sky: number, seen: number) => {
  'use gpu';
  return std.max(sky, SHELTERED * std.mix(0.35, 1, std.smoothstep(0.05, 0.35, shading.towardsSun().y)) * seen);
};

/** Crown bounce on wood, as strong on tops as on sides and no stronger underneath, so limb steps never band */
const barkGroundOf = (color: d.v3f, shaded: d.v3f, seen: number) => {
  'use gpu';
  return foliage.groundLight(color, d.vec3f(1, std.min(shaded.y, 0), 0)) * (1 + std.min(shaded.y, 0) * 0.5) * seen;
};
/** Ground light on thin palm fronds, lit almost as much underneath */
const frondGroundOf = (color: d.v3f, shaded: d.v3f) => {
  'use gpu';
  return foliage.groundLight(color, shaded) * (1 + std.min(shaded.y, 0) * 0.5);
};
/**
 * `lit` with single-bounce daylight for cave mouths and alcoves, as much as the `share` multi-bounce
 * GI leaves it, and a faint fill deep in caves
 */
const daylightFill = (lit: d.v3f, color: d.v3f, shaded: d.v3f, creased: number, bounceGi: number, caveDepth: number, share: number) => {
  'use gpu';
  let filled = d.vec3f(lit);
  if (bounceGi > 0.001 && share > 0.001) {
    const air = shading.settings();
    const sunUp = std.max(shading.towardsSun().y, 0);
    const bounceTint = std.mix(d.vec3f(0.65, 0.72, 0.85), d.vec3f(1.06, 0.88, 0.68), std.saturate(sunUp * 2.5));
    const upwardCatch = 0.55 + 0.45 * (0.5 - 0.5 * shaded.y);
    const gi = bounceGi * std.smoothstep(0, 0.025, bounceGi);
    filled += color * air.sunColor * bounceTint * (air.sunIntensity * sunUp * gi * 0.085 * upwardCatch * (0.45 + 0.55 * creased) * share);
  }
  if (caveDepth > 0.2) filled += color * d.vec3f(0.0012, 0.0013, 0.0016) * (caveDepth * (0.4 + 0.6 * creased));
  return filled;
};
const tintOf = (region: number, open: number, facing: d.v3f) => {
  'use gpu';
  const toward = std.max(0.35, std.dot(facing, std.normalize(d.vec3f(0.4, 0.8, 0.45))));
  return TINTS.$[region] * ((0.2 + 0.8 * open) * toward);
};

/** `blocks` holds `PATTERNS` layers of `public/blocks.png`, plain by default */
export function createMaterial(
  root: TgpuRoot,
  terrain: Terrain,
  columns: Columns,
  shown: TgpuUniform<typeof Shown>,
  eye: cameras.CameraBase,
  stands: Stands,
  blocks: readonly images.Picture[] = PLAIN,
  anisotropy = 8,
  time?: TgpuUniform<d.F32>,
) {
  /** Magma and lamps animate by this clock, which stands still unless the caller drives it */
  const clock = time ?? root.createUniform(d.f32);
  const { bounceAt, clearTintTo, clearTo, fieldIn, shelterAt, shelterInfoAt } = terrain;
  const { lookSmoothed, coarserShadeAt, skyUnder } = columns;
  const texture = images.array(root, blocks, { color: 'linear', mips: blocks !== PLAIN });
  const patterns = texture.createView(d.texture2dArray(d.f32));
  const smooth = images.sampler(root, { anisotropy });
  const pixelated = images.sampler(root, { filter: 'nearest' });
  /** Grass cutout ink skips anisotropy because thin blade edges gain little from it */
  const plain = images.sampler(root);

  /** 0..1 leaf hole closing, driven by texel density and capped by distance from the eye */
  const closingAt = (at: d.v3f, spread: number) => {
    'use gpu';
    const off = std.abs(at - eye.uniform.$.position);
    const sharp = 1 / (spread * CROWN_CLOSING_TEXELS);
    return std.saturate(
      std.max((SHARP[0] - sharp) / (SHARP[0] - SHARP[1]), (std.max(std.max(off.x, off.z), off.y) - CUT[0]) / (CUT[1] - CUT[0])),
    );
  };
  const holeAt = (corner: d.Infer<typeof Corner>, uv: d.v2f, closing: number) => {
    'use gpu';
    const kind = faceKindOf(corner.shade);
    if (!leafy(kind) || depthOf(corner.shape, corner.shade, kind) >= INNER) return false;
    const sampleAt = crownUv(worldOf(corner), uv, d.vec3f(towards(directionOf(corner.shape))));
    return std.textureSampleLevel(patterns.$, pixelated.$, sampleAt, CROWN_LAYER, 0).y > closing + 1 / 512;
  };

  /** Picks one of up to four pattern variants per block from a seeded roll */
  const paintOf = (kind: number, direction: number, at: d.v3f, facing: d.v3f, uv: d.v2f, across: d.v2f, down: d.v2f) => {
    'use gpu';
    const face = BRACKEN_FACES.$[kind];
    const entry = std.select(std.select(face.y, face.x, direction === 2), face.z, direction === 3);
    const extra = entry & 3;
    let layer = entry >> 2;
    if (extra > 0) {
      randf.seed3(std.floor(at - facing * 0.5));
      layer += std.min(extra, d.i32(randf.sample() * d.f32(extra + 1)));
    }
    return std.textureSampleGrad(patterns.$, smooth.$, uv, layer, across, down);
  };
  /** A tree kind's colour in the grove square of `at`, toned by the stand it grows in */
  const standColorAt = (kind: number, at: d.v3f) => {
    'use gpu';
    const square = std.floor(at.xz / GROVE);
    let color = tonedTreeColorOf(kind, square);
    if (standing(kind)) color = standColorOf(color, stands.at(square), broadleafOf(kind));
    return color;
  };

  /**
   * Leaf tile tone darkened by `depth`, the leaf cells in front of the face, then a vertical
   * gradient from the leaf cells below and above as `place` holds them: dark underneath, bright at
   * the cap. `sides` is the face's size in cells and `pixel` where the pixel lies on it
   */
  const crownShadeAt = (
    depth: number,
    place: d.v2f,
    sides: d.v2f,
    pixel: d.v2f,
    kind: number,
    direction: number,
    at: d.v3f,
    uv: d.v2f,
    facing: d.v3f,
    across: d.v2f,
    down: d.v2f,
  ) => {
    'use gpu';
    let tone = std.pow(DEEPER, depth);
    const spray = std.textureSampleGrad(patterns.$, smooth.$, crownUv(at, uv, facing), CROWN_LAYER, across * 0.5, down * 0.5).x;
    tone *= 0.64 + spray * 0.84;
    const under = place.x;
    const over = place.y;
    const upright = sidesOf(direction).x === 1;
    const up = std.select(pixel.y, pixel.x, upright);
    const tall = std.select(sides.y, sides.x, upright);
    let height = (under + up) / (under + tall + over);
    if (axisOf(direction) === 1) height = std.select(under / (under + 1 + over), (under + 1) / (under + 1 + over), facing.y > 0);
    // Fir caps catch less light than broadleaf caps so conifer woods stay deep green from above.
    // Thin palm fronds are lit almost as much underneath
    const frond = kind === Kind.frond;
    const fir = kind === Kind.fir || frond;
    const cap = std.select(std.select(1, std.select(1.12, 1.04, fir), facing.y > 0.5), std.select(0.7, 0.92, frond), facing.y < -0.5);
    const shaded = std.mix(std.select(0.5, 0.8, frond), std.select(1.2, 1.08, fir), std.smoothstep(0, 1, height)) * cap;
    return CrownShade({
      tone,
      shaded,
      height,
      thin: std.saturate(1 - over / 2) * (0.3 + 0.7 * height),
      top: (1 - height) * (under + tall + over),
    });
  };
  /** `crownShadeAt` for a face as the volume or the twigs list it */
  const crownShadeOf = (
    corner: d.Infer<typeof Corner>,
    kind: number,
    direction: number,
    at: d.v3f,
    uv: d.v2f,
    facing: d.v3f,
    across: d.v2f,
    down: d.v2f,
  ) => {
    'use gpu';
    const depth = d.f32(depthOf(corner.shape, corner.shade, kind));
    const sides = d.vec2f(sizeOf(corner.shape));
    return crownShadeAt(depth, crownPlaceOf(corner.shade), sides, corner.across, kind, direction, at, uv, facing, across, down);
  };

  const { traceReflect, glassTintPixelOf, glassReflectPixelOf } = createGlass(terrain, shown, paintOf);

  /** `ONLY_VOLUME` compiles out ring shading and `NO_LEAVES` compiles out leaf shading */
  const pixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const direction = directionOf(corner.shape);
    const axis = axisOf(direction);
    const region = volumeOnly() ? d.u32(0) : regionOf(corner.shade);
    const level = std.max(d.i32(region) - 1, 0);
    const cell = spacingOf(level);
    const at = worldOf(corner);
    const away = std.length(corner.near.xz);
    const dx = std.dpdx(corner.near);
    const dy = std.dpdy(corner.near);
    // Measure in output pixels so the look stays stable at any render scale
    const resolved = shown.$.resolved;
    const footprint = std.length(std.abs(dx) + std.abs(dy)) * resolved;
    const climb = (std.abs(dx.y) + std.abs(dy.y)) * resolved;

    // Once a cell is a few pixels wide, shade it as the smooth land so far mountains do not stripe
    // into lit tops and dark sides. A level about to fade measures cells as the coarser level, and
    // the volume only smooths inside the hand-over band
    const reach = reachFrom(at);
    const parent = volumeOnly()
      ? d.f32(0)
      : std.saturate((reach / cell - FADE + PARENT) / PARENT) * d.f32(region > 0 && region < REGIONS - 1);
    let smoothing = std.saturate(3 - (cell * (1 + parent)) / footprint) * std.select(handing(handReachFrom(at)), 1, region > 0);
    // Risers thinner than a pixel or two shade as a slope, or gentle shaded slopes shimmer with contour lines
    let kind = faceKindOf(corner.shade);
    const leaves = !noLeaves() && leafy(kind);
    const riser = d.f32(upOf(corner.shape));
    if (riser > 0 && !leaves) smoothing = std.max(smoothing, std.saturate(RISER - riser / footprint));
    const sized = smoothing;
    const smoothed = smoothedIn(region, reach);
    smoothing = std.max(smoothing, smoothed);
    // Stretch undersides always face down
    if (direction === 3 && flagged(corner.shape, kind, FLAT)) smoothing = 0;
    // Blend towards the coarser level's look before this level fades
    let look = lookSmoothed(level, at.xz, smoothing);
    if (!volumeOnly() && parent > 0) look = mixLooks(look, lookSmoothed(level + 1, at.xz, smoothing), parent);
    const canopyChange = std.fwidth(look.canopy) * resolved;
    const facing = d.vec3f(towards(direction));
    // Tops morphing into smooth land tilt only as far as their corners have moved, never ahead of the geometry
    const tilting = direction === 2 && smoothed > sized;
    const tilted = std.normalize(look.normal * d.vec3f(smoothed, 1, smoothed));
    const normal = std.normalize(std.select(std.mix(facing, look.normal, smoothing), std.mix(tilted, look.normal, sized), tilting));
    // Ring sides show soil, then stone, below the top
    if (!volumeOnly() && layered(kind)) {
      const below = belowOf(corner);
      if (below > 4) kind = Kind.stone;
      else if (below > 1 && (kind === Kind.grass || floored(kind))) kind = Kind.soil;
    }

    // Far faces blend into the far land and tall cliff sides take its rock, strata and snow. Fully
    // far pixels skip the block material, and the pattern once its bump fades, except for lamps
    const earthen = layered(kind) || rocky(kind);
    const cliff = std.select(0, std.saturate(footprint * 2 - 0.5), axis !== 1 && earthen);
    const farShare = std.max(smoothing, cliff);
    const bumping = std.saturate(1.5 - footprint * 6);
    const nearMaterial = farShare < 1;

    // One pattern tile per world cell. Grass sides and trunk ends have their own patterns
    let uv = planeOf(at, axis);
    if (!leaves && corner.trunk.y > 0.5) uv = alongWood(uv, corner.trunk);
    const turned = d.vec2f(uv.x * 0.8 - uv.y * 0.6, uv.x * 0.6 + uv.y * 0.8);
    // Apply TAA's mip bias, log2(drawn / shown) - 1, through scaled gradients
    const across = std.dpdx(uv) * (resolved * 0.5);
    const down = std.dpdy(uv) * (resolved * 0.5);
    let mask = d.f32(0);
    let detail = d.f32(1);
    let pigment = d.vec3f(1);
    let reference = d.vec3f(1);
    if (nearMaterial || bumping > 0 || kind === Kind.lamp || kind === Kind.drain) {
      const ink = std.select(kind, inkOf(kind, direction), corner.trunk.y <= 0.5);
      const paint = paintOf(ink, direction, at, facing, uv, across, down);
      pigment = d.vec3f(paint.xyz);
      reference = colorOf(ink);
      detail = paint.w * 2;
      if (kind === Kind.grass && direction !== 2) {
        mask = std.select(paint.w, 0, direction === 3);
        reference = std.mix(colorOf(Kind.soil), reference, mask);
        if (axis !== 1) detail = tone.luminance(pigment) / tone.luminance(reference);
      }
      if (kind === Kind.lamp) mask = std.select(paint.w, 0, direction === 3);
    }

    const dry = dryOf(corner.shade);
    let crown = standColorAt(kind, at);
    if (ringed(kind, direction) && corner.trunk.y <= 0.5) crown = heartwoodOf(kind);
    let color = d.vec3f();
    if (nearMaterial) {
      color = std.copy(crown);
      if (kind === Kind.stone) color = color * alpineToneOf(at.y, stratumOf(at.y, at.xz), std.max(cell, climb * 3));
      if ((corner.shade & GROUND) !== 0) {
        // Snowfield looks store the ground beneath so far land can add its own snow
        color = std.select(look.color, colorOf(Kind.snow), kind === Kind.snow);
        if (rocky(kind)) color = colorOf(kind);
        if (kind === Kind.grass) {
          // Near turf is bare soil darkened under thick blades. Further out it takes the lawn colour as blades thin
          const near = std.saturate((LAWN - away) / (LAWN * 0.4));
          const bare = color * (1 - 0.55 * near * std.saturate(clumpOf(std.floor(at.xz)) - 0.35));
          color = std.mix(bare, lawnOf(color, dry, at.xz, away), 1 - bladesAt(away) / FAR_BLADES);
        }
        // Take on pebble colour where pebbles shrink away
        const strewn = strewnOf(kind, at.y, look.rock) * std.saturate((away / PEBBLES - 0.6) / 0.4);
        color = std.mix(color, pebbleOf(kind, look.color), strewn * COVER);
      } else if (kind === Kind.grass) {
        // Grass sides show soil under a turf fringe
        color = std.mix(colorOf(Kind.soil), turfOf(dry), mask);
      }
      // Forest banks darken with the floor
      if ((corner.shade & GROUND) === 0 && (kind === Kind.grass || kind === Kind.soil || kind === Kind.podzol || kind === Kind.moss)) {
        color = std.mix(color, FLOOR, std.saturate(look.canopy * 2.5) * 0.7);
      }
      if (kind === Kind.clay || (kind === Kind.stone && axis !== 1)) {
        // Rock strata a few cells thick, averaged out before a band gets thinner than a few pixels
        randf.seed2(d.vec2f(std.floor(at.y / 3 - facing.y * 0.1), std.floor(at.x / 61 + at.z / 89)));
        const clay = kind === Kind.clay;
        const band = std.select(0.85 + 0.25 * randf.sample(), 0.6 + 0.65 * randf.sample(), clay);
        color *= std.mix(std.select(0.975, 0.925, clay), band, kept(6, footprint * 3));
      }
      color *= pigment / reference;
      // Per-block tone jitter in the volume and the finest ring
      randf.seed3(std.floor(at - facing * 0.5));
      color *= 1 + (randf.sample() - 0.5) * 0.08 * (1 - parent) * d.f32(level === 0);
    }

    let farRelief = d.f32(0);
    if (farShare > 0) {
      // Coarse far walls stay walls, so their strata draw no ledges
      const strata = std.select(1, smoothing, axis !== 1);
      const far = farLandOf(look, kind, dry, at, footprint, climb, away, cell * (1 + parent), canopyChange, strata);
      color = std.mix(color, far.color, farShare);
      farRelief = far.relief * farShare;
    }
    // Per-block tone jitter on ground at every level until blocks shrink under a few pixels
    if (earthen) {
      randf.seed3(std.floor((at - facing * 0.5) / cell) + 0.37);
      color *= 1 + (randf.sample() - 0.5) * FACE_VARIATION * kept(cell, footprint) * (1 - parent);
    }

    // Far foliage: cell-sized leaf clumps and broader masses, each fading before it is subpixel
    let bent = d.vec3f();
    const crowned = leaves && (volumeOnly() || region <= 4);
    let height = d.f32(1);
    let thin = d.f32(0);
    // Broadleaf blocks use the leaf lighting model
    let leafing = false;
    let albedo = d.vec3f();
    let leafWay = d.vec3f(0, 1, 0);
    let leafTop = d.f32(0);
    let leafCell = d.vec3f();
    if (!noLeaves() && leaves) {
      if (crowned) {
        const leaf = crownShadeOf(corner, kind, direction, at, uv, facing, across, down);
        color *= leaf.tone;
        color *= leaf.shaded;
        height = leaf.height;
        thin = leaf.thin;
        if (kind !== Kind.fir && kind !== Kind.frond) {
          leafing = true;
          albedo = foliage.leafColorOf(crown * (pigment / reference), leaf.tone) * foliage.BLOCK.share;
          leafCell = std.floor(at - facing * 0.5) + 0.5;
          leafTop = leaf.top;
        }
      } else if (!volumeOnly()) {
        const near = std.saturate(2 - footprint * 2.5);
        const far = std.saturate(2 - footprint * 0.5) * (1 - smoothing * 0.5);
        const calm = 0.4;
        const fine = perlin2d.sampleWithGradient(uv * 1.1 + 7.7);
        const broad = perlin2d.sampleWithGradient(turned * 0.3 + 3.1);
        color *= std.max(0.88 + 0.45 * calm * fine.x * near + 0.4 * calm * broad.x * far, 0.4);
        color *= std.select(std.select(1, 1.12, facing.y > 0.5), 0.55, facing.y < -0.5);
        const tilt = fine.yz * (0.4 * near * calm) + broad.yz * (0.4 * far * calm);
        const sideways = std.select(d.vec3f(1, 0, 0), d.vec3f(0, 0, 1), axis === 0);
        const up = std.select(d.vec3f(0, -1, 0), d.vec3f(0, 0, 1), axis === 1);
        bent = sideways * tilt.x + up * tilt.y;
      }
    }

    // Roofed ring faces are open at the corners and store their sky in the low byte
    const roofed = flagged(corner.shape, kind, ROOF);
    const baked = !volumeOnly() && roofed && region > 0;
    let open = openAt(std.select(corner.shade, corner.shade | OPEN, baked), std.saturate(corner.across));
    // Sliding blocks ease to the coarser block's corner shade per pixel, which darkens only one cell up its walls
    const slid = volumeOnly() ? d.f32(0) : std.select(fadedOf(region, reach), 0, region >= SLIDING);
    if (!volumeOnly() && slid > 0 && !woody(kind)) open = std.mix(open, coarserShadeAt(level, direction, (at - facing * 0.5).xz, at), slid);
    if (crowned) open = 1;
    const creased = std.mix(open, 0.8, smoothing);
    // Sky from the volume's air, or from the land look's openness in the rings
    let outside = std.select(1, look.open, earthen);
    if (baked) outside *= d.f32(corner.shade & 0xff) / 255;
    else if (roofed && fieldIn(at) < 1) outside *= skyUnder(d.u32(level), at + normal * 0.5);
    const shelterInfo = shelterInfoAt(at + normal * 0.5, outside);
    let sky = shelterInfo.x;
    const caveDepth = shelterInfo.w;
    // Wood under a canopy shares its leaves' shaded sky and ground
    const seen = foliage.groundSeen(sky);
    const bark = barky(kind);
    if (bark) sky = barkSkyOf(sky, seen);
    if (crowned) color *= std.mix(0.7, 1, sky);

    const isMetal = metallic(kind);
    const isMirror = kind === Kind.drain;
    const isMagma = luminous(kind);
    const baseColor = color * (0.78 + 0.22 * creased);
    let material = materials.matte(baseColor);
    if (isMetal) {
      // Luminance-only pattern modulation keeps metal tints free of the base texture's hue
      const metalLuma = tone.luminance(pigment) / std.max(tone.luminance(reference), 0.001);
      material = materials.metal(shown.$.metal.xyz * (metalLuma * (0.88 + 0.12 * creased)), shown.$.metal.w);
    } else if (isMirror) {
      material = materials.metal(color * (1.15 + 0.18 * creased), 0.16);
    }

    // Bump fades before its grain is subpixel. Roughness widens where the normal changes faster than a pixel
    const bumpScale = std.select(std.select(1, 0.5, isMetal), 0, kind === Kind.lamp || leaves);
    const relief = (detail - 1) * BUMP * bumping * bumpScale + farRelief;
    const shaded = std.normalize(bumped(dx, dy, normal, relief) - bent);
    let rough = std.mix(roughnessOf(kind), 0.9, smoothing);
    if (isMetal) {
      rough = std.clamp(shown.$.metal.w * std.mix(0.74, 1.36, std.saturate(1 - (detail - 0.5) * 0.7)), 0.04, 0.34);
    } else if (isMirror) {
      rough = std.clamp(0.14 + 0.12 * std.abs(detail - 1), 0.1, 0.24);
    } else if (!leaves && kind !== Kind.lamp && !isMagma) {
      // Crevices stay matte while raised facets catch raking light
      const ridge = std.clamp((detail - 0.95) * 0.55, -0.14, 0.14) * bumping;
      rough = std.clamp(rough - ridge, 0.62, 0.96);
    }
    material.roughness = widened(rough, shaded, resolved);
    const cavity = std.mix(
      1,
      std.mix(0.8, 1.08, std.saturate((detail - 0.55) / 0.7)),
      bumping * d.f32(!(leaves || isMagma || kind === Kind.lamp)),
    );
    material.occlusion = (0.22 + 0.78 * creased * creased) * sky * cavity;

    let magmaMask = d.f32(0);
    if (isMagma) {
      // Dark crust plates with glowing fissures that churn in world space
      const lavaMask = std.smoothstep(0.11, 0.34, pigment.x - pigment.z * 0.85);
      magmaMask = lavaMask;
      const t = clock.$;
      const flowUv = std.select(
        d.vec2f(uv.x * 1.15, at.y * 0.65) + d.vec2f(0, -t * 0.32),
        at.xz * 0.52 + d.vec2f(t * 0.12, t * 0.09),
        axis === 1,
      );
      const rawChurn = std.saturate(
        0.5 + 0.5 * (perlin2d.sample(flowUv) * 0.68 + perlin2d.sample(flowUv * 2.1 - d.vec2f(t * 0.16, -t * 0.11)) * 0.32),
      );
      const churn = std.smoothstep(0.18, 0.84, rawChurn);
      const pulse = 0.86 + 0.14 * std.sin(t * 1.5 + rawChurn * 4.2);
      const core = std.saturate(pigment.y / std.max(pigment.x, 0.001));
      const heat = std.saturate((core * 0.52 + churn * 0.56) * lavaMask * pulse);
      const crimson = std.mix(d.vec3f(0.68, 0.025, 0.002), d.vec3f(1.0, 0.22, 0.006), std.smoothstep(0.08, 0.44, heat));
      const gold = std.mix(crimson, d.vec3f(1.0, 0.66, 0.06), std.smoothstep(0.42, 0.78, heat));
      const hot = std.mix(gold, d.vec3f(1.0, 0.92, 0.42), std.smoothstep(0.76, 0.95, heat));
      material.color = std.mix(d.vec3f(0.022, 0.018, 0.02) * (0.65 + 0.65 * detail), d.vec3f(0.02, 0.004, 0.001), lavaMask);
      material.emission = hot * (lavaMask * (0.22 + 2.35 * heat * heat));
      material.roughness = std.mix(0.94, 0.55, lavaMask);
    }
    if (kind === Kind.lamp) {
      const lampCell = std.floor(at - facing * 0.5);
      randf.seed3(lampCell);
      const phase = randf.sample() * 6.2832;
      const t = clock.$;
      const breath = 0.91 + 0.09 * (0.65 * std.sin(t * 4.8 + phase) + 0.35 * std.sin(t * 11.3 + phase * 2.1));
      const glass = std.saturate(mask);
      const hot = d.vec3f(2.6, 1.38, 0.38) * glass + d.vec3f(1.5, 1.15, 0.62) * (glass * glass);
      const frame = d.vec3f(0.015, 0.005, 0.001) * (1 - glass);
      material.emission = (hot + frame) * breath;
    }

    let lit = d.vec3f();
    let leafSky = d.f32(1);
    let bounced = d.f32(0);
    if (volumeOnly()) bounced = shown.$.gi * fieldIn(at);
    bounceShare.$ = bounced;
    if (!noLeaves() && leafing) {
      const place = foliage.placeOf(at, height, sky);
      leafSky = place.y;
      leafWay = foliage.crownWayAt(at, corner.trunk, facing, place.x);
      lit = foliage.leafLit(albedo, at, leafWay, foliage.sunOf(at, leafCell, facing, leafTop), place.y);
    } else {
      // Far woods draw as block crowns over meadows and raised tops, fading before two pixels
      // across on the least foreshortened axis. Each lighting path runs only where it shows
      const size = cell * 0.5;
      let crownBlend = d.f32(0);
      if (
        !volumeOnly() &&
        region >= CROWNS.from &&
        axis === 1 &&
        facing.y > 0 &&
        smoothing < 1 &&
        (leaves || (kind === Kind.grass && look.canopy > 0.04))
      ) {
        const narrowest = std.min(std.length(dx), std.length(dy)) * resolved;
        crownBlend = std.saturate((size / narrowest) * 0.5 - 1) * (1 - smoothing);
      }

      if (crownBlend < 1) {
        lightTint.$ = d.vec4f(1);
        let sunMode = d.f32(0);
        if (volumeOnly()) {
          const hasStained = (shown.$.flags & 1) !== 0;
          const shelteredRock = caveDepth > 0.01 || (sky < 0.72 && shelterInfo.y < 0.15);
          if (hasStained) sunMode = 2;
          else if (shelteredRock) sunMode = 1;
        }
        sunFace.$ = d.vec4f(facing, sunMode);
        lit = shading.shade(material, shading.pointAt(at, shaded));
      }
      if (crownBlend > 0) {
        const canopy = std.select(look.canopy, 1, leaves);
        const crowns = farCrownsLit(
          at,
          std.normalize(std.neg(corner.near)),
          size,
          canopy,
          leaves,
          crown,
          material.color,
          material.roughness,
          material.occlusion,
        );
        lit = std.mix(lit, crowns, crownBlend);
      }

      if (volumeOnly() && bounced > 0) {
        const air = shading.settings();
        const own = air.sunColor * (air.sunIntensity * std.max(std.dot(facing, shading.towardsSun()), 0) * std.max(surfaceSun.$, 0));
        const around = std.max(bounceAt(at, facing, shown.$.giFrom) - colorOf(kind) * own * GI_PLANE, d.vec3f());
        let diffuseShare = std.select(1, std.select(0.65, 0.92, isMetal), isMetal || isMirror);
        if (isMagma) diffuseShare = 0.18 * (1 - magmaMask);
        lit += material.color * around * (GI_GAIN * bounced * diffuseShare * (0.45 + 0.55 * creased));

        if (isMetal || isMirror) {
          const clarity = std.saturate(1 - material.roughness * 1.55);
          if (clarity > 0.02) {
            const viewDir = std.normalize(std.neg(corner.near));
            const reflDir = std.reflect(std.neg(viewDir), shaded);
            const hit = traceReflect(at + facing * 0.08, reflDir, shown.$.giFrom);
            if (hit.w > 0) {
              const ndotv = std.saturate(std.dot(shaded, viewDir));
              const f0 = std.select(d.vec3f(0.52, 0.55, 0.6), material.color, isMetal);
              const fresnel = f0 + (1 - f0) * std.pow(1 - ndotv, 5);
              const reflTint = std.select(hit.xyz, std.mix(hit.xyz, hit.xyz * (material.color * 1.2), 0.35), isMetal);
              lit += reflTint * fresnel * (hit.w * bounced * clarity * 0.85);
            }
          }
        }
      }
      // Single-bounce daylight stands in where multi-bounce GI is off or faded
      lit = daylightFill(lit, material.color, shaded, creased, shelterInfo.z, caveDepth, 1 - bounced);
    }

    // Bedrock stays grey under blue skylight and keeps a light floor so it reads at shaft bottoms
    if (kind === Kind.bedrock) lit = std.max(std.mix(lit, d.vec3f(tone.luminance(lit)), 0.85), material.color * BEDROCK_LIGHT);
    if (bark) lit += barkGroundOf(material.color, shaded, seen);
    if (!noLeaves()) {
      if (kind === Kind.frond) lit += frondGroundOf(material.color, shaded);
      if (leafing && grownLeaf(corner.shape)) lit += foliage.groundLight(albedo, leafWay) * foliage.groundSeen(leafSky);
      if (crowned && !leafing) lit += glowOf(corner.near, at, thin, color);
    }
    if (shown.$.levels === 1) lit = tintOf(region, open, facing);
    return Seen({ color: d.vec4f(lit, KEPT + level) });
  };

  /**
   * `pixelOf` for thin recipe wood: bark, fronds and vine leaves with no roof or ground flags. Twigs
   * keep their own material when subpixel instead of switching to far land
   */
  const twigPixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const direction = directionOf(corner.shape);
    const at = worldOf(corner);
    const dx = std.dpdx(corner.near);
    const dy = std.dpdy(corner.near);
    const resolved = shown.$.resolved;
    const footprint = std.length(std.abs(dx) + std.abs(dy)) * resolved;
    const kind = faceKindOf(corner.shade);
    const leaves = leafy(kind);

    let smoothing = std.saturate(3 - 1 / footprint) * handing(handReachFrom(at));
    const riser = d.f32(upOf(corner.shape));
    if (riser > 0 && !leaves) smoothing = std.max(smoothing, std.saturate(RISER - riser / footprint));
    const facing = d.vec3f(towards(direction));
    let normal = std.copy(facing);
    if (smoothing > 0) normal = std.normalize(std.mix(facing, lookSmoothed(0, at.xz, smoothing).normal, smoothing));
    const bumping = std.saturate(1.5 - footprint * 6);

    let uv = planeOf(at, axisOf(direction));
    if (!leaves && corner.trunk.y > 0.5) uv = alongWood(uv, corner.trunk);
    const across = std.dpdx(uv) * (resolved * 0.5);
    const down = std.dpdy(uv) * (resolved * 0.5);
    const paint = paintOf(kind, direction, at, facing, uv, across, down);
    const tint = d.vec3f(paint.xyz) / colorOf(kind);
    const crown = standColorAt(kind, at);
    let color = crown * tint;
    randf.seed3(std.floor(at - facing * 0.5));
    color *= 1 + (randf.sample() - 0.5) * 0.08;

    let leaf = CrownShade({ tone: 1, shaded: 1, height: 1, thin: 0, top: 0 });
    let open = openAt(corner.shade, std.saturate(corner.across));
    if (leaves) {
      leaf = crownShadeOf(corner, kind, direction, at, uv, facing, across, down);
      color *= leaf.tone;
      color *= leaf.shaded;
      open = 1;
    }
    // Broadleaf vine leaves use the crown leaf model
    const leafing = leaves && kind !== Kind.fir && kind !== Kind.frond;
    const creased = std.mix(open, 0.8, smoothing);
    let sky = shelterAt(at + normal * 0.5, d.f32(1));
    const seen = foliage.groundSeen(sky);
    if (barky(kind)) sky = barkSkyOf(sky, seen);
    if (leaves) color *= std.mix(0.7, 1, sky);

    const material = materials.matte(color * (0.78 + 0.22 * creased));
    const relief = (paint.w * 2 - 1) * BUMP * bumping * d.f32(!leaves);
    const shaded = std.normalize(bumped(dx, dy, normal, relief));
    material.roughness = widened(std.mix(roughnessOf(kind), 0.9, smoothing), shaded, resolved);
    material.occlusion = (0.22 + 0.78 * creased * creased) * sky;

    let lit = d.vec3f();
    if (leafing) {
      const albedo = foliage.leafColorOf(crown * tint, leaf.tone) * foliage.BLOCK.share;
      const place = foliage.placeOf(at, leaf.height, sky);
      const way = foliage.crownWayAt(at, corner.trunk, facing, place.x);
      lit = foliage.leafLit(albedo, at, way, foliage.sunOf(at, std.floor(at - facing * 0.5) + 0.5, facing, leaf.top), place.y);
    } else lit = shading.shade(material, shading.pointAt(at, shaded));
    if (barky(kind)) lit += barkGroundOf(material.color, shaded, seen);
    if (kind === Kind.frond) lit += frondGroundOf(material.color, shaded);
    if (leaves && !leafing) lit += glowOf(corner.near, at, leaf.thin, color);
    if (shown.$.levels === 1) lit = tintOf(0, open, facing);
    return Seen({ color: d.vec4f(lit, KEPT) });
  };

  /** `v` turned by the unit quaternion `q` */
  const turnedBy = (q: d.v4f, v: d.v3f) => {
    'use gpu';
    return v + std.cross(q.xyz, std.cross(q.xyz, v) + v * q.w) * 2;
  };
  /** Where a felled box's pixel lies on its face's pattern: thin wood's runs along it as `twigPixelOf` lays it */
  const felledUv = (v: d.Infer<typeof Felled>, leaves: boolean) => {
    'use gpu';
    let uv = planeOf(v.at, axisOf(v.look.x & 7));
    if (!leaves && v.trunk.y > 0.5) uv = alongWood(uv, v.trunk);
    return uv;
  };
  /** A felled tree's outer leaves cut holes as the volume's did, closing by `spread` */
  const felledHoled = (v: d.Infer<typeof Felled>, uv: d.v2f, spread: number) => {
    'use gpu';
    const kind = (v.look.x >>> FELLED.kind) & 0x1f;
    const thin = ((v.look.x >>> FELLED.thin) & 1) !== 0;
    if (!leafy(kind) || thin || ((v.look.y >>> DEPTH_AT) & 3) >= INNER) return false;
    const sampleAt = crownUv(v.at, uv, d.vec3f(towards(v.look.x & 7)));
    const world = v.near + cameras.current.$.position;
    return std.textureSampleLevel(patterns.$, pixelated.$, sampleAt, CROWN_LAYER, 0).y > closingAt(world, spread) + 1 / 512;
  };

  /**
   * A felled tree's box, shaded as the volume's faces (`pixelOf`'s finest level) or, for its thin
   * wood, the twigs' (`twigPixelOf`) shade the cells it stood in: its patterns, colour and crown
   * place from where it stood, its light from where it is turned now. `held` is the sky the
   * standing tree had there, `shelterInfoAt` from a copy of the field taken before its cells left;
   * the sky now is no brighter until its crown has gone, as `cell.w` says
   */
  const felledPixelOf = (v: d.Infer<typeof Felled>, held: d.v4f) => {
    'use gpu';
    const direction = v.look.x & 7;
    const kind = (v.look.x >>> FELLED.kind) & 0x1f;
    const thin = ((v.look.x >>> FELLED.thin) & 1) !== 0;
    const leaves = leafy(kind);
    const at = v.at;
    const world = v.near + cameras.current.$.position;
    const dx = std.dpdx(v.near);
    const dy = std.dpdy(v.near);
    const resolved = shown.$.resolved;
    const footprint = std.length(std.abs(dx) + std.abs(dy)) * resolved;
    const facing = d.vec3f(towards(direction));
    const normal = std.normalize(v.normal);
    const bumping = std.saturate(1.5 - footprint * 6);

    const uv = felledUv(v, leaves);
    const across = std.dpdx(uv) * (resolved * 0.5);
    const down = std.dpdy(uv) * (resolved * 0.5);
    // A full cell's trunk shows its rings on its cut ends, as `pixelOf` does; thin wood keeps its bark all round
    const ink = std.select(inkOf(kind, direction), kind, thin);
    const paint = paintOf(ink, direction, at, facing, uv, across, down);
    const tint = d.vec3f(paint.xyz) / colorOf(ink);
    const detail = paint.w * 2;
    let crown = standColorAt(kind, at);
    if (ink !== kind) crown = heartwoodOf(kind);
    let color = crown * tint;
    randf.seed3(std.floor(at - facing * 0.5));
    color *= 1 + (randf.sample() - 0.5) * 0.08;

    let leaf = CrownShade({ tone: 1, shaded: 1, height: 1, thin: 0, top: 0 });
    let open = std.select(openAt(v.look.y, std.saturate(v.across)), 1, thin);
    if (leaves) {
      const depth = d.f32((v.look.y >>> DEPTH_AT) & 3);
      leaf = crownShadeAt(depth, crownPlaceOf(v.look.y), d.vec2f(1), v.across, kind, direction, at, uv, facing, across, down);
      color *= leaf.tone;
      color *= leaf.shaded;
      open = 1;
    }
    const leafing = leaves && kind !== Kind.fir && kind !== Kind.frond;
    const creased = open;
    // The sky where it stood, never brighter where it is until its crown has gone
    const now = shelterInfoAt(world + normal * 0.5, d.f32(1));
    const info = std.mix(d.vec4f(std.min(held.x, now.x), held.yzw), now, v.cell.w);
    let sky = info.x;
    const seen = foliage.groundSeen(sky);
    const bark = barky(kind);
    if (bark) sky = barkSkyOf(sky, seen);
    if (leaves) color *= std.mix(0.7, 1, sky);

    const material = materials.matte(color * (0.78 + 0.22 * creased));
    const relief = (detail - 1) * BUMP * bumping * d.f32(!leaves);
    const shaded = std.normalize(bumped(dx, dy, normal, relief));
    let rough = roughnessOf(kind);
    // Volume wood keeps crevices matte where raised facets catch raking light, as `pixelOf` does
    const block = !thin && !leaves;
    if (block) rough = std.clamp(rough - std.clamp((detail - 0.95) * 0.55, -0.14, 0.14) * bumping, 0.62, 0.96);
    material.roughness = widened(rough, shaded, resolved);
    const cavity = std.mix(1, std.mix(0.8, 1.08, std.saturate((detail - 0.55) / 0.7)), bumping * d.f32(block));
    material.occlusion = (0.22 + 0.78 * creased * creased) * sky * cavity;

    let lit = d.vec3f();
    let way = d.vec3f(0, 1, 0);
    let leafSky = d.f32(1);
    let albedo = d.vec3f();
    bounceShare.$ = 0;
    if (leafing) {
      albedo = foliage.leafColorOf(crown * tint, leaf.tone) * foliage.BLOCK.share;
      const place = foliage.placeOf(world, leaf.height, sky);
      leafSky = place.y;
      way = turnedBy(v.turn, foliage.crownWayAt(at, v.trunk, facing, place.x));
      lit = foliage.leafLit(albedo, world, way, foliage.sunOf(world, v.cell.xyz, normal, leaf.top), place.y);
    } else {
      lightTint.$ = d.vec4f(1);
      sunFace.$ = d.vec4f(normal, 0);
      lit = shading.shade(material, shading.pointAt(world, shaded));
      // The volume's single-bounce daylight and cave fill, all of it as no multi-bounce GI lights it; the twigs take neither
      lit = daylightFill(lit, material.color, shaded, creased, std.select(info.z, 0, thin), std.select(info.w, 0, thin), d.f32(1));
    }
    if (bark) lit += barkGroundOf(material.color, shaded, seen);
    if (kind === Kind.frond) lit += frondGroundOf(material.color, shaded);
    if (leafing && !thin && ((v.look.x >>> FELLED.grown) & 1) !== 0) lit += foliage.groundLight(albedo, way) * foliage.groundSeen(leafSky);
    if (leaves && !leafing) lit += glowOf(v.near, world, leaf.thin, color);
    return Seen({ color: d.vec4f(lit, KEPT) });
  };

  /** Point-light DDA occlusion and stained-glass filtering inside the volume */
  const pointReach: shading.AttenuationHook = (point, toLight, distance, range, _slot) => {
    'use gpu';
    lightTint.$ = d.vec4f(1);
    if (std.dot(point.normal, toLight) <= 0) return d.f32(0);
    const fall = shading.falloff(distance, range);
    if (fall <= 0) return d.f32(0);
    if (distance <= 0.35 || range > 40) return fall;
    const start = point.position + point.normal * 0.04;
    const span = std.max(distance - 0.04, 0);
    if ((shown.$.flags & 1) !== 0) {
      const traced = clearTintTo(start, toLight, span, d.f32(0), shown.$.stain);
      lightTint.$ = d.vec4f(traced.xyz, 1);
      return fall * traced.w;
    }
    return fall * clearTo(start, toLight, span, d.f32(0));
  };
  /**
   * The first call is the sun: trace voxel sealing or stain only once the shadow map passes light.
   * Later calls apply the point light's stained transmittance from `pointReach`
   */
  const stainedReflect: shading.ReflectHook = (material, point, direction, radiance) => {
    'use gpu';
    const face = d.vec4f(sunFace.$);
    sunFace.$ = d.vec4f();
    if (radiance.x + radiance.y + radiance.z <= 0 || std.dot(point.normal, direction) <= 0) return d.vec3f();
    if (face.w > 0.5) {
      if (std.dot(face.xyz, direction) <= 0.001) {
        surfaceSun.$ = 0;
        return d.vec3f();
      }
      const start = point.position + face.xyz * 0.03;
      if (face.w > 1.5) {
        const traced = clearTintTo(start, direction, d.f32(22), d.f32(0), shown.$.stain);
        if (traced.w <= 0) {
          surfaceSun.$ = 0;
          return d.vec3f();
        }
        return shading.pbr(material, point, direction, stainRadiance(radiance, traced.xyz) * traced.w);
      }
      const vis = clearTo(start, direction, d.f32(22), d.f32(0));
      if (vis <= 0) {
        surfaceSun.$ = 0;
        return d.vec3f();
      }
      return shading.pbr(material, point, direction, radiance * vis);
    }
    const tint = d.vec4f(lightTint.$);
    lightTint.$ = d.vec4f(1);
    return shading.pbr(material, point, direction, stainRadiance(radiance, tint.xyz) * tint.w);
  };

  return {
    pixelOf,
    twigPixelOf,
    glassTintPixelOf,
    glassReflectPixelOf,
    pointReach,
    stainedReflect,

    /** Eye cutout. Holes close as their pixels shrink on screen */
    holeIn: (corner: d.Infer<typeof Corner>) => {
      'use gpu';
      const at = worldOf(corner);
      const uv = planeOf(at, axisOf(directionOf(corner.shape)));
      return holeAt(corner, uv, closingAt(at, spreadOf(uv) * shown.$.world));
    },
    /** Shadow cutout. Holes close by distance from the eye */
    castHoleIn: (corner: d.Infer<typeof Corner>) => {
      'use gpu';
      const at = worldOf(corner);
      const uv = planeOf(at, axisOf(directionOf(corner.shape)));
      return holeAt(corner, uv, closingAt(at, std.distance(at, eye.uniform.$.position) / shown.$.focal));
    },

    /** A felled tree's boxes, which keep the look of the cells they stood in: see `felledPixelOf` */
    felled: {
      pixelOf: felledPixelOf,
      /** Eye cutout of its outer leaves, as `holeIn` */
      holeIn: (v: d.Infer<typeof Felled>) => {
        'use gpu';
        const uv = felledUv(v, true);
        return felledHoled(v, uv, spreadOf(uv) * shown.$.world);
      },
      /** Shadow cutout, as `castHoleIn` */
      castHoleIn: (v: d.Infer<typeof Felled>) => {
        'use gpu';
        const uv = felledUv(v, true);
        const world = v.near + cameras.current.$.position;
        return felledHoled(v, uv, std.distance(world, eye.uniform.$.position) / shown.$.focal);
      },
      turnedBy,
    },
    /**
     * The look of a tree cell's bark or wood knocked loose from the volume, so its chunks wear the
     * cell they came from. `uv` is `planeOf(at, axisOf(direction))` of a point `at` on a face
     * looking in `direction`, with its screen gradients
     */
    timber: {
      /**
       * The colour the volume gives a face of `kind` looking in `direction` from `cell`, its stand's
       * and its block pattern included: bark along a trunk's sides and its rings on the ends
       */
      colorOf: (kind: number, direction: number, cell: d.v3f, uv: d.v2f, across: d.v2f, down: d.v2f) => {
        'use gpu';
        const facing = d.vec3f(towards(direction));
        const ink = inkOf(kind, direction);
        const paint = paintOf(ink, direction, cell + 0.5 + facing * 0.5, facing, uv, across, down);
        let color = standColorAt(kind, cell);
        if (ink !== kind) color = heartwoodOf(kind);
        return color * (paint.xyz / colorOf(ink));
      },
    },

    propInk: (uv: d.v2f) => {
      'use gpu';
      return std.textureSample(patterns.$, smooth.$, uv, CROWN_LAYER);
    },
    lawnInk: (uv: d.v2f, flower: boolean) => {
      'use gpu';
      const layer = std.select(d.i32(CROWN_LAYER), flowerLayer, flower);
      const ink = std.textureSample(patterns.$, plain.$, uv, layer);
      return std.select(ink.z, ink.w, flower);
    },

    destroy() {
      texture.destroy();
      if (!time) clock.buffer.destroy();
    },
  };
}
