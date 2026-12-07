import { cameras, images, materials, shading } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { barky, floored, Kind, layered, leafy, luminous, metallic, rocky, STOREYS, VOLUME, woody } from '../../world/cells.ts';
import { MARGIN } from '../../terrain/core/layout.ts';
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
import { stainColorAt, stainRadiance } from '../../world/stain.ts';
import { COVER, REACH as PEBBLES } from '../pebbles.ts';
import type { Stands } from '../stands.ts';
import { bounceShare, lightTint, sunFace, surfaceSun } from '../surface.ts';
import type { Columns } from './columns.ts';
import { fadedOf, handing, handReachFrom, PARENT, reachFrom, smoothedIn } from './fades.ts';
import { CROWNS, farCrownsLit, farLandOf } from './farland.ts';
import { Corner, NO_LEAVES, ONLY_VOLUME, Seen } from './layout.ts';
import {
  axisOf,
  crownPlaceOf,
  CUT,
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
/** The layers of `public/blocks.png` the faces' patterns take: the blocks' and the leaf tile. */
export const PATTERNS = CROWN_LAYER + 1;
// Field entries store the first layer and up to three further drawings in two low bits
const faceEntry = (slot: number) => slot * 4 + brackenWidths[slot]! - 1;
const BRACKEN_FACES = tgpu.const(
  d.arrayOf(d.vec3i, brackenFaces.length),
  brackenFaces.map(([top, side, base]) => d.vec3i(faceEntry(top), faceEntry(side), faceEntry(base))),
);
const PLAIN = Array.from({ length: PATTERNS }, (_, i) => ({ width: 1, height: 1, pixels: new Uint8Array(i === CROWN_LAYER ? [128, 0, 128, 128] : [128, 0, 0, 255]) }));
/** How far each ground block's tone strays from the next. */
const FACE_VARIATION = 0.22;
/** How far, in cells, a face's pattern stands out of it up close. */
const BUMP = 0.014;
/** Minimum light on bedrock. */
const BEDROCK_LIGHT = 0.6;
/** A riser shades as the slope it makes as it narrows from this many pixels tall to one. */
const RISER = 2;
/** The steepest slope relief turns a normal by, and how near edge-on a face shows none. */
const [TILT, EDGE_ON] = [0.6, 0.05];
/** How much light a crown lets through towards the eye against a low sun. */
const GLOW = 0.7;
/**
 * A recipe tree's bark under its crown sees at least this much of the sky by day, less as the sun
 * sets, and the sunlit ground lights it from under, so no side of its wood goes black; under a
 * canopy both fall as its leaves' ground light does, by `foliage.groundSeen`.
 */
const SHELTERED = 0.6;
/** How much darker a leaf face is a leaf cell deeper into its crown. */
const DEEPER = 0.82;
/** Each level's tint where `levels` is 1. */
const TINTS = tgpu.const(d.arrayOf(d.vec3f, REGIONS), [
  d.vec3f(0.9, 0.9, 0.9),
  d.vec3f(1, 0.25, 0.2),
  d.vec3f(1, 0.75, 0.1),
  d.vec3f(0.2, 0.9, 0.3),
  d.vec3f(0.15, 0.6, 1),
  d.vec3f(0.7, 0.3, 1),
  d.vec3f(1, 0.4, 0.75),
  d.vec3f(0.9, 0.9, 0.35),
  d.vec3f(0.35, 0.9, 0.9),
]);

/**
 * A normal turned as if the surface stood `height` out along it, from how the height changes
 * across the pixel, whose sides are `dx` and `dy`, after Mikkelsen's bump mapping of
 * unparametrized surfaces. A face seen nearly edge-on keeps its normal, and the turn stops at
 * `TILT`.
 */
const bumped = (dx: d.v3f, dy: d.v3f, normal: d.v3f, height: number) => {
  'use gpu';
  const across = std.cross(dy, normal);
  const down = std.cross(normal, dx);
  const det = std.dot(dx, across);
  const edgeOn = std.abs(det) <= EDGE_ON * std.length(dx) * std.length(dy);
  const slope = (across * std.dpdx(height) + down * std.dpdy(height)) / std.select(det, d.f32(1), edgeOn);
  const steep = std.length(slope);
  return std.normalize(normal - slope * std.select(std.min(1, TILT / std.max(steep, 1e-6)), d.f32(0), edgeOn));
};
// Parallel branches remain continuous across neighbouring cells. The next plane
// of the crown starts a half-spray over so that gaps do not cut a tunnel through the tree.
const crownUv = (at: d.v3f, uv: d.v2f, facing: d.v3f) => {
  'use gpu';
  const plane = d.i32(std.round(std.dot(at, std.abs(facing))));
  return uv * 0.5 + d.vec2f(d.f32(plane & 1), d.f32((plane >> 1) & 1)) * 0.5;
};
/** How far a face's pixel spans its plane at `uv`, in cells, the most of its two ways. */
const spreadOf = (uv: d.v2f) => {
  'use gpu';
  return std.max(std.length(std.dpdx(uv)), std.length(std.dpdy(uv)));
};
/** A corner's pixel's point in the world. */
const worldOf = (corner: d.Infer<typeof Corner>) => {
  'use gpu';
  return corner.near + cameras.current.$.position;
};
/** How far a pixel lies under the top of a ring's side, nothing on other faces. */
const belowOf = (corner: d.Infer<typeof Corner>) => {
  'use gpu';
  const direction = directionOf(corner.shape);
  const region = regionOf(corner.shade);
  if (region === 0 || axisOf(direction) === 1) return d.f32(0);
  const size = d.vec2f(sizeOf(corner.shape));
  const cell = d.f32(d.u32(1) << (region - 1));
  const upright = sidesOf(direction).x === 1;
  const tall = std.select(size.y, size.x, upright);
  return tall - std.select(corner.across.y, corner.across.x, upright) * std.min(tall, cell);
};
/** Whether a drawing holds only the volume's faces, as `ONLY_VOLUME` says, or no leaves, as `NO_LEAVES` says. */
const volumeOnly = tgpu.comptime(() => ONLY_VOLUME.$);
const noLeaves = tgpu.comptime(() => NO_LEAVES.$);
/**
 * How a crown's leaf face near the eye shades: its tone, how its place in the crown lights it,
 * how high up the crown it lies, how thin the crown is over it, and the leaf cells over it.
 */
const CrownShade = d.struct({ tone: d.f32, shaded: d.f32, height: d.f32, thin: d.f32, top: d.f32 });

/** What the faces are made of, and how a pixel of one is lit, from its blocks' patterns, `PATTERNS` layers of `public/blocks.png`, plain by default. */
export function createMaterial(
  root: TgpuRoot,
  terrain: Terrain,
  columns: Columns,
  shown: TgpuUniform<typeof Shown>,
  eye: cameras.CameraBase,
  stands: Stands,
  blocks: readonly images.Picture[] = PLAIN,
  anisotropy = 8,
  time: TgpuUniform<d.F32> = root.createUniform(d.f32, 0),
) {
  const { bounceAt, clearTintTo, clearTo, fieldIn, shelterAt, shelterInfoAt, voxelAt, where } = terrain;
  const { lookSmoothed, coarserShadeAt, skyUnder } = columns;
  const texture = images.array(root, blocks, { color: 'linear', mips: blocks !== PLAIN });
  const patterns = texture.createView(d.texture2dArray(d.f32));
  const smooth = images.sampler(root, { anisotropy });
  const pixelated = images.sampler(root, { filter: 'nearest' });
  /** The grass blades' ink, which they cut out by, read without anisotropy: a thin blade's edge gains little from its extra samples. */
  const plain = images.sampler(root);

  /**
   * How far a leaf block at `at` has closed its holes, from 0 to 1, where a drawn pixel spans
   * `spread` cells of its face the most: by the pixels a pixel of its tile spans, and at the latest
   * by its reach from the eye.
   */
  const closingAt = (at: d.v3f, spread: number) => {
    'use gpu';
    const off = std.abs(at - eye.uniform.$.position);
    const sharp = 1 / (spread * CROWN_CLOSING_TEXELS);
    return std.saturate(std.max((SHARP[0] - sharp) / (SHARP[0] - SHARP[1]), (std.max(std.max(off.x, off.z), off.y) - CUT[0]) / (CUT[1] - CUT[0])));
  };
  /** Whether a pixel of the volume at `uv` on its face falls in a hole of its leaf block's tile, closed as far as `closing`. */
  const holeAt = (corner: d.Infer<typeof Corner>, uv: d.v2f, closing: number) => {
    'use gpu';
    const kind = faceKindOf(corner.shade);
    if (!leafy(kind) || depthOf(corner.shape, corner.shade, kind) >= INNER) return false;
    const sampleAt = crownUv(worldOf(corner), uv, d.vec3f(towards(directionOf(corner.shape))));
    return std.textureSampleLevel(patterns.$, pixelated.$, sampleAt, CROWN_LAYER, 0).y > closing + 1 / 512;
  };

  /**
   * A block's pattern on a face of `kind` facing `direction`, at `uv` with its gradients `across`
   * and `down`: one of up to four drawings, as the block rolls.
   */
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
  /**
   * How a crown's leaf face near the eye shades: the leaf tile, its pixels sharp where its holes
   * are cut and its tones blended past, where its closed holes show the crown's depth, deeper
   * still on a face deeper in the crown; then dark under the crown and deep in it, lit at its cap,
   * as the leaves under a face and over it say how high up the crown the pixel lies.
   */
  const crownShadeOf = (corner: d.Infer<typeof Corner>, kind: number, direction: number, at: d.v3f, uv: d.v2f, facing: d.v3f, across: d.v2f, down: d.v2f) => {
    'use gpu';
    let tone = std.pow(DEEPER, d.f32(depthOf(corner.shape, corner.shade, kind)));
    const spray = std.textureSampleGrad(patterns.$, smooth.$, crownUv(at, uv, facing), CROWN_LAYER, across * 0.5, down * 0.5).x;
    tone *= 0.64 + spray * 0.84;
    const place = crownPlaceOf(corner.shade);
    const under = place.x;
    const over = place.y;
    const sides = d.vec2f(sizeOf(corner.shape));
    const upright = sidesOf(direction).x === 1;
    const up = std.select(corner.across.y, corner.across.x, upright);
    const tall = std.select(sides.y, sides.x, upright);
    let height = (under + up) / (under + tall + over);
    if (axisOf(direction) === 1) height = std.select(under / (under + 1 + over), (under + 1) / (under + 1 + over), facing.y > 0);
    // A fir's plates catch less light at its cap than a broadleaf's crown, so a wood of them
    // stays deep green from above; a palm's fronds are thin, and light under them as over them
    const frond = kind === Kind.frond;
    const fir = kind === Kind.fir || frond;
    const cap = std.select(std.select(d.f32(1), std.select(d.f32(1.12), d.f32(1.04), fir), facing.y > 0.5), std.select(d.f32(0.7), d.f32(0.92), frond), facing.y < -0.5);
    const shaded = std.mix(std.select(d.f32(0.5), d.f32(0.8), frond), std.select(d.f32(1.2), d.f32(1.08), fir), std.smoothstep(0, 1, height)) * cap;
    return CrownShade({ tone, shaded, height, thin: std.saturate(1 - over / 2) * (0.3 + 0.7 * height), top: (1 - height) * (under + tall + over) });
  };
  /** A low sun behind a crown, glowing through its thin upper edges towards the eye. */
  const glowOf = (corner: d.Infer<typeof Corner>, at: d.v3f, thin: number, color: d.v3f) => {
    'use gpu';
    const sun = shading.towardsSun();
    const behind = std.pow(std.saturate(std.dot(std.normalize(corner.near), sun)), 8);
    if (behind * thin <= 0.03) return d.vec3f();
    const air = shading.settings();
    const through = foliage.pointSun.$(at + sun * 2.5);
    return air.sunColor * (air.sunIntensity * through * behind * thin * GLOW) * color;
  };
  /** A recipe tree's bark's sky under its crown, which falls as `seen`, its leaves' ground light, does. */
  const barkSkyOf = (sky: number, seen: number) => {
    'use gpu';
    return std.max(sky, SHELTERED * std.mix(0.35, 1, std.smoothstep(0.05, 0.35, shading.towardsSun().y)) * seen);
  };
  /** Each level's tint where `levels` is 1. */
  const tintOf = (region: number, open: number, facing: d.v3f) => {
    'use gpu';
    const toward = std.max(0.35, std.dot(facing, std.normalize(d.vec3f(0.4, 0.8, 0.45))));
    return TINTS.$[region] * ((0.2 + 0.8 * open) * toward);
  };

  /**
   * Short 18-step Amanatides–Woo voxel reflection trace inside the `128³` volume (GI-mode only):
   * reflects nearby torches, molten magma, tinted stained windows, and GI-bounced stone/gold rooms
   * even behind the camera, returning `(radiance, hitMask)` with zero extra bindings.
   */
  const traceReflect = (start: d.v3f, dir: d.v3f, from: number) => {
    'use gpu';
    const origin = d.vec3i(where.$.levels[0].xy.x + MARGIN, where.$.floor, where.$.levels[0].xy.y + MARGIN);
    let cell = d.vec3i(std.floor(start));
    const stepDir = d.vec3i(
      std.select(d.i32(-1), d.i32(1), dir.x >= 0),
      std.select(d.i32(-1), d.i32(1), dir.y >= 0),
      std.select(d.i32(-1), d.i32(1), dir.z >= 0),
    );
    const inv = d.vec3f(
      std.select(d.f32(1e9), 1 / std.abs(dir.x), std.abs(dir.x) > 1e-5),
      std.select(d.f32(1e9), 1 / std.abs(dir.y), std.abs(dir.y) > 1e-5),
      std.select(d.f32(1e9), 1 / std.abs(dir.z), std.abs(dir.z) > 1e-5),
    );
    const nextEdge = d.vec3f(
      std.select(d.f32(cell.x), d.f32(cell.x + 1), dir.x >= 0),
      std.select(d.f32(cell.y), d.f32(cell.y + 1), dir.y >= 0),
      std.select(d.f32(cell.z), d.f32(cell.z + 1), dir.z >= 0),
    );
    let tMax = std.abs(nextEdge - start) * inv;
    let hitNorm = d.vec3f(0, 1, 0);
    for (let step = d.i32(0); step < 18; step++) {
      let t = d.f32(0);
      if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
        t = tMax.x;
        tMax.x += inv.x;
        cell.x += stepDir.x;
        hitNorm = d.vec3f(-d.f32(stepDir.x), 0, 0);
      } else if (tMax.y <= tMax.z) {
        t = tMax.y;
        tMax.y += inv.y;
        cell.y += stepDir.y;
        hitNorm = d.vec3f(0, -d.f32(stepDir.y), 0);
      } else {
        t = tMax.z;
        tMax.z += inv.z;
        cell.z += stepDir.z;
        hitNorm = d.vec3f(0, 0, -d.f32(stepDir.z));
      }
      const v = cell - origin;
      if (v.x < 0 || v.x >= VOLUME || v.y < 0 || v.y >= STOREYS || v.z < 0 || v.z >= VOLUME) break;
      const hit = voxelAt(v);
      if (hit === Kind.air || hit === Kind.glass) continue;
      if (hit === Kind.lamp) {
        // Analytical 3D sculpted torch silhouette inside the 1x1x1 voxel cell (teardrop flame + brazier + timber shaft)
        const cellOrigin = d.vec3f(cell);
        const flameCenter = cellOrigin + d.vec3f(0.5, 0.78, 0.5);
        const tFlame = std.max(std.dot(flameCenter - start, dir), t);
        const pFlame = start + dir * tFlame - flameCenter;
        const fDist = std.length(pFlame * d.vec3f(1 / 0.105, 1 / 0.175, 1 / 0.105));
        if (fDist < 1) {
          const core = std.smoothstep(0.95, 0.15, fDist);
          const flameCol = std.mix(d.vec3f(3.4, 1.15, 0.16), d.vec3f(5.2, 3.6, 1.4), core);
          return d.vec4f(flameCol, 1);
        }
        const ox = start.x - (cellOrigin.x + 0.5);
        const oz = start.z - (cellOrigin.z + 0.5);
        const a2 = dir.x * dir.x + dir.z * dir.z;
        const tAxis = std.select(t, std.max(-(ox * dir.x + oz * dir.z) / std.max(a2, 1e-5), t), a2 > 1e-5);
        const pAxis = start + dir * tAxis - cellOrigin;
        const rAxis = std.length(pAxis.xz - d.vec2f(0.5, 0.5));
        if (pAxis.y >= 0.48 && pAxis.y <= 0.64 && rAxis < 0.092) return d.vec4f(0.36, 0.16, 0.05, 1);
        if (pAxis.y >= 0.02 && pAxis.y < 0.48 && rAxis < 0.055) return d.vec4f(0.14, 0.09, 0.05, 1);
        continue;
      }
      if (hit === Kind.magma) return d.vec4f(2.2, 0.44, 0.04, 1);
      if (hit === Kind.stained) {
        const hitAt = start + dir * t;
        const rad = bounceAt(hitAt, hitNorm, from) * GI_GAIN;
        const tint = stainColorAt(cell, shown.$.stain);
        return d.vec4f(tint * (0.55 + rad * 0.9), 0.85);
      }
      const hitAt = start + dir * t;
      const rad = bounceAt(hitAt, hitNorm, from) * GI_GAIN;
      const hitSky = shelterAt(hitAt + hitNorm * 0.5, d.f32(1));
      const air = shading.settings();
      const sunDot = std.max(std.dot(hitNorm, shading.towardsSun()), 0);
      const directEst = air.sunColor * (air.sunIntensity * sunDot * hitSky * 0.32);
      const fade = 1 - std.smoothstep(12, 18, t);
      const hitColor = std.select(colorOf(hit), shown.$.metal.xyz, hit === Kind.gold);
      return d.vec4f(hitColor * (rad + directEst), fade);
    }
    return d.vec4f();
  };

  /**
   * How a corner's pixel of a face is lit. A drawing of the volume's faces alone, as `ONLY_VOLUME`
   * says, compiles out the rings' shading, and one of no leaves, as `NO_LEAVES` says, the leaves'.
   */
  const pixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const direction = directionOf(corner.shape);
    const axis = axisOf(direction);
    const region = volumeOnly() ? d.u32(0) : regionOf(corner.shade);
    const level = std.max(d.i32(region) - 1, 0);
    const cell = d.f32(d.i32(1) << d.u32(level));
    const at = worldOf(corner);
    const away = std.length(corner.near.xz);
    const dx = std.dpdx(corner.near);
    const dy = std.dpdy(corner.near);
    // What a shown pixel spans, however much smaller than the shown picture the land is drawn, so
    // the land's look keeps one tone at every factor
    const resolved = shown.$.resolved;
    const footprint = std.length(std.abs(dx) + std.abs(dy)) * resolved;
    const climb = (std.abs(dx.y) + std.abs(dy.y)) * resolved;
    // Where a cell shrinks to a few pixels, its faces shade as the land they make, so a far
    // mountain shows its form rather than stripes of lit tops and dark sides; a level about to
    // fade measures its cells as the coarser level's, and the volume smooths as level 0 does only
    // where it hands over
    const reach = reachFrom(at);
    const parent = volumeOnly() ? d.f32(0) : std.saturate((reach / cell - FADE + PARENT) / PARENT) * std.select(d.f32(0), d.f32(1), region > 0 && region < REGIONS - 1);
    let smoothing = std.saturate(3 - (cell * (1 + parent)) / footprint) * std.select(handing(handReachFrom(at)), d.f32(1), region > 0);
    // A step's riser thinner than a pixel or two shades as the slope it makes, or a gentle slope
    // in shade draws its contour lines, shimmering as they come and go
    let kind = faceKindOf(corner.shade);
    const leaves = !noLeaves() && leafy(kind);
    const riser = d.f32(upOf(corner.shape));
    if (riser > 0 && !leaves) smoothing = std.max(smoothing, std.saturate(RISER - riser / footprint));
    const sized = smoothing;
    const smoothed = smoothedIn(region, reach);
    smoothing = std.max(smoothing, smoothed);
    // A stretch's underside faces down whatever the land over it does
    if (direction === 3 && flagged(corner.shape, kind, FLAT)) smoothing = 0;
    // The cell's look, edgeless as it smooths, turning to the coarser level's before this one fades
    let look = lookSmoothed(level, at.xz, smoothing);
    if (!volumeOnly() && parent > 0) look = mixLooks(look, lookSmoothed(level + 1, at.xz, smoothing), parent);
    const canopyChange = std.fwidth(look.canopy) * resolved;
    const facing = d.vec3f(towards(direction));
    // A top turning into the smooth land tilts as its corners climb onto it, so it shades as the
    // slope it makes only as far as it lies on it, never lit flat ahead of its own shape
    const tilting = direction === 2 && smoothed > sized;
    const tilted = std.normalize(d.vec3f(look.normal.x * smoothed, look.normal.y, look.normal.z * smoothed));
    const normal = std.normalize(std.select(std.mix(facing, look.normal, smoothing), std.mix(tilted, look.normal, sized), tilting));
    // A ring's side shows what a column holds under its top: soil, then stone
    if (!volumeOnly() && layered(kind)) {
      const below = belowOf(corner);
      if (below > 4) kind = Kind.stone;
      else if (below > 1 && (kind === Kind.grass || floored(kind))) kind = Kind.soil;
    }

    // Far off, tops and sides blend into the land they make, and a cliff's tall sides take on
    // the far land's rock, strata and snow; where they take it whole the block's own material is
    // not worked out, nor its pattern once the pattern's bump has faded but for a lamp's glow
    const earthen = layered(kind) || rocky(kind);
    const cliff = std.select(d.f32(0), std.saturate(footprint * 2 - 0.5), axis !== 1 && earthen);
    const farShare = std.max(smoothing, cliff);
    const bumping = std.saturate(1.5 - footprint * 6);
    const nearMaterial = farShare < 1;

    // The pattern of a block's face, a cell of it to a world cell; a grass cell's sides and a
    // trunk's ends have patterns of their own
    let uv = planeOf(at, axis);
    // Thin wood's pattern runs along it, centred across it, as its corners say
    if (!leaves && corner.trunk.y > 0.5) uv = std.select(d.vec2f(uv.x - corner.trunk.x + 0.5, uv.y), d.vec2f(uv.y - corner.trunk.x + 0.5, uv.x), corner.trunk.y > 1.5);
    const turned = d.vec2f(uv.x * 0.8 - uv.y * 0.6, uv.x * 0.6 + uv.y * 0.8);
    // At the mip bias TAA's resolve asks for, log2(drawn / shown) - 1, as gradients scaled by
    // 2 to that power; it changes little here, since the patterns fade before they shrink
    const across = std.dpdx(uv) * (resolved * 0.5);
    const down = std.dpdy(uv) * (resolved * 0.5);
    let mask = d.f32(0);
    let detail = d.f32(1);
    let pigment = d.vec3f(1);
    let reference = d.vec3f(1);
    if (nearMaterial || bumping > 0 || kind === Kind.lamp || kind === Kind.drain) {
      const paint = paintOf(kind, direction, at, facing, uv, across, down);
      pigment = d.vec3f(paint.xyz);
      reference = colorOf(kind);
      detail = paint.w * 2;
      if (kind === Kind.grass && direction !== 2) {
        mask = std.select(paint.w, d.f32(0), direction === 3);
        reference = std.mix(colorOf(Kind.soil), reference, mask);
        const luma = d.vec3f(0.2126, 0.7152, 0.0722);
        if (axis !== 1) detail = std.dot(pigment, luma) / std.dot(reference, luma);
      }
      if (kind === Kind.lamp) mask = std.select(paint.w, d.f32(0), direction === 3);
    }

    const dry = dryOf(corner.shade);
    // A grove's crown colour, worked out once for the three places below that read it
    const square = std.floor(at.xz / GROVE);
    let crown = tonedTreeColorOf(kind, square);
    if (standing(kind)) crown = standColorOf(crown, stands.at(square), broadleafOf(kind));
    let color = d.vec3f();
    if (nearMaterial) {
      color = std.copy(crown);
      if (kind === Kind.stone) color = color * alpineToneOf(at.y, stratumOf(at.y, at.xz), std.max(cell, climb * 3));
      if ((corner.shade & GROUND) !== 0) {
        // A snowfield's look holds the ground under it, for the far land to lay its own snow over
        color = std.select(look.color, colorOf(Kind.snow), kind === Kind.snow);
        if (rocky(kind)) color = colorOf(kind);
        if (kind === Kind.grass) {
          // Turf near the eye lies bare under the blades, darker in their shade where the lawn is
          // thick; out where they thin away it takes on the colour they gave the lawn
          const near = std.saturate((LAWN - away) / (LAWN * 0.4));
          const bare = color * (1 - 0.55 * near * std.saturate(clumpOf(std.floor(at.xz)) - 0.35));
          color = std.mix(bare, lawnOf(color, dry, at.xz, away), 1 - bladesAt(away) / FAR_BLADES);
        }
        // Where pebbles shrink away, the ground takes on their colour
        const strewn = strewnOf(kind, at.y, look.rock) * std.saturate((away / PEBBLES - 0.6) / 0.4);
        color = std.mix(color, pebbleOf(kind, look.color), strewn * COVER);
      } else if (kind === Kind.grass) {
        // A grass cell's sides show the soil under a fringe of its turf
        color = std.mix(colorOf(Kind.soil), turfOf(dry), mask);
      }
      // A wood's banks darken with its floor
      if ((corner.shade & GROUND) === 0 && (kind === Kind.grass || kind === Kind.soil || kind === Kind.podzol || kind === Kind.moss)) {
        color = std.mix(color, FLOOR, std.saturate(look.canopy * 2.5) * 0.7);
      }
      if (kind === Kind.clay || (kind === Kind.stone && axis !== 1)) {
        // Rock lies in bands a few cells thick, each its own shade, red rock's from rust to pale,
        // evening out to their mean before a band is thinner than a few pixels
        randf.seed2(d.vec2f(std.floor(at.y / 3 - facing.y * 0.1), std.floor(at.x / 61 + at.z / 89)));
        const clay = kind === Kind.clay;
        const band = std.select(0.85 + 0.25 * randf.sample(), 0.6 + 0.65 * randf.sample(), clay);
        color *= std.mix(std.select(d.f32(0.975), 0.925, clay), band, kept(6, footprint * 3));
      }
      color *= pigment / reference;
      // Each block of the volume and the finest ring differs a little in tone from the next
      randf.seed3(std.floor(at - facing * 0.5));
      color *= 1 + (randf.sample() - 0.5) * 0.08 * (1 - parent) * std.select(d.f32(0), d.f32(1), level === 0);
    }
    let farRelief = d.f32(0);
    if (farShare > 0) {
      // Coarse far land's walls stay walls, so their strata draw no ledges of their own
      const strata = std.select(d.f32(1), smoothing, axis !== 1);
      const far = farLandOf(look, kind, dry, at, footprint, climb, away, cell * (1 + parent), canopyChange, strata);
      color = std.mix(color, far.color, farShare);
      farRelief = far.relief * farShare;
    }
    // Each ground block of every ring differs in tone from the next, near or far, until it
    // shrinks under a few pixels
    if (earthen) {
      randf.seed3(std.floor((at - facing * 0.5) / cell) + 0.37);
      color *= 1 + (randf.sample() - 0.5) * FACE_VARIATION * kept(cell, footprint) * (1 - parent);
    }

    // Foliage: clumps of leaves about a cell across that bulge towards the light with hollows
    // between, and broader masses past them, each fading before it is finer than a pixel
    let bent = d.vec3f();
    // A crown near the eye shades by its place in the crown, as its faces say
    const crowned = leaves && (volumeOnly() || region <= 4);
    let height = d.f32(1);
    let thin = d.f32(0);
    // A broadleaf's leaf block is lit as its leaves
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
          // The crown's blocks, painted with the leaf tile and lit as its leaves
          leafing = true;
          albedo = foliage.leafColorOf(crown * (pigment / reference), leaf.tone) * foliage.BLOCK.share;
          leafCell = std.floor(at - facing * 0.5) + 0.5;
          leafTop = leaf.top;
        }
      } else if (!volumeOnly()) {
        const near = std.saturate(2 - footprint * 2.5);
        const far = std.saturate(2 - footprint * 0.5) * (1 - smoothing * 0.5);
        const calm = d.f32(0.4);
        const fine = perlin2d.sampleWithGradient(uv * 1.1 + 7.7);
        const broad = perlin2d.sampleWithGradient(turned * 0.3 + 3.1);
        color *= std.max(0.88 + 0.45 * calm * fine.x * near + 0.4 * calm * broad.x * far, 0.4);
        color *= std.select(std.select(d.f32(1), d.f32(1.12), facing.y > 0.5), d.f32(0.55), facing.y < -0.5);
        const tilt = fine.yz * (0.4 * near * calm) + broad.yz * (0.4 * far * calm);
        const sideways = std.select(d.vec3f(1, 0, 0), d.vec3f(0, 0, 1), axis === 0);
        const up = std.select(d.vec3f(0, -1, 0), d.vec3f(0, 0, 1), axis === 1);
        bent = sideways * tilt.x + up * tilt.y;
      }
    }

    // A ring's roofed face is open at its corners, its byte holding its sky
    const roofed = flagged(corner.shape, kind, ROOF);
    const baked = !volumeOnly() && roofed && region > 0;
    let open = openAt(std.select(corner.shade, corner.shade | OPEN, baked), std.saturate(corner.across));
    // A sliding block stands where the coarser block stands, so it eases to that block's corner
    // shade, worked out here at the pixel: the coarser level darkens only a cell up its walls
    const slid = volumeOnly() ? d.f32(0) : std.select(fadedOf(region, reach), d.f32(0), region >= SLIDING);
    if (!volumeOnly() && slid > 0 && !woody(kind)) open = std.mix(open, coarserShadeAt(level, direction, (at - facing * 0.5).xz, at), slid);
    if (crowned) open = 1;
    const creased = std.mix(open, 0.8, smoothing);
    // The sky the volume's air sees, or out in the rings the open the land's look gives earth;
    // deep in a crown leaves darken by it
    let outside = std.select(1, look.open, earthen);
    if (baked) outside *= d.f32(corner.shade & 0xff) / 255;
    else if (roofed && fieldIn(at) < 1) outside *= skyUnder(d.u32(level), at + normal * 0.5);
    const shelterInfo = shelterInfoAt(at + normal * 0.5, outside);
    let sky = shelterInfo.x;
    const bounceGi = shelterInfo.z;
    const caveDepth = shelterInfo.w;
    // Under a canopy wood sees the shaded ground and sky its leaves see, so it keeps their shade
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
      // Neutral luminance modulation lets Gold / Iron / Chrome / Copper preserve crisp hammered ashlar masonry with zero yellow bleed
      const lumaWeights = d.vec3f(0.2126, 0.7152, 0.0722);
      const metalLuma = std.dot(pigment, lumaWeights) / std.max(std.dot(reference, lumaWeights), 0.001);
      material = materials.metal(shown.$.metal.xyz * (metalLuma * (0.88 + 0.12 * creased)), shown.$.metal.w);
    } else if (isMirror) {
      material = materials.metal(color * (1.15 + 0.18 * creased), 0.16);
    }
    // Up close the pattern stands out of the face cleanly, fading before its grain is finer than
    // a pixel; the roughness widens where the normal changes faster than a pixel can show
    const bumpScale = std.select(std.select(d.f32(1), d.f32(0.5), isMetal), d.f32(0), kind === Kind.lamp || leaves);
    const relief = (detail - 1) * BUMP * bumping * bumpScale + farRelief;
    const shaded = std.normalize(bumped(dx, dy, normal, relief) - bent);
    const changing = (std.dot(std.dpdx(shaded), std.dpdx(shaded)) + std.dot(std.dpdy(shaded), std.dpdy(shaded))) * resolved * resolved;
    let rough = std.mix(roughnessOf(kind), 0.9, smoothing);
    if (isMetal) {
      rough = std.clamp(shown.$.metal.w * std.mix(0.74, 1.36, std.saturate(1 - (detail - 0.5) * 0.7)), 0.04, 0.34);
    } else if (isMirror) {
      rough = std.clamp(0.14 + 0.12 * std.abs(detail - 1), 0.10, 0.24);
    } else if (!leaves && kind !== Kind.lamp && !isMagma) {
      // Spatially varying mineral/grain roughness: crevices stay velvety matte while raised rock facets catch subtle raking light
      const ridge = std.clamp((detail - 0.95) * 0.55, -0.14, 0.14) * bumping;
      rough = std.clamp(rough - ridge, 0.62, 0.96);
    }
    material.roughness = std.sqrt(std.min(rough * rough + std.min(changing * 0.5, 0.18), 1));
    const cavity = std.mix(d.f32(1), std.mix(0.80, 1.08, std.saturate((detail - 0.55) / 0.7)), bumping * std.select(d.f32(1), d.f32(0), leaves || isMagma || kind === Kind.lamp));
    material.occlusion = (0.22 + 0.78 * creased * creased) * sky * cavity;
    let magmaMask = d.f32(0);
    if (isMagma) {
      // Charred matte volcanic basalt plates stay dark rough rock while incandescent magma fissures churn in world space
      const lavaMask = std.smoothstep(0.11, 0.34, pigment.x - pigment.z * 0.85);
      magmaMask = lavaMask;
      const t = time.$;
      const flowUv = std.select(
        d.vec2f(uv.x * 1.15, at.y * 0.65) + d.vec2f(0, -t * 0.32),
        at.xz * 0.52 + d.vec2f(t * 0.12, t * 0.09),
        axis === 1,
      );
      const rawChurn = std.saturate(0.5 + 0.5 * (perlin2d.sample(flowUv) * 0.68 + perlin2d.sample(flowUv * 2.1 - d.vec2f(t * 0.16, -t * 0.11)) * 0.32));
      const churn = std.smoothstep(0.18, 0.84, rawChurn);
      const pulse = 0.86 + 0.14 * std.sin(t * 1.5 + rawChurn * 4.2);
      const core = std.saturate(pigment.y / std.max(pigment.x, 0.001));
      const heat = std.saturate((core * 0.52 + churn * 0.56) * lavaMask * pulse);
      const crimson = std.mix(d.vec3f(0.68, 0.025, 0.002), d.vec3f(1.0, 0.22, 0.006), std.smoothstep(0.08, 0.44, heat));
      const gold = std.mix(crimson, d.vec3f(1.0, 0.66, 0.06), std.smoothstep(0.42, 0.78, heat));
      const hot = std.mix(gold, d.vec3f(1.0, 0.92, 0.42), std.smoothstep(0.76, 0.95, heat));
      material.color = std.mix(d.vec3f(0.022, 0.018, 0.020) * (0.65 + 0.65 * detail), d.vec3f(0.02, 0.004, 0.001), lavaMask);
      material.emission = hot * (lavaMask * (0.22 + 2.35 * heat * heat));
      material.roughness = std.mix(0.94, 0.55, lavaMask);
    }
    if (kind === Kind.lamp) {
      const lampCell = std.floor(at - facing * 0.5);
      randf.seed3(lampCell);
      const phase = randf.sample() * 6.2832;
      const t = time.$;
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
      // Far woods stand as block crowns over their meadow and their raised columns' tops, fading
      // before they are two pixels across, the way the eye sees them least foreshortened; each
      // light is worked out only where it shows
      const size = cell * 0.5;
      let crownBlend = d.f32(0);
      if (!volumeOnly() && region >= CROWNS.from && axis === 1 && facing.y > 0 && smoothing < 1 && (leaves || (kind === Kind.grass && look.canopy > 0.04))) {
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
        const canopy = std.select(look.canopy, d.f32(1), leaves);
        const crowns = farCrownsLit(at, std.normalize(std.neg(corner.near)), size, canopy, leaves, crown, material.color, material.roughness, material.occlusion);
        lit = std.mix(lit, crowns, crownBlend);
      }
      if (volumeOnly() && bounced > 0) {
        const air = shading.settings();
        const own = air.sunColor * (air.sunIntensity * std.max(std.dot(facing, shading.towardsSun()), 0) * std.max(surfaceSun.$, 0));
        const around = std.max(bounceAt(at, facing, shown.$.giFrom) - colorOf(kind) * own * GI_PLANE, d.vec3f());
        let diffuseShare = std.select(d.f32(1), std.select(d.f32(0.65), d.f32(0.92), isMetal), isMetal || isMirror);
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
              const f0 = std.select(d.vec3f(0.52, 0.55, 0.60), material.color, isMetal);
              const fresnel = f0 + (d.vec3f(1) - f0) * std.pow(1 - ndotv, 5);
              const reflTint = std.select(hit.xyz, std.mix(hit.xyz, hit.xyz * (material.color * 1.2), 0.35), isMetal);
              lit += reflTint * fresnel * (hit.w * bounced * clarity * 0.85);
            }
          }
        }
      }
      // 1-bounce warm daylight GI fallback around cave mouths, stone archways, and canyon alcoves
      const fallbackShare = 1 - bounced;
      if (bounceGi > 0.001 && fallbackShare > 0.001) {
        const air = shading.settings();
        const sunUp = std.max(shading.towardsSun().y, 0);
        const bounceTint = std.mix(d.vec3f(0.65, 0.72, 0.85), d.vec3f(1.06, 0.88, 0.68), std.saturate(sunUp * 2.5));
        const upwardCatch = 0.55 + 0.45 * (0.5 - 0.5 * shaded.y);
        const gi = bounceGi * std.smoothstep(0, 0.025, bounceGi);
        lit += material.color * air.sunColor * bounceTint * (air.sunIntensity * sunUp * gi * 0.085 * upwardCatch * (0.45 + 0.55 * creased) * fallbackShare);
      }
      if (caveDepth > 0.2) {
        lit += material.color * d.vec3f(0.0009, 0.0012, 0.0022) * (caveDepth * (0.4 + 0.6 * creased));
      }
    }
    // Bedrock stays grey in the sky's blue light, and shows its chunks however little light
    // reaches it, at the foot of a shaft as at a crater's floor
    if (kind === Kind.bedrock) lit = std.max(std.mix(lit, d.vec3f(std.dot(lit, d.vec3f(0.2126, 0.7152, 0.0722))), 0.85), material.color * BEDROCK_LIGHT);
    // Wood takes the crown's bounce on its tops as on its sides, or a shaded top keeps only the
    // blue sky, and on its undersides no stronger, so a limb's steps never read as bands
    if (bark) lit += foliage.groundLight(material.color, d.vec3f(1, std.min(shaded.y, 0), 0)) * (1 + std.min(shaded.y, 0) * 0.5) * seen;
    if (!noLeaves()) {
      if (kind === Kind.frond) lit += foliage.groundLight(material.color, shaded) * (1 + std.min(shaded.y, 0) * 0.5);
      if (leafing && grownLeaf(corner.shape)) lit += foliage.groundLight(albedo, leafWay) * foliage.groundSeen(leafSky);
      if (crowned && !leafing) lit += glowOf(corner, at, thin, color);
    }
    if (shown.$.levels === 1) lit = tintOf(region, open, facing);
    return Seen({ color: d.vec4f(lit, d.f32(KEPT + level)) });
  };

  /**
   * How a pixel of the recipes' thin wood is lit, as `pixelOf` lights the volume's: bark, a
   * palm's fronds and a vine's leaves, open at every corner, under no roof and on no ground. A
   * twig keeps its own material where it shrinks under a pixel, rather than the far land's.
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
    if (!leaves && corner.trunk.y > 0.5) uv = std.select(d.vec2f(uv.x - corner.trunk.x + 0.5, uv.y), d.vec2f(uv.y - corner.trunk.x + 0.5, uv.x), corner.trunk.y > 1.5);
    const across = std.dpdx(uv) * (resolved * 0.5);
    const down = std.dpdy(uv) * (resolved * 0.5);
    const paint = paintOf(kind, direction, at, facing, uv, across, down);
    const tint = d.vec3f(paint.xyz) / colorOf(kind);
    const square = std.floor(at.xz / GROVE);
    let crown = tonedTreeColorOf(kind, square);
    if (standing(kind)) crown = standColorOf(crown, stands.at(square), broadleafOf(kind));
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
    // A broadleaf vine's leaves are lit as a crown's
    const leafing = leaves && kind !== Kind.fir && kind !== Kind.frond;
    const creased = std.mix(open, 0.8, smoothing);
    let sky = shelterAt(at + normal * 0.5, d.f32(1));
    const seen = foliage.groundSeen(sky);
    if (barky(kind)) sky = barkSkyOf(sky, seen);
    if (leaves) color *= std.mix(0.7, 1, sky);
    const material = materials.matte(color * (0.78 + 0.22 * creased));
    const relief = (paint.w * 2 - 1) * BUMP * bumping * std.select(d.f32(1), d.f32(0), leaves);
    const shaded = std.normalize(bumped(dx, dy, normal, relief));
    const changing = (std.dot(std.dpdx(shaded), std.dpdx(shaded)) + std.dot(std.dpdy(shaded), std.dpdy(shaded))) * resolved * resolved;
    const rough = std.mix(roughnessOf(kind), 0.9, smoothing);
    material.roughness = std.sqrt(std.min(rough * rough + std.min(changing * 0.5, 0.18), 1));
    material.occlusion = (0.22 + 0.78 * creased * creased) * sky;
    let lit = d.vec3f();
    if (leafing) {
      const albedo = foliage.leafColorOf(crown * tint, leaf.tone) * foliage.BLOCK.share;
      const place = foliage.placeOf(at, leaf.height, sky);
      const way = foliage.crownWayAt(at, corner.trunk, facing, place.x);
      lit = foliage.leafLit(albedo, at, way, foliage.sunOf(at, std.floor(at - facing * 0.5) + 0.5, facing, leaf.top), place.y);
    } else lit = shading.shade(material, shading.pointAt(at, shaded));
    if (barky(kind)) lit += foliage.groundLight(material.color, d.vec3f(1, std.min(shaded.y, 0), 0)) * (1 + std.min(shaded.y, 0) * 0.5) * seen;
    if (kind === Kind.frond) lit += foliage.groundLight(material.color, shaded) * (1 + std.min(shaded.y, 0) * 0.5);
    if (leaves && !leafing) lit += glowOf(corner, at, leaf.thin, color);
    if (shown.$.levels === 1) lit = tintOf(0, open, facing);
    return Seen({ color: d.vec4f(lit, d.f32(KEPT)) });
  };

  /** Point-light voxel DDA occlusion and stained-glass filtering inside the editable volume. */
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
   * Near-volume reflection hook: runs voxel sun sealing/staining only after the shadow map passes
   * non-zero radiance, then applies point-light stained transmittance on subsequent calls.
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

  /** Returns true when a neighbour cell inside the editable volume holds another glass pane of `matchKind`. */
  const sameGlassAt = (cell: d.v3i, off: d.v3i, originI: d.v3i, matchKind: number) => {
    'use gpu';
    const v = cell + off - originI;
    if (v.x < 0 || v.x >= VOLUME || v.y < 0 || v.y >= STOREYS || v.z < 0 || v.z >= VOLUME) return false;
    return voxelAt(v) === matchKind;
  };

  /** Returns true when pixel `fuv` sits on the unshared 1 px outer perimeter border of a connected glass block. */
  const onGlassFrame = (glassCell: d.v3i, axis: number, fuv: d.v2f, originI: d.v3i, kind: number) => {
    'use gpu';
    const uAxis = std.select(std.select(d.vec3i(1, 0, 0), d.vec3i(1, 0, 0), axis === 1), d.vec3i(0, 0, 1), axis === 0);
    const vAxis = std.select(d.vec3i(0, -1, 0), d.vec3i(0, 0, 1), axis === 1);
    const border = d.f32(1.25 / 32);
    const keepL = fuv.x < border && !sameGlassAt(glassCell, uAxis * -1, originI, kind);
    const keepR = fuv.x > 1 - border && !sameGlassAt(glassCell, uAxis, originI, kind);
    const keepT = fuv.y < border && !sameGlassAt(glassCell, vAxis * -1, originI, kind);
    const keepB = fuv.y > 1 - border && !sameGlassAt(glassCell, vAxis, originI, kind);
    return keepL || keepR || keepT || keepB;
  };

  /**
   * Pass 1 of physical optical glass (`dstFactor: 'src'`): multiplies the HDR background behind
   * each glass pane by Beer–Lambert crystal transmission (and masks out the 1 px outer iron frame
   * to `0` so Pass 2 paints crisp opaque iron). Dark objects behind glass stay transparent instead
   * of turning into flat opaque paint.
   */
  const glassTintPixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const direction = directionOf(corner.shape);
    const axis = axisOf(direction);
    const kind = faceKindOf(corner.shade);
    const at = worldOf(corner);
    const facing = d.vec3f(towards(direction));
    const resolved = shown.$.resolved;
    const uv = planeOf(at, axis);
    const across = std.dpdx(uv) * (resolved * 0.5);
    const down = std.dpdy(uv) * (resolved * 0.5);
    const isStained = kind === Kind.stained;
    const glassCell = d.vec3i(std.floor(at - facing * 0.5));
    const originI = d.vec3i(where.$.levels[0].xy.x + MARGIN, where.$.floor, where.$.levels[0].xy.y + MARGIN);
    const fuv = std.fract(uv);
    if (onGlassFrame(glassCell, axis, fuv, originI, kind)) return Seen({ color: d.vec4f(0, 0, 0, 1) });

    const innerUv = std.floor(uv) + std.clamp(fuv, d.vec2f(2.2 / 32), d.vec2f(29.8 / 32));
    const paint = paintOf(kind, direction, at, facing, innerUv, across, down);
    const luma = std.dot(d.vec3f(paint.xyz), d.vec3f(0.2126, 0.7152, 0.0722));
    const pt = shading.pointAt(at, facing);
    const ndotv = std.saturate(std.dot(facing, pt.view));
    const fresnel = 0.04 + 0.96 * std.pow(1 - ndotv, 5);
    const fog = shading.fog.$(pt);

    if (isStained) {
      // Optical Beer–Lambert coloured crystal absorption: crisp, transparent, and deeper at grazing angles
      const tint = stainColorAt(glassCell, shown.$.stain);
      const filter = std.mix(d.vec3f(0.08), d.vec3f(0.98), tint);
      const density = std.mix(0.86, 0.96, fresnel);
      const ripple = 0.93 + 0.11 * std.saturate(luma);
      const trans = std.mix(d.vec3f(1), filter, density) * (ripple * (1 - fresnel * 0.45));
      return Seen({ color: d.vec4f(std.mix(d.vec3f(1), trans, fog.through), 1) });
    }
    const clearTrans = d.vec3f(0.91, 0.95, 0.98) * (1 - fresnel * 0.62);
    return Seen({ color: d.vec4f(std.mix(d.vec3f(1), clearTrans, fog.through), 1) });
  };

  /**
   * Pass 2 of physical optical glass (`srcFactor: 'one', dstFactor: 'one'`): adds crisp Schlick
   * Fresnel sun/torch specular, analytical sky & GI-gated voxel reflections on the glass surface,
   * and paints the shaded opaque outer wrought-iron perimeter frame.
   */
  const glassReflectPixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const direction = directionOf(corner.shape);
    const axis = axisOf(direction);
    const kind = faceKindOf(corner.shade);
    const at = worldOf(corner);
    const facing = d.vec3f(towards(direction));
    const resolved = shown.$.resolved;
    const uv = planeOf(at, axis);
    const across = std.dpdx(uv) * (resolved * 0.5);
    const down = std.dpdy(uv) * (resolved * 0.5);
    const isStained = kind === Kind.stained;
    const glassCell = d.vec3i(std.floor(at - facing * 0.5));
    const originI = d.vec3i(where.$.levels[0].xy.x + MARGIN, where.$.floor, where.$.levels[0].xy.y + MARGIN);
    const fuv = std.fract(uv);
    const onFrame = onGlassFrame(glassCell, axis, fuv, originI, kind);

    const sky = shelterAt(at + facing * 0.5, d.f32(1));
    const pt = shading.pointAt(at, facing);
    const ndotv = std.saturate(std.dot(facing, pt.view));
    const fresnel = 0.04 + 0.96 * std.pow(1 - ndotv, 5);
    const bounced = shown.$.gi * fieldIn(at);
    bounceShare.$ = bounced;
    sunFace.$ = d.vec4f();
    lightTint.$ = d.vec4f(1);
    const fog = shading.fog.$(pt);

    if (onFrame) {
      const iron = materials.metal(d.vec3f(0.06, 0.065, 0.075), 0.42);
      iron.occlusion = sky;
      let lit = shading.shade(iron, pt);
      if (bounced > 0) lit += d.vec3f(0.06, 0.065, 0.075) * bounceAt(at, facing, shown.$.giFrom) * (GI_GAIN * bounced * 0.45);
      return Seen({ color: d.vec4f(lit * fog.through + fog.added, 0) });
    }

    // Pure dielectric Fresnel specular (zero diffuse body paint!) + crisp sky / GI voxel reflection
    const glassMat = materials.glossy(d.vec3f(0), std.select(d.f32(0.035), d.f32(0.05), isStained));
    glassMat.occlusion = sky;
    let refl = shading.shade(glassMat, pt);
    const air = shading.settings();
    const reflDir = std.reflect(std.neg(pt.view), facing);
    const skyBand = std.mix(air.skyBottom, air.skyTop, std.smoothstep(-0.15, 0.65, reflDir.y));
    const sunSpec = std.pow(std.saturate(std.dot(reflDir, shading.towardsSun())), 64) * air.sunIntensity * sky;
    let env = (skyBand * (air.skyIntensity * (0.30 + 0.70 * sky)) + air.sunColor * (sunSpec * 0.48)) * (fresnel * 0.92);
    if (bounced > 0) {
      const hit = traceReflect(at + facing * 0.06, reflDir, shown.$.giFrom);
      if (hit.w > 0) env = std.mix(env, hit.xyz * (fresnel * 1.05), hit.w * 0.92);
    }
    refl += env;

    if (isStained) {
      // Subtle crystal-edge jewel catch so tinted glass still shimmers delicately in shade without looking solid
      const tint = stainColorAt(glassCell, shown.$.stain);
      const backRad = std.select(d.vec3f(), bounceAt(at - facing * 0.95, std.neg(facing), shown.$.giFrom) * (GI_GAIN * bounced), bounced > 0);
      const edgeCatch = tint * (0.014 + 0.08 * fresnel) * (0.12 + sky * 0.32) + stainRadiance(backRad, tint) * (0.12 + 0.16 * fresnel);
      refl += edgeCatch;
    } else {
      const innerUv = std.floor(uv) + std.clamp(fuv, d.vec2f(2.2 / 32), d.vec2f(29.8 / 32));
      const paint = paintOf(kind, direction, at, facing, innerUv, across, down);
      const luma = std.dot(d.vec3f(paint.xyz), d.vec3f(0.2126, 0.7152, 0.0722));
      const glint = std.smoothstep(0.76, 0.92, luma);
      refl += (air.skyTop * air.skyIntensity * (0.3 + 0.7 * sky) + d.vec3f(0.05)) * (glint * 0.35);
    }
    return Seen({ color: d.vec4f(refl * fog.through, 0) });
  };

  return {
    pixelOf,
    twigPixelOf,
    glassTintPixelOf,
    glassReflectPixelOf,
    pointReach,
    stainedReflect,
    /** The leaves' cut-out as the eye sees it, its holes closing as their pixels shrink on the screen. */
    holeIn: (corner: d.Infer<typeof Corner>) => {
      'use gpu';
      const at = worldOf(corner);
      const uv = planeOf(at, axisOf(directionOf(corner.shape)));
      return holeAt(corner, uv, closingAt(at, spreadOf(uv) * shown.$.world));
    },
    /** The leaves' cut-out in the sun's shadow, its holes closing by their distance from the eye. */
    castHoleIn: (corner: d.Infer<typeof Corner>) => {
      'use gpu';
      const at = worldOf(corner);
      const uv = planeOf(at, axisOf(directionOf(corner.shape)));
      return holeAt(corner, uv, closingAt(at, std.distance(at, eye.uniform.$.position) / shown.$.focal));
    },
    propInk: (uv: d.v2f) => {
      'use gpu';
      return std.textureSample(patterns.$, smooth.$, uv, CROWN_LAYER);
    },
    lawnInk: (uv: d.v2f, flower: boolean) => {
      'use gpu';
      const layer = std.select(d.i32(CROWN_LAYER), d.i32(flowerLayer), flower);
      const ink = std.textureSample(patterns.$, plain.$, uv, layer);
      return std.select(ink.z, ink.w, flower);
    },
    destroy() {
      texture.destroy();
    },
  };
}
