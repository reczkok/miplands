import { materials, shading, tone } from '@typegpu/kit';
import { d, std, type TgpuUniform } from 'typegpu';
import { Kind } from '../../world/cells.ts';
import { colorOf } from '../../world/land.ts';
import { stainColorAt, stainRadiance } from '../../world/stain.ts';
import { MARGIN } from '../../terrain/core/layout.ts';
import { GAIN as GI_GAIN } from '../../terrain/core/gi.ts';
import type { Terrain } from '../../terrain/terrain.ts';
import type { Shown } from '../lod.ts';
import { bounceShare, lightTint, sunFace } from '../surface.ts';
import { Corner, inVolume, Seen, worldOf } from './layout.ts';
import { axisOf, directionOf, faceKindOf, planeOf, towards } from './pack.ts';

/** Glass panes' iron frame */
const IRON = d.vec3f(0.06, 0.065, 0.075);

/** A block pattern's sample, as the material's `paintOf` picks it */
type Paint = (kind: number, direction: number, at: d.v3f, facing: d.v3f, uv: d.v2f, across: d.v2f, down: d.v2f) => d.v4f;

/**
 * Two-pass optical glass for `Kind.glass` and `Kind.stained`, and the voxel reflection trace that
 * its panes and the volume's metal share
 */
export function createGlass(terrain: Terrain, shown: TgpuUniform<typeof Shown>, paintOf: Paint) {
  const { bounceAt, fieldIn, shelterAt, voxelAt, where } = terrain;

  /** The volume's lowest cell in world cells */
  const volumeOrigin = () => {
    'use gpu';
    const level = where.$.levels[0];
    return d.vec3i(level.x + MARGIN, where.$.floor, level.y + MARGIN);
  };

  /**
   * 18-step Amanatides-Woo reflection trace inside the volume, GI mode only. Catches lamps, magma,
   * stained glass and GI-lit blocks even behind the camera. Returns `(radiance, hit weight)`
   */
  const traceReflect = (start: d.v3f, dir: d.v3f, from: number) => {
    'use gpu';
    const origin = volumeOrigin();
    let cell = d.vec3i(std.floor(start));
    const ahead = std.ge(dir, d.vec3f());
    const stepDir = std.select(d.vec3i(-1), d.vec3i(1), ahead);
    const inv = std.select(d.vec3f(1e9), 1 / std.abs(dir), std.gt(std.abs(dir), d.vec3f(1e-5)));
    const nextEdge = d.vec3f(cell + std.select(d.vec3i(), d.vec3i(1), ahead));
    let tMax = std.abs(nextEdge - start) * inv;
    let hitNorm = d.vec3f(0, 1, 0);
    for (let step = d.i32(0); step < 18; step++) {
      let t = d.f32(0);
      if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
        t = tMax.x;
        tMax.x += inv.x;
        cell.x += stepDir.x;
        hitNorm = d.vec3f(-stepDir.x, 0, 0);
      } else if (tMax.y <= tMax.z) {
        t = tMax.y;
        tMax.y += inv.y;
        cell.y += stepDir.y;
        hitNorm = d.vec3f(0, -stepDir.y, 0);
      } else {
        t = tMax.z;
        tMax.z += inv.z;
        cell.z += stepDir.z;
        hitNorm = d.vec3f(0, 0, -stepDir.z);
      }
      const v = cell - origin;
      if (!inVolume(v)) break;
      const hit = voxelAt(v);
      if (hit === Kind.air || hit === Kind.glass) continue;

      if (hit === Kind.lamp) {
        // Analytic torch inside the cell: ellipsoid flame, then brazier and shaft cylinders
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
        const offset = start.xz - (cellOrigin.xz + 0.5);
        const a2 = std.dot(dir.xz, dir.xz);
        const tAxis = std.select(t, std.max(-std.dot(offset, dir.xz) / std.max(a2, 1e-5), t), a2 > 1e-5);
        const pAxis = start + dir * tAxis - cellOrigin;
        const rAxis = std.length(pAxis.xz - 0.5);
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

  const sameGlassAt = (cell: d.v3i, off: d.v3i, originI: d.v3i, matchKind: number) => {
    'use gpu';
    const v = cell + off - originI;
    if (!inVolume(v)) return false;
    return voxelAt(v) === matchKind;
  };

  /** The 1 px iron frame only shows on edges not shared with a matching pane */
  const onGlassFrame = (glassCell: d.v3i, axis: number, fuv: d.v2f, originI: d.v3i, kind: number) => {
    'use gpu';
    const uAxis = std.select(d.vec3i(1, 0, 0), d.vec3i(0, 0, 1), axis === 0);
    const vAxis = std.select(d.vec3i(0, -1, 0), d.vec3i(0, 0, 1), axis === 1);
    const border = d.f32(1.25 / 32);
    const keepL = fuv.x < border && !sameGlassAt(glassCell, uAxis * -1, originI, kind);
    const keepR = fuv.x > 1 - border && !sameGlassAt(glassCell, uAxis, originI, kind);
    const keepT = fuv.y < border && !sameGlassAt(glassCell, vAxis * -1, originI, kind);
    const keepB = fuv.y > 1 - border && !sameGlassAt(glassCell, vAxis, originI, kind);
    return keepL || keepR || keepT || keepB;
  };

  /**
   * Pass 1 (`dstFactor: 'src'`) multiplies the HDR background by Beer-Lambert transmission so dark
   * objects behind glass stay visible. The frame writes 0 so pass 2 paints opaque iron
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
    const originI = volumeOrigin();
    const fuv = std.fract(uv);
    if (onGlassFrame(glassCell, axis, fuv, originI, kind)) return Seen({ color: d.vec4f(0, 0, 0, 1) });

    const pt = shading.pointAt(at, facing);
    const ndotv = std.saturate(std.dot(facing, pt.view));
    const fresnel = 0.04 + 0.96 * std.pow(1 - ndotv, 5);
    const fog = shading.fog.$(pt);

    if (isStained) {
      const innerUv = std.floor(uv) + std.clamp(fuv, d.vec2f(2.2 / 32), d.vec2f(29.8 / 32));
      const paint = paintOf(kind, direction, at, facing, innerUv, across, down);
      const luma = tone.luminance(paint.xyz);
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
   * Pass 2 (additive) adds Fresnel specular, analytic sky and GI-gated voxel reflections, and paints
   * the iron frame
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
    const originI = volumeOrigin();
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
      const iron = materials.metal(IRON, 0.42);
      iron.occlusion = sky;
      let lit = shading.shade(iron, pt);
      if (bounced > 0) lit += IRON * bounceAt(at, facing, shown.$.giFrom) * (GI_GAIN * bounced * 0.45);
      return Seen({ color: d.vec4f(lit * fog.through + fog.added, 0) });
    }

    // Direct light only: ambient is wasted here and fog must not apply twice in an additive pass
    const glassMat = materials.glossy(d.vec3f(), std.select(0.035, 0.05, isStained));
    glassMat.occlusion = sky;
    let refl = shading.direct(glassMat, pt);
    const air = shading.settings();
    const reflDir = std.reflect(std.neg(pt.view), facing);
    const skyBand = std.mix(air.skyBottom, air.skyTop, std.smoothstep(-0.15, 0.65, reflDir.y));
    const sunSpec = std.pow(std.saturate(std.dot(reflDir, shading.towardsSun())), 64) * air.sunIntensity * sky;
    let env = (skyBand * (air.skyIntensity * (0.3 + 0.7 * sky)) + air.sunColor * (sunSpec * 0.48)) * (fresnel * 0.92);
    if (bounced > 0) {
      const hit = traceReflect(at + facing * 0.06, reflDir, shown.$.giFrom);
      if (hit.w > 0) env = std.mix(env, hit.xyz * (fresnel * 1.05), hit.w * 0.92);
    }
    refl += env;

    if (isStained) {
      const tint = stainColorAt(glassCell, shown.$.stain);
      let backRad = d.vec3f();
      if (bounced > 0) backRad = bounceAt(at - facing * 0.95, std.neg(facing), shown.$.giFrom) * (GI_GAIN * bounced);
      const edgeCatch = tint * (0.014 + 0.08 * fresnel) * (0.12 + sky * 0.32) + stainRadiance(backRad, tint) * (0.12 + 0.16 * fresnel);
      refl += edgeCatch;
    } else {
      const innerUv = std.floor(uv) + std.clamp(fuv, d.vec2f(2.2 / 32), d.vec2f(29.8 / 32));
      const paint = paintOf(kind, direction, at, facing, innerUv, across, down);
      const luma = tone.luminance(paint.xyz);
      const glint = std.smoothstep(0.76, 0.92, luma);
      refl += (air.skyTop * air.skyIntensity * (0.3 + 0.7 * sky) + d.vec3f(0.05)) * (glint * 0.35);
    }
    return Seen({ color: d.vec4f(refl * fog.through, 0) });
  };

  return { traceReflect, glassTintPixelOf, glassReflectPixelOf };
}
