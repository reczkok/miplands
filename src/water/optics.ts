import { bindings, cameras, environment, materials, shading } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuBuffer, type TgpuUniform, type UniformFlag } from 'typegpu';
import { PHONE } from '../app/reach.ts';
import { FADE, FADING, HANDOVER, keptOf, type Shown } from '../render/lod.ts';
import type { Weather } from '../render/sheet.ts';
import { GAIN as GI_GAIN } from '../terrain/core/gi.ts';
import { levelReach, octaveOf, type Terrain } from '../terrain/terrain.ts';
import { wetOf } from '../world/land.ts';
import { aerationOf, FILM } from './edges.ts';
import * as fallsOf from './falls.ts';
import { DEEP, frictionOf, FROTH, SHALLOW, type Fluid, type waveOf } from './fluid.ts';
import type { Levels } from './held.ts';
import type { create as planeOf } from './plane.ts';

/** Running water's edges foam from this fast, in cells a second. */
const FRONTS = 0.5;
/**
 * Water whose surface tilts from `STEEP[0]` to `STEEP[1]` off level runs down steep ground: there
 * it loses the height its surface falls along its flow, and whitens in the strands running water
 * whitens in, as much as that loss gives it air, but over at most `STRANDS` of it, so its body
 * shows between them however hard it runs.
 */
const STEEP = [0.02, 0.12] as const;
const STRANDS = 0.55;
/** Steep water runs this rough, its sun's glint spread over the churned surface. */
const CHURNED = 0.35;
/**
 * Running water carries its ripples along in two layers half this many seconds apart, each
 * fading out as it drifts too far and back in where it started.
 */
const CARRIES = 1.2;
/** Water churned this hard, by water falling into it, is white with foam. */
const CHURNING = [0.3, 2.5] as const;
// Wider steps extend the reflection's reach but flicker more as the eye turns. A phone takes
// fewer, wider steps to the same reach, about 348 cells, and halves the last one once more
const STEPS = PHONE ? 8 : 12;
const FIRST = 1;
const GROWTH = PHONE ? 2.105 : 1.55;
const HALVES = PHONE ? 5 : 4;
const REFINED = 2 / (1 << HALVES);
/** By night, the share of the sea's roughness and of the moon's light its glint off the sea keeps. */
const MOON_GLINT = { sharper: 0.45, light: 0.05 } as const;
/**
 * The mirror traces the land only this near, fading over the span: further off a step of the
 * depth buffer spans cells, so whether a ray finds a shore would change with every small move.
 */
const TRACED = PHONE ? ([400, 800] as const) : ([600, 1200] as const);
/**
 * From how far to how far from the eye the land the sea mirrors sees the ripples softened, as the
 * clouds do: nearer, a ripple spans many pixels and bends what it mirrors; further, neighbouring
 * pixels hold different ripples, and as a hit on the land is all or nothing, full ripples scatter
 * far shores into blocks.
 */
const CALMED = [12, 32] as const;
/** The height of the view, `2 tan(fov / 2)` at the camera's field of view. */
const PIXEL = 1.16;

/**
 * The land as it was drawn, its depth and its colour, which say where the sea covers it and what
 * it mirrors, and the water of the window over it.
 */
export const scenery = bindings.layout({
  depth: { texture: d.textureDepth2d() },
  land: { texture: d.texture2d(d.f32) },
  waterline: { texture: d.texture2d(d.u32) },
  nearest: { texture: d.textureDepth2d() },
});
export type Land = Parameters<typeof scenery.bind>[0];
/** The water over a pixel's land, as the land shows through it, and how much of the pixel its moving surface covers. */
export const Over = d.struct({ color: d.vec3f, covered: d.f32 });
/**
 * How much of the pixel's water is foam, which the moon lights whole while it glints dimly off
 * smooth water. The kit's `reflect` hook takes only a material and a point, so this is how the
 * sea's pixel hands it to `glint`.
 */
const frothed = tgpu.privateVar(d.f32);

/**
 * The slope of the ripples at a point of the surface: two layers of noise drifting across, the
 * finer only where it is near enough to show.
 */
const slopeAt = (xz: d.v2f, time: number, near: number) => {
  'use gpu';
  const wide = xz * 0.55 + d.vec2f(time * 0.33, time * 0.21);
  let slope = d.vec2f(perlin2d.sample(wide), perlin2d.sample(wide + 31.7));
  if (near > 0) {
    const fine = xz * 1.7 + d.vec2f(time * -0.52, time * 0.38);
    slope += d.vec2f(perlin2d.sample(fine), perlin2d.sample(fine + 12.4)) * (0.6 * near);
  }
  return slope;
};

/**
 * Ripples running water carries along: noise slid downstream by its drift in two layers half a
 * period apart, as slopes over x and z and a foam pattern.
 */
const carriedAt = (xz: d.v2f, drift: d.v2f, time: number) => {
  'use gpu';
  let slope = d.vec2f();
  for (let layer = 0; layer < 2; layer++) {
    const phase = std.fract(time / CARRIES + d.f32(layer) * 0.5);
    const weight = 1 - std.abs(phase * 2 - 1);
    const at = (xz - drift * (phase * CARRIES)) * 0.5 + d.f32(layer) * 17.3;
    const ripple = d.vec2f(perlin2d.sample(at), perlin2d.sample(at + 31.7));
    slope += ripple * weight;
  }
  return slope;
};

/** The water seen from over it: its ripples, foam and colour over the bed, and the light it mirrors and glints. */
export function create(
  land: Land,
  terrain: Terrain,
  time: TgpuUniform<d.F32>,
  clouds: {
    readonly mirrored: (from: d.v3f, direction: d.v3f) => d.v4f;
    readonly weather: TgpuBuffer<typeof Weather> & UniformFlag;
  },
  fluid: Fluid,
  shown: TgpuUniform<typeof Shown>,
  faces: { readonly levelsAt: (pixel: d.v2f, land: number, nearer: number) => d.v2i },
  maps: Levels,
  plane: ReturnType<typeof planeOf>,
) {
  const { waterWordAt, servedAt } = maps;
  const skies = clouds.weather.as('uniform');

  /**
   * The land a reflected ray meets on the screen, and how surely: it steps over the land's depth
   * and halves its last step `HALVES` times where it passes behind something drawn. A point along the
   * ray lies on the screen, and ahead of the eye, as its start does plus its distance's share of
   * the direction's.
   */
  const traced = (from: d.v3f, direction: d.v3f) => {
    'use gpu';
    const view = cameras.current.$;
    const forward = cameras.forwardOf(view);
    const size = shown.$.drawn;
    const clipFrom = view.viewProjection * d.vec4f(from, 1);
    const clipAlong = view.viewProjection * d.vec4f(direction, 0);
    const aheadFrom = std.dot(from - view.position, forward);
    const aheadAlong = std.dot(direction, forward);
    // A real crossing's overshoot grows with how far this step moved forward, not twice an
    // arbitrarily wide step, so large phone steps cannot accept foreground objects in front of the
    // water
    const stepAhead = std.max(aheadAlong, 0.5);
    let near = d.f32(0);
    let far = d.f32(FIRST);
    let step = d.f32(FIRST);
    for (let n = 0; n < STEPS; n++) {
      const clip = clipFrom + clipAlong * far;
      const screen = clip.xy / clip.w;
      if (clip.w <= 0 || std.max(std.abs(screen.x), std.abs(screen.y)) > 1) return d.vec4f();
      const pixel = d.vec2i((d.vec2f(screen.x, -screen.y) * 0.5 + 0.5) * size);
      const held = std.textureLoad(scenery.$.depth, pixel, 0);
      const behind = aheadFrom + aheadAlong * far - cameras.distanceOf(view, held);
      if (held !== cameras.farDepth() && behind > 0 && behind < step * stepAhead + std.min(step, 4) + 0.5) {
        let hitNear = d.f32(near);
        let hitFar = d.f32(far);
        let hitBehind = d.f32(behind);
        for (let half = 0; half < HALVES; half++) {
          const middle = (hitNear + hitFar) * 0.5;
          const at = clipFrom + clipAlong * middle;
          const there = d.vec2i((d.vec2f(at.x, -at.y) / at.w * 0.5 + 0.5) * size);
          const sample = std.textureLoad(scenery.$.depth, there, 0);
          const past = aheadFrom + aheadAlong * middle - cameras.distanceOf(view, sample);
          if (sample !== cameras.farDepth() && past > 0) {
            hitFar = middle;
            hitBehind = past;
          } else {
            hitNear = middle;
          }
        }
        // Reject foreground occluders that stay far in front of the ray even after halving
        if (hitBehind < step * REFINED + std.min(hitFar * 0.35, 5) + 0.5) {
          const hit = clipFrom + clipAlong * hitFar;
          const found = d.vec2f(hit.x, -hit.y) / hit.w;
          // Hits fade near the screen's edge, where the ray would soon leave what was drawn
          const edge = std.saturate((1 - std.max(std.abs(found.x), std.abs(found.y))) * 6);
          return d.vec4f(std.textureLoad(scenery.$.land, d.vec2i((found * 0.5 + 0.5) * size), 0).xyz, edge);
        }
      }
      near = far;
      step *= GROWTH;
      far += step;
    }
    return d.vec4f();
  };

  /**
   * The light the sea mirrors, in place of the sky's alone: the land the screen holds along the
   * reflected ray, else the clouds and the sky. Ripples bend the ray; the clouds see them softened,
   * since the deck's edges would glint pixel by pixel, and the land past `CALMED`. Under rock the
   * water sees as little of the sky, and takes as little of its light, as the land there does.
   */
  const mirror = (material: shading.Material, point: shading.Point) => {
    'use gpu';
    const direction = shading.reflectionOf(point, material.roughness);
    const soft = std.reflect(std.neg(point.view), std.normalize(std.mix(d.vec3f(0, 1, 0), point.normal, 0.3)));
    const mirrored = clouds.mirrored(point.position, soft);
    const sky = terrain.shelterAt(point.position + d.vec3f(0, 0.5, 0), d.f32(1));
    let reflection = std.mix(environment.reflection(direction, material.roughness), mirrored.xyz, mirrored.w) * sky;
    let ambientSky = environment.irradiance(point.normal) * sky;
    if (shown.$.gi > 0) {
      const bounced = shown.$.gi * terrain.fieldIn(point.position);
      if (bounced > 0) {
        const gi = terrain.bounceAt(point.position, d.vec3f(0, 1, 0), shown.$.giFrom) * (GI_GAIN * bounced);
        ambientSky += gi * 0.85;
        // Inside dark caves/halls where outdoor sky is hidden, let the water mirror bounced cavern light
        reflection += gi * (0.55 * (1 - sky));
      }
    }
    // Looking down into the water the mirror is too faint to be worth the trace
    const glancing = std.pow(1 - std.saturate(std.dot(point.normal, point.view)), 5);
    const away = std.distance(point.position, cameras.current.$.position);
    const near = 1 - std.smoothstep(TRACED[0], TRACED[1], away);
    if (glancing > 0.03 && near > 0) {
      const land = traced(point.position + d.vec3f(0, 0.02, 0), std.normalize(std.mix(direction, soft, std.smoothstep(CALMED[0], CALMED[1], away))));
      reflection = std.mix(reflection, land.xyz, land.w * near);
    }
    return shading.surrounded(material, point, ambientSky, reflection);
  };

  /** GI-gated voxel occlusion for point lights on water. */
  const pointReach: shading.AttenuationHook = (point, toLight, distance, range, _slot) => {
    'use gpu';
    if (std.dot(point.normal, toLight) <= 0) return d.f32(0);
    const fall = shading.falloff(distance, range);
    if (fall <= 0) return d.f32(0);
    if (shown.$.gi <= 0 || distance <= 0.35 || range > 40) return fall;
    return fall * terrain.clearTo(point.position + d.vec3f(0, 0.08, 0), toLight, std.max(distance - 0.04, 0), d.f32(0));
  };

  /**
   * The light off the sea from one direction: by night the moon's, off smooth water at
   * `MOON_GLINT.sharper` of the sea's roughness and `MOON_GLINT.light` of its light, a narrow dim
   * path rather than a blot, but whole on foam, which the moon lights as it lights the land;
   * the lamps' as they fall.
   */
  const glint = (material: shading.Material, point: shading.Point, direction: d.v3f, radiance: d.v3f) => {
    'use gpu';
    const moon = std.select(d.f32(0), skies.$.night, std.dot(direction, shading.towardsSun()) > 0.99999);
    const sharpened = shading.Material(material);
    const smooth = moon * (1 - frothed.$);
    sharpened.roughness = material.roughness * std.mix(1, MOON_GLINT.sharper, smooth);
    return shading.pbr(sharpened, point, direction, radiance * std.mix(1, MOON_GLINT.light, smooth));
  };

  /**
   * The sea in the levels' tints, keeping its brightness: blue where the sea reads an even level
   * and orange where it reads an odd one, with a blue line where it steps; red over the land's
   * fade bands and the volume's hand-over; green over the span where the mirror's trace fades;
   * yellow where the plane hands over to the levels' exact heights; magenta over the window.
   */
  const tinted = (color: d.v3f, at: d.v3f, exact: number, patch: number) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const off = std.abs(at - eye);
    const reach = levelReach(off);
    const octave = octaveOf(at);
    let tint = std.select(d.vec3f(0.25, 0.45, 1), d.vec3f(1, 0.6, 0.2), d.i32(std.floor(octave)) % 2 === 1);
    const fading = reach / std.exp2(std.max(std.floor(std.log2(reach / FADE)), 0));
    const handing = std.max(std.max(off.x, off.z), off.y);
    if ((fading >= FADE && fading <= FADE + FADING) || (handing >= HANDOVER[0] && handing <= HANDOVER[1])) tint = d.vec3f(1, 0.1, 0.06);
    const far = std.distance(at, eye);
    if (far > TRACED[0] && far < TRACED[1]) tint = std.mix(tint, d.vec3f(0.2, 1, 0.2), 0.5);
    if (exact > 0 && exact < 1) tint = std.mix(tint, d.vec3f(1, 0.9, 0.1), 0.5);
    if (fluid.inside(d.vec2i(std.floor(at.xz)))) tint = d.vec3f(1, 0.1, 1);
    // An octave of the reader spans `reach` ln 2 cells here
    if (std.abs(octave - std.round(octave)) * reach * 0.69 < patch * 1.5) tint = d.vec3f(0.1, 0.2, 1);
    return tint * (std.dot(color, d.vec3f(0.3, 0.6, 0.1)) * 2 + 0.005);
  };

  /**
   * The water a pixel's ray meets over its land, if any, from an eye over the water: the land at
   * `frag` holds `landed`, `reach` along the ray at depth `depth`, and the waterline `wave`.
   */
  const above = (ray: ReturnType<typeof cameras.rayOf>, frag: d.v2f, depth: number, landed: d.v4f, reach: number, wave: ReturnType<typeof waveOf>) => {
    'use gpu';
    const land = landed.xyz;
    // A ray that does not fall meets no far lake, so whether it meets water needs not the levels the land was drawn from
    if (plane.missesAt(ray, depth, reach, wave)) return Over({ color: land, covered: 0 });
    const down = -ray.direction.y;
    let drew = d.vec2i(-1);
    if (depth > 0) {
      const kept = keptOf(landed.w);
      drew = d.vec2i(kept, kept);
      if (kept < 0) drew = faces.levelsAt(frag, depth, std.textureLoad(scenery.$.nearest, d.vec2i(frag), 0));
    }
    const met = plane.meetAt(ray, depth, reach, drew, wave);
    if (!met.found) return Over({ color: land, covered: 0 });

    const distance = met.distance;
    const at = ray.origin + ray.direction * distance;
    // The bed under the water, how far the nearest shore lies, the surface's own tilt and how fast it runs
    let bed = wave.deep;
    // A far lake's own bed and shore stand in for the shore's, whose land the plane alone reads
    let under = d.vec2f();
    if (!met.lake || (met.plane && met.reaching)) {
      const served = std.select(std.select(servedAt(at), std.select(met.shows.y, met.shows.x, wetOf(waterWordAt(met.shows.x, at.xz))), depth > 0), met.crossed, met.plane);
      under = plane.shoreAt(at, met.exact, served, std.select(d.f32(-1e9), met.flat, met.plane && met.reaching), met.plane);
    }
    // Beside the sea, land whose blended heights stand over the surface stands in front of it
    if (met.plane && met.reaching && under.x >= met.flat) return Over({ color: land, covered: 0 });
    let ashore = under.y;
    let tilt = d.vec3f(wave.normal);
    let drift = d.vec2f(wave.drift);
    let churn = wave.churn;
    if (met.lake) {
      bed = (reach - distance) * down;
      ashore = bed * 3;
      tilt = d.vec3f(0, 1, 0);
      drift = d.vec2f();
      churn = 0;
    }
    if (met.plane && !met.lake) {
      bed = std.select(met.flat - under.x, std.max(reach - distance, 0) * down, under.x < 0);
      tilt = d.vec3f(0, 1, 0);
      drift = d.vec2f();
      churn = 0;
    }
    const swift = std.length(drift);
    const through = bed / std.max(down, 0.05);
    const covered = std.mix(std.smoothstep(-met.blur, met.blur, reach - distance), 1, met.exact);
    const sunk = std.mix(std.min(std.max(reach - distance, 0), through), through, met.exact);
    // Ripples flatten with distance before they turn finer than a pixel
    const calm = 1 / (1 + distance * 0.03);
    const fine = std.saturate((70 - distance) / 25);
    // Still water ripples where the wind drifts them, running water where it runs; water running
    // at full speed carries its ripples alone
    const running = std.smoothstep(0.2, 1, swift);
    let ripples = d.vec2f();
    let broken = d.f32(0);
    if (running < 1) {
      ripples = slopeAt(at.xz, time.$, fine * (1 - running));
      // Only foam breaks: the rim, laps and fronts within 1.8 cells of the shore, and churned water
      if (ashore < 1.8 || churn > CHURNING[0]) broken = perlin2d.sample(at.xz * 0.9 + time.$ * 0.2) * 0.5 + 0.5;
    }
    if (running > 0) {
      const carried = carriedAt(at.xz, drift, time.$);
      ripples = std.mix(ripples, carried, running);
      broken = std.mix(broken, std.saturate(carried.x * 0.8 + 0.5), running);
    }
    // Water whitens with air by the power it spends, the flux it carries times the height it loses
    // over a cell: to friction against its bed, or down steep ground as far as its surface falls
    // along its flow. The surface's tilt spans two cells, so the white is smooth across steps
    const steep = std.smoothstep(STEEP[0], STEEP[1], 1 - tilt.y);
    const friction = frictionOf(wave.deep, swift);
    const fall = std.max(std.dot(tilt.xz, drift), 0) / (std.max(swift, 1e-3) * std.max(tilt.y, 0.1));
    const air = aerationOf(swift * std.max(wave.deep, FILM), std.mix(friction, std.max(friction, fall), steep));
    // Water running fast foams in thin streaks of the falls', laid along its flow, the bed seen
    // between them, where still water foams in a broken rim and along its edges. Its air whitens
    // that share of it in strands, full white and round as a fall's, that close as it fills, and
    // steep water no more than `STRANDS` of it
    const sheeting = std.smoothstep(FRONTS, FRONTS * 4, swift);
    let strands = d.f32(1);
    let white = air;
    let ridges = d.vec2f();
    if (sheeting > 0) {
      const runs = fallsOf.runAt(at.xz, drift, air * std.mix(1, STRANDS, steep), time.$);
      strands = std.mix(1, 0.85 * runs.x, sheeting);
      white = std.mix(air, runs.y, sheeting);
      ridges = (d.vec2f(-drift.y, drift.x) / std.max(swift, 1e-3)) * (runs.z * air * sheeting);
    }
    const slope = ripples * (0.16 * calm) + ridges;
    const normal = std.normalize(tilt + d.vec3f(-slope.x, 0, -slope.y));
    // Foam: a broken rim where the water meets the land, laps that run up the shallows, white
    // water where it spends its power and along its moving edges, and the churn where a fall lands
    const lap = std.fract(time.$ * 0.22 - ashore * 0.9 + broken * 0.35);
    const rim = (1 - std.smoothstep(0.04, 0.3 + broken * 0.3, ashore)) * strands;
    const laps = std.smoothstep(0.82, 0.95, lap) * (1 - std.smoothstep(0.3, 1.8, ashore)) * broken;
    const fronts = (1 - std.smoothstep(0.2, 1, ashore)) * sheeting * std.mix(broken, strands, sheeting);
    const churned = std.smoothstep(CHURNING[0], CHURNING[1], churn) * (0.45 + 0.55 * broken);
    const shore = std.saturate(rim + laps + white + fronts + churned) * calm;

    const body = std.mix(std.mix(SHALLOW, DEEP, std.saturate(bed / 5)), FROTH, shore);
    // Ripples smaller than a pixel would glint on one frame and not the next: they roughen instead,
    // by how much their slope turns across the patch of sea a shown pixel covers
    const patch = (distance * PIXEL * shown.$.resolved) / (shown.$.drawn.y * std.max(down, 0.03));
    const spread = 0.16 * calm * patch * (0.55 + 1.7 * 0.6 * fine) * 2;
    const smooth = std.mix(0.3, 0.09, calm);
    const rough = std.min(std.sqrt(smooth * smooth + spread * spread), 0.4);
    const material = materials.glossy(body, std.mix(std.mix(rough, CHURNED, steep), d.f32(0.8), shore));
    // Foam and water thick with air are too pale to see through far
    const opacity = std.max(1 - std.exp(-sunk * 0.45), shore * 0.9);
    frothed.$ = shore;
    const color = shading.shadeClear(material, shading.pointAt(at, normal), opacity);
    const water = std.max(color.xyz + land * (1 - color.w), d.vec3f());
    const shaded = std.mix(land, water, covered);
    if (shown.$.levels === 1) return Over({ color: tinted(shaded, at, met.exact, patch), covered });
    return Over({ color: shaded, covered });
  };

  return {
    /** The land's targets the sea reads, for the pass that draws it to share and to replace on a resize. */
    part: scenery.bind(land, { unshared: 'The sea reads the land\'s targets: give its `part` to the pass as `shared`.' }),
    above,
    /** The sea's `shading.ambient`, `shading.reflect`, and GI-gated `shading.attenuation` hooks. */
    mirror,
    glint,
    pointReach,
  };
}
