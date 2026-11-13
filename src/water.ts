import { bindings, cameras, environment, materials, passes, shading } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuUniform } from 'typegpu';
import { heightOf } from './land.ts';
import { LEVELS, octaveOf, SPAN, type Terrain } from './terrain.ts';
import { NEAR, SEA, VOLUME } from './cells.ts';
import { LEVEL, WET, waveOf, type Fluid } from './fluid.ts';
const DEEP = d.vec3f(0.003, 0.03, 0.055);
const SHALLOW = d.vec3f(0.02, 0.17, 0.16);
const FOAM = d.vec3f(0.75, 0.8, 0.78);
/**
 * Light shafts: the steps each pixel takes towards the sun, the share each step keeps of the
 * last's weight, how narrow a cone about the sun they fill, the sun's heights over which they fade
 * out, and how bright they are.
 */
const SHAFTS = { steps: 16, decay: 0.95, narrow: 4, low: [0.15, 0.5], strength: 0.2 } as const;
/** Water running this fast, in cells a second, starts to whiten, and its edges foam from this fast. */
const RUNS = 3;
const FRONTS = 0.5;
/**
 * Running water carries its ripples along in two layers half this many seconds apart, each
 * fading out as it drifts too far and back in where it started.
 */
const CARRIES = 1.2;
/** A surface this steep falls, white in streaks this many cells across that run down this fast. */
const FALLS = { from: 0.8, to: 0.5, across: 0.45, runs: 1.6 };
/** Water churned this hard, by water falling into it, is white with foam. */
const CHURNING = [0.3, 2.5] as const;

/**
 * The land as it was drawn, its depth and its colour, which say where the sea covers it and what
 * it mirrors, and the water of the window over it.
 */
const scenery = bindings.layout({
  depth: { texture: d.textureDepth2d() },
  land: { texture: d.texture2d(d.f32) },
  waterline: { texture: d.texture2d(d.u32) },
});
type Land = Parameters<typeof scenery.bind>[0];
const Seen = d.struct({ color: d.vec4f });
/** The pixels of the picture drawn, which may fill only part of its targets. */
const drawn = tgpu.privateVar(d.vec2f);
/**
 * The brightest a channel of the picture TAA and bloom read may be: a value past what a half
 * float holds would spread through them as a blot.
 */
const BRIGHTEST = 4096;

/** Whether a float is a number, read from its bits, which fast maths cannot fold away. */
const finite = (value: number) => {
  'use gpu';
  return (std.bitcastF32toU32(value) & 0x7f800000) !== 0x7f800000;
};

/**
 * The colour the picture holds for a pixel: one that is not finite, which no surface should
 * make, turns black, and a brighter one stops at `BRIGHTEST`.
 */
const seen = (color: d.v3f) => {
  'use gpu';
  const kept = finite(color.x) && finite(color.y) && finite(color.z);
  return Seen({ color: d.vec4f(std.select(d.vec3f(), std.clamp(color, d.vec3f(), d.vec3f(BRIGHTEST)), kept), 1) });
};
const Surface = d.struct({ position: d.vec4f });
/** How far the surface's plane reaches from the eye, past the farthest level. */
const REACH = 36000;
/** The plane's four quads around the window, as which side of the window each corner takes on x and z: 0 the far side, 1 the window's near edge, 2 its far edge, 3 the far side beyond. */
const AROUND = tgpu.const(d.arrayOf(d.vec4u, 4), [d.vec4u(0, 3, 0, 1), d.vec4u(0, 3, 2, 3), d.vec4u(0, 1, 1, 2), d.vec4u(2, 3, 1, 2)]);
/** Steps a reflected ray takes over the land's depth, the first one long, each the next longer. */
const STEPS = 20;
const FIRST = 1;
const GROWTH = 1.25;
/**
 * The mirror traces the land only this near, fading over the span: further off a step of the
 * depth buffer spans cells, so whether a ray finds a shore would change with every small move.
 */
const TRACED = [600, 1200] as const;
/** The height of the view, `2 tan(fov / 2)` at the camera's field of view. */
const PIXEL = 1.16;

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
  let foam = d.f32(0);
  for (let layer = 0; layer < 2; layer++) {
    const phase = std.fract(time / CARRIES + d.f32(layer) * 0.5);
    const weight = 1 - std.abs(phase * 2 - 1);
    const at = (xz - drift * (phase * CARRIES)) * 0.5 + d.f32(layer) * 17.3;
    const ripple = d.vec2f(perlin2d.sample(at), perlin2d.sample(at + 31.7));
    slope += ripple * weight;
    foam += ripple.x * weight;
  }
  return d.vec3f(slope, foam);
};

/**
 * Creates the water: over the window, the surface the fluid's columns hold, drawn into the
 * waterline; beyond it, one plane at sea level. Either is laid over the finished land wherever the
 * land's depth lies under it. Seen from under the surface, the water tints and dims everything.
 */
export function create(
  land: Land,
  terrain: Terrain,
  time: TgpuUniform<d.F32>,
  /** The clouds along a ray from the eye, as light and cover, for the sea to mirror. */
  cloudsAlong: (direction: d.v3f) => d.v4f,
  fluid: Fluid,
) {
  const map = terrain.maps.as('readonly');
  const { where } = terrain;

  /**
   * The land under a point of the surface, from the level that serves it: the height of its
   * column, blended by `smooth` towards the heights around it so a far shore follows the land's
   * contour rather than its cells, how far the point lies from the nearest column that stands out
   * of the water, and the level's spacing. The sea's depth, tint and foam come from these exact
   * heights, not from the depth buffer, whose precision far off is coarser than a shore's lip.
   */
  const shoreAt = (xz: d.v2f, smooth: number) => {
    'use gpu';
    const level = std.clamp(d.i32(std.floor(octaveOf(xz))), 0, LEVELS - 1);
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const local = (xz - d.vec2f(where.$.levels[level].xy)) / spacing;
    const cell = d.vec2i(std.floor(local));
    const base = level * SPAN * SPAN;
    const height = heightOf(map.$[d.u32(base + cell.y * SPAN + cell.x)]);
    const inside = local - d.vec2f(cell);
    let nearest = d.f32(2);
    for (let n = 0; n < 9; n++) {
      const offset = d.vec2i(n % 3 - 1, std.intdiv(n, 3) - 1);
      const there = cell + offset;
      if (heightOf(map.$[d.u32(base + there.y * SPAN + there.x)]) >= SEA) {
        const apart = std.max(std.abs(inside - d.vec2f(offset) - 0.5) - 0.5, d.vec2f());
        nearest = std.min(nearest, std.length(apart));
      }
    }
    const corner = d.vec2i(std.floor(local - 0.5));
    const t = local - 0.5 - d.vec2f(corner);
    const row = base + corner.y * SPAN + corner.x;
    const near = std.mix(d.f32(heightOf(map.$[d.u32(row)])), d.f32(heightOf(map.$[d.u32(row + 1)])), t.x);
    const far = std.mix(d.f32(heightOf(map.$[d.u32(row + SPAN)])), d.f32(heightOf(map.$[d.u32(row + SPAN + 1)])), t.x);
    const blended = std.mix(near, far, t.y);
    return d.vec3f(std.mix(d.f32(height), blended, smooth), nearest * spacing, spacing);
  };

  const part = scenery.bind(
    land,
    { unshared: 'The sea reads the land\'s targets: give its `part` to the pass as `shared`.' },
  );

  /**
   * The land a reflected ray meets on the screen, and how surely: it steps over the land's depth
   * and halves its last step four times where it passes behind something drawn.
   */
  const traced = (from: d.v3f, direction: d.v3f) => {
    'use gpu';
    const view = cameras.current.$;
    const forward = cameras.forwardOf(view);
    const size = drawn.$;
    let near = d.f32(0);
    let far = d.f32(FIRST);
    let step = d.f32(FIRST);
    for (let n = 0; n < STEPS; n++) {
      const clip = view.viewProjection * d.vec4f(from + direction * far, 1);
      const screen = clip.xy / clip.w;
      if (clip.w <= 0 || std.max(std.abs(screen.x), std.abs(screen.y)) > 1) return d.vec4f();
      const pixel = d.vec2i((d.vec2f(screen.x, -screen.y) * 0.5 + 0.5) * size);
      const held = std.textureLoad(scenery.$.depth, pixel, 0);
      const behind = std.dot(from + direction * far - view.position, forward) - cameras.distanceOf(view, held);
      if (held < 1 && behind > 0 && behind < step * 2 + 0.5) {
        for (let half = 0; half < 4; half++) {
          const middle = (near + far) * 0.5;
          const at = view.viewProjection * d.vec4f(from + direction * middle, 1);
          const there = d.vec2i((d.vec2f(at.x, -at.y) / at.w * 0.5 + 0.5) * size);
          const past = std.dot(from + direction * middle - view.position, forward) - cameras.distanceOf(view, std.textureLoad(scenery.$.depth, there, 0));
          if (past > 0) far = middle;
          else near = middle;
        }
        const hit = view.viewProjection * d.vec4f(from + direction * far, 1);
        const found = d.vec2f(hit.x, -hit.y) / hit.w;
        // Hits fade near the screen's edge, where the ray would soon leave what was drawn
        const edge = std.saturate((1 - std.max(std.abs(found.x), std.abs(found.y))) * 6);
        return d.vec4f(std.textureLoad(scenery.$.land, d.vec2i((found * 0.5 + 0.5) * size), 0).xyz, edge);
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
   * since the deck's edges would glint pixel by pixel.
   */
  const mirror = (material: shading.Material, point: shading.Point) => {
    'use gpu';
    const direction = shading.reflectionOf(point, material.roughness);
    const soft = std.reflect(std.neg(point.view), std.normalize(std.mix(d.vec3f(0, 1, 0), point.normal, 0.3)));
    const clouds = cloudsAlong(soft);
    let reflection = std.mix(environment.reflection(direction, material.roughness), clouds.xyz, clouds.w);
    // Looking down into the water the mirror is too faint to be worth the trace
    const glancing = std.pow(1 - std.saturate(std.dot(point.normal, point.view)), 5);
    const near = 1 - std.smoothstep(TRACED[0], TRACED[1], std.distance(point.position, cameras.current.$.position));
    if (glancing > 0.03 && near > 0) {
      const land = traced(point.position + d.vec3f(0, 0.02, 0), direction);
      reflection = std.mix(reflection, land.xyz, land.w * near);
    }
    return shading.surrounded(material, point, environment.irradiance(point.normal), reflection);
  };

  /** The surface over the eye's column: the water the window's column holds, else the sea's. */
  const surfaceOver = (eye: d.v3f) => {
    'use gpu';
    const column = d.vec2i(std.floor(eye.xz));
    if (!fluid.inside(column)) return LEVEL;
    const held = fluid.columnAt(column);
    return std.select(d.f32(-1e9), held.x + held.z + held.y, held.y > WET);
  };

  /** The land at a pixel with the water over it, if any. */
  const watered = (corner: d.Infer<typeof passes.fullScreen.Vertex>) => {
    'use gpu';
    const view = cameras.current.$;
    const ray = cameras.rayOf(view, d.vec2f(corner.uv.x * 2 - 1, 1 - corner.uv.y * 2));
    const pixel = d.vec2i(corner.position.xy);
    drawn.$ = corner.position.xy / corner.uv;
    const held = std.textureLoad(scenery.$.depth, pixel, 0);
    const land = std.textureLoad(scenery.$.land, pixel, 0).xyz;
    const reach = cameras.distanceOf(view, held) / std.dot(ray.direction, cameras.forwardOf(view));
    const down = -ray.direction.y;
    // Where the ray meets the sea's plane, which holds beyond the window, and the window's water
    const meets = (view.position.y - LEVEL) / std.select(down, d.f32(1e-5), std.abs(down) < 1e-5);
    const plane = meets > 0 && !fluid.inside(d.vec2i(std.floor(ray.origin.xz + ray.direction.xz * meets)));
    const wave = waveOf(std.textureLoad(scenery.$.waterline, pixel, 0));
    const onPlane = plane && meets < wave.distance;
    const distance = std.select(wave.distance, meets, onPlane);

    if (view.position.y < surfaceOver(view.position)) {
      const through = std.min(reach, distance);
      const hidden = std.max(1 - std.exp(-through * 0.13), 0.3);
      const murk = std.mix(SHALLOW, DEEP, 0.5) * shading.incoming(view.position) * 0.6;
      return d.vec3f(std.mix(land, murk, hidden));
    }
    // How far the land's depth may be off along the ray, from one step of the depth buffer there,
    // and as far as it may be at the nearest near plane, which no move of the eye changes
    const step = std.abs(cameras.distanceOf(view, std.min(held + 1.2e-7, 1)) - cameras.distanceOf(view, held));
    const coarsest = (reach * reach * 1.2e-7) / NEAR;
    // Far off, where a step of the depth buffer may span cells, the plane's water takes how deep
    // it lies from the levels' exact heights, or its depth and rims would turn with every move or
    // with the near plane; the depth then only finds land standing well in front of it
    const exact = std.select(d.f32(0), std.smoothstep(0.5, 2, coarsest), onPlane);
    const blur = std.mix(0.03 + step * 1.5, coarsest * 5.5, exact);
    if (distance >= reach + blur) {
      return d.vec3f(land);
    }

    const at = ray.origin + ray.direction * distance;
    // The bed under the water, how far the nearest shore lies, the surface's own tilt and how fast it runs
    let bed = wave.deep;
    let ashore = std.saturate(wave.share * 2 - 1);
    let tilt = d.vec3f(wave.normal);
    let drift = d.vec2f(wave.drift);
    let churn = wave.churn;
    if (onPlane) {
      const under = shoreAt(at.xz, exact);
      // A column out of the water where the ray meets the surface stands in front of it
      if (under.x >= SEA) {
        return d.vec3f(land);
      }
      bed = std.select(LEVEL - under.x, std.max(reach - distance, 0) * down, under.x < 0);
      ashore = under.y;
      tilt = d.vec3f(0, 1, 0);
      drift = d.vec2f();
      churn = 0;
    }
    const swift = std.length(drift);
    const through = bed / std.max(down, 0.05);
    const covered = std.mix(std.smoothstep(-blur, blur, reach - distance), 1, exact);
    const sunk = std.mix(std.min(std.max(reach - distance, 0), through), through, exact);
    // Ripples flatten with distance before they turn finer than a pixel
    const calm = 1 / (1 + distance * 0.03);
    const fine = std.saturate((70 - distance) / 25);
    // Still water ripples where the wind drifts them, running water where it runs
    const running = std.smoothstep(0.2, 1, swift);
    let ripples = slopeAt(at.xz, time.$, fine * (1 - running));
    let broken = perlin2d.sample(at.xz * 0.9 + time.$ * 0.2) * 0.5 + 0.5;
    if (running > 0) {
      const carried = carriedAt(at.xz, drift, time.$);
      ripples = std.mix(ripples, carried.xy, running);
      broken = std.mix(broken, std.saturate(carried.z * 0.8 + 0.5), running);
    }
    const slope = ripples * (0.16 * calm);
    const normal = std.normalize(tilt + d.vec3f(-slope.x, 0, -slope.y));
    // Foam: a broken rim where the water meets the land, laps that run up the shallows, white
    // water where it runs fast and along its moving edges, streaks down a fall and the churn
    // where a fall lands
    const lap = std.fract(time.$ * 0.22 - ashore * 0.9 + broken * 0.35);
    const rim = 1 - std.smoothstep(0.04, 0.3 + broken * 0.3, ashore);
    const laps = std.smoothstep(0.82, 0.95, lap) * (1 - std.smoothstep(0.3, 1.8, ashore)) * broken;
    const white = std.smoothstep(RUNS, RUNS * 3, swift) * (0.4 + 0.6 * broken);
    const fronts = (1 - std.smoothstep(0.2, 1, ashore)) * std.smoothstep(FRONTS, FRONTS * 4, swift) * broken;
    const steep = std.smoothstep(FALLS.from, FALLS.to, tilt.y);
    let streaks = d.f32(0);
    if (steep > 0) {
      const down = tilt.xz / std.max(std.length(tilt.xz), 1e-4);
      const streak = perlin2d.sample(d.vec2f(std.dot(at.xz, d.vec2f(-down.y, down.x)) / FALLS.across, at.y * 0.35 + time.$ * FALLS.runs));
      streaks = steep * (0.3 + 0.7 * std.smoothstep(-0.3, 0.3, streak));
    }
    const churned = std.smoothstep(CHURNING[0], CHURNING[1], churn) * (0.45 + 0.55 * broken);
    // A fall's edges are not a shore's: its streaks alone whiten it
    const shore = std.max(std.saturate(rim + laps + white + fronts + churned) * (1 - steep), streaks) * calm;

    const body = std.mix(std.mix(SHALLOW, DEEP, std.saturate(bed / 5)), FOAM, shore);
    // Ripples smaller than a pixel would glint on one frame and not the next: they roughen instead,
    // by how much their slope turns across the patch of sea a pixel covers
    const patch = (distance * PIXEL) / (drawn.$.y * std.max(down, 0.03));
    const spread = 0.16 * calm * patch * (0.55 + 1.7 * 0.6 * fine) * 2;
    const smooth = std.mix(0.3, 0.09, calm);
    const rough = std.min(std.sqrt(smooth * smooth + spread * spread), 0.4);
    const material = materials.glossy(body, std.mix(rough, d.f32(0.8), shore));
    // Falling water is thick with air, too pale to see through far
    const opacity = std.max(1 - std.exp(-sunk * 0.45), std.max(shore * 0.9, steep * 0.6));
    const color = shading.shadeClear(material, shading.pointAt(at, normal), opacity);
    const water = std.max(color.xyz + land * (1 - color.w), d.vec3f());
    return d.vec3f(std.mix(land, water, covered));
  };

  /**
   * Light shafts: the sun's light scattered towards the eye through the air, where clear sky shows
   * between the land, the clouds and the sun on the screen. Each pixel steps towards the sun's
   * place there, from a start TAA's frames shift, and counts the clear sky it passes, the nearer
   * steps counting most.
   */
  const shaftsAt = (corner: d.Infer<typeof passes.fullScreen.Vertex>) => {
    'use gpu';
    const view = cameras.current.$;
    const sun = shading.towardsSun();
    const ray = cameras.rayOf(view, d.vec2f(corner.uv.x * 2 - 1, 1 - corner.uv.y * 2));
    const facing = std.pow(std.saturate(std.dot(ray.direction, sun)), SHAFTS.narrow);
    const low = 1 - std.smoothstep(SHAFTS.low[0], SHAFTS.low[1], sun.y);
    if (facing * low <= 0.002 || sun.y < 0) return d.vec3f();
    const clip = view.viewProjection * d.vec4f(view.position + sun * 100, 1);
    const toward = (d.vec2f(clip.x, -clip.y) / clip.w) * 0.5 + 0.5 - corner.uv;
    randf.seed3(d.vec3f(corner.position.xy, time.$ * 60));
    const start = randf.sample();
    let sky = d.f32(0);
    let weight = d.f32(0);
    for (let n = 0; n < SHAFTS.steps; n++) {
      const along = corner.uv + toward * ((d.f32(n) + start) / SHAFTS.steps);
      const kept = std.pow(SHAFTS.decay, d.f32(n));
      weight += kept;
      if (std.any(std.lt(along, d.vec2f())) || std.any(std.ge(along, d.vec2f(1)))) continue;
      if (std.textureLoad(scenery.$.depth, d.vec2i(along * drawn.$), 0) < 1) continue;
      const through = cameras.rayOf(view, d.vec2f(along.x * 2 - 1, 1 - along.y * 2)).direction;
      sky += kept * (1 - cloudsAlong(through).w);
    }
    const air = shading.settings();
    return air.sunColor * (air.sunIntensity * SHAFTS.strength * facing * low * (sky / weight));
  };

  const pixelOf = (corner: d.Infer<typeof passes.fullScreen.Vertex>) => {
    'use gpu';
    const color = watered(corner);
    return seen(color + shaftsAt(corner));
  };

  /**
   * The sea's plane around the window, in depth alone: four quads reaching past the far land,
   * framing the window, where the fluid's water stands instead.
   */
  const surfaceAt = (vertexIndex: number) => {
    'use gpu';
    const corner = d.vec2u((d.u32(0x32) >>> (vertexIndex % 6)) & 1, (d.u32(0x2c) >>> (vertexIndex % 6)) & 1);
    const sides = AROUND.$[std.intdiv(vertexIndex, 6)];
    const eye = cameras.current.$.position.xz;
    const window = d.vec2f(fluid.cornerOf());
    const edges = d.arrayOf(d.vec2f, 4)([eye - REACH, window, window + VOLUME, eye + REACH]);
    const xz = d.vec2f(edges[sides[corner.x]].x, edges[sides[2 + corner.y]].y);
    return Surface({ position: cameras.current.$.viewProjection * d.vec4f(xz.x, LEVEL, xz.y, 1) });
  };

  return {
    /** The land's targets the sea reads, for the pass that draws it to share and to replace on a resize. */
    part,
    /**
     * The sea's surface in the depth buffer, drawn after the sea, which reads the land's depth: TAA
     * then moves a water pixel's history with the water, not with the bed under it.
     */
    surface: passes.drawing({
      label: 'sea depth',
      Vertex: Surface,
      at: surfaceAt,
      draw: (pass) => pass.draw(24),
    }),
    drawing: passes.drawing({
      ...passes.fullScreen,
      label: 'sea',
      pixelOf,
      color: passes.shaded,
      inject: () => (cfg) => cfg.with(shading.ambient, mirror),
      draw: (pass) => pass.draw(3),
    }),
  };
}
