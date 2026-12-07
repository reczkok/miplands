import { cameras, liveLists, materials, passes, shading, type Frame, type Inject } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { PHONE } from '../app/reach.ts';
import { Kind, TREE_SHIFT } from '../world/cells.ts';
import { pigment } from '../world/pigment.ts';
import type { Shown } from './lod.ts';
import { bladeOf, BLOOMING, bloomOf, clumpOf, dryOf, heightOf, kindOf, LAWN, unpackLook } from '../world/land.ts';
import { GAIN as GI_GAIN, PLANE as GI_PLANE } from '../terrain/core/gi.ts';
import { SPAN, type Terrain } from '../terrain/terrain.ts';
import * as foliage from './foliage.ts';

/** Half-width of the sparse band's square. Blades thin from 12 cells out to here */
export const REACH = 40;
const SIDE = REACH * 2;
const NEAR_SIDE = LAWN * 2;

/** Phones read as lush with fewer blades, and each blade costs a lot of overdraw */
const NEAR_BLADES = PHONE ? 20 : 28;
export const FAR_BLADES = 7;
const LAWN_BLADES = NEAR_SIDE * NEAR_SIDE * NEAR_BLADES;

/**
 * Past the band, rings of tiles that double in width (`SIDE` tiles a side, `RING_PER` blades each)
 * carry a sparser lawn out to `OUTER`. Each ring cross-fades into the next over the last quarter of
 * its reach so no cell pops as the squares follow the eye. Ring blades are single triangles
 */
export const OUTER = 80;
const RINGS = Math.ceil(Math.log2(OUTER / REACH));
/** The last ring's lawn ends inside the square its tiles cover */
const END = OUTER - 2 ** RINGS;
const RING_PER = 14;
const BAND_BLADES = SIDE * SIDE * FAR_BLADES;
const RING_BLADES = SIDE * SIDE * RING_PER;
const BLADES = LAWN_BLADES + BAND_BLADES;
const ALL = BLADES + RINGS * RING_BLADES;
const LANES = 64;
/** Blades per cell past the band, falling with the square of the distance out to `OUTER` */
const TAIL = RING_PER / 4;

/** Blades per cell outside the thick lawn: the band's thinning, then the rings' sparse tail */
export const bladesAt = (away: number) => {
  'use gpu';
  const band = std.clamp((REACH - away) * (FAR_BLADES / (REACH - 12)), 0, FAR_BLADES);
  const tail = TAIL * std.min(1, (REACH * REACH) / std.max(away * away, 1)) * std.saturate((END - away) / (OUTER * 0.25));
  return std.max(band, tail);
};

/** Share of blades a ring of `wide`-cell tiles keeps before handing them on */
const keeps = (wide: number, away: number) => {
  'use gpu';
  const reach = REACH * wide - wide;
  return std.saturate((reach - away) / (REACH * wide * 0.25));
};

/** Triangle strip, across -1..1 and up 0..1, narrowing to a tip */
const SHAPE = tgpu.const(d.arrayOf(d.vec2f, 7), [
  d.vec2f(-0.73, 0),
  d.vec2f(0.73, 0),
  d.vec2f(-1, 0.37),
  d.vec2f(1, 0.37),
  d.vec2f(-0.91, 0.76),
  d.vec2f(0.91, 0.76),
  d.vec2f(0, 1),
]);

/** Canopy share over which flowers thin out, so forest floors have none */
const SHADY = [0.1, 0.3] as const;
/** Normal bend across the blade so it reads as folded along its middle */
const FOLD = 0.34;

const SUN = pigment('sun');
const DISK = pigment('earth');
const POLLEN = pigment('ochre');

const WIDTH = 1.73;
const HEIGHT = 0.56;

/** Per-blade data written once by the listing kernel so vertices skip placement, colour and sway */
const Grown = d.struct({
  foot: d.vec3f,
  /** Length along the curve */
  height: d.f32,
  /** Tip offset per unit height, away from the tuft and with this frame's wind */
  arc: d.vec2f,
  across: d.vec2f,
  /** Wide enough to cover a pixel at any distance */
  breadth: d.f32,
  /** Vertical rise per unit height, lower for bent blades */
  rise: d.f32,
  /** Sunlit and sky-visible shares as two unorm16 values */
  lit: d.u32,
  /** Packed by `tintOf` */
  tint: d.vec4u,
});
const Blade = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /** 0..1 up the blade, -1..1 across it */
  up: d.f32,
  side: d.f32,
  normal: d.vec3f,
  /** Flat-interpolated copies of the blade's `tint` and `lit` */
  tint: d.vec4u,
  lit: d.u32,
});

/** Half floats match the precision of the target. A black petal means no flower */
const tintOf = (color: d.v3f, deep: number, petal: d.v3f) => {
  'use gpu';
  return d.vec4u(
    std.pack2x16float(color.xy),
    std.pack2x16float(d.vec2f(color.z, deep)),
    std.pack2x16float(petal.xy),
    std.pack2x16float(d.vec2f(petal.z, 0)),
  );
};
const petalOf = (tint: d.v4u) => {
  'use gpu';
  return d.vec3f(std.unpack2x16float(tint.z), std.unpack2x16float(tint.w).x);
};

/** A blade's placement and seeded traits. It grows only if `grown > 0` */
const Placed = d.struct({
  foot: d.vec3f,
  /** 0..1 position within the cell */
  spot: d.vec2f,
  away: d.f32,
  grown: d.f32,
  /** 0 thick lawn, 1 band, 2+ rings */
  ring: d.u32,
  /** Column word and its index in level 0's maps */
  column: d.u32,
  at: d.u32,
  turn: d.f32,
  tall: d.f32,
  bend: d.f32,
  shade: d.f32,
  blooms: d.f32,
  thick: d.f32,
});
const unplaced = (foot: d.v3f) => {
  'use gpu';
  return Placed({
    foot: d.vec3f(foot),
    spot: d.vec2f(),
    away: 0,
    grown: 0,
    ring: 0,
    column: 0,
    at: 0,
    turn: 0,
    tall: 0,
    bend: 0,
    shade: 0,
    blooms: 0,
    thick: 0,
  });
};

const Seen = d.struct({ color: d.vec4f });

/** Precomputed blade sun share, fed to the lighting's sun shadow hook */
const bladeSunlit = tgpu.privateVar(d.f32);
const shadeBlade = tgpu
  .fn(
    [shading.Material, shading.Point],
    d.vec3f,
  )((material, point) => {
    'use gpu';
    return shading.shade(material, point);
  })
  .with(shading.sunShadow, () => {
    'use gpu';
    return bladeSunlit.$;
  });

/**
 * Blades come from level 0's columns, so dug or covered turf loses them. A kernel lists visible
 * blades each frame, then a cutout depth prepass and an equal-depth colour pass shade each pixel once
 */
export function create(
  root: TgpuRoot,
  terrain: Terrain,
  /** The draw pass's camera, noise and lighting, so the listing kernel matches it */
  drawnBy: Inject,
  time: TgpuUniform<d.F32>,
  shown: TgpuUniform<typeof Shown>,
  lawnInk: (uv: d.v2f, flower: boolean) => number,
) {
  const map = terrain.maps.as('readonly');
  const looked = terrain.looks.as('readonly');
  const { where, shelterAt, clearTo, bounceAt, fieldIn } = terrain;

  const grown = root.createBuffer(d.arrayOf(Grown, ALL)).$usage('storage').$name('grass blades');
  const grownRead = grown.as('readonly');
  const grownWritten = grown.as('mutable');

  const placeAt = (instanceIndex: number) => {
    'use gpu';
    const view = cameras.current.$;
    // Instance ranges: thick near lawn, then the sparse band, then each ring past the one inside it
    const near = instanceIndex < LAWN_BLADES;
    const banded = instanceIndex < BLADES;
    const ring = std.select(std.select(std.intdiv(instanceIndex - BLADES, RING_BLADES) + 2, 1, banded), 0, near);
    const index = std.select(std.select((instanceIndex - BLADES) % RING_BLADES, instanceIndex - LAWN_BLADES, banded), instanceIndex, near);
    const per = std.select(std.select(d.u32(RING_PER), FAR_BLADES, banded), NEAR_BLADES, near);
    const side = std.select(d.u32(SIDE), NEAR_SIDE, near);

    // Tile width in cells, 1 for the lawn and the band
    const wide = d.i32(1) << (std.max(ring, 1) - 1);
    const tile = std.intdiv(index, per);
    const placed = d.vec2i(tile % side, std.intdiv(tile, side)) - d.i32(std.intdiv(side, 2));
    const corner = (d.vec2i(std.floor(view.position.xz / d.f32(wide))) + placed) * wide;

    // Ring blades pick a cell in their tile and skip it where the inner ring still keeps everything
    const offset = std.select(d.f32(8 * ring) - 8, 0, near);
    let cell = d.vec2i(corner);
    if (ring > 1) {
      randf.seed3(d.vec3f(d.vec2f(corner), d.f32(index % per) + offset + 0.75));
      cell = corner + d.vec2i(std.floor(d.vec2f(randf.sample(), randf.sample()) * d.f32(wide)));
      if (keeps(d.f32(wide / 2), std.distance(d.vec2f(cell) + 0.5, view.position.xz) + 1) >= 1) return unplaced(view.position);
    }

    const local = d.vec2u(cell - where.$.levels[0].xy);
    const column = map.$[local.y * SPAN + local.x];
    const centre = d.vec3f(d.f32(cell.x) + 0.5, heightOf(column), d.f32(cell.y) + 0.5);
    const toward = centre - view.position;

    // Cull to turf inside a loose view cone before any further work
    const turf = kindOf(column) === Kind.grass && column >>> TREE_SHIFT === 0;
    const seen = std.dot(toward, cameras.forwardOf(view)) > std.length(toward) * 0.55 - 1.5;
    if (!turf || !seen) return unplaced(centre);

    randf.seed3(d.vec3f(d.vec2f(cell), d.f32(index % per) + std.select(0.5, 0, near) + offset));
    const spot = d.vec2f(randf.sample(), randf.sample());
    const turn = randf.sample() * 6.2832;
    const tall = 0.3 + randf.sample() * randf.sample() * 0.75;
    const bend = 0.15 + randf.sample() * 0.45;
    // Neighbouring tufts share a hue with per-blade variation
    const shade = std.mix(std.saturate(perlin2d.sample(d.vec2f(cell) * 0.23 + 5.1) * 0.8 + 0.5), randf.sample(), 0.45);
    const far = randf.sample();
    const blooms = randf.sample();
    // Slow noise clumps the lawn into sparse and thick patches
    const thick = clumpOf(d.vec2f(cell));

    const foot = centre + d.vec3f(spot.x - 0.5, 0, spot.y - 0.5);
    const away = std.distance(foot.xz, view.position.xz);
    // Density falls with distance. A band or ring blade survives while its rank is below the local blade count
    const handed = std.select(keeps(d.f32(wide), away), 1, ring > RINGS) * std.select(1 - keeps(d.f32(wide / 2), away), 1, ring < 2);
    const rank = ((1 - far) * d.f32(per)) / d.f32(wide * wide) / std.max(handed, 1e-3);
    const lawn = std.saturate((LAWN * (0.45 + 0.55 * far) - away) * 0.3);
    const band = std.saturate((REACH - rank * ((REACH - 12) / FAR_BLADES) - away) * 0.3);
    const tail = std.saturate((bladesAt(away) / std.max(rank, 1e-3) - 1) * 4);
    const thinned = std.select(std.max(band, tail), lawn, near);
    const grown = thinned * std.saturate((thick - shade * 0.5) * 3);
    if (grown <= 0) return unplaced(foot);
    return Placed({ foot, spot, away, grown, ring, column, at: local.y * SPAN + local.x, turn, tall, bend, shade, blooms, thick });
  };

  /** `(petal, 1)`, or zero for no flower */
  const bloomAt = (placed: d.Infer<typeof Placed>, canopy: number, dry: number) => {
    'use gpu';
    // Only the few candidate blades pay for the colony lookup
    let bloom = d.vec4f();
    if (placed.blooms < BLOOMING) bloom = bloomOf(placed.foot.xz);
    const shady = std.smoothstep(SHADY[0], SHADY[1], canopy);
    const flower = placed.blooms < bloom.w * BLOOMING * (1 - dry) * (1 - shady);
    return std.select(d.vec4f(), d.vec4f(bloom.xyz, 1), flower);
  };
  const lengthOf = (placed: d.Infer<typeof Placed>, flower: boolean) => {
    'use gpu';
    return HEIGHT * placed.tall * placed.grown * std.select(1, 1.3, flower) * (0.6 + 0.4 * placed.thick);
  };

  /** `thin` collapses the strip into a ring blade's triangle */
  const at = (vertexIndex: number, index: number, thin: boolean) => {
    'use gpu';
    const blade = grownRead.$[index];
    const flower = petalOf(blade.tint).x > 0;
    const shape = SHAPE.$[std.select(vertexIndex, 6, thin && vertexIndex === 2)];
    // Flower stalks widen into their heads. The tip follows a parabola by `arc` per unit height
    const breadth = blade.breadth * std.select(1, 0.4 + shape.y * 1.2, flower);
    const across = d.vec3f(blade.across.x, 0, blade.across.y);
    const arc = blade.arc;
    const up = shape.y;
    const world = blade.foot + across * (shape.x * breadth) + d.vec3f(arc.x * up * up, blade.rise * up, arc.y * up * up) * blade.height;
    const along = d.vec3f(arc.x * 2 * up, blade.rise, arc.y * 2 * up);
    return Blade({
      position: cameras.current.$.viewProjection * d.vec4f(world, 1),
      world,
      // Ring blades are too short on screen to show a dark foot, so shade them as the upper half
      up: std.select(up, std.max(up, 0.5), thin),
      side: shape.x,
      normal: std.normalize(std.normalize(std.cross(along, across)) + across * (shape.x * FOLD)),
      tint: d.vec4u(blade.tint),
      lit: blade.lit,
    });
  };

  const inkOf = (blade: d.Infer<typeof Blade>) => {
    'use gpu';
    const flower = petalOf(blade.tint).x > 0;
    return lawnInk(d.vec2f(blade.side * 0.5 + 0.5, 1 - blade.up), flower);
  };
  const cutout = (blade: d.Infer<typeof Blade>) => {
    'use gpu';
    return inkOf(blade) < std.select(0.12, 0.22, petalOf(blade.tint).x > 0);
  };

  const pixelOf = (blade: d.Infer<typeof Blade>) => {
    'use gpu';
    const low = std.unpack2x16float(blade.tint.y);
    const tint = d.vec3f(std.unpack2x16float(blade.tint.x), low.x);
    const deep = low.y;
    const petal = petalOf(blade.tint);
    const lit = std.unpack2x16unorm(blade.lit);
    const sunlit = lit.x;

    // Feet darken under neighbours, more in thick clumps. Backlit blades glow
    const open = std.pow(std.saturate(blade.up), 0.7);
    const darkened = std.mix(std.mix(0.4, 0.16, deep), 1.05, open);
    const flower = petal.x > 0;

    // The depth prepass already discarded the cut pixels
    const ink = inkOf(blade);
    let color = std.mix(tint * (0.58 + ink * 0.8), SUN, std.saturate((ink - 0.55) * 1.1));
    color *= 0.75 + 0.25 * open;
    if (flower && blade.up > 1 - 14 / 32) {
      // The eye uses the highest ink codes so filtered petal edges never show a dark eye
      const head = petal * (0.5 + std.saturate((ink - 0.38) * 2.8) * 0.62);
      const eye = std.mix(DISK, POLLEN, std.smoothstep(0.89, 0.99, ink));
      color = std.mix(head, eye, std.smoothstep(0.77, 0.86, ink)) * darkened;
    }

    const sun = shading.towardsSun();
    // Thin blades are lit from both sides: shade the sunward side, tilted skyward, so edge-on blades go dark
    let side = std.copy(blade.normal);
    if (std.dot(side, sun) < 0) side = std.neg(side);
    const point = shading.pointAt(blade.world, std.normalize(side + d.vec3f(0, 0.6, 0)));
    const air = shading.settings();
    const through = std.pow(std.saturate(-std.dot(point.view, sun)), 4) * blade.up * sunlit;
    const material = materials.matte(color);
    material.occlusion = (0.25 + 0.75 * open) * lit.y;
    bladeSunlit.$ = sunlit;
    let shaded = shadeBlade(material, point) + color * air.sunColor * (air.sunIntensity * through * 0.22);

    if (shown.$.gi > 0) {
      const bounced = shown.$.gi * fieldIn(blade.world);
      if (bounced > 0) {
        const own = air.sunColor * (air.sunIntensity * std.max(sun.y, 0) * sunlit);
        const around = std.max(bounceAt(blade.world, d.vec3f(0, 1, 0), shown.$.giFrom) - color * own * GI_PLANE, d.vec3f());
        shaded += color * around * (GI_GAIN * bounced * (0.45 + 0.55 * open));
      }
    }
    if (shown.$.levels === 1) shaded = d.vec3f(0.9 * (0.3 + 0.7 * blade.up));
    return Seen({ color: d.vec4f(shaded, 1) });
  };

  /** Voxel occlusion for point lights, only with GI on to keep Standard mode lean */
  const pointReach: shading.AttenuationHook = (point, toLight, distance, range, _slot) => {
    'use gpu';
    const fall = shading.falloff(distance, range);
    if (fall <= 0) return d.f32(0);
    if (shown.$.gi <= 0 || distance <= 0.35 || range > 40) return fall;
    return fall * clearTo(point.position + d.vec3f(0, 0.14, 0), toLight, std.max(distance - 0.04, 0), d.f32(0));
  };

  // Group 0 draws lawn and band strips, group 1 ring triangles
  const live = liveLists.create(root, {
    capacity: Math.max(BLADES, ALL - BLADES),
    draws: [{ vertexCount: 7 }, { vertexCount: 3 }],
    workgroupSize: LANES,
    label: 'grass',
  });
  const list = root.pipe(drawnBy).createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [LANES], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const strip = id.x < BLADES;
      let group = d.u32(2);
      if (id.x < ALL) {
        const placed = placeAt(id.x);
        if (placed.grown > 0) {
          group = std.select(d.u32(1), 0, strip);
          const foot = placed.foot;
          const look = unpackLook(looked.$[placed.at]);
          const dry = dryOf(placed.column);
          const bloom = bloomAt(placed, look.canopy, dry);
          const height = lengthOf(placed, bloom.w > 0);
          // Sample the shadow halfway up the blade
          const sunlit = foliage.pointSun.$(foot + d.vec3f(0, height * 0.5, 0));
          const sky = shelterAt(foot + d.vec3f(0, 0.5, 0), d.f32(1));

          // Arc away from the tuft centre, then lean with the wind
          const across = d.vec2f(std.cos(placed.turn), std.sin(placed.turn));
          const facing = d.vec2f(-across.y, across.x);
          const outward = facing * std.select(d.f32(-1), 1, std.dot(facing, placed.spot - 0.5) >= 0);
          const gust = foliage.gustAt(foot.xz, time.$);
          const flutter = perlin2d.sample(foot.xz * 0.8 + time.$ * 1.9) * 0.07;
          const deep = std.saturate(placed.thick - 0.35) * std.select(0.5, 1, placed.ring === 0);
          grownWritten.$[id.x] = Grown({
            foot: d.vec3f(foot),
            height,
            arc: outward * placed.bend + foliage.WIND * (gust * 0.4 + flutter),
            across,
            breadth: WIDTH * (0.055 + placed.away * 0.0016),
            rise: 1 - 0.5 * placed.bend * placed.bend,
            lit: std.pack2x16unorm(d.vec2f(sunlit, sky)),
            tint: tintOf(bladeOf(look.color, dry, placed.shade), deep, bloom.xyz),
          });
        }
      }
      live.list(group, std.select(id.x - BLADES, id.x, strip));
    }),
  });
  /** Shared by the depth and colour passes */

  const geometry = (group: number, first: number) => {
    const thin = group === 1;
    return {
      Vertex: Blade,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        return at(vertexIndex, live.slot(group, instanceIndex) + first, thin);
      },
      invariant: true,
      flat: ['tint', 'lit'] as const,
      primitive: { topology: 'triangle-strip', cullMode: 'none' } as const,
      draw: (pass: TgpuRenderCommands) => live.draw(pass, group),
    };
  };
  const depth = (label: string, group: number, first: number) => passes.drawing({ label, ...geometry(group, first), cutout });
  const drawing = (label: string, group: number, first: number) =>
    passes.drawing({
      label,
      ...geometry(group, first),
      pixelOf,
      color: passes.shaded,
      inject: () => (cfg) => cfg.with(shading.attenuation, pointReach),
      depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
    });

  return {
    /** Cutout depth prepass before `drawings`, which also spares shading the land beneath */
    depths: [depth('grass depth', 0, 0), depth('grass rings depth', 1, BLADES)],
    /** Equal-depth colour pass over `depths` */
    drawings: [drawing('grass', 0, 0), drawing('grass rings', 1, BLADES)],
    /** Lists visible blades. Record after the sun shadow */

    record(frame: Frame) {
      const pass = frame.encoder.beginComputePass({ label: 'grass' });
      list.with(pass).dispatchWorkgroups(Math.ceil(ALL / LANES));
      live.finish(pass);
      pass.end();
    },
    initAsync: () => Promise.all([list.initAsync(), live.initAsync()]),

    destroy() {
      grown.destroy();
      live.destroy();
    },
  };
}
