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

/** The thin band's square reaches this far each way, its blades thinning from 12 cells out to here. */
export const REACH = 40;
const SIDE = REACH * 2;
/** A thick lawn grows on the cells this near the eye, and a thinner one beyond. */
const NEAR_SIDE = LAWN * 2;
/** A phone's small screen reads a lawn as lush with fewer blades, each of which costs it pixels it draws over and over. */
const NEAR_BLADES = PHONE ? 20 : 28;
export const FAR_BLADES = 7;
const LAWN_BLADES = NEAR_SIDE * NEAR_SIDE * NEAR_BLADES;
/**
 * Past the band, rings of tiles twice as wide each, `SIDE` tiles a side with `RING_PER` blades on
 * a tile, carry a sparser lawn out to `OUTER`. Each ring hands
 * its cells to the next over the last quarter of its reach, the one's blades shrinking away as the
 * other's grow, so no cell trades its blades as the rings' squares follow the eye. A ring's blade is
 * a triangle, as few pixels wide as it stands there.
 */
export const OUTER = 80;
const RINGS = Math.ceil(Math.log2(OUTER / REACH));
/** Where the last ring's lawn ends, inside the square its tiles cover. */
const END = OUTER - 2 ** RINGS;
const RING_PER = 14;
const BAND_BLADES = SIDE * SIDE * FAR_BLADES;
const RING_BLADES = SIDE * SIDE * RING_PER;
const BLADES = LAWN_BLADES + BAND_BLADES;
const ALL = BLADES + RINGS * RING_BLADES;
/** The threads of the kernel that lists the blades that grow, one a blade. */
const LANES = 64;
/** Blades a cell carries past the band's thinning, falling as the square of the distance out to `OUTER`. */
const TAIL = RING_PER / 4;

/**
 * How many blades a cell `away` cells from the eye carries outside the thick lawn, of `FAR_BLADES`
 * where the band is whole: the band's thinning, then the rings' sparse tail.
 */
export const bladesAt = (away: number) => {
  'use gpu';
  const band = std.clamp((REACH - away) * (FAR_BLADES / (REACH - 12)), 0, FAR_BLADES);
  const tail = TAIL * std.min(1, (REACH * REACH) / std.max(away * away, 1)) * std.saturate((END - away) / (OUTER * 0.25));
  return std.max(band, tail);
};

/** The share of its blades a ring of tiles `wide` cells across keeps `away` cells from the eye, before it hands them on. */
const keeps = (wide: number, away: number) => {
  'use gpu';
  const reach = REACH * wide - wide;
  return std.saturate((reach - away) / (REACH * wide * 0.25));
};

/** A blade's vertices as a strip, across it from -1 to 1 and along it from 0 to 1: five triangles narrowing to a tip. */
const SHAPE = tgpu.const(d.arrayOf(d.vec2f, 7), [
  d.vec2f(-0.73, 0), d.vec2f(0.73, 0), d.vec2f(-1, 0.37), d.vec2f(1, 0.37),
  d.vec2f(-0.91, 0.76), d.vec2f(0.91, 0.76), d.vec2f(0, 1),
]);
/** The share of a lawn under crowns over which its flowers thin out and are gone: a wood's floor has none. */
const SHADY = [0.1, 0.3] as const;
/** How far a blade's normal turns across it, so it reads as folded along its middle rather than flat. */
const FOLD = 0.34;
const SUN = pigment('sun');
const DISK = pigment('earth');
const POLLEN = pigment('ochre');
const WIDTH = 1.73;
const HEIGHT = 0.56;
/**
 * What a growing blade holds for all its vertices this frame, written by the kernel that lists it,
 * so its vertices read it rather than each placing, colouring and swaying the blade again.
 */
const Grown = d.struct({
  foot: d.vec3f,
  /** How long it stands, along its curve. */
  height: d.f32,
  /** How far its tip reaches out for each cell it stands, away from its tuft and with the wind this frame. */
  arc: d.vec2f,
  /** The way across it, over the ground. */
  across: d.vec2f,
  /** How wide it is, enough to cover a pixel however far it stands. */
  breadth: d.f32,
  /** How far up it reaches for each cell it stands, the less the more it bends. */
  rise: d.f32,
  /** The shares of sunlight that reach it and of the sky its foot sees, as two 16-bit fractions. */
  lit: d.u32,
  /** Its colour and how deep in the lawn its foot stands, then its flower's colour, as `tintOf` packs them. */
  tint: d.vec4u,
});
const Blade = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /** How far up the blade, from 0 to 1, and across it, from -1 to 1. */
  up: d.f32,
  side: d.f32,
  /** The blade's normal, from its curve and the fold across it, on one of its two sides. */
  normal: d.vec3f,
  /** The same at every vertex, carried flat: the blade's `tint` and `lit`. */
  tint: d.vec4u,
  lit: d.u32,
});
/**
 * A blade's colour, how deep its foot stands, from 0 to 1, and its flower's colour, black if it
 * carries none, as half floats: as fine as the picture they are drawn into holds them.
 */
const tintOf = (color: d.v3f, deep: number, petal: d.v3f) => {
  'use gpu';
  return d.vec4u(std.pack2x16float(color.xy), std.pack2x16float(d.vec2f(color.z, deep)), std.pack2x16float(petal.xy), std.pack2x16float(d.vec2f(petal.z, 0)));
};
const petalOf = (tint: d.v4u) => {
  'use gpu';
  return d.vec3f(std.unpack2x16float(tint.z), std.unpack2x16float(tint.w).x);
};
/** Where a blade stands and what it draws from its seed, before its vertices: it grows if `grown` is above 0. */
const Placed = d.struct({
  foot: d.vec3f,
  /** Its place in its cell, from 0 to 1 each way. */
  spot: d.vec2f,
  away: d.f32,
  grown: d.f32,
  /** 0 for the thick lawn, 1 for the band, 2 on for the rings. */
  ring: d.u32,
  /** Its column's word and where level 0's maps keep it. */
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
  return Placed({ foot: d.vec3f(foot), spot: d.vec2f(), away: 0, grown: 0, ring: 0, column: 0, at: 0, turn: 0, tall: 0, bend: 0, shade: 0, blooms: 0, thick: 0 });
};
const Seen = d.struct({ color: d.vec4f });

/** The blade's share of sunlight while its pixel shades, for the lighting's sun shadow to read. */
const bladeSunlit = tgpu.privateVar(d.f32);
const shadeBlade = tgpu
  .fn([shading.Material, shading.Point], d.vec3f)((material, point) => {
    'use gpu';
    return shading.shade(material, point);
  })
  .with(shading.sunShadow, () => {
    'use gpu';
    return bladeSunlit.$;
  });

/**
 * Creates the grass: thin blades on every cell of turf near the eye, placed from level 0's
 * columns, so turf dug away or built over loses its blades with its column. A kernel lists the
 * blades that grow in view each frame, and what each holds for its vertices, and only those draw:
 * first in depth alone, their shapes cut from the lawn's ink, then in colour where that depth
 * stands, so no pixel of grass hidden behind another is shaded.
 */
export function create(
  root: TgpuRoot,
  terrain: Terrain,
  /**
   * What the pass that draws the grass fills, its camera, noise and lighting, for the kernel that
   * places the blades and lights them to read alike.
   */
  drawnBy: Inject,
  time: TgpuUniform<d.F32>,
  shown: TgpuUniform<typeof Shown>,
  lawnInk: (uv: d.v2f, flower: boolean) => number,
) {
  const map = terrain.maps.as('readonly');
  const looked = terrain.looks.as('readonly');
  const { where, shelterAt, clearTo, bounceAt, fieldIn } = terrain;
  // What each growing blade holds for its vertices, written as the kernel lists it
  const grown = root.createBuffer(d.arrayOf(Grown, ALL)).$usage('storage').$name('grass blades');
  const grownRead = grown.as('readonly');
  const grownWritten = grown.as('mutable');

  /** Where blade `instanceIndex` stands and whether it grows. */
  const placeAt = (instanceIndex: number) => {
    'use gpu';
    const view = cameras.current.$;
    // The first blades fill the near square thickly, the band's the wider square thinly, and each
    // ring's its tiles past the square inside it
    const near = instanceIndex < LAWN_BLADES;
    const banded = instanceIndex < BLADES;
    const ring = std.select(std.select(std.intdiv(instanceIndex - BLADES, d.u32(RING_BLADES)) + 2, d.u32(1), banded), d.u32(0), near);
    const index = std.select(std.select((instanceIndex - BLADES) % RING_BLADES, instanceIndex - LAWN_BLADES, banded), instanceIndex, near);
    const per = std.select(std.select(d.u32(RING_PER), d.u32(FAR_BLADES), banded), d.u32(NEAR_BLADES), near);
    const side = std.select(d.u32(SIDE), d.u32(NEAR_SIDE), near);
    // A ring's tiles are this many cells across: one for the lawn and the band
    const wide = d.i32(1) << std.max(ring, 1) - 1;
    const tile = std.intdiv(index, per);
    const placed = d.vec2i(d.i32(tile % side), d.i32(std.intdiv(tile, side))) - d.i32(std.intdiv(side, 2));
    const corner = (d.vec2i(std.floor(view.position.xz / d.f32(wide))) + placed) * wide;
    // A ring's blade stands on a cell of its tile, left to the ring inside where that one keeps all
    const offset = std.select(d.f32(8 * ring) - 8, 0, near);
    let cell = d.vec2i(corner);
    if (ring > 1) {
      randf.seed3(d.vec3f(d.vec2f(corner), d.f32(index % per) + offset + 0.75));
      cell = corner + d.vec2i(std.floor(d.vec2f(randf.sample(), randf.sample()) * d.f32(wide)));
      if (keeps(d.f32(wide / 2), std.distance(d.vec2f(cell) + 0.5, view.position.xz) + 1) >= 1) return unplaced(view.position);
    }
    const local = d.vec2u(cell - where.$.levels[0].xy);
    const column = map.$[local.y * SPAN + local.x];
    const centre = d.vec3f(d.f32(cell.x) + 0.5, d.f32(heightOf(column)), d.f32(cell.y) + 0.5);
    const toward = centre - view.position;
    // Only turf in sight grows blades: a cell outside the view's cone costs no more than this
    const turf = kindOf(column) === Kind.grass && column >>> TREE_SHIFT === 0;
    const seen = std.dot(toward, cameras.forwardOf(view)) > std.length(toward) * 0.55 - 1.5;
    if (!turf || !seen) return unplaced(centre);

    randf.seed3(d.vec3f(d.vec2f(cell), d.f32(index % per) + std.select(0.5, 0, near) + offset));
    const spot = d.vec2f(randf.sample(), randf.sample());
    const turn = randf.sample() * 6.2832;
    const tall = 0.3 + randf.sample() * randf.sample() * 0.75;
    const bend = 0.15 + randf.sample() * 0.45;
    // Neighbouring tufts share a hue, each blade varying a little from it
    const shade = std.mix(std.saturate(perlin2d.sample(d.vec2f(cell) * 0.23 + 5.1) * 0.8 + 0.5), randf.sample(), 0.45);
    const far = randf.sample();
    const blooms = randf.sample();
    // Clumps: a slow noise thins some cells to a few blades and lets others stand thick
    const thick = clumpOf(d.vec2f(cell));

    const foot = centre + d.vec3f(spot.x - 0.5, 0, spot.y - 0.5);
    const away = std.distance(foot.xz, view.position.xz);
    // Fewer blades stand further out, and the thick lawn thins out over the thin one: a blade of
    // the band or a ring stands while the cells there carry more blades than its place among them
    const handed = std.select(keeps(d.f32(wide), away), d.f32(1), ring > RINGS) * std.select(1 - keeps(d.f32(wide / 2), away), d.f32(1), ring < 2);
    const rank = ((1 - far) * d.f32(per)) / d.f32(wide * wide) / std.max(handed, 1e-3);
    const lawn = std.saturate((LAWN * (0.45 + 0.55 * far) - away) * 0.3);
    const band = std.saturate((REACH - rank * ((REACH - 12) / FAR_BLADES) - away) * 0.3);
    const tail = std.saturate((bladesAt(away) / std.max(rank, 1e-3) - 1) * 4);
    const thinned = std.select(std.max(band, tail), lawn, near);
    const grown = thinned * std.saturate((thick - shade * 0.5) * 3);
    if (grown <= 0) return unplaced(foot);
    return Placed({ foot, spot, away, grown, ring, column, at: local.y * SPAN + local.x, turn, tall, bend, shade, blooms, thick });
  };

  /** The colour of the blade's flower and 1 in `w`, or nothing if it carries none. */
  const bloomAt = (placed: d.Infer<typeof Placed>, canopy: number, dry: number) => {
    'use gpu';
    // Only the few blades that might flower look for their colony, out from under the crowns
    let bloom = d.vec4f();
    if (placed.blooms < BLOOMING) bloom = bloomOf(placed.foot.xz);
    const shady = std.smoothstep(SHADY[0], SHADY[1], canopy);
    const flower = placed.blooms < bloom.w * BLOOMING * (1 - dry) * (1 - shady);
    return std.select(d.vec4f(), d.vec4f(bloom.xyz, 1), flower);
  };
  const lengthOf = (placed: d.Infer<typeof Placed>, flower: boolean) => {
    'use gpu';
    return HEIGHT * placed.tall * placed.grown * std.select(d.f32(1), d.f32(1.3), flower) * (0.6 + 0.4 * placed.thick);
  };

  /** Blade `index`'s vertex `vertexIndex`, its shape a triangle if `thin`, as a ring's blade is. */
  const at = (vertexIndex: number, index: number, thin: boolean) => {
    'use gpu';
    const blade = grownRead.$[index];
    const flower = petalOf(blade.tint).x > 0;
    const shape = SHAPE.$[std.select(vertexIndex, d.u32(6), thin && vertexIndex === 2)];
    // A flower's stalk opens into its head; the blade's tip reaches out `arc` for each cell it
    // stands, along a curve that keeps its length
    const breadth = blade.breadth * std.select(d.f32(1), 0.4 + shape.y * 1.2, flower);
    const across = d.vec3f(blade.across.x, 0, blade.across.y);
    const arc = blade.arc;
    const up = shape.y;
    const world = blade.foot + across * (shape.x * breadth) + d.vec3f(arc.x * up * up, blade.rise * up, arc.y * up * up) * blade.height;
    const along = d.vec3f(arc.x * 2 * up, blade.rise, arc.y * 2 * up);
    return Blade({
      position: cameras.current.$.viewProjection * d.vec4f(world, 1),
      world,
      // A ring's blade is too few pixels tall to show its dark foot: it shades as its upper half
      up: std.select(up, std.max(up, 0.5), thin),
      side: shape.x,
      normal: std.normalize(std.normalize(std.cross(along, across)) + across * (shape.x * FOLD)),
      tint: d.vec4u(blade.tint),
      lit: blade.lit,
    });
  };

  /** The lawn's ink over the blade, its flower's if it carries one, and whether it cuts the pixel away. */
  const inkOf = (blade: d.Infer<typeof Blade>) => {
    'use gpu';
    const flower = petalOf(blade.tint).x > 0;
    return lawnInk(d.vec2f(blade.side * 0.5 + 0.5, 1 - blade.up), flower);
  };
  const cutout = (blade: d.Infer<typeof Blade>) => {
    'use gpu';
    return inkOf(blade) < std.select(d.f32(0.12), d.f32(0.22), petalOf(blade.tint).x > 0);
  };

  const pixelOf = (blade: d.Infer<typeof Blade>) => {
    'use gpu';
    const low = std.unpack2x16float(blade.tint.y);
    const tint = d.vec3f(std.unpack2x16float(blade.tint.x), low.x);
    const deep = low.y;
    const petal = petalOf(blade.tint);
    const lit = std.unpack2x16unorm(blade.lit);
    const sunlit = lit.x;
    // A blade is dark where the others hide its foot, the more so in a thick clump, and glows
    // when the sun shines through it
    const open = std.pow(std.saturate(blade.up), 0.7);
    const darkened = std.mix(std.mix(0.4, 0.16, deep), 1.05, open);
    const flower = petal.x > 0;
    // The depth drawn before kept only the pixels the ink does not cut away
    const ink = inkOf(blade);
    let color = std.mix(tint * (0.58 + ink * 0.8), SUN, std.saturate((ink - 0.55) * 1.1));
    color *= 0.75 + 0.25 * open;
    if (flower && blade.up > 1 - 14 / 32) {
      // The eye uses the highest ink codes, so filtering the edge of a petal never plants a dark eye there.
      const head = petal * (0.5 + std.saturate((ink - 0.38) * 2.8) * 0.62);
      const eye = std.mix(DISK, POLLEN, std.smoothstep(0.89, 0.99, ink));
      color = std.mix(head, eye, std.smoothstep(0.77, 0.86, ink)) * darkened;
    }
    const sun = shading.towardsSun();
    // A blade is thin enough that the sun lights both its sides: it shades as its side towards the
    // sun, lifted a little towards the sky as a lawn is lit, so a blade edge-on to the sun is dark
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

  /** Voxel-occluded point light attenuation on grass, gated behind Multi-bounce GI to keep Standard mode lean. */
  const pointReach: shading.AttenuationHook = (point, toLight, distance, range, _slot) => {
    'use gpu';
    const fall = shading.falloff(distance, range);
    if (fall <= 0) return d.f32(0);
    if (shown.$.gi <= 0 || distance <= 0.35 || range > 40) return fall;
    return fall * clearTo(point.position + d.vec3f(0, 0.14, 0), toLight, std.max(distance - 0.04, 0), d.f32(0));
  };

  // The lawn's and the band's blades draw as strips, the rings' as triangles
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
          group = std.select(d.u32(1), d.u32(0), strip);
          const foot = placed.foot;
          const look = unpackLook(looked.$[placed.at]);
          const dry = dryOf(placed.column);
          const bloom = bloomAt(placed, look.canopy, dry);
          const height = lengthOf(placed, bloom.w > 0);
          // Half way up the blade, where a shadow's edge crosses it
          const sunlit = foliage.pointSun.$(foot + d.vec3f(0, height * 0.5, 0));
          const sky = shelterAt(foot + d.vec3f(0, 0.5, 0), d.f32(1));
          // The blade arcs over its face away from the middle of its tuft, and the wind leans it on
          const across = d.vec2f(std.cos(placed.turn), std.sin(placed.turn));
          const facing = d.vec2f(-across.y, across.x);
          const outward = facing * std.select(d.f32(-1), d.f32(1), std.dot(facing, placed.spot - 0.5) >= 0);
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
  /** Group `group`'s blades, from blade `first` on, in the depth and colour passes alike. */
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
    /**
     * The blades in depth alone, their shapes cut from the lawn's ink, for a depth pass before
     * `drawings`: the land's faces beneath them are then not shaded either.
     */
    depths: [depth('grass depth', 0, 0), depth('grass rings depth', 1, BLADES)],
    /** The blades shaded where `depths` laid their depth, cutting nothing themselves. */
    drawings: [drawing('grass', 0, 0), drawing('grass rings', 1, BLADES)],
    /** Lists the blades that grow in view and what each holds, for `depths` and `drawings` to draw, after the sun's shadow is recorded. */
    record(frame: Frame) {
      const pass = frame.encoder.beginComputePass({ label: 'grass' });
      list.with(pass).dispatchWorkgroups(ALL / LANES);
      live.finish(pass);
      pass.end();
    },
    initAsync: () => Promise.all([list.initAsync(), live.initAsync()]),

    /** Frees the blades and their lists. */
    destroy() {
      grown.destroy();
      live.destroy();
    },
  };
}
