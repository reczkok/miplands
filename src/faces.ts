import {
  bindings,
  cameras,
  images,
  liveLists,
  materials,
  passes,
  readback,
  shading,
  type Frame,
} from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { DRY_MASK, DRY_SHIFT, Kind, SEA, STOREYS, VOLUME } from './cells.ts';
import { REACH as BLADES } from './grass.ts';
import { COVER, REACH as PEBBLES } from './pebbles.ts';
import { ALPINE, alpineToneOf, bareSlopeAt, clumpOf, FLOOR, GROVE, GULLIES, gulliesAt, STRATA, stratumOf, colorOf, heightOf, kept, kindOf, LAWN, lawnOf, leafy, Look, mixLooks, pebbleOf, roughnessOf, groveBox, SHAPE_BOXES, shapeBox, SNOW, snowLineAt, STEEP, strewnOf, treeColorOf, treeOf, trunkBase, trunkOf, turfOf, turnOf, unpackLook } from './land.ts';
import { LEVELS, levelReach, MARGIN, SPAN, STEP, type Terrain } from './terrain.ts';
import { leafTile } from './leaftile.ts';

/** The volume, then each level's ring. */
export const REGIONS = LEVELS + 1;
/**
 * From this region out the land is drawn as one surface rather than blocks: each top's corners
 * meet the tops beside it that differ from it by no more than `GENTLE` of the level's cells.
 */
const SMOOTH = 5;
const GENTLE = 1.5;
/** From level 4 out, where cliffs are narrower than a cell, slopes up to this many cells a cell smooth, so a range's flanks never stand in blocks. */
const FLANKS = 4;
/** The most a corner moves, in its region's cells, as it smooths into the land and turns into the coarser level's: `FLANKS` of its own and of the coarser level's cells twice over. */
export const TURNS = FLANKS * 3;
/**
 * Faces each region can hold, the volume then each level's ring, and where its part of the list
 * starts. A face past its region's part is not listed but counted as lost. Levels 2 and 3 hold
 * the most, a tree's boxes apiece over a ring's worth of woods, level 3's two;
 * the volume leaves room for what the player builds and digs.
 */
const CAPACITIES = [1 << 18, 1 << 18, 3 << 17, 3 << 18, 5 << 17, 1 << 18, 1 << 18, 1 << 18, 1 << 18] as const;
const STARTS = CAPACITIES.map((_, region) => CAPACITIES.slice(0, region).reduce((sum: number, count) => sum + count, 0));
const LISTED = STARTS[REGIONS - 1]! + CAPACITIES[REGIONS - 1];
const STARTS_AT = tgpu.const(d.arrayOf(d.u32, REGIONS), STARTS);
const CAPACITIES_AT = tgpu.const(d.arrayOf(d.u32, REGIONS), [...CAPACITIES]);
/** The regions that cast the sun's shadow: the volume and the three finest rings. */
const CASTING = 4;
/**
 * Every column within this many cells of the eye, by the larger of its two ways, casts from one
 * of those regions wherever the levels stand: the coarsest ring's half side, less how far its
 * centre strays from the eye.
 */
export const CASTS = ((SPAN / 2) << (CASTING - 2)) - (STEP << (CASTING - 2)) * 0.75;
/**
 * Each level's ring covers its whole map, under the finer ones too, and from `FADE` of the finer
 * level's cells from the eye for `FADING` more the two trade pixels: whichever way the levels
 * have stepped, both are there across the band.
 */
export const FADE = 96;
export const FADING = 18;
/**
 * How far land `reach` from the eye has faded out of `level` towards the next coarser, 0 to 1:
 * the two trade pixels between. The land's rings and the water's levels both read it.
 */
export const fadeOf = (level: number, reach: number) => {
  'use gpu';
  return std.saturate((reach / d.f32(d.u32(1) << d.u32(level)) - FADE) / FADING);
};
/**
 * What the land's colour carries in its alpha past its light: this plus the level its land was
 * drawn from, so the passes after it read the level each pixel kept rather than choosing it again.
 *
 * The contract on `hdr`'s alpha, which the water reads through `keptOf`: 16 to 16 + `LEVELS` - 1,
 * whole, is a level the land drew; anything else means no land of the levels drew the pixel, and
 * the water chooses its level from the depth there. Nothing reads the alpha as coverage. Any opaque
 * drawing into `hdr` before the water writes an alpha below 16, such as 1, or leaves it untouched.
 */
const KEPT = 16;
/** The level the land drawn at a pixel came from, from its colour's alpha, or -1 where none of the land's drawings drew it alone. */
export const keptOf = (alpha: number) => {
  'use gpu';
  const level = alpha - KEPT;
  return std.select(d.i32(-1), d.i32(level), level >= 0 && level < LEVELS && std.fract(level) === 0);
};
/**
 * Level 0's ring lies under the whole volume, and the volume gives way to it over this band of
 * distances from the eye, in cells, by the largest of their three ways: well inside the volume's
 * side, top and floor wherever it stands, so the hand-over stays where it is when the volume moves.
 */
export const HANDOVER = [40, 50] as const;
/**
 * The depth of the nearest land where levels fade, laid undithered before the fades: the two
 * representations a pixel trades between fade from that land's point on its ray, so one of them
 * keeps the pixel. A face farther or nearer than that point by more than `APART` of its own
 * distance lies behind other land or in front of it, and fades from its own point.
 */
const Nearest = bindings.layout({ nearest: { texture: d.textureDepth2d() } });
export const APART = 0.25;
/**
 * How much further back each level's fading faces lie than the level before, as a share of their
 * reversed depth, so the step scales as a float's ulp does: 512 ulps of 1.0, a few cells at the
 * farthest level. It lets the fades' colour pass go without a cutout: where two levels' land lies
 * level, both would pass its `equal` test, their depths differing there by up to a hundred ulps.
 */
const PUSH = 2 ** -14;
/** How far, in cells, a face's pattern stands out of it up close. */
const BUMP = 0.05;
/** The bare soil's moss, as a share of its colour, and the straw strewn over it. */
const MOSS = d.vec3f(0.62, 0.8, 0.5);
const STRAW = d.vec3f(0.36, 0.3, 0.16);
/** Loose grey-brown rock under the bare heights. */
const SCREE = d.vec3f(0.17, 0.15, 0.12);
/**
 * The far land's relief in cells: its slow roll, patches at two finer scales on its slopes, and
 * the strata's ledges on its steep faces, as a share of a band; and how far each stratum's tone
 * strays from the rock's. Each is fixed in the world and the same from every side.
 */
const RELIEF = { roll: 10, patches: 5, grain: 2, ledges: 0.12, tones: 0.12 } as const;
/**
 * Woods far off: their crowns' size, their groves', their stands', how far their edge wanders, how high they
 * stand over the meadow and how much a crown bulges; conifers take over from broadleaf between
 * the heights `conifers` gives.
 */
const CANOPY = { crown: 7, grove: 26, stand: 110, ragged: 60, tall: 3, bulge: 1.5, conifers: [SEA + 140, SEA + 420] } as const;
/** The far land's colour and how far out of its surface it stands, its relief. */
const FarLand = d.struct({ color: d.vec3f, relief: d.f32 });
/** A riser shades as the slope it makes as it narrows from this many pixels tall to one. */
const RISER = 2;
/** The steepest slope relief turns a normal by, and how near edge-on a face shows none. */
const [TILT, EDGE_ON] = [0.6, 0.05];

/**
 * A rectangle: the column of its least corner; then its shape, its two sizes less one in 12 bits
 * each and its direction; then its shade, the occlusion of its four corners in 8 bits, its
 * dryness in 3, its kind in 5, its region in 4, whether it is the
 * land's own top, and its least corner's height in 11.
 */
const Face = d.struct({ x: d.i32, z: d.i32, shape: d.u32, shade: d.u32 });
const SIZE_MASK = 0xfff;
const DIRECTION_SHIFT = 24;
const DRY_AT = 8;
export const KIND_AT = 11;
const REGION_AT = 16;
export const HEIGHT_AT = 21;
/** A region's draw, and how many faces it lost to its capacity when last listed. */
const Draw = d.struct({
  vertexCount: d.atomic(d.u32),
  instanceCount: d.u32,
  firstVertex: d.u32,
  firstInstance: d.u32,
  lost: d.atomic(d.u32),
});
const DRAW = d.sizeOf(Draw);

export const AXES = tgpu.const(d.arrayOf(d.vec3i, 3), [d.vec3i(1, 0, 0), d.vec3i(0, 1, 0), d.vec3i(0, 0, 1)]);
/** Occlusion of a face whose corners are all open. */
const OPEN = 0xff;
/** A face's shade has this bit when it is the land's own top, which shades from its cell's look. */
const GROUND = 1 << 20;
/** How much of burnt ground its bare trunks and their shadows darken from afar, where they stand thickest. */
const TRUNKS = 0.8;
/**
 * A leaf face's corner bits say where it sits in its crown instead: the leaf cells under it and
 * over it, 0 to 7 each.
 */
const crownBits = (under: number, over: number) => {
  'use gpu';
  return d.u32(std.min(under, 7)) | (d.u32(std.min(over, 7)) << 3);
};
/** How much light a crown lets through towards the eye against a low sun. */
const GLOW = 0.7;
/** The leaves' treatments, which `Where.leaves` picks: a temporary switch. */
export const LEAVES = ['leaves', 'cards', 'clumps', 'dabs', 'quiet', 'today', 'sprays'] as const;
export const [BOTH, CARDS, CLUMPS, DABS, QUIET, TODAY, SPRAYS] = [0, 1, 2, 3, 4, 5, 6];
/** Sprays of leaves stand on the crowns' faces this near the eye, shrinking into them over the last `SPRAYED[1]`. */
export const SPRAYED = [32, 8] as const;
/** Under both, sprays stand this near and shrink over the last `CROSSED[1]` as the cards grow over it. */
export const CROSSED = [22, 10] as const;
/** How near sprays stand under `treatment`, and the last stretch they shrink over. */
export const sprayedUnder = (treatment: number) => {
  'use gpu';
  return std.select(d.vec2f(SPRAYED[0], SPRAYED[1]), d.vec2f(CROSSED[0], CROSSED[1]), treatment === BOTH);
};
/** Cards stand on a broadleaf crown's cells this near the eye, shrinking into their cell over the last `CARDED[1]`. */
export const CARDED = [44, 10] as const;
/** How far, in cells, a face under sprays sinks into its crown, and how dark it turns there: the crown's shade. */
const [SINK, CORE] = [0.33, 0.35];
/** Whether a face of `kind` in `region` carries sprays under treatment `treatment`: a broadleaf's in the volume. */
export const sprayable = (treatment: number, region: number, kind: number) => {
  'use gpu';
  return (treatment === SPRAYS || treatment === BOTH) && region === 0 && leafy(kind) && kind !== Kind.fir;
};
/**
 * The painted leaves: cycles a cell, the pattern's values under which a gap shows
 * and over which a tip, and the mean of its three tones.
 */
const [LEAF_GRAIN, LEAF_GAP, LEAF_TIP, LEAF_MEAN] = [7, -0.12, 0.15, 0.91];
/**
 * Over this many of its cells before a level starts to fade into the next, its land's look turns
 * to the coarser level's, so the two trade pixels that look alike.
 */
const PARENT = 24;

/** A face's direction from its shape, and its region from its corner's shade. */
export const directionOf = (shape: number) => {
  'use gpu';
  return (shape >>> DIRECTION_SHIFT) & 7;
};
const regionOf = (shade: number) => {
  'use gpu';
  return (shade >>> REGION_AT) & 0xf;
};
/** The region whose part of the list holds slot `index`. */
const regionAt = (index: number) => {
  'use gpu';
  let region = d.u32(0);
  for (let next = d.u32(1); next < REGIONS; next++) {
    if (index >= STARTS_AT.$[next]) region = next;
  }
  return region;
};
/** A place on a face's pattern turned and stretched for its second reading, which never lines up with the cells. */
const rotated = (uv: d.v2f) => {
  'use gpu';
  return d.vec2f(uv.x * 0.8 - uv.y * 0.6, uv.x * 0.6 + uv.y * 0.8);
};
/** Noise at a place, weighted by how much of it survives the pixel, and not sampled where none does. */
const keptNoise = (at: d.v2f, weight: number) => {
  'use gpu';
  if (weight <= 0) return d.f32(0);
  return perlin2d.sample(at) * weight;
};
/** A column's dryness as a face's shade holds it. */
const dryBits = (column: number) => {
  'use gpu';
  return ((column >>> DRY_SHIFT) & DRY_MASK) << DRY_AT;
};

/** A direction's axis: x, y or z. Even directions face along it, odd ones against it. */
const axisOf = tgpu.fn([d.u32], d.u32)((direction) => {
  'use gpu';
  return direction >>> 1;
});

/** The unit step a direction faces along. */
export const towards = tgpu.fn([d.u32], d.vec3i)((direction) => {
  'use gpu';
  return AXES.$[direction >>> 1] * (1 - 2 * d.i32(direction & 1));
});

/** The axes a face's two sides run along, turning anticlockwise seen from outside. */
export const sidesOf = tgpu.fn([d.u32], d.vec2u)((direction) => {
  'use gpu';
  const against = direction & 1;
  return d.vec2u((axisOf(direction) + 1 + against) % 3, (axisOf(direction) + 2 - against) % 3);
});

/** Where a rectangle's vertex lies along its two sides, from 0 to 1: six vertices, two triangles. */
export const cornerOf = tgpu.fn([d.u32], d.vec2f)((vertex) => {
  'use gpu';
  const corner = vertex % 6;
  return d.vec2f(d.f32((d.u32(0x32) >>> corner) & 1), d.f32((d.u32(0x2c) >>> corner) & 1));
});

/** Occlusion of a corner from the cells beside it: 0 in a closed corner to 3 in the open. */
const cornerShade = tgpu.fn([d.bool, d.bool, d.bool], d.u32)((a, b, diagonal) => {
  'use gpu';
  if (a && b) return d.u32(0);
  return 3 - d.u32(a) - d.u32(b) - d.u32(diagonal);
});

/** A side face's corner shades, from its foot's two to its top's, in the order its sides run. */
const sideShade = tgpu.fn([d.u32, d.u32, d.u32, d.u32, d.bool], d.u32)((footBefore, footAfter, topBefore, topAfter, upright) => {
  'use gpu';
  return std.select(
    footBefore | (footAfter << 2) | (topBefore << 4) | (topAfter << 6),
    footBefore | (topBefore << 2) | (footAfter << 4) | (topAfter << 6),
    upright,
  );
});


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
 * What the faces show: `levels` 1 tints each level its own colour, 2 and 3 fill the bands between
 * levels with the finer or the coarser alone; `frame` counts the frames TAA blends; `drawn` is
 * the size of the picture drawn, in pixels, and `resolved` its width over the picture TAA
 * resolves, which turns a drawn pixel's measures into a shown one's; and a depth lies
 * `depths.y / (depths.x - depth)` ahead of the eye, from the projection's near and far planes on
 * the CPU, which keeps the far land's distance as exact as its depth.
 */
export const Shown = d.struct({ levels: d.u32, frame: d.u32, drawn: d.vec2f, depths: d.vec2f, resolved: d.f32 });

const Corner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /**
   * The point from the eye. Its change across a pixel keeps its precision where the world
   * position, thousands of cells out, changes by only a few steps of a float.
   */
  near: d.vec3f,
  /** Where the pixel lies between the face's corners, in cells from its first. */
  across: d.vec2f,
  /** How far the pixel lies under the top of a ring's side. */
  below: d.f32,
  shape: d.u32,
  /** The face's shade, then its region. */
  shade: d.u32,
});
const Seen = d.struct({ color: d.vec4f });
const Box = d.struct({ low: d.vec3f, extent: d.vec3f, cell: d.f32 });
/** The groups of the rings' faces in view: those clear of the fades, and those in them. */
const [CLEAR, FADES] = [0, 1];
/**
 * Layers of patterns: one for each kind up to bark, the grass side in place of air, then the
 * trunk's ends. Ash and clay borrow stone's and sand's.
 */
export const PATTERNS = Kind.bark + 2;
const SIDES = Kind.bark + 1;
const PLAIN = Array.from({ length: PATTERNS }, () => ({ width: 1, height: 1, pixels: new Uint8Array([128, 0, 0, 255]) }));

/**
 * Creates the terrain's faces: kernels that list every exposed rectangle of the volume and of
 * each level's ring, with the occlusion of its corners, and the drawing that pulls its vertices
 * from the list.
 */
export function create(
  root: TgpuRoot,
  terrain: Terrain,
  shown: TgpuUniform<typeof Shown>,
  /**
   * The eye the rings are drawn for, which keeps only the faces it may see and places the land
   * in every pass, the sun's shadow too, as it sees it.
   */
  eye: cameras.CameraBase,
  /** The depth target the fading land's nearest depth is laid into, as it stands now. */
  nearest: Parameters<typeof Nearest.bind>[0]['nearest'],
  /** The faces' patterns, `PATTERNS` layers of `public/blocks.png`. Default plain. */
  blocks: readonly images.Picture[] = PLAIN,
) {
  // The leaf tile rides as one more layer, after the patterns
  const LEAF_LAYER = blocks.length;
  const texture = images.array(root, [...blocks, blocks === PLAIN ? PLAIN[0]! : leafTile()], { color: 'linear', mips: blocks !== PLAIN });
  const patterns = texture.createView(d.texture2dArray(d.f32));
  const smooth = images.sampler(root, { anisotropy: 8 });
  const laid = Nearest.bind({ nearest }, { unshared: 'The fades read the nearest depth: give their passes `shared: { nearest: faces.nearest }`.' });
  const list = root.createBuffer(d.arrayOf(Face, LISTED)).$usage('storage');
  const draws = root.createBuffer(d.arrayOf(Draw, REGIONS)).$usage('storage', 'indirect');
  const stale = root.createUniform(d.u32);
  /** The regions drawn, a bit each: a ring the eye stands too high over to see is left out. */
  const drawn = root.createUniform(d.u32, (1 << REGIONS) - 1);
  let drawnNow = (1 << REGIONS) - 1;
  const counted = readback.create(root, draws, {
    bytes: true,
    // The bytes are mapped only for this call
    decode: (bytes) => new Uint32Array(bytes.slice(0)),
  });
  const faces = list.as('mutable');
  const counts = draws.as('mutable');
  const listed = list.as('readonly');
  const map = terrain.maps.as('readonly');
  const looked = terrain.looks.as('readonly');
  const { where, voxelAt, shelterAt } = terrain;

  const emit = tgpu.fn([d.u32, d.vec3i, d.u32, d.vec2i, d.u32, d.u32])((region, corner, direction, size, kind, shade) => {
    'use gpu';
    const slot = std.intdiv(std.atomicAdd(counts.$[region].vertexCount, 6), 6);
    if (slot >= CAPACITIES_AT.$[region]) {
      std.atomicSub(counts.$[region].vertexCount, 6);
      std.atomicAdd(counts.$[region].lost, 1);
      return;
    }
    const sizes = d.vec2u(size - 1);
    faces.$[STARTS_AT.$[region] + slot] = Face({
      x: corner.x,
      z: corner.z,
      shape: sizes.x | (sizes.y << 12) | (direction << DIRECTION_SHIFT),
      shade: shade | (kind << KIND_AT) | (region << REGION_AT) | (d.u32(corner.y) << HEIGHT_AT),
    });
  });

  /** Lists the faces of a box that `sides` names, a bit per direction. */
  const box = tgpu.fn([d.u32, d.vec3i, d.vec3i, d.u32, d.u32, d.u32])((region, low, size, sides, kind, shade) => {
    'use gpu';
    for (let direction = d.u32(0); direction < 6; direction++) {
      if (((sides >>> direction) & 1) === 0) continue;
      const axis = axisOf(direction);
      const along = sidesOf(direction);
      const lift = std.select(size[axis], d.i32(0), (direction & 1) === 1);
      const across = d.vec2i(size[along.x], size[along.y]);
      emit(region, low + AXES.$[axis] * lift, direction, across, kind, shade);
    }
  });

  const columnAt = tgpu.fn([d.u32, d.vec2i], d.u32)((level, cell) => {
    'use gpu';
    const held = std.clamp(cell, d.vec2i(), d.vec2i(SPAN - 1));
    return map.$[(level * SPAN + d.u32(held.y)) * SPAN + d.u32(held.x)];
  });

  /** The height of the coarser level's block at a corner of one of `level`'s cells. */
  const coarserAt = (level: number, at: d.v2i) => {
    'use gpu';
    const coarser = level + 1;
    return heightOf(columnAt(d.u32(coarser), std.bitShiftRight(at - where.$.levels[coarser].xy, d.vec2u(d.u32(coarser)))));
  };

  /**
   * The corner shade, from 0 to 1, that the coarser level's block over `middle` gives the point
   * `at` of its face facing `direction`, as `listRings` shades that block's faces.
   */
  const coarserShadeAt = (level: number, direction: number, middle: d.v2f, at: d.v3f) => {
    'use gpu';
    const coarser = d.u32(level + 1);
    const spacing = d.f32(d.i32(1) << coarser);
    const origin = where.$.levels[coarser].xy;
    const cell = std.bitShiftRight(d.vec2i(std.floor(middle)) - origin, d.vec2u(coarser));
    const local = std.saturate((at.xz - d.vec2f(origin + cell * d.i32(spacing))) / spacing);
    const top = heightOf(columnAt(coarser, cell));
    if (direction === 2) {
      const lowX = heightOf(columnAt(coarser, cell + d.vec2i(-1, 0))) > top;
      const highX = heightOf(columnAt(coarser, cell + d.vec2i(1, 0))) > top;
      const lowZ = heightOf(columnAt(coarser, cell + d.vec2i(0, -1))) > top;
      const highZ = heightOf(columnAt(coarser, cell + d.vec2i(0, 1))) > top;
      const near = std.mix(d.f32(cornerShade(lowZ, lowX, heightOf(columnAt(coarser, cell + d.vec2i(-1, -1))) > top)), d.f32(cornerShade(lowZ, highX, heightOf(columnAt(coarser, cell + d.vec2i(1, -1))) > top)), local.x);
      const far = std.mix(d.f32(cornerShade(highZ, lowX, heightOf(columnAt(coarser, cell + d.vec2i(-1, 1))) > top)), d.f32(cornerShade(highZ, highX, heightOf(columnAt(coarser, cell + d.vec2i(1, 1))) > top)), local.x);
      return std.mix(near, far, local.y) / 3;
    }
    const out = towards(direction).xz;
    const turn = std.abs(out.yx);
    const foot = heightOf(columnAt(coarser, cell + out));
    if (foot >= top) return d.f32(1);
    const before = heightOf(columnAt(coarser, cell + out - turn));
    const after = heightOf(columnAt(coarser, cell + out + turn));
    const along = std.dot(local, d.vec2f(turn));
    const up = std.saturate((at.y - d.f32(foot)) / std.min(d.f32(top - foot), spacing));
    const low = std.mix(d.f32(cornerShade(before > foot, true, before > foot - 1)), d.f32(cornerShade(after > foot, true, after > foot - 1)), along);
    const high = std.mix(d.f32(cornerShade(before >= top, false, before > top)), d.f32(cornerShade(after >= top, false, after > top)), along);
    return std.mix(low, high, up) / 3;
  };

  /**
   * Whether a cell of the volume is filled, from its corner and floor, or one just beside, over or
   * under it, as level 0's columns say.
   */
  const solidAt = tgpu.fn([d.vec3i], d.bool)((p) => {
    'use gpu';
    const y = p.y + where.$.floor;
    if (y < 0) return true;
    if (std.any(std.lt(p, d.vec3i())) || std.any(std.ge(p, d.vec3i(VOLUME, STOREYS, VOLUME)))) {
      return y < heightOf(columnAt(0, p.xz + MARGIN));
    }
    return voxelAt(p) !== 0;
  });

  const listVolume = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8, 4],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME || id.z >= STOREYS) return;
      const p = d.vec3i(d.i32(id.x), d.i32(id.z), d.i32(id.y));
      const kind = voxelAt(p);
      if (kind === 0) return;
      const volume = where.$.levels[0].xy + MARGIN;
      const corner = d.vec3i(volume.x, where.$.floor, volume.y);
      const column = columnAt(0, p.xz + MARGIN);
      const dry = dryBits(column);
      // A leaf's faces carry its place in the crown: the leaves under and over it
      let crowned = d.u32(OPEN);
      if (leafy(kind)) {
        let under = d.i32(0);
        for (let n = 1; n <= 7; n++) {
          if (p.y - n < 0 || !leafy(voxelAt(p - d.vec3i(0, n, 0)))) break;
          under = n;
        }
        let over = d.i32(0);
        for (let n = 1; n <= 7; n++) {
          if (p.y + n >= STOREYS || !leafy(voxelAt(p + d.vec3i(0, n, 0)))) break;
          over = n;
        }
        crowned = crownBits(under, over);
      }
      for (let direction = d.u32(0); direction < 6; direction++) {
        const axis = axisOf(direction);
        const front = p + towards(direction);
        if (solidAt(front)) continue;
        const along = sidesOf(direction);
        const u = AXES.$[along.x];
        const v = AXES.$[along.y];
        const lowU = solidAt(front - u);
        const highU = solidAt(front + u);
        const lowV = solidAt(front - v);
        const highV = solidAt(front + v);
        const occlusion =
          cornerShade(lowU, lowV, solidAt(front - u - v)) |
          (cornerShade(highU, lowV, solidAt(front + u - v)) << 2) |
          (cornerShade(lowU, highV, solidAt(front - u + v)) << 4) |
          (cornerShade(highU, highV, solidAt(front + u + v)) << 6);
        const least = corner + p + AXES.$[axis] * d.i32(1 - (direction & 1));
        // Leaves shade as the rings' crowns do, so a tree looks the same in either
        const ground = direction === 2 && corner.y + p.y + 1 === heightOf(column) && kind === kindOf(column);
        emit(0, least, direction, d.vec2i(1), kind, std.select(occlusion, crowned, leafy(kind)) | dry | std.select(d.u32(0), d.u32(GROUND), ground));
      }
    }),
  });

  const listRings = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      const level = id.z;
      if (id.x >= SPAN || id.y >= SPAN || level >= LEVELS) return;
      if (((stale.$ >>> (level + 1)) & 1) === 0) return;
      const cell = d.vec2i(id.xy);

      const region = level + 1;
      const spacing = d.i32(1) << level;
      const column = columnAt(level, cell);
      const top = heightOf(column);
      const kind = kindOf(column);
      const at = where.$.levels[level].xy + cell * spacing;
      const low = d.vec3i(at.x, top, at.y);
      const dry = dryBits(column);

      // The heights around the cell, by x then z, its own in the middle
      const around = d.arrayOf(d.i32, 9)();
      for (let n = 0; n < 9; n++) {
        around[n] = heightOf(columnAt(level, cell + d.vec2i(n % 3, std.intdiv(n, 3)) - 1));
      }
      const occlusion =
        cornerShade(around[1] > top, around[3] > top, around[0] > top) |
        (cornerShade(around[7] > top, around[3] > top, around[6] > top) << 2) |
        (cornerShade(around[1] > top, around[5] > top, around[2] > top) << 4) |
        (cornerShade(around[7] > top, around[5] > top, around[8] > top) << 6);
      emit(region, low, 2, d.vec2i(spacing), kind, occlusion | dry | GROUND);

      for (let side = d.u32(0); side < 4; side++) {
        const direction = side + (side & 2);
        const out = towards(direction).xz;
        const beside = cell + out;
        const lift = out * spacing * d.i32(1 - (direction & 1));
        const base = d.vec3i(at.x + lift.x, 0, at.y + lift.y);
        const upright = sidesOf(direction).x === 1;
        // At the map's edge a skirt drops under the side to the bottom, apart from it, so the
        // side shades as any other
        const outer = std.any(std.lt(beside, d.vec2i())) || std.any(std.ge(beside, d.vec2i(SPAN)));
        const foot = std.min(around[out.x + 1 + (out.y + 1) * 3], top);
        if (outer && foot > 0) {
          emit(region, base, direction, std.select(d.vec2i(spacing, foot), d.vec2i(foot, spacing), upright), kind, d.u32(OPEN) | dry);
        }
        if (foot >= top) {
          // Where the coarser level's blocks step down and this level's do not, a side a cell
          // high hides against the block in front, and grows into the coarser level's wall as the
          // land slides to it
          if (top <= 0 || level >= SMOOTH - 2 || coarserAt(level, at) <= coarserAt(level, at + out * spacing)) continue;
          emit(region, d.vec3i(base.x, top - 1, base.z), direction, std.select(d.vec2i(spacing, 1), d.vec2i(1, spacing), upright), kind, d.u32(OPEN) | dry);
          continue;
        }

        // The columns in front to either side shade the face's corners, as cells would
        const turn = std.abs(out.yx);
        const before = around[out.x - turn.x + 1 + (out.y - turn.y + 1) * 3];
        const after = around[out.x + turn.x + 1 + (out.y + turn.y + 1) * 3];
        const footBefore = cornerShade(before > foot, true, before > foot - 1);
        const footAfter = cornerShade(after > foot, true, after > foot - 1);
        const topBefore = cornerShade(before >= top, false, before > top);
        const topAfter = cornerShade(after >= top, false, after > top);
        const size = std.select(d.vec2i(spacing, top - foot), d.vec2i(top - foot, spacing), upright);
        emit(region, d.vec3i(base.x, foot, base.z), direction, size, kind, sideShade(footBefore, footAfter, topBefore, topAfter, upright) | dry);
      }

      const tree = treeOf(column);
      if (tree.tall > 0) {
        let foot = low + d.vec3i(tree.offset.x + trunkBase(spacing), tree.rise, tree.offset.y + trunkBase(spacing));
        if (spacing === GROVE) foot = low + d.vec3i(tree.offset.x * 2 + 1, tree.rise, tree.offset.y * 2 + 1);
        // The crowns of `land.treeAt` in a few boxes each, on a trunk that reaches down to the
        // cell's top where the cell lies under the tree's own column
        const tall = tree.tall;
        const leaf = tree.leaf;
        const sunk = std.max(tree.rise, 0);
        const trunk = d.vec3i(foot.x, top + std.min(tree.rise, 0), foot.z);
        // A tree on burnt ground stands bare, its trunk alone
        const bare = kind === Kind.ash;
        const bark = std.select(d.u32(Kind.wood), d.u32(Kind.bark), leaf === Kind.birch);
        if (bare) {
          const part = shapeBox(leaf, tall, turnOf(foot.xz), 0);
          box(region, trunk, part.size + d.vec3i(0, sunk, 0), 0x33, bark, 0xaa);
        } else if (spacing < GROVE) {
          // The tree's shape, box for box as the volume grows it
          const turn = turnOf(foot.xz);
          // The crown's height, for each box's place in it
          let crownLow = d.i32(64);
          let crownHigh = d.i32(-64);
          for (let n = d.u32(1); n < SHAPE_BOXES; n++) {
            const part = shapeBox(leaf, tall, turn, n);
            if (part.size.y <= 0) continue;
            crownLow = std.min(crownLow, part.low.y);
            crownHigh = std.max(crownHigh, part.low.y + part.size.y);
          }
          for (let n = d.u32(0); n < SHAPE_BOXES; n++) {
            const part = shapeBox(leaf, tall, turn, n);
            if (part.size.y <= 0) continue;
            if (n === 0) box(region, trunk, part.size + d.vec3i(0, sunk, 0), 0x33, bark, 0xaa);
            else {
              const placed = crownBits(part.low.y - crownLow, crownHigh - part.low.y - part.size.y);
              box(region, foot + part.low, part.size, 0x3f, leaf, placed);
            }
          }
        } else {
          // A grove's cell holds its tree in two boxes, its trunk under its crown or a fir's two tiers
          const turn = turnOf(foot.xz);
          for (let n = d.u32(0); n < 2; n++) {
            const part = groveBox(leaf, tall, turn, n);
            const trunked = n === 0 && leaf !== Kind.fir;
            const kind = std.select(leaf, bark, trunked);
            const low = std.select(foot + part.low, trunk, trunked);
            const size = part.size + d.vec3i(0, std.select(d.i32(0), sunk, trunked), 0);
            box(region, low, size, std.select(d.u32(0x37), d.u32(0x33), trunked), kind, std.select(crownBits(0, 0), d.u32(0xaa), trunked));
          }
        }
      }
    }),
  });

  /**
   * The height of a far level's land at a corner of its cells that stands at `corner.y`: the mean
   * of the cells around the corner that rise or fall gently from there, so gentle slopes join into
   * one surface while a cliff keeps its edge and wall.
   */
  const cornerHeight = (level: number, corner: d.v3f) => {
    'use gpu';
    const spacing = d.i32(1) << d.u32(level);
    const cell = std.bitShiftRight(d.vec2i(std.round(corner.xz)) - where.$.levels[level].xy, d.vec2u(d.u32(level)));
    let sum = d.f32(0);
    let count = d.f32(0);
    for (let n = 0; n < 4; n++) {
      const height = d.f32(heightOf(columnAt(d.u32(level), cell - d.vec2i(n & 1, n >> 1))));
      if (std.abs(height - corner.y) <= std.select(GENTLE, FLANKS, level >= 4) * d.f32(spacing)) {
        sum += height;
        count += 1;
      }
    }
    return std.select(corner.y, sum / count, count > 0);
  };

  /**
   * A level's surface at `xz`, as its corners there stand at about `y`: blended from the four
   * corners around it, so the finer level can turn into it before it fades.
   */
  const surfaceOver = (level: number, xz: d.v2f, y: number) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const origin = d.vec2f(where.$.levels[level].xy);
    const p = (xz - origin) / spacing;
    const first = origin + std.floor(p) * spacing;
    const t = p - std.floor(p);
    const near = std.mix(cornerHeight(level, d.vec3f(first.x, y, first.y)), cornerHeight(level, d.vec3f(first.x + spacing, y, first.y)), t.x);
    const far = std.mix(cornerHeight(level, d.vec3f(first.x, y, first.y + spacing)), cornerHeight(level, d.vec3f(first.x + spacing, y, first.y + spacing)), t.x);
    return std.mix(near, far, t.y);
  };

  /** The height of `level`'s block under `xz`. */
  const blockUnder = (level: number, xz: d.v2f) => {
    'use gpu';
    const cell = std.bitShiftRight(d.vec2i(std.floor(xz)) - where.$.levels[level].xy, d.vec2u(d.u32(level)));
    return d.f32(heightOf(columnAt(d.u32(level), cell)));
  };
  /**
   * The height `level`'s block of `height` under `xz` slides to as it fades to the coarser block's
   * by `morph`, climbing at most `TURNS` of its cells, as the culling allows.
   */
  const slidFrom = (level: number, xz: d.v2f, height: number, morph: number) => {
    'use gpu';
    const most = d.f32(d.i32(1) << d.u32(level)) * TURNS;
    return height + morph * std.clamp(blockUnder(level + 1, xz) - height, -most, most);
  };

  /** How far from the eye a point lies for the levels. */
  const reachFrom = (point: d.v3f) => {
    'use gpu';
    return levelReach(std.abs(point - cameras.current.$.position));
  };
  /** How far from the eye a point lies for the volume's hand-over, the largest of its three ways. */
  const handReachFrom = (point: d.v3f) => {
    'use gpu';
    const off = std.abs(point - cameras.current.$.position);
    return std.max(std.max(off.x, off.z), off.y);
  };
  /** How far a ring at `reach` has faded out to the coarser level, the last ring apart. */
  const fadedOf = (region: number, reach: number) => {
    'use gpu';
    return fadeOf(std.max(d.i32(region) - 1, 0), reach) * std.select(d.f32(0), d.f32(1), region > 0 && region < REGIONS - 1);
  };
  /** How far a region's land at `reach` from the eye has turned from blocks to one surface: the last region of blocks turns over the cells before it fades. */
  const smoothedIn = (region: number, reach: number) => {
    'use gpu';
    const cell = d.f32(d.u32(1) << d.u32(std.max(d.i32(region) - 1, 0)));
    const turning = std.saturate((reach / cell - FADE + PARENT) / PARENT) * std.select(d.f32(0), d.f32(1), region === SMOOTH - 1);
    return std.select(turning, d.f32(1), region >= SMOOTH);
  };

  /** A face's two sizes, from its shape. */
  const sizeOf = (shape: number) => {
    'use gpu';
    return d.vec2i(d.i32(shape & SIZE_MASK), d.i32((shape >>> 12) & SIZE_MASK)) + 1;
  };
  /** How far a face reaches up, from its shape: its height for a side, nothing for a top or bottom. */
  const upOf = (shape: number) => {
    'use gpu';
    const along = sidesOf(directionOf(shape));
    const size = sizeOf(shape);
    return std.select(std.select(d.i32(0), size.y, along.y === 1), size.x, along.x === 1);
  };

  /** The corner `uv` of face `index` in the list, from 0 to 1 along each of its sides. */
  const cornerAt = (index: number, uv: d.v2f) => {
    'use gpu';
    const face = listed.$[index];
    const size = d.vec2f(sizeOf(face.shape));
    const direction = directionOf(face.shape);
    const along = sidesOf(direction);
    let world =
      d.vec3f(d.f32(face.x), d.f32(face.shade >>> HEIGHT_AT), d.f32(face.z)) +
      d.vec3f(AXES.$[along.x]) * (uv.x * size.x) +
      d.vec3f(AXES.$[along.y]) * (uv.y * size.y);
    const region = regionOf(face.shade);
    const cell = d.f32(d.u32(1) << d.u32(std.max(d.i32(region) - 1, 0)));
    // Up a ring's side, how far each corner lies under its top
    const tall = std.select(size.y, size.x, along.x === 1);
    const up = std.select(uv.y, uv.x, along.x === 1);
    const side = region > 0 && axisOf(direction) !== 1;
    // From the eye in every pass, so the sun's shadow casts the land as the eye sees it
    const reach = levelReach(std.abs(world - eye.uniform.$.position));
    const smoothed = smoothedIn(region, reach);
    if (smoothed > 0 && world.y > 0) {
      world.y = std.mix(world.y, cornerHeight(d.i32(region) - 1, world), smoothed);
      // Before the level fades, its land turns into the coarser level's, so the two it dithers
      // between stand alike
      const morph = std.saturate((reach / cell - FADE + PARENT) / PARENT) * std.select(d.f32(0), d.f32(1), region < REGIONS - 1);
      if (morph > 0) world.y = std.mix(world.y, surfaceOver(d.i32(region), world.xz, world.y), morph);
    } else if (region > 0 && region < SMOOTH - 1 && world.y > 0 && fadedOf(region, reach) > 0) {
      // As a level of blocks fades, each block's top slides to the coarser block's under it and a
      // side's foot to the one in front, so the walls follow and the two levels the dither trades
      // between stand alike; a tree rides on the block under it
      const kind = (face.shade >>> KIND_AT) & 0x1f;
      const tree = leafy(kind) || kind === Kind.wood || kind === Kind.bark;
      const level = d.i32(region) - 1;
      const out = d.vec3f(towards(direction));
      // The middle of the block the face belongs to
      const middle = d.vec3f(d.f32(face.x), 0, d.f32(face.z)) + d.vec3f(AXES.$[along.x]) * (size.x * 0.5) + d.vec3f(AXES.$[along.y]) * (size.y * 0.5) - out * 0.5;
      const morph = fadedOf(region, reach);
      const own = blockUnder(level, middle.xz);
      const slid = slidFrom(level, middle.xz, own, morph);
      if (side && !tree) {
        // Up the wall from the top of the block in front to its own. A wall whose block slides
        // under the one in front folds flat on that block's top rather than turning inside out
        const front = blockUnder(level, middle.xz + out.xz);
        const ahead = slidFrom(level, middle.xz + out.xz, front, morph);
        const rise = std.select(up, std.saturate((world.y - front) / (own - front)), own > front);
        world.y = std.max(std.mix(ahead, slid, rise), ahead);
      } else {
        world.y += slid - own;
      }
    }
    return Corner({
      position: cameras.current.$.viewProjection * d.vec4f(world, 1),
      world,
      near: world - cameras.current.$.position,
      // Corners shade a cell's width of the face, so a tall side darkens only at its foot
      across: (uv * size) / std.min(size, d.vec2f(cell)),
      below: std.select(d.f32(0), tall * (1 - up), side),
      shape: face.shape,
      shade: face.shade,
    });
  };
  const at = (vertexIndex: number, _instanceIndex: number) => {
    'use gpu';
    return cornerAt(std.intdiv(vertexIndex, 6), cornerOf(vertexIndex));
  };

  /** A ring's face's box: its low corner, how far it reaches along each axis, and its cell. */
  const boxOf = (index: number) => {
    'use gpu';
    const face = listed.$[index];
    const size = d.vec2f(sizeOf(face.shape));
    const along = sidesOf(directionOf(face.shape));
    const low = d.vec3f(d.f32(face.x), d.f32(face.shade >>> HEIGHT_AT), d.f32(face.z));
    const extent = d.vec3f(AXES.$[along.x]) * size.x + d.vec3f(AXES.$[along.y]) * size.y;
    return Box({ low, extent, cell: d.f32(d.u32(1) << (regionOf(face.shade) - 1)) });
  };
  /**
   * How far a ring's face lies from the eye, as high and as low as its corners may turn: its
   * nearest and farthest for the levels, then its nearest and farthest by the largest of its three ways.
   */
  const reachesOf = (box: d.Infer<typeof Box>) => {
    'use gpu';
    const eye = cameras.current.$.position;
    const turns = d.vec3f(0, box.cell * TURNS, 0);
    const low = box.low - turns;
    const high = box.low + box.extent + turns;
    const nearest = std.max(std.max(low - eye, eye - high), d.vec3f());
    const farthest = std.max(std.abs(low - eye), std.abs(high - eye));
    return d.vec4f(levelReach(nearest), levelReach(farthest), std.max(std.max(nearest.x, nearest.z), nearest.y), std.max(std.max(farthest.x, farthest.z), farthest.y));
  };
  /**
   * Whether a ring's face is listed this frame: it holds a face, and the face may show to the eye.
   * One wholly past where its level has faded out, wholly where the finer level or the volume
   * stands alone, or wholly out of view, as far as its land may turn towards smoother and coarser
   * land, is not.
   */
  const listedInView = (i: number) => {
    'use gpu';
    const index = STARTS[1]! + i;
    const region = regionAt(index);
    if (((drawn.$ >>> region) & 1) === 0) return false;
    if ((index - STARTS_AT.$[region]) * 6 >= std.atomicLoad(counts.$[region].vertexCount)) return false;
    const box = boxOf(index);
    const reach = reachesOf(box);
    if (region < REGIONS - 1 && reach.x >= (FADE + FADING) * box.cell) return false;
    if (std.select(reach.y * 2 <= FADE * box.cell, reach.w <= HANDOVER[0], region === 1)) return false;
    return cameras.sees(cameras.current.$, box.low + box.extent * 0.5, std.length(box.extent) * 0.5 + box.cell * TURNS);
  };
  /**
   * Whether any of a ring's face lies where its level fades: out towards the coarser level, or in
   * from the finer one or the volume. Those faces dither; the rest keep early depth tests.
   */
  const fadingOf = (i: number) => {
    'use gpu';
    const index = STARTS[1]! + i;
    const region = regionOf(listed.$[index].shade);
    const box = boxOf(index);
    const reach = reachesOf(box);
    const fadesOut = region < REGIONS - 1 && reach.y > FADE * box.cell;
    const comesIn = std.select(reach.x * 2 < (FADE + FADING) * box.cell, reach.z < HANDOVER[1], region === 1);
    return std.select(d.u32(CLEAR), d.u32(FADES), fadesOut || comesIn);
  };
  /**
   * The rings' faces the eye may see, listed again every frame by whether they fade: placing a
   * corner reads the land around it, and most of each ring lies out of view.
   */
  const inView = liveLists.create(root, {
    capacity: LISTED - STARTS[1]!,
    alive: tgpu.fn([d.u32], d.bool)(listedInView).pipe(eye.inject()),
    group: tgpu.fn([d.u32], d.u32)(fadingOf).pipe(eye.inject()),
    draws: [{ vertexCount: 4 }, { vertexCount: 4 }],
    label: 'rings in view',
  });
  /** The corners of a ring's face in view, one face to an instance, as a strip of two triangles. */
  const stripOf = (vertexIndex: number) => {
    'use gpu';
    return d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1));
  };
  const clearAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    return cornerAt(STARTS[1]! + inView.slot(CLEAR, instanceIndex), stripOf(vertexIndex));
  };
  const fadingAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corner = cornerAt(STARTS[1]! + inView.slot(FADES, instanceIndex), stripOf(vertexIndex));
    corner.position.z *= 1 - d.f32(regionOf(corner.shade)) * PUSH;
    return corner;
  };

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

  /** The look of a level's cell. */
  const lookIn = (level: number, cell: d.v2i) => {
    'use gpu';
    const held = std.clamp(cell, d.vec2i(), d.vec2i(SPAN - 1));
    return unpackLook(looked.$[(d.u32(level) * SPAN + d.u32(held.y)) * SPAN + d.u32(held.x)]);
  };
  /** The look of the cell of a level a point lies over. */
  const lookAt = (level: number, xz: d.v2f) => {
    'use gpu';
    return lookIn(level, d.vec2i(std.floor((xz - d.vec2f(where.$.levels[level].xy)) / d.f32(d.i32(1) << d.u32(level)))));
  };
  /** The look of a level at a point, blended from the four cells around it, so it has no edges. */
  const lookOver = (level: number, xz: d.v2f) => {
    'use gpu';
    const p = (xz - d.vec2f(where.$.levels[level].xy)) / d.f32(d.i32(1) << d.u32(level)) - 0.5;
    const cell = d.vec2i(std.floor(p));
    const t = p - std.floor(p);
    const near = mixLooks(lookIn(level, cell), lookIn(level, cell + d.vec2i(1, 0)), t.x);
    const far = mixLooks(lookIn(level, cell + d.vec2i(0, 1)), lookIn(level, cell + d.vec2i(1, 1)), t.x);
    return mixLooks(near, far, t.y);
  };
  /** A level's look at a point: its cell's, blending into the edgeless one by `smoothing`. */
  const lookSmoothed = (level: number, xz: d.v2f, smoothing: number) => {
    'use gpu';
    const look = lookAt(level, xz);
    if (smoothing <= 0) return look;
    return mixLooks(look, lookOver(level, xz), smoothing);
  };

  /**
   * The far land at a pixel, from its own height and the slope of the land's edgeless look
   * rather than from its cell, so zones break along the land and not along the cells: patches
   * over its slopes and ledges across its faces, scree under the bare heights, rock where it
   * stands steep and snow over the line on slopes it holds to. Colour greys with distance.
   * Every pattern lies fixed in the world, round rather than turned to the slope, and fades
   * before it is finer than a few pixels: `footprint` is the cells a pixel spans, `climb` how far
   * the height changes across one, `away` its reach and `cell` its level's spacing. The gullies
   * finer than the level's cells, which its heights leave out, cut its slopes here instead.
   */
  const farLandOf = (look: d.Infer<typeof Look>, kind: number, dry: number, at: d.v3f, footprint: number, climb: number, away: number, cell: number, canopyChange: number) => {
    'use gpu';
    const normal = look.normal;
    const flat = std.max(normal.y, 0.05);
    const slope = std.length(normal.xz) / flat;
    const sunward = std.clamp((2 * normal.z) / flat, -1, 1);
    const steep = std.smoothstep(0.25, 1.2, slope);
    const blur = footprint * 3;
    const roll = keptNoise(at.xz / 150 + 5.3, kept(150, blur));
    const patches = keptNoise(at.xz / 45 + 2.1, kept(45, blur));
    const grain = keptNoise(at.xz / 16 + 9.1, kept(16, blur));
    // Strata of uneven thickness, each a ledge under a cliff over its top and its own tone, fading
    // before a band is thinner than a few pixels; a cliff's edge widens to the height eight pixels
    // climb, so from afar it shades softly rather than as a dark line
    const holding = bareSlopeAt(at.y);
    const bare = std.max(std.smoothstep(0.3, 0.6, (look.rock * STEEP) / holding + grain * 0.1), std.smoothstep(holding * 0.75, holding * 1.1, slope + grain * 0.2));
    const scree = std.smoothstep(ALPINE.bare - 200, ALPINE.bare - 80, at.y + roll * 60) * std.smoothstep(STEEP * SNOW.scree * 0.7, STEEP * SNOW.scree, slope);
    let color = std.mix(look.color, SCREE, scree);
    // Each part below is worked out only where it can show: strata on rock, snow near its line,
    // crowns where woods grow
    let ledge = d.f32(0);
    if (bare > 0) {
      const tread = stratumOf(at.y, at.xz);
      const banded = kept(STRATA.band, climb * 3) * bare;
      const through = std.fract(tread);
      ledge = (std.smoothstep(1 - std.max(0.2, (climb * 8) / STRATA.band), 1, through) - through) * STRATA.band * RELIEF.ledges * banded;
      randf.seed2(d.vec2f(std.floor(tread), 9.3));
      const tone = (randf.sample() - 0.5) * 2 * RELIEF.tones;
      const stone = colorOf(Kind.stone) * alpineToneOf(at.y, tread, climb * 3) * (1 + tone * banded);
      color = std.mix(color, std.select(stone, colorOf(kind), kind === Kind.clay || kind === Kind.ash), bare);
    }
    let snow = d.f32(0);
    if (at.y > SNOW.line - SNOW.aspect - SNOW.ragged - 50) {
      const line = snowLineAt(at.xz, sunward) + 30 * patches;
      const holds = STEEP * SNOW.holds;
      snow = std.smoothstep(line - 10, line + 10, at.y) * (1 - std.smoothstep(holds * 0.8, holds * 1.25, slope + grain * 0.15));
      color = std.mix(color, colorOf(Kind.snow), snow);
    }
    // Woods: crowns a few cells across, lit tops over dark gaps, inside an edge cut per pixel
    // against the land's cover, ragged and fixed in the world, standing a few cells over the
    // meadow so the edge catches the light
    let woods = d.f32(0);
    // Burnt ground's bare trunks, thinner than a pixel from afar, darken it as they and their
    // shadows do near, over the share of it they stand on; soil lies bare only where land burnt or under water
    if (kind === Kind.ash || kind === Kind.soil) color = color * (1 - TRUNKS * look.canopy * std.smoothstep(0.3, 1, footprint));
    else if (look.canopy > 0.04 && bare < 1 && snow < 1) {
      const crowns = keptNoise(at.xz / CANOPY.crown + 4.4, kept(CANOPY.crown, blur));
      const groves = keptNoise(at.xz / CANOPY.grove + 3.3, kept(CANOPY.grove, blur));
      const ragged = keptNoise(at.xz / CANOPY.ragged + 7.2, kept(CANOPY.ragged, blur));
      const cover = std.saturate(look.canopy * 1.6) + 0.3 * ragged + 0.15 * groves + 0.12 * crowns - 0.38;
      // The edge spans what the cover changes across the pixel: the canopy's own change, measured,
      // and each pattern's steepest
      const edge =
        0.005 + 1.6 * canopyChange +
        footprint * (((2 * Math.PI * 0.3) / CANOPY.ragged) * kept(CANOPY.ragged, blur) + ((2 * Math.PI * 0.15) / CANOPY.grove) * kept(CANOPY.grove, blur) + ((2 * Math.PI * 0.12) / CANOPY.crown) * kept(CANOPY.crown, blur));
      const wooded = std.smoothstep(-edge, edge, cover) * (1 - bare) * (1 - snow);
      // Stands of conifer and broadleaf, darker and lighter, with conifers taking over up the slopes
      const stands = keptNoise(at.xz / CANOPY.stand + 8.8, kept(CANOPY.stand, blur));
      const broadleaf = std.saturate(patches + 0.5 + 1.2 * stands - 1.3 * std.smoothstep(CANOPY.conifers[0], CANOPY.conifers[1], at.y + roll * 60));
      const leaves = std.mix(colorOf(Kind.fir), colorOf(Kind.leaf), broadleaf) * (0.85 + 0.4 * stands) * (0.75 + 0.5 * crowns) * (0.65 + 0.75 * groves - 0.35 * std.smoothstep(-0.15, -0.5, groves));
      color = std.mix(color, leaves, wooded);
      woods = wooded * (CANOPY.tall + (crowns + 3 * groves) * CANOPY.bulge);
    }
    // Past a few kilometres every hue fades towards grey before the haze lies over it, so it
    // mutes rather than turns pastel; red rock fades soonest
    const red = std.saturate((color.x - color.y) * 6 - 0.2);
    const grey = d.vec3f(std.dot(color, d.vec3f(0.3, 0.55, 0.15))) * d.vec3f(1.05, 1, 0.94);
    color = std.mix(color, grey, std.max(red * std.smoothstep(1500, 6000, away) * 0.7, std.smoothstep(4000, 12000, away) * 0.6));
    const fall = normal.xz / std.max(std.length(normal.xz), 1e-4);
    // Gullies cut hard into rock, the heights and dry country; on low and wooded hills only the
    // broadest show, faintly. A bump turns with its slope, so each fades while it is still eight
    // pixels long
    let gullies = d.f32(0);
    if (slope > 0.03) {
      const hard = std.max(std.max(bare, std.smoothstep(ALPINE.treeline - 300, ALPINE.treeline, at.y)), dry * 0.8) * (1 - 0.5 * std.saturate(look.canopy * 2));
      let wavelength = d.f32(GULLIES.longest);
      for (let octave = 0; octave < GULLIES.octaves; octave++) {
        const shown = kept(wavelength, footprint * 8) * (1 - kept(wavelength, cell)) * std.select(hard, d.f32(1), octave < 2);
        if (shown > 0) gullies += gulliesAt(at.xz, wavelength, d.vec2f(-fall.y, fall.x)).x * wavelength * shown;
        wavelength *= 0.5;
      }
      gullies *= std.mix(GULLIES.soft, 1, hard);
    }
    const relief =
      roll * RELIEF.roll + (patches * RELIEF.patches + grain * RELIEF.grain) * steep + ledge + woods +
      (gullies * GULLIES.relief * std.smoothstep(0.03, 0.3, slope)) / (1 + GULLIES.damped * slope * slope);
    return FarLand({ color, relief });
  };

  const pixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const direction = directionOf(corner.shape);
    const axis = axisOf(direction);
    const region = regionOf(corner.shade);
    const level = std.max(d.i32(region) - 1, 0);
    const cell = d.f32(d.i32(1) << d.u32(level));
    const at = corner.world;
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
    const parent = std.saturate((reach / cell - FADE + PARENT) / PARENT) * std.select(d.f32(0), d.f32(1), region > 0 && region < REGIONS - 1);
    let smoothing = std.saturate(3 - (cell * (1 + parent)) / footprint) * std.select(handing(handReachFrom(at)), d.f32(1), region > 0);
    smoothing = std.max(smoothing, smoothedIn(region, reach));
    // A step's riser thinner than a pixel or two shades as the slope it makes, or a gentle slope
    // in shade draws its contour lines, shimmering as they come and go
    let kind = (corner.shade >>> KIND_AT) & 0x1f;
    const riser = d.f32(upOf(corner.shape));
    if (riser > 0 && !leafy(kind)) smoothing = std.max(smoothing, std.saturate(RISER - riser / footprint));
    // The cell's look, edgeless as it smooths, turning to the coarser level's before this one fades
    let look = lookSmoothed(level, at.xz, smoothing);
    if (parent > 0) look = mixLooks(look, lookSmoothed(level + 1, at.xz, smoothing), parent);
    const canopyChange = std.fwidth(look.canopy) * resolved;
    const facing = d.vec3f(towards(direction));
    const normal = std.normalize(std.mix(facing, look.normal, smoothing));
    // A ring's side shows what a column holds under its top: soil, then stone
    if (kind < Kind.lamp || kind === Kind.snow) {
      if (corner.below > 4) kind = Kind.stone;
      else if (corner.below > 1 && kind === Kind.grass) kind = Kind.soil;
    }

    // Far off, tops and sides blend into the land they make, and a cliff's tall sides take on
    // the far land's rock, strata and snow; where they take it whole the block's own material is
    // not worked out, nor its pattern once the pattern's bump has faded but for a lamp's glow
    const earthen = kind < Kind.lamp || kind === Kind.snow || kind >= Kind.ash;
    const cliff = std.select(d.f32(0), std.saturate(footprint * 2 - 0.5), axis !== 1 && earthen && !leafy(kind));
    const farShare = std.max(smoothing, cliff);
    const bumping = std.saturate(1.5 - footprint * 6);
    const nearMaterial = farShare < 1;

    // The pattern of a block's face, a cell of it to a world cell; a grass cell's sides and a
    // trunk's ends have patterns of their own
    let uv = d.vec2f(at.x, -at.y);
    if (axis === 0) uv = d.vec2f(at.z, -at.y);
    if (axis === 1) uv = d.vec2f(at.x, at.z);
    let layer = d.i32(kind);
    if (kind === Kind.ash || kind === Kind.glass || kind === Kind.basalt) layer = Kind.stone;
    if (kind === Kind.clay) layer = Kind.sand;
    if (kind === Kind.grass && axis !== 1) layer = 0;
    if (kind === Kind.wood && axis === 1) layer = SIDES;
    // Ground and leaves blend two turned, stretched readings of their pattern, so it never
    // repeats from block to block; turf sides, lamps and bark keep theirs to the cell. The
    // pattern is read with the gradients its place has across the pixel, taken here where every
    // pixel takes them
    const turned = rotated(uv);
    // At the mip bias TAA's resolve asks for, log2(drawn / shown) - 1, as gradients scaled by
    // 2 to that power; it changes little here, since the patterns fade before they shrink
    const across = std.dpdx(uv) * (resolved * 0.5);
    const down = std.dpdy(uv) * (resolved * 0.5);
    const aligned = layer === 0 || kind === Kind.lamp || kind === Kind.wood || kind === Kind.bark;
    let pattern = d.vec4f();
    let detail = d.f32(1);
    if (nearMaterial || bumping > 0 || kind === Kind.lamp) {
      pattern = std.textureSampleGrad(patterns.$, smooth.$, uv, layer, across, down);
      const loose =
        std.textureSampleGrad(patterns.$, smooth.$, uv * 0.43 + 0.31, layer, across * 0.43, down * 0.43).x +
        std.textureSampleGrad(patterns.$, smooth.$, turned * 0.71, layer, rotated(across) * 0.71, rotated(down) * 0.71).x;
      detail = std.select(loose, pattern.x * 2, aligned);
    }

    const dry = d.f32((corner.shade >>> DRY_AT) & DRY_MASK) / DRY_MASK;
    let color = d.vec3f();
    if (nearMaterial) {
      color = treeColorOf(kind, std.floor(at.xz / GROVE));
      if (kind === Kind.stone) color = color * alpineToneOf(at.y, stratumOf(at.y, at.xz), std.max(cell, climb * 3));
      if ((corner.shade & GROUND) !== 0) {
        // A snowfield's look holds the ground under it, for the far land to lay its own snow over
        color = std.select(look.color, colorOf(Kind.snow), kind === Kind.snow);
        if (kind === Kind.grass) {
          // Turf near the eye lies bare under the blades, darker in their shade where the lawn is
          // thick; out where they thin away it takes on the colour they gave the lawn
          const near = std.saturate((LAWN - away) / (LAWN * 0.4));
          let bare = color * (1 - 0.55 * near * std.saturate(clumpOf(std.floor(at.xz)) - 0.35));
          // Close under the blades it shows what it grows from: patches of bare soil and of darker
          // moss, strewn with straw, fading before they are finer than a pixel
          const fine = near * std.saturate(1.5 - footprint * 10);
          if (fine > 0) {
            const patches = perlin2d.sample(at.xz * 1.3);
            const flecks = perlin2d.sample(at.xz * 7.1 + 11.7);
            bare = std.mix(bare, colorOf(Kind.soil) * 0.8, std.saturate(patches * 1.8 - 0.2) * 0.8 * fine);
            bare = std.mix(bare, bare * MOSS, std.saturate(-patches * 1.8 - 0.1) * 0.7 * fine);
            bare = std.mix(bare, STRAW * (0.5 + 0.5 * flecks), std.saturate(flecks * 3 - 1.4) * 0.55 * fine);
          }
          color = std.mix(bare, lawnOf(color, dry, at.xz, away), std.saturate((away / BLADES - 0.3) / 0.7));
        }
        // Where pebbles shrink away, the ground takes on their colour
        const strewn = strewnOf(kind, at.y, look.rock) * std.saturate((away / PEBBLES - 0.6) / 0.4);
        color = std.mix(color, pebbleOf(kind, look.color), strewn * COVER);
      } else if (kind === Kind.grass) {
        // A grass cell's sides show the soil under a fringe of its turf
        color = std.mix(colorOf(Kind.soil), turfOf(dry), pattern.y);
      }
      // A wood's banks darken with its floor
      if ((corner.shade & GROUND) === 0 && (kind === Kind.grass || kind === Kind.soil)) {
        color = std.mix(color, FLOOR, std.saturate(look.canopy * 2.5) * 0.7);
      }
      if (kind === Kind.lamp) color = std.mix(colorOf(Kind.wood), color, pattern.y);
      if (kind === Kind.clay || (kind === Kind.stone && axis !== 1)) {
        // Rock lies in bands a few cells thick, each its own shade, red rock's from rust to pale,
        // evening out to their mean before a band is thinner than a few pixels
        randf.seed2(d.vec2f(std.floor(at.y / 3 - facing.y * 0.1), std.floor(at.x / 61 + at.z / 89)));
        const clay = kind === Kind.clay;
        const band = std.select(0.85 + 0.25 * randf.sample(), 0.6 + 0.65 * randf.sample(), clay);
        color *= std.mix(std.select(d.f32(0.975), 0.925, clay), band, kept(6, footprint * 3));
      }
      const calm = std.select(d.f32(1), std.select(std.select(std.select(d.f32(0), d.f32(0.08), where.$.leaves === TODAY), d.f32(0.23), where.$.leaves === QUIET), d.f32(0), where.$.leaves === CARDS || where.$.leaves === BOTH), leafy(kind));
      color *= std.max(1 + (detail - 1) * (std.select(2.8, 2.2, aligned) * calm), 0.35);
      // Each block of the volume and the finest ring differs a little in tone from the next
      randf.seed3(std.floor(at - facing * 0.5));
      color *= 1 + (randf.sample() - 0.5) * 0.08 * (1 - parent) * std.select(d.f32(0), d.f32(1), level === 0);
    }
    let farRelief = d.f32(0);
    if (farShare > 0) {
      const far = farLandOf(look, kind, dry, at, footprint, climb, away, cell * (1 + parent), canopyChange);
      color = std.mix(color, far.color, farShare);
      farRelief = far.relief * farShare;
    }

    // Foliage: clumps of leaves about a cell across that bulge towards the light with hollows
    // between, and broader masses past them, each fading before it is finer than a pixel
    let bent = d.vec3f();
    // A crown near the eye shades by its place in the crown, as its faces say
    const crowned = leafy(kind) && region <= 4;
    let height = d.f32(1);
    let thin = d.f32(0);
    if (leafy(kind)) {
      const near = std.saturate(2 - footprint * 2.5);
      const far = std.saturate(2 - footprint * 0.5) * (1 - smoothing * 0.5);
      // Far crowns keep the grain calm and read by their lit top and dark underside; near ones
      // paint leaves instead
      const calm = std.select(d.f32(0.4), d.f32(0), crowned);
      let fine = d.vec3f();
      let broad = d.vec3f();
      if (!crowned) {
        fine = perlin2d.sampleWithGradient(uv * 1.1 + 7.7);
        broad = perlin2d.sampleWithGradient(turned * 0.3 + 3.1);
        color *= std.max(0.88 + 0.45 * calm * fine.x * near + 0.4 * calm * broad.x * far, 0.4);
      }
      if (!crowned) color *= std.select(std.select(d.f32(1), d.f32(1.12), facing.y > 0.5), d.f32(0.55), facing.y < -0.5);
      if (crowned) {
        // Leaves at leaf scale: dark gaps, leaves and light tips with edges, laid by the face's
        // place in the world, turning to their mean before they are finer than a pixel
        const treatment = where.$.leaves;
        // Under sprays a face is the crown's shade, seen between the leaves; past their reach, and
        // on a fir, which carries none, it takes the look the sprays fade into
        const sprayed = sprayable(treatment, region, kind);
        const sprayedTo = sprayedUnder(treatment);
        const bare = std.select(d.f32(1), std.smoothstep(sprayedTo.x - sprayedTo.y, sprayedTo.x, std.length(corner.near)), sprayed);
        let painting = treatment;
        if (treatment === SPRAYS) painting = DABS;
        if (treatment === BOTH) painting = CARDS;
        let painted = d.f32(1);
        if (painting === CARDS) {
          // The leaf tile, one to a cell: leaves over the crown's shade, a fir's darker
          const tile = std.textureSampleGrad(patterns.$, smooth.$, uv, LEAF_LAYER, across, down);
          const covered = std.smoothstep(0.04, 0.2, tile.x);
          painted = std.mix(0.3, 0.45 + 0.7 * tile.y, covered) * std.select(d.f32(1), d.f32(0.85), kind === Kind.fir);
          // Under the cards a broadleaf's faces are the crown's depth, so the cards carry its light
          if (region === 0 && kind !== Kind.fir) {
            painted *= std.mix(0.5, 1, std.smoothstep(CARDED[0] - CARDED[1], CARDED[0], std.length(corner.near)));
          }
        } else if (painting === QUIET) {
          // The pattern's few percent, and each leaf cell a step lighter or darker than the next
          randf.seed3(std.floor(at - facing * 0.5) + 0.25);
          painted = 1 + (randf.sample() - 0.5) * 0.07 * std.saturate(2 - footprint * 3);
        } else if (painting === CLUMPS) {
          // Bunches a third of a cell across, two cells to the layer, lit on their upper side
          painted = std.textureSampleGrad(patterns.$, smooth.$, uv * 0.5, layer, across * 0.5, down * 0.5).y * 2;
        } else if (painting === DABS) {
          // Leaves hang away from their trunk: down and outward on a side, outward on a top
          const out = at.xz - (d.vec2f(trunkOf(d.vec2i(std.floor(at.xz / GROVE)) * GROVE)) + 0.5);
          let along = d.vec2f(uv);
          let alongX = d.vec2f(across);
          let alongY = d.vec2f(down);
          if (axis === 1) {
            const way = std.normalize(out + d.vec2f(1e-3, 0));
            along = d.vec2f(uv.x * way.y - uv.y * way.x, uv.x * way.x + uv.y * way.y);
            alongX = d.vec2f(across.x * way.y - across.y * way.x, across.x * way.x + across.y * way.y);
            alongY = d.vec2f(down.x * way.y - down.y * way.x, down.x * way.x + down.y * way.y);
          } else {
            const flip = std.select(d.f32(1), d.f32(-1), std.select(out.x, out.y, axis === 0) < 0);
            along = d.vec2f(uv.x * flip, uv.y);
            alongX = d.vec2f(across.x * flip, across.y);
            alongY = d.vec2f(down.x * flip, down.y);
          }
          painted = std.textureSampleGrad(patterns.$, smooth.$, along * 0.5, layer, alongX * 0.5, alongY * 0.5).z * 2;
        } else {
          const leaves = perlin2d.sampleWithGradient(uv * LEAF_GRAIN + d.vec2f(d.f32(axis) * 17.3, 3.7));
          const edge = std.length(leaves.yz) * LEAF_GRAIN * footprint + 1e-4;
          const leafed = std.smoothstep(LEAF_GAP - edge, LEAF_GAP + edge, leaves.x);
          const tipped = std.smoothstep(LEAF_TIP - edge, LEAF_TIP + edge, leaves.x);
          const tone = std.mix(0.45, std.mix(1, 1.25, tipped), leafed) / LEAF_MEAN;
          painted = std.mix(1, tone, std.saturate(2 - footprint * LEAF_GRAIN * 4));
        }
        color *= std.mix(CORE, painted, bare);

        // Dark under the crown and deep in it, lit at its cap: the leaves under a face and over
        // it say how high up the crown the pixel lies
        const bits = corner.shade & 0xff;
        const under = d.f32(bits & 7);
        const over = d.f32((bits >>> 3) & 7);
        const sides = d.vec2f(d.f32((corner.shape & SIZE_MASK) + 1), d.f32(((corner.shape >>> 12) & SIZE_MASK) + 1));
        const upright = sidesOf(direction).x === 1;
        const up = std.select(corner.across.y, corner.across.x, upright);
        const tall = std.select(sides.y, sides.x, upright);
        height = (under + up) / (under + tall + over);
        if (axis === 1) height = std.select(under / (under + 1 + over), (under + 1) / (under + 1 + over), facing.y > 0);
        // A fir's plates catch less light at its cap than a broadleaf's crown, so a wood of them
        // stays deep green from above
        const fir = kind === Kind.fir;
        const cap = std.select(std.select(d.f32(1), std.select(d.f32(1.12), d.f32(1.04), fir), facing.y > 0.5), d.f32(0.7), facing.y < -0.5);
        const shaded = std.mix(0.5, std.select(d.f32(1.2), d.f32(1.08), fir), std.smoothstep(0, 1, height)) * cap;
        color *= shaded;
        thin = std.saturate(1 - over / 2) * (0.3 + 0.7 * height);
      }

      const tilt = fine.yz * (0.4 * near * calm) + broad.yz * (0.4 * far * calm);
      // The face's two ways across, as its pattern's x and y run
      const sideways = std.select(d.vec3f(1, 0, 0), d.vec3f(0, 0, 1), axis === 0);
      const up = std.select(d.vec3f(0, -1, 0), d.vec3f(0, 0, 1), axis === 1);
      bent = sideways * tilt.x + up * tilt.y;
    }

    const t = std.saturate(corner.across);
    let open =
      std.mix(
        std.mix(d.f32(corner.shade & 3), d.f32((corner.shade >>> 2) & 3), t.x),
        std.mix(d.f32((corner.shade >>> 4) & 3), d.f32((corner.shade >>> 6) & 3), t.x),
        t.y,
      ) / 3;
    // A sliding block stands where the coarser block stands, so it eases to that block's corner
    // shade, worked out here at the pixel: the coarser level darkens only a cell up its walls
    const slid = std.select(fadedOf(region, reach), d.f32(0), region >= SMOOTH - 1);
    if (slid > 0 && !leafy(kind) && kind !== Kind.wood && kind !== Kind.bark) {
      open = std.mix(open, coarserShadeAt(level, direction, (at - facing * 0.5).xz, at), slid);
    }
    if (crowned) open = 1;
    const creased = std.mix(open, 0.8, smoothing);
    // The sky the volume's air sees, or out in the rings the open the land's look gives earth;
    // deep in a crown leaves darken by it
    const sky = shelterAt(at + normal * 0.5, std.select(1, look.open, earthen));
    if (crowned) color *= std.mix(0.7, 1, sky);
    const material = materials.matte(color * (0.78 + 0.22 * creased));
    // Up close the pattern stands out of the face a little, fading before its grain is finer than
    // a pixel; the roughness widens where the normal changes faster than a pixel can show
    const relief = (detail - 1) * BUMP * bumping * std.select(d.f32(1), d.f32(0), kind === Kind.lamp || leafy(kind)) + farRelief;
    const shaded = std.normalize(bumped(dx, dy, normal, relief) - bent);
    const changing = (std.dot(std.dpdx(shaded), std.dpdx(shaded)) + std.dot(std.dpdy(shaded), std.dpdy(shaded))) * resolved * resolved;
    const rough = std.mix(roughnessOf(kind), 0.9, smoothing);
    material.roughness = std.sqrt(std.min(rough * rough + std.min(changing * 0.5, 0.18), 1));
    material.occlusion = (0.22 + 0.78 * creased * creased) * sky;
    if (kind === Kind.lamp) material.emission = d.vec3f(1.1, 0.48, 0.12) * (0.1 + pattern.y);
    let lit = shading.shade(material, shading.pointAt(at, shaded));
    if (crowned) {
      // A low sun behind a crown glows through its thin upper edges towards the eye
      const sun = shading.towardsSun();
      const behind = std.pow(std.saturate(std.dot(std.normalize(corner.near), sun)), 8);
      if (behind * thin > 0.03) {
        const air = shading.settings();
        const through = shading.sunShare(shading.pointAt(at + sun * 2.5, sun));
        lit += air.sunColor * (air.sunIntensity * through * behind * thin * GLOW) * color;
      }
    }
    if (shown.$.levels === 1) {
      const toward = std.max(0.35, std.dot(facing, std.normalize(d.vec3f(0.4, 0.8, 0.45))));
      lit = TINTS.$[region] * ((0.2 + 0.8 * open) * toward);
    }
    return Seen({ color: d.vec4f(lit, d.f32(KEPT + level)) });
  };

  /**
   * Whether a pixel drops where `out` of the face fades out and `1 - into` has yet to fade in, by
   * one threshold per pixel that every pair of levels shares, and that moves on each frame TAA
   * takes so its history blends the pair. It is drawn from the pixel and the frame as integers,
   * so the pass that lays a fade's depth and the pass that shades it drop the same pixels. With
   * `levels` at 2 the finer level fills each band alone, at 3 the coarser.
   */
  const dropped = (corner: d.Infer<typeof Corner>, out: number, into: number) => {
    'use gpu';
    const pattern = patternAt(corner.position.xy);
    return pattern < shownFade(out) || pattern >= shownFade(into);
  };
  /** A fade as the `levels` view shows it. */
  const shownFade = (fade: number) => {
    'use gpu';
    if (shown.$.levels === 2) return std.select(d.f32(0), 1, fade >= 1);
    if (shown.$.levels === 3) return std.select(d.f32(0), 1, fade > 0);
    return fade;
  };
  /** The threshold a pixel's fades share on this frame. */
  const patternAt = (pixel: d.v2f) => {
    'use gpu';
    randf.seed3(d.vec3f(std.floor(pixel), d.f32(shown.$.frame)));
    return randf.sample();
  };
  /** How far ahead of the eye a depth lies. */
  const aheadOf = (depth: number) => {
    'use gpu';
    return shown.$.depths.y / (shown.$.depths.x - depth);
  };
  /**
   * Where a pixel fades from, at the depth `own` of what it draws and `nearer` of the nearest
   * fading land: that land's point along its ray, or its own. It reads only the pixel's place and depth, which every pass draws
   * alike, so the passes that lay a fade's depth and shade it drop the same pixels.
   */
  const anchorAt = (pixel: d.v2f, own: number, nearer: number) => {
    'use gpu';
    const view = cameras.current.$;
    const across = (pixel / shown.$.drawn) * 2 - 1;
    const ray = cameras.rayOf(view, d.vec2f(across.x, -across.y));
    const ahead = aheadOf(own);
    const nearest = aheadOf(nearer);
    const kept = std.select(ahead, nearest, std.abs(nearest - ahead) <= ahead * APART);
    return view.position + ray.direction * (kept / std.dot(ray.direction, cameras.forwardOf(view)));
  };
  const fadingFrom = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return anchorAt(corner.position.xy, corner.position.z, std.textureLoad(Nearest.$.nearest, d.vec2i(corner.position.xy), 0));
  };
  /**
   * The levels whose rings may keep the land a pixel draws at depth `land`, with `nearer` the
   * nearest depth the fades laid there, from the anchor its fades take: the finer and the coarser,
   * one level twice outside a band. The far water draws both there, so whichever the land keeps,
   * the water over its bed is drawn.
   */
  const levelsAt = (pixel: d.v2f, land: number, nearer: number) => {
    'use gpu';
    const reach = reachFrom(anchorAt(pixel, land, nearer));
    const octave = d.i32(std.floor(std.log2(std.max(reach, 1) / FADE)));
    if (octave < 0) return d.vec2i(0, 0);
    if (octave >= LEVELS - 1) return d.vec2i(LEVELS - 1, LEVELS - 1);
    const faded = shownFade(fadeOf(octave, reach));
    return d.vec2i(octave + std.select(d.i32(0), 1, faded >= 1), octave + std.select(d.i32(0), 1, faded > 0));
  };
  const handing = (reach: number) => {
    'use gpu';
    return std.saturate((reach - HANDOVER[0]) / (HANDOVER[1] - HANDOVER[0]));
  };

  /** How far the volume's pixel has given way to level 0's ring, as `dropped` takes it: out and into. */
  const volumeFade = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return d.vec2f(handing(handReachFrom(fadingFrom(corner))), 1);
  };
  /** Whether the volume's pixel has given way to level 0's ring, over the hand-over band. */
  const volumeDropped = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const fade = volumeFade(corner);
    return dropped(corner, fade.x, fade.y);
  };

  /**
   * The volume's corners, of the faces nearer than the hand-over or of those in and past it. The
   * near faces draw without dropping pixels, so they keep early depth tests. A face that opens
   * under level 0's land, a cave's or an overhang's, has no face in the ring to give way to, so
   * it draws with the near ones out to the volume's edge.
   */
  const volumeAt = (band: boolean) => (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corner = at(vertexIndex, instanceIndex);
    const face = listed.$[std.intdiv(vertexIndex, 6)];
    const least = d.vec3i(face.x, d.i32(face.shade >>> HEIGHT_AT), face.z);
    const reach = handReachFrom(d.vec3f(least) + 0.5);
    const direction = directionOf(face.shape);
    const kind = (face.shade >>> KIND_AT) & 0x1f;
    if (sprayable(where.$.leaves, 0, kind)) {
      // Under sprays the face sinks into its crown, easing out with the leaves: each edge of the
      // face moves in with it where the crown steps down past it and out where a wall rises from
      // it, so the sunk faces still meet at every corner
      const sprayedTo = sprayedUnder(where.$.leaves);
      const sink = SINK * std.saturate((sprayedTo.x - std.distance(corner.world, eye.uniform.$.position)) / sprayedTo.y);
      if (sink > 0) {
        const step = towards(direction);
        const uv = cornerOf(vertexIndex);
        const along = sidesOf(direction);
        const volume = d.vec3i(where.$.levels[0].x + MARGIN, where.$.floor, where.$.levels[0].y + MARGIN);
        const cell = least - std.max(step, d.vec3i()) - volume;
        let moved = d.vec3f(step) * -sink;
        for (let side = 0; side < 2; side++) {
          const way = std.select(AXES.$[along.y], AXES.$[along.x], side === 0) * std.select(d.i32(-1), d.i32(1), std.select(uv.y, uv.x, side === 0) > 0.5);
          const beside = cell + way;
          if (std.all(std.ge(beside, d.vec3i(1))) && std.all(std.lt(beside, d.vec3i(VOLUME - 1, STOREYS - 1, VOLUME - 1)))) {
            const shift = std.select(std.select(d.f32(0), sink, voxelAt(beside + step) !== 0), -sink, voxelAt(beside) === 0);
            moved += d.vec3f(way) * shift;
          }
        }
        corner.world += moved;
        corner.near += moved;
        corner.position = cameras.current.$.viewProjection * d.vec4f(corner.world, 1);
      }
    }
    const front = least - AXES.$[direction >>> 1] * d.i32(direction & 1);
    const under = front.y < heightOf(columnAt(0, front.xz - where.$.levels[0].xy));
    if (std.select(reach >= HANDOVER[0] && !under, reach < HANDOVER[0] - 2 || under, band)) corner.position = d.vec4f(2, 2, 2, 1);
    return corner;
  };

  /**
   * How far a ring's pixel has faded out towards the coarser level and in from the finer one, or
   * from the volume, as `dropped` takes it.
   */
  const ringFade = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const region = regionOf(corner.shade);
    const from = fadingFrom(corner);
    const reach = reachFrom(from);
    const into = std.select(handing(handReachFrom(from)), fadeOf(std.max(d.i32(region) - 2, 0), reach), region > 1);
    return d.vec2f(fadedOf(region, reach), into);
  };
  /** Whether a ring's pixel drops as its level fades; TAA blends the two levels into one picture. */
  const ringDropped = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const fade = ringFade(corner);
    return dropped(corner, fade.x, fade.y);
  };
  /** Whether a pixel lies where its land fades, from its fade's out and into. */
  const fadingIn = (fade: d.v2f) => {
    'use gpu';
    return fade.x < 1 && fade.y > 0 && (fade.x > 0 || fade.y < 1);
  };

  /**
   * A face's corner for the sun's shadow. A ring casts only outside the finer level's square, and
   * level 0's outside the volume or over or under it, so what casts is the finest land wherever it
   * stands.
   */
  const casterAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corner = at(vertexIndex, instanceIndex);
    const region = d.i32(regionOf(corner.shade));
    if (region > 0) {
      const face = listed.$[std.intdiv(vertexIndex, 6)];
      // A side facing the positive way lies on the far side of its cell
      const lifted = std.max(towards(directionOf(face.shape)).xz, d.vec2i()) * (d.i32(1) << d.u32(region - 1));
      let low = where.$.levels[0].xy + MARGIN;
      let side = d.i32(VOLUME);
      if (region > 1) {
        low = where.$.levels[region - 2].xy;
        side = SPAN << d.u32(region - 2);
      }
      const cell = d.vec2i(face.x, face.z) - lifted - low;
      // Level 0's face casts where it reaches past the volume's floor or top
      const foot = d.i32(face.shade >>> HEIGHT_AT);
      const held = region > 1 || (foot >= where.$.floor && foot + upOf(face.shape) <= where.$.floor + STOREYS);
      if (held && std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(side)))) {
        corner.position = d.vec4f(2, 2, 2, 1);
      }
    }
    return corner;
  };

  const drawRegions = (first: number, end: number) => (pass: TgpuRenderCommands) => {
    for (let region = first; region < end; region++) pass.drawIndirect(draws, region * DRAW);
  };
  const primitive = { cullMode: 'back' } as const;
  const strip = { topology: 'triangle-strip', cullMode: 'back' } as const;

  draws.write(
    Array.from({ length: REGIONS }, (_, region) => ({
      vertexCount: 0,
      instanceCount: 1,
      firstVertex: STARTS[region]! * 6,
      firstInstance: 0,
      lost: 0,
    })),
  );

  return {
    /** How many faces each region held when its list was last read back. */
    get counts() {
      const words = counted.latest;
      return Array.from({ length: REGIONS }, (_, region) => (words?.[(region * DRAW) / 4] ?? 0) / 6);
    },
    /** How many faces each region lost to its capacity when its list was last read back. */
    get lost() {
      const words = counted.latest;
      return Array.from({ length: REGIONS }, (_, region) => words?.[(region * DRAW) / 4 + 4] ?? 0);
    },
    /** The leaf tile at `uv`, a tile to a cell, at mip `lod`. */
    leafAt: (uv: d.v2f, lod: number) => {
      'use gpu';
      return std.textureSampleLevel(patterns.$, smooth.$, uv, LEAF_LAYER, lod);
    },
    /** Face `i` of the volume's list, and how many it lists. */
    volumeFace: (i: number) => {
      'use gpu';
      return Face(listed.$[i]);
    },
    volumeCount: () => {
      'use gpu';
      return std.intdiv(std.atomicLoad(counts.$[0].vertexCount), 6);
    },
    /** The volume's faces near the eye. */
    drawing: passes.drawing({
      label: 'faces',
      Vertex: Corner,
      at: volumeAt(false),
      pixelOf,
      color: passes.shaded,
      primitive,
      draw: drawRegions(0, 1),
    }),
    /** The nearest depth of the land where levels fade, which the passes that fade read. */
    nearest: laid,
    levelsAt,
    /** The faces where levels fade, as depth alone and whole, laying that nearest depth. */
    nearestDepth: [
      passes.drawing({
        label: 'nearest handover depth',
        Vertex: Corner,
        at: volumeAt(true),
        invariant: true,
        primitive,
        draw: drawRegions(0, 1),
      }),
      passes.drawing({
        label: 'nearest fading depth',
        Vertex: Corner,
        at: fadingAt,
        invariant: true,
        primitive: strip,
        draw: (pass) => inView.draw(pass, FADES),
      }),
    ],
    /**
     * The volume's faces out where it gives way to level 0's ring, as the rings' fading faces
     * draw: their depth, then their colour where it stands.
     */
    handoverDepth: passes.drawing({
      label: 'handover depth',
      Vertex: Corner,
      at: volumeAt(true),
      cutout: volumeDropped,
      invariant: true,
      primitive,
      draw: drawRegions(0, 1),
    }),
    handover: passes.drawing({
      label: 'handover',
      Vertex: Corner,
      at: volumeAt(true),
      cutout: volumeDropped,
      pixelOf,
      color: passes.shaded,
      invariant: true,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
      primitive,
      draw: drawRegions(0, 1),
    }),
    /** The rings' faces in view that stand clear of where their levels fade. */
    rings: passes.drawing({
      label: 'rings',
      Vertex: Corner,
      at: clearAt,
      pixelOf,
      color: passes.shaded,
      primitive: strip,
      draw: (pass) => inView.draw(pass, CLEAR),
    }),
    /**
     * The rings' faces in view where their levels fade from each into the next, in two drawings:
     * first the depth of the pixels each keeps, then their colour where that depth stands, so no
     * pixel behind nearer land is shaded, as it would be behind faces that drop pixels. The colour
     * pass drops nothing itself: `equal` passes only the kept depth, and `PUSH` keeps two levels'
     * level land from sharing it.
     */
    fadingDepth: passes.drawing({
      label: 'fading ring depth',
      Vertex: Corner,
      at: fadingAt,
      cutout: ringDropped,
      invariant: true,
      primitive: strip,
      draw: (pass) => inView.draw(pass, FADES),
    }),
    fading: passes.drawing({
      label: 'fading rings',
      Vertex: Corner,
      at: fadingAt,
      pixelOf,
      color: passes.shaded,
      invariant: true,
      depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
      primitive: strip,
      draw: (pass) => inView.draw(pass, FADES),
    }),
    /**
     * For the coverage test, drawn after the scene over its depth. `nearest` keeps, as the largest
     * `1 / distance`, the fading land at or behind each pixel's depth in red and the part of it a
     * level keeps in green; `counted` adds 1 for each fading fragment that passes `equal` there,
     * as the colour passes draw them.
     */
    coverage: {
      nearest: [
        passes.drawing({
          label: 'coverage, nearest fading rings',
          Vertex: Corner,
          at: fadingAt,
          pixelOf: (corner: d.Infer<typeof Corner>) => {
            'use gpu';
            const near = std.select(d.f32(0), 1 / std.length(corner.near), fadingIn(ringFade(corner)));
            return Seen({ color: d.vec4f(near, std.select(d.f32(0), near, !ringDropped(corner)), 0, 0) });
          },
          color: passes.shaded,
          blend: { color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' }, alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' } },
          invariant: true,
          depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
          primitive: strip,
          draw: (pass) => inView.draw(pass, FADES),
        }),
        passes.drawing({
          label: 'coverage, nearest hand-over',
          Vertex: Corner,
          at: volumeAt(true),
          pixelOf: (corner: d.Infer<typeof Corner>) => {
            'use gpu';
            const near = std.select(d.f32(0), 1 / std.length(corner.near), fadingIn(volumeFade(corner)));
            return Seen({ color: d.vec4f(near, std.select(d.f32(0), near, !volumeDropped(corner)), 0, 0) });
          },
          color: passes.shaded,
          blend: { color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' }, alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' } },
          invariant: true,
          depthStencil: { depthWriteEnabled: false, depthCompare: 'less-equal' },
          primitive,
          draw: drawRegions(0, 1),
        }),
      ],
      counted: [
        passes.drawing({
          label: 'coverage, fading rings drawn',
          Vertex: Corner,
          at: fadingAt,
          pixelOf: () => {
            'use gpu';
            return Seen({ color: d.vec4f(1, 0, 0, 0) });
          },
          color: passes.shaded,
          blend: { color: { operation: 'add', srcFactor: 'one', dstFactor: 'one' }, alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one' } },
          invariant: true,
          depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
          primitive: strip,
          draw: (pass) => inView.draw(pass, FADES),
        }),
        passes.drawing({
          label: 'coverage, hand-over drawn',
          Vertex: Corner,
          at: volumeAt(true),
          cutout: volumeDropped,
          pixelOf: () => {
            'use gpu';
            return Seen({ color: d.vec4f(1, 0, 0, 0) });
          },
          color: passes.shaded,
          blend: { color: { operation: 'add', srcFactor: 'one', dstFactor: 'one' }, alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one' } },
          invariant: true,
          depthStencil: { depthWriteEnabled: false, depthCompare: 'equal' },
          primitive,
          draw: drawRegions(0, 1),
        }),
      ],
    },
    /** The near regions alone, for the sun's shadow. */
    caster: passes.drawing({
      label: 'face shadows',
      Vertex: Corner,
      at: casterAt,
      primitive,
      draw: drawRegions(0, CASTING),
    }),

    /** The regions drawn, a bit each. */
    get drawn() {
      return drawnNow;
    },


    /**
     * Lists the faces of the regions `regions` has a bit for, after the terrain's own passes, and
     * every frame the rings' faces in view, leaving out a ring the eye at `x, y, z` stands higher
     * over than where it has faded out, over all its land that could be that near.
     */
    record(frame: Frame, regions: number, x: number, y: number, z: number) {
      if (regions !== 0) stale.write(regions);
      let shown = (1 << REGIONS) - 1;
      for (let region = 1; region < REGIONS - 1; region++) {
        const level = region - 1;
        const out = (FADE + FADING) << level;
        const highest = terrain.highestWithin(level, x, z, out);
        if (highest !== undefined && y - highest - (TURNS << level) > out) shown &= ~(1 << region);
      }
      if (shown !== drawnNow) drawn.write((drawnNow = shown));
      for (let region = 0; region < REGIONS; region++) {
        if ((regions >> region) & 1) draws.patch({ [region]: { vertexCount: 0, lost: 0 } });
      }
      const pass = frame.encoder.beginComputePass();
      if (regions & 1) listVolume.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8, STOREYS / 4);
      if (regions >> 1) listRings.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
      inView.compact(pass);
      pass.end();
      if (regions === 0) return;
      counted.request();
      counted.capture(frame);
    },

    initAsync: () => Promise.all([listVolume.initAsync(), listRings.initAsync(), inView.initAsync()]),

    destroy() {
      for (const made of [list, draws, counted, texture, inView]) made.destroy();
    },
  };
}

export type Faces = ReturnType<typeof create>;
