import {
  cameras,
  images,
  liveLists,
  materials,
  passes,
  readback,
  shading,
  type Frame,
  type Injectable,
} from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { DRY_MASK, DRY_SHIFT, Kind, SEA, STOREYS, VOLUME } from './cells.ts';
import { REACH as BLADES } from './grass.ts';
import { COVER, REACH as PEBBLES } from './pebbles.ts';
import { ALPINE, alpineToneOf, bareSlopeAt, clumpOf, GULLIES, gulliesAt, STRATA, stratumOf, colorOf, heightOf, kept, kindOf, LAWN, lawnOf, leafy, Look, mixLooks, pebbleOf, roughnessOf, SNOW, snowLineAt, STEEP, strewnOf, treeOf, turfOf, unpackLook } from './land.ts';
import { LEVELS, MARGIN, SPAN, STEP, type Terrain } from './terrain.ts';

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
const TURNS = FLANKS * 3;
/** Faces a region can hold: a ring's cells with every side open, and their trees. */
const CAPACITY = 1 << 18;
/** The regions that cast the sun's shadow: the volume and the three finest rings. */
const CASTING = 4;
/**
 * Every column within this many cells of the eye, by the larger of its two ways, casts from one
 * of those regions wherever the levels stand: the coarsest ring's half side, less how far its
 * centre strays from the eye.
 */
export const CASTS = ((SPAN / 2) << (CASTING - 2)) - (STEP << (CASTING - 2)) * 0.75;
const HALF = SPAN / 2;
/**
 * A coarser level reaches this many of its cells into the finer one, and over the outer part of
 * that overlap, from `FADE` of the finer level's cells from the eye for `FADING` more, the two
 * trade pixels: whichever way the levels have stepped, both are there across the band.
 */
const BAND = 24;
const FADE = 96;
const FADING = 18;
/**
 * Level 0's ring lies under the whole volume, and the volume gives way to it over this band of
 * distances from the eye, in cells, by the largest of their three ways: well inside the volume's
 * side, top and floor wherever it stands, so the hand-over stays where it is when the volume moves.
 */
const HANDOVER = [40, 50] as const;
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
 * dryness in 3, its kind in 5, its region in 4 once its corners are drawn, whether it is the
 * land's own top, and its least corner's height in 11.
 */
const Face = d.struct({ x: d.i32, z: d.i32, shape: d.u32, shade: d.u32 });
const SIZE_MASK = 0xfff;
const DIRECTION_SHIFT = 24;
const DRY_AT = 8;
const KIND_AT = 11;
const REGION_AT = 16;
const HEIGHT_AT = 21;
const Draw = d.struct({
  vertexCount: d.atomic(d.u32),
  instanceCount: d.u32,
  firstVertex: d.u32,
  firstInstance: d.u32,
});

export const AXES = tgpu.const(d.arrayOf(d.vec3i, 3), [d.vec3i(1, 0, 0), d.vec3i(0, 1, 0), d.vec3i(0, 0, 1)]);
/** Occlusion of a face whose corners are all open. */
const OPEN = 0xff;
/** A face's shade has this bit when it is the land's own top, which shades from its cell's look. */
const GROUND = 1 << 20;
/**
 * Over this many of its cells before a level starts to fade into the next, its land's look turns
 * to the coarser level's, so the two trade pixels that look alike.
 */
const PARENT = 24;

/** A face's direction from its shape, and its region from its corner's shade. */
const directionOf = (shape: number) => {
  'use gpu';
  return (shape >>> DIRECTION_SHIFT) & 7;
};
const regionOf = (shade: number) => {
  'use gpu';
  return (shade >>> REGION_AT) & 0xf;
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
 * levels with the finer or the coarser alone; `frame` counts the frames TAA blends.
 */
export const Shown = d.struct({ levels: d.u32, frame: d.u32 });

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
  /** The eye the rings are drawn for, which keeps only the faces it may see. */
  eye: Injectable,
  /** The faces' patterns, `PATTERNS` layers of `public/blocks.png`. Default plain. */
  blocks: readonly images.Picture[] = PLAIN,
) {
  const texture = images.array(root, blocks, { color: 'linear', mips: blocks !== PLAIN });
  const patterns = texture.createView(d.texture2dArray(d.f32));
  const smooth = images.sampler(root, { anisotropy: 8 });
  const list = root.createBuffer(d.arrayOf(Face, REGIONS * CAPACITY)).$usage('storage');
  const draws = root.createBuffer(d.arrayOf(Draw, REGIONS)).$usage('storage', 'indirect');
  const stale = root.createUniform(d.u32);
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
    if (slot >= CAPACITY) {
      std.atomicSub(counts.$[region].vertexCount, 6);
      return;
    }
    const sizes = d.vec2u(size - 1);
    faces.$[region * CAPACITY + slot] = Face({
      x: corner.x,
      z: corner.z,
      shape: sizes.x | (sizes.y << 12) | (direction << DIRECTION_SHIFT),
      shade: shade | (kind << KIND_AT) | (d.u32(corner.y) << HEIGHT_AT),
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
        emit(0, least, direction, d.vec2i(1), kind, std.select(occlusion, d.u32(OPEN), leafy(kind)) | dry | std.select(d.u32(0), d.u32(GROUND), ground));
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
      // Level 0 has no hole: it lies under the volume, which gives way to it by distance
      const hole = where.$.levels[level].zw + BAND;
      const across = std.select(d.i32(HALF - BAND * 2), d.i32(0), level === 0);
      if (std.all(std.ge(cell, hole)) && std.all(std.lt(cell, hole + across))) return;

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
        // At the map's edge and at the finer level's a skirt drops under the side to the bottom,
        // apart from it, so the side shades as any other
        const inner = std.all(std.ge(beside, hole)) && std.all(std.lt(beside, hole + across));
        const outer = std.any(std.lt(beside, d.vec2i())) || std.any(std.ge(beside, d.vec2i(SPAN)));
        const foot = std.min(around[out.x + 1 + (out.y + 1) * 3], top);
        if ((inner || outer) && foot > 0) {
          emit(region, base, direction, std.select(d.vec2i(spacing, foot), d.vec2i(foot, spacing), upright), kind, d.u32(OPEN) | dry);
        }
        if (foot >= top) continue;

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
        const foot = low + d.vec3i(tree.offset.x, tree.rise, tree.offset.y);
        // The crowns of `land.treeAt` in a few boxes each, on a trunk that reaches down to the
        // cell's top where the cell lies under the tree's own column
        const tall = tree.tall;
        const leaf = tree.leaf;
        const sunk = std.max(tree.rise, 0);
        const trunk = d.vec3i(foot.x, top + std.min(tree.rise, 0), foot.z);
        if (leaf === Kind.fir) {
          box(region, trunk, d.vec3i(1, tall + sunk, 1), 0x33, Kind.wood, 0xaa);
          box(region, foot + d.vec3i(-2, 2, -2), d.vec3i(5, 2, 5), 0x3f, leaf, OPEN);
          box(region, foot + d.vec3i(-1, 4, -1), d.vec3i(3, tall - 3, 3), 0x37, leaf, OPEN);
          box(region, foot + d.vec3i(0, tall + 1, 0), d.vec3i(1, 1, 1), 0x37, leaf, OPEN);
        } else if (leaf === Kind.birch) {
          box(region, trunk, d.vec3i(1, tall - 2 + sunk, 1), 0x33, Kind.bark, 0xaa);
          box(region, foot + d.vec3i(-1, tall - 2, -1), d.vec3i(3, 4, 3), 0x3f, leaf, OPEN);
        } else {
          box(region, trunk, d.vec3i(1, tall - 2 + sunk, 1), 0x33, Kind.wood, 0xaa);
          box(region, foot + d.vec3i(-2, tall - 2, -2), d.vec3i(5, 3, 5), 0x3f, leaf, OPEN);
          box(region, foot + d.vec3i(-3, tall - 1, -1), d.vec3i(7, 1, 3), 0x0f, leaf, OPEN);
          box(region, foot + d.vec3i(-1, tall - 1, -3), d.vec3i(3, 1, 7), 0x3c, leaf, OPEN);
          box(region, foot + d.vec3i(-1, tall + 1, -1), d.vec3i(3, 1, 3), 0x37, leaf, OPEN);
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

  /** How far from the eye a point lies across the land, the larger of its two ways. */
  const reachFrom = (point: d.v3f) => {
    'use gpu';
    const eye = cameras.current.$.position;
    return std.max(std.abs(point.x - eye.x), std.abs(point.z - eye.z));
  };
  /** How far from the eye a point lies for the volume's hand-over, the largest of its three ways. */
  const handReachFrom = (point: d.v3f) => {
    'use gpu';
    return std.max(reachFrom(point), std.abs(point.y - cameras.current.$.position.y));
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
    const region = std.intdiv(index, CAPACITY);
    const cell = d.f32(d.u32(1) << d.u32(std.max(d.i32(region) - 1, 0)));
    // Up a ring's side, how far each corner lies under its top
    const tall = std.select(size.y, size.x, along.x === 1);
    const up = std.select(uv.y, uv.x, along.x === 1);
    const side = region > 0 && axisOf(direction) !== 1;
    const reach = reachFrom(world);
    const smoothed = smoothedIn(region, reach);
    if (smoothed > 0 && world.y > 0) {
      world.y = std.mix(world.y, cornerHeight(d.i32(region) - 1, world), smoothed);
      // Before the level fades, its land turns into the coarser level's, so the two it dithers
      // between stand alike
      const morph = std.saturate((reach / cell - FADE + PARENT) / PARENT) * std.select(d.f32(0), d.f32(1), region < REGIONS - 1);
      if (morph > 0) world.y = std.mix(world.y, surfaceOver(d.i32(region), world.xz, world.y), morph);
    }
    return Corner({
      position: cameras.current.$.viewProjection * d.vec4f(world, 1),
      world,
      near: world - cameras.current.$.position,
      // Corners shade a cell's width of the face, so a tall side darkens only at its foot
      across: (uv * size) / std.min(size, d.vec2f(cell)),
      below: std.select(d.f32(0), tall * (1 - up), side),
      shape: face.shape,
      shade: face.shade | (region << REGION_AT),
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
    return Box({ low, extent, cell: d.f32(d.u32(1) << d.u32(std.intdiv(index, CAPACITY) - 1)) });
  };
  /**
   * Whether a ring's face is listed this frame: it holds a face, and the face may show to the eye.
   * One wholly out of view, as far as its land may turn towards smoother and coarser land, is not.
   */
  const listedInView = (i: number) => {
    'use gpu';
    const index = CAPACITY + i;
    if ((i % CAPACITY) * 6 >= std.atomicLoad(counts.$[std.intdiv(index, CAPACITY)].vertexCount)) return false;
    const box = boxOf(index);
    return cameras.sees(cameras.current.$, box.low + box.extent * 0.5, std.length(box.extent) * 0.5 + box.cell * TURNS);
  };
  /**
   * Whether any of a ring's face lies where its level fades: out towards the coarser level, or in
   * from the finer one or the volume. Those faces dither; the rest keep early depth tests.
   */
  const fadingOf = (i: number) => {
    'use gpu';
    const index = CAPACITY + i;
    const region = std.intdiv(index, CAPACITY);
    const box = boxOf(index);
    const eye = cameras.current.$.position;
    const high = box.low + box.extent;
    const nearest = std.max(std.max(box.low - eye, eye - high), d.vec3f());
    const farthest = std.max(std.abs(box.low - eye), std.abs(high - eye));
    const fadesOut = region < REGIONS - 1 && std.max(farthest.x, farthest.z) > FADE * box.cell;
    const comesIn = std.select(
      std.max(nearest.x, nearest.z) * 2 < (FADE + FADING) * box.cell,
      std.max(std.max(nearest.x, nearest.z), nearest.y) < HANDOVER[1],
      region === 1,
    );
    return std.select(d.u32(CLEAR), d.u32(FADES), fadesOut || comesIn);
  };
  /**
   * The rings' faces the eye may see, listed again every frame by whether they fade: placing a
   * corner reads the land around it, and most of each ring lies out of view.
   */
  const inView = liveLists.create(root, {
    capacity: LEVELS * CAPACITY,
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
    return cornerAt(CAPACITY + inView.slot(CLEAR, instanceIndex), stripOf(vertexIndex));
  };
  const fadingAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    return cornerAt(CAPACITY + inView.slot(FADES, instanceIndex), stripOf(vertexIndex));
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
    const roll = perlin2d.sample(at.xz / 150 + 5.3) * kept(150, blur);
    const patches = perlin2d.sample(at.xz / 45 + 2.1) * kept(45, blur);
    const grain = perlin2d.sample(at.xz / 16 + 9.1) * kept(16, blur);
    // Strata of uneven thickness, each a ledge under a cliff over its top and its own tone, fading
    // before a band is thinner than a few pixels; a cliff's edge widens so it always spans some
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
      ledge = (std.smoothstep(1 - std.max(0.2, (climb * 3) / STRATA.band), 1, through) - through) * STRATA.band * RELIEF.ledges * banded;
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
    if (look.canopy > 0.04 && bare < 1 && snow < 1) {
      const crowns = perlin2d.sample(at.xz / CANOPY.crown + 4.4) * kept(CANOPY.crown, blur);
      const groves = perlin2d.sample(at.xz / CANOPY.grove + 3.3) * kept(CANOPY.grove, blur);
      const ragged = perlin2d.sample(at.xz / CANOPY.ragged + 7.2) * kept(CANOPY.ragged, blur);
      const cover = std.saturate(look.canopy * 1.6) + 0.3 * ragged + 0.15 * groves + 0.12 * crowns - 0.38;
      // The edge spans what the cover changes across the pixel: the canopy's own change, measured,
      // and each pattern's steepest
      const edge =
        0.005 + 1.6 * canopyChange +
        footprint * (((2 * Math.PI * 0.3) / CANOPY.ragged) * kept(CANOPY.ragged, blur) + ((2 * Math.PI * 0.15) / CANOPY.grove) * kept(CANOPY.grove, blur) + ((2 * Math.PI * 0.12) / CANOPY.crown) * kept(CANOPY.crown, blur));
      const wooded = std.smoothstep(-edge, edge, cover) * (1 - bare) * (1 - snow);
      // Stands of conifer and broadleaf, darker and lighter, with conifers taking over up the slopes
      const stands = perlin2d.sample(at.xz / CANOPY.stand + 8.8) * kept(CANOPY.stand, blur);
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
    const footprint = std.length(std.abs(dx) + std.abs(dy));
    const climb = std.abs(dx.y) + std.abs(dy.y);
    // Where a cell shrinks to a few pixels, its faces shade as the land they make, so a far
    // mountain shows its form rather than stripes of lit tops and dark sides; a level about to
    // fade measures its cells as the coarser level's, and the volume smooths as level 0 does only
    // where it hands over
    const reach = reachOf(corner);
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
    const canopyChange = std.fwidth(look.canopy);
    const facing = d.vec3f(towards(direction));
    const normal = std.normalize(std.mix(facing, look.normal, smoothing));
    // A ring's side shows what a column holds under its top: soil, then stone
    if (kind < Kind.lamp || kind === Kind.snow) {
      if (corner.below > 4) kind = Kind.stone;
      else if (corner.below > 1 && kind === Kind.grass) kind = Kind.soil;
    }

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
    const pattern = std.textureSample(patterns.$, smooth.$, uv, layer);
    // Ground and leaves blend two turned, stretched readings of their pattern, so it never
    // repeats from block to block; turf sides, lamps and bark keep theirs to the cell
    const turned = d.vec2f(uv.x * 0.8 - uv.y * 0.6, uv.x * 0.6 + uv.y * 0.8);
    const loose =
      std.textureSample(patterns.$, smooth.$, uv * 0.43 + 0.31, layer).x +
      std.textureSample(patterns.$, smooth.$, turned * 0.71, layer).x;
    const aligned = layer === 0 || kind === Kind.lamp || kind === Kind.wood || kind === Kind.bark;
    const detail = std.select(loose, pattern.x * 2, aligned);

    const dry = d.f32((corner.shade >>> DRY_AT) & DRY_MASK) / DRY_MASK;
    let color = colorOf(kind);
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
    if (kind === Kind.lamp) color = std.mix(colorOf(Kind.wood), color, pattern.y);
    if (kind === Kind.clay || (kind === Kind.stone && axis !== 1)) {
      // Rock lies in bands a few cells thick, each its own shade, red rock's from rust to pale,
      // evening out to their mean before a band is thinner than a few pixels
      randf.seed2(d.vec2f(std.floor(at.y / 3 - facing.y * 0.1), std.floor(at.x / 61 + at.z / 89)));
      const clay = kind === Kind.clay;
      const band = std.select(0.85 + 0.25 * randf.sample(), 0.6 + 0.65 * randf.sample(), clay);
      color *= std.mix(std.select(d.f32(0.975), 0.925, clay), band, kept(6, footprint * 3));
    }
    color *= std.max(1 + (detail - 1) * std.select(2.8, 2.2, aligned), 0.35);
    // Each block of the volume and the finest ring differs a little in tone from the next
    randf.seed3(std.floor(at - facing * 0.5));
    color *= 1 + (randf.sample() - 0.5) * 0.08 * (1 - parent) * std.select(d.f32(0), d.f32(1), level === 0);
    // Far off, tops and sides blend into the land they make, and a cliff's tall sides take on
    // the far land's rock, strata and snow
    const earthen = kind < Kind.lamp || kind === Kind.snow || kind >= Kind.ash;
    const cliff = std.select(d.f32(0), std.saturate(footprint * 2 - 0.5), axis !== 1 && earthen && !leafy(kind));
    const farShare = std.max(smoothing, cliff);
    let farRelief = d.f32(0);
    if (farShare > 0) {
      const far = farLandOf(look, kind, dry, at, footprint, climb, away, cell * (1 + parent), canopyChange);
      color = std.mix(color, far.color, farShare);
      farRelief = far.relief * farShare;
    }

    // Foliage: clumps of leaves about a cell across that bulge towards the light with hollows
    // between, and broader masses past them, each fading before it is finer than a pixel
    let bent = d.vec3f();
    if (leafy(kind)) {
      const near = std.saturate(2 - footprint * 2.5);
      const far = std.saturate(2 - footprint * 0.5) * (1 - smoothing * 0.5);
      const fine = perlin2d.sampleWithGradient(uv * 1.1 + 7.7);
      const broad = perlin2d.sampleWithGradient(turned * 0.3 + 3.1);
      color *= std.max(0.88 + 0.45 * fine.x * near + 0.4 * broad.x * far, 0.4);

      const tilt = fine.yz * (0.4 * near) + broad.yz * (0.4 * far);
      // The face's two ways across, as its pattern's x and y run
      const across = std.select(d.vec3f(1, 0, 0), d.vec3f(0, 0, 1), axis === 0);
      const up = std.select(d.vec3f(0, -1, 0), d.vec3f(0, 0, 1), axis === 1);
      bent = across * tilt.x + up * tilt.y;
    }

    const t = std.saturate(corner.across);
    const open =
      std.mix(
        std.mix(d.f32(corner.shade & 3), d.f32((corner.shade >>> 2) & 3), t.x),
        std.mix(d.f32((corner.shade >>> 4) & 3), d.f32((corner.shade >>> 6) & 3), t.x),
        t.y,
      ) / 3;
    const creased = std.mix(open, 0.8, smoothing);
    const material = materials.matte(color * (0.78 + 0.22 * creased));
    // Up close the pattern stands out of the face a little, fading before its grain is finer than
    // a pixel; the roughness widens where the normal changes faster than a pixel can show
    const relief = (detail - 1) * BUMP * std.saturate(1.5 - footprint * 6) * std.select(d.f32(1), d.f32(0), kind === Kind.lamp || leafy(kind)) + farRelief;
    const shaded = std.normalize(bumped(dx, dy, normal, relief) - bent);
    const changing = std.dot(std.dpdx(shaded), std.dpdx(shaded)) + std.dot(std.dpdy(shaded), std.dpdy(shaded));
    const rough = std.mix(roughnessOf(kind), 0.9, smoothing);
    material.roughness = std.sqrt(std.min(rough * rough + std.min(changing * 0.5, 0.18), 1));
    // The sky the volume's air sees, or out in the rings the open the land's look gives earth
    const sky = shelterAt(at + normal * 0.5, std.select(1, look.open, earthen));
    material.occlusion = (0.22 + 0.78 * creased * creased) * sky;
    if (kind === Kind.lamp) material.emission = d.vec3f(1.1, 0.48, 0.12) * (0.1 + pattern.y);
    let lit = shading.shade(material, shading.pointAt(at, shaded));
    if (shown.$.levels === 1) {
      const toward = std.max(0.35, std.dot(facing, std.normalize(d.vec3f(0.4, 0.8, 0.45))));
      lit = TINTS.$[region] * ((0.2 + 0.8 * open) * toward);
    }
    return Seen({ color: d.vec4f(lit, 1) });
  };

  /**
   * Whether a pixel drops where `out` of the face fades out and `1 - into` has yet to fade in, by
   * one threshold per pixel that every pair of levels shares, and that moves on each frame TAA
   * takes so its history blends the pair. With `levels` at 2 the finer level fills each band
   * alone, at 3 the coarser.
   */
  const dropped = (corner: d.Infer<typeof Corner>, out: number, into: number) => {
    'use gpu';
    let gone = out;
    let come = into;
    if (shown.$.levels === 2) {
      gone = std.select(d.f32(0), 1, out >= 1);
      come = std.select(d.f32(0), 1, into >= 1);
    }
    if (shown.$.levels === 3) {
      gone = std.select(d.f32(0), 1, out > 0);
      come = std.select(d.f32(0), 1, into > 0);
    }
    const at = std.floor(corner.position.xy) + 5.588238 * d.f32(shown.$.frame);
    const pattern = std.fract(52.9829189 * std.fract(std.dot(at, d.vec2f(0.06711056, 0.00583715))));
    return pattern < gone || pattern >= come;
  };
  /** How far a corner lies from the eye across the land, the larger of its two ways. */
  const reachOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return reachFrom(corner.world);
  };
  const handing = (reach: number) => {
    'use gpu';
    return std.saturate((reach - HANDOVER[0]) / (HANDOVER[1] - HANDOVER[0]));
  };

  /** Whether the volume's pixel has given way to level 0's ring, over the hand-over band. */
  const volumeDropped = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return dropped(corner, handing(handReachFrom(corner.world)), d.f32(1));
  };

  /**
   * The volume's corners, of the faces nearer than the hand-over or of those in and past it. The
   * near faces draw without dropping pixels, so they keep early depth tests.
   */
  const volumeAt = (band: boolean) => (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corner = at(vertexIndex, instanceIndex);
    const face = listed.$[std.intdiv(vertexIndex, 6)];
    const reach = handReachFrom(d.vec3f(d.f32(face.x), d.f32(face.shade >>> HEIGHT_AT), d.f32(face.z)) + 0.5);
    if (std.select(reach >= HANDOVER[0], reach < HANDOVER[0] - 2, band)) corner.position = d.vec4f(2, 2, 2, 1);
    return corner;
  };

  /**
   * Whether a ring's pixel drops as its level fades out towards the coarser one and in from the
   * finer one, or from the volume; TAA blends the two into one picture.
   */
  const ringDropped = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const region = regionOf(corner.shade);
    const spacing = d.f32(d.u32(1) << (region - 1));
    const reach = reachOf(corner);
    const out = std.select(std.saturate((reach / spacing - FADE) / FADING), d.f32(0), region === REGIONS - 1);
    const into = std.select(handing(handReachFrom(corner.world)), std.saturate(((reach * 2) / spacing - FADE) / FADING), region > 1);
    return dropped(corner, out, into);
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
    for (let region = first; region < end; region++) pass.drawIndirect(draws, region * 16);
  };
  const primitive = { cullMode: 'back' } as const;
  const strip = { topology: 'triangle-strip', cullMode: 'back' } as const;

  draws.write(
    Array.from({ length: REGIONS }, (_, region) => ({
      vertexCount: 0,
      instanceCount: 1,
      firstVertex: region * CAPACITY * 6,
      firstInstance: 0,
    })),
  );

  return {
    /** How many faces each region held when its list was last read back. */
    get counts() {
      const words = counted.latest;
      return Array.from({ length: REGIONS }, (_, region) => (words?.[region * 4] ?? 0) / 6);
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
    /** The volume's faces out where it gives way to level 0's ring. */
    handover: passes.drawing({
      label: 'handover',
      Vertex: Corner,
      at: volumeAt(true),
      cutout: volumeDropped,
      pixelOf,
      color: passes.shaded,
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
     * pixel behind nearer land is shaded, as it would be behind faces that drop pixels.
     */
    fadingDepth: passes.drawing({
      label: 'fading ring depth',
      Vertex: Corner,
      at: fadingAt,
      cutout: ringDropped,
      writeMask: 0,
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
    /** The near regions alone, for the sun's shadow. */
    caster: passes.drawing({
      label: 'face shadows',
      Vertex: Corner,
      at: casterAt,
      primitive,
      draw: drawRegions(0, CASTING),
    }),

    /**
     * Lists the faces of the regions `regions` has a bit for, after the terrain's own passes, and
     * every frame the rings' faces in view.
     */
    record(frame: Frame, regions: number) {
      if (regions !== 0) stale.write(regions);
      for (let region = 0; region < REGIONS; region++) {
        if ((regions >> region) & 1) draws.patch({ [region]: { vertexCount: 0 } });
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
