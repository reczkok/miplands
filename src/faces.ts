import {
  cameras,
  images,
  materials,
  passes,
  readback,
  shading,
  type Frame,
} from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRenderCommands, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { CEILING, Kind, VOLUME } from './cells.ts';
import { clumpOf, COLORS, dryOf, heightOf, kindOf, LAWN, treeOf } from './land.ts';
import { LEVELS, MARGIN, SPAN, type Terrain } from './terrain.ts';

/** The volume, then each level's ring. */
export const REGIONS = LEVELS + 1;
/** Faces a region can hold: a ring's cells with every side open, and their trees. */
const CAPACITY = 1 << 18;
/** The regions near enough to cast a shadow: the volume and the two finest rings. */
const CASTING = 3;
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
 * distances from the eye, in cells: well inside the volume's side wherever it stands, so the
 * hand-over stays where it is when the volume moves.
 */
const HANDOVER = [40, 50] as const;

/**
 * A rectangle: the column of its least corner; then that corner's height, its two sizes less
 * one, its direction and its kind; then the occlusion of its four corners and its dryness.
 */
const Face = d.struct({ x: d.i32, z: d.i32, shape: d.u32, shade: d.u32 });
const Draw = d.struct({
  vertexCount: d.atomic(d.u32),
  instanceCount: d.u32,
  firstVertex: d.u32,
  firstInstance: d.u32,
});

export const AXES = tgpu.const(d.arrayOf(d.vec3i, 3), [d.vec3i(1, 0, 0), d.vec3i(0, 1, 0), d.vec3i(0, 0, 1)]);
/** Occlusion of a face whose corners are all open. */
const OPEN = 0xff;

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

const PALETTE = tgpu.const(d.arrayOf(d.vec3f, COLORS.length), COLORS);
const STRAW = d.vec3f(0.3, 0.25, 0.08);
/** The colour of turf, from lush at 0 to dry at 1. */
export const turfOf = (dry: number) => {
  'use gpu';
  return std.mix(PALETTE.$[Kind.grass], STRAW, dry);
};

const TINTS = tgpu.const(d.arrayOf(d.vec3f, REGIONS), [
  d.vec3f(0.9, 0.9, 0.9),
  d.vec3f(1, 0.25, 0.2),
  d.vec3f(1, 0.75, 0.1),
  d.vec3f(0.2, 0.9, 0.3),
  d.vec3f(0.15, 0.6, 1),
  d.vec3f(0.7, 0.3, 1),
  d.vec3f(1, 0.4, 0.75),
  d.vec3f(0.9, 0.9, 0.35),
]);

const Corner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /** Where the pixel lies between the face's corners, in cells from its first. */
  across: d.vec2f,
  /** How far the pixel lies under the top of a ring's side. */
  below: d.f32,
  shape: d.u32,
  /** The face's shade, then its region. */
  shade: d.u32,
});
const Seen = d.struct({ color: d.vec4f });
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
  showLevels: TgpuUniform<d.U32>,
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
  const cells = terrain.volume.as('readonly');
  const { where } = terrain;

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
      shape: d.u32(corner.y) | (sizes.x << 9) | (sizes.y << 18) | (direction << 27),
      shade: shade | (kind << 13),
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

  const voxelAt = tgpu.fn([d.vec3i], d.u32)((p) => {
    'use gpu';
    const cell = d.u32(p.x + VOLUME * (p.z + VOLUME * p.y));
    return (cells.$.voxels[cell >>> 2] >>> ((cell & 3) * 8)) & 0xff;
  });

  const columnAt = tgpu.fn([d.u32, d.vec2i], d.u32)((level, cell) => {
    'use gpu';
    const held = std.clamp(cell, d.vec2i(), d.vec2i(SPAN - 1));
    return map.$[(level * SPAN + d.u32(held.y)) * SPAN + d.u32(held.x)];
  });

  /** Whether a cell of the volume is filled, or one just beside it, as level 0's columns say. */
  const solidAt = tgpu.fn([d.vec3i], d.bool)((p) => {
    'use gpu';
    if (p.y < 0) return true;
    if (p.y >= CEILING) return false;
    if (std.any(std.lt(p.xz, d.vec2i())) || std.any(std.ge(p.xz, d.vec2i(VOLUME)))) {
      return p.y < heightOf(columnAt(0, p.xz + MARGIN));
    }
    return voxelAt(p) !== 0;
  });

  const listVolume = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8, 4],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME || id.z >= CEILING) return;
      const p = d.vec3i(d.i32(id.x), d.i32(id.z), d.i32(id.y));
      const kind = voxelAt(p);
      if (kind === 0) return;
      const corner = d.vec3i(cells.$.origin.x, 0, cells.$.origin.y);
      const dry = d.u32(dryOf(columnAt(0, p.xz + MARGIN)) * 31) << 8;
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
        const leafy = kind === Kind.leaf || (kind >= Kind.fir && kind <= Kind.rust);
        emit(0, least, direction, d.vec2i(1), kind, std.select(occlusion, d.u32(OPEN), leafy) | dry);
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
      const dry = d.u32(dryOf(column) * 31) << 8;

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
      emit(region, low, 2, d.vec2i(spacing), kind, occlusion | dry);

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
        const foot = low + d.vec3i(tree.offset.x, 0, tree.offset.y);
        // The crowns of `land.treeAt` in a few boxes each
        const tall = tree.tall;
        const leaf = tree.leaf;
        if (leaf === Kind.fir) {
          box(region, foot, d.vec3i(1, tall, 1), 0x33, Kind.wood, 0xaa);
          box(region, foot + d.vec3i(-2, 2, -2), d.vec3i(5, 2, 5), 0x3f, leaf, OPEN);
          box(region, foot + d.vec3i(-1, 4, -1), d.vec3i(3, tall - 3, 3), 0x37, leaf, OPEN);
          box(region, foot + d.vec3i(0, tall + 1, 0), d.vec3i(1, 1, 1), 0x37, leaf, OPEN);
        } else if (leaf === Kind.birch) {
          box(region, foot, d.vec3i(1, tall - 2, 1), 0x33, Kind.bark, 0xaa);
          box(region, foot + d.vec3i(-1, tall - 2, -1), d.vec3i(3, 4, 3), 0x3f, leaf, OPEN);
        } else {
          box(region, foot, d.vec3i(1, tall - 2, 1), 0x33, Kind.wood, 0xaa);
          box(region, foot + d.vec3i(-2, tall - 2, -2), d.vec3i(5, 3, 5), 0x3f, leaf, OPEN);
          box(region, foot + d.vec3i(-3, tall - 1, -1), d.vec3i(7, 1, 3), 0x0f, leaf, OPEN);
          box(region, foot + d.vec3i(-1, tall - 1, -3), d.vec3i(3, 1, 7), 0x3c, leaf, OPEN);
          box(region, foot + d.vec3i(-1, tall + 1, -1), d.vec3i(3, 1, 3), 0x37, leaf, OPEN);
        }
      }
    }),
  });

  const at = (vertexIndex: number, _instanceIndex: number) => {
    'use gpu';
    const index = std.intdiv(vertexIndex, 6);
    const face = listed.$[index];
    const uv = cornerOf(vertexIndex);
    const size = d.vec2f(d.f32((face.shape >>> 9) & 0x1ff), d.f32((face.shape >>> 18) & 0x1ff)) + 1;
    const direction = (face.shape >>> 27) & 7;
    const along = sidesOf(direction);
    const world =
      d.vec3f(d.f32(face.x), d.f32(face.shape & 0x1ff), d.f32(face.z)) +
      d.vec3f(AXES.$[along.x]) * (uv.x * size.x) +
      d.vec3f(AXES.$[along.y]) * (uv.y * size.y);
    const region = std.intdiv(index, CAPACITY);
    const cell = d.f32(d.u32(1) << d.u32(std.max(d.i32(region) - 1, 0)));
    // Up a ring's side, how far each corner lies under its top
    const tall = std.select(size.y, size.x, along.x === 1);
    const up = std.select(uv.y, uv.x, along.x === 1);
    const side = region > 0 && axisOf(direction) !== 1;
    return Corner({
      position: cameras.current.$.viewProjection * d.vec4f(world, 1),
      world,
      // Corners shade a cell's width of the face, so a tall side darkens only at its foot
      across: (uv * size) / std.min(size, d.vec2f(cell)),
      below: std.select(d.f32(0), tall * (1 - up), side),
      shape: face.shape,
      shade: face.shade | (region << 17),
    });
  };

  /** The land's slope under a point, from the heights of its level's columns either side. */
  const slopeAt = (level: number, xz: d.v2f) => {
    'use gpu';
    const spacing = d.f32(d.i32(1) << d.u32(level));
    const cell = d.vec2i(std.floor((xz - d.vec2f(where.$.levels[level].xy)) / spacing));
    const across = d.f32(heightOf(columnAt(d.u32(level), cell + d.vec2i(1, 0))) - heightOf(columnAt(d.u32(level), cell - d.vec2i(1, 0))));
    const along = d.f32(heightOf(columnAt(d.u32(level), cell + d.vec2i(0, 1))) - heightOf(columnAt(d.u32(level), cell - d.vec2i(0, 1))));
    return std.normalize(d.vec3f(-across, spacing * 2, -along));
  };

  const pixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const direction = (corner.shape >>> 27) & 7;
    const axis = axisOf(direction);
    const region = corner.shade >>> 17;
    const cell = d.f32(d.u32(1) << d.u32(std.max(d.i32(region) - 1, 0)));
    // Where a cell shrinks to a few pixels, its steps shade as the slope they make, so a far
    // mountain shows its form rather than stripes of lit tops and dark sides
    const smoothing = std.saturate(3 - cell / std.length(std.fwidth(corner.world))) * std.select(d.f32(0), d.f32(1), region > 0);
    const facing = d.vec3f(towards(direction));
    let normal = std.copy(facing);
    if (smoothing > 0) normal = std.normalize(std.mix(facing, slopeAt(d.i32(region) - 1, corner.world.xz), smoothing));
    let kind = (corner.shade >>> 13) & 0xf;
    // A ring's side shows what a column holds under its top: soil, then stone
    if (kind < Kind.lamp || kind === Kind.snow) {
      if (corner.below > 4) kind = Kind.stone;
      else if (corner.below > 1 && kind === Kind.grass) kind = Kind.soil;
    }

    // The pattern of a block's face, a cell of it to a world cell; a grass cell's sides and a
    // trunk's ends have patterns of their own
    const at = corner.world;
    let uv = d.vec2f(at.x, -at.y);
    if (axis === 0) uv = d.vec2f(at.z, -at.y);
    if (axis === 1) uv = d.vec2f(at.x, at.z);
    let layer = d.i32(kind);
    if (kind === Kind.ash) layer = Kind.stone;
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

    let color = d.vec3f(PALETTE.$[kind]);
    if (kind === Kind.grass) {
      // A grass cell's sides show the soil under a fringe of its turf
      color = std.mix(PALETTE.$[Kind.soil], turfOf(d.f32((corner.shade >>> 8) & 0x1f) / 31), std.select(pattern.y, 1, axis === 1));
    }
    if (kind === Kind.lamp) color = std.mix(PALETTE.$[Kind.wood], color, pattern.y);
    if (kind === Kind.clay) {
      // Red rock lies in bands a few cells thick, each its own shade from rust to pale
      randf.seed2(d.vec2f(std.floor(at.y / 3 - facing.y * 0.1), 7.7));
      color *= 0.6 + 0.65 * randf.sample();
    }
    color *= std.max(1 + (detail - 1) * std.select(2.8, 2.2, aligned), 0.35);
    // Each block differs a little in tone from the next
    randf.seed3(std.floor((corner.world - facing * 0.5) / cell));
    color *= 0.96 + randf.sample() * 0.08;

    const t = std.saturate(corner.across);
    const open =
      std.mix(
        std.mix(d.f32(corner.shade & 3), d.f32((corner.shade >>> 2) & 3), t.x),
        std.mix(d.f32((corner.shade >>> 4) & 3), d.f32((corner.shade >>> 6) & 3), t.x),
        t.y,
      ) / 3;

    // Turf under the thick lawn near the eye lies in the blades' shade
    const near = std.saturate((LAWN - std.distance(at.xz, cameras.current.$.position.xz)) / (LAWN * 0.4));
    if (kind === Kind.grass && axis === 1 && near > 0) {
      color *= 1 - 0.55 * near * std.saturate(clumpOf(std.floor(at.xz)) - 0.35);
    }
    const creased = std.mix(open, 0.8, smoothing);
    const material = materials.matte(color * (0.78 + 0.22 * creased));
    material.occlusion = 0.22 + 0.78 * creased * creased;
    if (kind === Kind.lamp) material.emission = d.vec3f(1.1, 0.48, 0.12) * (0.1 + pattern.y);
    let lit = shading.shade(material, shading.pointAt(corner.world, normal));
    if (showLevels.$ === 1) {
      const toward = std.max(0.35, std.dot(facing, std.normalize(d.vec3f(0.4, 0.8, 0.45))));
      lit = TINTS.$[region] * ((0.2 + 0.8 * open) * toward);
    }
    return Seen({ color: d.vec4f(lit, 1) });
  };

  /** Drops a pixel by a still pattern on the screen where `out` of the face fades out and `1 - into` has yet to fade in. */
  const dither = (corner: d.Infer<typeof Corner>, out: number, into: number) => {
    'use gpu';
    const pattern = std.fract(52.9829189 * std.fract(std.dot(corner.position.xy, d.vec2f(0.06711056, 0.00583715))));
    if (pattern < out || pattern >= into) {
      std.discard();
    }
  };
  /** How far a corner lies from the eye across the land, the larger of its two ways. */
  const reachOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const eye = cameras.current.$.position;
    return std.max(std.abs(corner.world.x - eye.x), std.abs(corner.world.z - eye.z));
  };
  const handing = (reach: number) => {
    'use gpu';
    return std.saturate((reach - HANDOVER[0]) / (HANDOVER[1] - HANDOVER[0]));
  };

  /** The volume's pixel, given way to level 0's ring over the hand-over band. */
  const volumePixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    dither(corner, handing(reachOf(corner)), d.f32(1));
    return pixelOf(corner);
  };

  /**
   * The volume's corners, of the faces nearer than the hand-over or of those in and past it. The
   * near faces draw without dropping pixels, so they keep early depth tests.
   */
  const volumeAt = (band: boolean) => (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corner = at(vertexIndex, instanceIndex);
    const face = listed.$[std.intdiv(vertexIndex, 6)];
    const eye = cameras.current.$.position;
    const reach = std.max(std.abs(d.f32(face.x) + 0.5 - eye.x), std.abs(d.f32(face.z) + 0.5 - eye.z));
    if (std.select(reach >= HANDOVER[0], reach < HANDOVER[0] - 2, band)) corner.position = d.vec4f(2, 2, 2, 1);
    return corner;
  };

  /**
   * A ring's pixel, kept or dropped as its level fades out towards the coarser one and in from the
   * finer one, or from the volume; TAA blends the two into one picture.
   */
  const ringPixelOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const region = corner.shade >>> 17;
    const spacing = d.f32(d.u32(1) << (region - 1));
    const reach = reachOf(corner);
    const out = std.select(std.saturate((reach / spacing - FADE) / FADING), d.f32(0), region === REGIONS - 1);
    const into = std.select(handing(reach), std.saturate(((reach * 2) / spacing - FADE) / FADING), region > 1);
    dither(corner, out, into);
    return pixelOf(corner);
  };

  /**
   * A face's corner for the sun's shadow. A ring casts only outside the finer level's square, and
   * level 0's outside the volume, so what casts is the finest land wherever it stands.
   */
  const casterAt = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const corner = at(vertexIndex, instanceIndex);
    const region = d.i32(corner.shade >>> 17);
    if (region > 0) {
      const face = listed.$[std.intdiv(vertexIndex, 6)];
      // A side facing the positive way lies on the far side of its cell
      const lifted = std.max(towards((face.shape >>> 27) & 7).xz, d.vec2i()) * (d.i32(1) << d.u32(region - 1));
      let low = where.$.levels[0].xy + MARGIN;
      let side = d.i32(VOLUME);
      if (region > 1) {
        low = where.$.levels[region - 2].xy;
        side = SPAN << d.u32(region - 2);
      }
      const cell = d.vec2i(face.x, face.z) - lifted - low;
      if (std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(side)))) {
        corner.position = d.vec4f(2, 2, 2, 1);
      }
    }
    return corner;
  };

  const drawRegions = (first: number, end: number) => (pass: TgpuRenderCommands) => {
    for (let region = first; region < end; region++) pass.drawIndirect(draws, region * 16);
  };
  const primitive = { cullMode: 'back' } as const;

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
      pixelOf: volumePixelOf,
      color: passes.shaded,
      primitive,
      draw: drawRegions(0, 1),
    }),
    /** The rings' faces, which fade from each level into the next. */
    rings: passes.drawing({
      label: 'rings',
      Vertex: Corner,
      at,
      pixelOf: ringPixelOf,
      color: passes.shaded,
      primitive,
      draw: drawRegions(1, REGIONS),
    }),
    /** The near regions alone, for the sun's shadow. */
    caster: passes.drawing({
      label: 'face shadows',
      Vertex: Corner,
      at: casterAt,
      primitive,
      draw: drawRegions(0, CASTING),
    }),

    /** Lists the faces of the regions `regions` has a bit for, after the terrain's own passes. */
    record(frame: Frame, regions: number) {
      if (regions === 0) return;
      stale.write(regions);
      for (let region = 0; region < REGIONS; region++) {
        if ((regions >> region) & 1) draws.patch({ [region]: { vertexCount: 0 } });
      }
      const pass = frame.encoder.beginComputePass();
      if (regions & 1) listVolume.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8, CEILING / 4);
      if (regions >> 1) listRings.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
      pass.end();
      counted.request();
      counted.capture(frame);
    },

    initAsync: () => Promise.all([listVolume.initAsync(), listRings.initAsync()]),

    destroy() {
      for (const made of [list, draws, counted, texture]) made.destroy();
    },
  };
}

export type Faces = ReturnType<typeof create>;
