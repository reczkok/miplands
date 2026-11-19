import { cameras, liveLists, passes, type Frame } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { STOREYS, VOLUME } from './cells.ts';
import { AXES, directionOf, type Faces, grownLeaf, HEIGHT_AT, oakenLeaf, KIND_AT, leafTrunk, sidesOf, SPRAYED, sprayable, towards } from './faces.ts';
import { GROVE, treeColorOf } from './land.ts';
import { MARGIN, type Terrain } from './terrain.ts';
import * as foliage from './foliage.ts';

/** The volume's faces the list can hold. */
const CAPACITY = 1 << 18;
/**
 * Leaves on a face: two on each of its edges, then the rest over it, twice as many on a face
 * nearer than `THICK[1]`, the extra ones growing in from there to `THICK[0]`.
 */
const EDGED = 8;
/**
 * Leaves a face by its distance: each group's count, the distance it holds from, by group, and how
 * it thins from there to the next group's half, the leaves left growing larger so the cover holds.
 */
const COUNTS = [4, 8, 16, 32] as const;
const TIERS = [56, 44, 32, 16] as const;
const sizeFor = (count: number) => (32 / count) ** 0.45;
/** A recipe tree's leaves thin and give way as a grove's would this many times as far off: its masses are big, their faces many. */
const GROWN_THINS = 1.25;
const thinsOf = (shape: number) => {
  'use gpu';
  return std.select(d.f32(1), GROWN_THINS, grownLeaf(shape));
};
/** The order leaves thin in: the last half of a group's go first, so the half that stays keeps edges and middle. */
const ORDER = tgpu.const(d.arrayOf(d.u32, 32), [0, 2, 4, 6, 8, 9, 10, 11, 1, 3, 5, 7, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]);
/** A leaf's outline, across it from -1 to 1 and along it from 0 to 1, and its four triangles. */
const OUTLINE = tgpu.const(d.arrayOf(d.vec2f, 6), [
  d.vec2f(0, 0),
  d.vec2f(-0.75, 0.2),
  d.vec2f(0.75, 0.2),
  d.vec2f(-0.85, 0.55),
  d.vec2f(0.85, 0.55),
  d.vec2f(0, 1),
]);
const TRIANGLES = tgpu.const(d.arrayOf(d.u32, 12), [0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5]);
/** The grass's wind. */
const WIND = d.vec2f(0.8, 0.6);

const Leaf = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  color: d.vec3f,
  /** The way out of the crown, the leaf's bulge about its middle, and the face's normal it grows from. */
  normal: d.vec3f,
  bend: d.vec3f,
  outward: d.vec3f,
  /** How far along the leaf, from 0 to 1, and across it, from -1 to 1. */
  up: d.f32,
  side: d.f32,
  /** The sun on the leaf and through its crown, and the sky it sees: see `foliage`. */
  sun: d.vec2f,
  sky: d.f32,
  /** 1 on a recipe tree's leaf, which the sunlit ground lights from under. */
  grown: d.f32,
});
const Seen = d.struct({ color: d.vec4f });
const NOWHERE = d.vec4f(0, 0, 2, 1);


/**
 * Creates the sprays: leaves standing out of the crowns' faces near the eye, placed in the vertex
 * shader from the volume's list of faces, swaying on the grass's wind.
 */
export function create(root: TgpuRoot, faces: Faces, terrain: Terrain, time: TgpuUniform<d.F32>, eye: cameras.CameraBase) {
  const { where, voxelAt, shelterAt } = terrain;

  /** Whether cell `p` of the world is air in the volume. */
  const openAt = (p: d.v3i) => {
    'use gpu';
    const at = p - d.vec3i(where.$.levels[0].x + MARGIN, where.$.floor, where.$.levels[0].y + MARGIN);
    return std.all(std.ge(at, d.vec3i())) && std.all(std.lt(at, d.vec3i(VOLUME, STOREYS, VOLUME))) && voxelAt(at) === 0;
  };
  /** Face `i`'s middle, from the eye. */
  const fromEye = (i: number) => {
    'use gpu';
    const face = faces.volumeFace(i);
    const sides = sidesOf(directionOf(face.shape));
    const centre = d.vec3f(d.f32(face.x), d.f32(face.shade >>> HEIGHT_AT), d.f32(face.z)) + d.vec3f(AXES.$[sides.x] + AXES.$[sides.y]) * 0.5;
    return centre - cameras.current.$.position;
  };
  /**
   * Whether a face looks into a pocket of its crown, a dent or a crevice between masses, whose air
   * has three solid cells or more round it and ahead of it: its leaves would hide in there.
   */
  const pocketed = (i: number) => {
    'use gpu';
    const face = faces.volumeFace(i);
    const direction = directionOf(face.shape);
    const step = towards(direction);
    const sides = sidesOf(direction);
    const front = d.vec3i(face.x, d.i32(face.shade >>> HEIGHT_AT), face.z) - std.max(step, d.vec3i()) + step;
    const u = AXES.$[sides.x];
    const v = AXES.$[sides.y];
    let solid = d.u32(0);
    if (!openAt(front + u)) solid += 1;
    if (!openAt(front - u)) solid += 1;
    if (!openAt(front + v)) solid += 1;
    if (!openAt(front - v)) solid += 1;
    if (!openAt(front + step)) solid += 1;
    if (!openAt(front + step * 2)) solid += 1;
    return solid >= 3;
  };
  const listedNear = (i: number) => {
    'use gpu';
    if (i >= faces.volumeCount()) return false;
    const face = faces.volumeFace(i);
    if (!sprayable(0, (face.shade >>> KIND_AT) & 31)) return false;
    const toward = fromEye(i);
    const away = std.length(toward);
    return away * thinsOf(face.shape) < SPRAYED[0] && std.dot(toward, cameras.forwardOf(cameras.current.$)) > away * 0.55 - 1.5 && std.dot(d.vec3f(towards(directionOf(face.shape))), toward) < 1 && !pocketed(i);
  };
  const groupOf = (i: number) => {
    'use gpu';
    const shape = faces.volumeFace(i).shape;
    const away = std.length(fromEye(i)) * thinsOf(shape);
    const group = std.select(std.select(std.select(d.u32(0), d.u32(1), away < TIERS[0]), d.u32(2), away < TIERS[1]), d.u32(3), away < TIERS[2]);
    // A world oak's faces, whole woods of them, take half the leaves a face would, each larger
    return std.select(group, std.max(group, 1) - 1, oakenLeaf(shape));
  };
  const near = liveLists.create(root, {
    capacity: CAPACITY,
    alive: tgpu.fn([d.u32], d.bool)(listedNear).pipe(eye.inject()),
    group: tgpu.fn([d.u32], d.u32)(groupOf).pipe(eye.inject()),
    draws: COUNTS.map((count) => ({ vertexCount: count * 12 })),
    label: 'sprays',
  });

  const atOf = (group: number) => {
    const count = COUNTS[group]!;
    const half = count / 2;
    const lo = group === 3 ? TIERS[3] : TIERS[group]!;
    const hi = group === 3 ? TIERS[2] : group === 0 ? 1e4 : TIERS[group - 1]!;
    const [sizeHalf, sizeAll] = [sizeFor(half), sizeFor(count)];
    return (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const view = cameras.current.$;
    const face = faces.volumeFace(near.slot(group, instanceIndex));
    const nth = std.intdiv(vertexIndex, 12);
    const leaf = ORDER.$[nth];
    const shape = OUTLINE.$[TRIANGLES.$[vertexIndex % 12]];
    const direction = directionOf(face.shape);
    const kind = (face.shade >>> KIND_AT) & 31;
    const step = towards(direction);
    const outward = d.vec3f(step);
    const sides = sidesOf(direction);
    const u = AXES.$[sides.x];
    const v = AXES.$[sides.y];
    const least = d.vec3i(face.x, d.i32(face.shade >>> HEIGHT_AT), face.z);
    const cell = least - std.max(step, d.vec3i());

    const top = outward.y > 0.5;
    const hanging = std.abs(outward.y) < 0.5;
    // Pairs of leaves over a face share a root now and then, a small cluster
    randf.seed3(d.vec3f(cell) + d.vec3f(d.f32(direction) * 0.173, d.f32(leaf >>> 1) * 0.0617, 0.71));
    const paired = randf.sample() < 0.35;
    const shared = d.vec2f(0.1 + 0.8 * randf.sample(), 0.1 + 0.8 * randf.sample());
    randf.seed3(d.vec3f(cell) + d.vec3f(d.f32(direction) * 0.173, d.f32(leaf) * 0.0617, 0.31));
    let spot = d.vec2f(0.1 + 0.8 * randf.sample(), 0.1 + 0.8 * randf.sample());
    if (paired) spot = shared + (spot - 0.5) * 0.16;
    // A top's leaves lie flat to catch the sun, a side's hang, an underside's droop
    let lean = d.vec3f(d.vec3f(u) * (randf.sample() * 1.4 - 0.7) + d.vec3f(v) * (randf.sample() * 1.4 - 0.7));
    const sized = randf.sample();
    let long = 0.3 + 0.15 * sized;
    let out = std.select(std.select(d.f32(0.85), d.f32(0.6), hanging), d.f32(0.3), top);
    let droop = std.select(d.f32(0), d.f32(0.5), hanging);
    if (leaf < EDGED) {
      // Two leaves to an edge. Over a step of the crown both straddle the edge, leaning out along
      // the corner's diagonal; where the crown ends there one hangs over the edge instead
      const edge = leaf >>> 1;
      const along = d.f32(leaf & 1) * 0.5 + 0.1 + 0.3 * randf.sample();
      const high = (edge & 1) === 0;
      const beside = std.select(v, u, edge < 2) * std.select(d.i32(-1), d.i32(1), high);
      if (openAt(cell + beside)) {
        const rim = (leaf & 1) === 1 && openAt(cell + beside - step);
        const inset = std.select(d.f32(0), 0.05 + 0.15 * randf.sample(), rim);
        const across = std.select(inset, 1 - inset, high);
        spot = std.select(d.vec2f(along, across), d.vec2f(across, along), edge < 2);
        if (rim) {
          lean = d.vec3f(beside) * 1.1 + lean * 0.3;
          out = 0.45;
        } else {
          lean = d.vec3f(beside) + lean * 0.35;
          out = 1;
          droop = droop * 0.5;
        }
        long = (0.32 + 0.16 * randf.sample()) * 1.35;
      }
    }
    const root = d.vec3f(least) + d.vec3f(u) * spot.x + d.vec3f(v) * spot.y - outward * 0.04;
    const away = std.distance(root, view.position) * thinsOf(face.shape);
    // The leaves give way one by one across the last stretch of their reach, each at its own distance
    const crossing = std.saturate((away - (SPRAYED[0] - SPRAYED[1])) / SPRAYED[1]);
    const fadeAt = std.mix(0.1, 0.9, randf.sample());
    const grown = std.saturate((fadeAt - crossing) * 5 + 0.5);
    // Further off a face's last half of leaves goes, the rest growing to keep its cover
    const thinned = std.saturate((hi - away) / (hi - lo));
    const nearer = std.saturate((TIERS[2] - away) / (TIERS[2] - TIERS[3]));
    const scale = grown * (1 + 0.3 * nearer) * std.mix(sizeHalf, sizeAll, thinned) * std.select(d.f32(1), thinned, nth >= half);
    // The wind leans their tips, gusts crossing a canopy as they cross a lawn
    let reach = std.normalize(outward * out + lean - d.vec3f(0, droop, 0));
    const gust = perlin2d.sample(root.xz * 0.05 + time.$ * 0.3 * WIND) * 0.5 + 0.35;
    const flutter = perlin2d.sample(root.xz * 0.8 + d.f32(leaf) * 0.37 + time.$ * 1.9) * 0.07;
    reach = std.normalize(reach + d.vec3f(WIND.x, 0, WIND.y) * (gust * 0.35 + flutter * 2) + d.vec3f(0, flutter * 2, 0));
    const turn = randf.sample() * 6.2832;
    const flat = d.vec3f(u) * std.cos(turn) + d.vec3f(v) * std.sin(turn) + outward * 0.2;
    const wide = std.normalize(flat - reach * std.dot(flat, reach) + d.vec3f(1e-4, 0, 0));
    const normal = std.normalize(std.cross(wide, reach));
    // Lit as the crown's mass, each leaf bulging a little about its middle
    const bend = (wide * shape.x + reach * (shape.y - 0.5)) * 0.35;
    const length = long * scale;
    const width = length * 0.5;
    // Each leaf cups a little across its middle
    const world = root + reach * (shape.y * length) + wide * (shape.x * width) + normal * (shape.x * shape.x * width * 0.25);
    if (scale <= 0) {
      return Leaf({ position: NOWHERE, world, color: d.vec3f(), normal: outward, bend, outward, up: 0, side: 0, sun: d.vec2f(), sky: 0, grown: 0 });
    }

    // Shaded by its place in the crown as the face under it is
    const bits = face.shade & 0xff;
    const under = d.f32(bits & 7);
    const over = d.f32((bits >>> 3) & 7);
    const upright = std.abs(outward.y) < 0.5;
    let height = (under + std.saturate(world.y - d.f32(least.y))) / (under + 1 + over);
    if (!upright) height = std.select(under / (under + 1 + over), (under + 1) / (under + 1 + over), outward.y > 0);
    const way = foliage.crownWayAt(root, std.select(foliage.trunkNear(root.xz), leafTrunk(face.shape, root.xz), grownLeaf(face.shape)), outward, height);
    const color = foliage.leafColorOf(treeColorOf(kind, std.floor(d.vec2f(cell.xz) / GROVE)), randf.sample(), d.f32(1), d.f32(1));
    return Leaf({
      position: view.viewProjection * d.vec4f(world, 1),
      world,
      color,
      normal: way,
      bend,
      outward,
      up: shape.y,
      side: shape.x,
      sun: foliage.sunOf(d.vec3f(cell) + 0.5, outward, (1 - height) * (under + 1 + over)),
      sky: foliage.skyOf(height, shelterAt(root + outward * 0.5, d.f32(1))),
      grown: std.select(d.f32(0), d.f32(1), grownLeaf(face.shape)),
    });
  };
  };

  const pixelOf = (leaf: d.Infer<typeof Leaf>) => {
    'use gpu';
    const color = leaf.color * foliage.ribOf(leaf.side, leaf.up);
    return Seen({ color: d.vec4f(foliage.leafLit(color, leaf.world, std.normalize(leaf.normal), leaf.bend, leaf.sun, leaf.sky, foliage.WRAP) + foliage.groundLight(color, leaf.normal) * leaf.grown, 1) });
  };

  return {
    drawings: COUNTS.map((_, group) =>
      passes.drawing({
        label: `sprays ${group}`,
        Vertex: Leaf,
        at: atOf(group),
        pixelOf,
        color: passes.shaded,
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        draw: (pass) => near.draw(pass, group),
      }),
    ),
    /** Lists the crowns' faces near the eye, after the faces list the volume. */
    record(frame: Frame) {
      const pass = frame.encoder.beginComputePass();
      near.compact(pass);
      pass.end();
    },
    initAsync: () => near.initAsync(),
    destroy() {
      near.destroy();
    },
  };
}
