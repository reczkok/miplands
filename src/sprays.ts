import { cameras, liveLists, materials, passes, shading, type Frame } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { STOREYS, VOLUME } from './cells.ts';
import { AXES, directionOf, type Faces, HEIGHT_AT, KIND_AT, sidesOf, sprayable, sprayedUnder, towards, BOTH } from './faces.ts';
import { GROVE, treeColorOf } from './land.ts';
import { MARGIN, type Terrain } from './terrain.ts';
import { facingEye } from './cards.ts';

/** The volume's faces the list can hold. */
const CAPACITY = 1 << 18;
/**
 * Leaves on a face: two on each of its edges, then the rest over it, twice as many on a face
 * nearer than `THICK[1]`, the extra ones growing in from there to `THICK[0]`.
 */
const LEAVES = 16;
const EDGED = 8;
const THICK = [12, 24] as const;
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
  /** The way out of the crown, bulging about the leaf's middle, and the face's normal it grows from. */
  normal: d.vec3f,
  outward: d.vec3f,
  /** How far along the leaf, from 0 to 1, and across it, from -1 to 1. */
  up: d.f32,
  /** How far it has faded into the face under it, from 0 to 1. */
  faded: d.f32,
  side: d.f32,
  sunlit: d.f32,
  sky: d.f32,
});
const Seen = d.struct({ color: d.vec4f });
const NOWHERE = d.vec4f(0, 0, 2, 1);

const leafSunlit = tgpu.privateVar(d.f32);
const shadeLeaf = tgpu
  .fn([shading.Material, shading.Point], d.vec3f)((material, point) => {
    'use gpu';
    return shading.shade(material, point);
  })
  .with(shading.sunShadow, () => {
    'use gpu';
    return leafSunlit.$;
  });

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
  const listedNear = (i: number) => {
    'use gpu';
    if (i >= faces.volumeCount()) return false;
    const face = faces.volumeFace(i);
    if (!sprayable(where.$.leaves, 0, (face.shade >>> KIND_AT) & 31)) return false;
    const toward = fromEye(i);
    const away = std.length(toward);
    return away < sprayedUnder(where.$.leaves).x && std.dot(toward, cameras.forwardOf(cameras.current.$)) > away * 0.55 - 1.5 && std.dot(d.vec3f(towards(directionOf(face.shape))), toward) < 1;
  };
  const groupOf = (i: number) => {
    'use gpu';
    return std.select(d.u32(0), d.u32(1), std.length(fromEye(i)) < THICK[1]);
  };
  const near = liveLists.create(root, {
    capacity: CAPACITY,
    alive: tgpu.fn([d.u32], d.bool)(listedNear).pipe(eye.inject()),
    group: tgpu.fn([d.u32], d.u32)(groupOf).pipe(eye.inject()),
    draws: [{ vertexCount: LEAVES * 12 }, { vertexCount: LEAVES * 2 * 12 }],
    label: 'sprays',
  });

  const atOf = (group: number) => (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const view = cameras.current.$;
    const face = faces.volumeFace(near.slot(group, instanceIndex));
    const leaf = std.intdiv(vertexIndex, 12);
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
    // Beside the cards their leaves take the tile's leaves' size, so the two read as one tree
    let long = std.select(0.22 + 0.4 * sized * sized, 0.3 + 0.15 * sized, where.$.leaves === BOTH);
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
    const away = std.distance(root, view.position);
    const sprayedTo = sprayedUnder(where.$.leaves);
    const grown = std.saturate((sprayedTo.x - away) / sprayedTo.y);
    const faded = 1 - grown;
    // Nearer than `THICK[0]` the leaves grow larger, and the extra ones grow in towards it
    const nearer = std.saturate((THICK[1] - away) / (THICK[1] - THICK[0]));
    const scale = grown * (1 + 0.3 * nearer) * std.select(d.f32(1), nearer, leaf >= LEAVES);
    // The wind leans their tips, gusts crossing a canopy as they cross a lawn
    let reach = std.normalize(outward * out + lean - d.vec3f(0, droop, 0));
    const gust = perlin2d.sample(root.xz * 0.05 + time.$ * 0.3 * WIND) * 0.5 + 0.35;
    const flutter = perlin2d.sample(root.xz * 0.8 + d.f32(leaf) * 0.37 + time.$ * 1.9) * 0.07;
    reach = std.normalize(reach + d.vec3f(WIND.x, 0, WIND.y) * (gust * 0.35 + flutter * 2) + d.vec3f(0, flutter * 2, 0));
    const turn = randf.sample() * 6.2832;
    const flat = d.vec3f(u) * std.cos(turn) + d.vec3f(v) * std.sin(turn) + outward * 0.2;
    const wide = std.normalize(flat - reach * std.dot(flat, reach) + d.vec3f(1e-4, 0, 0));
    const normal = std.normalize(std.cross(wide, reach));
    // Lit as the crown's mass, as the cards are: the way out of the crown, from the cell's open
    // sides, each leaf bulging a little about its middle
    let crownward = d.vec3f(0, 0.25, 0);
    for (let open = d.u32(0); open < 6; open++) {
      if (openAt(cell + towards(open))) crownward += d.vec3f(towards(open));
    }
    const lit = std.normalize(crownward) + (wide * shape.x + reach * (shape.y - 0.5)) * 0.35;
    const length = long * scale;
    const width = length * std.select(d.f32(0.45), d.f32(0.5), where.$.leaves === BOTH);
    // Each leaf cups a little across its middle
    const world = root + reach * (shape.y * length) + wide * (shape.x * width) + normal * (shape.x * shape.x * width * 0.25);
    if (scale <= 0) {
      return Leaf({ position: NOWHERE, world, color: d.vec3f(), normal: lit, outward, up: 0, faded: 0, side: 0, sunlit: 0, sky: 0 });
    }

    // Shaded by its place in the crown as the face under it is
    const bits = face.shade & 0xff;
    const under = d.f32(bits & 7);
    const over = d.f32((bits >>> 3) & 7);
    const upright = std.abs(outward.y) < 0.5;
    let height = (under + std.saturate(world.y - d.f32(least.y))) / (under + 1 + over);
    if (!upright) height = std.select(under / (under + 1 + over), (under + 1) / (under + 1 + over), outward.y > 0);
    const cap = std.select(std.select(d.f32(1), d.f32(1.12), outward.y > 0.5), d.f32(0.7), outward.y < -0.5);
    const shaded = std.mix(0.5, 1.2, std.smoothstep(0, 1, height)) * cap;
    // Fading, a leaf's tone eases to the face's
    const color = treeColorOf(kind, std.floor(d.vec2f(cell.xz) / GROVE)) * shaded * std.mix(0.82 + 0.36 * randf.sample(), 1, faded);
    return Leaf({
      position: view.viewProjection * d.vec4f(world, 1),
      world,
      color,
      normal: lit,
      outward,
      up: shape.y,
      faded,
      side: shape.x,
      sunlit: shading.sunShare(shading.pointAt(root + outward * 0.3, outward)),
      sky: shelterAt(root + outward * 0.5, d.f32(1)),
    });
  };

  const pixelOf = (leaf: d.Infer<typeof Leaf>) => {
    'use gpu';
    // Fading, a leaf loses its rib and shades as the face under it, so the last cells of the reach meet the flat crowns
    const rib = std.mix(1 - 0.25 * leaf.side * leaf.side + 0.1 * std.saturate(1 - std.abs(leaf.side) * 6), 1, leaf.faded);
    const color = leaf.color * rib * std.mix(0.88 + 0.2 * leaf.up, 1, leaf.faded) * std.mix(0.7, 1, leaf.sky);
    const sun = shading.towardsSun();
    const point = shading.pointAt(leaf.world, facingEye(std.normalize(std.mix(std.normalize(leaf.normal), leaf.outward, leaf.faded)), leaf.world));
    const air = shading.settings();
    const through = std.pow(std.saturate(-std.dot(point.view, sun)), 4) * leaf.sunlit * (1 - leaf.faded);
    const material = materials.matte(color);
    material.occlusion = (0.6 + 0.4 * leaf.up) * leaf.sky;
    leafSunlit.$ = leaf.sunlit;
    const lit = shadeLeaf(material, point) + color * air.sunColor * (air.sunIntensity * through * 0.3);
    return Seen({ color: d.vec4f(lit, 1) });
  };

  return {
    drawings: [0, 1].map((group) =>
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
