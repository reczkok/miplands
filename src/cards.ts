import { cameras, liveLists, materials, passes, shading, type Frame } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { Kind, STOREYS, VOLUME } from './cells.ts';
import { BOTH, CARDED, CARDS, CROSSED, cornerOf, directionOf, type Faces, HEIGHT_AT, KIND_AT, towards } from './faces.ts';
import { GROVE, leafy, treeColorOf } from './land.ts';
import { MARGIN, type Terrain } from './terrain.ts';
import { SPAN } from './leaftile.ts';

/** The volume's faces the list can hold. */
const CAPACITY = 1 << 18;
const REACH = CARDED;
/**
 * A card's half width along its cell's diagonal, and how far it reaches over and under its cell,
 * each from the least to the most a cell's cards take: so a crown's leaves reach up to half a cell
 * past its cubes, more in some cells than others.
 */
const HALF = [1, 1.45] as const;
const OVER = [0.2, 0.5] as const;
/** About half a leaf's length, in cells: a leaf whose middle lies nearer a card's edge would be cut by it. */
const LEAF = 0.22;
/** The grass's wind. */
const WIND = d.vec2f(0.8, 0.6);

const Card = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  color: d.vec3f,
  /** Where the card lies on the leaf tile, and on the card itself, in cells from its middle, and its half sizes. */
  tile: d.vec2f,
  local: d.vec2f,
  extent: d.vec2f,
  /** The tile's mip level at the card's distance, and how squarely the card faces the eye. */
  lod: d.f32,
  facing: d.f32,
  /** The card's way across, and the way out of its crown. */
  across: d.vec3f,
  outward: d.vec3f,
  sunlit: d.f32,
  sky: d.f32,
});
const Seen = d.struct({ color: d.vec4f });
const NOWHERE = d.vec4f(0, 0, 2, 1);

/**
 * `normal` turned towards the eye where it faces away from it: leaves on a crown's far side, whose
 * way out leads away from the eye, would otherwise catch only the grazing sky.
 */
export const facingEye = (normal: d.v3f, world: d.v3f) => {
  'use gpu';
  const toEye = std.normalize(cameras.current.$.position - world);
  return std.normalize(normal + toEye * std.max(0.35 - std.dot(normal, toEye), 0));
};

const cardSunlit = tgpu.privateVar(d.f32);
const shadeCard = tgpu
  .fn([shading.Material, shading.Point], d.vec3f)((material, point) => {
    'use gpu';
    return shading.shade(material, point);
  })
  .with(shading.sunShadow, () => {
    'use gpu';
    return cardSunlit.$;
  });

/**
 * Creates the cards: two crossed upright planes on the diagonals of each leaf cell on a crown's
 * surface near the eye, cut out by the leaf tile and lit as the crown's mass.
 */
export function create(root: TgpuRoot, faces: Faces, terrain: Terrain, time: TgpuUniform<d.F32>, eye: cameras.CameraBase) {
  const { where, voxelAt, shelterAt } = terrain;

  /** Whether cell `p` of the world is air in the volume. */
  const openAt = (p: d.v3i) => {
    'use gpu';
    const at = p - d.vec3i(where.$.levels[0].x + MARGIN, where.$.floor, where.$.levels[0].y + MARGIN);
    return std.all(std.ge(at, d.vec3i())) && std.all(std.lt(at, d.vec3i(VOLUME, STOREYS, VOLUME))) && voxelAt(at) === 0;
  };
  /** The cell face `i` belongs to. */
  const cellOf = (i: number) => {
    'use gpu';
    const face = faces.volumeFace(i);
    const least = d.vec3i(face.x, d.i32(face.shade >>> HEIGHT_AT), face.z);
    return least - std.max(towards(directionOf(face.shape)), d.vec3i());
  };
  /** A cell carries its cards on its first open face, so it carries them once. */
  const listedNear = (i: number) => {
    'use gpu';
    if ((where.$.leaves !== CARDS && where.$.leaves !== BOTH) || i >= faces.volumeCount()) return false;
    const face = faces.volumeFace(i);
    const kind = (face.shade >>> KIND_AT) & 31;
    if (!leafy(kind) || kind === Kind.fir) return false;
    const cell = cellOf(i);
    const toward = d.vec3f(cell) + 0.5 - cameras.current.$.position;
    const away = std.length(toward);
    if (away > REACH[0] || (where.$.leaves === BOTH && away < CROSSED[0] - CROSSED[1] - 1) || std.dot(toward, cameras.forwardOf(cameras.current.$)) < away * 0.55 - 2) return false;
    const direction = directionOf(face.shape);
    for (let earlier = d.u32(0); earlier < direction; earlier++) {
      if (openAt(cell + towards(earlier))) return false;
    }
    return true;
  };
  const near = liveLists.create(root, {
    capacity: CAPACITY,
    alive: tgpu.fn([d.u32], d.bool)(listedNear).pipe(eye.inject()),
    draws: [{ vertexCount: 12 }],
    label: 'cards',
  });

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const view = cameras.current.$;
    const index = near.slot(0, instanceIndex);
    const face = faces.volumeFace(index);
    const kind = (face.shade >>> KIND_AT) & 31;
    const cell = cellOf(index);
    const centre = d.vec3f(cell) + 0.5;
    const card = std.intdiv(vertexIndex, 6);
    const corner = cornerOf(vertexIndex);

    randf.seed3(d.vec3f(cell) + d.vec3f(d.f32(card) * 0.37, 0.11, 0.53));
    const turn = std.select(d.f32(-0.785), d.f32(0.785), card === 0) + (randf.sample() - 0.5) * 0.7;
    const extent = d.vec2f(std.mix(HALF[0], HALF[1], randf.sample()), 0.5 + std.mix(OVER[0], OVER[1], randf.sample()));
    const lifted = randf.sample();
    const across = d.vec3f(std.cos(turn), 0, std.sin(turn));
    const away = std.distance(centre, view.position);
    // Over the last of the reach a card shrinks until it lies inside its cell
    const grown = std.saturate((REACH[0] - away) / REACH[1]);
    // Under both, nearer in it shrinks to nothing as the sprays grow over the same stretch
    const crossed = std.select(d.f32(1), std.saturate((away - (CROSSED[0] - CROSSED[1])) / CROSSED[1]), where.$.leaves === BOTH);
    const size = std.mix(0.35, 1, grown) * crossed;
    const local = (corner * 2 - 1) * extent;
    const x = local.x * size;
    const y = local.y * size;
    // Its outer edge shears on the grass's gust; its root, the cell's middle, stays
    const gust = perlin2d.sample(centre.xz * 0.05 + time.$ * 0.3 * WIND) * 0.5 + 0.35;
    const flutter = perlin2d.sample(centre.xz * 0.8 + d.f32(card) * 3.7 + time.$ * 1.9) * 0.07;
    const shear = (std.abs(x) + std.max(y, 0)) * (gust * 0.22 + flutter);
    if (away > REACH[0] + 2) {
      return Card({ position: NOWHERE, world: centre, color: d.vec3f(), tile: d.vec2f(), local: d.vec2f(), extent, lod: 0, facing: 0, across, outward: d.vec3f(), sunlit: 0, sky: 0 });
    }
    // The way out of the crown, from the cell's open sides; a card stands a little out along it
    let out = d.vec3f(0, 0.25, 0);
    for (let direction = d.u32(0); direction < 6; direction++) {
      if (openAt(cell + towards(direction))) out += d.vec3f(towards(direction));
    }
    const outward = std.normalize(out);
    const world = centre + outward * (0.15 * lifted * size) + across * x + d.vec3f(0, y, 0) + d.vec3f(WIND.x, flutter * 0.5, WIND.y) * shear;
    // Shaded by its place in the crown, as the cell's faces are
    const bits = face.shade & 0xff;
    const under = d.f32(bits & 7);
    const over = d.f32((bits >>> 3) & 7);
    const height = std.saturate((under + 0.5 + y) / (under + 1 + over));
    const color = treeColorOf(kind, std.floor(d.vec2f(cell.xz) / GROVE)) * std.mix(0.5, 1.2, std.smoothstep(0, 1, height));
    const offset = d.vec2f(randf.sample(), randf.sample()) * 8;
    return Card({
      position: view.viewProjection * d.vec4f(world, 1),
      world,
      color,
      tile: d.vec2f(local.x, -local.y) + offset,
      local,
      extent,
      lod: std.max(std.log2(std.max(away, 1) * 0.103) + 0.3, 0),
      facing: std.abs(std.dot(d.vec3f(-across.z, 0, across.x), std.normalize(view.position - centre))),
      across,
      outward,
      sunlit: shading.sunShare(shading.pointAt(centre + outward * 0.6, outward)),
      sky: shelterAt(centre + outward * 0.8, d.f32(1)),
    });
  };

  /** Where on the card the middle of the leaf a tile texel shows lies, in cells from the card's middle. */
  const leafMiddle = (card: d.Infer<typeof Card>, tile: d.v4f) => {
    'use gpu';
    const off = (tile.zw - 0.5) * (2 * SPAN);
    return d.vec2f(card.local.x + off.x, card.local.y - off.y);
  };
  /** How far a point of a card lies inside its edge, in cells. */
  const insideOf = (card: d.Infer<typeof Card>, at: d.v2f) => {
    'use gpu';
    const from = card.extent - std.abs(at);
    return std.min(from.x, from.y);
  };

  // A card keeps or drops each leaf whole, by where the leaf's middle lies: none is cut by the
  // card's edge, and towards it only the upper leaves stay, so the outline is ragged leaves. Leaves
  // keep their coverage as the tile's mips average them
  const cutout = (card: d.Infer<typeof Card>) => {
    'use gpu';
    const tile = faces.leafAt(card.tile, card.lod);
    const rank = tile.x * (1 + card.lod * 0.25);
    const inside = insideOf(card, leafMiddle(card, tile));
    // A card seen edge on keeps only its upper leaves, then none, rather than smearing them into streaks
    const edgeOn = std.mix(1.01, 0, std.smoothstep(0.12, 0.45, card.facing));
    return inside < LEAF || rank < std.max(std.mix(0.75, 0.08, std.smoothstep(LEAF, LEAF + 0.35, inside)), edgeOn);
  };

  const pixelOf = (card: d.Infer<typeof Card>) => {
    'use gpu';
    const tile = faces.leafAt(card.tile, card.lod);
    const tone = tile.y;
    // Lit as the crown's mass, the same way out on every card, each leaf bulging a little about its middle
    const middle = leafMiddle(card, tile);
    const bulge = (card.local - middle) / LEAF;
    const normal = std.normalize(card.outward + (card.across * bulge.x + d.vec3f(0, bulge.y, 0)) * 0.35);
    const color = card.color * std.mix(0.5, 1.12, tone) * std.mix(0.7, 1, card.sky);
    const point = shading.pointAt(card.world, facingEye(normal, card.world));
    const sun = shading.towardsSun();
    const air = shading.settings();
    // The sun shows through the upper leaves at the crown's rim
    const rim = 1 - std.smoothstep(LEAF, LEAF + 0.5, insideOf(card, middle));
    const through = std.pow(std.saturate(-std.dot(point.view, sun)), 4) * card.sunlit * tone * (0.3 + 0.7 * rim);
    const material = materials.matte(color);
    material.occlusion = (0.55 + 0.45 * tone) * card.sky;
    cardSunlit.$ = card.sunlit;
    const lit = shadeCard(material, point) + color * air.sunColor * (air.sunIntensity * through * 0.35);
    return Seen({ color: d.vec4f(lit, 1) });
  };

  return {
    drawing: passes.drawing({
      label: 'cards',
      Vertex: Card,
      at,
      cutout,
      pixelOf,
      color: passes.shaded,
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      draw: (pass) => near.draw(pass, 0),
    }),
    /** Lists the crowns' cells near the eye, after the faces list the volume. */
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
