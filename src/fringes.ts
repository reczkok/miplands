import { cameras, passes } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std } from 'typegpu';
import { Kind } from './cells.ts';
import { AXES, cornerOf, type Faces } from './faces.ts';
import { crownOf, GROVE, heightOf, kindOf, leafy, Part, shapeBox, spanOf, treeColorOf, treeOf, trunkBase, trunkOf, turnOf } from './land.ts';
import { FAR, SPAN } from './leaftile.ts';
import { SPAN as MAP, type Terrain } from './terrain.ts';
import * as foliage from './foliage.ts';

/** The fringe thins into the sprays inside `NEAR` and goes past `GONE`, each over its stretch. */
const NEAR = [16, 26] as const;
const GONE = [150, 190] as const;
/**
 * How far the fringe's leaves stand out past a crown box's side edges, over its upper edges and
 * under its lower ones, as far as the sprays' outer leaves reach at the thinned tier; how far its
 * shell reaches to hold them; and how far it stands off the faces, in cells.
 */
const RIM = 0.5;
const TOP = 0.7;
const UNDER = 0.6;
const REACH = 0.9;
const OFF = 0.08;
/** How thin the outermost leaves run, from 0 to 1. */
const THIN = 0.75;
/** About half a leaf's length, in cells. */
const LEAF = 0.22 * FAR;
/** A crown's boxes a tree, and the groves across the first two ring levels' maps. */
const BOXES = 4;
const GROVES = [MAP / GROVE, (MAP * 2) / GROVE] as const;
const NOWHERE = d.vec4f(0, 0, 2, 1);

const Fringe = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  color: d.vec3f,
  normal: d.vec3f,
  u: d.vec3f,
  v: d.vec3f,
  /** Where the point lies on the leaf tile; on the box's face, in cells from its low corner; and the face's size. */
  tile: d.vec2f,
  local: d.vec2f,
  size: d.vec2f,
  /** The tile's level; how much of the fringe shows, from 0 to 1; and how squarely its face meets the eye. */
  ranks: d.vec3f,
  /** How high in its crown the point lies, from 0 to 1, and how far under the crown's top, in cells. */
  height: d.f32,
  top: d.f32,
  /** The crown's other boxes where they meet the face's plane, in its cells, and what each is to it: see `MEETS`. */
  other0: d.vec4f,
  other1: d.vec4f,
  other2: d.vec4f,
  meets: d.vec3f,
  /** The crown's trunk, where its way out turns about. */
  trunk: d.vec2f,
});
/**
 * What another box of the crown is to a face: apart; standing over the face's plane, so the face
 * there lies inside it or under it and shows nothing; or its face in the same plane, turned the
 * same way, the leaf going to the face it lies further inside, ties to the other box or to this one.
 */
const MEETS = { apart: 0, over: 1, sharedTheirs: 2, sharedOurs: 3 } as const;
/** Where another box meets a face's plane, in the face's cells, and what it is to the face. */
const Meet = d.struct({ rect: d.vec4f, meets: d.f32 });
const Seen = d.struct({ color: d.vec4f });


/**
 * Where box `other` of a crown, the `n`th, meets the plane of the face of box `shell` along
 * `axis`, at `level`, its low corner at `corner` across the plane: in the face's cells, and what
 * it is to the face.
 */
const meetOf = (other: d.Infer<typeof Part>, foot: d.v3i, axis: number, positive: boolean, level: number, corner: d.v2f, shell: number, n: number) => {
  'use gpu';
  const along = d.vec3f(AXES.$[axis]);
  const u = d.vec3f(AXES.$[(axis + 1) % 3]);
  const v = d.vec3f(AXES.$[(axis + 2) % 3]);
  const low = d.vec3f(foot + other.low);
  const size = d.vec3f(other.size);
  const from = std.dot(low, along);
  const to = from + std.dot(size, along);
  const at = d.vec2f(std.dot(low, u), std.dot(low, v)) - corner;
  const rect = d.vec4f(at, at + d.vec2f(std.dot(size, u), std.dot(size, v)));
  let meets = d.f32(MEETS.apart);
  if (other.size.y <= 0) return Meet({ rect, meets });
  const ahead = std.select(from, to, !positive);
  const behind = std.select(to, from, !positive);
  if ((level > from && level < to) || level === ahead) meets = MEETS.over;
  if (level === behind) meets = std.select(d.f32(MEETS.sharedOurs), d.f32(MEETS.sharedTheirs), n < shell);
  return Meet({ rect, meets });
};

/** Whether a leaf `past` the face's edge at `middle` stays the face's beside another box meeting it there. */
const ownsLeaf = (rect: d.v4f, meets: number, middle: d.v2f, past: number) => {
  'use gpu';
  const theirs = std.max(std.max(rect.x - middle.x, middle.x - rect.z), std.max(rect.y - middle.y, middle.y - rect.w));
  if (meets === MEETS.over && theirs < 0) return false;
  if (meets >= MEETS.sharedTheirs && (theirs < past || (theirs === past && meets === MEETS.sharedTheirs))) return false;
  return true;
};

/**
 * Creates the fringe: a shell of leaves over every broadleaf's crown boxes, as the rings and the
 * volume draw them, cut out by the leaf tile, standing out past their edges, so a tree keeps its
 * blocks with a leafy edge at every distance and the sprays only add to it near. Drawn straight
 * from the levels' maps, a grove an instance, a box a shell, only the faces towards the eye.
 */
export function create(faces: Faces, terrain: Terrain) {
  const { where, shelterAt } = terrain;

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const view = cameras.current.$;
    const nothing = Fringe({ position: NOWHERE, world: d.vec3f(), color: d.vec3f(), normal: d.vec3f(0, 1, 0), u: d.vec3f(), v: d.vec3f(), tile: d.vec2f(), local: d.vec2f(), size: d.vec2f(1), ranks: d.vec3f(), height: 0, top: 0, other0: d.vec4f(), other1: d.vec4f(), other2: d.vec4f(), meets: d.vec3f(), trunk: d.vec2f() });
    const coarse = instanceIndex >= GROVES[0] * GROVES[0];
    const shell = std.intdiv(vertexIndex, 18);
    // The coarser level draws a tree as its crown's hull, one box
    if (coarse && shell > 0) return nothing;
    const level = std.select(d.u32(0), d.u32(1), coarse);
    const spacing = d.i32(1) << level;
    const n = std.select(instanceIndex, instanceIndex - GROVES[0] * GROVES[0], coarse);
    const across = std.select(d.u32(GROVES[0]), d.u32(GROVES[1]), coarse);
    const origin = where.$.levels[level].xy;
    const square = std.bitShiftRight(origin, d.vec2u(3)) + d.vec2i(d.i32(n % across), d.i32(std.intdiv(n, across)));
    const trunk = trunkOf(square * GROVE);
    // The coarser level leaves the finer one's square to it
    const fine = trunk - where.$.levels[0].xy;
    if (coarse && std.all(std.ge(fine, d.vec2i())) && std.all(std.lt(fine, d.vec2i(MAP)))) return nothing;
    const cell = std.bitShiftRight(trunk - origin, d.vec2u(level));
    if (std.any(std.lt(cell, d.vec2i())) || std.any(std.ge(cell, d.vec2i(MAP)))) return nothing;
    const column = faces.ringColumn(level, cell);
    const tree = treeOf(column);
    if (tree.tall === 0 || !leafy(tree.leaf) || tree.leaf === Kind.fir || kindOf(column) === Kind.ash) return nothing;
    const low = origin + cell * spacing;
    const foot = d.vec3i(low.x + tree.offset.x + trunkBase(spacing), heightOf(column) + tree.rise, low.y + tree.offset.y + trunkBase(spacing));
    const away = std.distance(d.vec3f(foot), view.position);
    const shown = std.smoothstep(NEAR[0], NEAR[1], away) * (1 - std.smoothstep(GONE[0], GONE[1], away));
    if (shown <= 0) return nothing;

    // The box, as the level draws it: the crown's boxes on the finer level, its hull on the coarser
    const turn = turnOf(foot.xz);
    const crown = crownOf(tree.leaf, tree.tall, turn);
    const up = spanOf(crown.centre.y, crown.high);
    let part = shapeBox(tree.leaf, tree.tall, turn, shell + 1);
    if (coarse) {
      const wide = spanOf(crown.centre.x, crown.wide);
      const deep = spanOf(crown.centre.z, crown.wide);
      part = Part({ low: d.vec3i(wide.x, up.x, deep.x), size: d.vec3i(wide.y, up.y, deep.y) });
    }
    if (part.size.y <= 0) return nothing;

    // Of a box's two faces on an axis, only the one on the eye's side can face it
    const axis = std.intdiv(vertexIndex % 18, 6);
    const boxLow = d.vec3f(foot + part.low);
    const boxSize = d.vec3f(part.size);
    const depth = std.dot(boxSize, d.vec3f(AXES.$[axis]));
    const positive = std.dot(view.position - boxLow, d.vec3f(AXES.$[axis])) > depth * 0.5;
    const side = axis * 2 + std.select(d.u32(0), d.u32(1), positive);
    // A narrow box's face under or over the crown's wide middle lies inside it
    if (!coarse && axis === 1 && ((shell === 0 && positive) || (shell === 3 && !positive))) return nothing;
    const normal = d.vec3f(AXES.$[axis]) * std.select(d.f32(-1), d.f32(1), positive);
    const u = AXES.$[(axis + 1) % 3];
    const v = AXES.$[(axis + 2) % 3];
    const plane = boxLow + d.vec3f(AXES.$[axis]) * std.select(d.f32(0), depth, positive) + normal * OFF;
    // Only the faces towards the eye: those turned away or seen edge on show no leaves
    const middle = plane + (boxSize - d.vec3f(AXES.$[axis]) * depth) * 0.5;
    if (std.dot(normal, std.normalize(view.position - middle)) < 0.1) return nothing;

    const size = d.vec2f(std.dot(boxSize, d.vec3f(u)), std.dot(boxSize, d.vec3f(v)));
    const corner = cornerOf(vertexIndex);
    const local = corner * (size + 2 * REACH) - REACH;
    const world = plane + d.vec3f(u) * local.x + d.vec3f(v) * local.y;
    const height = std.saturate((world.y - d.f32(foot.y + up.x)) / d.f32(std.max(up.y, 1)));
    // One leaf layout a side of a crown, laid in the world, so faces in one plane show the same
    // leaves and each leaf is drawn by one of them
    randf.seed2(d.vec2f(trunk) + d.vec2f(d.f32(side) * 0.13, 0.71));
    const offset = d.vec2f(randf.sample(), randf.sample()) * 8;
    const corner0 = d.vec2f(std.dot(boxLow, d.vec3f(u)), std.dot(boxLow, d.vec3f(v)));
    const level0 = std.dot(boxLow, d.vec3f(AXES.$[axis])) + std.select(d.f32(0), depth, positive);
    let meet0 = Meet({ rect: d.vec4f(), meets: MEETS.apart });
    let meet1 = Meet({ rect: d.vec4f(), meets: MEETS.apart });
    let meet2 = Meet({ rect: d.vec4f(), meets: MEETS.apart });
    if (!coarse) {
      meet0 = meetOf(shapeBox(tree.leaf, tree.tall, turn, ((shell + 1) % BOXES) + 1), foot, axis, positive, level0, corner0, shell, (shell + 1) % BOXES);
      meet1 = meetOf(shapeBox(tree.leaf, tree.tall, turn, ((shell + 2) % BOXES) + 1), foot, axis, positive, level0, corner0, shell, (shell + 2) % BOXES);
      meet2 = meetOf(shapeBox(tree.leaf, tree.tall, turn, ((shell + 3) % BOXES) + 1), foot, axis, positive, level0, corner0, shell, (shell + 3) % BOXES);
    }
    return Fringe({
      position: view.viewProjection * d.vec4f(world, 1),
      world,
      color: treeColorOf(tree.leaf, std.floor(d.vec2f(trunk) / GROVE)),
      normal,
      u: d.vec3f(u),
      v: d.vec3f(v),
      tile: (corner0 + local) / FAR + offset,
      local,
      size,
      ranks: d.vec3f(
        std.max(std.log2((away * 0.103) / FAR) + 0.3, 0),
        shown,
        std.abs(std.dot(normal, std.normalize(view.position - world))),
      ),
      height,
      top: d.f32(foot.y + up.x + up.y) - world.y,
      other0: meet0.rect,
      other1: meet1.rect,
      other2: meet2.rect,
      meets: d.vec3f(meet0.meets, meet1.meets, meet2.meets),
      trunk: d.vec2f(trunk) + 0.5,
    });
  };

  /** Where on the face the middle of the leaf a texel shows lies, in cells. */
  const leafMiddle = (fringe: d.Infer<typeof Fringe>, tile: d.v4f) => {
    'use gpu';
    return fringe.local + (tile.zw - 0.5) * (2 * SPAN * FAR);
  };
  /** How far past the face's edge a point on it lies, in cells: below 0 inside it. */
  const pastOf = (fringe: d.Infer<typeof Fringe>, point: d.v2f) => {
    'use gpu';
    return std.max(std.max(-point.x, point.x - fringe.size.x), std.max(-point.y, point.y - fringe.size.y));
  };

  // Each leaf kept or dropped whole by where its middle lies: none well inside the face; past its edges, fewer and only the upper the further out, never so far that
  // the shell's edge would cut them; none on a face seen edge on; fewer going out far off
  const cutout = (fringe: d.Infer<typeof Fringe>) => {
    'use gpu';
    const lod = fringe.ranks.x;
    const shown = fringe.ranks.y;
    if (pastOf(fringe, fringe.local) < -0.1 - SPAN * FAR) return true;
    const tile = faces.leafAt(fringe.tile, lod);
    const middle = leafMiddle(fringe, tile);
    const past = pastOf(fringe, middle);
    // A leaf is the face's alone: none inside or under another box, and in a plane two faces
    // share, the one it lies further inside
    if (!ownsLeaf(fringe.other0, fringe.meets.x, middle, past)) return true;
    if (!ownsLeaf(fringe.other1, fringe.meets.y, middle, past)) return true;
    if (!ownsLeaf(fringe.other2, fringe.meets.z, middle, past)) return true;
    const rank = tile.x * (1 + lod * 0.25);
    const edgeOn = std.mix(1.01, 0, std.smoothstep(0.15, 0.4, fringe.ranks.z));
    const kept = std.select(shown, d.f32(0), past < -0.1);
    // Past a side face's upper and lower edges the leaves reach as far as the sprays' do there
    const rise = middle.x * fringe.u.y + middle.y * fringe.v.y;
    const tall = fringe.size.x * fringe.u.y + fringe.size.y * fringe.v.y;
    const over = past > 0 && rise - tall >= past - 1e-3;
    const under = past > 0 && -rise >= past - 1e-3;
    const limit = std.select(std.select(RIM, UNDER, under), TOP, over) - LEAF;
    const out = std.mix(0, THIN, std.saturate(past / limit));
    return past > limit || rank < std.max(std.max(edgeOn, std.mix(1.01, 0.3, kept)), out);
  };

  const pixelOf = (fringe: d.Infer<typeof Fringe>) => {
    'use gpu';
    const tile = faces.leafAt(fringe.tile, fringe.ranks.x);
    // Lit as the crown's mass, as every leaf is: out from the face, up near its top and down under
    // it, each leaf bulging about its middle
    const bulge = foliage.bulgeOf(tile);
    const way = foliage.crownWayAt(fringe.world, fringe.trunk, fringe.normal, fringe.height);
    const bend = (fringe.u * bulge.x + fringe.v * bulge.y) * 0.35;
    const color = foliage.leafColorOf(fringe.color, tile.y, d.f32(1), foliage.domeOf(tile, fringe.ranks.x));
    const sky = foliage.skyOf(fringe.height, shelterAt(fringe.world + fringe.normal * 0.5, d.f32(1)));
    return Seen({ color: d.vec4f(foliage.leafLit(color, fringe.world, way, bend, foliage.sunOf(std.floor(fringe.world - fringe.normal * (OFF + 0.5)) + 0.5, fringe.normal, fringe.top), sky, foliage.WRAP), 1) });
  };

  return {
    drawing: passes.drawing({
      label: 'fringes',
      Vertex: Fringe,
      at,
      cutout,
      pixelOf,
      color: passes.shaded,
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      // The finer level's groves with their crowns' boxes, then the coarser's with one hull each
      draw: (pass) => {
        pass.draw(BOXES * 18, GROVES[0] * GROVES[0]);
        pass.draw(18, GROVES[1] * GROVES[1], 0, GROVES[0] * GROVES[0]);
      },
    }),
  };
}
