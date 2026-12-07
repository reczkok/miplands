import { cameras } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { glassy, leafy, woody } from '../../world/cells.ts';
import { GROVE, heightOf } from '../../world/land.ts';
import { bottomOf } from '../../world/runs.ts';
import { levelReach } from '../../terrain/terrain.ts';
import { HANDOVER, SLIDING } from '../lod.ts';
import type { Columns } from './columns.ts';
import { fadedOf, handReachFrom, PUSH, smoothedIn, turnedIn } from './fades.ts';
import { CHUNK, Corner, FADE_BIT, RICH_BIT, richFace, ROW_MASK, STARTS } from './layout.ts';
import type { Mesher } from './mesher.ts';
import { AXES, axisOf, baseOf, CUT, depthOf, directionOf, extentOf, faceKindOf, FLAT, flagged, HUNG, INNER, leafTrunk, PAST, regionOf, sidesOf, sizeOf, towards } from './pack.ts';

/**
 * A ring's tree is boxes that overlap, its own and its neighbours', so two of its faces can lie in
 * one plane: each face sinks into its box by its own share of this, in cells of its level, and the
 * same one of the two shows on every frame. Past `GROVE` a crown is the land's own raised column,
 * whose top meets the walls of the columns beside it, so its faces stay where they are.
 */
const INSET = 0.03;

/** A corner that draws nothing. */
export const nowhere = () => {
  'use gpu';
  return Corner({ position: d.vec4f(2, 2, 2, 1), near: d.vec3f(), across: d.vec2f(), shape: 0, shade: 0, trunk: d.vec2f() });
};
/** A corner's place on its face, of the four its run shares by index. */
const runUv = (vertexIndex: number) => {
  'use gpu';
  return d.vec2f(d.f32(vertexIndex & 1), d.f32((vertexIndex >>> 1) & 1));
};

/**
 * Places the corners of the listed faces. Each corner rides the land its face lies on as that land
 * smooths, slides and turns towards the coarser level's before its level fades.
 */
export function createCorners(root: TgpuRoot, list: Mesher['list'], eye: cameras.CameraBase, columns: Columns) {
  const listed = list.as('readonly');
  const { columnAt, blockAt, countIn, runAt, cellUnder, topOver, topNear, landAt, halfOf, surfaceOver, slidFrom } = columns;
  /** Draws runs of `CHUNK` faces, four corners a face that its two triangles share by index, rather than an instance a face. */
  const chunkIndices = root
    .createBuffer(d.arrayOf(d.u32, CHUNK * 6), Array.from({ length: CHUNK * 6 }, (_, i) => Math.floor(i / 6) * 4 + [0, 1, 2, 2, 1, 3][i % 6]!))
    .$usage('index');

  /** The corner `uv` of face `index` in the list, from 0 to 1 along each of its sides. */
  const cornerAt = (index: number, uv: d.v2f) => {
    'use gpu';
    const face = listed.$[index];
    const size = d.vec2f(sizeOf(face.shape));
    const direction = directionOf(face.shape);
    const along = sidesOf(direction);
    const low = d.f32(baseOf(face.shade));
    let world = d.vec3f(d.f32(face.x), low, d.f32(face.z)) + d.vec3f(AXES.$[along.x]) * (uv.x * size.x) + d.vec3f(AXES.$[along.y]) * (uv.y * size.y);
    const region = regionOf(face.shade);
    const cell = d.f32(d.u32(1) << d.u32(std.max(d.i32(region) - 1, 0)));
    // Up a ring's side, how far each corner lies under its top
    const tall = std.select(size.y, size.x, along.x === 1);
    const up = std.select(uv.y, uv.x, along.x === 1);
    const side = region > 0 && axisOf(direction) !== 1;
    // From the eye in every pass, so the sun's shadow casts the land as the eye sees it
    const reach = levelReach(std.abs(world - eye.uniform.$.position));
    const smoothed = smoothedIn(region, reach);
    // A corner rides the surface it lies on: a column's highest top smooths and slides, a lower top
    // or underside stays. A wall's top lies on its own block and its foot on the top over it in
    // front, or its own underside; a hung top keeps over its underside, a hung wall's top its foot
    const kind = faceKindOf(face.shade);
    const flat = flagged(face.shape, kind, FLAT);
    const hung = flagged(face.shape, kind, HUNG);
    // Past a grove's size a crown is the land's own raised column, so its sides stand as walls do
    const wall = side && (!woody(kind) || cell > GROVE);
    const level = std.max(d.i32(region) - 1, 0);
    const out = d.vec3f(towards(direction));
    // The middle of the block the face belongs to
    const middle = d.vec3f(d.f32(face.x), 0, d.f32(face.z)) + d.vec3f(AXES.$[along.x]) * (size.x * 0.5) + d.vec3f(AXES.$[along.y]) * (size.y * 0.5) - out * 0.5;
    let floor = low + 1;
    if (hung && !side) {
      const block = blockAt(level, cellUnder(level, d.vec2f(d.f32(face.x), d.f32(face.z))));
      floor = d.f32(bottomOf(runAt(block, countIn(block, 0) - 1)) + 1);
    }
    let foot = low;
    let lifts = false;
    let seated = false;
    if (wall && low > 0) {
      lifts = low + tall === d.f32(heightOf(columnAt(d.u32(level), cellUnder(level, middle.xz))));
      const front = cellUnder(level, middle.xz + out.xz);
      foot = std.max(d.f32(topOver(level, front, d.i32(low) - 1)), low);
      seated = foot === d.f32(heightOf(columnAt(d.u32(level), front)));
    }
    const rides = std.select(!flat, std.select(seated, lifts, up > 0), wall);
    const morph = fadedOf(region, reach);
    if (rides && smoothed > 0 && world.y > 0) {
      const own = world.y;
      world.y = std.mix(world.y, landAt(level, d.vec2i(std.round(halfOf(level, world.xz))), world.y).x, smoothed);
      // Before the level fades, its land turns into the coarser level's, so the two it dithers
      // between stand alike. A corner reads the coarser land as the coarser column it lies on
      // stands, a wall's foot the one in front, so a wall's top and foot meet where the coarser
      // level's surfaces join, however steep the slope
      const turned = turnedIn(region, reach);
      if (turned > 0) {
        const on = cellUnder(d.i32(region), middle.xz + std.select(d.vec2f(), out.xz, wall && up === 0));
        world.y = std.mix(world.y, surfaceOver(d.i32(region), world.xz, topNear(d.i32(region), on, own)), turned);
      }
    } else if (region > 0 && region < SLIDING && morph > 0 && (wall || (rides && world.y > 0))) {
      // As a level of blocks fades, each top slides to the coarser block's under it, so the two
      // levels the dither trades between stand alike, and a tree rides on its block. A wall stands
      // from its foot's surface to its top's, folded flat on its foot where its top slides under it
      if (wall) {
        const raised = std.select(world.y, slidFrom(level, middle.xz, world.y, morph), lifts);
        const footing = std.select(foot, slidFrom(level, middle.xz + out.xz, foot, morph), seated);
        world.y = std.select(footing, std.max(raised, footing), up > 0);
      } else {
        const own = topNear(level, cellUnder(level, middle.xz), world.y + std.select(d.f32(0), (1 - up) * tall, side));
        world.y += slidFrom(level, middle.xz, own, morph) - own;
      }
    }
    if (hung && (up > 0 || !side)) world.y = std.max(world.y, floor);
    if (region > 0 && cell <= GROVE && woody(kind)) {
      randf.seed4(d.vec4f(d.f32(face.x), low, d.f32(face.z), d.f32(face.shape & 0xffffff)));
      world -= out * (randf.sample() * INSET * cell);
    }
    let trunk = d.vec2f();
    if (leafy(kind)) trunk = leafTrunk(face.shape, middle.xz);
    return Corner({
      position: cameras.current.$.viewProjection * d.vec4f(world, 1),
      near: world - cameras.current.$.position,
      // Corners shade a cell's width of the face, so a tall side darkens only at its foot
      across: (uv * size) / std.min(size, d.vec2f(cell)),
      shape: face.shape,
      shade: face.shade,
      trunk,
    });
  };

  /** The corner of a ring's face at `row` of the pool's faces, or `PAST`, which draws nothing. */
  const ringCorner = (row: number, vertexIndex: number) => {
    'use gpu';
    if (row === PAST) return nowhere();
    return cornerAt(STARTS[1]! + row, runUv(vertexIndex));
  };
  /**
   * The corner of a ring's face in view, as the list of faces in view holds it, or `PAST`: it
   * reads stretches and lakes as its `RICH_BIT` says, for a drawing that leaves that to each face
   * with `BY_FACE`, and a face where its level fades lies a little further back, each level's a
   * little more, so no two levels' faces share a depth.
   */
  const viewCorner = (slot: number, vertexIndex: number) => {
    'use gpu';
    if (slot === PAST) return nowhere();
    richFace.$ = (slot & RICH_BIT) !== 0;
    const corner = cornerAt(STARTS[1]! + (slot & ROW_MASK), runUv(vertexIndex));
    if ((slot & FADE_BIT) !== 0) corner.position.z *= 1 - d.f32(regionOf(corner.shade)) * PUSH;
    return corner;
  };
  /** The volume's face a corner belongs to: its index in the list, whose shape is `PAST` past its faces. */
  const volumeFace = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    return instanceIndex * CHUNK + (vertexIndex >>> 2);
  };
  /** A corner of every opaque/leafy face of the volume (skipping transparent glass so sun shadows pass through it). */
  const volumeCorner = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const index = volumeFace(vertexIndex, instanceIndex);
    const face = listed.$[index];
    if (face.shape === PAST || glassy(faceKindOf(face.shade))) return nowhere();
    return cornerAt(index, runUv(vertexIndex));
  };
  /**
   * The volume's corners, of the faces nearer than the hand-over, of those in and past it, or of
   * every face, as `band`; of the faces whose leaves' holes may cut pixels out, the rest, both, or
   * transparent glass alone, as `cut`. A face the drawing leaves out is dropped before its corners
   * are placed, and so is one wholly out of the eye's view: a volume face's corners stay on its
   * rectangle, as nothing of the volume smooths, slides or sinks, so the sphere round it, a cell
   * wider, holds it all.
   */
  const volumeAt = (band: 'near' | 'handing' | 'every', cut: 'holed' | 'whole' | 'both' | 'glass' = 'both') => {
    const [near, far] = [band !== 'handing', band !== 'near'];
    const glassOnly = cut === 'glass';
    const [holed, whole] = [cut !== 'whole', cut !== 'holed'];
    return (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const index = volumeFace(vertexIndex, instanceIndex);
      const face = listed.$[index];
      if (face.shape === PAST) return nowhere();
      const kind = faceKindOf(face.shade);
      const isGlass = glassy(kind);
      if (glassOnly !== isGlass) return nowhere();
      const least = d.vec3i(face.x, d.i32(baseOf(face.shade)), face.z);
      const reach = handReachFrom(d.vec3f(least) + 0.5);
      const depth = depthOf(face.shape, face.shade, kind);
      // A face behind leaves shows only through their holes, which have closed past `CUT`
      const behind = depth > 0 && reach >= CUT[1] + 1;
      if (behind || (!near && reach < HANDOVER[0] - 2) || (!far && reach >= HANDOVER[0])) return nowhere();
      // Only a crown's outer leaves cut holes, as the material's `holeIn` reads them
      if (!glassOnly) {
        const holes = leafy(kind) && depth < INNER;
        if ((holes && !holed) || (!holes && !whole)) return nowhere();
      }
      const extent = d.vec3f(extentOf(face.shape));
      if (!cameras.sees(cameras.current.$, d.vec3f(least) + extent * 0.5, std.length(extent) * 0.5 + 1)) return nowhere();
      return cornerAt(index, runUv(vertexIndex));
    };
  };

  return {
    listed,
    chunkIndices,
    ringCorner,
    viewCorner,
    volumeCorner,
    volumeAt,
    destroy() {
      chunkIndices.destroy();
    },
  };
}

export type Corners = ReturnType<typeof createCorners>;
