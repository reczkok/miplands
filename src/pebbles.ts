import { direction } from './art.ts';
import { cameras, materials, passes, shading } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, tgpu } from 'typegpu';
import { TREE_SHIFT } from './cells.ts';
import { heightOf, kindOf, pebbleOf, strewnOf, unpackLook } from './land.ts';
import { SPAN, type Terrain } from './terrain.ts';

/** Pebbles lie on the cells this near the eye, shrinking away over the last quarter. */
export const REACH = 20;
const SIDE = REACH * 2;
/** Places for a pebble on each cell, filled as thickly as the ground strews them. */
const PER = 4;
/**
 * The share of the ground pebbles cover where they lie thickest, which the land takes on in their
 * colour as they shrink away.
 */
export const COVER = 0.25;

/** A pebble is an octahedron: its corners, and its eight faces as three corners each. */
const CORNERS = tgpu.const(d.arrayOf(d.vec3f, 6), [
  d.vec3f(1, 0, 0),
  d.vec3f(-1, 0, 0),
  d.vec3f(0, 1, 0),
  d.vec3f(0, -1, 0),
  d.vec3f(0, 0, 1),
  d.vec3f(0, 0, -1),
]);
const FACES = tgpu.const(d.arrayOf(d.u32, 24), [2, 4, 0, 2, 1, 4, 2, 5, 1, 2, 0, 5, 3, 0, 4, 3, 4, 1, 3, 1, 5, 3, 5, 0]);

/** A corner of a pebble stretched by `stretch`, turned by `turn` about the vertical and set at `middle`. */
const cornerOf = (corner: number, stretch: d.v3f, turn: number, middle: d.v3f) => {
  'use gpu';
  const p = CORNERS.$[corner] * stretch;
  return middle + d.vec3f(p.x * std.cos(turn) - p.z * std.sin(turn), p.y, p.x * std.sin(turn) + p.z * std.cos(turn));
};

const Pebble = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  /** The normal of the pebble's face, the same at its three corners. */
  normal: d.vec3f,
  color: d.vec3f,
  /** How much of the sky the pebble sees. */
  sky: d.f32,
});
const Seen = d.struct({ color: d.vec4f });
const NOWHERE = d.vec4f(0, 0, 2, 1);

/**
 * Creates the pebbles: small stones strewn on the beaches, under the cliffs and over stony floors
 * near the eye, placed in the vertex shader from level 0's columns and looks like the grass.
 */
export function create(terrain: Terrain) {
  const map = terrain.maps.as('readonly');
  const looked = terrain.looks.as('readonly');
  const { where, shelterAt } = terrain;

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const view = cameras.current.$;
    const tile = std.intdiv(instanceIndex, PER);
    const cell = d.vec2i(std.floor(view.position.xz)) + d.vec2i(d.i32(tile % SIDE), d.i32(std.intdiv(tile, SIDE))) - REACH;
    const local = d.vec2u(cell - where.$.levels[0].xy);
    const column = map.$[local.y * SPAN + local.x];
    const kind = kindOf(column);
    const top = d.f32(heightOf(column));
    randf.seed3(d.vec3f(d.vec2f(cell), d.f32(instanceIndex % PER) + 0.25));
    const chance = randf.sample();
    const spot = d.vec2f(randf.sample(), randf.sample()) * 0.8 + 0.1;
    const centre = d.vec2f(cell) + spot;
    const away = std.distance(centre, view.position.xz);
    const look = unpackLook(looked.$[local.y * SPAN + local.x]);
    const strewn = strewnOf(kind, top, look.rock);
    const shown = std.saturate((REACH - away) / (REACH * 0.25));
    if (chance >= strewn || shown <= 0 || column >>> TREE_SHIFT !== 0) {
      return Pebble({ position: NOWHERE, world: d.vec3f(), normal: d.vec3f(), color: d.vec3f(), sky: 0 });
    }

    // Mostly gravel, a few stones; each flattened, turned and sunk half into the ground
    const grade = randf.sample();
    const size = (0.05 + 0.2 * grade * grade * grade) * shown;
    const turn = randf.sample() * 6.2832;
    const stretch = d.vec3f(1 + 0.5 * randf.sample(), (direction === 'smooth' ? 0.25 : 0.3) + 0.2 * randf.sample(), 0.8) * size;
    const tone = (direction === 'crisp' ? 0.72 : 0.67) + (direction === 'crisp' ? 0.56 : 0.66) * randf.sample();
    const middle = d.vec3f(centre.x, top, centre.y);
    const first = std.intdiv(vertexIndex, 3) * 3;
    const a = cornerOf(FACES.$[first], stretch, turn, middle);
    const b = cornerOf(FACES.$[first + 1], stretch, turn, middle);
    const c = cornerOf(FACES.$[first + 2], stretch, turn, middle);
    const world = cornerOf(FACES.$[vertexIndex], stretch, turn, middle);
    let normal = std.normalize(std.cross(b - a, c - a));
    if (std.dot(normal, (a + b + c) / 3 - middle) < 0) normal = std.neg(normal);
    return Pebble({
      position: view.viewProjection * d.vec4f(world, 1),
      world,
      normal,
      color: pebbleOf(kind, look.color) * tone,
      sky: shelterAt(middle + d.vec3f(0, 0.5, 0), d.f32(1)),
    });
  };

  const pixelOf = (pebble: d.Infer<typeof Pebble>) => {
    'use gpu';
    const material = materials.matte(pebble.color);
    material.roughness = 0.6;
    material.occlusion = pebble.sky;
    return Seen({ color: d.vec4f(shading.shade(material, shading.pointAt(pebble.world, std.normalize(pebble.normal))), 1) });
  };

  return {
    drawing: passes.drawing({
      label: 'pebbles',
      Vertex: Pebble,
      at,
      pixelOf,
      color: passes.shaded,
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      draw: (pass) => pass.draw(24, SIDE * SIDE * PER),
    }),
  };
}
