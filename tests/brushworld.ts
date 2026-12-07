import * as blocksOf from '../src/world/blocks.ts';
import type { Shape } from '../src/world/blocks.ts';
import type { Land, Tick } from '../src/tools/brushes.ts';
import * as ghostOf from '../src/tools/ghost.ts';
import { d } from 'typegpu';
import { Kind, STOREYS, VOLUME } from '../src/world/cells.ts';

/**
 * A small world for the brushes' tests: a volume at the origin over rolling land with a terrace
 * along x and one along z for walls, a deck to brush from under, a grown tree and a few placed
 * wood cells, the maps' land past the volume, and a player standing in it. Every brush, radius and
 * frame finds a face here.
 */
export const height = (x: number, z: number) =>
  30 + Math.floor(8 * Math.sin(x / 11) * Math.cos(z / 9)) + (x >= 40 && x < 60 ? 10 : 0) + (z >= 80 && z < 90 ? 12 : 0);
const DECK = { x0: 90, x1: 110, z0: 20, z1: 40, y0: 60, y1: 62 };
const TREE = [20, 20] as const;
export const PLACED = [
  [70, 0, 30],
  [71, 0, 30],
  [70, 1, 30],
] as const;
/** The cells the player stands in. */
export const PLAYER = [64, height(64, 64), 64] as const;

/** The volume's cells as the GPU would generate them, x fastest, then z, then y. */
export function generated() {
  const cells = new Uint8Array(VOLUME * VOLUME * STOREYS);
  const put = (x: number, y: number, z: number, kind: number) => void (cells[x + VOLUME * (z + VOLUME * y)] = kind);
  for (let z = 0; z < VOLUME; z++) {
    for (let x = 0; x < VOLUME; x++) {
      const top = height(x, z);
      for (let y = 0; y < top; y++)
        put(x, y, z, y === 0 ? Kind.bedrock : y === top - 1 ? Kind.grass : y >= top - 4 ? Kind.soil : Kind.stone);
      if (x >= DECK.x0 && x < DECK.x1 && z >= DECK.z0 && z < DECK.z1) for (let y = DECK.y0; y < DECK.y1; y++) put(x, y, z, Kind.stone);
    }
  }
  const [tx, tz] = TREE;
  const ground = height(tx, tz);
  for (let y = ground; y < ground + 7; y++) put(tx, y, tz, Kind.wood);
  for (let dy = 5; dy < 9; dy++)
    for (let dz = -2; dz <= 2; dz++) for (let dx = -2; dx <= 2; dx++) if (dx || dz || dy > 6) put(tx + dx, ground + dy, tz + dz, Kind.leaf);
  return cells;
}

/** The kinds of the land's tops past the volume, as the maps give them. */
export const kindAt = (x: number, z: number) => (((x >> 3) + (z >> 3)) & 1 ? Kind.grass : Kind.sand);

/** The blocks over the world, with the placed wood laid as edits: the volume's `cells`, and past it the land to `tops`. */
export function worldBlocks(tops = height, cells = generated()) {
  const blocks = blocksOf.create(tops);
  blocks.adopt(cells, 0, 0, 0);
  blocks.place(PLACED.map(([x, dy, z]) => [x, height(x, z) + dy, z, Kind.wood] as const));
  blocks.work();
  return blocks;
}

/** A pool in the volume, over which the water stands `POOL.depth` deep, a depth an f32 holds exactly. */
export const POOL = { x0: 30, x1: 40, z0: 60, z1: 72, depth: 2.5 };
/** The water's depth over a column, where the pool holds it. */
export const waterAt = (x: number, z: number) => (x >= POOL.x0 && x < POOL.x1 && z >= POOL.z0 && z < POOL.z1 ? POOL.depth : undefined);

/**
 * The space a stream at `y` pours into over a column of the test world, as its `Ground.space`
 * gives it on the GPU: one a column, the ground's, on the floor under `y` in the volume or the
 * land's top past it, with the pool's water on it; none where the cell at `y` is solid or the
 * land is above it.
 */
export const spaceOf =
  (blocks: blocksOf.Blocks, tops = height) =>
  (x: number, z: number, y: number): readonly [floor: number, water: number, which: number] => {
    let floor = Math.floor(y);
    if (x >= 0 && z >= 0 && x < VOLUME && z < VOLUME) {
      if (floor >= 0 && floor < STOREYS && blocks.get(x, floor, z) !== Kind.air) return [0, 0, -1];
      floor = Math.min(floor, STOREYS);
      while (floor > 0 && blocks.get(x, floor - 1, z) === Kind.air) floor--;
    } else {
      floor = tops(x, z);
      if (floor > y) return [0, 0, -1];
    }
    return [floor, waterAt(x, z) ?? 0, 0];
  };

/** A ground that holds nothing, for tests that never build a ghost on the GPU. */
const nowhere: ghostOf.Ground = {
  origin: () => {
    'use gpu';
    return d.vec3i();
  },
  voxel: () => {
    'use gpu';
    return d.u32(0);
  },
  top: () => {
    'use gpu';
    return d.i32(ghostOf.NONE);
  },
  surface: () => {
    'use gpu';
    return d.i32(-1);
  },
  space: () => {
    'use gpu';
    return d.vec3f(0, 0, -1);
  },
  tiles: 0,
  tileOf: () => {
    'use gpu';
    return d.vec3i();
  },
  farSpace: () => {
    'use gpu';
    return d.vec3f(0, 0, -2);
  },
};

/** The land the brushes see, over `blocks`; `stamped` hears each tick's shapes as they go in. */
export function landOf(blocks: blocksOf.Blocks, stamped?: (shapes: readonly Shape[]) => void, ground = nowhere): Land {
  const solid = (x: number, y: number, z: number) =>
    blocks.holds(x, z) ? blocks.solid(x, y, z) : y < (blocks.top(x, z) ?? Number.NEGATIVE_INFINITY);
  const watched: blocksOf.Blocks = {
    ...blocks,
    stamp: (shaping, then, asked) =>
      blocks.stamp(
        shaping,
        (shapes) => {
          stamped?.(shapes);
          then?.(shapes);
        },
        asked,
      ),
  };
  return {
    blocks: watched,
    solid,
    kindAt,
    waterAt,
    player: () => [PLAYER[0], PLAYER[1], PLAYER[2], PLAYER[0] + 1, PLAYER[1] + 2, PLAYER[2] + 1],
    refused: () => false,
    told: () => {},
    restored: () => {},
    stream: () => undefined,
    ground,
  };
}

/** A seeded number from 0 to 1, the same sequence for the same seed. */
export function seeded(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The six faces' normals, by frame index: +x, −x, +y, −y, +z, −z. */
export const NORMALS = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
] as const;

/**
 * A face of frame `frame` near `x, z`: a solid cell whose neighbour along the normal is open, found
 * by searching outward, inside the volume or, for tops, past it.
 */
export function faceNear(land: Land, frame: number, x: number, z: number): Tick['target'] {
  const [nx, ny, nz] = NORMALS[frame]!;
  for (let reach = 0; reach < 60; reach++) {
    for (let dz = -reach; dz <= reach; dz++) {
      for (let dx = -reach; dx <= reach; dx++) {
        if (Math.max(Math.abs(dx), Math.abs(dz)) !== reach) continue;
        const [cx, cz] = [x + dx, z + dz];
        for (let y = 100; y > 1; y--) {
          if (land.solid(cx, y, cz) && !land.solid(cx + nx, y + ny, cz + nz)) return { x: cx, y, z: cz, nx, ny, nz };
        }
      }
    }
  }
  throw new Error(`no face of frame ${frame} near ${x}, ${z}`);
}

/** A 32-bit FNV-1a hash of a tick's shapes, as their boxes, kinds, modes and marks. */
export function hashOf(shapes: readonly Shape[]) {
  let h = 0x811c9dc5;
  const mix = (value: number) => {
    h = Math.imul(h ^ (value >>> 0), 0x01000193) >>> 0;
  };
  for (const { min, size, kind, mode, bits } of shapes) {
    for (const value of [...min, ...size, kind, mode]) mix(value);
    for (const word of bits) mix(word);
  }
  return h.toString(16).padStart(8, '0');
}
