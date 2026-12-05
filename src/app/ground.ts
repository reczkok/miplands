import { d, std } from 'typegpu';
import * as terrainOf from '../terrain/terrain.ts';
import * as ghostOf from '../tools/ghost.ts';
import type { Fluid } from '../water/fluid.ts';
import { openToWater } from '../water/pools.ts';
import type { Blocks } from '../world/blocks.ts';
import { CEILING, kindInWord, STOREYS, VOLUME } from '../world/cells.ts';
import { heightOf, kindOf } from '../world/land.ts';
import { bottomOf, topOf } from '../world/runs.ts';

/**
 * The land as the brushes' ghost reads it on the GPU: the volume and, past it, level 0's map, then
 * coarser ones, as the blocks and `landAt` do; the water the ghost pours into; and the basins the
 * fill searches.
 */
export function create(terrain: terrainOf.Terrain, fluid: Fluid, blocks: Blocks): ghostOf.Ground {
  const volumeRead = terrain.volume.as('readonly');
  const mapsRead = terrain.maps.as('readonly');
  const basinCorner = () => {
    'use gpu';
    return d.vec2i(terrain.where.$.levels[0].xy);
  };
  const basinFloor = (xz: d.v2i, y: number) => {
    'use gpu';
    if (y < 0 || y >= CEILING) return d.i32(-1);
    const origin = volumeRead.$.origin;
    const row = xz - origin.xy;
    const cy = d.i32(y) - origin.z;
    if (std.all(std.ge(row, d.vec2i())) && std.all(std.lt(row, d.vec2i(VOLUME))) && cy >= 0 && cy < STOREYS) {
      const at = d.u32(row.x + VOLUME * (row.y + VOLUME * cy));
      const kind = kindInWord(volumeRead.$.voxels[at >>> 2], at & 3);
      return std.select(d.i32(-1), d.i32(0), openToWater(kind));
    }
    const local = xz - basinCorner();
    const at = d.u32(local.y * terrainOf.SPAN + local.x);
    const block = mapsRead.$[terrainOf.HANDLES + at];
    if (block === 0) {
      const top = heightOf(mapsRead.$[at]);
      return std.select(d.i32(-1), top, y >= top);
    }
    let floor = d.i32(0);
    const count = mapsRead.$[block] & 0xffff;
    for (let k = d.u32(0); k < count; k++) {
      const run = mapsRead.$[block + 1 + k];
      if (y < bottomOf(run)) break;
      if (y < topOf(run)) return d.i32(-1);
      floor = d.i32(topOf(run));
    }
    return floor;
  };
  const ground: ghostOf.Ground = {
    origin: () => {
      'use gpu';
      const origin = volumeRead.$.origin;
      return d.vec3i(origin.x, origin.z, origin.y);
    },
    voxel: (local) => {
      'use gpu';
      const cell = d.u32(local.x + VOLUME * (local.z + VOLUME * local.y));
      return kindInWord(volumeRead.$.voxels[cell >>> 2], cell & 3);
    },
    top: (xz) => {
      'use gpu';
      for (let level = d.u32(0); level < terrainOf.LEVELS; level++) {
        const cell = std.bitShiftRight(xz - terrain.where.$.levels[level].xy, d.vec2u(level));
        if (std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(terrainOf.SPAN)))) return heightOf(mapsRead.$[(level * terrainOf.SPAN + d.u32(cell.y)) * terrainOf.SPAN + d.u32(cell.x)]);
      }
      return d.i32(ghostOf.NONE);
    },
    // The kind of the land's top from level 2 out, as `terrain.surfaceAt` reads it
    surface: (xz) => {
      'use gpu';
      for (let level = d.u32(2); level < terrainOf.LEVELS; level++) {
        const cell = std.bitShiftRight(xz - terrain.where.$.levels[level].xy, d.vec2u(level));
        if (std.all(std.ge(cell, d.vec2i())) && std.all(std.lt(cell, d.vec2i(terrainOf.SPAN)))) return d.i32(kindOf(mapsRead.$[(level * terrainOf.SPAN + d.u32(cell.y)) * terrainOf.SPAN + d.u32(cell.x)]));
      }
      return d.i32(-1);
    },
    space: fluid.previewSpaceAt,
    tiles: terrainOf.AWAKE,
    tileOf: fluid.farTileOf,
    farSpace: fluid.farSpaceAt,
    basin: {
      side: terrainOf.SPAN,
      tiles: terrainOf.AWAKE,
      corner: basinCorner,
      window: fluid.cornerOf,
      floor: basinFloor,
      missing: (xz) => {
        'use gpu';
        return ground.top(xz) === ghostOf.NONE;
      },
      near: fluid.basinNear,
      tile: fluid.basinTile,
      far: fluid.farSpaceAt,
      cold: fluid.basinCold,
      nearOutlet: fluid.basinNearOutlet,
      farOutlet: fluid.basinFarOutlet,
      origin: () => [terrain.origins[0]!.x, terrain.origins[0]!.y],
      revision: () => `${blocks.bricks.revision}/${terrain.raised}/${terrain.water.layoutEpoch}/${fluid.basinLayout}`,
    },
  };
  return ground;
}
