import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { SIDE, SIDE_SHIFT, SIDES } from '../../world/bricks.ts';
import { VOLUME } from '../../world/cells.ts';
import { heightOf, stillOf } from '../../world/land.ts';
import { MARGIN, SPAN, type Terrain } from '../../terrain/terrain.ts';
import { AWAKE, settledIn } from '../pools.ts';
import {
  ACTIVITY,
  AROUND,
  Awake,
  Cells,
  COLUMNS,
  Depths,
  Far,
  FACE,
  FACE_SHIFT,
  faceIndex,
  faceKind,
  Pours,
  Ring,
  SHUT,
  ShelfDraw,
  STORAGE_BUFFERS,
  Tiles,
  TILES,
} from './schema.ts';

/** World coordinates wrap to stable window slots as the eye moves */
export function create(root: TgpuRoot, terrain: Terrain) {
  const cells = root.createBuffer(Cells).$usage('storage');
  const cell = cells.as('mutable');
  const held = cells.as('readonly');
  const shelfDraws = root.createBuffer(ShelfDraw, (buffer) => buffer.patch({ vertexCount: 6 })).$usage('storage', 'indirect');
  const shelfCount = shelfDraws.as('mutable');
  const pours = root.createBuffer(Pours).$usage('storage');
  const poured = pours.as('readonly');
  const depths = root.createBuffer(Depths).$usage('storage');
  const depth = depths.as('mutable');
  /**
   * Each awake tile's flows, as the window's columns keep theirs, 16 × 16 a tile by its index;
   * then each column's top as its flows were set, the share of what comes in that it takes and
   * how far its water rose at the last step; then the flows that moved water at the last step,
   * which the next step's flows build on.
   */
  const farFlows = root.createBuffer(d.arrayOf(d.vec4f, 3 * AWAKE * COLUMNS)).$usage('storage');
  const flowed = farFlows.as('mutable');
  const activities = root.createBuffer(d.arrayOf(d.atomic(d.u32), ACTIVITY)).$usage('storage');
  const activity = activities.as('mutable');
  const far = STORAGE_BUFFERS > 8 ? root.createReadonly(Far) : root.createUniform(Far);
  const ringed = root.createUniform(Ring);
  const ringSeas = root.createBuffer(d.arrayOf(d.u32, AROUND * AROUND)).$usage('storage');
  const ringSea = ringSeas.as('mutable');
  const tiled = root.createUniform(Tiles);

  const grounds = terrain.grounds.as('readonly');
  const map = terrain.maps.as('readonly');
  const stills = terrain.stills.as('readonly');
  const pool = terrain.pools.as('mutable');
  const settled = settledIn(pool);
  const bed = terrain.beds.as('readonly');
  const rim = terrain.rims.as('readonly');
  const seaSides = terrain.seas.as('readonly');
  const { records, where } = terrain;

  const cornerOf = () => {
    'use gpu';
    return where.$.levels[0].xy + MARGIN;
  };
  const slotOf = (column: d.v2i) => {
    'use gpu';
    const wrapped = ((column % VOLUME) + VOLUME) % VOLUME;
    return d.u32(wrapped.y * VOLUME + wrapped.x);
  };
  const within = (local: d.v2i) => {
    'use gpu';
    return local.x >= 0 && local.y >= 0 && local.x < VOLUME && local.y < VOLUME;
  };

  /** A cell of level 0's map by a column's place in the window, which the map holds 64 columns past */
  const mapped = (local: d.v2i) => {
    'use gpu';
    return d.u32((local.y + MARGIN) * SPAN + local.x + MARGIN);
  };
  const inTile = (column: d.v2i) => {
    'use gpu';
    return d.u32((column.y & (SIDE - 1)) * SIDE + (column.x & (SIDE - 1)));
  };
  const laneAt = (lane: number) => {
    'use gpu';
    return d.vec2i(lane & (SIDE - 1), lane >>> SIDE_SHIFT);
  };
  /** The column across side `side` of a column at `local` in its tile, as a place in its own tile */
  const acrossOf = (local: d.v2i, side: number) => {
    'use gpu';
    return inTile(local + SIDES.$[side]);
  };
  const tileOf = (column: d.v2i) => {
    'use gpu';
    return std.bitShiftRight(column, d.vec2u(SIDE_SHIFT));
  };

  /** Half 0 addresses the old window and half 1 the new window */
  const poolOf = (column: d.v2i, corner: d.v2i, half: number) => {
    'use gpu';
    const tile = tileOf(column) - corner;
    if (std.any(std.lt(tile, d.vec2i())) || std.any(std.ge(tile, d.vec2i(TILES)))) return d.u32(SHUT);
    const n = d.u32(half * TILES * TILES + tile.y * TILES + tile.x);
    return tiled.$.slots[n >>> 2][n & 3];
  };
  const landGroundAt = (local: d.v2i) => {
    'use gpu';
    return d.f32(grounds.$[local.y * VOLUME + local.x]);
  };

  /** The place about the window of the tile of a world column just past its edge */
  const ringAt = (column: d.v2i) => {
    'use gpu';
    const tile = tileOf(column) - tileOf(cornerOf()) + 1;
    return d.u32(tile.y * AROUND + tile.x);
  };
  /** The water at rest over a column of the window, as the generator left it: its still water over its land as generated and shaped, before any edit */
  const restAt = (local: d.v2i) => {
    'use gpu';
    const top = stills.$[mapped(local)];
    const base = d.f32(heightOf(stills.$[SPAN * SPAN + mapped(local)]));
    return std.select(0, std.max(stillOf(top) - base, 0), top > 0);
  };
  const writeDepth = (slot: number, water: number, churn: number, ground: number) => {
    'use gpu';
    depth.$[slot] = d.vec2u(std.bitcastF32toU32(water), std.pack2x16float(d.vec2f(ground, churn)));
  };
  /** Whether a column of the window lies in a tile the window could not take, while it is over its capacity */
  const unbacked = (local: d.v2i) => {
    'use gpu';
    if (ringed.$.capped === 0) return false;
    const tile = tileOf(local);
    const index = d.u32(tile.y * TILES + tile.x);
    return ((ringed.$.slotted[index >>> 5] >>> (index & 31)) & 1) === 0;
  };
  /** Whether the slice a column's tile was laid for is the one its slot's records hold */
  const readySlice = (column: d.v2i, local: d.v2i) => {
    'use gpu';
    const tile = tileOf(local);
    const index = d.u32(tile.y * TILES + tile.x);
    const expected = tiled.$.versions[index >>> 2][index & 3];
    if (expected === 0) return true;
    const slot = poolOf(column, tiled.$.after, 1);
    return slot !== SHUT && pool.$.geometry[slot] === expected;
  };

  /**
   * The thread's column: the world column its slot holds while the window stands where it does,
   * then that column's place in the window
   */
  const threadOf = (id: d.v3u) => {
    'use gpu';
    const corner = cornerOf();
    const local = (((d.vec2i(id.xy) - corner) % VOLUME) + VOLUME) % VOLUME;
    return d.vec4i(corner + local, local);
  };
  const liveFace = (face: number, generation: number) => {
    'use gpu';
    if (faceKind(face) === FACE.tile && pool.$.status[faceIndex(face)].x !== generation) return d.u32(FACE.held << FACE_SHIFT);
    return d.u32(face);
  };
  const hasBed = (index: number, me: d.Infer<typeof Awake>) => {
    'use gpu';
    return me.slot !== SHUT && pool.$.status[index].x === me.generation;
  };
  const bedReady = tgpu.workgroupVar(d.u32);
  const groupHasBed = (index: number, lid: number, me: d.Infer<typeof Awake>) => {
    'use gpu';
    if (lid === 0) bedReady.$ = d.u32(hasBed(index, me));
    return std.workgroupUniformLoad(bedReady.$) !== 0;
  };
  /**
   * An awake tile's column, by the tile's index and the column's place in it: the index, its
   * slot, the slot's block of records and the column's entry there.
   */
  const farColumnIn = (index: number, slot: number, at: number) => {
    'use gpu';
    const block = records.blockOf(slot);
    const entry = records.entryOf(block, at);
    return d.vec4u(index, slot, records.firstIn(block, entry.x), entry.y);
  };
  const farColumnOf = (index: number, at: number) => {
    'use gpu';
    return farColumnIn(index, far.$.tiles[index].slot, at);
  };

  return {
    root,
    terrain,
    records,
    where,
    settled,
    cells,
    cell,
    held,
    shelfDraws,
    shelfCount,
    pours,
    poured,
    depths,
    depth,
    farFlows,
    flowed,
    activities,
    activity,
    far,
    ringed,
    ringSeas,
    ringSea,
    tiled,
    grounds,
    map,
    stills,
    pool,
    bed,
    rim,
    seaSides,
    cornerOf,
    slotOf,
    within,
    mapped,
    inTile,
    laneAt,
    acrossOf,
    tileOf,
    poolOf,
    landGroundAt,
    ringAt,
    restAt,
    writeDepth,
    unbacked,
    readySlice,
    threadOf,
    liveFace,
    hasBed,
    groupHasBed,
    farColumnIn,
    farColumnOf,
    destroy() {
      for (const made of [cells, shelfDraws, pours, depths, farFlows, activities, ringSeas, far.buffer]) made.destroy();
    },
  };
}
export type State = ReturnType<typeof create>;
