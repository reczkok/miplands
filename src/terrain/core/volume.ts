import type { Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { barky, BEDROCK, glassy, Kind, kindInWord, leafy, STOREYS, VOLUME, withKindInWord, woody } from '../../world/cells.ts';
import { stainColorAt } from '../../world/stain.ts';
import { GROVE, heightOf, kindOf, treeOf, trunkOf } from '../../world/land.ts';
import * as recipesOf from '../../world/recipes.ts';
import type { Recipes } from '../../world/recipes.ts';
import { BASE, MARGIN, REACH_SLOPE, SPAN, STEP, Volume, VOXEL_WORDS, type Where } from './layout.ts';
import type { Levels } from './levels.ts';
import type { Maps } from './maps.ts';
import { groundKind, grovesNear, grownFrom } from './shaping.ts';

/** Words of four voxels along the volume's x. */
const ROW = VOLUME / 4;
/** Where the volume's cells start in its buffer, after its origin. */
const VOXELS_AT = d.memoryLayoutOf(Volume, (volume) => volume.voxels).offset;
/** The bytes of the volume's cells, a byte to a cell. */
const VOXEL_BYTES = VOXEL_WORDS * 4;
/**
 * The volume's floor never rises so far that the highest land under it lies lower than this many
 * cells over its floor, so over the land it stops, holding the land, and flying on fills nothing.
 */
const LID = STOREYS / 4;
/**
 * A fill's workgroup, 16 cells along x by 8 along z, reads the world's oaks of the grove squares
 * within two of its own once, `OAKS_ACROSS` by `OAKS_DOWN` from `oaksFrom`, by each square's place.
 */
const [OAKS_ACROSS, OAKS_DOWN] = [7, 6];

/** What the volume reads: the terrain's uniform, where the levels lie, level 0's map and the recipes' trees. */
export interface VolumeInputs {
  readonly where: TgpuUniform<typeof Where>;
  readonly levels: Levels;
  readonly maps: Maps;
  readonly recipes: Recipes;
}

/**
 * The volume: the cells round the eye, generated from level 0's map with the world's trees over it
 * and slid as it follows the eye, and each of its columns' roof and ground.
 */
export function create(root: TgpuRoot, { where, levels, maps, recipes }: VolumeInputs) {
  const { origins } = levels;
  const { map, unedited, uneditedAt } = maps;
  const volume = root.createBuffer(Volume).$usage('storage');
  const cells = volume.as('mutable');
  const oaks = tgpu.workgroupVar(d.arrayOf(d.vec4i, OAKS_ACROSS * OAKS_DOWN));
  const oaksFrom = tgpu.workgroupVar(d.vec2i);
  /** The highest cell over the ground any of the workgroup's oaks reaches, from 0 as a workgroup's memory starts. */
  const oaksTop = tgpu.workgroupVar(d.atomic(d.i32));
  const recipeKindsAt = recipes.kindsAtWith((square) => {
    'use gpu';
    const at = square - oaksFrom.$;
    return d.vec4i(oaks.$[d.u32(at.y * OAKS_ACROSS + at.x)]);
  });
  /** Reads the world's oaks that the workgroup `wid` of a fill reaches into `oaks`, one to a thread `lid`, before its threads read them. */
  const gatherOaks = (wid: d.v3u, lid: number) => {
    'use gpu';
    const first = where.$.levels[0].xy + MARGIN + d.vec2i(d.i32(wid.x * 16), d.i32(wid.y * 8));
    const from = std.bitShiftRight(first, d.vec2u(3)) - 2;
    if (lid === 0) oaksFrom.$ = d.vec2i(from);
    if (lid < OAKS_ACROSS * OAKS_DOWN) {
      const trunk = trunkOf((from + d.vec2i(d.i32(lid % OAKS_ACROSS), d.i32(std.intdiv(lid, OAKS_ACROSS)))) * GROVE);
      const oak = recipes.treeAt(trunk, uneditedAt(trunk));
      oaks.$[lid] = d.vec4i(oak);
      if (oak.w !== 0) std.atomicMax(oaksTop.$, oak.y + recipesOf.treeTopOf(oak.w));
    }
  };

  /** A word of four cells of the volume as generated: `id` names the word in its row, its row and its storey. */
  const generatedWord = (id: d.v3u) => {
    'use gpu';
    const corner = where.$.levels[0].xy + MARGIN;
    const first = d.vec2i(d.i32(id.x * 4), d.i32(id.y));
    const y = where.$.floor + d.i32(id.z);
    let word = d.u32(0);
    const tops = d.vec4i();
    for (let k = 0; k < 4; k++) {
      const at = first + d.vec2i(k, 0);
      const column = unedited.$[BASE + d.u32((at.y + MARGIN) * SPAN + at.x + MARGIN)];
      const top = heightOf(column);
      tops[k] = std.max(top, BEDROCK);
      // Under every column, a crater's and the sea's too, the world ends in bedrock
      if (y < BEDROCK) word = withKindInWord(word, k, Kind.bedrock);
      else if (y < top) word = withKindInWord(word, k, groundKind(kindOf(column), top - 1 - y));
    }
    const groves = grovesNear(corner + first);
    for (let n = 0; n < 4; n++) {
      const trunk = trunkOf((groves.xy + d.vec2i(n & 1, n >> 1) * groves.zw) * GROVE) - corner;
      const under = unedited.$[BASE + d.u32((trunk.y + MARGIN) * SPAN + trunk.x + MARGIN)];
      // A grove's tree that a world oak stands for grows nothing of its own
      if (treeOf(under).tall === 0 || recipes.replaces(under)) continue;
      for (let k = 0; k < 4; k++) {
        if (y < tops[k]) continue;
        word = withKindInWord(word, k, grownFrom(kindInWord(word, k), first + d.vec2i(k, 0) + corner, y, trunk + corner, under));
      }
    }
    // The recipes' trees: wood over anything, leaves into air. A word under the ground in all four
    // columns, or far over it, takes none
    const lowest = std.min(std.min(tops.x, tops.y), std.min(tops.z, tops.w));
    let ceiling = std.atomicLoad(oaksTop.$);
    if (recipes.rows.length > 0) {
      const highest = std.max(std.max(tops.x, tops.y), std.max(tops.z, tops.w));
      ceiling = std.max(ceiling, highest + recipes.highest + REACH_SLOPE);
    }
    if (y < lowest || y >= ceiling) return word;
    const grows = recipeKindsAt(d.vec3i(first.x + corner.x, y, first.y + corner.y));
    for (let k = 0; k < 4; k++) {
      if (y < tops[k]) continue;
      const grown = grows[k];
      const have = kindInWord(word, k);
      if (grown === 0 || (have !== 0 && !barky(grown))) continue;
      word = withKindInWord(word, k, grown);
    }
    return word;
  };

  /**
   * The volume's cells as last generated, before the bricks, so a move of level 0 or of the floor
   * takes the cells it keeps from here and generates only the slabs it uncovered.
   */
  const generated = root.createBuffer(d.arrayOf(d.u32, VOXEL_WORDS)).$usage('storage');
  const generatedBefore = generated.as('readonly');
  /**
   * How far the volume moved since it was generated, in words along x, rows along z and storeys up;
   * `WHOLE` for a fill that keeps nothing, which takes no cell from before.
   */
  const slide = root.createUniform(d.vec3i);
  const WHOLE = d.vec3i(ROW, VOLUME, STOREYS);
  /**
   * Generates the volume's cells, sliding those it keeps from before by `slide`, so one kernel
   * fills and slides. The fills dispatch whole workgroups over the volume, so every thread meets
   * the barrier.
   */
  const fillVolume = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [4, 8, 8],
      in: { id: d.builtin.globalInvocationId, wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ id, wid, lid }) => {
      'use gpu';
      // Only a workgroup with words the move uncovered generates any, and reads the oaks for them
      const first = d.vec3i(d.i32(wid.x * 4), d.i32(wid.y * 8), d.i32(wid.z * 8)) + slide.$;
      if (std.any(std.lt(first, d.vec3i())) || first.x + 4 > ROW || first.y + 8 > VOLUME || first.z + 8 > STOREYS) gatherOaks(wid, lid);
      std.workgroupBarrier();
      if (id.x >= ROW || id.y >= VOLUME || id.z >= STOREYS) return;
      const from = d.vec3i(id) + slide.$;
      let word = d.u32(0);
      if (std.all(std.ge(from, d.vec3i())) && from.x < ROW && from.y < VOLUME && from.z < STOREYS) word = generatedBefore.$[d.u32(from.x) + ROW * (d.u32(from.y) + VOLUME * d.u32(from.z))];
      else word = generatedWord(id);
      cells.$.voxels[id.x + ROW * (id.y + VOLUME * id.z)] = word;
      if (id.x + id.y + id.z === 0) cells.$.origin = d.vec4i(where.$.levels[0].xy + MARGIN, where.$.floor, 0);
    }),
  });
  /** Where the volume's corner and floor stood when it was last generated, x, z and floor. */
  const generatedAt = [Number.NaN, Number.NaN, Number.NaN];

  const voxels = volume.as('readonly');
  /** The kind of a cell of the volume, from its corner and floor. */
  const voxelAt = (p: d.v3i) => {
    'use gpu';
    const cell = d.u32(p.x + VOLUME * (p.z + VOLUME * p.y));
    return kindInWord(voxels.$.voxels[cell >>> 2], cell & 3);
  };

  /**
   * Exact 3D Amanatides–Woo voxel DDA occlusion walk from world point `start` along unit `toLight`
   * for distance `span`. Returns `1` along clear air/lamps, attenuates `0.8` per leaf cell, and
   * stops immediately at `blocked` upon entering any solid rock/earth block (zero 1-block wall leaks).
   */
  const clearTo = (start: d.v3f, toLight: d.v3f, span: number, blocked: number) => {
    'use gpu';
    if (span <= 0) return d.f32(1);
    const origin = d.vec3i(where.$.levels[0].xy.x + MARGIN, where.$.floor, where.$.levels[0].xy.y + MARGIN);
    let cell = d.vec3i(std.floor(start));
    const stepDir = d.vec3i(
      std.select(d.i32(-1), d.i32(1), toLight.x >= 0),
      std.select(d.i32(-1), d.i32(1), toLight.y >= 0),
      std.select(d.i32(-1), d.i32(1), toLight.z >= 0),
    );
    const inv = d.vec3f(
      std.select(d.f32(1e9), 1 / std.abs(toLight.x), std.abs(toLight.x) > 1e-5),
      std.select(d.f32(1e9), 1 / std.abs(toLight.y), std.abs(toLight.y) > 1e-5),
      std.select(d.f32(1e9), 1 / std.abs(toLight.z), std.abs(toLight.z) > 1e-5),
    );
    const nextEdge = d.vec3f(
      std.select(d.f32(cell.x), d.f32(cell.x + 1), toLight.x >= 0),
      std.select(d.f32(cell.y), d.f32(cell.y + 1), toLight.y >= 0),
      std.select(d.f32(cell.z), d.f32(cell.z + 1), toLight.z >= 0),
    );
    let tMax = std.abs(nextEdge - start) * inv;
    let vis = d.f32(1);
    for (let step = d.i32(0); step < 28; step++) {
      let t = d.f32(0);
      if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
        t = tMax.x;
        tMax.x += inv.x;
        cell.x += stepDir.x;
      } else if (tMax.y <= tMax.z) {
        t = tMax.y;
        tMax.y += inv.y;
        cell.y += stepDir.y;
      } else {
        t = tMax.z;
        tMax.z += inv.z;
        cell.z += stepDir.z;
      }
      if (t >= span) break;
      const v = cell - origin;
      if (v.x < 0 || v.x >= VOLUME || v.y < 0 || v.y >= STOREYS || v.z < 0 || v.z >= VOLUME) break;
      const kind = voxelAt(v);
      if (kind === Kind.air || kind === Kind.lamp || kind === Kind.glass) continue;
      if (kind === Kind.stained) {
        vis *= 0.85;
      } else if (leafy(kind)) {
        vis *= 0.8;
      } else {
        vis = blocked;
        break;
      }
    }
    return vis;
  };

  /**
   * Coloured 3D Amanatides–Woo voxel DDA walk returning `(tint.rgb, visibility)`: tracks stained-glass
   * panes crossed along the ray so torches and sunbeams cast real-time coloured stained light.
   */
  const clearTintTo = (start: d.v3f, toLight: d.v3f, span: number, blocked: number, stain: d.v4f) => {
    'use gpu';
    if (span <= 0) return d.vec4f(1, 1, 1, 1);
    const origin = d.vec3i(where.$.levels[0].xy.x + MARGIN, where.$.floor, where.$.levels[0].xy.y + MARGIN);
    let cell = d.vec3i(std.floor(start));
    const stepDir = d.vec3i(
      std.select(d.i32(-1), d.i32(1), toLight.x >= 0),
      std.select(d.i32(-1), d.i32(1), toLight.y >= 0),
      std.select(d.i32(-1), d.i32(1), toLight.z >= 0),
    );
    const inv = d.vec3f(
      std.select(d.f32(1e9), 1 / std.abs(toLight.x), std.abs(toLight.x) > 1e-5),
      std.select(d.f32(1e9), 1 / std.abs(toLight.y), std.abs(toLight.y) > 1e-5),
      std.select(d.f32(1e9), 1 / std.abs(toLight.z), std.abs(toLight.z) > 1e-5),
    );
    const nextEdge = d.vec3f(
      std.select(d.f32(cell.x), d.f32(cell.x + 1), toLight.x >= 0),
      std.select(d.f32(cell.y), d.f32(cell.y + 1), toLight.y >= 0),
      std.select(d.f32(cell.z), d.f32(cell.z + 1), toLight.z >= 0),
    );
    let tMax = std.abs(nextEdge - start) * inv;
    let vis = d.f32(1);
    let tint = d.vec3f(1, 1, 1);
    let stained = false;
    const v0 = cell - origin;
    if (v0.x >= 0 && v0.x < VOLUME && v0.y >= 0 && v0.y < STOREYS && v0.z >= 0 && v0.z < VOLUME) {
      if (voxelAt(v0) === Kind.stained) {
        tint = stainColorAt(cell, stain);
        stained = true;
        vis *= 0.94;
      }
    }
    for (let step = d.i32(0); step < 28; step++) {
      let t = d.f32(0);
      if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
        t = tMax.x;
        tMax.x += inv.x;
        cell.x += stepDir.x;
      } else if (tMax.y <= tMax.z) {
        t = tMax.y;
        tMax.y += inv.y;
        cell.y += stepDir.y;
      } else {
        t = tMax.z;
        tMax.z += inv.z;
        cell.z += stepDir.z;
      }
      if (t >= span) break;
      const v = cell - origin;
      if (v.x < 0 || v.x >= VOLUME || v.y < 0 || v.y >= STOREYS || v.z < 0 || v.z >= VOLUME) break;
      const kind = voxelAt(v);
      if (kind === Kind.air || kind === Kind.lamp || kind === Kind.glass) continue;
      if (kind === Kind.stained) {
        const sc = stainColorAt(cell, stain);
        if (!stained) {
          tint = d.vec3f(sc);
          stained = true;
          vis *= 0.94;
        } else {
          // Grazing a second pane of the same wall blends smoothly instead of crushing colour to black
          tint = std.mix(tint, sc, 0.35);
        }
      } else if (leafy(kind)) {
        vis *= 0.8;
      } else {
        vis = blocked;
        break;
      }
    }
    return d.vec4f(tint, vis);
  };

  /**
   * Each volume column's roof, the top of its highest solid cell, and over it its crown of leaves;
   * a column solid to the volume's top takes its roof from level 0's map.
   */
  const roofs = root.createBuffer(d.arrayOf(d.vec2i, VOLUME * VOLUME)).$usage('storage');
  const roof = roofs.as('mutable');
  /**
   * Each volume column's ground: the top of its highest solid cell that is not a tree's, or level
   * 0's where it lies over or under the volume.
   */
  const grounds = root.createBuffer(d.arrayOf(d.i32, VOLUME * VOLUME)).$usage('storage');
  const grounded = grounds.as('mutable');

  const raise = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      const floor = where.$.floor;
      const column = map.$[(id.y + MARGIN) * SPAN + id.x + MARGIN];
      // The ground is the top of the stretch that holds the generated ground's top cell, or the
      // highest top under that cell where it is dug out: a roof or a deck over it is a stretch of its own
      const generated = std.max(heightOf(unedited.$[BASE + (id.y + MARGIN) * SPAN + id.x + MARGIN]) - 1 - floor, 0);
      let top = d.i32(0);
      let crown = d.i32(0);
      let ground = d.i32(-1);
      let stretch = d.i32(-1);
      for (let y = d.i32(STOREYS - 1); y >= 0; y--) {
        const kind = voxelAt(d.vec3i(d.i32(id.x), y, d.i32(id.y)));
        if (kind !== Kind.air && kind !== Kind.lamp && top === 0 && !leafy(kind) && !glassy(kind)) top = floor + y + 1;
        if (kind !== Kind.air && top === 0 && crown === 0) crown = floor + y + 1;
        if (kind === Kind.air || woody(kind)) {
          stretch = -1;
          continue;
        }
        if (stretch < 0) stretch = y;
        if (y <= generated) {
          ground = floor + stretch + 1;
          break;
        }
      }
      if (ground < 0) ground = std.min(heightOf(column), floor);
      if (ground === floor + STOREYS) {
        ground = std.max(ground, heightOf(column));
        top = std.max(top, heightOf(column));
      }
      roof.$[id.y * VOLUME + id.x] = d.vec2i(top, crown);
      grounded.$[id.y * VOLUME + id.x] = ground;
    }),
  });

  /** The height of the volume's lowest layer, and the one the eye would put it at. */
  let floor = Number.NaN;
  let aimed = Number.NaN;
  /** How many times the grounds were raised, which the water's spaces follow. */
  let raised = 0;

  return {
    volume,
    cells,
    generated,
    voxelAt,
    clearTo,
    clearTintTo,
    roofs,
    roof,
    grounds,
    fillVolume,
    raise,

    /** The height of the volume's lowest layer. */
    get floor() {
      return floor;
    },
    /** How many frames raised the grounds so far: the volume filled again or was edited. */
    get raised() {
      return raised;
    },

    /**
     * Moves the volume's floor where the eye at height `y` has strayed three quarters of a step
     * from its middle height, in the levels' steps, and holds it under `land`, the land's top under
     * it; returns whether it moved.
     */
    rise(y: number, land: number) {
      const step = STEP;
      if (!(Math.abs(y - (aimed + STOREYS / 2)) <= step * 0.75)) aimed = Math.max(0, Math.round((y - STOREYS / 2) / step) * step);
      const lid = Math.max(0, Math.floor((land - LID) / step) * step);
      const was = floor;
      floor = Math.min(aimed, lid);
      return floor !== was;
    },

    /**
     * Generates the volume's cells at level 0's corner and the floor into `pass`: with `slides`, a
     * move that keeps the land as generated slides the cells it keeps. Returns whether the cells
     * as generated changed, for `keep` to copy once the pass ends.
     */
    generate(pass: TgpuComputePass, slides: boolean) {
      const [x, z] = [origins[0]!.x + MARGIN, origins[0]!.y + MARGIN];
      const [dx, dz, dy] = [x - generatedAt[0]!, z - generatedAt[1]!, floor - generatedAt[2]!];
      const slid = slides && dx % 4 === 0 && Math.abs(dx) < VOLUME && Math.abs(dz) < VOLUME && Math.abs(dy) < STOREYS;
      slide.write(slid ? d.vec3i(dx / 4, dz, dy) : WHOLE);
      fillVolume.with(pass).dispatchWorkgroups(VOLUME / 16, VOLUME / 8, STOREYS / 8);
      generatedAt.splice(0, 3, x, z, floor);
      return !slid || dx !== 0 || dz !== 0 || dy !== 0;
    },

    /** Keeps the volume's cells as generated, for the next move to slide from. */
    keep(frame: Frame) {
      root.unwrap(frame.encoder).copyBufferToBuffer(root.unwrap(volume), VOXELS_AT, root.unwrap(generated), 0, VOXEL_BYTES);
    },

    /** Raises each volume column's roof and ground from its cells. */
    raiseGrounds(pass: TgpuComputePass) {
      raise.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
      raised++;
    },
  };
}

export type TerrainVolume = ReturnType<typeof create>;
