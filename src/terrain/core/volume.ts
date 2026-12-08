import type { Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { barky, BEDROCK, glassy, Kind, kindInWord, leafy, STOREYS, VOLUME, withKindInWord, woody } from '../../world/cells.ts';
import { stainColorAt } from '../../world/stain.ts';
import { GROVE, heightOf, kindOf, treeOf, trunkOf } from '../../world/land.ts';
import * as recipesOf from '../../world/recipes.ts';
import type { Recipes } from '../../world/recipes.ts';
import { bottomOf, topOf } from '../../world/runs.ts';
import { BASE, HANDLES, MARGIN, REACH_SLOPE, SPAN, STEP, Volume, VOXEL_WORDS, type Where } from './layout.ts';
import type { Levels } from './levels.ts';
import type { Maps } from './maps.ts';
import { groundKind, grovesNear, grownFrom } from './shaping.ts';

/** Words per volume row, four voxels each along x */
const ROW = VOLUME / 4;
/** Byte offset of the cells after the origin header */
const VOXELS_AT = d.memoryLayoutOf(Volume, (volume) => volume.voxels).offset;
const VOXEL_BYTES = VOXEL_WORDS * 4;
/** The floor stays at least this far below the land so flying high keeps the land in the volume */
const LID = STOREYS / 4;
/** Grove squares cached per 16 × 8 fill workgroup: its own squares plus two on each side, from `oaksFrom` */
const [OAKS_ACROSS, OAKS_DOWN] = [7, 6];

export interface VolumeInputs {
  readonly where: TgpuUniform<typeof Where>;
  readonly levels: Levels;
  readonly maps: Maps;
  readonly recipes: Recipes;
}

/** Cells around the eye generated from level 0's map plus world trees, slid as the eye moves, with per-column roof and ground */
export function create(root: TgpuRoot, { where, levels, maps, recipes }: VolumeInputs) {
  const { origins } = levels;
  const { map, unedited, uneditedAt } = maps;
  const volume = root.createBuffer(Volume).$usage('storage');
  const cells = volume.as('mutable');
  const oaks = tgpu.workgroupVar(d.arrayOf(d.vec4i, OAKS_ACROSS * OAKS_DOWN));
  const oaksFrom = tgpu.workgroupVar(d.vec2i);
  /** Highest cell reached by the workgroup's oaks. Workgroup memory starts at 0 */
  const oaksTop = tgpu.workgroupVar(d.atomic(d.i32));
  const recipeKindsAt = recipes.kindsAtWith((square) => {
    'use gpu';
    const at = square - oaksFrom.$;
    return d.vec4i(oaks.$[d.u32(at.y * OAKS_ACROSS + at.x)]);
  });
  /** One oak per thread into `oaks`. Callers must barrier before reading */
  const gatherOaks = (wid: d.v3u, lid: number) => {
    'use gpu';
    const first = where.$.levels[0].xy + MARGIN + d.vec2i(wid.x * 16, wid.y * 8);
    const from = std.bitShiftRight(first, d.vec2u(3)) - 2;
    if (lid === 0) oaksFrom.$ = d.vec2i(from);
    if (lid < OAKS_ACROSS * OAKS_DOWN) {
      const trunk = trunkOf((from + d.vec2i(lid % OAKS_ACROSS, std.intdiv(lid, OAKS_ACROSS))) * GROVE);
      const oak = recipes.treeAt(trunk, uneditedAt(trunk));
      oaks.$[lid] = d.vec4i(oak);
      if (oak.w !== 0) std.atomicMax(oaksTop.$, oak.y + recipesOf.treeTopOf(oak.w));
    }
  };

  /** `id` is (word in row, row, storey) */
  const generatedWord = (id: d.v3u) => {
    'use gpu';
    const corner = where.$.levels[0].xy + MARGIN;
    const first = d.vec2i(id.x * 4, id.y);
    const y = where.$.floor + d.i32(id.z);
    let word = d.u32(0);
    const tops = d.vec4i();
    for (let k = 0; k < 4; k++) {
      const at = first + d.vec2i(k, 0);
      const column = unedited.$[BASE + d.u32((at.y + MARGIN) * SPAN + at.x + MARGIN)];
      const top = heightOf(column);
      tops[k] = std.max(top, BEDROCK);
      // Bedrock under every column, craters and sea included
      if (y < BEDROCK) word = withKindInWord(word, k, Kind.bedrock);
      else if (y < top) word = withKindInWord(word, k, groundKind(kindOf(column), top - 1 - y));
    }
    const groves = grovesNear(corner + first);
    for (let n = 0; n < 4; n++) {
      const trunk = trunkOf((groves.xy + d.vec2i(n & 1, n >> 1) * groves.zw) * GROVE) - corner;
      const under = unedited.$[BASE + d.u32((trunk.y + MARGIN) * SPAN + trunk.x + MARGIN)];
      // Skip grove trees replaced by a world oak
      if (treeOf(under).tall === 0 || recipes.replaces(under)) continue;
      for (let k = 0; k < 4; k++) {
        if (y < tops[k]) continue;
        word = withKindInWord(word, k, grownFrom(kindInWord(word, k), first + d.vec2i(k, 0) + corner, y, trunk + corner, under));
      }
    }
    // Recipe wood overwrites anything, leaves only fill air. Skip words fully underground or far above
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

  /** Cells as last generated, before bricks, so a move only generates the uncovered slabs */
  const generated = root.createBuffer(d.arrayOf(d.u32, VOXEL_WORDS)).$usage('storage');
  const generatedBefore = generated.as('readonly');
  /** Move since the last generation in (words, rows, storeys). `WHOLE` keeps nothing. A `vec4i` since Safari mispacks a uniform lone `vec3`, bare or in a struct */
  const slide = root.createUniform(d.vec4i);
  const WHOLE = [ROW, VOLUME, STOREYS, 0] as const;
  const slid: [number, number, number, number] = [0, 0, 0, 0];
  /** Fills and slides in one kernel. Dispatches cover whole workgroups so every thread reaches the barrier */
  const fillVolume = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [4, 8, 8],
      in: { id: d.builtin.globalInvocationId, wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ id, wid, lid }) => {
      'use gpu';
      // Only workgroups with uncovered words gather oaks
      const first = d.vec3i(wid * d.vec3u(4, 8, 8)) + slide.$.xyz;
      if (std.any(std.lt(first, d.vec3i())) || first.x + 4 > ROW || first.y + 8 > VOLUME || first.z + 8 > STOREYS) gatherOaks(wid, lid);
      std.workgroupBarrier();
      if (id.x >= ROW || id.y >= VOLUME || id.z >= STOREYS) return;
      const from = d.vec3i(id) + slide.$.xyz;
      let word = d.u32(0);
      if (std.all(std.ge(from, d.vec3i())) && from.x < ROW && from.y < VOLUME && from.z < STOREYS)
        word = generatedBefore.$[d.u32(from.x) + ROW * (d.u32(from.y) + VOLUME * d.u32(from.z))];
      else word = generatedWord(id);
      cells.$.voxels[id.x + ROW * (id.y + VOLUME * id.z)] = word;
      if (id.x + id.y + id.z === 0) cells.$.origin = d.vec4i(where.$.levels[0].xy + MARGIN, where.$.floor, 0);
    }),
  });
  /** Corner x, z and floor at the last generation */
  const generatedAt = [Number.NaN, Number.NaN, Number.NaN];

  const voxels = volume.as('readonly');
  const voxelAt = (p: d.v3i) => {
    'use gpu';
    const cell = d.u32(p.x + VOLUME * (p.z + VOLUME * p.y));
    return kindInWord(voxels.$.voxels[cell >>> 2], cell & 3);
  };

  /** Whether a cell, relative to the volume's corner, lies inside it */
  const inVolume = (v: d.v3i) => {
    'use gpu';
    return std.all(std.ge(v, d.vec3i())) && std.all(std.lt(v, d.vec3i(VOLUME, STOREYS, VOLUME)));
  };

  /** Amanatides–Woo occlusion walk: air and glass pass, leaves ×0.8, stained ×0.85, solid returns `blocked` */
  const clearTo = (start: d.v3f, toLight: d.v3f, span: number, blocked: number) => {
    'use gpu';
    if (span <= 0) return d.f32(1);
    const origin = d.vec3i(where.$.levels[0].x + MARGIN, where.$.floor, where.$.levels[0].y + MARGIN);
    let cell = d.vec3i(std.floor(start));
    const ahead = std.ge(toLight, d.vec3f());
    const stepDir = std.select(d.vec3i(-1), d.vec3i(1), ahead);
    const inv = std.select(d.vec3f(1e9), 1 / std.abs(toLight), std.gt(std.abs(toLight), d.vec3f(1e-5)));
    const nextEdge = d.vec3f(cell + std.select(d.vec3i(), d.vec3i(1), ahead));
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
      if (!inVolume(v)) break;
      const kind = voxelAt(v);
      if (kind === Kind.air || kind === Kind.lamp || kind === Kind.glass) continue;
      if (kind === Kind.stained) vis *= 0.85;
      else if (leafy(kind)) vis *= 0.8;
      else {
        vis = blocked;
        break;
      }
    }
    return vis;
  };

  /** `clearTo` that also returns the stained glass tint as `(tint, vis)` */
  const clearTintTo = (start: d.v3f, toLight: d.v3f, span: number, blocked: number, stain: d.v4f) => {
    'use gpu';
    if (span <= 0) return d.vec4f(1);
    const origin = d.vec3i(where.$.levels[0].x + MARGIN, where.$.floor, where.$.levels[0].y + MARGIN);
    let cell = d.vec3i(std.floor(start));
    const ahead = std.ge(toLight, d.vec3f());
    const stepDir = std.select(d.vec3i(-1), d.vec3i(1), ahead);
    const inv = std.select(d.vec3f(1e9), 1 / std.abs(toLight), std.gt(std.abs(toLight), d.vec3f(1e-5)));
    const nextEdge = d.vec3f(cell + std.select(d.vec3i(), d.vec3i(1), ahead));
    let tMax = std.abs(nextEdge - start) * inv;
    let vis = d.f32(1);
    let tint = d.vec3f(1);
    let stained = false;

    const v0 = cell - origin;
    if (inVolume(v0)) {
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
      if (!inVolume(v)) break;
      const kind = voxelAt(v);
      if (kind === Kind.air || kind === Kind.lamp || kind === Kind.glass) continue;
      if (kind === Kind.stained) {
        const sc = stainColorAt(cell, stain);
        if (!stained) {
          tint = d.vec3f(sc);
          stained = true;
          vis *= 0.94;
        } else {
          // Grazing a second pane blends instead of multiplying colour down to black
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

  /** Per column: top of the highest solid cell and of the leaf crown above. Columns solid to the top use level 0's map */
  const roofs = root.createBuffer(d.arrayOf(d.vec2i, VOLUME * VOLUME)).$usage('storage');
  const roof = roofs.as('mutable');
  /** Per column: highest non-tree solid top, or level 0's height when it lies outside the volume */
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
      const at = (id.y + MARGIN) * SPAN + id.x + MARGIN;
      const column = map.$[at];
      const base = heightOf(unedited.$[BASE + at]);
      // Ground is the top of the run holding the generated top cell, or the highest top beneath it
      // where dug out. Roofs and decks above form their own runs
      const generated = base - 1 - floor;
      let top = d.i32(0);
      let crown = d.i32(0);
      let ground = d.i32(-1);
      let stretch = d.i32(-1);
      for (let y = d.i32(STOREYS - 1); y >= 0; y--) {
        const kind = voxelAt(d.vec3i(id.x, y, id.y));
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
      if (ground < 0) {
        // When the generated ground lies below the volume or was dug below it, read the column's runs
        // so overhangs crossing storey 0 do not pose as the ground bed
        const list = map.$[HANDLES + at];
        if (list !== 0) {
          ground = 0;
          const count = map.$[list] & 0xffff;
          for (let i = d.u32(0); i < count; i++) {
            const run = map.$[list + 1 + i];
            if (bottomOf(run) < base) ground = topOf(run);
          }
        } else if (stretch >= 0) {
          ground = floor + stretch + 1;
        } else {
          ground = std.min(heightOf(column), floor);
        }
      }
      if (ground === floor + STOREYS) ground = std.max(ground, heightOf(column));
      if (top === floor + STOREYS) top = std.max(top, heightOf(column));
      roof.$[id.y * VOLUME + id.x] = d.vec2i(top, crown);
      grounded.$[id.y * VOLUME + id.x] = ground;
    }),
  });

  /** Current floor, and the floor the eye asks for before the land cap */
  let floor = Number.NaN;
  let aimed = Number.NaN;
  /** Water spaces follow this counter */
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

    get floor() {
      return floor;
    },
    get raised() {
      return raised;
    },

    /**
     * Snaps the floor to level steps once the eye strays three quarters of a step from the middle,
     * capped below `land`. Returns whether it moved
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
     * With `slides`, keeps overlapping cells and generates only the rest. Returns whether the
     * generated cells changed, so `keep` copies them after the pass
     */
    generate(pass: TgpuComputePass, slides: boolean) {
      const [x, z] = [origins[0]!.x + MARGIN, origins[0]!.y + MARGIN];
      const [dx, dz, dy] = [x - generatedAt[0]!, z - generatedAt[1]!, floor - generatedAt[2]!];
      const kept = slides && dx % 4 === 0 && Math.abs(dx) < VOLUME && Math.abs(dz) < VOLUME && Math.abs(dy) < STOREYS;
      if (kept) {
        slid[0] = dx / 4;
        slid[1] = dz;
        slid[2] = dy;
      }
      slide.write(kept ? slid : WHOLE);
      fillVolume.with(pass).dispatchWorkgroups(VOLUME / 16, VOLUME / 8, STOREYS / 8);
      generatedAt[0] = x;
      generatedAt[1] = z;
      generatedAt[2] = floor;
      return !kept || dx !== 0 || dz !== 0 || dy !== 0;
    },

    keep(frame: Frame) {
      root.unwrap(frame.encoder).copyBufferToBuffer(volume.buffer, VOXELS_AT, generated.buffer, 0, VOXEL_BYTES);
    },

    raiseGrounds(pass: TgpuComputePass) {
      raise.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
      raised++;
    },
  };
}

export type TerrainVolume = ReturnType<typeof create>;
