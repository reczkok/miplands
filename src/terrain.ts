import { cameras, readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Blocks } from './blocks.ts';
import { CEILING, DRY_SHIFT, HEIGHT_MASK, Kind, KIND_SHIFT, SEA, VOLUME } from './cells.ts';
import { columnAt, heightOf, kindOf, treeAt, treeOf, trunkOf } from './land.ts';

/** Clipmap levels: level `k` holds a column every `2 ** k` cells. */
export const LEVELS = 7;
/** Cells along a level's side. */
export const SPAN = 256;
/** Cells of level 0 on each side of the volume. */
export const MARGIN = (SPAN - VOLUME) / 2;
/** A level follows the eye in steps of this many of its cells, so every border stays on a grove. */
const STEP = 16;
/**
 * A level serves points up to twice this many of its columns from the eye. Its centre strays at
 * most 12 columns from the eye and its side reaches 128, so what it serves lies well inside it
 * wherever it stands, and a point is read from the same level before and after a level moves.
 */
export const SERVES = 40;
const EDITS = 8192;
/** A drop to a neighbour steeper than this, in cells per column of the level, bares a column to rock. */
const STEEP = 2.2;
/** Words of four voxels along the volume's x. */
const ROW = VOLUME / 4;

const Where = d.struct({
  /** For each level, the world column of its cell (0, 0), then its cell where the finer one begins. */
  levels: d.arrayOf(d.vec4i, LEVELS),
  /** A bit per level whose map fills this frame. */
  moved: d.u32,
  edits: d.u32,
  patches: d.u32,
});
const Volume = d.struct({ origin: d.vec4i, voxels: d.arrayOf(d.u32, (VOLUME * VOLUME * CEILING) / 4) });
/** Bytes of a word of voxels to keep, and the kinds to put in the others. */
const Edit = d.struct({ word: d.u32, keep: d.u32, kinds: d.u32 });
const Patch = d.struct({ cell: d.u32, column: d.u32 });

/** How many octaves out from level 0 a point lies from the eye: its level is the floor, clamped. */
export const octaveOf = (xz: d.v2f) => {
  'use gpu';
  const off = std.abs(xz - cameras.current.$.position.xz);
  return std.log2(std.max(std.max(off.x, off.y), 1) / SERVES);
};

/** The kind of a ground cell `depth` cells under a surface of `surface`. */
const groundKind = tgpu.fn([d.u32, d.i32], d.u32)((surface, depth) => {
  'use gpu';
  if (depth === 0) return surface;
  if (surface === Kind.ash || surface === Kind.clay) return surface;
  if (depth > 3 || surface === Kind.stone || surface === Kind.snow) return d.u32(Kind.stone);
  return std.select(d.u32(Kind.soil), d.u32(Kind.sand), surface === Kind.sand);
});

/**
 * Creates the terrain's data: a map of packed columns per clipmap level and a volume of voxels
 * around the eye, filled by kernels from `land` and patched with the player's edits.
 */
export function create(root: TgpuRoot) {
  const maps = root.createBuffer(d.arrayOf(d.u32, LEVELS * SPAN * SPAN)).$usage('storage');
  const volume = root.createBuffer(Volume).$usage('storage');
  const edits = root.createBuffer(d.arrayOf(Edit, EDITS)).$usage('storage');
  const patches = root.createBuffer(d.arrayOf(Patch, EDITS)).$usage('storage');
  const where = root.createUniform(Where);
  const map = maps.as('mutable');
  const cells = volume.as('mutable');
  const edit = edits.as('readonly');
  const patch = patches.as('readonly');

  const fillMaps = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= SPAN || id.y >= SPAN || id.z >= LEVELS) return;
      if (((where.$.moved >>> id.z) & 1) === 0) return;
      const spacing = d.i32(1) << id.z;
      const cell = where.$.levels[id.z].xy + d.vec2i(id.xy) * spacing;
      map.$[(id.z * SPAN + id.y) * SPAN + id.x] = columnAt(cell, spacing);
    }),
  });

  /** Bares grass and snow to rock on a column that drops steeply to a neighbour, so cliffs show stone. */
  const steepen = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x < 1 || id.y < 1 || id.x >= SPAN - 1 || id.y >= SPAN - 1 || id.z >= LEVELS) return;
      if (((where.$.moved >>> id.z) & 1) === 0) return;
      const at = (id.z * SPAN + id.y) * SPAN + id.x;
      // Only kinds change here, so a neighbour's height reads the same while it is written
      const column = map.$[at];
      const kind = kindOf(column);
      if (kind !== Kind.grass && kind !== Kind.snow) return;
      const top = heightOf(column);
      let drop = d.i32(0);
      for (let n = 0; n < 4; n++) {
        const side = d.vec2i(std.select(d.i32(0), 1 - 2 * (n & 1), n < 2), std.select(1 - 2 * (n & 1), d.i32(0), n < 2));
        const beside = map.$[d.u32(d.i32(at) + side.x + side.y * SPAN)];
        const leafy = kindOf(beside) >= Kind.leaf && kindOf(beside) <= Kind.rust && kindOf(beside) !== Kind.snow;
        if (!leafy) drop = std.max(drop, std.abs(heightOf(beside) - top));
      }
      if (d.f32(drop) > STEEP * d.f32(d.i32(1) << id.z)) {
        map.$[at] = (column & (HEIGHT_MASK | (0x1f << DRY_SHIFT))) | (d.u32(Kind.stone) << KIND_SHIFT);
      }
    }),
  });

  const fillVolume = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [4, 8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= ROW || id.y >= VOLUME || id.z >= CEILING) return;
      const corner = where.$.levels[0].xy + MARGIN;
      const first = d.vec2i(d.i32(id.x * 4), d.i32(id.y));
      const y = d.i32(id.z);
      // A word's four cells share a grove, so one trunk can reach them
      const trunk = trunkOf(corner + first) - corner;
      const under = map.$[d.u32((trunk.y + MARGIN) * SPAN + trunk.x + MARGIN)];
      const tree = treeOf(under);
      let word = d.u32(0);
      for (let k = 0; k < 4; k++) {
        const at = first + d.vec2i(k, 0);
        const column = map.$[d.u32((at.y + MARGIN) * SPAN + at.x + MARGIN)];
        const top = heightOf(column);
        let kind = d.u32(0);
        if (y < top) {
          kind = groundKind(kindOf(column), top - 1 - y);
        } else if (tree.tall > 0) {
          const offset = d.vec3i(at.x - trunk.x, y - heightOf(under), at.y - trunk.y);
          kind = treeAt(offset, tree);
        }
        word |= kind << d.u32(k * 8);
      }
      cells.$.voxels[id.x + ROW * (id.y + VOLUME * id.z)] = word;
      if (id.x + id.y + id.z === 0) cells.$.origin = d.vec4i(corner, 0, 0);
    }),
  });

  const applyEdits = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= where.$.edits) return;
      const change = edit.$[id.x];
      cells.$.voxels[change.word] = (cells.$.voxels[change.word] & change.keep) | change.kinds;
    }),
  });

  const applyPatches = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [64],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= where.$.patches) return;
      const change = patch.$[id.x];
      // Level 0 takes an edited column as it is; a wider cell only rises to what was built in it
      const rises = heightOf(change.column) > heightOf(map.$[change.cell]);
      if (change.cell < SPAN * SPAN || rises) map.$[change.cell] = change.column;
    }),
  });

  const mirror = readback.create(root, volume, {
    bytes: true,
    staging: 2,
    decode: (bytes) => ({
      corner: new Int32Array(bytes, 0, 2).slice(),
      voxels: new Uint8Array(bytes.slice(16)),
    }),
  });

  // Every level's columns, for the CPU to know the lay of the land out to the farthest
  const far = readback.create(root, maps, {
    bytes: true,
    decode: (bytes) => new Uint32Array(bytes.slice(0)),
  });
  let farColumns: Uint32Array | undefined;
  /** Each level's corner when its columns were read, and when they were asked for. */
  const farCorners = Array.from({ length: LEVELS }, () => [0, 0]);
  const farAsked = Array.from({ length: LEVELS }, () => [0, 0]);

  /** The centre of each level, in world columns: it moves when the eye strays from it. */
  const centres = Array.from({ length: LEVELS }, () => [Number.NaN, Number.NaN]);
  const origins = Array.from({ length: LEVELS }, () => d.vec4i());
  const editWords = new Uint32Array(EDITS * 3);
  /** Levels to fill again at the next frame though the eye kept to them, a bit each. */
  let forced = 0;
  const patchWords = new Uint32Array(EDITS * 2);

  /** Moves the levels whose centre the eye has left, and returns a bit for each that moved. */
  function follow(x: number, z: number) {
    let moved = 0;
    for (let level = 0; level < LEVELS; level++) {
      const step = STEP << level;
      const centre = centres[level]!;
      // Three quarters of a step before a level moves, so pacing a border refills nothing
      if (Math.abs(x - centre[0]!) <= step * 0.75 && Math.abs(z - centre[1]!) <= step * 0.75) continue;
      centre[0] = Math.round(x / step) * step;
      centre[1] = Math.round(z / step) * step;
      moved |= 1 << level;
    }
    for (let level = 0; level < LEVELS; level++) {
      const half = (SPAN / 2) << level;
      const origin = origins[level]!;
      origin.x = centres[level]![0]! - half;
      origin.y = centres[level]![1]! - half;
      const finer = level === 0 ? [origin.x + MARGIN, origin.y + MARGIN] : origins[level - 1]!;
      origin.z = (finer[0]! - origin.x) >> level;
      origin.w = (finer[1]! - origin.y) >> level;
    }
    return moved;
  }

  /**
   * The packed column at a point as the finest level that holds it read last, from level 2 out, or
   * undefined before the levels reach the CPU or past the farthest.
   */
  function packedAt(x: number, z: number) {
    if (!farColumns) return undefined;
    for (let level = 2; level < LEVELS; level++) {
      const cx = Math.floor((x - farCorners[level]![0]!) / 2 ** level);
      const cz = Math.floor((z - farCorners[level]![1]!) / 2 ** level);
      if (cx >= 0 && cz >= 0 && cx < SPAN && cz < SPAN) return farColumns[(level * SPAN + cz) * SPAN + cx]!;
    }
    return undefined;
  }

  return {
    maps,
    volume,
    where,
    origins,

    /**
     * Records what this frame changes: maps and voxels for the levels that followed the eye, then
     * the edits over them. Returns a bit for the volume and one for each level's ring whose faces
     * are now stale.
     */
    record(frame: Frame, blocks: Blocks, x: number, z: number) {
      const taken = mirror.take();
      if (taken) blocks.adopt(taken.voxels, taken.corner[0]!, taken.corner[1]!);
      const columns = far.take();
      if (columns) {
        farColumns = columns;
        farAsked.forEach((corner, level) => farCorners[level]!.splice(0, 2, ...corner));
      }
      const moved = follow(x, z) | forced;
      forced = 0;
      const edited = blocks.changed();
      if (moved === 0 && !edited) {
        mirror.capture(frame);
        far.capture(frame);
        return 0;
      }

      const corner = [origins[0]!.x + MARGIN, origins[0]!.y + MARGIN] as const;
      const editCount = blocks.voxelEdits(corner, VOLUME, editWords);
      const patchCount = blocks.columnEdits(origins, SPAN, patchWords);
      if (editCount) edits.write(editWords.buffer.slice(0, editCount * 12), { endOffset: editCount * 12 });
      if (patchCount) {
        patches.write(patchWords.buffer.slice(0, patchCount * 8), { endOffset: patchCount * 8 });
      }
      where.write({ levels: origins, moved, edits: editCount, patches: patchCount });

      let pass = frame.encoder.beginComputePass();
      if (moved) {
        fillMaps.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
        steepen.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
      }
      if (moved & 1) {
        fillVolume.with(pass).dispatchWorkgroups(VOLUME / 16, VOLUME / 8, CEILING / 8);
        pass.end();
        // The mirror copies the land before the edits, which the CPU lays over it itself
        mirror.request();
        mirror.capture(frame);
        pass = frame.encoder.beginComputePass();
      }
      if (editCount) applyEdits.with(pass).dispatchWorkgroups(Math.ceil(editCount / 64));
      if (patchCount) applyPatches.with(pass).dispatchWorkgroups(Math.ceil(patchCount / 64));
      pass.end();
      mirror.capture(frame);
      if (moved >> 2) {
        origins.forEach((origin, level) => farAsked[level]!.splice(0, 2, origin.x, origin.y));
        far.request();
      }
      far.capture(frame);

      // A ring is stale when its level moved or the finer one moved inside it
      const rings = ((moved | (moved << 1)) & ((1 << LEVELS) - 1)) << 1;
      return rings | (moved & 1 || edited ? 1 : 0);
    },

    /** Fills the levels `levels` has a bit for again at the next frame, the volume with level 0: for timing. */
    refill(levels: number) {
      forced |= levels;
    },

    /**
     * The surface at a point, the land's or the sea's over water, and the kind of the land's top,
     * to the finest level's cells from level 2 out; undefined until the levels are read back.
     */
    surfaceAt(x: number, z: number): Surface | undefined {
      const column = packedAt(x, z);
      return column === undefined ? undefined : { height: Math.max(column & HEIGHT_MASK, SEA), kind: (column >>> KIND_SHIFT) & 15 };
    },

    initAsync: () =>
      Promise.all([fillMaps, steepen, fillVolume, applyEdits, applyPatches].map((kernel) => kernel.initAsync())),

    destroy() {
      for (const made of [maps, volume, edits, patches, mirror, far]) made.destroy();
    },
  };
}

export type Terrain = ReturnType<typeof create>;
export interface Surface {
  height: number;
  kind: number;
}
