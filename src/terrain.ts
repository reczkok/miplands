import { cameras, readback, type Frame } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { type Blocks, Mode, STAMP_WORDS, STAMPS, WHOLE } from './blocks.ts';
import { CEILING, DRY_SHIFT, HEIGHT_MASK, Kind, KIND_SHIFT, SEA, VOLUME } from './cells.ts';
import { columnAt, dryOf, groundColorOf, heightOf, kindOf, leafy, lookOf, packLook, treeAt, treeOf, trunkOf } from './land.ts';

/** Clipmap levels: level `k` holds a column every `2 ** k` cells. */
export const LEVELS = 7;
/** Cells along a level's side. */
export const SPAN = 256;
/** Cells of level 0 on each side of the volume. */
export const MARGIN = (SPAN - VOLUME) / 2;
/** A level follows the eye in steps of this many of its cells, so every border stays on a grove. */
export const STEP = 16;
/**
 * A level serves points up to twice this many of its columns from the eye. Its centre strays at
 * most 12 columns from the eye and its side reaches 128, so what it serves lies well inside it
 * wherever it stands, and a point is read from the same level before and after a level moves.
 */
export const SERVES = 40;
const EDITS = 1 << 15;
/** Cells of the levels' maps the edited columns patch: a crater's columns fill a few hundred. */
const PATCHES = 1 << 16;
/** A drop to a neighbour steeper than this, in cells per column of the level, bares a column to rock. */
const STEEP = 2.2;
/** Words of four voxels along the volume's x. */
const ROW = VOLUME / 4;
/** The shelter field's texels: one to every second column, and to every fourth cell up. */
const SHELTER = VOLUME / 2;
const RISE = 4;
const LAYERS = CEILING / RISE;
/** How far out, in columns, the shelter field looks for what hides the sky, in eight directions. */
const LOOKS = tgpu.const(d.arrayOf(d.f32, 4), [2, 4, 7, 12]);
/**
 * Points this near the eye, by the larger of their two ways, read the field, easing to the land's
 * look over the last 8 cells: the volume's centre strays 12 cells from the eye, so the field's
 * texels there look 12 columns out without reaching its side, and read the same however it moves.
 */
const SHELTERED = VOLUME / 2 - 12 - 12;
/** How much of the sky leaves overhead hide, and rock overhead. */
const LEAVES = 0.5;
const ROOFED = 0.15;

const Where = d.struct({
  /** For each level, the world column of its cell (0, 0), then its cell where the finer one begins. */
  levels: d.arrayOf(d.vec4i, LEVELS),
  /** A bit per level whose map fills this frame. */
  moved: d.u32,
  edits: d.u32,
  patches: d.u32,
  stamps: d.u32,
});
const Volume = d.struct({ origin: d.vec4i, voxels: d.arrayOf(d.u32, (VOLUME * VOLUME * CEILING) / 4) });
/** Bytes of a word of voxels to keep, and the kinds to put in the others. */
const Edit = d.struct({ word: d.u32, keep: d.u32, kinds: d.u32 });
const Patch = d.struct({ cell: d.u32, column: d.u32 });
/** A stamp's box from its least cell, its kind and mode in `w`, and its size with its first word of bits. */
const Stamp = d.struct({ min: d.vec4i, size: d.vec4i });

/** Whether a kind is a tree's: its trunk, bark or leaves. */
const treeKind = (kind: number) => {
  'use gpu';
  return kind === Kind.wood || kind === Kind.leaf || (kind >= Kind.fir && kind <= Kind.bark);
};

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
  /** Each map cell's look, as `land.packLook` packs it. */
  const looks = root.createBuffer(d.arrayOf(d.vec2u, LEVELS * SPAN * SPAN)).$usage('storage');
  const volume = root.createBuffer(Volume).$usage('storage');
  const edits = root.createBuffer(d.arrayOf(Edit, EDITS)).$usage('storage');
  const patches = root.createBuffer(d.arrayOf(Patch, PATCHES)).$usage('storage');
  const stamps = root.createBuffer(d.arrayOf(Stamp, STAMPS)).$usage('storage');
  const stampBits = root.createBuffer(d.arrayOf(d.u32, STAMP_WORDS)).$usage('storage');
  const stamped = stamps.as('readonly');
  const marks = stampBits.as('readonly');
  const where = root.createUniform(Where);
  const map = maps.as('mutable');
  const look = looks.as('mutable');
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
      const filled = columnAt(cell, spacing);
      map.$[(id.z * SPAN + id.y) * SPAN + id.x] = filled.column;
      look.$[(id.z * SPAN + id.y) * SPAN + id.x] = d.vec2u(filled.look, 0);
    }),
  });

  /**
   * Bares grass and snow to rock on a column that drops steeply to a neighbour, so cliffs show
   * stone, and finishes each cell's look from its neighbours.
   */
  const shape = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= SPAN || id.y >= SPAN || id.z >= LEVELS) return;
      if (((where.$.moved >>> id.z) & 1) === 0) return;
      const at = (id.z * SPAN + id.y) * SPAN + id.x;
      const spacing = d.i32(1) << id.z;
      // Only kinds change here, so a neighbour's height reads the same while it is written
      const column = map.$[at];
      let kind = kindOf(column);
      const top = heightOf(column);
      // The neighbours' heights by x then z, and the steepest drop to one that is not a crown
      const around = d.vec4i();
      let drop = d.i32(0);
      for (let n = 0; n < 4; n++) {
        const side = d.vec2i(std.select(d.i32(0), 2 * (n & 1) - 1, n < 2), std.select(2 * (n & 1) - 1, d.i32(0), n < 2));
        const cell = std.clamp(d.vec2i(id.xy) + side, d.vec2i(), d.vec2i(SPAN - 1));
        const beside = map.$[d.u32((d.i32(id.z) * SPAN + cell.y) * SPAN + cell.x)];
        around[n] = heightOf(beside);
        if (!leafy(kindOf(beside))) drop = std.max(drop, std.abs(heightOf(beside) - top));
      }
      let first = look.$[at].x;
      if ((kind === Kind.grass || kind === Kind.snow) && d.f32(drop) > STEEP * d.f32(spacing)) {
        kind = Kind.stone;
        map.$[at] = (column & (HEIGHT_MASK | (0x1f << DRY_SHIFT))) | (d.u32(Kind.stone) << KIND_SHIFT);
        const xz = d.vec2f(where.$.levels[id.z].xy + d.vec2i(id.xy) * spacing) + d.f32(spacing) * 0.5;
        const bare = groundColorOf(Kind.stone, dryOf(column), d.f32(0), xz, d.f32(spacing));
        first = std.pack4x8unorm(d.vec4f(std.sqrt(std.saturate(bare)), std.unpack4x8unorm(first).w));
      }
      look.$[at] = packLook(lookOf(first, kind, top, around, d.f32(spacing)));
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

  /**
   * Puts the stamps into the volume in their order: a thread to each column of words, so stamps
   * that overlap take their cells one after another.
   */
  const applyStamps = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= ROW || id.y >= VOLUME) return;
      const corner = where.$.levels[0].xy + MARGIN;
      const x = corner.x + d.i32(id.x * 4);
      const z = corner.y + d.i32(id.y);
      for (let n = d.u32(0); n < where.$.stamps; n++) {
        const stamp = stamped.$[n];
        const reach = stamp.min.xyz + stamp.size.xyz;
        if (z < stamp.min.z || z >= reach.z || x + 3 < stamp.min.x || x >= reach.x) continue;
        const kind = d.u32(stamp.min.w & 0xff);
        const mode = stamp.min.w >> 8;
        for (let y = std.max(stamp.min.y, 0); y < std.min(reach.y, CEILING); y++) {
          const word = id.x + ROW * (id.y + VOLUME * d.u32(y));
          let packed = cells.$.voxels[word];
          for (let c = d.u32(0); c < 4; c++) {
            const local = d.vec3i(x + d.i32(c), y, z) - stamp.min.xyz;
            if (local.x < 0 || local.x >= stamp.size.x) continue;
            const bit = d.u32(local.x + stamp.size.x * (local.z + stamp.size.z * local.y));
            if (((marks.$[d.u32(stamp.size.w) + (bit >>> 5)] >>> (bit & 31)) & 1) === 0) continue;
            const was = (packed >>> (c * 8)) & 0xff;
            if ((mode === Mode.coat && was === Kind.air) || (mode === Mode.fill && was !== Kind.air)) continue;
            packed = (packed & ~(d.u32(0xff) << (c * 8))) | (kind << (c * 8));
          }
          cells.$.voxels[word] = packed;
        }
      }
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
      // Level 0 takes an edited column as it is; a wider cell only rises to what was built in it,
      // unless every column under it was edited, as a crater's are
      const cell = change.cell & (WHOLE - 1);
      const rises = heightOf(change.column) > heightOf(map.$[cell]);
      if (cell < SPAN * SPAN || change.cell !== cell || rises) map.$[cell] = change.column;
    }),
  });

  const voxels = volume.as('readonly');
  /** The kind of a cell of the volume. */
  const voxelAt = (p: d.v3i) => {
    'use gpu';
    const cell = d.u32(p.x + VOLUME * (p.z + VOLUME * p.y));
    return (voxels.$.voxels[cell >>> 2] >>> ((cell & 3) * 8)) & 0xff;
  };

  /** Each volume column's roof, the top of its highest solid cell, and over it its crown of leaves. */
  const roofs = root.createBuffer(d.arrayOf(d.vec2i, VOLUME * VOLUME)).$usage('storage');
  const roof = roofs.as('mutable');
  /** Each volume column's ground: the top of its highest solid cell that is not a tree's. */
  const grounds = root.createBuffer(d.arrayOf(d.i32, VOLUME * VOLUME)).$usage('storage');
  const grounded = grounds.as('mutable');
  /** How much of the sky the volume's air sees, from 0 deep under rock to 1 in the open. */
  const shelters = root
    .createTexture({ size: [SHELTER, SHELTER, LAYERS], dimension: '3d', format: 'rgba8unorm' })
    .$usage('storage', 'sampled');
  const sheltering = shelters.createView(d.textureStorage3d('rgba8unorm', 'write-only'));
  const sheltered = shelters.createView(d.texture3d(d.f32));
  const blend = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const raise = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= VOLUME || id.y >= VOLUME) return;
      let top = d.i32(0);
      let crown = d.i32(0);
      let ground = d.i32(0);
      for (let y = d.i32(CEILING - 1); y >= 0; y--) {
        const kind = voxelAt(d.vec3i(d.i32(id.x), y, d.i32(id.y)));
        if (kind === Kind.air) continue;
        if (top === 0 && !leafy(kind)) top = y + 1;
        if (top === 0 && crown === 0) crown = y + 1;
        if (!treeKind(kind)) {
          ground = y + 1;
          break;
        }
      }
      roof.$[id.y * VOLUME + id.x] = d.vec2i(top, crown);
      grounded.$[id.y * VOLUME + id.x] = ground;
    }),
  });

  /**
   * Fills the shelter field from the roofs: a texel sees the sky over the horizon each of eight
   * ways, as rock and leaves raise it, less what stands over it. A texel inside rock stands for
   * the air over it, so a surface between two texels reads its own air from both.
   */
  const shelter = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [4, 4, 4],
      in: { id: d.builtin.globalInvocationId },
    })(({ id }) => {
      'use gpu';
      if (id.x >= SHELTER || id.y >= SHELTER || id.z >= LAYERS) return;
      const column = d.vec2i(id.xy * 2);
      let y = d.i32(id.z * RISE);
      for (; y < CEILING - 1; y++) {
        const kind = voxelAt(d.vec3i(column.x, y, column.y));
        if (kind === Kind.air || leafy(kind)) break;
      }
      const eye = d.f32(y) + 0.5;
      let open = d.f32(0);
      for (let way = 0; way < 8; way++) {
        const angle = (d.f32(way) * Math.PI) / 4;
        const toward = d.vec2f(std.cos(angle), std.sin(angle));
        let rock = d.f32(0);
        let leaves = d.f32(0);
        for (let step = 0; step < 4; step++) {
          const far = LOOKS.$[step];
          const at = std.clamp(column + d.vec2i(std.round(toward * far)), d.vec2i(), d.vec2i(VOLUME - 1));
          const over = std.max(d.vec2f(roof.$[at.y * VOLUME + at.x]) - eye, d.vec2f());
          // The cosine-weighted sky a horizon this high hides: the square of its sine
          const hidden = (over * over) / (over * over + far * far);
          rock = std.max(rock, hidden.x);
          leaves = std.max(leaves, hidden.y);
        }
        open += (1 - rock) * (1 - LEAVES * leaves);
      }
      open /= 8;
      const over = roof.$[column.y * VOLUME + column.x];
      if (d.f32(over.x) > eye) open *= ROOFED;
      else if (d.f32(over.y) > eye) open *= 1 - LEAVES;
      std.textureStore(sheltering.$, id, d.vec4f(open, 0, 0, 1));
    }),
  });

  /** How much of the sky a point near the eye sees, from 0 to 1, easing to `outside` further out. */
  const shelterAt = (point: d.v3f, outside: number) => {
    'use gpu';
    const off = std.abs(point.xz - cameras.current.$.position.xz);
    const inside = std.saturate((SHELTERED - std.max(off.x, off.y)) / 8);
    if (inside <= 0) return outside;
    const local = point.xz - d.vec2f(where.$.levels[0].xy + MARGIN);
    // A texel stands for the cell at its corner, the first of its two columns and four cells up
    const texel = (d.vec3f(local.x, local.y, point.y) - 0.5) / d.vec3f(2, 2, RISE);
    const uvw = (texel + 0.5) / d.vec3f(SHELTER, SHELTER, LAYERS);
    return std.mix(outside, std.textureSampleLevel(sheltered.$, blend.$, uvw, 0).x, inside);
  };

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
  const patchWords = new Uint32Array(PATCHES * 2);
  /** How many of the blocks' stamps the GPU holds. */
  let sent = 0;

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
    looks,
    volume,
    where,
    origins,
    voxelAt,
    shelterAt,
    /** Each volume column's ground under any tree, by its place in the volume. */
    grounds,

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
      const { stamps: made } = blocks;
      if (made.length > sent) {
        const fresh = made.slice(sent);
        const headers = new Int32Array(fresh.length * 8);
        fresh.forEach(({ min, size, kind, mode, first }, n) => headers.set([...min, kind | (mode << 8), ...size, first], n * 8));
        stamps.write(headers.buffer, { startOffset: sent * 32, endOffset: made.length * 32 });
        const words = new Uint32Array(made.at(-1)!.first + made.at(-1)!.bits.length - fresh[0]!.first);
        for (const stamp of fresh) words.set(stamp.bits, stamp.first - fresh[0]!.first);
        stampBits.write(words.buffer, { startOffset: fresh[0]!.first * 4, endOffset: fresh[0]!.first * 4 + words.byteLength });
        sent = made.length;
      }
      where.write({ levels: origins, moved, edits: editCount, patches: patchCount, stamps: made.length });

      let pass = frame.encoder.beginComputePass();
      if (moved) {
        fillMaps.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
        shape.with(pass).dispatchWorkgroups(SPAN / 8, SPAN / 8, LEVELS);
      }
      if (moved & 1) {
        fillVolume.with(pass).dispatchWorkgroups(VOLUME / 16, VOLUME / 8, CEILING / 8);
        pass.end();
        // The mirror copies the land before the edits, which the CPU lays over it itself
        mirror.request();
        mirror.capture(frame);
        pass = frame.encoder.beginComputePass();
      }
      if (made.length) applyStamps.with(pass).dispatchWorkgroups(ROW / 8, VOLUME / 8);
      if (editCount) applyEdits.with(pass).dispatchWorkgroups(Math.ceil(editCount / 64));
      if (patchCount) applyPatches.with(pass).dispatchWorkgroups(Math.ceil(patchCount / 64));
      if (moved & 1 || editCount || made.length) {
        raise.with(pass).dispatchWorkgroups(VOLUME / 8, VOLUME / 8);
        shelter.with(pass).dispatchWorkgroups(SHELTER / 4, SHELTER / 4, LAYERS / 4);
      }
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
      Promise.all([fillMaps, shape, fillVolume, applyStamps, applyEdits, applyPatches, raise, shelter].map((kernel) => kernel.initAsync())),

    destroy() {
      for (const made of [maps, looks, volume, edits, patches, stamps, stampBits, roofs, grounds, shelters, mirror, far]) made.destroy();
    },
  };
}

export type Terrain = ReturnType<typeof create>;
export interface Surface {
  height: number;
  kind: number;
}
