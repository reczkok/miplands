import { readback } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { type Blocks, Mode, SINKS, STAMP_WORDS, STAMPS, WHOLE } from './blocks.ts';
import { heightOf } from './land.ts';
import { Kind, STOREYS, VOLUME, woody } from './cells.ts';
import { MARGIN, SPAN, type Editing, type Editor } from './terrain.ts';

/** Words of voxels the edits can patch at once: every edit in the volume goes after it fills. */
const EDITS = 1 << 17;
/** Cells of the levels' maps the edited columns patch: a crater's columns fill a few hundred. */
const PATCHES = 1 << 16;
/** Words of four voxels along the volume's x. */
const ROW = VOLUME / 4;

/** Bytes of a word of voxels to keep, and the kinds to put in the others. */
const Edit = d.struct({ word: d.u32, keep: d.u32, kinds: d.u32 });
const Patch = d.struct({ cell: d.u32, column: d.u32 });
/** A stamp's box from its least cell, its kind and mode in `w`, and its size with its first word of bits. */
const Stamp = d.struct({ min: d.vec4i, size: d.vec4i });

/**
 * Creates the terrain's editor for `terrain.create`: it puts the blocks' stamps, voxel edits and
 * column patches into the volume and the levels' maps after they fill, and mirrors the volume as
 * filled into the blocks, which lay their edits over it.
 */
export function create(root: TgpuRoot, blocks: Blocks, editing: Editing): Editor {
  const { where, cells, map, volume } = editing;
  const edits = root.createBuffer(d.arrayOf(Edit, EDITS)).$usage('storage');
  const patches = root.createBuffer(d.arrayOf(Patch, PATCHES)).$usage('storage');
  const stamps = root.createBuffer(d.arrayOf(Stamp, STAMPS)).$usage('storage');
  const stampBits = root.createBuffer(d.arrayOf(d.u32, STAMP_WORDS)).$usage('storage');
  const stamped = stamps.as('readonly');
  const marks = stampBits.as('readonly');
  const edit = edits.as('readonly');
  const patch = patches.as('readonly');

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
      for (let n = where.$.fresh; n < where.$.stamps; n++) {
        const stamp = stamped.$[n];
        const reach = stamp.min.xyz + stamp.size.xyz;
        if (z < stamp.min.z || z >= reach.z || x + 3 < stamp.min.x || x >= reach.x) continue;
        const kind = d.u32(stamp.min.w & 0xff);
        const mode = stamp.min.w >> 8;
        const floor = where.$.floor;
        for (let y = std.max(stamp.min.y, floor); y < std.min(reach.y, floor + STOREYS); y++) {
          const word = id.x + ROW * (id.y + VOLUME * d.u32(y - floor));
          let packed = cells.$.voxels[word];
          for (let c = d.u32(0); c < 4; c++) {
            const local = d.vec3i(x + d.i32(c), y, z) - stamp.min.xyz;
            if (local.x < 0 || local.x >= stamp.size.x) continue;
            const bit = d.u32(local.x + stamp.size.x * (local.z + stamp.size.z * local.y));
            if (((marks.$[d.u32(stamp.size.w) + (bit >>> 5)] >>> (bit & 31)) & 1) === 0) continue;
            const was = (packed >>> (c * 8)) & 0xff;
            if ((mode === Mode.coat && (was === Kind.air || woody(was))) || (mode === Mode.fill && was !== Kind.air)) continue;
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
      // Level 0 takes an edited column as it is; a wider cell takes it whole, sinks to it or
      // rises to it, as the patch says
      const cell = change.cell & (SINKS - 1);
      const mode = change.cell - cell;
      const height = heightOf(change.column);
      const sinks = mode === SINKS && height < heightOf(map.$[cell]);
      const rises = mode === 0 && height > heightOf(map.$[cell]);
      if (cell < SPAN * SPAN || mode === WHOLE || sinks || rises) map.$[cell] = change.column;
    }),
  });

  const mirror = readback.create(root, volume, {
    bytes: true,
    staging: 2,
    decode: (bytes) => ({
      corner: new Int32Array(bytes, 0, 3).slice(),
      voxels: new Uint8Array(bytes.slice(16)),
    }),
  });
  const editWords = new Uint32Array(EDITS * 3);
  const patchWords = new Uint32Array(PATCHES * 2);
  /** How many of the blocks' stamps the GPU holds, and how many of those are in its volume. */
  let sent = 0;
  let laid = 0;

  return {
    take() {
      const taken = mirror.take();
      if (taken) blocks.adopt(taken.voxels, taken.corner[0]!, taken.corner[2]!, taken.corner[1]!);
    },

    changed: () => blocks.changed(),

    upload(origins, floor, moved, shifted, counts) {
      const corner = [origins[0]!.x + MARGIN, floor, origins[0]!.y + MARGIN] as const;
      const editCount = blocks.voxelEdits(corner, editWords, shifted);
      const patchCount = blocks.columnEdits(origins, SPAN, patchWords, moved);
      if (editCount) edits.write(editWords.buffer.slice(0, editCount * 12), { endOffset: editCount * 12 });
      if (patchCount) {
        patches.write(patchWords.buffer.slice(0, patchCount * 8), { endOffset: patchCount * 8 });
      }
      const { stamps: made } = blocks;
      // A new stamp lowers or raises the land far out too, so every ring takes its patches
      counts.stamped = made.length > laid;
      if (shifted) laid = 0;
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
      counts.edits = editCount;
      counts.patches = patchCount;
      counts.fresh = laid;
      counts.stamps = made.length;
    },

    // The mirror copies the land before the edits, which the CPU lays over it itself
    copy(frame) {
      mirror.request();
      mirror.capture(frame);
    },

    apply(pass, counts) {
      if (counts.stamps > laid) applyStamps.with(pass).dispatchWorkgroups(ROW / 8, VOLUME / 8);
      laid = counts.stamps;
      if (counts.edits) applyEdits.with(pass).dispatchWorkgroups(Math.ceil(counts.edits / 64));
      if (counts.patches) applyPatches.with(pass).dispatchWorkgroups(Math.ceil(counts.patches / 64));
    },

    capture: (frame) => mirror.capture(frame),

    raisedWithin: (x0, z0, x1, z1) => blocks.raisedWithin(x0, z0, x1, z1),

    initAsync: () => Promise.all([applyStamps, applyEdits, applyPatches].map((kernel) => kernel.initAsync())),

    destroy() {
      for (const made of [edits, patches, stamps, stampBits, mirror]) made.destroy();
    },
  };
}
