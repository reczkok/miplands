import { type Frame, readback } from '@typegpu/kit';
import { type TgpuRoot } from 'typegpu';
import { type Blocks } from '../../world/blocks.ts';
import { STOREYS, VOLUME } from '../../world/cells.ts';
import { type Context } from './schema.ts';

type Copy = { corner: Int32Array; voxels: Uint8Array };

/**
 * The CPU's mirror of the volume as filled, before the bricks: the blocks adopt each copy and lay
 * the bricks' rules over it themselves, and the water's admissions read a copy of the land as
 * generated, taken on the frames the volume filled.
 */
export function create(root: TgpuRoot, blocks: Blocks, { volume, water }: Context) {
  // The adopted copy and the newest completed one may differ, and a late copy may replace neither
  const copies: Copy[] = Array.from({ length: 3 }, () => ({ corner: new Int32Array(3), voxels: new Uint8Array(VOLUME * VOLUME * STOREYS) }));
  let adopted: Copy | undefined;
  const generated = new Uint8Array(VOLUME * VOLUME * STOREYS);
  /** The frames whose copies hold the land as generated. */
  const generatedFrames = new Set<number>();
  const reader = readback.create(root, volume, {
    bytes: true,
    staging: 2,
    decode(bytes): Copy {
      const latest = reader.latest;
      const slot = copies.find((copy) => copy !== adopted && copy !== latest)!;
      slot.corner.set(new Int32Array(bytes, 0, 3));
      slot.voxels.set(new Uint8Array(bytes, 16));
      return slot;
    },
  });

  return {
    /** Adopts the newest copy, if one arrived. */
    take() {
      const taken = reader.take();
      if (!taken) return;
      const [x, z, y] = [taken.corner[0]!, taken.corner[1]!, taken.corner[2]!];
      if (generatedFrames.has(reader.latestFrame)) {
        generated.set(taken.voxels);
        water.admissions.setVoxels({ x, y, z, voxels: generated });
      }
      for (const index of generatedFrames) if (index <= reader.latestFrame) generatedFrames.delete(index);
      blocks.adopt(taken.voxels, x, y, z);
      adopted = taken;
    },

    /** Copies the volume as this frame filled it, before the bricks and edits. */
    copy(frame: Frame) {
      generatedFrames.add(frame.index);
      reader.request();
      reader.capture(frame);
    },

    capture(frame: Frame) {
      reader.capture(frame);
    },

    destroy() {
      reader.destroy();
    },
  };
}
