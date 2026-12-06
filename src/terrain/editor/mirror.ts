import { type Frame, readback } from '@typegpu/kit';
import { type TgpuRoot } from 'typegpu';
import { type Blocks } from '../../world/blocks.ts';
import { STOREYS, VOLUME } from '../../world/cells.ts';
import { type Context } from './schema.ts';

type Copy = { corner: Int32Array; voxels: Uint8Array };

/** How many times an initial volume mirror retries after a rejected or timed-out map before failing. */
export const MAX_INITIAL_RETRIES = 3;
/** How many frames an initial volume mirror waits for a single `mapAsync` attempt before retrying. */
export const MAX_INITIAL_WAIT_FRAMES = 15;

export interface MirrorOptions {
  /** Called once when the initial volume mirror exhausts its retries without adopting a copy. */
  readonly onInitialError?: (error: unknown) => void;
}

/**
 * The CPU's mirror of the volume as filled, before the bricks: the blocks adopt each copy and lay
 * the bricks' rules over it themselves, and the water's admissions read a copy of the land as
 * generated, taken on the frames the volume filled.
 */
export function create(root: TgpuRoot, blocks: Blocks, { volume, water }: Context, options?: MirrorOptions) {
  // The adopted copy and the newest completed one may differ, and a late copy may replace neither
  const copies: Copy[] = Array.from({ length: 3 }, () => ({ corner: new Int32Array(3), voxels: new Uint8Array(VOLUME * VOLUME * STOREYS) }));
  let adopted: Copy | undefined;
  let destroyed = false;
  let retries = 0;
  let token = 0;
  let retry = false;
  let pending: { token: number; frame: number; waited: number } | undefined;
  let initialError: unknown;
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

  function failInitial(error: unknown) {
    pending = undefined;
    if (destroyed || adopted !== undefined) return;
    if (++retries > MAX_INITIAL_RETRIES) {
      initialError = error;
      retry = false;
      options?.onInitialError?.(error);
    } else {
      retry = true;
    }
  }

  function requestInitial(frame: Frame) {
    generatedFrames.add(frame.index);
    const mine = ++token;
    pending = { token: mine, frame: frame.index, waited: 0 };
    retry = false;
    void reader.next().then(
      () => {
        if (pending?.token === mine) pending = undefined;
      },
      (error: unknown) => {
        if (pending?.token === mine) failInitial(error);
      },
    );
    reader.capture(frame);
  }

  return {
    /** The error that ended the initial mirror after retries, if any. */
    get error() {
      return initialError;
    },

    /** Whether an initial mirror retry needs a fresh pre-edit copy of the generated volume. */
    get needsCopy() {
      return !destroyed && adopted === undefined && initialError === undefined && retry && !pending;
    },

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
      retry = false;
      pending = undefined;
    },

    /** Copies the volume as this frame filled it, before the bricks and edits. */
    copy(frame: Frame) {
      if (destroyed) return;
      if (adopted !== undefined) {
        generatedFrames.add(frame.index);
        reader.request();
        reader.capture(frame);
        return;
      }
      if (initialError === undefined && !pending) requestInitial(frame);
    },

    capture(frame: Frame) {
      if (destroyed) return;
      if (adopted === undefined && initialError === undefined) {
        if (pending) {
          if (frame.index !== pending.frame && ++pending.waited >= MAX_INITIAL_WAIT_FRAMES) {
            token++;
            reader.reset();
            failInitial(new Error('Initial terrain readback timed out'));
            return;
          }
        } else if (retry) {
          requestInitial(frame);
          return;
        }
      }
      reader.capture(frame);
    },

    destroy() {
      destroyed = true;
      token++;
      pending = undefined;
      retry = false;
      reader.destroy();
    },
  };
}
