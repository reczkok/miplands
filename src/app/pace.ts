/**
 * A frame schedule capped at a rate: it lets through the display's refreshes on the rate's beat
 * and skips the rest, so the GPU idles between frames, and the loop's `dt` comes from the
 * refreshes it gets, as ever. 60 on a 120 Hz display runs every other refresh, 30 every fourth.
 */

import * as web from '@typegpu/kit/web';

/** A frame schedule, as `web.host` takes one. */
type Schedule = ReturnType<typeof web.paced>;

/** How early a refresh may come and still count as on the beat, in milliseconds, for a display's jitter. */
const EARLY = 2;

/**
 * A schedule for `web.host` that runs at most `rate()` frames a second, read anew each refresh,
 * and when given `queue` keeps at most `inFlight` frames unfinished on the GPU at once.
 */
export function paced(rate: () => number, queue?: Pick<GPUQueue, 'onSubmittedWorkDone'>, inFlight = 2): Schedule {
  const inner = queue ? web.paced(queue, { inFlight }) : undefined;
  const pending = new Map<number, { inner?: number; skip?: number }>();
  let next = 0;
  let last = Number.NEGATIVE_INFINITY;
  return {
    request(callback: (milliseconds: number) => void) {
      const id = ++next;
      const entry: { inner?: number; skip?: number } = {};
      pending.set(id, entry);
      const refresh = (milliseconds: number) => {
        if (!pending.has(id)) return;
        entry.inner = undefined;
        entry.skip = undefined;
        const fps = rate();
        const beat = fps > 0 ? 1000 / fps : 0;
        if (milliseconds - last < beat - EARLY) {
          entry.skip = requestAnimationFrame(refresh);
          return;
        }
        pending.delete(id);
        // On the beat, or the first refresh after a stall, which starts the beat again
        last = milliseconds - last < beat * 1.5 ? last + beat : milliseconds;
        callback(milliseconds);
      };
      if (inner) entry.inner = inner.request(refresh);
      else entry.skip = requestAnimationFrame(refresh);
      return id;
    },
    cancel(id: number) {
      const entry = pending.get(id);
      if (!entry) return;
      pending.delete(id);
      if (entry.inner !== undefined) inner?.cancel(entry.inner);
      if (entry.skip !== undefined) cancelAnimationFrame(entry.skip);
    },
  };
}
