/**
 * A frame schedule capped at a rate: it lets through the display's refreshes on the rate's beat
 * and skips the rest, so the GPU idles between frames, and the loop's `dt` comes from the
 * refreshes it gets, as ever. 60 on a 120 Hz display runs every other refresh, 30 every fourth.
 */

import type * as web from '@typegpu/kit/web';

/** A frame schedule, as `web.host` takes one. */
type Schedule = ReturnType<typeof web.paced>;

/** How early a refresh may come and still count as on the beat, in milliseconds, for a display's jitter. */
const EARLY = 2;

/** The rates offered, frames a second, 0 for every refresh the display makes. */
export const RATES = [30, 60, 0] as const;

/** A schedule for `web.host` that runs at most `rate()` frames a second, read anew each refresh. */
export function paced(rate: () => number): Schedule {
  let request = 0;
  let last = Number.NEGATIVE_INFINITY;
  return {
    request(callback: (milliseconds: number) => void) {
      const refresh = (milliseconds: number) => {
        const fps = rate();
        const beat = fps > 0 ? 1000 / fps : 0;
        if (milliseconds - last < beat - EARLY) {
          request = requestAnimationFrame(refresh);
          return;
        }
        // On the beat, or the first refresh after a stall, which starts the beat again
        last = milliseconds - last < beat * 1.5 ? last + beat : milliseconds;
        callback(milliseconds);
      };
      request = requestAnimationFrame(refresh);
      return request;
    },
    cancel() {
      cancelAnimationFrame(request);
    },
  };
}
