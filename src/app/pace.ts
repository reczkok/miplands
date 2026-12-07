import * as web from '@typegpu/kit/web';

type Schedule = ReturnType<typeof web.paced>;

// Allow for refresh timestamp jitter, in milliseconds
const EARLY = 2;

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
        // Restart the cadence after a stall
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
