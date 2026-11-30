/**
 * The mouse wheel as steps, taken as its events come, so what a step changes shows on the next
 * frame with the words that name it: a mouse wheel's notch steps once, however fast they come;
 * other input after a frame without it steps at once; input that goes on frame after frame, a
 * trackpad's scroll or fling, steps once more every `RUN` of deltaY, so a fling moves a few steps
 * and not the whole way round.
 */
const RUN = 600;
/** A mouse wheel's notch in `wheelDeltaY`, which Chrome and Safari give; for a trackpad they give it as -3 × deltaY. */
const NOTCH = 120;

/**
 * The notches a wheel event holds, the way deltaY goes, when a mouse wheel sent it, or 0 when it
 * looks like a trackpad: multiples of `NOTCH` in `wheelDeltaY` that are not -3 × deltaY, or a
 * line's scroll, a notch an event.
 */
export function notchesOf(deltaY: number, wheelDeltaY: number | undefined, deltaMode: number) {
  if (deltaMode === 1) return Math.sign(deltaY);
  if (!wheelDeltaY || wheelDeltaY % NOTCH !== 0 || wheelDeltaY === -3 * deltaY) return 0;
  return -wheelDeltaY / NOTCH;
}

export function create() {
  /** Frames counted; the last one input came in; the way it turned, 1 down and -1 up; and its deltaY since the last step. */
  let frame = 0;
  let input = Number.NEGATIVE_INFINITY;
  let wheeling = 0;
  let wheeled = 0;
  return {
    /** Counts a frame, called once a frame. */
    tick() {
      frame++;
    },
    /**
     * Takes a wheel event's deltaY, and its notches when a mouse wheel sent it, and returns the
     * steps it makes: positive down, negative up, or 0.
     */
    scroll(deltaY: number, notches = 0) {
      if (notches !== 0) return notches;
      const way = Math.sign(deltaY);
      if (way === 0) return 0;
      const going = way === wheeling && frame - input <= 1;
      input = frame;
      // A new turn of the wheel, or a turn back, steps at once
      if (!going) {
        wheeling = way;
        wheeled = 0;
        return way;
      }
      wheeled += Math.abs(deltaY);
      if (wheeled < RUN) return 0;
      wheeled %= RUN;
      return way;
    },
  };
}

/** The item `step` places from `item` along `list`, round from its end to its start. */
export function along<T>(list: readonly T[], item: T, step: number) {
  const n = list.length;
  return list[(((list.indexOf(item) + step) % n) + n) % n]!;
}
