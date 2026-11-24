/**
 * The mouse wheel as steps: input after a frame without it steps at once, as a mouse wheel's notches
 * come; input that goes on frame after frame, a trackpad's scroll or fling, steps once more every
 * `RUN` of deltaY, so a fling moves a few steps and not the whole way round.
 */
const RUN = 600;

export function create() {
  /** The deltaY since the last frame; the way it turned last frame, 1 down and -1 up, or 0; and its deltaY since the last step. */
  let scrolled = 0;
  let wheeling = 0;
  let wheeled = 0;
  return {
    /** Adds a wheel event's deltaY. */
    scroll(deltaY: number) {
      scrolled += deltaY;
    },
    /** The step since the last frame, called once a frame: 1 down, -1 up, or 0. */
    step() {
      const way = Math.sign(scrolled);
      if (way !== 0 && way === wheeling) {
        wheeled += Math.abs(scrolled);
        scrolled = 0;
        if (wheeled < RUN) return 0;
        wheeled %= RUN;
        return way;
      }
      // A new turn of the wheel, or a turn back, steps at once
      wheeling = way;
      wheeled = 0;
      scrolled = 0;
      return way;
    },
  };
}

/** The item `step` places from `item` along `list`, round from its end to its start. */
export function along<T>(list: readonly T[], item: T, step: number) {
  const n = list.length;
  return list[(((list.indexOf(item) + step) % n) + n) % n]!;
}
