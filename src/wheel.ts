/**
 * The mouse wheel as steps, taken as its events come, so what a step changes shows on the next
 * frame with the words that name it. `create` steps the hotbar, `sizing` a brush's size and
 * strength. In the hotbar a mouse wheel's notch steps once, however fast they come;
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
 * line's or a page's scroll, a notch an event.
 */
export function notchesOf(deltaY: number, wheelDeltaY: number | undefined, deltaMode: number) {
  if (deltaMode !== 0) return Math.sign(deltaY);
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

/**
 * A brush's size, or its strength, as a wheel steps it. A notch steps once, at once. Pixel travel,
 * a trackpad's or a mouse the notch test misses, counts from a gesture's first event: the first
 * step once it has moved `HAIR`, then one every `STEP` more, at most `BURST` a gesture. A gesture
 * is events no more than `GAP` ms apart, by the events' own times, so the frame rate never splits
 * one. A turn back takes `HAIR` of travel the other way, then starts a gesture that way at once;
 * less, it is paid back by travel the gesture's way before that counts again.
 *
 * - `STEP`, 50 px: half the 100 px of page a mouse notch scrolls in Chrome. A slow pad drag of a
 *   few centimetres, 150 to 250 px, makes three to five steps, where the hotbar's 600 px made one.
 * - `HAIR`, a quarter step: more than a resting finger's jitter of a few px, so the first step
 *   comes within the first frames of a deliberate drag and tiny alternating deltas never step.
 * - `GAP`, 120 ms: past the 50 ms between events at the slowest frame rate the game keeps playing
 *   at, 20 fps, which browsers align wheel events to; under the 150 ms or more a finger takes to
 *   lift and come down again for a second swipe.
 * - `BURST`, 4: the sizes double every two steps, so one gesture changes a brush at most fourfold.
 *   A fling's momentum, which the browser does not tell apart from the finger, ends there.
 */
const STEP = 50;
const HAIR = STEP / 4;
const GAP = 120;
const BURST = 4;

export function sizing() {
  /** The way the gesture goes, 1 down and -1 up; when its last event came; its travel and steps; and travel the other way since. */
  let way = 0;
  let last = Number.NEGATIVE_INFINITY;
  let travel = 0;
  let steps = 0;
  let back = 0;
  return {
    /**
     * Takes a wheel event's delta in pixels, its notches when a mouse wheel sent it, and its time in
     * ms, and returns the steps it makes: positive down, negative up, or 0.
     */
    scroll(delta: number, notches: number, time: number) {
      const sign = Math.sign(delta);
      const going = time - last <= GAP;
      last = time;
      if (notches !== 0 || sign === 0) {
        if (notches !== 0) way = 0;
        return notches;
      }
      if (!going || way === 0) {
        way = sign;
        travel = steps = back = 0;
      }
      if (sign !== way) {
        back += Math.abs(delta);
        if (back < HAIR) return 0;
        [way, travel, steps, back] = [sign, back, 0, 0];
      } else {
        // Travel back pays off first, so a finger's jitter back and forth never adds up
        const paid = Math.min(back, Math.abs(delta));
        back -= paid;
        travel += Math.abs(delta) - paid;
      }
      const due = travel < HAIR ? 0 : Math.min(BURST, 1 + Math.floor((travel - HAIR) / STEP));
      const made = due - steps;
      steps = due;
      return made * way;
    },
  };
}

/** The item `step` places from `item` along `list`, round from its end to its start. */
export function along<T>(list: readonly T[], item: T, step: number) {
  const n = list.length;
  return list[(((list.indexOf(item) + step) % n) + n) % n]!;
}
