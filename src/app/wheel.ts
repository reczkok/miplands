const RUN = 600;
// Some browsers report trackpad wheelDeltaY as exactly -3 times deltaY
const NOTCH = 120;

export function notchesOf(deltaY: number, wheelDeltaY: number | undefined, deltaMode: number) {
  if (deltaMode !== 0) return Math.sign(deltaY);
  if (!wheelDeltaY || wheelDeltaY % NOTCH !== 0 || wheelDeltaY === -3 * deltaY) return 0;
  return -wheelDeltaY / NOTCH;
}

export function create() {
  let frame = 0;
  let input = Number.NEGATIVE_INFINITY;
  let wheeling = 0;
  let wheeled = 0;
  return {
    tick() {
      frame++;
    },
    scroll(deltaY: number, notches = 0) {
      if (notches !== 0) return notches;
      const way = Math.sign(deltaY);
      if (way === 0) return 0;
      const going = way === wheeling && frame - input <= 1;
      input = frame;

      // Respond immediately to a new gesture or a direction change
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

// Use event timestamps to split gestures independently of frame rate. A small movement
// threshold filters jitter, and a per-gesture cap limits steps during a fling
const STEP = 50;
const HAIR = STEP / 4;
const GAP = 120;
const BURST = 4;

export function sizing() {
  let way = 0;
  let last = Number.NEGATIVE_INFINITY;
  let travel = 0;
  let steps = 0;
  let back = 0;
  return {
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
        // Cancel opposite travel first so alternating jitter cannot accumulate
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

export function along<T>(list: readonly T[], item: T, step: number) {
  const n = list.length;
  return list[(((list.indexOf(item) + step) % n) + n) % n]!;
}
