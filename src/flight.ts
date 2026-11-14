/** The ways the viewer flies, each held by a button, and the button that flies them faster. */
export type Way = 'forward' | 'back' | 'left' | 'right' | 'up' | 'down';
export type Held = Way | 'fast';

/** How far over the land or the sea under it the eye stays, in cells. */
const CLEAR = 2;
/**
 * The width of the read-back map's columns the eye reads the land from, a level 2 column: it
 * interpolates between their middles, so the land under it rises without steps.
 */
const COLUMN = 4;
/** The highest the eye flies, a thousand cells over the highest ranges. */
const CEILING = 2400;
/**
 * The speed the viewer starts at, in cells a second; each notch of the wheel multiplies it by
 * `STEP` or divides it, from `STEPS[0]` to `STEPS[1]` notches away; `fast` multiplies it by `FAST`.
 */
const SPEED = 40;
const STEP = 1.25;
const STEPS = [-13, 19] as const;
const FAST = 5;
/** The seconds the eye takes to reach the speed it is held to, or to stop. */
const RAMP = 0.1;
/**
 * The wheel, as the goal's distance takes it, e^(deltaY × `ZOOM`). Input after a frame without it
 * steps the speed at once, as a mouse wheel's notches come; input that goes on frame after frame,
 * a trackpad's scroll or fling or a pinch, steps once more every `RUN` of deltaY.
 */
const ZOOM = 0.001;
const RUN = 300;
/** How far a drag may tip the view up and down. */
const PITCHES = [-1.45, 1.45] as const;

/**
 * Creates the eye's flight. The viewer turns `goal` as hosts turn an orbit's, and the view follows
 * it exactly; the wheel or a pinch on the goal's distance steps the speed. The held ways fly at
 * that speed, reached and lost within `RAMP`, and the eye stays where it was left. The eye never
 * sinks under `CLEAR` over the land or
 * the sea right under it. `surfaceAt` gives the height of the land or the sea under a point, from
 * columns `COLUMN` wide, or undefined where unknown.
 */
export function create(
  start: {
    readonly x: number;
    readonly z: number;
    readonly lift: number;
    readonly yaw: number;
    readonly pitch: number;
  },
  surfaceAt: (x: number, z: number) => number | undefined,
) {
  const goal = { yaw: start.yaw, pitch: start.pitch, distance: 1 };
  const position = [start.x, Number.NaN, start.z];
  const velocity = [0, 0, 0];
  const held = new Set<Held>();
  /** Notches the speed is stepped from `SPEED`. */
  let notches = 0;
  /**
   * The way the wheel turned last frame, 1 slower and -1 faster, or 0 if it did not, and its
   * deltaY since the last step.
   */
  let turning = 0;
  let turned = 0;
  /** How fast the velocity changes, in cells a second each second, since the wanted one changed. */
  let pace = 0;
  const wanted = [0, 0, 0];
  /** The wanted velocity less the velocity. */
  const off = [0, 0, 0];

  /** The land or the sea under a point, between the middles of the four columns around it. */
  function groundAt(x: number, z: number) {
    const u = (x - COLUMN / 2) / COLUMN;
    const v = (z - COLUMN / 2) / COLUMN;
    const x0 = Math.floor(u);
    const z0 = Math.floor(v);
    const fx = u - x0;
    const fz = v - z0;
    const a = surfaceAt((x0 + 0.5) * COLUMN, (z0 + 0.5) * COLUMN);
    const b = surfaceAt((x0 + 1.5) * COLUMN, (z0 + 0.5) * COLUMN);
    const c = surfaceAt((x0 + 0.5) * COLUMN, (z0 + 1.5) * COLUMN);
    const e = surfaceAt((x0 + 1.5) * COLUMN, (z0 + 1.5) * COLUMN);
    if (a === undefined || b === undefined || c === undefined || e === undefined) {
      return surfaceAt(x, z);
    }
    return (a + (b - a) * fx) * (1 - fz) + (c + (e - c) * fx) * fz;
  }

  /** Steps the speed from the wheel's or a pinch's change of the goal's distance this frame. */
  function wheel() {
    const delta = Math.log(goal.distance) / ZOOM;
    goal.distance = 1;
    const way = Math.sign(delta);
    if (way !== 0 && way === turning) {
      turned += Math.abs(delta);
      if (turned < RUN) return;
      turned %= RUN;
    } else {
      // A new turn of the wheel, or a turn back, steps at once
      turning = way;
      turned = 0;
      if (way === 0) return;
    }
    notches = Math.min(Math.max(notches - way, STEPS[0]), STEPS[1]);
  }

  /** The speed the held ways fly at. */
  const speed = () => SPEED * STEP ** notches * (held.has('fast') ? FAST : 1);

  return {
    goal,
    position,

    /** The way the eye looks: its heading and its pitch, down positive. */
    get yaw() {
      return goal.yaw;
    },
    get pitch() {
      return goal.pitch;
    },
    /** The speed the held ways fly at, in cells a second. */
    get speed() {
      return speed();
    },

    /** Holds or lets go of a way to fly, or of flying faster. */
    hold(way: Held, down: boolean) {
      if (down) held.add(way);
      else held.delete(way);
    },

    /** Lets go of every way held. */
    release() {
      held.clear();
    },

    /** Places the eye `lift` over the land at its start once the land there is known; returns whether it is placed. */
    land() {
      if (!Number.isNaN(position[1])) return true;
      const ground = surfaceAt(start.x, start.z);
      if (ground === undefined) return false;
      position[1] = ground + start.lift;
      return true;
    },

    /** Flies on for `dt` seconds. */
    update(dt: number) {
      if (Number.isNaN(position[1])) return;
      goal.pitch = Math.min(Math.max(goal.pitch, PITCHES[0]), PITCHES[1]);
      wheel();

      const sin = Math.sin(goal.yaw);
      const cos = Math.cos(goal.yaw);
      const was0 = wanted[0]!;
      const was1 = wanted[1]!;
      const was2 = wanted[2]!;
      const along = Number(held.has('forward')) - Number(held.has('back'));
      const across = Number(held.has('right')) - Number(held.has('left'));
      const up = Number(held.has('up')) - Number(held.has('down'));
      const level = Math.cos(goal.pitch);
      // Forward along the view, strafing level and rising straight up
      wanted[0] = -sin * level * along + cos * across;
      wanted[1] = -Math.sin(goal.pitch) * along + up;
      wanted[2] = -cos * level * along - sin * across;
      const scale = speed() / Math.max(1, Math.hypot(wanted[0]!, wanted[1]!, wanted[2]!));
      for (let axis = 0; axis < 3; axis++) wanted[axis]! *= scale;

      // The velocity runs straight to the wanted one, at a pace that gets there within `RAMP`
      // of the change from wherever it was
      const changed = Math.hypot(wanted[0]! - was0, wanted[1]! - was1, wanted[2]! - was2);
      if (changed > 1e-6 * speed()) {
        pace =
          Math.max(
            Math.hypot(wanted[0]!, wanted[1]!, wanted[2]!),
            Math.hypot(velocity[0]!, velocity[1]!, velocity[2]!),
          ) / RAMP;
      }
      for (let axis = 0; axis < 3; axis++) off[axis] = wanted[axis]! - velocity[axis]!;
      const away = Math.hypot(off[0]!, off[1]!, off[2]!);
      const reach = Math.min(1, (pace * dt) / Math.max(away, 1e-9));
      for (let axis = 0; axis < 3; axis++) {
        velocity[axis]! += off[axis]! * reach;
        position[axis]! += velocity[axis]! * dt;
      }

      // Never under the land or the sea right under the eye, and never over the ceiling
      const ground = groundAt(position[0]!, position[2]!);
      const floor = ground === undefined ? -Infinity : ground + CLEAR;
      position[1] = Math.min(Math.max(position[1]!, floor), CEILING);
    },
  };
}

export type Flight = ReturnType<typeof create>;
