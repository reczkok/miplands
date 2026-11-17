/**
 * What a body needs to know of the world: which cells are filled, which points are in water, and
 * how hard warm air rises at a point, which lifts open wings.
 */
export interface World {
  solid(x: number, y: number, z: number): boolean;
  wet(x: number, y: number, z: number): boolean;
  /** How fast the air rises at a point, in cells a second. */
  updraft?(x: number, y: number, z: number): number;
}

/** How far the player reaches to dig and place, in cells. */
export const REACH = 5;
const RADIUS = 0.28;
const HEIGHT = 1.75;
export const EYE = 1.6;
/** On open wings or in flight the body lies flat: this tall, the eye at its middle. */
const LOW = 0.6;
const LOW_EYE = LOW / 2;
const WALK = 4.5;
const SWIM = 2;
const FLY = 45;
/** Flight climbs and dives up to `CLIMB` times faster the longer it is held, fully after `RAMP` seconds. */
const CLIMB = 4;
/** The highest the eye may fly or glide, well under the high cloud. */
const CEILING = 4000;
const RAMP = 2;
const JUMP = 7;
const GRAVITY = 20;
const STEP = 1 / 120;
/**
 * Wings: they turn the body's course towards the view at up to `TURN` radians a second, fully above
 * `STALL` and less below it, without changing its speed, so only gravity trades height for speed.
 * Air drags at `DRAG` of the speed and `DRAG_SQUARED` of its square, which holds a dive near 88.
 */
const TURN = 2.4;
export const STALL = 8;
const DRAG = 0.015;
const DRAG_SQUARED = 0.0026;
/** The speed wings open with when the body falls slower. */
const OPENING = 9;
/**
 * A caught wisp's surge: on open wings a kick of `KICK` cells a second along the view, then a push
 * of `PUSH` cells a second each second; on foot a sprint and a jump `SPRINT` and `SPRING` times
 * faster. All of it fades over `FADES` seconds.
 */
const KICK = 14;
const PUSH = 34;
const SPRINT = 1.1;
const SPRING = 0.45;
const FADES = 0.8;

/** The direction a yaw and a pitch look along: yaw 0 faces -z, and a rising yaw turns left. */
export const facing = (yaw: number, pitch: number): [number, number, number] => [
  -Math.sin(yaw) * Math.cos(pitch),
  Math.sin(pitch),
  -Math.cos(yaw) * Math.cos(pitch),
];

/**
 * Creates the player: a body that walks, jumps, swims and flies through `world`, and the cell it
 * aims at. Its position is the point between its feet.
 */
export function create(world: World) {
  const position: [number, number, number] = [0, 0, 0];
  const keys = new Set<string>();
  /** The filled cell in reach along the view, and the side of it that faces the eye. */
  const aim = { x: 0, y: 0, z: 0, nx: 0, ny: 0, nz: 0, found: false };
  let yaw = 0;
  let pitch = 0;
  let rising = 0;
  let grounded = false;
  let flying = false;
  let pushX = 0;
  let pushZ = 0;
  let gliding = false;
  /** Whether the body was in water at its last step. */
  let swimming = false;
  /** The body's course while it glides, in cells a second. */
  const velocity: [number, number, number] = [0, 0, 0];
  let spaceWas = false;
  /** How fast the view turns, smoothed, for the camera to bank with, and the turn since the last update. */
  let turning = 0;
  let turned = 0;
  /** How tall the body is now, and how far the eye still lags below its place after standing up. */
  let tall = HEIGHT;
  let rise = 0;
  /** What is left of a wisp's surge, from 1 as it is caught. */
  let surge = 0;
  /** How long flight has climbed or dived without a pause, as a share of `RAMP`. */
  let climbing = 0;

  const held = (code: string) => Number(keys.has(code));

  function blocked(height = tall) {
    const [px, py, pz] = position;
    for (let x = Math.floor(px - RADIUS); x <= Math.floor(px + RADIUS); x++) {
      for (let y = Math.floor(py); y <= Math.floor(py + height - 1e-5); y++) {
        for (let z = Math.floor(pz - RADIUS); z <= Math.floor(pz + RADIUS); z++) {
          if (world.solid(x, y, z)) return true;
        }
      }
    }
    return false;
  }

  function step(dt: number) {
    surge *= Math.exp(-dt / FADES);
    const forward = held('KeyW') - held('KeyS');
    const right = held('KeyD') - held('KeyA');
    // W follows the view; D steps to its right
    const alongX = right * Math.cos(yaw) - forward * Math.sin(yaw);
    const alongZ = -right * Math.sin(yaw) - forward * Math.cos(yaw);
    if (flying) {
      position[0] += alongX * FLY * dt;
      const vertical = held('Space') - Math.max(held('ShiftLeft'), held('ShiftRight'));
      climbing = vertical === 0 ? 0 : Math.min(1, climbing + dt / RAMP);
      position[1] += vertical * FLY * (1 + (CLIMB - 1) * climbing) * dt;
      position[2] += alongZ * FLY * dt;
      position[1] = Math.min(position[1], CEILING);
      rising = 0;
      swimming = false;
      return;
    }

    swimming = world.wet(position[0], position[1] + 0.6, position[2]);
    // Space in a fall opens the wings; again, closes them
    const space = keys.has('Space');
    const tapped = space && !spaceWas;
    spaceWas = space;
    if (tapped && gliding) {
      // Closed wings keep the course as a fall and a drift
      gliding = false;
      rising = velocity[1];
      pushX = velocity[0];
      pushZ = velocity[2];
    } else if (tapped && !grounded && !swimming && rising < -3) {
      gliding = true;
      const [dx, , dz] = facing(yaw, 0);
      const ahead = Math.max(OPENING, Math.hypot(pushX + alongX * WALK, pushZ + alongZ * WALK));
      velocity.splice(0, 3, dx * ahead, rising, dz * ahead);
    }
    if (gliding) {
      glide(dt);
      if (swimming) gliding = false;
      return;
    }

    const speed = ((swimming ? SWIM : WALK) * (1 + surge * SPRINT)) / Math.max(1, Math.hypot(forward, right));
    if (grounded && keys.has('Space')) rising = JUMP * (1 + surge * SPRING);
    if (swimming) rising = keys.has('Space') ? 2.3 : Math.max(-1.2, rising - 3 * dt);
    else rising -= GRAVITY * dt;
    pushX *= Math.exp(-5 * dt);
    pushZ *= Math.exp(-5 * dt);

    const move = [(pushX + alongX * speed) * dt, rising * dt, (pushZ + alongZ * speed) * dt];
    const stopped = travel(move);
    if (stopped[1]) {
      grounded = rising < 0;
      rising = 0;
    }
  }

  const eyeHeight = () => (tall === HEIGHT ? EYE : LOW_EYE) + rise;

  /**
   * Lies flat on wings and in flight, the eye kept where it was. Off them it stands again where
   * there is room: in the air around the eye, on the ground from the feet; with no room it stays low.
   */
  function settle() {
    if (gliding || flying) {
      if (tall === HEIGHT) {
        tall = LOW;
        position[1] += EYE - LOW_EYE;
      }
      return;
    }
    if (tall === HEIGHT) return;
    const lying = position[1];
    for (const feet of [lying + LOW_EYE - EYE, lying]) {
      position[1] = feet;
      if (!blocked(HEIGHT)) {
        tall = HEIGHT;
        rise = lying + LOW_EYE - feet - EYE;
        return;
      }
    }
    position[1] = lying;
  }

  /** Moves the body by `move`, axis by axis, up to what it meets. Returns the axes it met on. */
  function travel(move: number[]) {
    const stopped = [false, false, false];
    for (const axis of [0, 1, 2] as const) {
      const from = position[axis];
      position[axis] = from + move[axis]!;
      if (axis === 1) grounded = false;
      if (!blocked()) continue;
      // Up to the obstacle: the farthest share of the move that stays clear
      let clear = 0;
      let stuck = 1;
      for (let n = 0; n < 14; n++) {
        const share = (clear + stuck) / 2;
        position[axis] = from + move[axis]! * share;
        if (blocked()) stuck = share;
        else clear = share;
      }
      position[axis] = from + move[axis]! * clear;
      stopped[axis] = true;
    }
    return stopped;
  }

  /**
   * One step on open wings: gravity and rising air pull the course, the wings turn it towards the
   * view, and drag slows it. Touching the ground closes them.
   */
  function glide(dt: number) {
    velocity[1] -= GRAVITY * dt;
    const want = facing(yaw, pitch);
    for (let axis = 0; axis < 3; axis++) velocity[axis]! += want[axis]! * PUSH * surge * dt;
    const speed = Math.hypot(...velocity);
    if (speed > 1e-4) {
      const course = velocity.map((v) => v / speed);
      const cos = Math.max(-1, Math.min(1, course[0]! * want[0] + course[1]! * want[1] + course[2]! * want[2]));
      const apart = Math.acos(cos);
      // Below stall speed the wings bite less, and the body drops
      const authority = Math.min(1, (speed / STALL) ** 2);
      const turn = Math.min(apart, TURN * authority * dt);
      if (apart > 1e-5) {
        // Turn the course within the plane it shares with the view
        const sin = Math.sin(apart);
        const a = Math.sin(apart - turn) / sin;
        const b = Math.sin(turn) / sin;
        for (let axis = 0; axis < 3; axis++) velocity[axis] = (course[axis]! * a + want[axis]! * b) * speed;
      }
      const slowed = Math.max(0, speed - (DRAG * speed + DRAG_SQUARED * speed * speed) * dt) / speed;
      for (let axis = 0; axis < 3; axis++) velocity[axis]! *= slowed;
    }
    // The wings fly through the air, and rising air carries them up with it, as far as the ceiling
    const lift = position[1] < CEILING ? (world.updraft?.(position[0], position[1], position[2]) ?? 0) : 0;
    const stopped = travel([velocity[0] * dt, (velocity[1] + lift) * dt, velocity[2] * dt]);
    stopped.forEach((met, axis) => {
      if (met) velocity[axis] = 0;
    });
    if (stopped[1] && velocity[1] + lift <= 0) {
      gliding = false;
      grounded = true;
      rising = 0;
      // The landing carries on as a slide
      pushX = velocity[0] * 0.5;
      pushZ = velocity[2] * 0.5;
    }
  }

  /** Walks the cells along the view from the eye until a filled one. */
  function look() {
    const eye = [position[0], position[1] + eyeHeight(), position[2]];
    const direction = facing(yaw, pitch);
    const cell = eye.map(Math.floor);
    const side = direction.map((along) => (along >= 0 ? 1 : -1));
    const stride = direction.map((along) => Math.abs(1 / along));
    const next = eye.map(
      (at, axis) => (side[axis]! > 0 ? cell[axis]! + 1 - at : at - cell[axis]!) * stride[axis]!,
    );
    let entered = -1;
    aim.found = false;
    for (let distance = 0; distance <= REACH; ) {
      if (world.solid(cell[0]!, cell[1]!, cell[2]!)) {
        [aim.x, aim.y, aim.z] = cell as [number, number, number];
        aim.nx = entered === 0 ? -side[0]! : 0;
        aim.ny = entered === 1 ? -side[1]! : 0;
        aim.nz = entered === 2 ? -side[2]! : 0;
        aim.found = true;
        return;
      }
      entered = next.indexOf(Math.min(...next));
      distance = next[entered]!;
      next[entered] += stride[entered]!;
      cell[entered] += side[entered]!;
    }
  }

  return {
    position,
    keys,
    aim,
    get eye(): [number, number, number] {
      return [position[0], position[1] + eyeHeight(), position[2]];
    },
    /** The eye's height over the point between the feet. */
    get eyeHeight() {
      return eyeHeight();
    },
    get yaw() {
      return yaw;
    },
    get pitch() {
      return pitch;
    },
    get flying() {
      return flying;
    },
    /** Whether the wings are open. */
    get gliding() {
      return gliding;
    },
    /** Whether the body swam at its last step. */
    get swimming() {
      return swimming;
    },
    /** The course on open wings, in cells a second. */
    velocity,
    /** How fast the view turns, in radians a second, smoothed. */
    get turning() {
      return turning;
    },
    /** What is left of a caught wisp's surge, from 1 down. */
    get surge() {
      return surge;
    },

    /** A caught wisp: a kick along the view on open wings, a sprint and a higher jump on foot. */
    boost() {
      surge = 1;
      if (!gliding) return;
      const want = facing(yaw, pitch);
      for (let axis = 0; axis < 3; axis++) velocity[axis]! += want[axis]! * KICK;
    },

    /** Faces a yaw and a pitch at once, as at the start. */
    face(toYaw: number, toPitch: number) {
      yaw = toYaw;
      pitch = toPitch;
    },

    /** Turns by a pointer's movement: right turns right, up looks up. */
    turn(dx: number, dy: number) {
      yaw -= dx * 0.002;
      turned -= dx * 0.002;
      pitch = Math.max(-1.55, Math.min(1.55, pitch - dy * 0.002));
    },

    /** Opens the wings at once on a course, in cells a second. */
    openWings(course: readonly [number, number, number]) {
      flying = false;
      gliding = true;
      velocity.splice(0, 3, ...course);
    },

    toggleFlying() {
      flying = !flying;
      gliding = false;
      rising = 0;
    },

    /** Throws the body sideways at a speed, and up. */
    shove(x: number, z: number) {
      pushX = x;
      pushZ = z;
      rising = 5;
      grounded = false;
    },

    /** Whether the body stands in a cell, so that nothing is placed there. */
    overlaps: (x: number, y: number, z: number) =>
      position[0] + RADIUS > x &&
      position[0] - RADIUS < x + 1 &&
      position[1] + tall > y &&
      position[1] < y + 1 &&
      position[2] + RADIUS > z &&
      position[2] - RADIUS < z + 1,

    update(dt: number) {
      for (let left = Math.min(dt, 0.1); left > 1e-6; left -= STEP) {
        settle();
        step(Math.min(left, STEP));
      }
      rise *= Math.exp(-12 * dt);
      if (dt > 0) turning += (turned / dt - turning) * (1 - Math.exp(-8 * dt));
      turned = 0;
      look();
    },
  };
}

export type Player = ReturnType<typeof create>;
