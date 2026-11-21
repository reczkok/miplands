/**
 * What a body needs to know of the world: which cells are filled, which points are in water, and
 * how hard warm air rises at a point, which lifts open wings.
 */
export interface World {
  solid(x: number, y: number, z: number): boolean;
  wet(x: number, y: number, z: number): boolean;
  /** How fast the air rises at a point, in cells a second. */
  updraft?(x: number, y: number, z: number): number;
  /**
   * The height of the land, its trees or the sea under a point, as far as it is known, or
   * undefined where nothing is: fast flight keeps over it.
   */
  surface?(x: number, z: number): number | undefined;
  /** Whether a cell holds what fast flight cannot pass: the land and what was built, not its trees. Default `solid`. */
  firm?(x: number, y: number, z: number): boolean;
  /**
   * Something that may carry open wings along, asked each step while they glide: it sets
   * `velocity` and answers `'carried'` to move the body by it alone, `'released'` when a tap of
   * Space let the body go, which then glides on, or nothing to leave the wings to fly.
   */
  carry?(position: readonly number[], velocity: number[], view: readonly number[], dt: number, tapped: boolean): 'carried' | 'released' | undefined;
}

export interface Target {
  x: number;
  y: number;
  z: number;
  nx: number;
  ny: number;
  nz: number;
}

const firstAxis = (next: readonly number[]) => next.indexOf(Math.min(next[0]!, next[1]!, next[2]!));
const lastAxis = (next: readonly number[]) => {
  const x = next[0]!;
  const y = next[1]!;
  const z = next[2]!;
  return x < y ? (x < z ? 0 : 2) : y < z ? 1 : 2;
};
const rayScratch = () => ({ cell: [0, 0, 0], side: [0, 0, 0], stride: [0, 0, 0], next: [0, 0, 0] });

export function aimAlong(
  from: readonly number[],
  direction: readonly number[],
  reach: number,
  world: Pick<World, 'solid'>,
  hit: Target & { found: boolean },
  tie: 'first' | 'last' = 'first',
  { cell, side, stride, next } = rayScratch(),
) {
  const axisOf = tie === 'first' ? firstAxis : lastAxis;
  for (let axis = 0; axis < 3; axis++) {
    const at = from[axis]!;
    const along = direction[axis]!;
    const floor = Math.floor(at);
    cell[axis] = floor;
    side[axis] = along >= 0 ? 1 : -1;
    stride[axis] = Math.abs(1 / along);
    next[axis] = (side[axis] > 0 ? floor + 1 - at : at - floor) * stride[axis];
  }
  let entered = -1;
  hit.found = false;
  for (let distance = 0; distance <= reach; ) {
    if (world.solid(cell[0]!, cell[1]!, cell[2]!)) {
      hit.x = cell[0]!;
      hit.y = cell[1]!;
      hit.z = cell[2]!;
      hit.nx = entered === 0 ? -side[0]! : 0;
      hit.ny = entered === 1 ? -side[1]! : 0;
      hit.nz = entered === 2 ? -side[2]! : 0;
      hit.found = true;
      return;
    }
    entered = axisOf(next);
    if (entered < 0) return;
    distance = next[entered]!;
    next[entered]! += stride[entered]!;
    cell[entered]! += side[entered]!;
  }
}

/** How far the player reaches to dig and place, in cells. */
const REACH = 5;
const RADIUS = 0.28;
const HEIGHT = 1.75;
export const EYE = 1.6;
/** On open wings or in flight the body lies flat: this tall, the eye at its middle. */
const LOW = 0.6;
const LOW_EYE = LOW / 2;
const WALK = 4.5;
const SWIM = 2;
/**
 * Flight's speed, in cells a second: `FLY` at first; each notch of the wheel multiplies it by
 * `NOTCH` or divides it, from `NOTCHES[0]` to `NOTCHES[1]` notches away, and a held fast key by `FAST`.
 */
const FLY = 45;
const NOTCH = 1.25;
const NOTCHES = [-13, 19] as const;
const FAST = 5;
const FASTER = ['AltLeft', 'AltRight'];
/** The seconds flight takes to reach the speed it is held to, or to stop. */
const EASE = 0.1;
/**
 * The wheel's deltaY: input after a frame without it steps the speed at once, as a mouse wheel's
 * notches come; input that goes on frame after frame, a trackpad's scroll or fling or a pinch,
 * steps once more every `RUN`.
 */
const RUN = 300;
/**
 * Flight faster than `SKIMS[0]` keeps over the land, fully `CLEAR` cells over it from `SKIMS[1]`:
 * it reads the land between the middles of columns `COLUMN` wide, looks `AHEAD` seconds along its
 * course and climbs `SLOPE` cells a cell towards the land it nears, and steps up to `HOP` cells
 * over what it meets.
 */
const SKIMS = [60, 180] as const;
const CLEAR = 2;
const COLUMN = 4;
const AHEAD = 0.5;
const SLOPE = 0.6;
const HOP = 2;
/** The farthest fast flight looks ahead, in cells, and the most cells it climbs at once out of land that arrived around it. */
const SIGHT = 1024;
const OUT = 512;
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
/**
 * A stoop: held, `TUCKED` folds the wings over `TUCKS` seconds. Tucked, they turn the course at
 * `TUCK_TURN` of `TURN` and drag at `TUCK_DRAG` of open wings', which holds a straight stoop near
 * 150. The speed so stored drags as little after the wings open, the softening fading over
 * `CARRIES` seconds.
 */
const TUCKED = ['ShiftLeft', 'ShiftRight'];
const TUCKS = 0.15;
const TUCK_TURN = 1 / 3;
const TUCK_DRAG = 1 / 3;
const CARRIES = 2;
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
/**
 * A ride: flight `speed` cells a second faster, held for `holds` seconds and then fading over
 * `ends`; it starts with a push of `shove` of that speed along the ride, and on open wings a kick
 * of `wings` cells a second.
 */
const RIDE = { holds: 1.4, ends: 1, shove: 0.6, wings: 22 } as const;

/** The direction a yaw and a pitch look along: yaw 0 faces -z, and a rising yaw turns left. */
export function facing(yaw: number, pitch: number, out: [number, number, number] = [0, 0, 0]) {
  const level = Math.cos(pitch);
  out[0] = -Math.sin(yaw) * level;
  out[1] = Math.sin(pitch);
  out[2] = -Math.cos(yaw) * level;
  return out;
}

/**
 * Creates the player: a body that walks, jumps, swims and flies through `world`, and the cell it
 * aims at. Its position is the point between its feet.
 */
export function create(world: World) {
  const position: [number, number, number] = [0, 0, 0];
  const direction: [number, number, number] = [0, 0, 0];
  const eye: [number, number, number] = [0, 0, 0];
  const aimRay = rayScratch();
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
  /** The body's course while it glides or flies, in cells a second. */
  const velocity: [number, number, number] = [0, 0, 0];
  const move: [number, number, number] = [0, 0, 0];
  const piece: [number, number, number] = [0, 0, 0];
  const course: [number, number, number] = [0, 0, 0];
  let spaceWas = false;
  /** How fast the view turns, smoothed, for the camera to bank with, and the turn since the last update. */
  let turning = 0;
  let turned = 0;
  /** How tall the body is now, and how far the eye still lags below its place after standing up. */
  let tall = HEIGHT;
  let rise = 0;
  /** What is left of a wisp's surge, from 1 as it is caught. */
  let surge = 0;
  /** How much faster a ride flies, how steeply it climbs, and how long it has gone on, in seconds. */
  let rideSpeed = 0;
  let rideSlope = 0;
  let ridden = Infinity;
  /** How far the wings are tucked, from 0 to 1, and how much of a stoop's soft drag is left. */
  let tuck = 0;
  let carried = 0;
  /** How long flight has climbed or dived without a pause, as a share of `RAMP`. */
  let climbing = 0;
  /** Notches flight's speed is stepped from `FLY`. */
  let notches = 0;
  /**
   * The wheel's deltaY since the last frame; the way it turned last frame, 1 slower and -1 faster,
   * or 0 if it did not; and its deltaY since the last step.
   */
  let scrolled = 0;
  let wheeling = 0;
  let wheeled = 0;
  /** The course flight is held to, and how fast its course turns to it, in cells a second each second. */
  const wanted: [number, number, number] = [0, 0, 0];
  let pace = 0;
  /** The height fast flight keeps over this frame, from `floorOf`. */
  let floor = Number.NEGATIVE_INFINITY;

  const held = (code: string) => Number(keys.has(code));
  const pressed = (code: string) => keys.has(code);
  /** What the body cannot pass: fast flight passes through trees. */
  let walls = world.solid;
  /** What is left of a ride, from 1 while it holds down to 0. */
  const riding = () => (ridden < RIDE.holds ? 1 : Math.max(0, 1 - (ridden - RIDE.holds) / RIDE.ends) ** 2);
  /** Flight's speed before a ride: climbs and dives keep to it. */
  const cruise = () => FLY * NOTCH ** notches * (FASTER.some(pressed) ? FAST : 1);
  /** The speed flight is held to, in cells a second. */
  const flightSpeed = () => cruise() + rideSpeed * riding();
  /** How fully flight at a speed keeps over the land, from 0 to 1. */
  const skimming = (speed: number) => Math.min(1, Math.max(0, (speed - SKIMS[0]) / (SKIMS[1] - SKIMS[0])));

  function blocked(height = tall) {
    const px = position[0];
    const py = position[1];
    const pz = position[2];
    for (let x = Math.floor(px - RADIUS); x <= Math.floor(px + RADIUS); x++) {
      for (let y = Math.floor(py); y <= Math.floor(py + height - 1e-5); y++) {
        for (let z = Math.floor(pz - RADIUS); z <= Math.floor(pz + RADIUS); z++) {
          if (walls(x, y, z)) return true;
        }
      }
    }
    return false;
  }

  function step(dt: number) {
    surge *= Math.exp(-dt / FADES);
    ridden += dt;
    if (!gliding) tuck = carried = 0;
    const forward = held('KeyW') - held('KeyS');
    const right = held('KeyD') - held('KeyA');
    // W follows the view; D steps to its right
    const alongX = right * Math.cos(yaw) - forward * Math.sin(yaw);
    const alongZ = -right * Math.sin(yaw) - forward * Math.cos(yaw);
    if (flying) {
      const scale = Math.max(1, Math.hypot(forward, right));
      fly(dt, alongX / scale, alongZ / scale);
      rising = 0;
      swimming = false;
      return;
    }

    swimming = world.wet(position[0], position[1] + 0.6, position[2]);
    const carriedBy = gliding ? world.carry?.(position, velocity, facing(yaw, pitch), dt, keys.has('Space') && !spaceWas) : undefined;
    if (carriedBy) spaceWas = keys.has('Space');
    if (carriedBy === 'carried') {
      const stopped = travel([velocity[0] * dt, velocity[1] * dt, velocity[2] * dt]);
      for (let axis = 0; axis < 3; axis++) if (stopped & (1 << axis)) velocity[axis] = 0;
      return;
    }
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
      const [dx, , dz] = facing(yaw, 0, direction);
      const ahead = Math.max(OPENING, Math.hypot(pushX + alongX * WALK, pushZ + alongZ * WALK));
      velocity.splice(0, 3, dx * ahead, rising, dz * ahead);
    }
    if (gliding) {
      tuck += ((TUCKED.some(pressed) ? 1 : 0) - tuck) * (1 - Math.exp(-dt / TUCKS));
      carried = Math.max(tuck, carried * Math.exp(-dt / CARRIES));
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

    move[0] = (pushX + alongX * speed) * dt;
    move[1] = rising * dt;
    move[2] = (pushZ + alongZ * speed) * dt;
    const stopped = travel(move);
    if (stopped & 0b010) {
      grounded = rising < 0;
      rising = 0;
    }
  }

  /**
   * One step of flight: the course turns to the held one within `EASE`, and the body moves along
   * it, cell by cell so it meets what lies in its way. Fast, it passes through trees, rises towards
   * the height it keeps over the land as fast as it flies, unless a roof holds it, steps over what
   * it meets, and climbs out of land that arrived around it; slow, it flies out of such land freely.
   */
  function fly(dt: number, alongX: number, alongZ: number) {
    const speed = flightSpeed();
    const fast = skimming(speed) > 0;
    walls = fast ? (world.firm ?? world.solid) : world.solid;
    const vertical = held('Space') - Math.max(held('ShiftLeft'), held('ShiftRight'));
    climbing = vertical === 0 ? 0 : Math.min(1, climbing + dt / RAMP);
    const was0 = wanted[0];
    const was1 = wanted[1];
    const was2 = wanted[2];
    wanted[0] = alongX * speed;
    // A ride climbs and dives with its way while the body flies on
    const rideLift = alongX !== 0 || alongZ !== 0 ? rideSlope * speed * riding() : 0;
    wanted[1] = vertical * cruise() * (1 + (CLIMB - 1) * climbing) + rideLift;
    wanted[2] = alongZ * speed;
    if (Math.hypot(wanted[0] - was0, wanted[1] - was1, wanted[2] - was2) > 1e-6 * speed) {
      pace = Math.max(Math.hypot(wanted[0], wanted[1], wanted[2]), Math.hypot(velocity[0], velocity[1], velocity[2])) / EASE;
    }
    const dx = wanted[0] - velocity[0];
    const dy = wanted[1] - velocity[1];
    const dz = wanted[2] - velocity[2];
    const reach = Math.min(1, (pace * dt) / Math.max(Math.hypot(dx, dy, dz), 1e-9));
    velocity[0] += dx * reach;
    velocity[1] += dy * reach;
    velocity[2] += dz * reach;

    move[0] = velocity[0] * dt;
    move[1] = velocity[1] * dt;
    move[2] = velocity[2] * dt;
    const lift = Math.min(floor - position[1], speed * dt);
    if (lift > move[1] && !roofed(floor)) move[1] = lift;
    if (fast) for (let up = 0; up < OUT && blocked(); up++) position[1] = Math.floor(position[1]) + 1 + 1e-3;
    if (blocked()) for (let axis = 0; axis < 3; axis++) position[axis]! += move[axis]!;
    else {
      const hop = fast ? HOP : 0;
      const pieces = Math.ceil(Math.max(Math.abs(move[0]), Math.abs(move[1]), Math.abs(move[2])));
      for (let axis = 0; axis < 3; axis++) piece[axis] = move[axis]! / Math.max(1, pieces);
      for (let n = 0; n < pieces; n++) {
        const stopped = travel(piece, hop);
        for (let axis = 0; axis < 3; axis++) if (stopped & (1 << axis)) velocity[axis] = piece[axis] = 0;
      }
    }
    position[1] = Math.min(position[1], CEILING);
    walls = world.solid;
  }

  /** Whether a filled cell lies over the body, under `height`: under a roof flight keeps no height over the land. */
  function roofed(height: number) {
    const x = Math.floor(position[0]);
    const y = Math.floor(position[1]);
    const z = Math.floor(position[2]);
    for (let over = y + 1; over < Math.min(height, y + 64); over++) if (walls(x, over, z)) return true;
    return false;
  }

  /** The land, its trees or the sea under a point, between the middles of the four columns around it. */
  function surfaceAt(x: number, z: number) {
    const surface = world.surface!;
    const u = (x - COLUMN / 2) / COLUMN;
    const v = (z - COLUMN / 2) / COLUMN;
    const x0 = Math.floor(u);
    const z0 = Math.floor(v);
    const fx = u - x0;
    const fz = v - z0;
    const a = surface((x0 + 0.5) * COLUMN, (z0 + 0.5) * COLUMN);
    const b = surface((x0 + 1.5) * COLUMN, (z0 + 0.5) * COLUMN);
    const c = surface((x0 + 0.5) * COLUMN, (z0 + 1.5) * COLUMN);
    const e = surface((x0 + 1.5) * COLUMN, (z0 + 1.5) * COLUMN);
    if (a === undefined || b === undefined || c === undefined || e === undefined) return surface(x, z);
    return (a + (b - a) * fx) * (1 - fz) + (c + (e - c) * fx) * fz;
  }

  /**
   * The height flight at its speed keeps over: `CLEAR` over the land under it and the land it
   * nears along its course within `AHEAD` seconds, at most `SIGHT` cells, less `SLOPE` a cell away,
   * read a column apart; none when slow.
   */
  function floorOf(speed: number) {
    const skims = skimming(speed);
    if (skims === 0 || !world.surface) return Number.NEGATIVE_INFINITY;
    const [x, , z] = position;
    let top = surfaceAt(x, z) ?? Number.NEGATIVE_INFINITY;
    const level = Math.hypot(velocity[0], velocity[2]);
    const sight = Math.min(level * AHEAD, SIGHT);
    for (let away = COLUMN; away <= sight; away += COLUMN) {
      const ahead = surfaceAt(x + (velocity[0] / level) * away, z + (velocity[2] / level) * away);
      if (ahead !== undefined) top = Math.max(top, ahead - away * SLOPE);
    }
    return top + CLEAR * skims;
  }

  /** Steps flight's speed by the wheel's turn since the last frame. */
  function wheel() {
    const way = Math.sign(scrolled);
    if (way !== 0 && way === wheeling) {
      wheeled += Math.abs(scrolled);
      scrolled = 0;
      if (wheeled < RUN) return;
      wheeled %= RUN;
    } else {
      // A new turn of the wheel, or a turn back, steps at once
      wheeling = way;
      wheeled = 0;
      scrolled = 0;
      if (way === 0) return;
    }
    notches = Math.min(Math.max(notches - way, NOTCHES[0]), NOTCHES[1]);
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

  /**
   * Moves the body by `move`, axis by axis, up to what it meets, or across it up to `hop` cells
   * higher. Returns one bit for each axis it met on.
   */
  function travel(move: number[], hop = 0) {
    let stopped = 0;
    for (let axis = 0; axis < 3; axis++) {
      const from = position[axis]!;
      position[axis] = from + move[axis]!;
      if (axis === 1) grounded = false;
      if (!blocked()) continue;
      if (axis !== 1 && hopped(hop)) continue;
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
      stopped |= 1 << axis;
    }
    return stopped;
  }

  /** Lifts the body onto the top of the cell it meets, or up to `hop` cells, where there it is clear; says whether it is. */
  function hopped(hop: number) {
    const from = position[1];
    for (let up = 1; up <= hop; up++) {
      position[1] = Math.floor(from) + up + 1e-3;
      if (!blocked()) return true;
    }
    position[1] = from;
    return false;
  }

  /**
   * One step on open wings: gravity and rising air pull the course, the wings turn it towards the
   * view, and drag slows it. Touching the ground closes them.
   */
  function glide(dt: number) {
    velocity[1] -= GRAVITY * dt;
    const want = facing(yaw, pitch, direction);
    for (let axis = 0; axis < 3; axis++) velocity[axis]! += want[axis]! * PUSH * surge * dt;
    const speed = Math.hypot(velocity[0], velocity[1], velocity[2]);
    if (speed > 1e-4) {
      for (let axis = 0; axis < 3; axis++) course[axis] = velocity[axis]! / speed;
      const cos = Math.max(-1, Math.min(1, course[0]! * want[0] + course[1]! * want[1] + course[2]! * want[2]));
      const apart = Math.acos(cos);
      // Below stall speed the wings bite less, and the body drops
      const authority = Math.min(1, (speed / STALL) ** 2);
      const turn = Math.min(apart, TURN * (1 - (1 - TUCK_TURN) * tuck) * authority * dt);
      if (apart > 1e-5) {
        // Turn the course within the plane it shares with the view
        const sin = Math.sin(apart);
        const a = Math.sin(apart - turn) / sin;
        const b = Math.sin(turn) / sin;
        for (let axis = 0; axis < 3; axis++) velocity[axis] = (course[axis]! * a + want[axis]! * b) * speed;
      }
      let drag = DRAG * speed + DRAG_SQUARED * speed * speed;
      // A stoop's tucked wings drag less
      if (carried > 0) drag *= 1 - carried * (1 - TUCK_DRAG);
      const slowed = Math.max(0, speed - drag * dt) / speed;
      for (let axis = 0; axis < 3; axis++) velocity[axis]! *= slowed;
    }
    // The wings fly through the air, and rising air carries them up with it, as far as the ceiling
    const lift = position[1] < CEILING ? (world.updraft?.(position[0], position[1], position[2]) ?? 0) : 0;
    move[0] = velocity[0] * dt;
    move[1] = (velocity[1] + lift) * dt;
    move[2] = velocity[2] * dt;
    const stopped = travel(move);
    for (let axis = 0; axis < 3; axis++) if (stopped & (1 << axis)) velocity[axis] = 0;
    if ((stopped & 0b010) !== 0 && velocity[1] + lift <= 0) {
      gliding = false;
      grounded = true;
      rising = 0;
      // The landing carries on as a slide
      pushX = velocity[0] * 0.5;
      pushZ = velocity[2] * 0.5;
    }
  }

  function look() {
    eye[0] = position[0];
    eye[1] = position[1] + eyeHeight();
    eye[2] = position[2];
    aimAlong(eye, facing(yaw, pitch, direction), REACH, world, aim, 'first', aimRay);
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
    /** The speed flight is held to, in cells a second. */
    get speed() {
      return flightSpeed();
    },
    /** Steps flight's speed by a wheel's or a pinch's deltaY at the next update: down slower, up faster. */
    scroll(deltaY: number) {
      scrolled += deltaY;
    },
    /** Whether the wings are open. */
    get gliding() {
      return gliding;
    },
    /** Whether the body stood on the ground at its last step. */
    get grounded() {
      return grounded && !gliding && !flying;
    },
    /** Whether the body swam at its last step. */
    get swimming() {
      return swimming;
    },
    /** The course on open wings or in flight, in cells a second. */
    velocity,
    /** How fast the view turns, in radians a second, smoothed. */
    get turning() {
      return turning;
    },
    /** What is left of a caught wisp's surge, from 1 down. */
    get surge() {
      return surge;
    },
    /** How far the wings are tucked into a stoop, from 0 to 1. */
    get tuck() {
      return tuck;
    },

    /** What is left of a ride, from 1 while it holds down to 0. */
    get riding() {
      return riding();
    },

    /**
     * Rides along a unit `direction`: flight `speed` cells a second faster for a while, climbing or
     * diving as steeply as it while flying on, starting with a push along it; on open wings a kick
     * along it.
     */
    ride(direction: readonly number[], speed: number) {
      rideSpeed = speed;
      rideSlope = Math.max(-1, Math.min(1, direction[1]! / Math.max(1e-3, Math.hypot(direction[0]!, direction[2]!))));
      ridden = 0;
      const push = gliding ? RIDE.wings : flying ? speed * RIDE.shove : 0;
      for (let axis = 0; axis < 3; axis++) velocity[axis]! += direction[axis]! * push;
    },

    /** A caught wisp: a kick along the view on open wings, a sprint and a higher jump on foot. */
    boost() {
      surge = 1;
      if (!gliding) return;
      const want = facing(yaw, pitch, direction);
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
      velocity.fill(0);
      wanted.fill(0);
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
      wheel();
      floor = flying ? floorOf(flightSpeed()) : Number.NEGATIVE_INFINITY;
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
