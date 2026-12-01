/**
 * What a body needs to know of the world: which cells are filled, which points are in water, and
 * how hard warm air rises at a point, which lifts open wings.
 */
export interface World {
  solid(x: number, y: number, z: number): boolean;
  wet(x: number, y: number, z: number): boolean;
  /** Water over a point up to the surface of its own interval, in cells. */
  waterDepth?(x: number, y: number, z: number): number;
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
   * How fast the water runs in a point's interval, in cells a second: along x, down as a fall pours
   * onto it (0 or less), and along z; undefined where it lies still or is not known.
   */
  current?(x: number, y: number, z: number): readonly [number, number, number] | undefined;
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
/** The body: a column `RADIUS` either side of the point between its feet, `HEIGHT` tall, standing. */
export const RADIUS = 0.28;
export const HEIGHT = 1.75;
export const EYE = 1.6;
/** On open wings or in flight the body lies flat: this tall, the eye at its middle. */
const LOW = 0.6;
const LOW_EYE = LOW / 2;
const WALK = 4.5;
const SWIM = 2;
/**
 * A sprint: W tapped twice within `TAPS` seconds, Shift held or the stick pushed to `RIM` of its
 * reach, forward, runs `RUN` times `WALK` on foot and swims `STROKE` times `SWIM` along the view in
 * the water, until the body stops going forward, meets a wall, or the stick falls under `LETGO`.
 */
const RUN = 2.2;
const STROKE = 4;
const TAPS = 0.3;
const RIM = 0.95;
const LETGO = 0.8;
/** A sprint at the surface stays afloat until the view tips this far up or down, in radians. */
const LEVELS = 0.3;
/**
 * Running water carries the body at its speed, at most `CARRIED` cells a second, its course easing
 * to it at `CARRIES_AT` a second, fully once the body floats and less the shallower it wades.
 */
const CARRIED = 5;
const CARRIES_AT = 3;
/**
 * Water: the body swims once it stands `CHEST` deep. Near the surface it floats `FLOAT` deep,
 * bobbing `BOB` up and down every `BOBS` seconds, and with Space held `LIFTED` deep, never out of
 * the water; its course eases to the wanted one at `SETTLE` a second, `PULL` a second for each cell
 * it lies off its float, rising at most `UP` cells a second. Under the surface, its head in
 * the water, it sinks at `SINK`. Pushing into a wall it swims up it, and with its eye out of the
 * water it hauls itself out at `HAUL` cells a second, enough to climb onto a bank a cell over the
 * sea, whose water lies under its blocks' tops, and no higher.
 */
const CHEST = 0.6;
const FLOAT = 1.15;
const LIFTED = 0.8;
const BOB = 0.05;
const BOBS = 2.6;
const SETTLE = 5;
const PULL = 4;
const UP = 2.3;
const SINK = -1.2;
const HAUL = 7.6;
/**
 * The view's bob, for the camera alone: on the ground a dip of `DIP` cells and a sway of `SWAY` to
 * each side per step of `STRIDE` cells at a walk, `SPRINT_BOB` times deeper and `SPRINT_STRIDE`
 * times longer in a sprint; under the water a stroke every `STROKES` seconds, `STROKES_SPRINT` in a
 * sprint, dipping `STROKE_DIP`. It eases in and out at `BOBS_AT` a second.
 */
const DIP = 0.07;
const SWAY = 0.035;
const STRIDE = 1.6;
const SPRINT_BOB = 1.4;
const SPRINT_STRIDE = 1.6;
const STROKES = 1.3;
const STROKES_SPRINT = 0.8;
const STROKE_DIP = 0.06;
const BOBS_AT = 8;
/** The deepest the body reads the water, and how finely it finds the surface. */
const DEEP = 3;
const SOUNDINGS = 8;
/**
 * Flight's speed, in cells a second: `FLY` at pace 0, doubled with each pace up and halved with each
 * down, from `PACES[0]` to `PACES[1]`, and multiplied by `FAST` while a fast key is held.
 */
const FLY = 58;
export const PACES = [-3, 5] as const;
const FAST = 5;
const FASTER = ['AltLeft', 'AltRight'];
/** The seconds flight takes to reach the speed it is held to, or to stop. */
const EASE = 0.1;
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
 * `STALL` and less below it, without changing its speed. A dive gains `DIVE` cells a second each
 * second over gravity, straight down, and wings level or falling hold `CRUISE.speed`, gaining up
 * to `CRUISE.push`, once over `STALL`. Air drags at `DRAG` of the speed and `DRAG_SQUARED` of its square, and past
 * `TOP[0]` at `OVER` of what it goes over, so a level glide keeps most of a dive's speed.
 */
const TURN = 2.4;
export const STALL = 8;
const DIVE = 30;
const CRUISE = { speed: 50, push: 40 };
const DRAG = 0.01;
const DRAG_SQUARED = 0.0005;
const TOP = [140, 230] as const;
const OVER = 1.5;
/**
 * A stoop: held, `TUCKED` folds the wings over `TUCKS` seconds. Tucked, they turn the course at
 * `TUCK_TURN` of `TURN`, drag at `TUCK_DRAG` of open wings' and top out at `TOP[1]`. The speed so
 * stored drags as little after the wings open, the softening fading over `CARRIES` seconds.
 */
const TUCKED = ['ShiftLeft', 'ShiftRight'];
const TUCKS = 0.15;
const TUCK_TURN = 1 / 3;
const TUCK_DRAG = 1 / 3;
const CARRIES = 3;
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

const saturate = (x: number) => Math.min(1, Math.max(0, x));

/** The direction a yaw and a pitch look along: yaw 0 faces -z, and a rising yaw turns left. */
export function facing(yaw: number, pitch: number, out: [number, number, number] = [0, 0, 0]) {
  const level = Math.cos(pitch);
  out[0] = -Math.sin(yaw) * level;
  out[1] = Math.sin(pitch);
  out[2] = -Math.cos(yaw) * level;
  return out;
}

/** The pace a share of a slider's width picks, 0 at its slowest end and 1 at its fastest, each pace an equal step. */
export const paceAt = (share: number) => PACES[0] + Math.min(PACES[1] - PACES[0], Math.max(0, Math.floor(share * (PACES[1] - PACES[0] + 1))));

/** A pace's speed against `FLY`, as words: 1/8×, 1×, 32×. */
export const paceWords = (pace: number) => (pace < 0 ? `1/${2 ** -pace}×` : `${2 ** pace}×`);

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
  /** A thumbstick's push, right and forward, each from -1 to 1, added to the keys'. */
  const stick: [number, number] = [0, 0];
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
  /** Whether the body was in water at its last step, and whether it pushed into a wall. */
  let swimming = false;
  /** Whether the body sprints, the seconds the player has played, when W was last pressed and whether it was held, and whether it was just tapped twice. */
  let sprinting = false;
  let clock = 0;
  let tappedAt = Number.NEGATIVE_INFINITY;
  let wWas = false;
  let dashed = false;
  /** The view's bob: the steps walked and how fully they bob, and the strokes swum under the water and how fully. */
  let strides = 0;
  let striding = 0;
  let strokes = 0;
  let stroking = 0;
  const bob: [number, number] = [0, 0];
  let against = false;
  /** Seconds in the water, which time the bob. */
  let afloat = 0;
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
  /** How far the wings are tucked, from 0 to 1, and how much of a stoop's soft drag is left. */
  let tuck = 0;
  let carried = 0;
  /** How long flight has climbed or dived without a pause, as a share of `RAMP`. */
  let climbing = 0;
  /** Flight's pace, the doublings of its speed from `FLY`. */
  let paced = 0;
  /** The course flight is held to, and how fast its course turns to it, in cells a second each second. */
  const wanted: [number, number, number] = [0, 0, 0];
  let pace = 0;
  /** The height fast flight keeps over this frame, from `floorOf`. */
  let floor = Number.NEGATIVE_INFINITY;

  const held = (code: string) => Number(keys.has(code));
  const pressed = (code: string) => keys.has(code);
  /** What the body cannot pass: fast flight passes through trees. */
  let walls = world.solid;
  /** The speed flight is held to, in cells a second. */
  const flightSpeed = () => FLY * 2 ** paced * (FASTER.some(pressed) ? FAST : 1);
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
    if (!gliding) tuck = carried = 0;
    const forward = Math.max(-1, Math.min(1, held('KeyW') - held('KeyS') + stick[1]));
    const right = Math.max(-1, Math.min(1, held('KeyD') - held('KeyA') + stick[0]));
    const thumbed = !keys.has('KeyW') && stick[1] > 0;
    const reach = Math.hypot(stick[0], stick[1]);
    if (forward > 0 && (dashed || TUCKED.some(pressed) || (thumbed && reach >= RIM && stick[1] > reach / 2))) sprinting = true;
    if (forward <= 0 || (thumbed && reach < LETGO) || flying || gliding) sprinting = false;
    // W follows the view, D steps to its right; a sprint in the water swims along the view, its
    // level share ahead
    const ahead = forward * (swimming && sprinting ? Math.cos(pitch) : 1);
    const alongX = right * Math.cos(yaw) - ahead * Math.sin(yaw);
    const alongZ = -right * Math.sin(yaw) - ahead * Math.cos(yaw);
    if (flying) {
      const scale = Math.max(1, Math.hypot(forward, right));
      fly(dt, alongX / scale, alongZ / scale);
      rising = 0;
      swimming = false;
      return;
    }

    const depth = depthOf();
    const entered = depth > CHEST && !swimming;
    swimming = depth > CHEST;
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

    const pace = swimming ? SWIM * (sprinting ? STROKE : 1) : WALK * (sprinting ? RUN : 1);
    const speed = (pace * (1 + surge * SPRINT)) / Math.max(1, Math.hypot(forward, right));
    const flow = depth > 0 ? world.current?.(...position) : undefined;
    const grip = flow ? saturate(depth / FLOAT) : 0;
    const pushing = forward !== 0 || right !== 0;
    if (grounded && space) rising = JUMP * (1 + surge * SPRING);
    if (depth > 0 && depth < EYE && against && pushing) {
      // At a bank, the eye out of the water: the body hauls itself out
      rising = Math.max(rising, HAUL);
    } else if (swimming) {
      afloat += dt;
      if (entered) rising = Math.max(rising, -JUMP);
      const under = depth > HEIGHT + 0.25;
      let towards = under ? SINK : PULL * (depth - FLOAT - BOB * Math.sin((afloat * Math.PI * 2) / BOBS));
      // Forward swims along the view, a sprint level under the water too, and against a wall up it;
      // a sprint at the surface stays afloat until the view tips
      const along = forward * Math.sin(pitch) * (sprinting ? speed : SWIM);
      const afloatAhead = sprinting && !under && Math.abs(pitch) < LEVELS;
      if ((Math.abs(along) > 0.3 && !afloatAhead) || (sprinting && under)) towards = along;
      if (space || (against && pushing)) towards = UP;
      // A fall pouring onto the body pushes it down
      towards += (flow?.[1] ?? 0) * grip;
      rising += (Math.min(towards, sprinting ? Math.max(UP, speed) : UP) - rising) * (1 - Math.exp(-SETTLE * dt));
      // Never out of the water: up to `LIFTED` deep, and slowing as it nears it
      rising = Math.min(rising, PULL * (depth - LIFTED));
    } else {
      afloat = 0;
      rising -= GRAVITY * dt;
    }
    if (flow) {
      // Running water carries the body, the faster the deeper it lies in it
      const fast = Math.hypot(flow[0], flow[2]);
      const kept = grip * Math.min(1, CARRIED / Math.max(fast, 1e-6));
      const eased = 1 - Math.exp(-CARRIES_AT * dt);
      pushX += (flow[0] * kept - pushX) * eased;
      pushZ += (flow[2] * kept - pushZ) * eased;
    } else {
      pushX *= Math.exp(-5 * dt);
      pushZ *= Math.exp(-5 * dt);
    }

    move[0] = (pushX + alongX * speed) * dt;
    move[1] = rising * dt;
    move[2] = (pushZ + alongZ * speed) * dt;
    const [fromX, , fromZ] = position;
    const stopped = travel(move);
    against = (stopped & 0b101) !== 0;
    // A sprint ends at a wall: when the body went less than half as far along its way as it meant to
    const meant = move[0] * alongX + move[2] * alongZ;
    if (meant > 0 && (position[0] - fromX) * alongX + (position[2] - fromZ) * alongZ < meant / 2) sprinting = false;
    if (stopped & 0b010) {
      grounded = rising < 0;
      rising = 0;
    }
    // The bob follows the steps on the ground, and the strokes under the water
    const walked = Math.hypot(position[0] - fromX, position[2] - fromZ);
    const onFoot = grounded && !swimming;
    const sunk = swimming && depth > EYE + 0.3 && pushing;
    strides += onFoot ? walked / (STRIDE * (sprinting ? SPRINT_STRIDE : 1)) : 0;
    strokes += sunk ? dt / (sprinting ? STROKES_SPRINT : STROKES) : 0;
    const eased = 1 - Math.exp(-BOBS_AT * dt);
    striding += ((onFoot ? Math.min(1, walked / dt / WALK) * (sprinting ? SPRINT_BOB : 1) : 0) - striding) * eased;
    stroking += ((sunk ? (sprinting ? 1 : 0.6) : 0) - stroking) * eased;
  }

  /** How deep the water stands over the feet, up to `DEEP`: 0 where they are dry. */
  function depthOf() {
    const [x, y, z] = position;
    if (world.waterDepth) return Math.min(DEEP, world.waterDepth(x, y, z));
    if (!world.wet(x, y, z)) return 0;
    if (world.wet(x, y + DEEP, z)) return DEEP;
    let wet = 0;
    let dry = DEEP;
    for (let n = 0; n < SOUNDINGS; n++) {
      const mid = (wet + dry) / 2;
      if (world.wet(x, y + mid, z)) wet = mid;
      else dry = mid;
    }
    return (wet + dry) / 2;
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
    wanted[1] = vertical * speed * (1 + (CLIMB - 1) * climbing);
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
   * One step on open wings: gravity and rising air pull the course, a dive speeds it,
   * the wings hold a cruise, turn the course towards the view, and drag slows it. Touching the
   * ground closes them.
   */
  function glide(dt: number) {
    velocity[1] -= GRAVITY * dt;
    const want = facing(yaw, pitch, direction);
    let speed = Math.hypot(velocity[0], velocity[1], velocity[2]);
    if (speed > 1e-4) {
      for (let axis = 0; axis < 3; axis++) course[axis] = velocity[axis]! / speed;
      const dive = DIVE * Math.max(0, -course[1]);
      const cruise = speed < STALL ? 0 : CRUISE.push * saturate((CRUISE.speed - speed) / 10) * saturate(1 - 100 * Math.max(0, course[1]));
      for (let axis = 0; axis < 3; axis++) velocity[axis]! += course[axis]! * (dive + cruise) * dt;
    }
    for (let axis = 0; axis < 3; axis++) velocity[axis]! += want[axis]! * PUSH * surge * dt;
    speed = Math.hypot(velocity[0], velocity[1], velocity[2]);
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
      // Past its top speed it slows hard
      drag += Math.max(0, speed - (TOP[0] + (TOP[1] - TOP[0]) * carried)) * OVER;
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
    stick,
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
    /** Flight's pace, from `PACES[0]` to `PACES[1]`: its speed doubles with each pace up. */
    get pace() {
      return paced;
    },
    setPace(pace: number) {
      paced = Math.min(Math.max(Math.round(pace), PACES[0]), PACES[1]);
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
    /**
     * The view's bob, for the camera alone, in cells: to the view's right and up. The body and its
     * aim stay where they are.
     */
    get bob(): readonly [number, number] {
      if (flying || gliding) return bob.fill(0);
      const step = strides * Math.PI;
      const stroke = strokes * Math.PI * 2;
      bob[0] = Math.sin(step) * SWAY * striding + Math.sin(stroke) * SWAY * stroking;
      bob[1] = -Math.abs(Math.cos(step)) * DIP * striding - ((1 - Math.cos(stroke)) / 2) * STROKE_DIP * stroking;
      return bob;
    },
    /** Whether the body sprints, on foot or in the water. */
    get sprinting() {
      return sprinting;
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

    /** The cells the body stands in, as `overlaps` finds them: from the least corner up to, not including, the greatest. */
    get cells() {
      const [x, y, z] = position;
      return [Math.floor(x - RADIUS), Math.floor(y), Math.floor(z - RADIUS), Math.ceil(x + RADIUS), Math.ceil(y + tall), Math.ceil(z + RADIUS)] as const;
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
      // W tapped twice sprints
      clock += dt;
      const w = keys.has('KeyW');
      if (w && !wWas) {
        dashed = clock - tappedAt < TAPS;
        tappedAt = clock;
      }
      wWas = w;
      floor = flying ? floorOf(flightSpeed()) : Number.NEGATIVE_INFINITY;
      for (let left = Math.min(dt, 0.1); left > 1e-6; left -= STEP) {
        settle();
        step(Math.min(left, STEP));
      }
      dashed = false;
      rise *= Math.exp(-12 * dt);
      if (dt > 0) turning += (turned / dt - turning) * (1 - Math.exp(-8 * dt));
      turned = 0;
      look();
    },
  };
}

export type Player = ReturnType<typeof create>;
