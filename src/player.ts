import { type Class, type Input, type Mode, type Response, type Told, transition } from './modes.ts';

/**
 * What a body needs to know of the world: which cells are filled, the water holding a point, and
 * how hard warm air rises at a point, which lifts open wings.
 */
export interface World {
  solid(x: number, y: number, z: number): boolean;
  /**
   * The surface of the water interval holding a point: its top's height, `null` where the point
   * is dry, and `undefined` where nothing answers yet, which the body takes as its last answer.
   */
  water(x: number, y: number, z: number): number | null | undefined;
  /** How fast the air rises at a point, in cells a second. */
  updraft?(x: number, y: number, z: number): number;
  /**
   * The height of the land, its trees or the sea under a point, as far as it is known, or
   * undefined where nothing is: fast flight keeps over it.
   */
  surface?(x: number, z: number): number | undefined;
  /** Whether a cell holds what fast flight cannot pass: the land and what was built, not its trees. Default `solid`. */
  firm?(x: number, y: number, z: number): boolean;
  /** The top of a column's highest filled cell, past which nothing roofs it; unbounded where not given. */
  roof?(x: number, z: number): number | undefined;
  /**
   * How fast the water runs in a point's interval, in cells a second: along x, down as a fall pours
   * onto it (0 or less), and along z; undefined where it lies still or is not known.
   */
  current?(x: number, y: number, z: number): readonly [number, number, number] | undefined;
}

/** Why a body's contact or mode changed. */
export type Cause = 'jump' | 'haul' | 'edge' | 'shove' | 'waded' | 'contact' | 'tap' | 'view' | 'toggle' | 'arrived';

/**
 * A change the body told of, at the played time it happened. `at` is where: the feet over the
 * blocking face for `landed`, the water's top for `enteredWater` and `leftWater`, the feet for
 * the rest.
 */
export interface Event {
  told: Told;
  time: number;
  at: [number, number, number];
  from: Mode;
  to: Mode;
  cause: Cause;
  /** How fast the body met what it told of: down into the floor it landed on or the water it entered. */
  speed: number;
  /** For `landed`, how fast the body went level as it met the floor. */
  slide: number;
  /** For `landed` and `tookOff`, the cell the feet stood on. */
  cell: [number, number, number];
  /** For `freed`, how far the body was lifted. */
  lifted: number;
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
/** The farthest fast flight looks ahead, in cells. */
const SIGHT = 1024;
/** Flight climbs and dives up to `CLIMB` times faster the longer it is held, fully after `RAMP` seconds. */
const CLIMB = 4;
/** The highest the eye may fly or glide, well under the high cloud. */
const CEILING = 4000;
const RAMP = 2;
const JUMP = 7;
const GRAVITY = 20;
/** A tap opens the wings while the body falls faster than this, in cells a second. */
const OPENS = 3;
/** The share of its course a body keeps on its feet as it lands on open wings, and in the water as it dives in on them. */
const SLIDES = 0.5;
/** How fast a blast throws a body up, in cells a second. */
const THROWN = 5;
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

const bits = new Float64Array(1);
const word = new BigInt64Array(bits.buffer);
/** The next number past `x` towards +∞ when `up`, else towards -∞. */
function nudge(x: number, up: boolean) {
  if (x === 0) return up ? Number.MIN_VALUE : -Number.MIN_VALUE;
  bits[0] = x;
  word[0]! += x > 0 === up ? 1n : -1n;
  return bits[0];
}
/** The largest `p` with `p + reach <= face` in floating point: a side `reach` past `p` that stops at `face`. */
export function below(face: number, reach: number) {
  let p = face - reach;
  while (p + reach > face) p = nudge(p, false);
  while (nudge(p, true) + reach <= face) p = nudge(p, true);
  return p;
}
/** The smallest `p` with `p - reach >= face` in floating point. */
export function above(face: number, reach: number) {
  let p = face + reach;
  while (p - reach < face) p = nudge(p, true);
  while (nudge(p, false) - reach >= face) p = nudge(p, false);
  return p;
}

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
  /** What drives the body, as the machine in modes.ts moves it. */
  let mode: Mode = 'air';
  /**
   * What the body touches, measured: whether its last sweep met a floor under the feet moving
   * down and a wall on a side; the top of the water interval holding the feet as last answered,
   * `null` while dry, how deep it stands over them, and whether that answer is held from before
   * because the world has none at the feet now.
   */
  /**
   * What the body touches: a floor or wall the last sweep met, how deep the water holding the feet
   * stands, its top and whether the world holds that answer from before; at a floor, how fast the
   * body met it down and level and the cell it met; and the top of the water it was last in.
   */
  const contact = {
    floor: false,
    wall: false,
    depth: 0,
    top: null as number | null,
    held: false,
    impact: 0,
    slide: 0,
    cell: [0, 0, 0] as [number, number, number],
    surface: 0,
  };
  /** Whether the body hauled itself out at a bank this substep. */
  let hauled = false;
  /** What the body told since the last update, and what that update published; their records are reused. */
  const pending: Event[] = [];
  const published: Event[] = [];
  const spare: Event[] = [];
  /** The played time now, as the substeps reach it. */
  let now = 0;
  const can = {
    /** Space jumps. */
    get jump() {
      return mode === 'foot';
    },
    /** A tap opens the wings: the body falls faster than they open at. */
    get wings() {
      return mode === 'air' && rising < -OPENS;
    },
    /** A tap folds the wings. */
    get fold() {
      return mode === 'glide';
    },
    /** Shift tucks the wings into a stoop. */
    get tuck() {
      return mode === 'glide';
    },
    /** Space lifts the body in the water. */
    get lift() {
      return mode === 'swim';
    },
    /** Space climbs and Shift descends in flight. */
    get climb() {
      return mode === 'fly';
    },
    get descend() {
      return mode === 'fly';
    },
  };
  /** How fast the body rises on foot, in the air and in the water, and the drift it keeps along x and z. */
  let rising = 0;
  let pushX = 0;
  let pushZ = 0;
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
  /** Seconds in the water, which time the bob. */
  let afloat = 0;
  /** The body's course while it glides or flies, in cells a second. */
  const velocity: [number, number, number] = [0, 0, 0];
  const move: [number, number, number] = [0, 0, 0];
  const piece: [number, number, number] = [0, 0, 0];
  const course: [number, number, number] = [0, 0, 0];
  let spaceWas = false;
  /** The way the keys and stick push the body this substep, a course a view opens the wings on, and a blast's shove. */
  let alongX = 0;
  let alongZ = 0;
  const opened: [number, number, number] = [0, 0, 0];
  const shoved: [number, number] = [0, 0];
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
  /** What fast flight cannot pass: it passes through trees. */
  const firm = world.firm ?? world.solid;
  /** The speed flight is held to, in cells a second. */
  const flightSpeed = () => FLY * 2 ** paced * (FASTER.some(pressed) ? FAST : 1);
  /** How fully flight at a speed keeps over the land, from 0 to 1. */
  const skimming = (speed: number) => Math.min(1, Math.max(0, (speed - SKIMS[0]) / (SKIMS[1] - SKIMS[0])));

  /**
   * The body's box is half-open, `[x - RADIUS, x + RADIUS) × [y, y + tall) × [z - RADIUS, z + RADIUS)`:
   * it holds the cells from the floor of its least side up to, not including, the ceiling of its
   * greatest, so a body at a face does not hold the cell past it. These are how far each axis'
   * sides lie under and over the position.
   */
  const under = (axis: number) => (axis === 1 ? 0 : RADIUS);
  const over = (axis: number, height = tall) => (axis === 1 ? height : RADIUS);
  const least = (axis: number) => Math.floor(position[axis]! - under(axis));
  const most = (axis: number, height = tall) => Math.ceil(position[axis]! + over(axis, height)) - 1;

  /** Whether the body, `height` tall, holds a cell `occupied` fills. */
  function blocked(occupied: World['solid'], height = tall) {
    for (let x = least(0); x <= most(0); x++) {
      for (let y = least(1); y <= most(1, height); y++) {
        for (let z = least(2); z <= most(2); z++) if (occupied(x, y, z)) return true;
      }
    }
    return false;
  }

  /**
   * Whether `occupied` fills a cell of the slab at `index` along `axis`, across the cells the body
   * holds on the other two; a floor's is kept as the cell the feet stand on.
   */
  function slab(axis: number, index: number, occupied: World['solid']) {
    const a = axis === 0 ? 1 : 0;
    const b = axis === 2 ? 1 : 2;
    const cell = [0, 0, 0];
    cell[axis] = index;
    for (let i = least(a); i <= most(a); i++) {
      for (let j = least(b); j <= most(b); j++) {
        cell[a] = i;
        cell[b] = j;
        if (!occupied(cell[0]!, cell[1]!, cell[2]!)) continue;
        if (axis === 1 && index < position[1]!) contact.cell.splice(0, 3, cell[0]!, cell[1]!, cell[2]!);
        return true;
      }
    }
    return false;
  }

  /** Takes what the sweep by `move` met: a wall on a side, a floor under a fall, and at a floor how fast the body came down onto it and went level. */
  function met(stopped: number, fromX: number, fromZ: number, dt: number) {
    contact.wall = (stopped & 0b101) !== 0;
    contact.floor = (stopped & 0b010) !== 0 && move[1] < 0;
    if (!contact.floor) return;
    contact.impact = -move[1] / dt;
    contact.slide = Math.hypot(position[0] - fromX, position[2] - fromZ) / dt;
  }

  /**
   * Moves the body `distance` along `axis`, testing each slab of cells it enters on the way, so it
   * passes nothing however far it goes; at the first slab `occupied` fills it stops against that
   * slab's face. Says whether it stopped.
   */
  function sweep(axis: number, distance: number, occupied: World['solid']) {
    const from = position[axis]!;
    if (distance > 0) {
      const last = Math.ceil(from + distance + over(axis)) - 1;
      for (let index = Math.ceil(from + over(axis)); index <= last; index++) {
        if (!slab(axis, index, occupied)) continue;
        position[axis] = Math.max(from, below(index, over(axis)));
        return true;
      }
    } else if (distance < 0) {
      const last = Math.floor(from + distance - under(axis));
      for (let index = Math.floor(from - under(axis)) - 1; index >= last; index--) {
        if (!slab(axis, index, occupied)) continue;
        position[axis] = Math.min(from, above(index + 1, under(axis)));
        return true;
      }
    }
    position[axis] = from + distance;
    return false;
  }

  /** The class of what the body touches now, as the table reads it. */
  const classOf = (): Class => (contact.depth > CHEST ? 'deep' : contact.floor ? 'floor' : 'free');

  /** Moves the machine on: the one row the mode, the contact and `input` pick, its response carried out and its mode taken. */
  function advance(input: Input, lifted = 0) {
    const row = transition({ mode, class: classOf(), input, falling: rising < -OPENS });
    // How fast the body goes down before the response changes it
    const down = Math.max(0, mode === 'glide' || mode === 'fly' ? -velocity[1] : -rising);
    respond(row.response);
    if (row.told) tell(row.told, mode, row.next, causeOf(row.told, row.response, input), down, lifted);
    mode = row.next;
    return row;
  }

  function causeOf(told: Told, response: Response, input: Input): Cause {
    if (response === 'jump') return 'jump';
    switch (input) {
      case 'shove':
        return 'shove';
      case 'tap':
        if (told !== 'leftWater' && told !== 'landed') return 'tap';
        break;
      case 'wings':
        return 'view';
      case 'fly':
        return 'toggle';
      case 'freed':
        return 'arrived';
    }
    if (told === 'leftWater') return hauled ? 'haul' : 'waded';
    if (told === 'tookOff') return 'edge';
    return 'contact';
  }

  function tell(told: Told, from: Mode, to: Mode, cause: Cause, down: number, lifted: number) {
    const event = spare.pop() ?? { told, time: 0, at: [0, 0, 0], from, to, cause, speed: 0, slide: 0, cell: [0, 0, 0], lifted: 0 };
    event.told = told;
    event.time = now;
    event.from = from;
    event.to = to;
    event.cause = cause;
    event.at[0] = position[0];
    event.at[1] = told === 'enteredWater' ? (contact.top ?? position[1]) : told === 'leftWater' ? contact.surface : position[1];
    event.at[2] = position[2];
    event.speed = told === 'landed' ? contact.impact : told === 'enteredWater' ? down : 0;
    event.slide = told === 'landed' ? contact.slide : 0;
    event.cell[0] = contact.cell[0];
    event.cell[1] = contact.cell[1];
    event.cell[2] = contact.cell[2];
    event.lifted = lifted;
    pending.push(event);
  }

  function respond(response: Response) {
    switch (response) {
      case 'none':
        return;
      case 'jump':
        rising = JUMP * (1 + surge * SPRING);
        return;
      case 'softEntry':
        rising = Math.max(rising, -JUMP);
        return;
      case 'diveIn':
        // Into the water on wings: the fall softened as any entry's, and half the course carried in
        rising = Math.max(velocity[1], -JUMP);
        pushX = velocity[0] * SLIDES;
        pushZ = velocity[2] * SLIDES;
        return;
      case 'openWings': {
        // Open in a fall, the wings take the way the body drifted and the keys push it, at least `OPENING`, along the view
        const [dx, , dz] = facing(yaw, 0, direction);
        const ahead = Math.max(OPENING, Math.hypot(pushX + alongX * WALK, pushZ + alongZ * WALK));
        velocity.splice(0, 3, dx * ahead, rising, dz * ahead);
        sprinting = false;
        return;
      }
      case 'closeWings':
        // Closed wings keep the course as a fall and a drift
        rising = velocity[1];
        pushX = velocity[0];
        pushZ = velocity[2];
        return;
      case 'course':
        velocity.splice(0, 3, ...opened);
        sprinting = false;
        return;
      case 'slide':
        // The landing carries on as a slide
        rising = 0;
        pushX = velocity[0] * SLIDES;
        pushZ = velocity[2] * SLIDES;
        return;
      case 'flightOn':
      case 'flightOff':
        rising = 0;
        velocity.fill(0);
        wanted.fill(0);
        sprinting = false;
        return;
      case 'shove':
        pushX = shoved[0];
        pushZ = shoved[1];
        rising = THROWN;
        return;
      case 'freed':
        rising = 0;
        velocity[1] = Math.max(0, velocity[1]);
        return;
    }
  }

  /**
   * A body a solid came round, as an undone dig or a slab set or adopted: lifted to the lowest
   * pose over its feet where it stands clear across its columns at its height now, which the
   * open sky above always holds. Slow flight is left to pass out of the solid freely. Says
   * whether it was lifted.
   */
  function freeFrom(occupied: World['solid']) {
    if (!blocked(occupied)) return false;
    // Nothing is filled over the highest top of the body's columns
    let over = Number.NEGATIVE_INFINITY;
    for (let x = least(0); x <= most(0); x++) {
      for (let z = least(2); z <= most(2); z++) over = Math.max(over, world.roof?.(x, z) ?? Number.POSITIVE_INFINITY);
    }
    const from = position[1];
    let y = Math.floor(from) + 1;
    for (position[1] = y; y < over && blocked(occupied); ) position[1] = ++y;
    // What held the pose under it is a floor
    contact.floor = true;
    contact.wall = false;
    contact.impact = contact.slide = 0;
    classify();
    advance('freed', position[1] - from);
    return true;
  }

  /** Reads the water interval holding the feet where the body is now; with no answer, the last one holds, its top where it was. */
  function classify() {
    const [x, y, z] = position;
    const top = world.water(x, y, z);
    contact.held = top === undefined;
    if (top !== undefined) contact.top = top;
    contact.depth = contact.top === null ? 0 : Math.max(0, contact.top - y);
    if (contact.depth > 0) contact.surface = contact.top!;
  }

  function step(dt: number) {
    hauled = false;
    surge *= Math.exp(-dt / FADES);
    if (mode !== 'glide') tuck = carried = 0;
    const forward = Math.max(-1, Math.min(1, held('KeyW') - held('KeyS') + stick[1]));
    const right = Math.max(-1, Math.min(1, held('KeyD') - held('KeyA') + stick[0]));
    const thumbed = !keys.has('KeyW') && stick[1] > 0;
    const reach = Math.hypot(stick[0], stick[1]);
    if (forward > 0 && (dashed || TUCKED.some(pressed) || (thumbed && reach >= RIM && stick[1] > reach / 2))) sprinting = true;
    if (forward <= 0 || (thumbed && reach < LETGO) || mode === 'fly' || mode === 'glide') sprinting = false;
    // W follows the view, D steps to its right; a sprint in the water swims along the view, its
    // level share ahead
    const ahead = forward * (mode === 'swim' && sprinting ? Math.cos(pitch) : 1);
    alongX = right * Math.cos(yaw) - ahead * Math.sin(yaw);
    alongZ = -right * Math.sin(yaw) - ahead * Math.cos(yaw);
    // Space held, or just pressed: in a fall it opens the wings, and again closes them
    const space = keys.has('Space');
    const tapped = space && !spaceWas;
    spaceWas = space;
    advance(tapped ? 'tap' : space ? 'space' : 'none');

    if (mode === 'fly') {
      const scale = Math.max(1, Math.hypot(forward, right));
      fly(dt, alongX / scale, alongZ / scale);
      rising = 0;
    } else if (mode === 'glide') {
      tuck += ((TUCKED.some(pressed) ? 1 : 0) - tuck) * (1 - Math.exp(-dt / TUCKS));
      carried = Math.max(tuck, carried * Math.exp(-dt / CARRIES));
      glide(dt);
    } else walk(dt, forward, right, space);
    // What the sweep met and the water where it ended move the machine on
    classify();
    advance('none');
  }

  /** One step on foot, in the air or in the water: a walk, a jump's fall, a swim or a haul out at a bank. */
  function walk(dt: number, forward: number, right: number, space: boolean) {
    const swimming = mode === 'swim';
    const depth = contact.depth;
    const pace = swimming ? SWIM * (sprinting ? STROKE : 1) : WALK * (sprinting ? RUN : 1);
    const speed = (pace * (1 + surge * SPRINT)) / Math.max(1, Math.hypot(forward, right));
    const flow = depth > 0 ? world.current?.(...position) : undefined;
    const grip = flow ? saturate(depth / FLOAT) : 0;
    const pushing = forward !== 0 || right !== 0;
    // Space on the bottom pushes off it
    if (swimming && contact.floor && space) rising = JUMP * (1 + surge * SPRING);
    hauled = depth > 0 && depth < EYE && contact.wall && pushing;
    if (hauled) {
      // At a bank, the eye out of the water: the body hauls itself out
      rising = Math.max(rising, HAUL);
    } else if (swimming) {
      afloat += dt;
      const under = depth > HEIGHT + 0.25;
      let towards = under ? SINK : PULL * (depth - FLOAT - BOB * Math.sin((afloat * Math.PI * 2) / BOBS));
      // Forward swims along the view, a sprint level under the water too, and against a wall up it;
      // a sprint at the surface stays afloat until the view tips
      const along = forward * Math.sin(pitch) * (sprinting ? speed : SWIM);
      const afloatAhead = sprinting && !under && Math.abs(pitch) < LEVELS;
      if ((Math.abs(along) > 0.3 && !afloatAhead) || (sprinting && under)) towards = along;
      if (space || (contact.wall && pushing)) towards = UP;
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
    met(stopped, fromX, fromZ, dt);
    // A sprint ends at a wall: when the body went less than half as far along its way as it meant to
    const meant = move[0] * alongX + move[2] * alongZ;
    if (meant > 0 && (position[0] - fromX) * alongX + (position[2] - fromZ) * alongZ < meant / 2) sprinting = false;
    if (stopped & 0b010) rising = 0;
    // The bob follows the steps on the ground, and the strokes under the water
    const walked = Math.hypot(position[0] - fromX, position[2] - fromZ);
    const onFoot = contact.floor && !swimming;
    const sunk = swimming && depth > EYE + 0.3 && pushing;
    strides += onFoot ? walked / (STRIDE * (sprinting ? SPRINT_STRIDE : 1)) : 0;
    strokes += sunk ? dt / (sprinting ? STROKES_SPRINT : STROKES) : 0;
    const eased = 1 - Math.exp(-BOBS_AT * dt);
    striding += ((onFoot ? Math.min(1, walked / dt / WALK) * (sprinting ? SPRINT_BOB : 1) : 0) - striding) * eased;
    stroking += ((sunk ? (sprinting ? 1 : 0.6) : 0) - stroking) * eased;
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
    const occupied = fast ? firm : world.solid;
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
    if (lift > move[1] && !roofed(floor, occupied)) move[1] = lift;
    contact.floor = contact.wall = false;
    if (blocked(occupied)) for (let axis = 0; axis < 3; axis++) position[axis]! += move[axis]!;
    else {
      const hop = fast ? HOP : 0;
      const pieces = Math.ceil(Math.max(Math.abs(move[0]), Math.abs(move[1]), Math.abs(move[2])));
      for (let axis = 0; axis < 3; axis++) piece[axis] = move[axis]! / Math.max(1, pieces);
      for (let n = 0; n < pieces; n++) {
        const stopped = travel(piece, occupied, hop);
        contact.floor ||= (stopped & 0b010) !== 0 && piece[1]! < 0;
        contact.wall ||= (stopped & 0b101) !== 0;
        for (let axis = 0; axis < 3; axis++) if (stopped & (1 << axis)) velocity[axis] = piece[axis] = 0;
      }
    }
    position[1] = Math.min(position[1], CEILING);
  }

  /** Whether a filled cell lies over the body, under `height`: under a roof flight keeps no height over the land. */
  function roofed(height: number, occupied: World['solid']) {
    const x = Math.floor(position[0]);
    const y = Math.floor(position[1]);
    const z = Math.floor(position[2]);
    const top = Math.min(height, world.roof?.(x, z) ?? height);
    for (let over = y + 1; over < top; over++) if (occupied(x, over, z)) return true;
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
    if (mode === 'glide' || mode === 'fly') {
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
      if (!blocked(world.solid, HEIGHT)) {
        tall = HEIGHT;
        rise = lying + LOW_EYE - feet - EYE;
        return;
      }
    }
    position[1] = lying;
  }

  /**
   * Sweeps the body by `move` through what `occupied` fills, axis by axis, up to what it meets, or
   * on a side across it up to `hop` cells higher. Returns one bit for each axis it met on.
   */
  function travel(move: number[], occupied: World['solid'] = world.solid, hop = 0) {
    let stopped = 0;
    for (let axis = 0; axis < 3; axis++) {
      const from = position[axis]!;
      if (!sweep(axis, move[axis]!, occupied)) continue;
      if (axis !== 1 && hop > 0) {
        const stop = position[axis]!;
        position[axis] = from + move[axis]!;
        if (hopped(hop, occupied)) continue;
        position[axis] = stop;
      }
      stopped |= 1 << axis;
    }
    return stopped;
  }

  /** Lifts the body onto the top of the cell it meets, or up to `hop` cells, where there it is clear; says whether it is. */
  function hopped(hop: number, occupied: World['solid']) {
    const from = position[1];
    for (let up = 1; up <= hop; up++) {
      position[1] = Math.floor(from) + up;
      if (!blocked(occupied)) return true;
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
    const [fromX, , fromZ] = position;
    const stopped = travel(move);
    met(stopped, fromX, fromZ, dt);
    for (let axis = 0; axis < 3; axis++) if (stopped & (1 << axis)) velocity[axis] = 0;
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
    /** What drives the body: on foot, in the air, in the water, on open wings or in flight. */
    get mode() {
      return mode;
    },
    get flying() {
      return mode === 'fly';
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
      return mode === 'glide';
    },
    /**
     * What the body told of in the last update, in order, and what it told as it was called before
     * that update: read after an update, let go at the next.
     */
    get events(): readonly Readonly<Event>[] {
      return published;
    },
    /** What the body may do now, as its mode and fall allow. */
    can,
    /** How fast the body went level over the floor at its last step, in cells a second; 0 off a floor. */
    get slide() {
      return mode === 'foot' ? contact.slide : 0;
    },
    /** Whether the body stood on the ground at its last step. */
    get grounded() {
      return mode === 'foot';
    },
    /** Whether the body swam at its last step. */
    get swimming() {
      return mode === 'swim';
    },
    /** How deep the water holding the feet stands over them, in cells; 0 where they are dry. */
    get depth() {
      return contact.depth;
    },
    /**
     * The view's bob, for the camera alone, in cells: to the view's right and up. The body and its
     * aim stay where they are.
     */
    get bob(): readonly [number, number] {
      if (mode === 'fly' || mode === 'glide') return bob.fill(0);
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
      if (mode !== 'glide') return;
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
      opened.splice(0, 3, ...course);
      advance('wings');
    },

    /** Starts flight, or ends it in the mode what the body touches calls for. */
    toggleFlying() {
      advance('fly');
    },

    /** Throws the body sideways at a speed, and up: off its floor on foot; wings and flight never feel it. */
    shove(x: number, z: number) {
      shoved.splice(0, 2, x, z);
      advance('shove');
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
      now = clock - dt;
      const w = keys.has('KeyW');
      if (w && !wWas) {
        dashed = clock - tappedAt < TAPS;
        tappedAt = clock;
      }
      wWas = w;
      floor = mode === 'fly' ? floorOf(flightSpeed()) : Number.NEGATIVE_INFINITY;
      // The water may have changed since the last frame read it, and a solid may have come round the body as it stands for its mode
      settle();
      classify();
      const fast = mode === 'fly' && skimming(flightSpeed()) > 0;
      if (mode !== 'fly' || fast) freeFrom(fast ? firm : world.solid);
      for (let left = dt; left > 1e-6; left -= STEP) {
        now = clock - left + Math.min(left, STEP);
        settle();
        step(Math.min(left, STEP));
      }
      // What was told since the last update is published, and what that update published is let go
      for (const event of published) spare.push(event);
      published.length = 0;
      for (const event of pending) published.push(event);
      pending.length = 0;
      dashed = false;
      rise *= Math.exp(-12 * dt);
      if (dt > 0) turning += (turned / dt - turning) * (1 - Math.exp(-8 * dt));
      turned = 0;
      look();
    },
  };
}

export type Player = ReturnType<typeof create>;
