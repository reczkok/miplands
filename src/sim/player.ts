import { aimAlong, blocked, facing, least, most, rayScratch, travel } from './collision.ts';
import { type Class, type Input, type Mode, type Response, type Told, transition } from './modes.ts';

export { above, aimAlong, below, facing, type Target } from './collision.ts';

export interface World {
  solid(x: number, y: number, z: number): boolean;
  /** Surface height in the interval containing the point. null means dry, undefined keeps the last reading */
  water(x: number, y: number, z: number): number | null | undefined;
  /** Vertical air speed in cells per second */
  updraft?(x: number, y: number, z: number): number;
  /** Known top of land, trees or sea for flight clearance */
  surface?(x: number, z: number): number | undefined;
  /** Fast-flight obstacles exclude generated trees. Defaults to solid */
  firm?(x: number, y: number, z: number): boolean;
  /** Upper bound for overhead collision checks */
  roof?(x: number, z: number): number | undefined;
  /** Current velocity in cells per second. Falling water has a negative y component */
  current?(x: number, y: number, z: number): readonly [number, number, number] | undefined;
}

export type Cause = 'jump' | 'haul' | 'edge' | 'shove' | 'waded' | 'contact' | 'tap' | 'view' | 'toggle' | 'arrived';

/** at is the water surface on entry or exit, otherwise the player's feet */
export interface Event {
  told: Told;
  time: number;
  at: [number, number, number];
  from: Mode;
  to: Mode;
  cause: Cause;

  /** Downward impact speed on landing or water entry */
  speed: number;
  /** Horizontal speed on landing */
  slide: number;
  /** Floor cell on landing or takeoff */
  cell: [number, number, number];
  /** Vertical displacement when freed */
  lifted: number;
}

const REACH = 6;
export const RADIUS = 0.28;
export const HEIGHT = 1.75;
export const EYE = 1.6;
/** Prone height and eye position in flight */
const LOW = 0.6;
const LOW_EYE = LOW / 2;

const STEP = 1 / 120;
const GRAVITY = 20;
const JUMP = 7;
const THROWN = 5;

const WALK = 4.5;
const SWIM = 2;
const RUN = 2.2;
const STROKE = 4;
const TAPS = 0.3;
const RIM = 0.95;
const LETGO = 0.8;
/** Surface sprint stays level within this pitch angle, in radians */
const LEVELS = 0.3;

/** Current drift scales with immersion and caps at CARRIED cells per second */
const CARRIED = 5;
const CARRIES_AT = 3;
/** Depths are measured from the feet. HAUL clears a one-cell bank when the eyes break the surface */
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

/** Camera bob follows distance walked on land and stroke time underwater */
const DIP = 0.07;
const SWAY = 0.035;
const STRIDE = 1.6;
const SPRINT_BOB = 1.4;
const SPRINT_STRIDE = 1.6;
const STROKES = 1.3;
const STROKES_SPRINT = 0.8;
const STROKE_DIP = 0.06;
const BOBS_AT = 8;

/** Each pace doubles flight speed from FLY cells per second at pace zero */
const FLY = 58;
export const PACES = [-3, 5] as const;
const FAST = 5;
const FASTER = ['AltLeft', 'AltRight'];
const EASE = 0.1;

/** Between the two skim speeds, increase clearance to CLEAR cells. Look ahead along the flight path */
const SKIMS = [60, 180] as const;
const CLEAR = 2;
const COLUMN = 4;
const AHEAD = 0.5;
const SLOPE = 0.6;
const HOP = 2;
const SIGHT = 1024;
/** Vertical flight reaches the full climb multiplier after RAMP seconds */
const CLIMB = 4;
const RAMP = 2;
const CEILING = 4000;

/** Minimum downward speed for opening the wings, in cells per second */
const OPENS = 3;
/** Fraction of glide velocity carried into a landing or water entry */
const SLIDES = 0.5;

/** Turn rate falls below stall speed. Above it, a level or descending glide can maintain cruise speed */
const TURN = 2.4;
export const STALL = 8;
const DIVE = 30;
const CRUISE = { speed: 50, push: 40 };
const DRAG = 0.01;
const DRAG_SQUARED = 0.0005;
const TOP = [140, 230] as const;
const OVER = 1.5;

/** A tuck reduces drag and turning authority. Reduced drag decays gradually after the wings reopen */
const TUCKED = ['ShiftLeft', 'ShiftRight'];
const TUCKS = 0.15;
const TUCK_TURN = 1 / 3;
const TUCK_DRAG = 1 / 3;
const CARRIES = 3;

const FLARES = 0.18;
const FLARE_BRAKE = 0.45;
const FLARE_LIFT = 6.5;
const AIR_DRAG = 0.25;
/** Minimum forward speed on opening the wings */
const OPENING = 9;

/** A wisp adds forward glide speed or boosts running and jumping until the surge decays */
const KICK = 14;
const PUSH = 34;
const SPRINT = 1.1;
const SPRING = 0.45;
const FADES = 0.8;

const saturate = (x: number) => Math.min(1, Math.max(0, x));

/** Equal slider intervals select whole paces */
export const paceAt = (share: number) =>
  PACES[0] + Math.min(PACES[1] - PACES[0], Math.max(0, Math.floor(share * (PACES[1] - PACES[0] + 1))));

export const paceWords = (pace: number) => (pace < 0 ? `1/${2 ** -pace}×` : `${2 ** pace}×`);

/** Position is the point between the feet */
export function create(world: World) {
  const position: [number, number, number] = [0, 0, 0];
  const direction: [number, number, number] = [0, 0, 0];
  const eye: [number, number, number] = [0, 0, 0];
  const aimRay = rayScratch();
  const keys = new Set<string>();
  /** Stick input adds rightward and forward motion to keyboard input */
  const stick: [number, number] = [0, 0];
  const aim = { x: 0, y: 0, z: 0, nx: 0, ny: 0, nz: 0, found: false };
  let yaw = 0;
  let pitch = 0;

  let mode: Mode = 'air';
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
  let hauled = false;

  const pending: Event[] = [];
  const published: Event[] = [];
  const spare: Event[] = [];
  let now = 0;

  let rising = 0;
  let pushX = 0;
  let pushZ = 0;

  let sprinting = false;
  let clock = 0;
  let tappedAt = Number.NEGATIVE_INFINITY;
  let wWas = false;
  let dashed = false;

  let strides = 0;
  let striding = 0;
  let strokes = 0;
  let stroking = 0;
  const bob: [number, number] = [0, 0];
  let afloat = 0;

  const velocity: [number, number, number] = [0, 0, 0];
  const move: [number, number, number] = [0, 0, 0];
  const piece: [number, number, number] = [0, 0, 0];
  const course: [number, number, number] = [0, 0, 0];
  let spaceWas = false;
  let alongX = 0;
  let alongZ = 0;
  const opened: [number, number, number] = [0, 0, 0];
  const shoved: [number, number] = [0, 0];

  let turning = 0;
  let turned = 0;

  const body = { position, radius: RADIUS, height: HEIGHT, cell: contact.cell };
  let rise = 0;
  let surge = 0;

  let tuck = 0;
  let carried = 0;
  let flare = 0;
  let folded = false;
  let foldedCarry = 0;

  /** Uninterrupted climb or dive time as a fraction of RAMP */
  let climbing = 0;
  let paced = 0;
  const wanted: [number, number, number] = [0, 0, 0];
  let pace = 0;
  let floor = Number.NEGATIVE_INFINITY;

  const held = (code: string) => Number(keys.has(code));
  const pressed = (code: string) => keys.has(code);
  const firm = world.firm ?? world.solid;
  const flightSpeed = () => FLY * 2 ** paced * (FASTER.some(pressed) ? FAST : 1);
  const skimming = (speed: number) => Math.min(1, Math.max(0, (speed - SKIMS[0]) / (SKIMS[1] - SKIMS[0])));

  const can = {
    get jump() {
      return mode === 'foot';
    },
    get wings() {
      return mode === 'air' && rising < -OPENS;
    },
    get fold() {
      return mode === 'glide';
    },
    get tuck() {
      return mode === 'glide';
    },
    get lift() {
      return mode === 'swim';
    },
    get climb() {
      return mode === 'fly';
    },
    get descend() {
      return mode === 'fly';
    },
  };
  function met(stopped: number, fromX: number, fromZ: number, dt: number) {
    contact.wall = (stopped & 0b101) !== 0;
    contact.floor = (stopped & 0b010) !== 0 && move[1] < 0;
    if (!contact.floor) return;
    contact.impact = -move[1] / dt;
    contact.slide = Math.hypot(position[0] - fromX, position[2] - fromZ) / dt;
  }

  const classOf = (): Class => (contact.depth > CHEST ? 'deep' : contact.floor ? 'floor' : 'free');

  function advance(input: Input, lifted = 0) {
    const row = transition({ mode, class: classOf(), input, falling: rising < -OPENS });
    // Capture impact speed before the transition changes velocity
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
        rising = Math.max(velocity[1], -JUMP);
        pushX = velocity[0] * SLIDES;
        pushZ = velocity[2] * SLIDES;
        return;
      case 'openWings': {
        // A pull-out turns part of the fall speed into forward speed
        const [dx, , dz] = facing(yaw, 0, direction);
        const horiz = Math.hypot(pushX + alongX * WALK, pushZ + alongZ * WALK);
        const drop = Math.max(0, -rising - (folded ? 6 : 14));
        const pullout = drop > 0 ? saturate((pitch + 0.35) / 0.9) : 0;
        const ahead = Math.max(OPENING, horiz + drop * 0.55 * pullout);
        const nextRising = rising * (1 - 0.5 * pullout);
        velocity.splice(0, 3, dx * ahead, nextRising, dz * ahead);

        if (folded || drop > 0) carried = Math.max(carried, foldedCarry, saturate(drop / 45));
        folded = false;
        foldedCarry = 0;
        sprinting = false;
        return;
      }
      case 'closeWings':
        rising = velocity[1];
        pushX = velocity[0];
        pushZ = velocity[2];
        folded = true;
        foldedCarry = Math.max(tuck, carried);
        return;
      case 'course':
        velocity.splice(0, 3, ...opened);
        sprinting = false;
        return;
      case 'slide':
        rising = 0;
        pushX = velocity[0] * SLIDES;
        pushZ = velocity[2] * SLIDES;
        return;
      case 'flightOn':
        rising = 0;
        folded = false;
        foldedCarry = 0;
        velocity.fill(0);
        wanted.fill(0);
        sprinting = false;
        return;
      case 'flightOff': {
        // Keep enough drift and fall speed to open the wings on the next tap
        const horiz = mode === 'air' ? Math.hypot(velocity[0], velocity[2]) : 0;
        if (horiz > 4) {
          const kept = Math.min(32, horiz * 0.35) / horiz;
          pushX = velocity[0] * kept;
          pushZ = velocity[2] * kept;
          rising = -(OPENS + 0.25);
          folded = true;
        } else {
          rising = 0;
          folded = false;
        }
        foldedCarry = 0;
        velocity.fill(0);
        wanted.fill(0);
        sprinting = false;
        return;
      }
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

  /** New terrain or an undo can place solid cells around a stationary player */
  function freeFrom(occupied: World['solid']) {
    if (!blocked(body, occupied)) return false;
    let over = Number.NEGATIVE_INFINITY;
    for (let x = least(body, 0); x <= most(body, 0); x++) {
      for (let z = least(body, 2); z <= most(body, 2); z++) over = Math.max(over, world.roof?.(x, z) ?? Number.POSITIVE_INFINITY);
    }
    const from = position[1];
    let y = Math.floor(from) + 1;
    for (position[1] = y; y < over && blocked(body, occupied);) position[1] = ++y;
    contact.floor = true;
    contact.wall = false;
    contact.impact = contact.slide = 0;
    classify();
    advance('freed', position[1] - from);
    return true;
  }

  /** Keep the last surface height while the new water reading is pending */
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
    if (mode !== 'glide') {
      tuck = carried = flare = 0;
      if (mode !== 'air') {
        folded = false;
        foldedCarry = 0;
      }
    }

    const forward = Math.max(-1, Math.min(1, held('KeyW') - held('KeyS') + stick[1]));
    const right = Math.max(-1, Math.min(1, held('KeyD') - held('KeyA') + stick[0]));
    const thumbed = !keys.has('KeyW') && stick[1] > 0;
    const reach = Math.hypot(stick[0], stick[1]);
    if (forward > 0 && (dashed || TUCKED.some(pressed) || (thumbed && reach >= RIM && stick[1] > reach / 2))) sprinting = true;
    if (forward <= 0 || (thumbed && reach < LETGO) || mode === 'fly' || mode === 'glide') sprinting = false;
    const ahead = forward * (mode === 'swim' && sprinting ? Math.cos(pitch) : 1);
    alongX = right * Math.cos(yaw) - ahead * Math.sin(yaw);
    alongZ = -right * Math.sin(yaw) - ahead * Math.cos(yaw);

    const space = keys.has('Space');
    const tapped = space && !spaceWas;
    spaceWas = space;
    advance(tapped ? 'tap' : space ? 'space' : 'none');

    if (mode === 'fly') {
      const scale = Math.max(1, Math.hypot(forward, right));
      fly(dt, alongX / scale, alongZ / scale);
      rising = 0;
    } else if (mode === 'glide') {
      const tucking = TUCKED.some(pressed);
      tuck += ((tucking ? 1 : 0) - tuck) * (1 - Math.exp(-dt / TUCKS));
      carried = Math.max(tuck, carried * Math.exp(-dt / CARRIES));
      const flaring = !tucking && forward < -0.25 ? 1 : 0;
      flare += (flaring - flare) * (1 - Math.exp(-dt / FLARES));
      glide(dt);
    } else walk(dt, forward, right, space);

    classify();
    advance('none');
  }

  function walk(dt: number, forward: number, right: number, space: boolean) {
    const swimming = mode === 'swim';
    const depth = contact.depth;
    const pace = swimming ? SWIM * (sprinting ? STROKE : 1) : WALK * (sprinting ? RUN : 1);
    const speed = (pace * (1 + surge * SPRINT)) / Math.max(1, Math.hypot(forward, right));
    const flow = depth > 0 ? world.current?.(...position) : undefined;
    const grip = flow ? saturate(depth / FLOAT) : 0;
    const pushing = forward !== 0 || right !== 0;
    if (swimming && contact.floor && space) rising = JUMP * (1 + surge * SPRING);
    hauled = depth > 0 && depth < EYE && contact.wall && pushing;
    if (hauled) {
      rising = Math.max(rising, HAUL);
    } else if (swimming) {
      afloat += dt;
      const under = depth > HEIGHT + 0.25;
      let towards = under ? SINK : PULL * (depth - FLOAT - BOB * Math.sin((afloat * Math.PI * 2) / BOBS));
      const along = forward * Math.sin(pitch) * (sprinting ? speed : SWIM);
      const afloatAhead = sprinting && !under && Math.abs(pitch) < LEVELS;
      if ((Math.abs(along) > 0.3 && !afloatAhead) || (sprinting && under)) towards = along;
      if (space || (contact.wall && pushing)) towards = UP;
      towards += (flow?.[1] ?? 0) * grip;
      rising += (Math.min(towards, sprinting ? Math.max(UP, speed) : UP) - rising) * (1 - Math.exp(-SETTLE * dt));
      // Ease into the surface from below
      rising = Math.min(rising, PULL * (depth - LIFTED));
    } else {
      afloat = 0;
      rising -= GRAVITY * dt;
    }
    if (flow) {
      const fast = Math.hypot(flow[0], flow[2]);
      const kept = grip * Math.min(1, CARRIED / Math.max(fast, 1e-6));
      const eased = 1 - Math.exp(-CARRIES_AT * dt);
      pushX += (flow[0] * kept - pushX) * eased;
      pushZ += (flow[2] * kept - pushZ) * eased;
    } else {
      const damp = Math.exp(-(mode === 'air' && folded ? AIR_DRAG : 5) * dt);
      pushX *= damp;
      pushZ *= damp;
    }

    move[0] = (pushX + alongX * speed) * dt;
    move[1] = rising * dt;
    move[2] = (pushZ + alongZ * speed) * dt;
    const [fromX, , fromZ] = position;
    const stopped = travel(body, move, world.solid);
    met(stopped, fromX, fromZ, dt);
    // Cancel a sprint when a wall blocks over half the intended forward motion
    const meant = move[0] * alongX + move[2] * alongZ;
    if (meant > 0 && (position[0] - fromX) * alongX + (position[2] - fromZ) * alongZ < meant / 2) sprinting = false;
    if (stopped & 0b010) rising = 0;
    const walked = Math.hypot(position[0] - fromX, position[2] - fromZ);
    const onFoot = contact.floor && !swimming;
    const sunk = swimming && depth > EYE + 0.3 && pushing;
    strides += onFoot ? walked / (STRIDE * (sprinting ? SPRINT_STRIDE : 1)) : 0;
    strokes += sunk ? dt / (sprinting ? STROKES_SPRINT : STROKES) : 0;
    const eased = 1 - Math.exp(-BOBS_AT * dt);
    striding += ((onFoot ? Math.min(1, walked / dt / WALK) * (sprinting ? SPRINT_BOB : 1) : 0) - striding) * eased;
    stroking += ((sunk ? (sprinting ? 1 : 0.6) : 0) - stroking) * eased;
  }

  /** Sweep fast flight in cell-sized steps to detect obstacles along the whole path */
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
    if (blocked(body, occupied)) for (let axis = 0; axis < 3; axis++) position[axis]! += move[axis]!;
    else {
      const hop = fast ? HOP : 0;
      const pieces = Math.ceil(Math.max(Math.abs(move[0]), Math.abs(move[1]), Math.abs(move[2])));
      for (let axis = 0; axis < 3; axis++) piece[axis] = move[axis]! / Math.max(1, pieces);
      for (let n = 0; n < pieces; n++) {
        const stopped = travel(body, piece, occupied, hop);
        contact.floor ||= (stopped & 0b010) !== 0 && piece[1]! < 0;
        contact.wall ||= (stopped & 0b101) !== 0;
        for (let axis = 0; axis < 3; axis++) if (stopped & (1 << axis)) velocity[axis] = piece[axis] = 0;
      }
    }
    position[1] = Math.min(position[1], CEILING);
  }

  /** Overhead obstacles disable automatic terrain clearance */
  function roofed(height: number, occupied: World['solid']) {
    const x = Math.floor(position[0]);
    const y = Math.floor(position[1]);
    const z = Math.floor(position[2]);
    const top = Math.min(height, world.roof?.(x, z) ?? height);
    for (let over = y + 1; over < top; over++) if (occupied(x, over, z)) return true;
    return false;
  }

  /** Interpolate between column centres for smooth flight clearance */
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

  /** Reduce the clearance required by distant terrain according to the slope the player can climb */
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

  const eyeHeight = () => (body.height === HEIGHT ? EYE : LOW_EYE) + rise;

  /** Keep the eye steady when lying down. When standing, try preserving eye height first, then foot position */
  function settle() {
    if (mode === 'glide' || mode === 'fly') {
      if (body.height === HEIGHT) {
        body.height = LOW;
        position[1] += EYE - LOW_EYE;
      }
      return;
    }
    if (body.height === HEIGHT) return;
    const lying = position[1];
    for (const feet of [lying + LOW_EYE - EYE, lying]) {
      position[1] = feet;
      if (!blocked(body, world.solid, HEIGHT)) {
        body.height = HEIGHT;
        rise = lying + LOW_EYE - feet - EYE;
        return;
      }
    }
    position[1] = lying;
  }

  function glide(dt: number) {
    velocity[1] -= GRAVITY * dt;
    const want = facing(yaw, pitch, direction);
    let speed = Math.hypot(velocity[0], velocity[1], velocity[2]);
    if (speed > 1e-4) {
      for (let axis = 0; axis < 3; axis++) course[axis] = velocity[axis]! / speed;
      const dive = DIVE * Math.max(0, -course[1]);
      const cruise =
        speed < STALL ? 0 : CRUISE.push * (1 - flare) * saturate((CRUISE.speed - speed) / 10) * saturate(1 - 100 * Math.max(0, course[1]));
      for (let axis = 0; axis < 3; axis++) velocity[axis]! += course[axis]! * (dive + cruise) * dt;
    }

    for (let axis = 0; axis < 3; axis++) velocity[axis]! += want[axis]! * PUSH * surge * dt;
    speed = Math.hypot(velocity[0], velocity[1], velocity[2]);
    if (speed > 1e-4) {
      for (let axis = 0; axis < 3; axis++) course[axis] = velocity[axis]! / speed;
      const cos = Math.max(-1, Math.min(1, course[0]! * want[0] + course[1]! * want[1] + course[2]! * want[2]));
      const apart = Math.acos(cos);
      // Low speed limits turning. Reopening from a stoop briefly helps pull up
      const authority = Math.min(1, (speed / STALL) ** 2);
      const snapOut = 1 + 0.35 * carried * (1 - tuck) * saturate((want[1] - 0.22) * 3);
      const turn = Math.min(apart, TURN * (1 - (1 - TUCK_TURN) * tuck) * snapOut * authority * dt);
      if (apart > 1e-5) {
        // Rotate toward the view in the plane of the two directions, preserving speed
        const sin = Math.sin(apart);
        const a = Math.sin(apart - turn) / sin;
        const b = Math.sin(turn) / sin;
        for (let axis = 0; axis < 3; axis++) velocity[axis] = (course[axis]! * a + want[axis]! * b) * speed;
      }

      if (flare > 0.01) {
        velocity[1]! += flare * FLARE_LIFT * authority * dt;
      }

      let drag = DRAG * speed + DRAG_SQUARED * speed * speed;
      if (carried > 0) drag *= 1 - carried * (1 - TUCK_DRAG);
      if (flare > 0.01) drag += flare * FLARE_BRAKE * speed;
      drag += Math.max(0, speed - (TOP[0] + (TOP[1] - TOP[0]) * carried)) * OVER;
      const slowed = Math.max(0, speed - drag * dt) / speed;
      for (let axis = 0; axis < 3; axis++) velocity[axis]! *= slowed;
    }

    const lift = position[1] < CEILING ? (world.updraft?.(position[0], position[1], position[2]) ?? 0) : 0;
    move[0] = velocity[0] * dt;
    move[1] = (velocity[1] + lift) * dt;
    move[2] = velocity[2] * dt;
    const [fromX, , fromZ] = position;
    const stopped = travel(body, move, world.solid);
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
    get eyeHeight() {
      return eyeHeight();
    },
    get yaw() {
      return yaw;
    },
    get pitch() {
      return pitch;
    },
    get mode() {
      return mode;
    },
    get flying() {
      return mode === 'fly';
    },
    /** Target flight speed in cells per second */
    get speed() {
      return flightSpeed();
    },
    /** Base-two exponent of the target flight speed */
    get pace() {
      return paced;
    },
    setPace(pace: number) {
      paced = Math.min(Math.max(Math.round(pace), PACES[0]), PACES[1]);
    },
    get gliding() {
      return mode === 'glide';
    },
    /** Events since the preceding update, in order. The next update reuses their storage */
    get events(): readonly Readonly<Event>[] {
      return published;
    },
    can,
    /** Horizontal floor speed at the last step, zero off the floor */
    get slide() {
      return mode === 'foot' ? contact.slide : 0;
    },
    get grounded() {
      return mode === 'foot';
    },
    get swimming() {
      return mode === 'swim';
    },
    /** Water depth above the feet, in cells */
    get depth() {
      return contact.depth;
    },
    /** Camera offset to the right and up, in cells. Collision and aim use the unshifted position */
    get bob(): readonly [number, number] {
      if (mode === 'fly' || mode === 'glide') return bob.fill(0);
      const step = strides * Math.PI;
      const stroke = strokes * Math.PI * 2;
      bob[0] = Math.sin(step) * SWAY * striding + Math.sin(stroke) * SWAY * stroking;
      bob[1] = -Math.abs(Math.cos(step)) * DIP * striding - ((1 - Math.cos(stroke)) / 2) * STROKE_DIP * stroking;
      return bob;
    },
    get sprinting() {
      return sprinting;
    },
    /** Glide or flight velocity in cells per second */
    velocity,
    /** Smoothed camera turn rate in radians per second */
    get turning() {
      return turning;
    },
    get surge() {
      return surge;
    },
    get tuck() {
      return tuck;
    },
    get flare() {
      return flare;
    },

    /** A wisp boosts gliding, sprinting and jumping */
    boost(strength = 1) {
      surge = Math.max(surge, strength);
      if (mode !== 'glide') return;
      const want = facing(yaw, pitch, direction);
      for (let axis = 0; axis < 3; axis++) velocity[axis]! += want[axis]! * KICK * strength;
    },

    face(toYaw: number, toPitch: number) {
      yaw = toYaw;
      pitch = toPitch;
    },

    turn(dx: number, dy: number) {
      yaw -= dx * 0.002;
      turned -= dx * 0.002;
      pitch = Math.max(-1.55, Math.min(1.55, pitch - dy * 0.002));
    },

    /** Initial glide velocity in cells per second */
    openWings(course: readonly [number, number, number]) {
      opened.splice(0, 3, ...course);
      advance('wings');
    },

    toggleFlying() {
      advance('fly');
    },

    /** Blasts launch grounded bodies. Gliding and flying ignore the impulse */
    shove(x: number, z: number) {
      shoved.splice(0, 2, x, z);
      advance('shove');
    },

    /** Occupied cell bounds with an exclusive upper corner */
    get cells() {
      const [x, y, z] = position;
      return [
        Math.floor(x - RADIUS),
        Math.floor(y),
        Math.floor(z - RADIUS),
        Math.ceil(x + RADIUS),
        Math.ceil(y + body.height),
        Math.ceil(z + RADIUS),
      ] as const;
    },

    overlaps: (x: number, y: number, z: number) =>
      position[0] + RADIUS > x &&
      position[0] - RADIUS < x + 1 &&
      position[1] + body.height > y &&
      position[1] < y + 1 &&
      position[2] + RADIUS > z &&
      position[2] - RADIUS < z + 1,

    update(dt: number) {
      clock += dt;
      now = clock - dt;
      const w = keys.has('KeyW');
      if (w && !wWas) {
        dashed = clock - tappedAt < TAPS;
        tappedAt = clock;
      }
      wWas = w;
      floor = mode === 'fly' ? floorOf(flightSpeed()) : Number.NEGATIVE_INFINITY;

      // Recheck contacts before substeps because terrain and water can move around the player
      settle();
      classify();
      const fast = mode === 'fly' && skimming(flightSpeed()) > 0;
      if (mode !== 'fly' || fast) freeFrom(fast ? firm : world.solid);

      for (let left = dt; left > 1e-6; left -= STEP) {
        now = clock - left + Math.min(left, STEP);
        settle();
        step(Math.min(left, STEP));
      }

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
