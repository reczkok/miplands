import * as machines from '@typegpu/kit/machines';
import { Kind } from './cells.ts';
import type { World } from './player.ts';

/** What the Cinderknolls need of the world: its cells, to read and to blast. */
export interface Land extends World {
  get(x: number, y: number, z: number): number;
  set(x: number, y: number, z: number, kind: number): void;
}

/** Whom they stalk and shove. */
export interface Prey {
  readonly position: readonly number[];
  shove(x: number, z: number): void;
}

/** Seconds a waddle takes and how far it goes, wandering and stalking, in cells. */
const WALK = { wander: [1.1, 1.8], stalk: [0.6, 1.4] } as const;
/** Legs' steps a cell, and how far from its feet a body keeps from a wall, in cells. */
const STEPS = 1.7;
const GIRTH = 0.38;
const FUSE = 1.8;
const SIGHT = 8;
const BLAST = 2;
/** Seconds to dig up out of the ground and to dig back in. */
const EMERGE = 1.6;
const BURROW = 1.3;
/** Seconds a popped one takes to crumble, and how far from the player one may roam. */
const CRUMBLE = 0.7;
const ROAM = 64;
/** How fast a body turns to its heading, and its head to what it looks at, per second. */
const TURN = 9;
const LOOK = 7;

/**
 * Where an actor is and how it holds itself, for its body to draw: its feet, the way it faces and
 * where it looks, and the parts of its motion, each from 0 at rest.
 */
export interface Actor {
  x: number;
  y: number;
  z: number;
  /** The way it faces, as `atan2(z, x)`, and the way it turns to. */
  heading: number;
  angle: number;
  /** Where its head looks, against the body: turned left of it and raised, in radians. */
  look: number;
  nod: number;
  /** Squashed down or stretched up: below 0 crouching, above stretching. */
  stretch: number;
  /** How far its legs have walked, in steps, and how hard they swing. */
  stride: number;
  swing: number;
  /** How far under the ground it sinks, from 0 standing to 1 buried. */
  sunk: number;
  /** How much it swells as its fuse burns, how hard it shakes, and how far it has crumbled. */
  swell: number;
  shake: number;
  crumble: number;
  /** Its core's light: 0 asleep by day, about 1 awake at night, flaring as its fuse burns. */
  glow: number;
  /** Where a waddle or a knock leaves from and ends. */
  from: number[];
  to: number[];
  /** Where it means to look, in the world, while it looks around. */
  gaze: number;
}

const wrap = (angle: number) => Math.atan2(Math.sin(angle), Math.cos(angle));
const ease = (t: number) => t * t * (3 - 2 * t);

/**
 * Creates the Cinderknolls, each a state machine. By day they sleep where they stand; at dusk they
 * wake, look around and waddle about. One that sees the player startles, then stalks them, and
 * beside them crouches and swells as a fuse burns in it: it bursts unless the player backs away.
 * A burst takes the soft cells around it and shoves the player. Two hits crumble one. They dig up
 * out of the ground to appear and dig back in to leave, so none comes or goes from nowhere.
 */
export function create(
  world: Land,
  prey: Prey,
  count: number,
  /** Called where an actor bursts, or crumbles under a second hit. */
  flare: (x: number, y: number, z: number, burst: boolean) => void = () => {},
  random = Math.random,
  /** Called where an actor throws up earth as it digs out or in. */
  stir: (x: number, y: number, z: number) => void = () => {},
) {
  const actors: Actor[] = Array.from({ length: count }, () => {
    const angle = random() * 6.28;
    return {
      x: 0,
      y: 0,
      z: 0,
      heading: angle,
      angle,
      look: 0,
      nod: 0,
      stretch: 0,
      stride: 0,
      swing: 0,
      sunk: 0,
      swell: 0,
      shake: 0,
      crumble: 0,
      glow: 0,
      from: [0, 0, 0],
      to: [0, 0, 0],
      gaze: 0,
    };
  });
  let night = false;
  let bursts = 0;
  let clock = 0;

  const away = (i: number) =>
    Math.hypot(
      actors[i]!.x - prey.position[0]!,
      actors[i]!.y - prey.position[1]!,
      actors[i]!.z - prey.position[2]!,
    );
  const towardsPrey = (i: number) => Math.atan2(prey.position[2]! - actors[i]!.z, prey.position[0]! - actors[i]!.x);

  /** The height of the first open cell at or under `y` in a column, where a body can stand. */
  function floorAt(x: number, y: number, z: number) {
    let top = Math.floor(y) + 2;
    while (top > 0 && !world.solid(Math.floor(x), top - 1, Math.floor(z))) top--;
    return top;
  }
  const stands = (x: number, y: number, z: number) =>
    !world.wet(x, y + 0.1, z) && !world.solid(Math.floor(x), y, Math.floor(z));
  /** Where a body can stand with room around it for its girth, or undefined. */
  function room(x: number, y: number, z: number) {
    const floor = floorAt(x, y, z);
    if (floor > y + 1 || floor < y - 2 || !stands(x, floor, z)) return undefined;
    for (const [dx, dz] of [[GIRTH, GIRTH], [GIRTH, -GIRTH], [-GIRTH, GIRTH], [-GIRTH, -GIRTH]] as const) {
      if (world.solid(Math.floor(x + dx), floor, Math.floor(z + dz))) return undefined;
    }
    return floor;
  }

  /** Holds an actor in place: it lands where it stands. */
  function hold(i: number) {
    const actor = actors[i]!;
    actor.from = [actor.x, actor.y, actor.z];
    actor.to = [actor.x, floorAt(actor.x, actor.y, actor.z), actor.z];
  }

  /**
   * Aims a waddle along the actor's heading, or the nearest way round, as far as the ground lets it
   * go a step at a time: up a cell at most, down two.
   */
  function walk(i: number, turn: number, stalking = false) {
    const actor = actors[i]!;
    const reach = (stalking ? WALK.stalk : WALK.wander)[1];
    actor.angle = stalking ? towardsPrey(i) : actor.angle + turn;
    actor.from = [actor.x, actor.y, actor.z];
    actor.to = [actor.x, actor.y, actor.z];
    for (const side of [0, 1, -1, 2, -2]) {
      const angle = actor.angle + (side * Math.PI) / 4;
      let [x, y, z] = [actor.x, actor.y, actor.z];
      for (let step = 1; step <= 4; step++) {
        const [nx, nz] = [actor.x + (Math.cos(angle) * reach * step) / 4, actor.z + (Math.sin(angle) * reach * step) / 4];
        const floor = room(nx, y, nz);
        if (floor === undefined) break;
        [x, y, z] = [nx, floor, nz];
      }
      if (Math.hypot(x - actor.x, z - actor.z) < reach * 0.5) continue;
      actor.to = [x, y, z];
      actor.angle = angle;
      return;
    }
  }

  function burst(i: number) {
    const actor = actors[i]!;
    bursts++;
    flare(actor.x, actor.to[1]! + 0.4, actor.z, true);
    for (let x = Math.floor(actor.x - BLAST); x <= actor.x + BLAST; x++) {
      for (let y = Math.floor(actor.y - BLAST); y <= actor.y + BLAST; y++) {
        for (let z = Math.floor(actor.z - BLAST); z <= actor.z + BLAST; z++) {
          const near = Math.hypot(x + 0.5 - actor.x, y + 0.5 - actor.y, z + 0.5 - actor.z) <= BLAST;
          const kind = world.get(x, y, z);
          if (near && kind !== Kind.air && kind !== Kind.stone) world.set(x, y, z, Kind.air);
        }
      }
    }
    if (away(i) < 5) {
      const dx = prey.position[0]! - actor.x;
      const dz = prey.position[2]! - actor.z;
      const length = Math.max(0.1, Math.hypot(dx, dz));
      prey.shove((dx / length) * 9, (dz / length) * 9);
    }
  }

  /** Picks dry ground 12 to 24 cells from the player for an actor to dig up out of. */
  function emerge(i: number) {
    const actor = actors[i]!;
    for (let n = 0; n < 64; n++) {
      const angle = random() * Math.PI * 2;
      const reach = 12 + random() * 12;
      const x = Math.floor(prey.position[0]! + Math.cos(angle) * reach) + 0.5;
      const z = Math.floor(prey.position[2]! + Math.sin(angle) * reach) + 0.5;
      const y = floorAt(x, prey.position[1]! + 12, z);
      if (!stands(x, y, z) || world.solid(Math.floor(x), y + 1, Math.floor(z))) continue;
      Object.assign(actor, { x, y, z, sunk: 1, crumble: 0, swell: 0 });
      break;
    }
    actor.heading = actor.angle = towardsPrey(i) + (random() - 0.5) * 2;
    hold(i);
    stir(actor.x, actor.y, actor.z);
  }

  const day = { to: 'doze', on: 'day' } as const;
  const hit = { to: 'stunned', on: 'hit' } as const;
  const far = { to: 'burrow', on: 'far' } as const;
  const near = { to: 'fuse', when: (i: number) => away(i) < 2.5 } as const;
  const notice = { to: 'notice', when: (i: number) => away(i) < SIGHT } as const;
  const wander = [
    { to: 'walk', after: 1.1, chance: 0.5 },
    { to: 'left', after: 1.1, chance: 0.25 },
    { to: 'right', after: 1.1 },
  ] as const;
  const arrived = [day, hit, far, notice, { to: 'idle', after: WALK.wander[0] }] as const;
  const Knoll = machines.define('Cinderknoll', {
    events: ['day', 'dusk', 'hit', 'far'],
    states: {
      rest: { enter: hold, next: [hit, far, { to: 'wake', on: 'dusk' }] },
      wake: { enter: hold, next: [day, hit, far, { to: 'idle', after: 1 }] },
      idle: { enter: hold, next: [day, hit, far, notice, ...wander] },
      walk: { enter: (i) => walk(i, 0), next: arrived },
      left: { enter: (i) => walk(i, -1.2), next: arrived },
      right: { enter: (i) => walk(i, 1.2), next: arrived },
      notice: {
        enter: (i) => {
          hold(i);
          actors[i]!.angle = towardsPrey(i);
        },
        next: [day, hit, { to: 'stalk', after: 0.7 }],
      },
      stalk: {
        enter: (i) => walk(i, 0, true),
        next: [
          day,
          hit,
          far,
          near,
          { to: 'idle', when: (i) => away(i) > SIGHT + 2 },
          { to: 'stalkPause', after: WALK.stalk[0] },
        ],
      },
      stalkPause: { enter: hold, next: [day, hit, near, { to: 'stalk', after: 0.2 }] },
      fuse: {
        enter: (i) => {
          hold(i);
          actors[i]!.angle = towardsPrey(i);
        },
        next: [day, hit, { to: 'fizzle', when: (i) => away(i) > 4 }, { to: 'burst', after: FUSE }],
      },
      fizzle: { enter: hold, next: [day, hit, { to: 'stalk', after: 0.8 }] },
      // `hit` sets where the knock carries it
      stunned: {
        next: [
          { to: 'popped', on: 'hit' },
          day,
          { to: 'stalk', after: 1, when: () => night },
          { to: 'doze', after: 1 },
        ],
      },
      burst: { enter: burst, next: [{ to: 'gone', after: 0.18 }] },
      popped: {
        enter: (i) => flare(actors[i]!.x, actors[i]!.to[1]! + 0.4, actors[i]!.z, false),
        next: [{ to: 'gone', after: CRUMBLE }],
      },
      doze: { enter: hold, next: [hit, far, { to: 'wake', on: 'dusk' }, { to: 'rest', after: 1.2 }] },
      burrow: {
        enter: (i) => {
          hold(i);
          stir(actors[i]!.x, actors[i]!.y, actors[i]!.z);
        },
        next: [{ to: 'gone', after: BURROW }],
      },
      gone: { next: [{ to: 'emerge', after: 8 }] },
      emerge: {
        enter: emerge,
        next: [
          { to: 'idle', after: EMERGE, when: () => night },
          { to: 'rest', after: EMERGE },
        ],
      },
    },
  });
  const runner = machines.run(Knoll, { count, random });
  // A machine drops an event sent before its first step
  runner.step(0);

  const stalking = (state: number) => state === Knoll.stalk;
  const walking = (state: number) => state === Knoll.walk || state === Knoll.left || state === Knoll.right || stalking(state);
  const shown = (i: number) => {
    const state = runner.state(i);
    return state !== Knoll.gone && state !== Knoll.burst;
  };
  /** Whether one can be struck: standing, not digging, crumbling or bursting. */
  const solid = (i: number) => {
    const state = runner.state(i);
    return shown(i) && state !== Knoll.popped && state !== Knoll.emerge && state !== Knoll.burrow;
  };

  /** Moves an actor's feet and holds its body as its state and the time in it say. */
  function pose(i: number, dt: number) {
    const actor = actors[i]!;
    const state = runner.state(i);
    const since = runner.since(i);
    const rate = (per: number) => 1 - Math.exp(-per * dt);
    let stretch = 0;
    let swing = 0;
    let look = 0;
    let nod = 0;
    let glow = night ? 0.5 : 0.06;
    let shake = 0;
    let swell = 0;
    let sunk = 0;

    if (walking(state)) {
      // A waddle: the feet glide over the ground, climbing a cell with a heave, the legs stepping
      // in diagonal pairs and the body rolling from side to side
      const t = Math.min(1, since / (stalking(state) ? WALK.stalk : WALK.wander)[0]);
      const along = ease(t);
      const [x, z] = [actor.x, actor.z];
      actor.x = actor.from[0]! + (actor.to[0]! - actor.from[0]!) * along;
      actor.z = actor.from[2]! + (actor.to[2]! - actor.from[2]!) * along;
      const moved = Math.hypot(actor.x - x, actor.z - z);
      const ground = floorAt(actor.x, actor.y + 0.5, actor.z);
      actor.y += (ground - actor.y) * rate(ground > actor.y ? 14 : 9);
      actor.stride += moved * STEPS;
      swing = Math.min(1, moved / Math.max(dt, 1e-3) / 1.2);
      stretch = Math.abs(Math.sin(actor.stride * Math.PI)) * 0.08 * swing + Math.max(0, ground - actor.y) * 0.3;
      nod = Math.sin(actor.stride * Math.PI * 2) * 0.05 * swing;
    } else {
      // Standing: the feet settle onto the ground under them, never jumping to it; one moved by hand
      // stands where it was put
      if (Math.abs(actor.to[0]! - actor.x) + Math.abs(actor.to[2]! - actor.z) > 2.5) hold(i);
      actor.x += (actor.to[0]! - actor.x) * rate(12);
      actor.y += (actor.to[1]! - actor.y) * rate(12);
      actor.z += (actor.to[2]! - actor.z) * rate(12);
    }

    if (state === Knoll.rest || state === Knoll.doze) {
      // Asleep: low and still but for its breath, head down, its core out
      const settling = state === Knoll.doze ? ease(Math.min(1, since / 1.2)) : 1;
      stretch = -0.35 * settling + Math.sin(clock * 1.3 + i) * 0.04;
      nod = -0.3 * settling;
      glow = 0.02 + (1 - settling) * (night ? 0.7 : 0.1);
    } else if (state === Knoll.wake) {
      const t = Math.min(1, since);
      stretch = -0.35 * (1 - t) + Math.sin(t * Math.PI) * 0.35;
      nod = -0.3 * (1 - t) + Math.sin(t * Math.PI * 2) * 0.15;
      glow *= ease(t);
    } else if (state === Knoll.idle || state === Knoll.stalkPause) {
      // Looking around: the head turns to a new spot now and then
      if (Math.floor(clock * 0.9 + i * 0.37) !== Math.floor((clock - dt) * 0.9 + i * 0.37)) actor.gaze = (random() - 0.5) * 2.2;
      look = state === Knoll.idle ? actor.gaze : 0;
      stretch = Math.sin(clock * 2.1 + i) * 0.05;
    } else if (state === Knoll.notice) {
      // Startled: a jolt up, the head snapping to the player, a hop in place
      const t = Math.min(1, since / 0.7);
      actor.y = actor.to[1]! + Math.sin(Math.min(1, t * 2) * Math.PI) * 0.35;
      stretch = t < 0.5 ? Math.sin(t * 2 * Math.PI) * 0.5 : -Math.sin((t - 0.5) * 2 * Math.PI) * 0.3;
      nod = 0.35 * (1 - t);
      glow *= 1.4;
    } else if (state === Knoll.fuse) {
      // The fuse: it squats, swells and shakes, its core flaring faster as it burns down
      const burnt = Math.min(1, since / FUSE);
      stretch = -0.3 - burnt * 0.2;
      swell = burnt * burnt * 0.35;
      shake = burnt * burnt * 0.06;
      nod = 0.2;
      glow = 1.4 + burnt * 2.5 + Math.sin(burnt * burnt * 70) * (0.6 + burnt * 1.5);
    } else if (state === Knoll.fizzle) {
      const t = Math.min(1, since / 0.8);
      swell = 0.2 * (1 - t);
      shake = 0.03 * (1 - t);
      glow *= 1 + 2 * (1 - t);
    } else if (state === Knoll.stunned) {
      // Knocked back a cell, sliding there, then wobbling
      const t = Math.min(1, since / 0.3);
      const along = 1 - (1 - t) * (1 - t);
      actor.x = actor.from[0]! + (actor.to[0]! - actor.from[0]!) * along;
      actor.y = actor.from[1]! + (actor.to[1]! - actor.from[1]!) * along + Math.sin(t * Math.PI) * 0.2;
      actor.z = actor.from[2]! + (actor.to[2]! - actor.from[2]!) * along;
      shake = 0.05 * Math.max(0, 1 - since);
      stretch = -0.3 * Math.max(0, 1 - since * 1.5);
      glow *= 0.5;
    } else if (state === Knoll.burst) {
      swell = 0.5;
      glow = 7;
    } else if (state === Knoll.popped) {
      actor.crumble = Math.min(1, since / CRUMBLE);
      glow *= 1 - actor.crumble;
    } else if (state === Knoll.emerge) {
      // Digging up: it rises out of the earth with a shudder, waking as it comes
      const t = Math.min(1, since / EMERGE);
      sunk = 1 - ease(t);
      shake = 0.04 * (1 - t);
      stretch = Math.sin(t * Math.PI) * 0.25;
      glow *= ease(t);
      if (Math.floor(since * 6) !== Math.floor((since - dt) * 6) && t < 0.8) stir(actor.x, actor.y, actor.z);
    } else if (state === Knoll.burrow) {
      const t = Math.min(1, since / BURROW);
      sunk = ease(t);
      shake = 0.04 * t;
      stretch = -0.3 * Math.sin(t * Math.PI);
      glow *= 1 - t;
      if (Math.floor(since * 6) !== Math.floor((since - dt) * 6) && t < 0.8) stir(actor.x, actor.y, actor.z);
    } else if (state === Knoll.gone) {
      sunk = 1;
      glow = 0;
    }

    // Toward the player once it has seen them; otherwise along its way
    const watching = state === Knoll.notice || state === Knoll.stalk || state === Knoll.stalkPause || state === Knoll.fuse;
    if (watching) look = wrap(towardsPrey(i) - actor.heading);
    actor.heading = wrap(actor.heading + wrap(actor.angle - actor.heading) * rate(TURN));
    actor.look += (Math.max(-1.1, Math.min(1.1, look)) - actor.look) * rate(LOOK);
    actor.nod += (nod - actor.nod) * rate(LOOK);
    actor.stretch += (stretch - actor.stretch) * rate(walking(state) || state === Knoll.notice ? 30 : 8);
    actor.swing += (swing - actor.swing) * rate(20);
    actor.swell = swell;
    actor.shake = shake;
    actor.sunk = sunk;
    if (state !== Knoll.popped) actor.crumble = 0;
    actor.glow += (glow - actor.glow) * rate(state === Knoll.fuse || state === Knoll.burst ? 40 : 3);
  }

  return {
    actors,
    Knoll,
    runner,
    shown,
    get bursts() {
      return bursts;
    },

    /** How lit an actor's core is: out asleep, low awake, flaring as its fuse burns. */
    glow(i: number) {
      return actors[i]!.glow;
    },

    /** Has each actor dig up around the player, once the land there is known. */
    scatter() {
      for (let i = 0; i < count; i++) {
        emerge(i);
        actors[i]!.sunk = 0;
      }
    },

    /** Tells every actor that night has come or gone. */
    daylight(dark: boolean) {
      if (dark === night) return;
      night = dark;
      for (let i = 0; i < count; i++) (dark ? runner.send.dusk : runner.send.day)(i);
    },

    /** The actor a ray from `eye` along `direction` meets within `reach`, or -1. */
    aimed(eye: readonly number[], direction: readonly number[], reach: number) {
      let found = -1;
      let nearest = reach;
      for (let i = 0; i < count; i++) {
        if (!solid(i)) continue;
        const actor = actors[i]!;
        const centre = [actor.x, actor.y + 0.6, actor.z];
        const half = [0.65, 0.6, 0.65];
        let enters = 0;
        let leaves = nearest;
        for (let axis = 0; axis < 3; axis++) {
          const a = (centre[axis]! - half[axis]! - eye[axis]!) / direction[axis]!;
          const b = (centre[axis]! + half[axis]! - eye[axis]!) / direction[axis]!;
          enters = Math.max(enters, Math.min(a, b));
          leaves = Math.min(leaves, Math.max(a, b));
        }
        if (enters <= leaves) {
          found = i;
          nearest = enters;
        }
      }
      return found;
    },

    /** Strikes an actor, knocking it a cell back from the player. */
    hit(i: number) {
      runner.send.hit(i);
      const actor = actors[i]!;
      const dx = actor.x - prey.position[0]!;
      const dz = actor.z - prey.position[2]!;
      const length = Math.max(0.1, Math.hypot(dx, dz));
      const [x, z] = [actor.x + dx / length, actor.z + dz / length];
      const y = room(x, actor.y, z);
      actor.from = [actor.x, actor.y, actor.z];
      actor.to = y === undefined ? [actor.x, actor.y, actor.z] : [x, y, z];
    },

    update(dt: number) {
      clock += dt;
      for (let i = 0; i < count; i++) if (away(i) > ROAM && solid(i)) runner.send.far(i);
      runner.step(dt);
      for (let i = 0; i < count; i++) pose(i, dt);
    },
  };
}

export type Creatures = ReturnType<typeof create>;
