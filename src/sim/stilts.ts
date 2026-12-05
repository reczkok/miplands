import * as machines from '@typegpu/kit/machines';
import type { Mat4 } from 'wgpu-matrix';
import type { Box } from '../world/bricks.ts';
import { LEVEL, SEA } from '../world/cells.ts';

/**
 * What the stilts read of the world: the land's top at a column, and the water over it where it
 * is known closely; the revision the land's reads are at, and how many times the water has been
 * read, which a square read from the water is read again after.
 */
export interface Shore {
  landAt(x: number, z: number): number | undefined;
  waterAt(x: number, z: number): number | undefined;
  revision(): number;
  readings(): number;
}

/**
 * A square as last read: its home or none, the water's reading it was read at if it read any
 * water, and the revision the land must reach before a square a change reached is read again.
 */
interface Square {
  key: string;
  x: number;
  z: number;
  home: Home | null;
  water: number | undefined;
  until: number | undefined;
}

/** One group at most to each square of land this many cells wide, the squares this far around the eye kept. */
const SQUARE = 160;
const AROUND = 3;
/** How finely a square is read for shallows, and the water a stilt stands in, at least and at most. */
const SAMPLE = 8;
const SHALLOW = [0.5, 2.05] as const;
/** Water it puts up with before it wades off to better: a stranded or swamped stilt moves. */
const BEARS = [0.25, 2.6] as const;
const MOST = 96;
/** Within this far of the eye a stilt's feet and bill leave rings on the water. */
const NEAR = 120;
const GAIT = {
  wade: { speed: 0.55, step: 0.55, turn: 0.8, feet: 1 },
  flee: { speed: 1.7, step: 0.3, turn: 2.4, feet: 2 },
} as const;
const STRIDE = 1.5;
/**
 * How fast a stilt takes up a new speed, turns for each radian it has left and takes up a new turn,
 * critically damped, and follows its bed and water, a second.
 */
const EASE = { speed: 3, turn: 3, spin: 12, bed: 6, water: 4 } as const;
/** The most a foot stands above or below its bed, and the least room left under the hips at a step's height. */
const REACH = 1.5;
const ROOM = 1.5;
/** How near the player comes before a stilt freezes, and how far it wades from home and flees. */
const SHY = 15;
const ROAM = 16;
const FLEE = [10, 22] as const;
/** The hips' height over the bed while standing. */
export const HIP = 3.75;
/** Where each foot rests from the body's middle, in a body facing +x: left back, left front, right back, right front, the order they step in. */
export const FEET = [
  [-0.55, 0.42],
  [0.6, 0.42],
  [-0.55, -0.42],
  [0.6, -0.42],
] as const;

interface Foot {
  x: number;
  y: number;
  z: number;
  /** Where a step left from and lands, and how far through it is, from 0; 1 or more on the ground. */
  from: number[];
  to: number[];
  t: number;
}

interface Home {
  x: number;
  z: number;
  members: number[];
  size: number;
  seat?: Seat;
}

type Seat = { x: number; z: number; heading: number };

/** A stilt: where it stands and how it holds itself, for its body to draw. */
export interface Stilt {
  home: Home | undefined;
  x: number;
  z: number;
  /** The bed under its feet, without the lifted one's arc, and the water's surface over it, both eased. */
  bed: number;
  water: number;
  /** How fast it walks now, in cells a second, and turns, in radians a second. */
  speed: number;
  spin: number;
  /** The way it faces, as `atan2(z, x)`, and where it is heading. */
  heading: number;
  to: number[];
  pace: keyof typeof GAIT;
  feet: Foot[];
  /** Its head lowered to the water from 0 to 1, raised in alarm from 0 to 1, and how far folded down for the night. */
  dip: number;
  alarm: number;
  fold: number;
  /** Where its head looks, against its heading, in radians. */
  look: number;
  gaze: number;
  /** Seconds it stands before it moves on, set as it stops. */
  lasts: number;
}

const wrap = (angle: number) => Math.atan2(Math.sin(angle), Math.cos(angle));
const ease = (t: number) => t * t * (3 - 2 * t);
const rate = (dt: number, per: number) => 1 - Math.exp(-per * dt);

/**
 * Creates the stilts: tall, slow waders on four long legs, a few to a group, each group at home in
 * the shallows of a square of land. They wade about, lower their heads to the water, freeze when
 * the player comes near and stride off through the water away from them, and fold down where they
 * stand for the night. A stilt whose water drains or deepens wades off to shallows nearby.
 */
export function create(
  shore: Shore,
  /** Called where a foot or a head meets the water, with the ring's size. */
  ripple: (x: number, y: number, z: number, size: number) => void = () => {},
  random = Math.random,
) {
  const stilts: Stilt[] = Array.from({ length: MOST }, () => ({
    home: undefined,
    x: 0,
    z: 0,
    bed: 0,
    water: 0,
    speed: 0,
    spin: 0,
    heading: 0,
    to: [0, 0],
    pace: 'wade' as const,
    feet: FEET.map(() => ({ x: 0, y: 0, z: 0, from: [0, 0, 0], to: [0, 0, 0], t: 1 })),
    dip: 0,
    alarm: 0,
    fold: 0,
    look: 0,
    gaze: 0,
    lasts: 4,
  }));
  /** The squares read so far by their key, each with its home in the shallows or none, and the stilts there. */
  const homes = new Map<string, Square>();
  const squares: { dx: number; dz: number; x: number; z: number; key: string }[] = [];
  for (let ring = 0; ring <= AROUND; ring++) {
    for (let dz = -ring; dz <= ring; dz++) {
      for (let dx = -ring; dx <= ring; dx++) {
        if (Math.max(Math.abs(dx), Math.abs(dz)) === ring) squares.push({ dx, dz, x: 0, z: 0, key: '' });
      }
    }
  }
  let lastX = NaN;
  let lastZ = NaN;
  const samples = SQUARE / SAMPLE;
  const wet = new Uint8Array(samples * samples);
  const eye = [0, 0, 0];
  let night = false;
  /** Whether a read since this was last cleared took the window's water. */
  let tookWater = false;

  /** Water over a column: as the window's water says, else as deep as the sea over the land; undefined unknown. */
  function depthAt(x: number, z: number) {
    const water = shore.waterAt(x, z);
    tookWater ||= water !== undefined;
    if (water !== undefined) return water;
    const land = shore.landAt(x, z);
    return land === undefined ? undefined : LEVEL - land;
  }
  const shallow = (x: number, z: number) => {
    const depth = depthAt(x, z);
    return depth !== undefined && depth >= SHALLOW[0] && depth <= SHALLOW[1];
  };
  const bedAt = (x: number, z: number) => shore.landAt(x, z) ?? SEA - 2;
  const away = (i: number) => Math.hypot(stilts[i]!.x - eye[0]!, stilts[i]!.z - eye[2]!);

  /**
   * Shallows within `[least, most]` cells of a point, or undefined. When `fleeing`, away from the
   * player or along the shallows, so long as it ends further from them.
   */
  function spot(x: number, z: number, least: number, most: number, fleeing = false) {
    const from = Math.atan2(z - eye[2]!, x - eye[0]!);
    const now = Math.hypot(x - eye[0]!, z - eye[2]!);
    for (let n = 0; n < 32; n++) {
      const angle = fleeing ? from + (random() - 0.5) * 4.4 : random() * Math.PI * 2;
      const reach = least + random() * (most - least);
      const [sx, sz] = [x + Math.cos(angle) * reach, z + Math.sin(angle) * reach];
      if (fleeing && Math.hypot(sx - eye[0]!, sz - eye[2]!) < now + least * 0.6) continue;
      if (shallow(sx, sz)) return [sx, sz];
    }
    return undefined;
  }

  /**
   * Reads a square for its home: the sample of shallows with the most shallows about it, and as
   * many stilts as there is water for. Undefined while some of the land is not known yet.
   */
  function read(sx: number, sz: number) {
    wet.fill(0);
    tookWater = false;
    let count = 0;
    for (let j = 0; j < samples; j++) {
      const z = sz * SQUARE + (j + 0.5) * SAMPLE;
      for (let k = 0; k < samples; k++) {
        const x = sx * SQUARE + (k + 0.5) * SAMPLE;
        const depth = depthAt(x, z);
        if (depth === undefined) return undefined;
        if (depth >= SHALLOW[0] && depth <= SHALLOW[1]) {
          wet[j * samples + k] = 1;
          count++;
        }
      }
    }
    if (count < 3) return null;
    let best = -1;
    let bestX = 0;
    let bestZ = 0;
    for (let j = 0; j < samples; j++) {
      for (let k = 0; k < samples; k++) {
        if (!wet[j * samples + k]) continue;
        let about = 0;
        for (let dj = -2; dj <= 2; dj++) for (let dk = -2; dk <= 2; dk++) if (k + dk >= 0 && k + dk < samples) about += wet[(j + dj) * samples + k + dk] ?? 0;
        if (about > best) {
          best = about;
          bestX = k;
          bestZ = j;
        }
      }
    }
    const size = 2 + Number(count > 14) + Number(count > 40);
    return { x: sx * SQUARE + (bestX + 0.5) * SAMPLE, z: sz * SQUARE + (bestZ + 0.5) * SAMPLE, size };
  }

  /** A stilt may appear past its freeze distance when its whole body is outside the view. */
  function unseen(stilt: Stilt, view: Mat4) {
    const { x, z, bed, water } = stilt;
    if (Math.hypot(x - eye[0]!, z - eye[2]!) <= SHY) return false;
    // Enclose the planted legs and the head, upright or folded, in any heading.
    const bottom = bed - 3;
    const top = Math.max(bed + 7, water + 2);
    const halfWidth = 4;
    const y = (bottom + top) / 2;
    const halfHeight = (top - bottom) / 2;
    // Clip-space bounds are -w <= x,y <= w and 0 <= z <= w, also with reverse Z.
    const outside = (row: number, sign: number, w: number) => {
      const a = w * view[3]! + sign * view[row]!;
      const b = w * view[7]! + sign * view[row + 4]!;
      const c = w * view[11]! + sign * view[row + 8]!;
      const d = w * view[15]! + sign * view[row + 12]!;
      return a * x + b * y + c * z + d + halfWidth * (Math.abs(a) + Math.abs(c)) + halfHeight * Math.abs(b) < 0;
    };
    return outside(0, 1, 1) || outside(0, -1, 1) || outside(1, 1, 1) || outside(1, -1, 1) || outside(2, 1, 0) || outside(2, -1, 1);
  }

  /** Stands a free stilt in the shallows once its planted pose is unseen. */
  function settle(i: number, home: Home, seat: Seat, view: Mat4) {
    const stilt = stilts[i]!;
    Object.assign(stilt, seat);
    plant(stilt);
    if (!unseen(stilt, view)) return false;
    Object.assign(stilt, { home, speed: 0, spin: 0, dip: 0, alarm: 0, fold: night ? 1 : 0, look: 0 });
    stilt.to = [seat.x, seat.z];
    runner.start(i, night ? Wader.fold : Wader.stand);
    return true;
  }

  /** Puts every foot down at its rest under the body. */
  function plant(stilt: Stilt) {
    const c = Math.cos(stilt.heading);
    const s = Math.sin(stilt.heading);
    let height = 0;
    for (let n = 0; n < FEET.length; n++) {
      const [fx, fz] = FEET[n]!;
      const foot = stilt.feet[n]!;
      foot.x = stilt.x + fx * c - fz * s;
      foot.z = stilt.z + fx * s + fz * c;
      foot.y = bedAt(foot.x, foot.z);
      foot.t = 1;
      height += foot.y;
    }
    stilt.bed = height / FEET.length;
    for (const foot of stilt.feet) foot.y = footing(stilt, foot.x, foot.z);
    surface(stilt, Infinity);
  }

  /** Where a foot stands at a column: on the bed there, kept within `REACH` of the stilt's, so a bank or a hole never takes a leg past the hips or out of reach. */
  const footing = (stilt: Stilt, x: number, z: number) => Math.max(stilt.bed - REACH, Math.min(stilt.bed + REACH, bedAt(x, z)));

  /** Eases the bed towards the ground under the feet, each lifted one where its step has come to, and the water towards its surface at the middle. */
  function surface(stilt: Stilt, dt: number) {
    let height = 0;
    for (const foot of stilt.feet) height += foot.t >= 1 ? foot.y : foot.from[1]! + (foot.to[1]! - foot.from[1]!) * ease(foot.t);
    stilt.bed += (height / stilt.feet.length - stilt.bed) * rate(dt, EASE.bed);
    const depth = depthAt(stilt.x, stilt.z);
    const land = shore.landAt(stilt.x, stilt.z);
    const water = depth === undefined || land === undefined || depth <= 0 ? stilt.bed : Math.max(stilt.bed, land + depth);
    stilt.water += (water - stilt.water) * rate(dt, EASE.water);
  }

  /** Keeps a group in each square about the eye that has shallows, and lets go of those past it. */
  function populate(view: Mat4) {
    const cx = Math.floor(eye[0]! / SQUARE);
    const cz = Math.floor(eye[2]! / SQUARE);
    if (cx !== lastX || cz !== lastZ) {
      lastX = cx;
      lastZ = cz;
      for (const { key, x, z, home } of homes.values()) {
        if (Math.max(Math.abs(x - cx), Math.abs(z - cz)) <= AROUND + 1) continue;
        if (home) for (const i of home.members) {
          stilts[i]!.home = undefined;
          runner.start(i, Wader.gone);
        }
        homes.delete(key);
      }
      for (const square of squares) {
        square.x = cx + square.dx;
        square.z = cz + square.dz;
        square.key = `${square.x},${square.z}`;
      }
    }
    // A few squares a frame, the nearest first: those never read, and those read before a change to their land or water
    const [revision, readings] = [shore.revision(), shore.readings()];
    let read_ = 0;
    for (const { x, z, key } of squares) {
      const known = homes.get(key);
      if (known && !(known.until !== undefined && revision >= known.until) && !(known.water !== undefined && readings > known.water)) {
        if (known.until === undefined && known.home?.seat) seatMembers(known.home, view);
        continue;
      }
      if (read_ === 4) continue;
      read_++;
      const found = read(x, z);
      if (found === undefined) continue;
      const square = known ?? { key, x, z, home: null, water: undefined, until: undefined };
      homes.set(key, Object.assign(square, { water: tookWater ? readings : undefined, until: undefined }));
      house(square, found, view);
    }
  }

  /**
   * Gives a square the home a read found: its stilts wade about the new spot, joined by more if it
   * holds more water. One the read found none in keeps the stilts it has, which leave as they strand.
   */
  function house(square: Square, found: { x: number; z: number; size: number } | null, view: Mat4) {
    if (!found) {
      if (!square.home?.members.length) square.home = null;
      else square.home.seat = undefined;
      return;
    }
    const home = (square.home ??= { ...found, members: [] });
    if (home.seat && (home.x !== found.x || home.z !== found.z || home.members.length >= found.size || !shallow(home.seat.x, home.seat.z))) {
      home.seat = undefined;
    }
    Object.assign(home, found);
    seatMembers(home, view);
  }

  function seatMembers(home: Home, view: Mat4) {
    while (home.members.length < home.size) {
      const i = stilts.findIndex((stilt) => stilt.home === undefined);
      if (i < 0) break;
      if (!home.seat) {
        const at = home.members.length === 0 ? [home.x, home.z] : spot(home.x, home.z, 2, 9);
        if (!at) break;
        home.seat = { x: at[0]!, z: at[1]!, heading: random() * Math.PI * 2 };
      }
      if (!settle(i, home, home.seat, view)) break;
      home.members.push(i);
      home.seat = undefined;
    }
  }

  /** Sets a stilt off for shallows: about its home, about where it stands if stranded, or away from the player. */
  function setOff(i: number, fleeing: boolean) {
    const stilt = stilts[i]!;
    const home = stilt.home ?? stilt;
    const stranded = !bears(i);
    const at = fleeing
      ? spot(stilt.x, stilt.z, FLEE[0], FLEE[1], true)
      : stranded
        ? (spot(stilt.x, stilt.z, 2, 12) ?? spot(stilt.x, stilt.z, 12, 32) ?? spot(home.x, home.z, 0, ROAM))
        : spot(home.x, home.z, 0, ROAM);
    stilt.to = at ?? [stilt.x, stilt.z];
    stilt.pace = fleeing ? 'flee' : 'wade';
  }
  /** Stops a stilt where it comes to rest from the speed it has. */
  function stop(i: number) {
    const stilt = stilts[i]!;
    const coasts = stilt.speed / EASE.speed;
    stilt.to = [stilt.x + Math.cos(stilt.heading) * coasts, stilt.z + Math.sin(stilt.heading) * coasts];
    stilt.lasts = 3 + random() * 6;
  }
  const arrived = (i: number) => Math.hypot(stilts[i]!.to[0]! - stilts[i]!.x, stilts[i]!.to[1]! - stilts[i]!.z) < 0.3;
  /** Whether the water where it stands is one it bears, or unknown. */
  function bears(i: number) {
    const depth = depthAt(stilts[i]!.x, stilts[i]!.z);
    return depth === undefined || (depth >= BEARS[0] && depth <= BEARS[1]);
  }

  const dark = { to: 'fold', on: 'night' } as const;
  const startled = { to: 'alert', when: (i: number) => away(i) < SHY && Math.abs(eye[1]! - stilts[i]!.water) < SHY } as const;
  const Wader = machines.define('Stilt', {
    events: ['night', 'day'],
    states: {
      gone: { next: [] },
      stand: {
        enter: stop,
        next: [
          // At night too when it comes to a stand from fleeing, which hears no nightfall
          { to: 'fold', when: () => night },
          startled,
          { to: 'wade', after: 0.5, when: (i) => !bears(i) },
          { to: 'wade', after: (i) => stilts[i]!.lasts, chance: 0.45 },
          { to: 'dip', after: (i) => stilts[i]!.lasts },
        ],
      },
      wade: { enter: (i) => setOff(i, false), next: [dark, startled, { to: 'stand', when: arrived }, { to: 'stand', after: 30 }] },
      dip: { enter: stop, next: [dark, startled, { to: 'stand', after: 3.4 }] },
      alert: { enter: stop, next: [dark, { to: 'flee', after: 1.3 }] },
      flee: { enter: (i) => setOff(i, true), next: [{ to: 'stand', when: arrived }, { to: 'stand', after: 15 }] },
      fold: { enter: stop, next: [{ to: 'rise', on: 'day' }] },
      rise: { next: [{ to: 'stand', after: 2.5 }] },
    },
  });
  const runner = machines.run(Wader, { count: MOST, random });
  runner.step(0);

  /** Moves a stilt's body towards where it heads, turning first, and steps its feet after it. */
  function walk(i: number, dt: number, near: boolean) {
    const stilt = stilts[i]!;
    const dx = stilt.to[0]! - stilt.x;
    const dz = stilt.to[1]! - stilt.z;
    const left = Math.hypot(dx, dz);
    const gait = GAIT[stilt.pace];
    // It turns on the spot before it walks, and slows as it nears, taking up each speed in a moment
    let wanted = 0;
    let spin = 0;
    if (left > 0.3) {
      const turn = wrap(Math.atan2(dz, dx) - stilt.heading);
      spin = Math.max(-gait.turn, Math.min(gait.turn, turn * EASE.turn));
      wanted = gait.speed * Math.max(0, 1 - Math.abs(turn) / 0.5) * Math.min(1, left / 1.5 + 0.3);
    }
    stilt.spin += (spin - stilt.spin) * rate(dt, EASE.spin);
    stilt.heading = wrap(stilt.heading + stilt.spin * dt);
    stilt.speed += (wanted - stilt.speed) * rate(dt, EASE.speed);
    // Coming to rest, it coasts on to where `stop` set it
    const moved = wanted > 0 ? Math.min(left, stilt.speed * dt) : stilt.speed * dt;
    stilt.x += Math.cos(stilt.heading) * moved;
    stilt.z += Math.sin(stilt.heading) * moved;
    const c = Math.cos(stilt.heading);
    const s = Math.sin(stilt.heading);
    let lifted = 0;
    // The foot furthest behind its rest steps next, one at a time wading, two fleeing
    let worst = -1;
    let far = left > 0.3 ? STRIDE * 0.45 : 0.35;
    for (let n = 0; n < FEET.length; n++) {
      const foot = stilt.feet[n]!;
      if (foot.t < 1) {
        lifted++;
        continue;
      }
      const [fx, fz] = FEET[n]!;
      const rx = stilt.x + fx * c - fz * s;
      const rz = stilt.z + fx * s + fz * c;
      const off = Math.hypot(rx - foot.x, rz - foot.z);
      if (off > far) {
        worst = n;
        far = off;
      }
    }
    if (worst >= 0 && lifted < gait.feet) {
      const foot = stilt.feet[worst]!;
      const [fx, fz] = FEET[worst]!;
      const lead = STRIDE * 0.45 * Math.min(1, stilt.speed / (gait.speed * 0.3));
      const x = stilt.x + (fx + lead) * c - fz * s;
      const z = stilt.z + (fx + lead) * s + fz * c;
      foot.from[0] = foot.x;
      foot.from[1] = foot.y;
      foot.from[2] = foot.z;
      foot.to[0] = x;
      foot.to[1] = footing(stilt, x, z);
      foot.to[2] = z;
      foot.t = 0;
    }
    for (let n = 0; n < stilt.feet.length; n++) {
      const foot = stilt.feet[n]!;
      // A planted foot stays on the bed, raised or dug under it
      if (foot.t >= 1) {
        foot.y += (footing(stilt, foot.x, foot.z) - foot.y) * rate(dt, EASE.bed);
        continue;
      }
      foot.t = Math.min(1, foot.t + dt / gait.step);
      const along = ease(foot.t);
      foot.x = foot.from[0]! + (foot.to[0]! - foot.from[0]!) * along;
      foot.z = foot.from[2]! + (foot.to[2]! - foot.from[2]!) * along;
      // Lifted clear of shallow water and set down again, never up to the hips
      const low = Math.min(foot.from[1]!, foot.to[1]!);
      const high = Math.max(foot.from[1]!, foot.to[1]!);
      const clear = Math.max(0, Math.min(stilt.water - low, SHALLOW[1], stilt.bed + HIP - ROOM - high)) + 0.4;
      foot.y = foot.from[1]! + (foot.to[1]! - foot.from[1]!) * along + Math.sin(along * Math.PI) * clear;
      if (foot.t >= 1 && near && stilt.water > foot.y + 0.1) ripple(foot.x, stilt.water, foot.z, stilt.pace === 'flee' ? 1.4 : 1);
    }
    surface(stilt, dt);
  }

  /** Holds a stilt's head and folding as its state and the time in it say. */
  function hold(i: number, dt: number, near: boolean) {
    const stilt = stilts[i]!;
    const state = runner.state(i);
    const since = runner.since(i);
    let dip = 0;
    let alarm = 0;
    let look = 0;
    if (state === Wader.dip) {
      // Down slowly, a touch on the water and a ring, a long look at it, then up
      const t = since / 3.4;
      dip = t < 0.35 ? ease(t / 0.35) : t < 0.75 ? 1 : 1 - ease((t - 0.75) / 0.25);
      if (near && since - dt < 1.2 && since >= 1.2) {
        const reach = 1.55;
        ripple(stilt.x + Math.cos(stilt.heading) * reach, stilt.water, stilt.z + Math.sin(stilt.heading) * reach, 0.8);
      }
    } else if (state === Wader.alert) {
      alarm = 1;
      look = wrap(Math.atan2(eye[2]! - stilt.z, eye[0]! - stilt.x) - stilt.heading);
    } else if (state === Wader.flee) {
      alarm = 0.6;
    } else if (state === Wader.stand) {
      if (random() < dt * 0.3) stilt.gaze = (random() - 0.5) * 2;
      look = stilt.gaze;
    }
    stilt.dip += (dip - stilt.dip) * rate(dt, state === Wader.dip ? 30 : 4);
    stilt.alarm += (alarm - stilt.alarm) * rate(dt, alarm > stilt.alarm ? 10 : 2);
    stilt.look += (Math.max(-1.3, Math.min(1.3, look)) - stilt.look) * rate(dt, state === Wader.alert ? 8 : 1.5);
    const folded = state === Wader.fold ? ease(Math.min(1, since / 3)) : state === Wader.rise ? 1 - ease(Math.min(1, since / 2.5)) : 0;
    stilt.fold += (folded - stilt.fold) * rate(dt, 6);
  }

  const shown = (i: number) => stilts[i]!.home !== undefined;

  return {
    stilts,
    runner,
    Wader,
    shown,

    /** Tells every stilt that night has come or gone. */
    daylight(dark: boolean) {
      if (dark === night) return;
      night = dark;
      for (let i = 0; i < MOST; i++) if (shown(i)) (dark ? runner.send.night : runner.send.day)(i);
    },

    /** Steps the stilts, with the player's eye and the camera's view-projection matrix. */
    update(dt: number, at: readonly number[], view: Mat4) {
      eye[0] = at[0]!;
      eye[1] = at[1]!;
      eye[2] = at[2]!;
      populate(view);
      runner.step(dt);
      for (let i = 0; i < MOST; i++) {
        if (!shown(i)) continue;
        const near = away(i) < NEAR;
        walk(i, dt, near);
        hold(i, dt, near);
      }
    },

    /** Reads again, once the land reaches `revision`, the squares a change in `box` reached. */
    forget(box: Box, revision: number) {
      for (let sz = Math.floor(box[2] / SQUARE); sz <= Math.floor((box[5] - 1) / SQUARE); sz++) {
        for (let sx = Math.floor(box[0] / SQUARE); sx <= Math.floor((box[3] - 1) / SQUARE); sx++) {
          const square = homes.get(`${sx},${sz}`);
          if (square) square.until = Math.max(square.until ?? revision, revision);
        }
      }
    },

    /** The homes kept now, with how many stilts each holds: for checks. */
    homes: () => [...homes.values()].flatMap(({ home }) => (home ? [{ x: home.x, z: home.z, size: home.members.length }] : [])),
  };
}

export type Stilts = ReturnType<typeof create>;
