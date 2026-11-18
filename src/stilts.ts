import * as machines from '@typegpu/kit/machines';
import { DRAFT } from './blocks.ts';
import { SEA } from './cells.ts';

/** What the stilts read of the world: the land's top at a column, and the water over it where it is known closely. */
export interface Shore {
  landAt(x: number, z: number): number | undefined;
  waterAt(x: number, z: number): number | undefined;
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
/** Within this far of the eye a stilt steps foot by foot every frame; further off it is moved now and then. */
export const NEAR = 120;
const SELDOM = 0.4;
/** Cells a second, wading and fleeing, and how far a stride carries a foot. */
const PACE = { wade: 0.55, flee: 1.7 } as const;
const STRIDE = 1.5;
/** Seconds a foot is off the ground for a step, wading and fleeing. */
const STEP = { wade: 0.55, flee: 0.3 } as const;
/** How near the player comes before a stilt freezes, and how far it wades from home and flees. */
const SHY = 15;
const ROAM = 16;
const FLEE = [10, 22] as const;
/** The hips' height over the bed, standing, and the turn in radians a second. */
export const HIP = 3.75;
const TURN = { wade: 0.8, flee: 2.4 } as const;
/** Where each foot rests from the body's middle, in a body facing +x: left back, left front, right back, right front, the order they step in. */
export const FEET = [
  [-0.55, 0.42],
  [0.6, 0.42],
  [-0.55, -0.42],
  [0.6, -0.42],
] as const;

export interface Foot {
  x: number;
  y: number;
  z: number;
  /** Where a step left from and lands, and how far through it is, from 0; 1 or more on the ground. */
  from: number[];
  to: number[];
  t: number;
}

/** A stilt: where it stands and how it holds itself, for its body to draw. */
export interface Stilt {
  home: number;
  x: number;
  z: number;
  /** The bed under its middle and the water's surface over it. */
  bed: number;
  water: number;
  /** The way it faces, as `atan2(z, x)`, and where it is heading. */
  heading: number;
  to: number[];
  pace: 'wade' | 'flee';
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
  /** Seconds since it was last moved, when it is far. */
  waited: number;
}

const wrap = (angle: number) => Math.atan2(Math.sin(angle), Math.cos(angle));
const ease = (t: number) => t * t * (3 - 2 * t);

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
    home: -1,
    x: 0,
    z: 0,
    bed: 0,
    water: 0,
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
    waited: 0,
  }));
  /** The squares read so far by their key, each with its home in the shallows or none, and the stilts there. */
  const homes = new Map<string, { x: number; z: number; members: number[] } | null>();
  const eye = [0, 0, 0];
  let night = false;

  /** Water over a column: as the window's water says, else as deep as the sea over the land; undefined unknown. */
  function depthAt(x: number, z: number) {
    const water = shore.waterAt(x, z);
    if (water !== undefined) return water;
    const land = shore.landAt(x, z);
    return land === undefined ? undefined : SEA - DRAFT - land;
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
    const side = SQUARE / SAMPLE;
    const wet = new Uint8Array(side * side);
    let count = 0;
    for (let j = 0; j < side; j++) {
      for (let k = 0; k < side; k++) {
        const [x, z] = [sx * SQUARE + (k + 0.5) * SAMPLE, sz * SQUARE + (j + 0.5) * SAMPLE];
        const depth = depthAt(x, z);
        if (depth === undefined) return undefined;
        if (depth >= SHALLOW[0] && depth <= SHALLOW[1]) {
          wet[j * side + k] = 1;
          count++;
        }
      }
    }
    if (count < 3) return null;
    let best = [-1, 0, 0];
    for (let j = 0; j < side; j++) {
      for (let k = 0; k < side; k++) {
        if (!wet[j * side + k]) continue;
        let about = 0;
        for (let dj = -2; dj <= 2; dj++) for (let dk = -2; dk <= 2; dk++) if (k + dk >= 0 && k + dk < side) about += wet[(j + dj) * side + k + dk] ?? 0;
        if (about > best[0]!) best = [about, k, j];
      }
    }
    const size = Math.min(4, 2 + (count > 14 ? 1 : 0) + (count > 40 ? 1 : 0));
    return { x: sx * SQUARE + (best[1]! + 0.5) * SAMPLE, z: sz * SQUARE + (best[2]! + 0.5) * SAMPLE, size };
  }

  /** Stands a free stilt in the shallows by a home, its feet planted. */
  function settle(i: number, home: number, x: number, z: number) {
    const stilt = stilts[i]!;
    Object.assign(stilt, { home, x, z, heading: random() * Math.PI * 2, dip: 0, alarm: 0, fold: night ? 1 : 0, look: 0, waited: 0 });
    stilt.to = [x, z];
    plant(stilt);
    runner.start(i, night ? Wader.fold : Wader.stand);
  }

  /** Puts every foot down at its rest under the body. */
  function plant(stilt: Stilt) {
    const [c, s] = [Math.cos(stilt.heading), Math.sin(stilt.heading)];
    FEET.forEach(([fx, fz], n) => {
      const foot = stilt.feet[n]!;
      const [x, z] = [stilt.x + fx * c - fz * s, stilt.z + fx * s + fz * c];
      Object.assign(foot, { x, y: bedAt(x, z), z, t: 1 });
    });
    surface(stilt);
  }

  function surface(stilt: Stilt) {
    stilt.bed = stilt.feet.reduce((sum, foot) => sum + foot.y, 0) / stilt.feet.length;
    stilt.water = stilt.bed + Math.max(0, depthAt(stilt.x, stilt.z) ?? 0);
  }

  /** Keeps a group in each square about the eye that has shallows, and lets go of those past it. */
  function populate() {
    const [cx, cz] = [Math.floor(eye[0]! / SQUARE), Math.floor(eye[2]! / SQUARE)];
    for (const [key, home] of homes) {
      const [sx, sz] = key.split(',').map(Number) as [number, number];
      if (Math.max(Math.abs(sx - cx), Math.abs(sz - cz)) <= AROUND + 1) continue;
      for (const i of home?.members ?? []) {
        stilts[i]!.home = -1;
        runner.start(i, Wader.gone);
      }
      homes.delete(key);
    }
    // A few squares a frame, the nearest first
    let read_ = 0;
    for (let ring = 0; ring <= AROUND && read_ < 4; ring++) {
      for (let sz = cz - ring; sz <= cz + ring && read_ < 4; sz++) {
        for (let sx = cx - ring; sx <= cx + ring && read_ < 4; sx++) {
          if (Math.max(Math.abs(sx - cx), Math.abs(sz - cz)) !== ring || homes.has(`${sx},${sz}`)) continue;
          read_++;
          const found = read(sx, sz);
          if (found === undefined) continue;
          if (found === null) {
            homes.set(`${sx},${sz}`, null);
            continue;
          }
          const index = homes.size;
          const home = { x: found.x, z: found.z, members: [] as number[] };
          homes.set(`${sx},${sz}`, home);
          for (let n = 0; n < found.size; n++) {
            const i = stilts.findIndex((stilt) => stilt.home < 0);
            const at = n === 0 ? [found.x, found.z] : spot(found.x, found.z, 2, 9);
            if (i < 0 || !at) break;
            settle(i, index, at[0]!, at[1]!);
            home.members.push(i);
          }
        }
      }
    }
  }

  const homeOf = (i: number) => {
    for (const home of homes.values()) if (home?.members.includes(i)) return home;
    return undefined;
  };

  /** Sets a stilt off for shallows: about its home, about where it stands if stranded, or away from the player. */
  function setOff(i: number, fleeing: boolean) {
    const stilt = stilts[i]!;
    const home = homeOf(i) ?? stilt;
    const stranded = !bears(i);
    const at = fleeing
      ? spot(stilt.x, stilt.z, FLEE[0], FLEE[1], true)
      : stranded
        ? (spot(stilt.x, stilt.z, 2, 12) ?? spot(stilt.x, stilt.z, 12, 32) ?? spot(home.x, home.z, 0, ROAM))
        : spot(home.x, home.z, 0, ROAM);
    stilt.to = at ?? [stilt.x, stilt.z];
    stilt.pace = fleeing ? 'flee' : 'wade';
  }
  function stop(i: number) {
    const stilt = stilts[i]!;
    stilt.to = [stilt.x, stilt.z];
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
          dark,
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
    const [dx, dz] = [stilt.to[0]! - stilt.x, stilt.to[1]! - stilt.z];
    const left = Math.hypot(dx, dz);
    let moved = 0;
    if (left > 0.3) {
      const turn = wrap(Math.atan2(dz, dx) - stilt.heading);
      const most = TURN[stilt.pace] * dt;
      stilt.heading = wrap(stilt.heading + Math.max(-most, Math.min(most, turn)));
      // It turns on the spot before it walks, and slows as it nears
      if (Math.abs(turn) < 0.5) moved = Math.min(left, PACE[stilt.pace] * dt * Math.min(1, left / 1.5 + 0.3));
      stilt.x += Math.cos(stilt.heading) * moved;
      stilt.z += Math.sin(stilt.heading) * moved;
    }
    if (!near) {
      plant(stilt);
      return;
    }
    const [c, s] = [Math.cos(stilt.heading), Math.sin(stilt.heading)];
    const steps = STEP[stilt.pace];
    const lifted = stilt.feet.filter((foot) => foot.t < 1).length;
    // The foot furthest behind its rest steps next, one at a time wading, two fleeing
    let worst = -1;
    let far = left > 0.3 ? STRIDE * 0.45 : 0.35;
    FEET.forEach(([fx, fz], n) => {
      const foot = stilt.feet[n]!;
      if (foot.t < 1) return;
      const [rx, rz] = [stilt.x + fx * c - fz * s, stilt.z + fx * s + fz * c];
      const off = Math.hypot(rx - foot.x, rz - foot.z);
      if (off > far) [worst, far] = [n, off];
    });
    if (worst >= 0 && lifted < (stilt.pace === 'flee' ? 2 : 1)) {
      const foot = stilt.feet[worst]!;
      const [fx, fz] = FEET[worst]!;
      const lead = moved > 0 ? STRIDE * 0.45 : 0;
      const [x, z] = [stilt.x + (fx + lead) * c - fz * s, stilt.z + (fx + lead) * s + fz * c];
      foot.from = [foot.x, foot.y, foot.z];
      foot.to = [x, bedAt(x, z), z];
      foot.t = 0;
    }
    for (const foot of stilt.feet) {
      // A planted foot stays on the bed, raised or dug under it
      if (foot.t >= 1) {
        foot.y = bedAt(foot.x, foot.z);
        continue;
      }
      foot.t = Math.min(1, foot.t + dt / steps);
      const along = ease(foot.t);
      foot.x = foot.from[0]! + (foot.to[0]! - foot.from[0]!) * along;
      foot.z = foot.from[2]! + (foot.to[2]! - foot.from[2]!) * along;
      // Lifted clear of the water and set down again
      const clear = stilt.water - Math.min(foot.from[1]!, foot.to[1]!) + 0.4;
      foot.y = foot.from[1]! + (foot.to[1]! - foot.from[1]!) * along + Math.sin(foot.t * Math.PI) * clear;
      if (foot.t >= 1 && stilt.water > foot.y + 0.1) ripple(foot.x, stilt.water, foot.z, stilt.pace === 'flee' ? 1.4 : 1);
    }
    surface(stilt);
  }

  /** Holds a stilt's head and folding as its state and the time in it say. */
  function hold(i: number, dt: number) {
    const stilt = stilts[i]!;
    const state = runner.state(i);
    const since = runner.since(i);
    const rate = (per: number) => 1 - Math.exp(-per * dt);
    let dip = 0;
    let alarm = 0;
    let look = 0;
    if (state === Wader.dip) {
      // Down slowly, a touch on the water and a ring, a long look at it, then up
      const t = since / 3.4;
      dip = t < 0.35 ? ease(t / 0.35) : t < 0.75 ? 1 : 1 - ease((t - 0.75) / 0.25);
      if (since - dt < 1.2 && since >= 1.2) {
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
    stilt.dip += (dip - stilt.dip) * rate(state === Wader.dip ? 30 : 4);
    stilt.alarm += (alarm - stilt.alarm) * rate(alarm > stilt.alarm ? 10 : 2);
    stilt.look += (Math.max(-1.3, Math.min(1.3, look)) - stilt.look) * rate(state === Wader.alert ? 8 : 1.5);
    const folded = state === Wader.fold ? ease(Math.min(1, since / 3)) : state === Wader.rise ? 1 - ease(Math.min(1, since / 2.5)) : 0;
    stilt.fold += (folded - stilt.fold) * rate(6);
  }

  const shown = (i: number) => stilts[i]!.home >= 0;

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

    /** Steps the stilts, the player's eye at `at`. */
    update(dt: number, at: readonly number[]) {
      eye.splice(0, 3, at[0]!, at[1]!, at[2]!);
      populate();
      runner.step(dt);
      for (let i = 0; i < MOST; i++) {
        if (!shown(i)) continue;
        const stilt = stilts[i]!;
        if (away(i) < NEAR) {
          walk(i, dt, true);
          hold(i, dt);
          stilt.waited = 0;
        } else if ((stilt.waited += dt) > SELDOM + (i % 7) * 0.02) {
          walk(i, stilt.waited, false);
          hold(i, stilt.waited);
          stilt.waited = 0;
        }
      }
    },

    /** The homes kept now, with how many stilts each holds: for checks. */
    homes: () => [...homes.values()].flatMap((home) => (home ? [{ x: home.x, z: home.z, size: home.members.length }] : [])),
  };
}

export type Stilts = ReturnType<typeof create>;
