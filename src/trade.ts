import type { Stock } from './props.ts';
import type * as townOf from './town.ts';
import type { Carry, Line } from './walkers.ts';

/**
 * Toy 6's link: two towns in the lit network trade what one lacks and the other can spare. Carriers
 * from the town that has it walk the way between the hearths in file, keeping near the network's
 * lit links, with loads that read: logs on shoulders, barrows of stone, sheaves, baskets of
 * food. At the other town's stores they set the loads down, take up what their own town lacks and
 * the other can spare, and walk home. Each lap searches its way again, so a way lit shorter or a
 * pass cut through a ridge shortens the next one, and each wears its way into the turf.
 */

type Town = ReturnType<typeof townOf.create>;
type Point = [number, number];

/** How a stock is carried, and how many of it each carrier takes. */
const LOADS: Record<Stock, { carry: Carry; each: number }[]> = {
  logs: [{ carry: 'log', each: 1 }],
  stone: [{ carry: 'barrow', each: 6 }],
  reed: [{ carry: 'sheaf', each: 1 }],
  food: [{ carry: 'basket', each: 1 }],
};
/** The most carriers on a lap, and the fewest units worth the walk. */
const CARRIERS = 6;
const LEAST = 3;
/** What a town sets aside from its own building for another with no source of it, before carriers go. */
const HOLD = 6;
/** How far from a lit link carriers walk. */
const CORRIDOR = 60;
/** How often an idle link looks for a lap, in seconds of town time, and how long it waits after a way not found. */
const CHECK = 2;
const LOST = 30;

export interface Needs {
  towns: readonly [Town, Town];
  /** Whether both towns stand in the lit network. */
  linked: () => boolean;
  /** The network's lights: where each hangs, its step from a monument, Infinity where unlit, and how far it reaches. */
  lights: () => readonly { at: readonly number[]; step: number; range: number }[];
  tell?: (words: string) => void;
}

/** One lap's carriers and their loads, out and back. */
interface Lap {
  from: Town;
  to: Town;
  members: number[];
  out: { kind: Stock; count: number };
  back?: { kind: Stock; count: number };
  line: Line;
  home: boolean;
}

/** The carriers a number of units takes, and how many they carry. */
function loadOf(kind: Stock, count: number) {
  const { carry, each } = LOADS[kind][0]!;
  const carriers = Math.min(CARRIERS, Math.ceil(count / each));
  return { carries: Array.from({ length: carriers }, () => carry), count: Math.min(count, carriers * each) };
}

const lengthOf = (line: Line) => {
  let length = 0;
  for (let k = 1; k < line.length; k++) length += Math.hypot(line[k]![0] - line[k - 1]![0], line[k]![1] - line[k - 1]![1]);
  return length;
};

/**
 * Whether a column lies near the network's lit links: each lit light joined to those a step nearer
 * a monument within their reach, as the light runs out along them, and each of `ends` to its
 * nearest lit light.
 */
export function corridorOf(lights: Needs['lights'], ends: readonly Point[] = [], width = CORRIDOR) {
  const lit = lights().filter((light) => light.step < Infinity);
  const links: [readonly number[], readonly number[]][] = [];
  for (const b of lit) for (const a of lit) if (a.step === b.step - 1 && Math.hypot(a.at[0]! - b.at[0]!, a.at[2]! - b.at[2]!) <= a.range) links.push([a.at, b.at]);
  for (const [x, z] of ends) {
    const nearest = lit.reduce<readonly number[] | undefined>((best, { at }) => (!best || Math.hypot(at[0]! - x, at[2]! - z) < Math.hypot(best[0]! - x, best[2]! - z) ? at : best), undefined);
    if (nearest) links.push([[x, 0, z], nearest]);
  }
  return (x: number, z: number) =>
    links.some(([a, b]) => {
      const [dx, dz] = [b[0]! - a[0]!, b[2]! - a[2]!];
      const t = Math.min(1, Math.max(0, ((x - a[0]!) * dx + (z - a[2]!) * dz) / (dx * dx + dz * dz || 1)));
      return Math.hypot(x - a[0]! - dx * t, z - a[2]! - dz * t) <= width;
    });
}

export function create(needs: Needs) {
  let lap: Lap | undefined;
  /** The last lap's way. */
  let last: Line | undefined;
  let checkIn = 0;
  /**
   * The last way found from each town to each of the other's stores. Far from the eye the land
   * reads coarser and a way kept to the light can fail where it holds near; a lap then walks the
   * last way found.
   */
  const found = new Map<string, NonNullable<ReturnType<Town['wayTo']>>['line']>();
  /** Each lap's way and what it carried, for shots and notes. */
  const laps: { from: number; length: number; out: { kind: Stock; count: number }; back?: { kind: Stock; count: number }; ms: number; found: boolean }[] = [];

  /** The first lap a pair can run: what the other lacks that this town can spare, by a way kept in the light. */
  function plan() {
    const [a, b] = needs.towns;
    for (const [from, to] of [
      [a, b],
      [b, a],
    ] as const) {
      const toLaid = to.laid;
      if (!from.laid || !toLaid) continue;
      for (const { kind, urgent } of to.short()) {
        const spare = from.spare(kind, urgent);
        if (spare < LEAST) {
          // The other has none of its own: this town sets some aside as it comes in
          if (urgent && from.makes(kind)) from.hold(kind, HOLD);
          continue;
        }
        const goal = toLaid.spots[kind].at;
        const key = `${from === a ? 0 : 1} ${kind}`;
        const began = performance.now();
        const hearth = from.laid.hearth;
        const way = from.wayTo([goal[0], goal[2]], corridorOf(needs.lights, [[hearth[0], hearth[2]], [goal[0], goal[2]]]));
        const ms = performance.now() - began;
        if (way?.reached) found.set(key, way.line);
        const line = found.get(key);
        if (!line) {
          checkIn = LOST;
          continue;
        }
        const { carries, count } = loadOf(kind, spare);
        const members = from.carry(line, carries);
        if (!members) continue;
        from.take(kind, count);
        from.hold(kind, 0);
        from.wear(line);
        lap = { from, to, members, out: { kind, count }, line, home: false };
        last = line;
        laps.push({ from: from === a ? 0 : 1, length: lengthOf(line), out: { kind, count }, ms, found: way?.reached === true });
        needs.tell?.(`${carries.length} carry ${count} ${kind} to the ${from === a ? 'new town' : 'first town'}`);
        return;
      }
    }
  }

  return {
    /** Looks for a lap while the towns are linked, and walks the one under way through its turns. */
    update(dt: number) {
      if (!lap) {
        if ((checkIn -= dt) > 0 || !needs.linked()) return;
        checkIn = CHECK;
        plan();
        return;
      }
      const { from, to, members } = lap;
      if (!from.landed(members)) return;
      if (!lap.home) {
        // Set down at the other's stores; back with what their own town lacks and the other can spare
        to.give(lap.out.kind, lap.out.count);
        const back = from.short().find(({ kind, urgent }) => to.spare(kind, urgent) >= LEAST);
        const load = back && loadOf(back.kind, Math.min(to.spare(back.kind, back.urgent), members.length * LOADS[back.kind][0]!.each));
        const carries = load ? load.carries : [];
        if (load && back) {
          lap.back = { kind: back.kind, count: to.take(back.kind, load.count) };
          laps.at(-1)!.back = lap.back;
        }
        from.turn(members, [...lap.line].reverse() as Point[], carries);
        lap.home = true;
        return;
      }
      if (lap.back) from.give(lap.back.kind, lap.back.count);
      from.end(members);
      lap = undefined;
    },

    /** The lap under way, and those run so far. */
    get laid() {
      return { way: last, lap: lap && { from: lap.from === needs.towns[0] ? 0 : 1, members: [...lap.members], out: lap.out, back: lap.back, home: lap.home, length: lengthOf(lap.line) }, laps };
    },
  };
}
