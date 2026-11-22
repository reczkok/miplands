import { Kind } from './cells.ts';
import { coursesOf, STOREY, type Plot } from './houses.ts';
import type { Pile, Stock } from './props.ts';

/**
 * What the town makes and spends, as plain numbers: its stores by the hearth, what a house takes
 * to build and when, and the round of a field. Every unit is one thing a person carries: a log,
 * a stone, a sheaf of reed or a basket of food. A unit leaves its source when someone picks it up
 * and reaches a store when they set it down, so the piles show the walks.
 */

export type Material = Exclude<Stock, 'food'>;
export const MATERIALS: readonly Material[] = ['logs', 'stone', 'reed'];

/** A store: how much it holds, as many as its pile has room for, shown by the pile. */
export interface Store {
  count: number;
  readonly room: number;
  readonly pile?: Pile;
}

export const store = (room: number, count: number, pile?: Pile): Store => {
  const kept = { count: Math.min(count, room), room, pile };
  pile?.show(kept.count);
  return kept;
};

/** Takes a unit from a store, if it has one. */
export const take = (from: Store) => {
  if (from.count < 1) return false;
  from.count--;
  from.pile?.show(from.count);
  return true;
};

/** Puts a unit into a store, past its room if it must, so nothing carried is lost. */
export const give = (to: Store) => {
  to.count++;
  to.pile?.show(to.count);
};

/** Whether a store has room for another unit. */
export const roomIn = (store: Store) => store.count < store.room;

/** What a house takes, by material. */
export type Bill = Record<Material, number>;

/**
 * What a plot's house takes to build: its frame and floor's logs, all its walls' for a cabin,
 * about half for timber, a third for stone or earth; stones for its footings and chimney, and its
 * walls if stone; reed for a thatch roof, logs for shingles, stones for tile or slate. Cabins and
 * earth walls stand on timber sills, so they take stone only for a tile or slate roof; a town
 * with no stone in reach builds without.
 */
export function billOf(plot: Plot, roof: number, stony: boolean): Bill {
  const round = 2 * (plot.width + plot.depth);
  const walls = round * plot.storeys;
  const covered = plot.width * 0.5 + plot.depth * 0.4;
  const shingled = roof === Kind.shingle ? Math.ceil(covered) : 0;
  const logs = Math.ceil(plot.width / 3) + Math.ceil(walls / (plot.walls === 'cabin' ? 8 : plot.walls === 'stone' || plot.walls === 'adobe' ? 24 : 14)) + shingled;
  const sills = plot.walls === 'cabin' || plot.walls === 'adobe';
  const stoneWalls = plot.walls === 'stone' ? walls / 8 : plot.walls === 'mixed' ? walls / 16 : 0;
  const stoneRoof = roof === Kind.tile || roof === Kind.slate ? plot.width / 2 : 0;
  const stone = stony ? Math.ceil((sills ? 0 : round / 8 + 1 + stoneWalls) + stoneRoof) : 0;
  const reed = roof === Kind.thatch ? Math.ceil(covered) : 0;
  return { logs, stone, reed };
}

/**
 * What a house needs on site to lay up to course `courses` of its `coursesOf`: its footings'
 * stones first, the logs and wall stones course by course, the roof's reed or stones once the
 * walls stand.
 */
export function neededBy(plot: Plot, bill: Bill, courses: number): Bill {
  const total = coursesOf(plot);
  const walls = STOREY * plot.storeys;
  const share = (from: number, to: number) => Math.min(1, Math.max(0, (courses - from) / Math.max(1e-6, to - from)));
  return {
    logs: Math.ceil(bill.logs * share(-1, total - 1)),
    stone: Math.ceil(bill.stone * share(-2, walls)),
    reed: Math.ceil(bill.reed * share(walls - 1, total - 1)),
  };
}

/**
 * A field's round: tilled, sown and sprouting, in leaf, ripe, cut to stubble. Work moves a field
 * from tilled to sown and from stubble to tilled; time from sown to ripe; the harvest, a basket
 * at a time, from ripe to stubble.
 */
export const Field = { tilled: 0, sown: 1, leaf: 2, ripe: 3, stubble: 4 } as const;
/** Game hours a sown field takes to leaf and to ripen, and the baskets a ripe field gives. */
export const GROWS = [9, 14] as const;
export const HARVEST = 4;
