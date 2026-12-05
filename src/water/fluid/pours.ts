import { d } from 'typegpu';
import { SIDE, tileKey } from '../../world/bricks.ts';
import { SKY } from '../pools.ts';
import { POURS } from './schema.ts';
import type { State } from './state.ts';
import type { Tiles } from './tiles.ts';

/** What a pour pours, where and for how long, as `pour` reads it. */
export interface PourOptions {
  seconds: number;
  reach?: number;
  water?: number;
  y?: number;
  top?: number;
  ended?: () => unknown;
}

export type Grant = { kind: 'granted' } | { kind: 'blocked'; reason: 'window capacity' | 'queued' | 'bed pending' } | { kind: 'ended' };

/** A pour the CPU keeps running for a while. */
export interface Running {
  at: [number, number];
  reach: number;
  water: number;
  top: number;
  left: number;
  share: number;
  y: number;
  ended?: () => unknown;
}

/** The least and the most tile, by x then z, of the columns a pour reaches. */
export const spanOf = ({ at, reach }: Running) =>
  [Math.ceil(at[0] - reach), Math.ceil(at[1] - reach), Math.floor(at[0] + reach), Math.floor(at[1] + reach)].map((column) => Math.floor(column / SIDE)) as [
    number,
    number,
    number,
    number,
  ];

/** Calls `each` with every tile a pour of water reaches. */
export const sourcedTiles = (pour: Running, each: (bx: number, bz: number) => unknown) => {
  if (pour.water === 0) return;
  const [x0, z0, x1, z1] = spanOf(pour);
  for (let bz = z0; bz <= z1; bz++) for (let bx = x0; bx <= x1; bx++) each(bx, bz);
};

/** The pours running, and their share of the steps each frame sent to the GPU. */
export function create(state: State, tiles: Tiles) {
  const { pours } = state;
  const { leases, live } = state.terrain.water;
  const { inWindow, claimFor, wake, lakeAt } = tiles;
  const running: Running[] = [];
  const pouring: Running[] = [];
  const upload = { count: 0, items: Array.from({ length: POURS }, () => ({ at: d.vec2i(), reach: 0, water: 0, y: 0, top: 0 })) };

  const grantOf = (pour: Running): Grant => {
    if (pour.left <= 0) return { kind: 'ended' };
    let grant: Grant = { kind: 'granted' };
    sourcedTiles(pour, (bx, bz) => {
      const key = tileKey(bx, bz);
      if (inWindow(bx, bz)) {
        if (!live.has(key)) grant = { kind: 'blocked', reason: 'window capacity' };
        return;
      }
      const row = leases.awakeAt(key);
      if (row?.state !== 'active') grant = { kind: 'blocked', reason: row ? 'bed pending' : 'queued' };
    });
    return grant;
  };

  /**
   * Starts a pour as `pour` does, and returns its handle, or undefined where refused: `move`
   * pours it on another column with the options it changes for `seconds` more from then, and
   * says whether it still ran; `stop` ends it before the next step.
   */
  const stream = (x: number, z: number, options: PourOptions) => {
    if (running.length >= POURS) return undefined;
    const { seconds, reach = 0.5, water = 0, y = SKY / 2, top = 0, ended } = options;
    const pour: Running = { at: [Math.floor(x), Math.floor(z)], reach, water, top, left: seconds, share: 1, y, ended };
    // Whoever steps a column pours on it: the window's tiles take slots, the tiles past it wake
    const source = () => {
      sourcedTiles(pour, (bx, bz) => {
        claimFor(bx, bz);
        wake(bx, bz);
      });
      if (pour.water > 0) lakeAt(tileKey(Math.floor(pour.at[0] / SIDE), Math.floor(pour.at[1] / SIDE)));
    };
    running.push(pour);
    source();
    return {
      get state() {
        return grantOf(pour);
      },
      move(x: number, z: number, changes: { seconds: number; reach?: number; water?: number; y?: number; top?: number }) {
        if (!running.includes(pour)) return false;
        pour.at = [Math.floor(x), Math.floor(z)];
        pour.left = changes.seconds;
        pour.reach = changes.reach ?? pour.reach;
        pour.water = changes.water ?? pour.water;
        pour.y = changes.y ?? pour.y;
        pour.top = changes.top ?? pour.top;
        source();
        return true;
      },
      stop() {
        pour.left = -1;
      },
    };
  };

  return {
    running,
    stream,
    /**
     * Pours water, in cells a second, on each column within `reach` of a point for `seconds` of
     * the steps, into each column's open space at height `y`, its highest without. At most 16
     * pours can be requested at once. Waiting for room leaves the requested time intact. A pour
     * that runs its time calls `ended`. With `top`, the water tops each column's ground space up
     * to that surface and pours none past it; a negative `water` with a `top` draws it down to it.
     */
    pour: (x: number, z: number, options: PourOptions) => stream(x, z, options) !== undefined,
    /**
     * Runs the pours over `elapsed` seconds of steps and sends what they pour: a pour runs, and its
     * clock with it, only while every column its water reaches is stepped, so a tile past the
     * window waiting for an entry or a slot holds it back and it owes nothing.
     */
    run(elapsed: number) {
      pouring.length = 0;
      for (const pour of running) {
        if (grantOf(pour).kind !== 'granted') continue;
        const active = Math.min(pour.left, elapsed);
        pour.share = active / elapsed;
        pour.left -= active;
        pouring.push(pour);
      }
      for (let n = running.length - 1; n >= 0; n--) {
        const pour = running[n]!;
        if (pour.left > 0) continue;
        running.splice(n, 1);
        pour.ended?.();
      }
      upload.count = pouring.length;
      for (let n = 0; n < POURS; n++) {
        const pour = pouring[n];
        const item = upload.items[n]!;
        item.at.x = pour?.at[0] ?? 0;
        item.at.y = pour?.at[1] ?? 0;
        item.reach = pour?.reach ?? 0;
        item.water = pour ? pour.water * pour.share : 0;
        item.y = pour?.y ?? 0;
        item.top = pour?.top ?? 0;
      }
      pours.write(upload);
    },
  };
}
