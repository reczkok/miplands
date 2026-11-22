import { Kind } from './cells.ts';
import { cellOf, columnKey, type Plot } from './houses.ts';
import type { Point } from './ways.ts';

/**
 * The buildings a town shares, past its houses: a well on its square, a workshop the land gives
 * it, a granary on staddle stones, and a shrine at the first monument. `plan` lays one out on a
 * site as cells, layer by layer from the ground up, with where its people stand to use it; the
 * town stamps the layers as its builders work.
 *
 * - A well: a ring of stones round a shaft, two posts and a small gable over it.
 * - A boat shed by the shore: open to the water, boarded sides on posts, a gable roof.
 * - A sawpit by the woods: a pit two cells deep, lined with boards.
 * - A smithy: stone walls on three sides, open to the front, a forge with glowing coals against
 *   the back wall and its chimney through the roof.
 * - A granary: a boarded store on four staddle stones, its floor a step up off the ground.
 * - A shrine: a stone plinth with a flame on a pillar, under a lintel on two posts.
 */

type V3 = [number, number, number];

export type Civic = 'well' | 'boatshed' | 'sawpit' | 'smithy' | 'granary' | 'shrine';
export type Workshop = 'boatshed' | 'sawpit' | 'smithy';

/** Each building's cells across its front and from front to back. */
export const SIZES: Record<Civic, readonly [number, number]> = {
  well: [3, 3],
  boatshed: [5, 7],
  sawpit: [3, 6],
  smithy: [5, 5],
  granary: [4, 4],
  shrine: [3, 2],
};

/** What each takes from the town's stores. */
export const BILLS: Record<Civic, { logs: number; stone: number; reed: number }> = {
  well: { logs: 1, stone: 8, reed: 0 },
  boatshed: { logs: 7, stone: 2, reed: 3 },
  sawpit: { logs: 3, stone: 0, reed: 0 },
  smithy: { logs: 3, stone: 12, reed: 0 },
  granary: { logs: 6, stone: 4, reed: 3 },
  shrine: { logs: 1, stone: 6, reed: 0 },
};

/** Where a building stands: its footprint as a plot gives one, front towards `-back`, and the ground. */
export interface Site {
  x: number;
  z: number;
  facing: Plot['facing'];
  groundAt: (x: number, z: number) => number;
}

export interface Cell {
  at: V3;
  kind: number;
}

export interface Planned {
  kind: Civic;
  /** Its footprint as a plot, for its local cells. */
  plot: Plot;
  /** The height its people stand at on the ground round it. */
  floor: number;
  /** Its cells, to lay in order: air clearing it and what lies under its floor first, then a layer of each height. */
  layers: Cell[][];
  columns: Set<number>;
  /** Where people stand to use it, facing what they work at, and at which height. */
  stands: { at: Point; y: number; face: Point }[];
  /** A cell that glows: the forge's coals or the shrine's flame. */
  lamp?: V3;
  /** Where a chimney's smoke leaves. */
  smoke?: V3;
}

/** The footprint of a building of `kind` at a site, as a plot. */
export const plotOf = (kind: Civic, site: Site): Plot => {
  const [width, depth] = SIZES[kind];
  return { x: site.x, z: site.z, width, depth, facing: site.facing, storeys: 1, walls: 'timber', door: Math.floor(width / 2), chimney: Math.floor(width / 2) };
};

/** Lays a building of `kind` out on `site`, its roof of `roof`. */
export function plan(kind: Civic, site: Site, roof: number, random: () => number): Planned {
  const plot = plotOf(kind, site);
  const { width: W, depth: D } = plot;
  const ground = (u: number, v: number) => site.groundAt(...cellOf(plot, u, v));
  let floor = -Infinity;
  for (let v = 0; v < D; v++) for (let u = 0; u < W; u++) floor = Math.max(floor, ground(u, v));
  const cells = new Map<string, Cell>();
  const set = (u: number, y: number, v: number, kind: number) => {
    const [x, z] = cellOf(plot, u, v);
    cells.set(`${x},${y},${z}`, { at: [x, y, z], kind });
  };
  const local = (u: number, v: number): Point => {
    const [x, z] = cellOf(plot, Math.floor(u), Math.floor(v));
    const [ax, az] = cellOf(plot, Math.floor(u) + 1, Math.floor(v));
    const [bx, bz] = cellOf(plot, Math.floor(u), Math.floor(v) + 1);
    const [fu, fv] = [u - Math.floor(u), v - Math.floor(v)];
    return [x + 0.5 + (ax - x) * fu + (bx - x) * fv, z + 0.5 + (az - z) * fu + (bz - z) * fv];
  };
  /** Footings under columns, from the ground up to the floor: every column of the footprint, or those listed. */
  const footings = (columns?: Point[]) => {
    for (const [u, v] of columns ?? Array.from({ length: W * D }, (_, k) => [k % W, Math.floor(k / W)] as Point)) for (let y = Math.min(ground(u, v), floor) - 1; y < floor; y++) set(u, y, v, Kind.cobble);
  };
  /** A gable roof from `eave` up, its ridge front to back, over cells `-1` to `W` across and `-1` to `D` back, with gables of `end` at the front and back. */
  const gable = (eave: number, kind: number, end: number) => {
    for (let k = 0; k - 1 <= W - k; k++) {
      const [left, right] = [k - 1, W - k];
      for (let v = -1; v <= D; v++) {
        set(left, eave + k, v, kind);
        set(right, eave + k, v, kind);
      }
      for (const v of [0, D - 1]) for (let u = left + 1; u < right; u++) set(u, eave + k, v, end);
    }
  };
  const stands: Planned['stands'] = [];
  let lamp: V3 | undefined;
  let smoke: V3 | undefined;
  let top = floor + 4;

  if (kind === 'well') {
    footings();
    for (let v = 0; v < 3; v++) for (let u = 0; u < 3; u++) if (u !== 1 || v !== 1) set(u, floor, v, Kind.stone);
    for (let y = floor - 4; y <= floor; y++) set(1, y, 1, y === floor - 4 ? Kind.basalt : Kind.air);
    for (const u of [0, 2]) for (let y = floor + 1; y <= floor + 2; y++) set(u, y, 1, Kind.wood);
    set(1, floor + 3, 1, Kind.plank);
    for (let v = 0; v < 3; v++) {
      set(0, floor + 3, v, roof);
      set(2, floor + 3, v, roof);
      set(1, floor + 4, v, roof);
    }
    top = floor + 4;
    stands.push({ at: local(1, -0.6), y: floor, face: local(1, 1) }, { at: local(-0.7, 1), y: floor, face: local(1, 1) });
  } else if (kind === 'boatshed') {
    footings();
    for (let v = 1; v < D - 1; v++) for (let u = 1; u < W - 1; u++) set(u, floor - 1, v, Kind.plank);
    for (let y = floor; y < floor + 3; y++) {
      for (let v = 0; v < D; v++) for (const u of [0, W - 1]) set(u, y, v, v === 0 || v === 3 || v === D - 1 ? Kind.wood : Kind.plank);
      for (let u = 1; u < W - 1; u++) set(u, y, D - 1, Kind.plank);
    }
    for (let v = 0; v < D; v++) for (const u of [0, W - 1]) set(u, floor + 3, v, Kind.plank);
    gable(floor + 3, roof, Kind.plank);
    top = floor + 3 + Math.ceil(W / 2);
    stands.push({ at: local(2, 2.2), y: floor, face: local(2, 3.5) }, { at: local(-1.5, -1.5), y: ground(0, 0), face: local(-1.5, -3) });
  } else if (kind === 'sawpit') {
    footings();
    for (let v = 0; v < D; v++) for (let u = 0; u < W; u++) set(u, floor - 1, v, u === 1 && v > 0 && v < D - 1 ? Kind.air : Kind.plank);
    for (let v = 1; v < D - 1; v++) set(1, floor - 2, v, Kind.air);
    for (let v = 1; v < D - 1; v++) for (const u of [0, 2]) set(u, floor - 2, v, Kind.plank);
    for (const v of [0, D - 1]) set(1, floor - 2, v, Kind.plank);
    top = floor + 2;
    stands.push({ at: local(1, 2.2), y: floor + 0.75, face: local(1, 4) }, { at: local(1, 3.6), y: floor - 2, face: local(1, 2) });
  } else if (kind === 'smithy') {
    footings();
    for (let v = 1; v < D; v++) for (let u = 1; u < W - 1; u++) set(u, floor - 1, v, Kind.cobble);
    for (let y = floor; y < floor + 3; y++) {
      for (let v = 1; v < D; v++) for (const u of [0, W - 1]) set(u, y, v, v === D - 1 ? Kind.stone : Kind.cobble);
      for (let u = 1; u < W - 1; u++) set(u, y, D - 1, Kind.cobble);
      for (const u of [0, W - 1]) set(u, y, 0, Kind.wood);
    }
    // The forge against the back wall: its coals between two blocks, a hood over them
    const back = D - 2;
    set(1, floor, back, Kind.stone);
    set(3, floor, back, Kind.stone);
    lamp = [cellOf(plot, 2, back)[0], floor, cellOf(plot, 2, back)[1]];
    for (let u = 1; u < 4; u++) set(u, floor + 2, back, Kind.cobble);
    for (let v = 0; v < D; v++) for (const u of [0, W - 1]) set(u, floor + 3, v, Kind.plank);
    gable(floor + 3, roof, Kind.cobble);
    for (let u = 0; u < W; u++) set(u, floor + 3, 0, Kind.plank);
    for (let y = floor + 3; y <= floor + 3 + Math.ceil(W / 2) + 1; y++) set(2, y, D - 1, Kind.stone);
    const [sx, sz] = cellOf(plot, 2, D - 1);
    smoke = [sx + 0.5, floor + 3 + Math.ceil(W / 2) + 2.2, sz + 0.5];
    top = floor + 3 + Math.ceil(W / 2) + 1;
    stands.push({ at: local(2.6, 1.4), y: floor, face: local(1.6, 1.6) });
  } else if (kind === 'granary') {
    const staddles: Point[] = [
      [0, 0],
      [W - 1, 0],
      [0, D - 1],
      [W - 1, D - 1],
      [1, -1],
    ];
    footings(staddles);
    for (const [u, v] of staddles) set(u, floor, v, Kind.stone);
    for (let v = 0; v < D; v++) for (let u = 0; u < W; u++) set(u, floor + 1, v, Kind.plank);
    for (let y = floor + 2; y < floor + 5; y++) {
      for (let v = 0; v < D; v++) {
        for (let u = 0; u < W; u++) {
          if (u > 0 && u < W - 1 && v > 0 && v < D - 1) continue;
          const post = (u === 0 || u === W - 1) && (v === 0 || v === D - 1);
          set(u, y, v, post || y === floor + 4 ? Kind.plank : Kind.daub);
        }
      }
    }
    set(1, floor + 2, 0, Kind.air);
    set(1, floor + 3, 0, Kind.air);
    gable(floor + 5, roof, Kind.daub);
    top = floor + 5 + Math.ceil(W / 2);
    stands.push({ at: local(1, -1.6), y: floor, face: local(1, 0) });
  } else {
    for (let v = 0; v < D; v++) for (let u = 0; u < W; u++) set(u, floor - 1, v, Kind.cobble);
    footings();
    for (let u = 0; u < W; u++) set(u, floor, 1, Kind.stone);
    set(1, floor + 1, 1, Kind.cobble);
    lamp = [cellOf(plot, 1, 1)[0], floor + 2, cellOf(plot, 1, 1)[1]];
    for (const u of [0, 2]) for (let y = floor + 1; y <= floor + 3; y++) set(u, y, 1, Kind.wood);
    for (let u = -1; u <= W; u++) {
      set(u, floor + 4, 1, Kind.plank);
      for (let v = 0; v < 3; v++) set(u, floor + 5, v, roof);
      set(u, floor + 6, 1, roof);
    }
    top = floor + 6;
    const spread = random() < 0.5 ? -1 : 1;
    stands.push({ at: local(1, -1.2), y: floor, face: local(1, 1) }, { at: local(1 + spread * 0.9, -1.4), y: floor, face: local(1, 1) });
  }

  // Air over the footprint and a cell round it from the floor up, clearing turf, scrub and any tree
  const clearing: Cell[] = [];
  for (let v = -1; v <= D; v++) {
    for (let u = -1; u <= W; u++) {
      const [x, z] = cellOf(plot, u, v);
      for (let y = floor; y <= top + 1; y++) if (!cells.has(`${x},${y},${z}`)) clearing.push({ at: [x, y, z], kind: Kind.air });
    }
  }
  const all = [...cells.values()];
  if (lamp) all.push({ at: lamp, kind: Kind.air });
  const under = all.filter(({ at }) => at[1] < floor);
  const over = all.filter(({ at }) => at[1] >= floor);
  const heights = [...new Set(over.map(({ at }) => at[1]))].sort((a, b) => a - b);
  const layers = [[...clearing, ...under], ...heights.map((y) => over.filter(({ at }) => at[1] === y))];
  const columns = new Set<number>();
  for (let v = 0; v < D; v++) for (let u = 0; u < W; u++) columns.add(columnKey(...cellOf(plot, u, v)));
  return { kind, plot, floor, layers, columns, stands, lamp, smoke };
}
