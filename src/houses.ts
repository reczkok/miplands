import { Mode, type Shape } from './blocks.ts';
import { Kind, SEA } from './cells.ts';
import { looks } from './look.ts';

/**
 * A town's buildings from one grammar: each use (a cottage, a longhouse, a hall of two storeys, a
 * house with a lean-to workroom, a well, a smithy, a sawpit, a boat shed, a granary, market stalls,
 * a shrine) lays its walls, openings and roof in the materials and roof shape of its style, the
 * land's, on a base the ground under it asks for: stepped footings, a byre storey cut into a bank,
 * or stilts over the water's edge. Every cell knows the course it is laid in, so any use goes up
 * course by course, and the far stand-in follows from the same plan.
 */

type V3 = [number, number, number];

/** A storey's height in cells: a door two cells tall and a beam over it. */
export const STOREY = 3;

/** How a building's walls are made. */
export type Walls = 'timber' | 'stone' | 'mixed' | 'cabin' | 'adobe';
/** What a building is for. */
export type Use = 'cottage' | 'longhouse' | 'hall' | 'workroom' | 'well' | 'smithy' | 'sawpit' | 'boatshed' | 'granary' | 'stalls' | 'shrine' | 'mill' | 'chapel';
/** The land's way of building, from its biome. */
export type Style = 'meadow' | 'woods' | 'coast' | 'dry' | 'high' | 'snow';
/** What a building stands on: footings stepped down the slope, a storey cut into a bank, or stilts over water. */
export type Base = 'footing' | 'bank' | 'stilts';

/** The uses people live in. */
export const DWELLINGS_USES: readonly Use[] = ['cottage', 'longhouse', 'hall', 'workroom'];
export const dwelt = (use: Use) => DWELLINGS_USES.includes(use);

/** A style's walls and roof: its material, its rise per cell of run, and its eaves' overhang. */
export interface Look {
  walls: Walls;
  roof: number;
  pitch: number;
  eave: number;
  /** A flat earth roof behind a parapet, in place of a pitched one. */
  flat: boolean;
  /** Snow lying on the roof's upper rows. */
  snow: boolean;
}

/**
 * The styles, after the research's cell sketches (`research-2026-11-22/buildings.md`): meadow timber
 * and thatch at 1:1; woods logs and steep shingles; coast stone and slate, low and without eaves
 * against the wind; dry earth walls and flat roofs; high ground a stone storey under timber and a
 * broad low roof with deep eaves; snow country the same, steep, with snow on its roofs.
 */
export const STYLES: Record<Style, Look> = {
  meadow: { walls: 'timber', roof: Kind.thatch, pitch: 1, eave: 1, flat: false, snow: false },
  woods: { walls: 'cabin', roof: Kind.shingle, pitch: 1.5, eave: 1, flat: false, snow: false },
  coast: { walls: 'stone', roof: Kind.slate, pitch: 0.67, eave: 0, flat: false, snow: false },
  dry: { walls: 'adobe', roof: Kind.adobe, pitch: 0, eave: 0, flat: true, snow: false },
  high: { walls: 'mixed', roof: Kind.shingle, pitch: 0.5, eave: 2, flat: false, snow: false },
  snow: { walls: 'mixed', roof: Kind.slate, pitch: 1.5, eave: 1, flat: false, snow: true },
};

/** The across and back directions of a plot's local cells for each facing, its front towards `-back`. */
const AXES = [
  { across: [1, 0], back: [0, 1] },
  { across: [0, 1], back: [-1, 0] },
  { across: [-1, 0], back: [0, -1] },
  { across: [0, -1], back: [1, 0] },
] as const;

export interface Plot {
  /** The world column of the front left corner, local cell (0, 0). */
  x: number;
  z: number;
  /** Cells across the front and from front to back. */
  width: number;
  depth: number;
  /** Which way the front faces: towards -z, +x, +z or -x. */
  facing: 0 | 1 | 2 | 3;
  storeys: 1 | 2;
  walls: Walls;
  /** The door's cell across the front, and the chimney's across the back. */
  door: number;
  chimney: number;
  /** What it is for, a cottage by default; its style, else the town's roof over `walls`; and its base, footings by default. */
  use?: Use;
  style?: Style;
  base?: Base;
  /** A bank's lower storey or the air under stilts, in cells from the lowest floor to the main one. */
  under?: number;
  /** Its roof's material, rise per cell of run, and whether its ridge runs across the front; else its style's, front to back. */
  roof?: number;
  pitch?: number;
  across?: boolean;
  /** What its footings and chimney are laid in: stone by default, timber where the town has none. */
  footing?: number;
  /** A mill's power: sails on a tower on high ground, or a wheel in the water behind it, the mill on stilts. */
  mill?: 'wind' | 'water';
  /** The height in the world a chapel's tower reaches at least, a few cells past the town's other roofs. */
  reach?: number;
  /**
   * How far a building being built has gone, in courses up from its lowest; one without it stands
   * finished. `coursesOf` gives the courses in all.
   */
  courses?: number;
  /** The courses of a lived-in house that keep their windows while an upper floor goes on. */
  kept?: number;
}

/** A box of a building's far stand-in: its middle, its size across, up and back, and its shape and kind. */
export interface Proxy {
  at: V3;
  size: V3;
  shape: 'box' | 'gable';
  kind: number;
  /** A gable whose ridge runs across the front rather than back. */
  across?: boolean;
}

export interface House {
  plot: Plot;
  shapes: Shape[];
  /** The height of the main floor, the first air cell inside. */
  floor: number;
  /** The top of the walls, where the roof starts. */
  eave: number;
  /** The walled body across and back, from local cell (0, 0); a lean-to or jetty stands outside it. */
  body: { width: number; depth: number };
  /** The cell in front of the door, on the ground, and where the chimney's smoke leaves it. */
  door: V3;
  smoke?: V3;
  /** Every column under the building, as world keys `columnKey` makes. */
  columns: Set<number>;
  /** The highest cell it fills, plus one. */
  top: number;
  /** Its windows: the middle of each window cell's outer face, the way it faces, and the cell. */
  windows: { at: V3; out: [number, number]; cell: V3 }[];
  /** Its far stand-in. */
  proxy: Proxy[];
  /** Its roof's material. */
  roof: number;
}

export const columnKey = (x: number, z: number) => (x + 32768) * 65536 + z + 32768;

/** Where local cell `u, v` of a plot lies in the world. */
export function cellOf(plot: Plot, u: number, v: number): [number, number] {
  const { across, back } = AXES[plot.facing];
  return [plot.x + u * across[0] + v * back[0], plot.z + u * across[1] + v * back[1]];
}

/** The world point at local point `u, v` of a plot, a cell's middle at `u + 0.5, v + 0.5`. */
export function pointOf(plot: Plot, u: number, v: number): [number, number] {
  const { across, back } = AXES[plot.facing];
  const [x, z] = cellOf(plot, 0, 0);
  return [x + 0.5 + (u - 0.5) * across[0] + (v - 0.5) * back[0], z + 0.5 + (u - 0.5) * across[1] + (v - 0.5) * back[1]];
}

/** The local cell of a plot that a world column lies in. */
export function localOf(plot: Plot, x: number, z: number): [number, number] {
  const { across, back } = AXES[plot.facing];
  const [dx, dz] = [x - plot.x, z - plot.z];
  return [dx * across[0] + dz * across[1], dx * back[0] + dz * back[1]];
}

/** The world point at the middle of a plot's footprint. */
export function middleOf(plot: Plot): [number, number] {
  const [ax, az] = cellOf(plot, 0, 0);
  const [bx, bz] = cellOf(plot, plot.width - 1, plot.depth - 1);
  return [(ax + bx) / 2 + 0.5, (az + bz) / 2 + 0.5];
}

/** The floor a plot needs on ground `groundAt`: the highest ground under it, so the footings step down the slope. */
export function floorOf(plot: Plot, groundAt: (x: number, z: number) => number) {
  let high = -Infinity;
  for (let v = 0; v < plot.depth; v++) for (let u = 0; u < plot.width; u++) high = Math.max(high, groundAt(...cellOf(plot, u, v)));
  return high;
}

/** The most a plot's ground may rise across it: a bank's storey takes up to six, footings three. */
export const riseOf = (plot: Plot) => (plot.use && dwelt(plot.use) ? 6 : 3);
/** Whether a plot may stand partly over water: a boat shed always, a house on stilts. */
export const wades = (plot: Plot) => plot.use === 'boatshed' || plot.base === 'stilts';

/** A plot's walls and roof: its style's, or for a plot without one the town's roof over its walls. */
export function lookOf(plot: Plot, roof: number): Look {
  const look = plot.style ? STYLES[plot.style] : { walls: plot.walls, roof, pitch: 1, eave: 1, flat: false, snow: false };
  return { ...look, walls: plot.walls, roof: plot.roof ?? look.roof, pitch: plot.pitch ?? look.pitch };
}

const totals = new Map<string, number>();
const keyOf = (plot: Plot) => [plot.x, plot.z, plot.width, plot.depth, plot.facing, plot.storeys, plot.walls, plot.use, plot.style, plot.base, plot.under, plot.roof, plot.pitch, plot.across, plot.mill, plot.reach].join();

/** The courses a plot's building takes to raise, from its lowest course to its chimney's top. */
export function coursesOf(plot: Plot) {
  const known = totals.get(keyOf(plot));
  if (known !== undefined) return known;
  houseOf({ ...plot, courses: undefined, kept: undefined }, () => 0, Kind.thatch);
  return totals.get(keyOf(plot))!;
}

/**
 * A building's cells, kind by world cell, laid out from its plot as far as it is built, then cut
 * into one shape a kind over air that clears its footprint up to `clearTo` at least.
 */
export function houseOf(plot: Plot, groundAt: (x: number, z: number) => number, roof: number, clearTo = 0): House {
  const use = plot.use ?? 'cottage';
  const look = lookOf(plot, roof);
  const base = plot.base ?? 'footing';
  const under = base === 'footing' ? 0 : (plot.under ?? 0);
  const { width: W, depth: D } = plot;
  const ground = (u: number, v: number) => groundAt(...cellOf(plot, u, v));
  // The main floor: over the highest ground, over the water's top on stilts, and down by a bank's storey
  let floor = floorOf(plot, groundAt);
  if (base === 'stilts' || use === 'boatshed') floor = Math.max(floor, SEA + (use === 'boatshed' ? 1 : 3));
  if (use === 'boatshed') floor = Math.min(floor, SEA + 3);
  const low = floor - under;
  const inset = looks('depth-b');
  const cells = new Map<string, { at: V3; kind: number; order: number; shut?: number }>();
  const panes = new Map<string, { at: V3; out: [number, number] }>();
  const courses = plot.courses ?? Infinity;
  const kept = plot.kept ?? 0;
  const [mu, mv] = [(W - 1) / 2, (D - 1) / 2];
  /** The course a cell is laid in: its height over the lowest floor, and round the footprint within a course. */
  const orderOf = (u: number, y: number, v: number) => y - low + (Math.atan2(v - mv, u - mu) + Math.PI) / (Math.PI * 2) * 0.999;
  const put = (u: number, y: number, v: number, kind: number, order = orderOf(u, y, v)) => {
    const [x, z] = cellOf(plot, u, v);
    const key = `${x},${y},${z}`;
    panes.delete(key);
    cells.set(key, { at: [x, y, z], kind, order });
  };
  const remove = (u: number, y: number, v: number) => put(u, y, v, Kind.air);
  const kindAt = (u: number, y: number, v: number) => {
    const [x, z] = cellOf(plot, u, v);
    return cells.get(`${x},${y},${z}`)?.kind;
  };
  /** A window into a wall cell facing `out`: laid as the wall until the building is finished. */
  const window = (u: number, y: number, v: number, out: [number, number]) => {
    const [x, z] = cellOf(plot, u, v);
    const key = `${x},${y},${z}`;
    const wall = cells.get(key);
    if (!wall || wall.kind === Kind.air) return;
    cells.set(key, { at: [x, y, z], kind: inset ? Kind.air : Kind.window, order: wall.order, shut: wall.kind });
    panes.set(key, { at: [x, y, z], out });
  };
  const { across, back } = AXES[plot.facing];
  /** A local direction turned to the world's. */
  const world = (du: number, dv: number): [number, number] => [du * across[0] + dv * back[0], du * across[1] + dv * back[1]];
  const proxy: Proxy[] = [];
  const stony = (plot.footing ?? Kind.cobble) === Kind.cobble;
  const footingKind = stony ? Kind.cobble : Kind.plank;
  /** A stand-in box over local cells `u0..u1`, `y0..y1`, `v0..v1`, ends included. */
  const proxied = (u0: number, u1: number, y0: number, y1: number, v0: number, v1: number, kind: number, shape: Proxy['shape'] = 'box') => {
    const [x, z] = pointOf(plot, (u0 + u1 + 1) / 2, (v0 + v1 + 1) / 2);
    proxy.push({ at: [x, (y0 + y1 + 1) / 2, z], size: [u1 - u0 + 1, y1 - y0 + 1, v1 - v0 + 1], shape, kind });
  };

  // Walls, by style, storey and place
  const wallKind = (u: number, y: number, v: number, u0: number, u1: number, v0: number, v1: number) => {
    const storey = Math.floor((y - floor) / STOREY);
    const corner = (u === u0 || u === u1) && (v === v0 || v === v1);
    const course = y - floor;
    const style = look.walls === 'mixed' ? (storey === 0 && (plot.storeys > 1 || course < 2) ? 'stone' : 'timber') : look.walls;
    if (y < floor) return stony ? (corner ? Kind.stone : Kind.cobble) : corner ? Kind.wood : Kind.plank;
    if (style === 'stone') return corner ? Kind.stone : Kind.cobble;
    if (style === 'cabin') return corner ? Kind.wood : Kind.plank;
    if (style === 'adobe') return course === 0 ? Kind.cobble : Kind.adobe;
    const post = corner || (v === v0 || v === v1 ? (u - u0) % 3 === 0 : (v - v0) % 3 === 0);
    const beam = course % STOREY === STOREY - 1;
    return post || beam || look.walls === 'mixed' ? Kind.plank : Kind.daub;
  };
  const gableKind = look.walls === 'stone' ? Kind.cobble : look.walls === 'cabin' || look.walls === 'mixed' ? Kind.plank : look.walls === 'adobe' ? Kind.adobe : Kind.daub;

  /** Footings under local cells `u0..u1, v0..v1` from the ground to the floor, a plank floor inside; on stilts, posts and a deck. */
  const footings = (u0: number, u1: number, v0: number, v1: number, at: number, plinth: number) => {
    for (let v = v0; v <= v1; v++) {
      for (let u = u0; u <= u1; u++) {
        const g = ground(u, v);
        const rim = u === u0 || v === v0 || u === u1 || v === v1;
        if (base === 'stilts' || (use === 'boatshed' && g < at - 1)) {
          // Posts at the corners and every other cell of the rim, braced into the bed; a plank deck
          const post = rim && ((u - u0) % 2 === 0 || u === u1) && ((v - v0) % 2 === 0 || v === v1);
          if (post) for (let y = Math.min(g, at) - 1; y < at - 1; y++) put(u, y, v, Kind.wood, -1);
          if (use !== 'boatshed' || rim) put(u, at - 1, v, Kind.plank, -1);
          continue;
        }
        // Without stone, a timber sill on posts: blocks of wood at the corners and every third cell, the gaps left open
        if (!stony && rim && (u - u0) % 3 !== 0 && (v - v0) % 3 !== 0 && u !== u1 && v !== v1) {
          put(u, at - 1, v, Kind.plank, -1);
          continue;
        }
        for (let y = Math.min(g, at) - 1; y < at + (rim ? plinth - 1 : 0); y++) put(u, y, v, rim ? (stony ? Kind.cobble : Kind.wood) : y < at - 1 ? footingKind : Kind.plank, -1);
      }
    }
  };
  /** Walls round local cells `u0..u1, v0..v1` from `y0` up to `y1`, ends excluded. */
  const walls = (u0: number, u1: number, v0: number, v1: number, y0: number, y1: number, kind?: number) => {
    for (let y = y0; y < y1; y++) {
      for (let u = u0; u <= u1; u++) for (const v of [v0, v1]) put(u, y, v, kind ?? wallKind(u, y, v, u0, u1, v0, v1));
      for (let v = v0 + 1; v < v1; v++) for (const u of [u0, u1]) put(u, y, v, kind ?? wallKind(u, y, v, u0, u1, v0, v1));
    }
  };
  /**
   * A pitched roof over walls `u0..u1, v0..v1` from `eave`, gables under its ends; its ridge runs front
   * to back, or across the front where the plot says, its eaves then over the front and back. Returns its top.
   */
  const pitched = (u0: number, u1: number, v0: number, v1: number, eave: number, over = look.eave, gable = gableKind, across = plot.across === true) => {
    // Across the front, the same roof with the plot's two ways swapped
    const at = across ? (a: number, y: number, b: number, kind: number) => put(b, y, a, kind) : (a: number, y: number, b: number, kind: number) => put(a, y, b, kind);
    const [a0, a1, b0, b1] = across ? [v0, v1, u0, u1] : [u0, u1, v0, v1];
    const heightAt = (e: number) => eave + Math.floor(e * look.pitch + 1e-6);
    let top = eave;
    const ends = Math.min(over, 1);
    for (let a = a0 - over; a <= a1 + over; a++) {
      const e = Math.min(a - (a0 - over), a1 + over - a);
      const high = heightAt(e);
      const lowest = Math.min(heightAt(e - 1) + 1, high);
      for (let y = Math.max(lowest, eave); y <= high; y++) {
        for (let b = b0 - ends; b <= b1 + ends; b++) {
          // Snow lies along the upper rows, the eaves' row left bare
          const snowy = look.snow && y === high && e >= 1 && b > b0 - ends && b < b1 + ends;
          at(a, y, b, snowy ? Kind.snow : look.roof);
        }
      }
      // Under the roof, the gables at the ends and the plates along the sides
      if (a >= a0 && a <= a1) {
        for (let y = eave; y < lowest; y++) {
          for (const b of [b0, b1]) at(a, y, b, gable);
          if (a === a0 || a === a1) for (let b = b0 + 1; b < b1; b++) at(a, y, b, Kind.plank);
        }
      }
      top = Math.max(top, high + 1);
    }
    const span = a1 - a0 + 1 + over * 2;
    const rise = Math.max(1, Math.round((span / 2) * look.pitch));
    if (across) proxied(u0 - ends, u1 + ends, eave, eave + rise - 1, v0 - over, v1 + over, look.roof, 'gable');
    else proxied(u0 - over, u1 + over, eave, eave + rise - 1, v0 - ends, v1 + ends, look.roof, 'gable');
    if (across) proxy[proxy.length - 1]!.across = true;
    return top;
  };
  /** A flat earth roof over `u0..u1, v0..v1` at `y`, a parapet round it but at the back, beam ends out of the sides. */
  const flat = (u0: number, u1: number, v0: number, v1: number, y: number) => {
    for (let v = v0; v <= v1; v++) for (let u = u0; u <= u1; u++) put(u, y, v, Kind.adobe);
    for (let u = u0; u <= u1; u++) put(u, y + 1, v0, Kind.adobe);
    for (let v = v0 + 1; v < v1; v++) for (const u of [u0, u1]) if ((v - v0) % 3 !== 2) put(u, y + 1, v, Kind.adobe);
    proxied(u0, u1, y, y + 1, v0, v1, Kind.adobe);
    return y + 2;
  };
  const roofOver = (u0: number, u1: number, v0: number, v1: number, eave: number, over?: number) =>
    look.flat ? flat(u0, u1, v0, v1, eave) : pitched(u0, u1, v0, v1, eave, over);
  /**
   * A step or two up to a doorway where the ground in front lies low; where it falls faster than a
   * stair within four cells, a stoop of the footing's material: a landing two cells wide level with
   * the floor, and steps down from it straight out to the ground, up to six.
   */
  const stepsTo = (u: number, at: number) => {
    const fill = (u: number, v: number, top: number) => {
      for (let y = ground(u, v) - 1; y < top; y++) put(u, y, v, footingKind, -1);
    };
    if (![1, 2, 3, 4].some((out) => ground(u, -out) < at - out)) {
      for (let out = 1; out <= 2; out++) fill(u, -out, at - out);
      return;
    }
    for (const k of [0, 1]) fill(u + k, -1, at);
    for (let out = 2; out <= 7 && ground(u, -out) < at - out + 1; out++) fill(u, -out, at - out + 1);
  };
  /** A doorway two cells tall, a beam over it, in the wall at local `u, v`. */
  const doorway = (u: number, v: number, at: number, wide = 1) => {
    for (let k = 0; k < wide; k++) for (let y = at; y < at + 2; y++) remove(u + k, y, v);
    for (let k = 0; k < wide; k++) if (kindAt(u + k, at + 2, v) !== undefined) put(u + k, at + 2, v, Kind.plank);
  };
  /** A chimney stack up from `from` at local `u, v` to two cells over `through`. */
  const chimney = (u: number, v: number, from: number, through: number, kind = !stony ? Kind.daub : look.walls === 'cabin' ? Kind.cobble : look.walls === 'adobe' ? Kind.adobe : Kind.stone) => {
    for (let y = from; y <= through + 1; y++) put(u, y, v, kind);
    const [cx, cz] = pointOf(plot, u + 0.5, v + 0.5);
    proxied(u, u, Math.max(from, through - 2), through + 1, v, v, kind);
    return [cx, through + 2.2, cz] as V3;
  };
  /** The height of the roof's surface over a local column, for a chimney passing it. */
  const roofOverAt = (u: number, u0: number, u1: number, eave: number, v = D - 1) =>
    look.flat ? eave + 1 : plot.across ? eave + Math.floor(Math.min(v + look.eave, D - 1 + look.eave - v) * look.pitch + 1e-6) : eave + Math.floor(Math.min(u - (u0 - look.eave), u1 + look.eave - u) * look.pitch + 1e-6);

  let body = { width: W, depth: D };
  let eave = floor + STOREY * plot.storeys;
  let top = eave;
  let smoke: V3 | undefined;
  let door: [number, number] = [plot.door, -1];

  if (dwelt(use)) {
    // The body: the plot, but for a workroom's lean-to along its right side
    const bw = use === 'workroom' ? W - 2 : W;
    body = { width: bw, depth: D };
    plot.door = Math.min(plot.door, bw - 2);
    door = [plot.door, -1];
    const jetty = use === 'hall' && look.walls === 'timber' && plot.storeys === 2 ? 1 : 0;
    const plinth = look.walls === 'cabin' ? 2 : 1;
    footings(0, W - 1, 0, D - 1, floor, plinth);
    if (base === 'bank') {
      // A byre or cellar storey cut into the bank under the house, its door downhill at the front
      walls(0, bw - 1, 0, D - 1, low, floor - 1, undefined);
      for (let y = low; y < floor - 1; y++) for (let v = 1; v < D - 1; v++) for (let u = 1; u < bw - 1; u++) remove(u, y, v);
      for (let v = 0; v < D; v++) for (let u = 0; u < bw; u++) put(u, floor - 1, v, u === 0 || v === 0 || u === bw - 1 || v === D - 1 ? Kind.cobble : Kind.plank);
      doorway(Math.floor(bw / 2) - 1, 0, low, 2);
      window(Math.floor(bw / 2) + 1 < bw - 1 ? Math.floor(bw / 2) + 1 : 1, low + 1, 0, world(0, -1));
      proxied(0, bw - 1, low, floor - 1, 0, D - 1, Kind.cobble);
    }
    // The walls, storey by storey, an upper storey jettied out over the front in timber
    for (let storey = 0; storey < plot.storeys; storey++) {
      const v0 = storey > 0 ? -jetty : 0;
      const y0 = floor + storey * STOREY;
      walls(0, bw - 1, v0, D - 1, y0, y0 + STOREY);
      if (v0 < 0) for (let u = 0; u < bw; u++) put(u, y0 - 1, v0, Kind.plank);
    }
    proxied(0, bw - 1, floor, eave - 1, 0, D - 1, wallKind(1, floor + 1, 0, 0, bw - 1, 0, D - 1));
    // The chimney's place across the back: on the coast up the back gable to its apex, as Maison Cornec's
    const stack = plot.style === 'coast' && !plot.across ? Math.floor((bw - 1) / 2) : Math.min(plot.chimney, bw - 2);
    // The door with a beam over it and steps up to it; over a bank it opens uphill at the back
    if (base === 'bank') {
      doorway(plot.door, D - 1, floor);
      door = [plot.door, D];
    } else {
      doorway(plot.door, 0, floor);
      stepsTo(plot.door, floor);
    }
    // The windows: each storey's front, sides and back
    for (let storey = 0; storey < plot.storeys; storey++) {
      const sill = floor + storey * STOREY + 1;
      const v0 = storey > 0 ? -jetty : 0;
      for (let u = 1; u < bw - 1; u++) {
        const front = storey === 0 ? Math.abs(u - plot.door) >= 2 && (u === 1 || u === bw - 2 || u === Math.floor(bw / 2)) : u % 2 === bw % 2;
        if (front && !(storey === 0 && u === plot.door) && (use !== 'longhouse' || u < bw - 1)) window(u, sill, v0, world(0, -1));
      }
      // A longhouse keeps its windows to its dwelling end; its byre has a wide door in its side
      const sides = use === 'longhouse' ? [2] : D >= 8 ? [2, D - 3] : [Math.floor(D / 2)];
      for (const v of sides) {
        window(0, sill, v, world(-1, 0));
        if (use !== 'workroom') window(bw - 1, sill, v, world(1, 0));
      }
      // An end window in each back bay, either side of the chimney, so the house shows a light from behind too
      for (const u of bw >= 6 ? [1, bw - 2] : [Math.floor(bw / 2)]) if (Math.abs(u - stack) >= 1) window(u, sill, D - 1, world(0, 1));
    }
    if (use === 'longhouse') {
      doorway(0, D - 4, floor);
      doorway(0, D - 3, floor);
    }
    // A workroom: a lean-to along the right side under the main eaves, its own door at the front
    if (use === 'workroom') {
      const [l0, l1] = [bw, W - 1];
      walls(l0 - 1, l1, 1, D - 2, floor, floor + 2, undefined);
      for (let v = 1; v <= D - 2; v++) for (let u = l0; u <= l1 + 1; u++) put(u, floor + 2, v, u === l1 + 1 ? Kind.plank : look.flat ? Kind.adobe : look.roof);
      doorway(l0, 1, floor);
      window(l1, floor + 1, Math.floor(D / 2), world(1, 0));
      proxied(l0, l1 + 1, floor, floor + 2, 1, D - 2, look.flat ? Kind.adobe : look.roof);
    }
    // The roof, over the jetty too; on dry ground an upper storey stands back on the roof below it
    if (look.flat && plot.storeys === 2) {
      // Taos and the ksour: the upper volume set back two cells from the front, the lower roof a terrace
      for (let y = floor + STOREY; y < eave; y++) for (let u = 0; u < bw; u++) for (const v of [0, 1]) remove(u, y, v);
      flat(0, bw - 1, 0, 1, floor + STOREY);
      walls(0, bw - 1, 2, D - 1, floor + STOREY, eave);
      top = flat(0, bw - 1, 2, D - 1, eave);
    } else top = roofOver(0, bw - 1, -jetty, D - 1, eave);
    if (look.flat && plot.storeys === 1) top = Math.max(top, eave + 2);
    if (!look.flat && !plot.across && bw >= 7 && look.pitch >= 1) window(Math.floor(bw / 2), eave + 1, -jetty, world(0, -1));
    // The chimney up the back wall, two cells over the roof where it passes, clear of a back door
    let u = stack;
    if (base === 'bank' && u === plot.door) u = u > 1 ? u - 1 : u + 1;
    const through = roofOverAt(u, 0, bw - 1, eave);
    smoke = chimney(u, D - 1, floor, through);
    top = Math.max(top, through + 2);
  } else if (use === 'smithy') {
    // A stone back wall with the hearth and a tall stack; an open work bay across the front
    footings(0, W - 1, 0, D - 1, floor, 1);
    walls(0, W - 1, 0, D - 1, floor, eave);
    for (let y = floor; y < eave - 1; y++) for (let u = 1; u < W - 1; u++) remove(u, y, 0);
    for (let u = 1; u < W - 1; u++) put(u, eave - 1, 0, Kind.plank);
    for (let y = floor; y < eave; y++) for (let u = 0; u < W; u++) put(u, y, D - 1, u === 0 || u === W - 1 ? Kind.stone : Kind.cobble);
    window(0, floor + 1, Math.floor(D / 2), world(-1, 0));
    // The forge: a raised stone hearth against the back wall
    for (const u of [1, 2]) put(u, floor, D - 2, Kind.stone);
    proxied(0, W - 1, floor, eave - 1, 1, D - 1, Kind.cobble);
    top = roofOver(0, W - 1, 0, D - 1, eave);
    const through = roofOverAt(1, 0, W - 1, eave) + 2;
    smoke = chimney(1, D - 1, floor, through, Kind.stone);
    top = Math.max(top, through + 2);
    door = [Math.floor(W / 2), -1];
  } else if (use === 'sawpit') {
    // A roof on posts over a lined pit two cells deep, a log laid across it in the dressing
    eave = floor + STOREY;
    // On dry ground the posts are peeled poles in the dressing, over footings
    for (const [u, v] of [[0, 0], [W - 1, 0], [0, D - 1], [W - 1, D - 1], [0, Math.floor(D / 2)], [W - 1, Math.floor(D / 2)]] as const) {
      for (let y = Math.min(ground(u, v), floor) - 1; y < (look.flat ? floor : eave); y++) put(u, y, v, y < floor ? Kind.cobble : Kind.wood, y < floor ? -1 : undefined);
    }
    const pu = Math.floor(W / 2);
    for (let v = 1; v < D - 1; v++) {
      for (let y = floor - 3; y < floor; y++) {
        for (const u of [pu - 1, pu + 1]) put(u, y, v, Kind.plank, -1);
        if (v === 1 || v === D - 2) put(pu, y, v, Kind.plank, -1);
      }
      if (v > 1 && v < D - 2) for (let y = floor - 2; y < floor; y++) remove(pu, y, v);
      put(pu, floor - 3, v, Kind.plank, -1);
    }
    if (!look.flat) for (let v = 0; v < D; v++) for (const u of [0, W - 1]) put(u, eave, v, Kind.plank);
    // On dry ground a ramada: posts, beams and a shade of thin poles, all laid in the dressing
    top = look.flat ? eave + 1 : roofOver(0, W - 1, 0, D - 1, eave + 1, Math.min(look.eave, 1));
    door = [pu, -1];
  } else if (use === 'boatshed') {
    // A long shed down to the water, its seaward gable open wide for the boat, a jetty on piles beside it
    footings(0, W - 1, 0, D - 1, floor, 1);
    const kind = look.walls === 'stone' || look.walls === 'adobe' ? undefined : Kind.plank;
    walls(0, W - 1, 0, D - 1, floor, eave, kind);
    for (let y = floor; y < eave; y++) for (let u = 1; u < W - 1; u++) remove(u, y, D - 1);
    for (let u = 1; u < W - 1; u++) put(u, eave - 1, D - 1, Kind.plank);
    doorway(plot.door, 0, floor);
    stepsTo(plot.door, floor);
    window(0, floor + 1, 2, world(-1, 0));
    proxied(0, W - 1, floor, eave - 1, 0, D - 1, kind ?? Kind.cobble);
    top = roofOver(0, W - 1, 0, D - 1, eave);
    // The jetty: a deck a cell over the water out from the open end, on piles every other cell
    const deck = SEA + 1;
    for (let v = D; v < D + 6; v++) {
      for (const u of [W, W + 1]) {
        put(u, deck - 1, v, Kind.plank);
        if ((v - D) % 2 === 1) for (let y = Math.min(ground(u, v), deck) - 1; y < deck - 1; y++) put(u, y, v, Kind.wood);
      }
    }
    // A stone quay along the water's edge either side of the shed
    for (const u of [-2, -1, W, W + 1]) {
      for (let v = 0; v < D + 1; v++) {
        if (ground(u, v) > SEA || (v > 0 && ground(u, v - 1) <= SEA)) continue;
        for (let y = ground(u, v) - 1; y < deck; y++) put(u, y, v, Kind.cobble, -1);
      }
    }
    proxied(W, W + 1, deck - 1, deck - 1, D, D + 5, Kind.plank);
  } else if (use === 'granary') {
    // A blank boarded store raised on staddle stones, air under it, its door up a step at the front
    const lift = 2;
    floor = floorOf(plot, groundAt) + lift;
    eave = floor + STOREY;
    for (const [u, v] of [[0, 0], [W - 1, 0], [0, D - 1], [W - 1, D - 1], [Math.floor(W / 2), 0], [Math.floor(W / 2), D - 1], [0, Math.floor(D / 2)], [W - 1, Math.floor(D / 2)]] as const) {
      for (let y = ground(u, v) - 1; y < floor - 2; y++) put(u, y, v, Kind.cobble, -1);
    }
    for (let v = 0; v < D; v++) for (let u = 0; u < W; u++) put(u, floor - 1, v, Kind.plank);
    walls(0, W - 1, 0, D - 1, floor, eave, Kind.plank);
    for (const [u, v] of [[0, 0], [W - 1, 0], [0, D - 1], [W - 1, D - 1]] as const) for (let y = floor; y < eave; y++) put(u, y, v, Kind.wood);
    doorway(plot.door, 0, floor);
    proxied(0, W - 1, floor - 1, eave - 1, 0, D - 1, Kind.plank);
    top = roofOver(0, W - 1, 0, D - 1, eave);
  } else if (use === 'stalls') {
    // A row of stalls: a counter at the front, posts, and the canopies in the dressing
    eave = floor + 2;
    footings(0, W - 1, 0, D - 1, floor, 0);
    // Bays three cells wide sharing their posts, the back posts a cell taller for the canopy's fall, a counter between
    for (let u = 0; u < W; u++) {
      if (u % 3 === 0) {
        for (let y = floor; y < floor + 2; y++) put(u, y, 0, Kind.wood);
        for (let y = floor; y < floor + 3; y++) put(u, y, D - 1, Kind.wood);
      } else put(u, floor, 0, Kind.plank);
    }
    proxied(0, W - 1, floor, floor + 2, 0, D - 1, Kind.plank);
    top = floor + 4;
    door = [1, -1];
  } else if (use === 'shrine') {
    // A stone block with a deep niche in its face under a small steep roof, an upright on the ridge
    eave = floor + 2;
    footings(0, W - 1, 0, D - 1, floor, 1);
    for (let y = floor; y < eave; y++) for (let v = 0; v < D; v++) for (let u = 0; u < W; u++) put(u, y, v, u === 1 && v < D - 1 && y > floor ? Kind.air : Kind.cobble);
    proxied(0, W - 1, floor, eave - 1, 0, D - 1, Kind.cobble);
    top = pitched(0, W - 1, 0, D - 1, eave, 0, Kind.cobble);
    for (let y = top; y < top + 2; y++) put(1, y, Math.floor(D / 2), Kind.wood);
    top += 2;
    door = [1, -1];
  } else if (use === 'mill' && plot.mill === 'wind') {
    // A tower mill: two storeys of the town's walls, a gallery round a narrower third, a cap turned to the
    // wind with the sails on its front in the dressing
    footings(0, W - 1, 0, D - 1, floor, 1);
    walls(0, W - 1, 0, D - 1, floor, floor + 2 * STOREY);
    for (let v = 0; v < D; v++) for (let u = 0; u < W; u++) put(u, floor + 2 * STOREY, v, Kind.plank);
    eave = floor + 3 * STOREY + 1;
    walls(1, W - 2, 1, D - 2, floor + 2 * STOREY + 1, eave);
    doorway(Math.floor(W / 2), 0, floor);
    stepsTo(Math.floor(W / 2), floor);
    for (const y of [floor + 1, floor + STOREY + 1]) {
      window(0, y, Math.floor(D / 2), world(-1, 0));
      window(W - 1, y, Math.floor(D / 2), world(1, 0));
    }
    window(Math.floor(W / 2), floor + STOREY + 1, 0, world(0, -1));
    proxied(0, W - 1, floor, floor + 2 * STOREY, 0, D - 1, wallKind(1, floor + 1, 0, 0, W - 1, 0, D - 1));
    proxied(1, W - 2, floor + 2 * STOREY + 1, eave - 1, 1, D - 2, gableKind);
    top = pitched(1, W - 2, 1, D - 2, eave, 1, gableKind, false);
    door = [Math.floor(W / 2), -1];
  } else if (use === 'mill') {
    // A water mill: a house of the town's walls on the bank, its back over the water where the wheel turns
    footings(0, W - 1, 0, D - 1, floor, 1);
    walls(0, W - 1, 0, D - 1, floor, eave);
    doorway(plot.door, 0, floor);
    stepsTo(plot.door, floor);
    for (const v of [2, D - 3]) for (const u of [0, W - 1]) window(u, floor + 1, v, world(u === 0 ? -1 : 1, 0));
    window(W - 2, floor + 1, 0, world(0, -1));
    proxied(0, W - 1, floor, eave - 1, 0, D - 1, wallKind(1, floor + 1, 0, 0, W - 1, 0, D - 1));
    top = roofOver(0, W - 1, 0, D - 1, eave);
  } else if (use === 'chapel') {
    // A tall hall with its gable and a wide door to the street, high windows down its sides, a round
    // one over the door and a tower over the door, the town's landmark; on dry ground a flat roof
    // behind a front wall that holds the bell, between two towers
    eave = floor + 5;
    footings(0, W - 1, 0, D - 1, floor, 1);
    walls(0, W - 1, 0, D - 1, floor, eave);
    const mid = Math.floor(W / 2);
    for (let y = floor; y < floor + 3; y++) remove(mid, y, 0);
    put(mid, floor + 3, 0, Kind.plank);
    stepsTo(mid, floor);
    for (let v = 2; v < D - 1; v += 3) for (const u of [0, W - 1]) for (const y of [floor + 1, floor + 2]) window(u, y, v, world(u === 0 ? -1 : 1, 0));
    window(mid, floor + 4, 0, world(0, -1));
    window(mid, floor + 2, D - 1, world(0, 1));
    proxied(0, W - 1, floor, eave - 1, 0, D - 1, wallKind(1, floor + 1, 0, 0, W - 1, 0, D - 1));
    // The towers rise 2 to 2.6 times a house's height, past the town's other roofs to `reach` where that stays within it
    const reach = Math.min(floor + 18, plot.reach ?? 0);
    if (look.flat) {
      top = flat(0, W - 1, 0, D - 1, eave);
      for (let y = eave + 1; y < eave + 5; y++) for (let u = 1; u < W - 1; u++) put(u, y, 0, Kind.adobe);
      for (let y = eave + 2; y < eave + 4; y++) remove(mid, y, 0);
      // Two towers three across at the front corners, each with a belfry open to the front and its
      // outer side and merlons at its corners
      const belfry = Math.max(floor + 10, Math.min(reach - 4, floor + 13));
      for (const u0 of [0, W - 3]) {
        const out = u0 === 0 ? 0 : W - 1;
        for (let y = eave + 1; y < belfry + 3; y++) {
          for (let v = 0; v < 3; v++) {
            for (let u = u0; u < u0 + 3; u++) {
              const open = y >= belfry && y < belfry + 2 && ((u === u0 + 1 && v !== 2) || (u === out && v === 1));
              if (open) remove(u, y, v);
              else put(u, y, v, Kind.adobe);
            }
          }
        }
        for (const v of [0, 2]) for (const u of [u0, u0 + 2]) put(u, belfry + 3, v, Kind.adobe);
        proxied(u0, u0 + 2, eave + 1, belfry + 2, 0, 2, Kind.adobe);
      }
      top = belfry + 4;
    } else {
      top = pitched(0, W - 1, 0, D - 1, eave, look.eave, gableKind, false);
      // A square stone tower five across over the door, through the roof and past the ridge to a
      // belfry open between its corner piers, under a pyramid cap that overhangs it
      const apex = eave + Math.floor((mid + look.eave) * look.pitch + 1e-6);
      const belfry = Math.max(apex + 2, floor + 10, reach - 7);
      const corner = (u: number, v: number) => Math.abs(u - mid) === 2 && (v === 0 || v === 4);
      const tower = (u: number, v: number) => (stony ? (corner(u, v) ? Kind.stone : Kind.cobble) : wallKind(u - mid + 2, floor + 1, v, 0, 4, 0, 4));
      for (let y = eave; y < belfry + 3; y++) {
        for (let v = 0; v < 5; v++) {
          for (let u = mid - 2; u <= mid + 2; u++) {
            if (y >= belfry && y < belfry + 2 && !corner(u, v)) remove(u, y, v);
            else put(u, y, v, tower(u, v));
          }
        }
      }
      for (let ring = 3; ring >= 0; ring--) {
        for (let v = 2 - ring; v <= 2 + ring; v++) for (let u = mid - ring; u <= mid + ring; u++) put(u, belfry + 6 - ring, v, look.roof);
      }
      proxied(mid - 2, mid + 2, eave, belfry + 2, 0, 4, tower(mid - 1, 0));
      proxied(mid - 3, mid + 3, belfry + 3, belfry + 4, -1, 5, look.roof);
      top = Math.max(top, belfry + 7);
    }
    door = [mid, -1];
  } else if (use === 'well') {
    // A stone coping round a dark mouth, a trough beside it; the hoist and its roof in the dressing
    eave = floor + 1;
    for (let v = 0; v < 3; v++) {
      for (let u = 0; u < 3; u++) {
        for (let y = Math.min(ground(u, v), floor) - 1; y < floor; y++) put(u, y, v, Kind.cobble, -1);
        if (u !== 1 || v !== 1) put(u, floor, v, Kind.stone);
      }
    }
    for (let y = floor - 3; y <= floor; y++) remove(1, y, 1);
    for (let v = 0; v < 3; v++) {
      for (let y = Math.min(ground(W - 1, v), floor) - 1; y < floor; y++) put(W - 1, y, v, Kind.cobble, -1);
      if (v !== 1) put(W - 1, floor, v, Kind.plank);
    }
    put(W - 1, floor, 1, Kind.plank);
    proxied(0, 2, floor, floor, 0, 2, Kind.stone);
    top = floor + 4;
    door = [1, -1];
  }

  if (base === 'stilts' && dwelt(use)) {
    // On stilts the way in is a ramp of planks from the ground in front up to the door
    for (let out = 1; out <= 3; out++) {
      const g = ground(plot.door, -out);
      if (g >= floor - out + 1) break;
      put(plot.door, floor - out, -out, Kind.plank, -1);
    }
  }

  // The total courses, and what of them is laid: windows wait for the finish or the kept courses
  const total = Math.ceil(Math.max(...[...cells.values()].map((cell) => cell.order + 1)));
  totals.set(keyOf(plot), total);
  const finished = courses >= total;
  const laid = new Map<string, { at: V3; kind: number }>();
  for (const [key, cell] of cells) {
    if (cell.order >= courses) continue;
    const open = cell.shut !== undefined && !(finished || cell.at[1] - floor < kept);
    laid.set(key, { at: cell.at, kind: open ? cell.shut! : cell.kind });
    if (open) panes.delete(key);
  }
  if (!finished) smoke = undefined;

  const columns = new Set<number>();
  for (const { at } of laid.values()) columns.add(columnKey(at[0], at[2]));
  for (let v = 0; v < D; v++) for (let u = 0; u < W; u++) columns.add(columnKey(...cellOf(plot, u, v)));
  const [dx, dz] = cellOf(plot, door[0], door[1]);
  const windows = [...panes.values()].map(({ at, out }) => ({ at: [at[0] + 0.5 + out[0] * 0.5, at[1] + 0.5, at[2] + 0.5 + out[1] * 0.5] as V3, out, cell: at }));
  const highest = Math.max(top, ...[...laid.values()].map((cell) => cell.at[1] + 1));
  return {
    plot,
    shapes: shapesOf(laid, plot, floor, Math.max(highest, clearTo)),
    floor,
    eave,
    body,
    door: [dx + 0.5, groundAt(dx, dz), dz + 0.5],
    smoke,
    columns,
    top: highest,
    windows,
    proxy,
    roof: look.roof,
  };
}

/**
 * The shapes that lay a building: air over its footprint and a cell round it from its lowest floor
 * up, clearing the slope and any tree there, and the air cells it cuts below; then one shape a kind.
 */
function shapesOf(cells: Map<string, { at: V3; kind: number }>, plot: Plot, floor: number, top: number): Shape[] {
  const all = [...cells.values()];
  const [ax, az] = cellOf(plot, -1, -2);
  const [bx, bz] = cellOf(plot, plot.width, plot.depth);
  const min: V3 = [Math.min(ax, bx, ...all.map((c) => c.at[0])), Math.min(floor, ...all.map((c) => c.at[1])), Math.min(az, bz, ...all.map((c) => c.at[2]))];
  const max: V3 = [Math.max(ax, bx, ...all.map((c) => c.at[0])), Math.max(top, ...all.map((c) => c.at[1])), Math.max(az, bz, ...all.map((c) => c.at[2]))];
  const size: V3 = [max[0] - min[0] + 1, max[1] - min[1] + 1, max[2] - min[2] + 1];
  const shapes: Shape[] = [];
  const clear = boxShape(min, size, Kind.air);
  const [lx, lz] = [Math.min(ax, bx), Math.min(az, bz)];
  const [hx, hz] = [Math.max(ax, bx), Math.max(az, bz)];
  for (let y = floor; y <= max[1]; y++) for (let z = lz; z <= hz; z++) for (let x = lx; x <= hx; x++) mark(clear, x, y, z);
  for (const { at, kind } of all) if (kind === Kind.air) mark(clear, ...at);
  shapes.push(clear);
  const kinds = new Map<number, Shape>();
  for (const { at, kind } of all) {
    if (kind === Kind.air) continue;
    let shape = kinds.get(kind);
    if (!shape) kinds.set(kind, (shape = boxShape(min, size, kind)));
    mark(shape, ...at);
  }
  // Air cells, the doors and the pits, stay cleared: the clearing covers them
  return [...shapes, ...kinds.values()];
}

/** An empty shape of `kind` over a box, laid in every cell it marks. */
export function boxShape(min: V3, size: V3, kind: number, mode: number = Mode.all): Shape {
  return { min, size, kind, mode, bits: new Uint32Array(Math.ceil((size[0] * size[1] * size[2]) / 32)) };
}

/** Marks a world cell in a shape's box, if inside it. */
export function mark(shape: Shape, x: number, y: number, z: number) {
  const [lx, ly, lz] = [x - shape.min[0], y - shape.min[1], z - shape.min[2]];
  if (lx < 0 || ly < 0 || lz < 0 || lx >= shape.size[0] || ly >= shape.size[1] || lz >= shape.size[2]) return;
  const bit = lx + shape.size[0] * (lz + shape.size[2] * ly);
  shape.bits[bit >> 5]! |= 1 << (bit & 31);
}
