import { Mode, type Shape } from './blocks.ts';
import { Kind } from './cells.ts';

/**
 * A town's houses from a small grammar: a footprint of 5 to 9 cells a side, one or two storeys, a
 * gable over the front facing the path, walls of timber or stone, a roof of the biome's material,
 * stepped stone footings on a slope, one door, windows, a chimney, and a plank floor inside.
 */

type V3 = [number, number, number];

/** A storey's height in cells: a door two cells tall and a beam over it. */
export const STOREY = 3;

/** How a house's walls are made. */
export type Walls = 'timber' | 'stone' | 'mixed' | 'cabin';

/** The across and back directions of a house's local cells for each facing, its front towards `-back`. */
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
  /** Courses of wall laid so far, for a house being built; a finished house has its roof. */
  courses?: number;
}

export interface House {
  plot: Plot;
  shapes: Shape[];
  /** The height of the floor, the first air cell inside. */
  floor: number;
  /** The cell in front of the door, on the ground, and where the chimney's smoke leaves it. */
  door: V3;
  smoke?: V3;
  /** Every column under the house, as world keys `columnKey` makes. */
  columns: Set<number>;
  /** The highest cell it fills, plus one. */
  top: number;
  /** Its windows: the middle of each window cell's outer face, and the way it faces. */
  windows: { at: V3; out: [number, number] }[];
}

export const columnKey = (x: number, z: number) => (x + 32768) * 65536 + z + 32768;

/** Where local cell `u, v` of a plot lies in the world. */
export function cellOf(plot: Plot, u: number, v: number): [number, number] {
  const { across, back } = AXES[plot.facing];
  return [plot.x + u * across[0] + v * back[0], plot.z + u * across[1] + v * back[1]];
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

/** A house's cells, kind by world cell, laid out from its plot, then cut into one shape a kind. */
export function houseOf(plot: Plot, groundAt: (x: number, z: number) => number, roof: number): House {
  const { width: W, depth: D, storeys, walls } = plot;
  const floor = floorOf(plot, groundAt);
  const eave = floor + STOREY * storeys;
  const cells = new Map<string, { at: V3; kind: number }>();
  const set = (u: number, y: number, v: number, kind: number) => {
    const [x, z] = cellOf(plot, u, v);
    cells.set(`${x},${y},${z}`, { at: [x, y, z], kind });
  };
  const { across, back } = AXES[plot.facing];
  /** The way a wall cell faces out of the house. */
  const outOf = (u: number, v: number): [number, number] => (v === 0 ? [-back[0], -back[1]] : v === D - 1 ? [back[0], back[1]] : u === 0 ? [-across[0], -across[1]] : [across[0], across[1]]);
  const building = plot.courses !== undefined;
  const courses = plot.courses ?? Infinity;
  const columns = new Set<number>();
  for (let v = 0; v < D; v++) for (let u = 0; u < W; u++) columns.add(columnKey(...cellOf(plot, u, v)));

  // Footings from the ground up to the floor, a plank floor inside
  for (let v = 0; v < D; v++) {
    for (let u = 0; u < W; u++) {
      const ground = groundAt(...cellOf(plot, u, v));
      const rim = u === 0 || v === 0 || u === W - 1 || v === D - 1;
      const plinth = walls === 'cabin' ? 2 : 1;
      for (let y = Math.min(ground, floor) - 1; y < floor + (rim ? plinth - 1 : 0); y++) set(u, y, v, rim || y < floor - 1 ? Kind.cobble : Kind.plank);
    }
  }
  // A step or two up to the door where the ground in front lies low
  for (let out = 1; out <= 2; out++) {
    const ground = groundAt(...cellOf(plot, plot.door, -out));
    for (let y = ground - 1; y < floor - out; y++) set(plot.door, y, -out, Kind.cobble);
  }

  /** A wall cell's kind, before openings, by storey and place. */
  const wallKind = (u: number, y: number, v: number) => {
    const storey = Math.floor((y - floor) / STOREY);
    const corner = (u === 0 || u === W - 1) && (v === 0 || v === D - 1);
    const style = walls === 'mixed' ? (storey === 0 ? 'stone' : 'timber') : walls;
    if (style === 'stone') return corner ? Kind.stone : Kind.cobble;
    if (style === 'cabin') return corner ? Kind.wood : Kind.plank;
    const post = corner || (v === 0 || v === D - 1 ? u % 3 === 0 : v % 3 === 0);
    const beam = (y - floor) % STOREY === STOREY - 1;
    return post || beam ? Kind.plank : Kind.daub;
  };

  // The walls, course by course
  const perimeter: [number, number][] = [];
  for (let u = 0; u < W; u++) perimeter.push([u, 0]);
  for (let v = 1; v < D; v++) perimeter.push([W - 1, v]);
  for (let u = W - 2; u >= 0; u--) perimeter.push([u, D - 1]);
  for (let v = D - 2; v > 0; v--) perimeter.push([0, v]);
  for (let y = floor; y < eave && y - floor < Math.ceil(courses); y++) {
    const share = Math.min(1, courses - (y - floor));
    perimeter.slice(0, Math.round(perimeter.length * share)).forEach(([u, v]) => set(u, y, v, wallKind(u, y, v)));
  }

  // The door, with a lintel over it, and the windows: each storey's front and sides, and the back
  const openings: [number, number, number, number][] = [];
  openings.push([plot.door, floor, 0, Kind.air], [plot.door, floor + 1, 0, Kind.air]);
  for (let storey = 0; storey < storeys; storey++) {
    const sill = floor + storey * STOREY + 1;
    for (let u = 1; u < W - 1; u++) {
      const front = storey === 0 ? Math.abs(u - plot.door) >= 2 && (u === 1 || u === W - 2 || u === Math.floor(W / 2)) : u % 2 === W % 2;
      if (front && !(storey === 0 && u === plot.door)) openings.push([u, sill, 0, Kind.window]);
    }
    const sides = D >= 8 ? [2, D - 3] : [Math.floor(D / 2)];
    for (const v of sides) openings.push([0, sill, v, Kind.window], [W - 1, sill, v, Kind.window]);
    if (W >= 7 && plot.chimney !== Math.floor(W / 2)) openings.push([Math.floor(W / 2), sill, D - 1, Kind.window]);
  }
  for (const [u, y, v, kind] of openings) {
    if (y - floor < courses && (kind === Kind.air || !building)) set(u, y, v, kind);
  }
  if (courses > 2) set(plot.door, floor + 2, 0, Kind.plank);

  let smoke: V3 | undefined;
  let top = eave;
  if (!building) {
    // The eaves' plates, then the roof in steps from the overhang to the ridge, with the gables under it
    for (let v = 0; v < D; v++) for (const u of [0, W - 1]) set(u, eave, v, Kind.plank);
    const gable = walls === 'stone' ? Kind.cobble : walls === 'cabin' ? Kind.plank : Kind.daub;
    for (let k = 0; ; k++) {
      const [left, right] = [k - 1, W - k];
      if (left > right) break;
      const y = eave + k;
      for (let v = -1; v <= D; v++) {
        set(left, y, v, roof);
        set(right, y, v, roof);
      }
      for (const v of [0, D - 1]) for (let u = left + 1; u < right; u++) set(u, y, v, gable);
      top = y + 1;
    }
    if (W >= 7) set(Math.floor(W / 2), eave + 1, 0, Kind.window);
    // The chimney up the back wall, two cells over the roof where it passes
    const u = plot.chimney;
    const through = eave + Math.min(u + 1, W - u);
    for (let y = floor; y <= through + 1; y++) set(u, y, D - 1, walls === 'cabin' ? Kind.cobble : Kind.stone);
    const [cx, cz] = cellOf(plot, u, D - 1);
    smoke = [cx + 0.5, through + 2.2, cz + 0.5];
    top = Math.max(top, through + 2);
  }

  const [dx, dz] = cellOf(plot, plot.door, -1);
  const windows = [...cells.values()].filter(({ kind }) => kind === Kind.window).map(({ at }) => {
    const [u, v] = localOf(plot, at[0], at[2]);
    const out = outOf(u, v);
    return { at: [at[0] + 0.5 + out[0] * 0.5, at[1] + 0.5, at[2] + 0.5 + out[1] * 0.5] as V3, out };
  });
  return { plot, shapes: shapesOf(cells, plot, floor, top), floor, door: [dx + 0.5, groundAt(dx, dz), dz + 0.5], smoke, columns, top, windows };
}

/**
 * The shapes that lay a house: air over its footprint and a cell round it from the floor up,
 * clearing the slope and any tree there, then one shape a kind.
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
  for (let y = floor; y <= max[1]; y++) for (let z = min[2]; z <= max[2]; z++) for (let x = min[0]; x <= max[0]; x++) mark(clear, x, y, z);
  shapes.push(clear);
  const kinds = new Map<number, Shape>();
  for (const { at, kind } of all) {
    if (kind === Kind.air) continue;
    let shape = kinds.get(kind);
    if (!shape) kinds.set(kind, (shape = boxShape(min, size, kind)));
    mark(shape, ...at);
  }
  // Air cells, the door, stay cleared: the clearing covers them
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
