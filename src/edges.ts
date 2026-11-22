import { Mode, type Shape } from './blocks.ts';
import type { Land } from './buildings.ts';
import { Kind } from './cells.ts';
import { boxShape, columnKey, mark } from './houses.ts';

/**
 * What water leaves behind at a town, laid as `buildings.plan` lays a building: the caller gives the
 * water's place and settled level, and gets the cells to stamp and the fine work to dress.
 * - A ford: stepping stones of the land's own stone, topped pale, across a shallow bed, and a hollow
 *   way cut down each bank to them.
 * - An outfall: where a cut leaves a tarn, a rough stone lip, a scoured channel below it and the old
 *   shore left as a pale band over the new level. A shallow sill is a wide low weir of coursed stone;
 *   a deep spillway a narrow notch faced in it, scoured deeper and strewn with boulders.
 * - A pond's edge: a dark wet margin, a stone dipping step and a plank jetty facing the town, reeds in
 *   clumps, and young trees taking the edge as the days pass.
 * Everything is blocks: cells for what reads from afar, boxes on the grid for the rest.
 */

type V2 = readonly [number, number];
type V3 = [number, number, number];

/** A box of the fine work: its middle, size, turn about the vertical and then about its own back, colour and roughness. */
export interface Row {
  at: V3;
  size: V3;
  yaw: number;
  tilt?: number;
  color: V3;
  roughness: number;
}

/** What an edge lays: shapes to stamp in order, boxes to dress, its middle, by which the boxes hide from afar, and where its parts stand, for shots. */
export interface Edge {
  shapes: Shape[];
  rows: Row[];
  at: V3;
  marks: Record<string, V3>;
  /** How far from the eye its boxes show, where it must read further than the dressing's fine work. */
  shows?: number;
}

export type EdgeKind = 'ford' | 'outfall' | 'pond';

/** The water an edge is fitted to. */
export interface Shore {
  land: Land;
  /** The columns the water covers at its old level for an outfall, at `level` for a pond, or a ford's shelf. */
  water: readonly V2[];
  /** The settled level: the first air cell over the water. */
  level: number;
  /** Where the town lies, so a pond's step and jetty face it. */
  toward: V2;
  /** A ford's ends on the two banks, where its crossing joins the paths. */
  from?: V2;
  to?: V2;
  /** An outfall's cut: its lip on the rim, the way the water leaves it, and the level before the cut. */
  lip?: V2;
  out?: V2;
  was?: number;
  /** Days since the water settled, for the trees at a pond's edge. */
  age?: number;
}

/** How deep a cut drains a tarn below its old level before it is a spillway rather than a sill. */
const SILL = 3;
/** How many days a young tree at a pond's edge takes to come, and to grow to its full height. */
const TREE_DAYS = 3;
const GROWN_DAYS = 20;

/** A wet stone's darkened top, and wet earth's. */
const WET: V3 = [0.09, 0.085, 0.08];
/** A wet sandstone's or red rock's darkened top. */
const WET_RED: V3 = [0.12, 0.055, 0.03];
const WET_EARTH: V3 = [0.2, 0.1, 0.06];
const REED: V3 = [0.27, 0.4, 0.12];
const REED_DRY: V3 = [0.52, 0.45, 0.24];
const CATTAIL: V3 = [0.24, 0.13, 0.06];

/**
 * Plans an edge of a kind at a shore: the ford's crossing between `from` and `to`, the outfall at
 * `lip` draining from `was` to `level`, or the pond's edge round `water`. Returns what to stamp and dress.
 */
export function plan(kind: EdgeKind, shore: Shore, random: () => number): Edge {
  const layers: { kind: number; mode: number; cells: V3[] }[] = [];
  /** Lays a cell as `kind` by `mode`; the layers stamp in the order they were first laid. */
  const lay = (x: number, y: number, z: number, kind: number, mode: number) => {
    let layer = layers.find((l) => l.kind === kind && l.mode === mode);
    if (!layer) layers.push((layer = { kind, mode, cells: [] }));
    layer.cells.push([x, y, z]);
  };
  const ground = (x: number, z: number) => shore.land.ground(x, z);
  // The land's own stone: on red rock its sandstone and red-brown rock, elsewhere grey
  const red = shore.water.filter(([x, z]) => shore.land.surface(x, z) === Kind.clay).length * 2 > shore.water.length;
  const courses = red ? RED_COURSES : GREY_COURSES;
  const site: Site = {
    shore,
    ground,
    lay,
    rows: [],
    random,
    marks: {},
    stone: () => courses[Math.floor(random() * courses.length)]!,
    scoured: red ? Kind.clay : Kind.slate,
    // A ground top of the land's own kinds takes the land's look, so only a town's kind shows pale on red rock
    paleTop: red ? Kind.adobe : Kind.cobble,
    wetTop: red ? WET_RED : WET,
  };
  if (kind === 'ford') ford(site);
  else if (kind === 'outfall') outfall(site);
  else pond(site);
  const all = layers.flatMap((layer) => layer.cells);
  const at: V3 = [0, 1, 2].map((i) => all.reduce((sum, cell) => sum + cell[i]!, 0) / Math.max(1, all.length)) as V3;
  return { shapes: layers.map((layer) => shapeOver(layer.cells, layer.kind, layer.mode)), rows: site.rows, at, marks: site.marks };
}

/** A shape over cells: their bounding box with each one marked. */
export function shapeOver(cells: readonly V3[], kind: number, mode: number): Shape {
  const min = [0, 1, 2].map((i) => Math.min(...cells.map((cell) => cell[i]!))) as V3;
  const size = [0, 1, 2].map((i) => Math.max(...cells.map((cell) => cell[i]!)) - min[i]! + 1) as V3;
  const shape = boxShape(min, size, kind, mode);
  for (const [x, y, z] of cells) mark(shape, x, y, z);
  return shape;
}

type Ground = (x: number, z: number) => number;
type Lay = (x: number, y: number, z: number, kind: number, mode: number) => void;

/** Rough-coursed stone in the land's own tones, a kind drawn for each cell. */
const RED_COURSES = [Kind.clay, Kind.clay, Kind.sand, Kind.adobe];
const GREY_COURSES = [Kind.stone, Kind.stone, Kind.cobble];

/** What a piece is laid with: the shore, its cells and boxes, where its parts stand, and the land's stone. */
interface Site {
  shore: Shore;
  ground: Ground;
  lay: Lay;
  rows: Row[];
  random: () => number;
  marks: Record<string, V3>;
  /** A stone of the land's own for a cell of a course. */
  stone: () => number;
  /** The floor water scours bare, under a wet top darker than the courses. */
  scoured: number;
  /** A wet top over the land's stone. */
  wetTop: V3;
  /** A pale dressed stone for a top that is walked on and read from afar, one the land never moss over. */
  paleTop: number;
}

/** The unit step along a direction and the one across it to the left. */
function axes(dx: number, dz: number) {
  const length = Math.hypot(dx, dz) || 1;
  return { along: [dx / length, dz / length] as const, across: [-dz / length, dx / length] as const };
}

/** A cell's top darkened wet, flush with it all over. */
const wet = (rows: Row[], x: number, top: number, z: number, color: V3 = WET) => rows.push({ at: [x + 0.5, top + 0.015, z + 0.5], size: [0.995, 0.03, 0.995], yaw: 0, color, roughness: color === WET ? 0.4 : 0.8 });

/**
 * A crossing from `from` to `to` over a shallow bed: stepping stones of the land's own stone, two
 * abreast a cell apart down the middle with others between them to either side, their pale tops at
 * `level`, water showing between, so a pale line crosses the dark water. Off the bed a hollow way
 * rises a cell a cell from the stones, worn to path, till it meets the bank.
 */
function ford({ shore, ground, lay, random, marks, stone, paleTop }: Site) {
  const { from, to, level } = shore;
  if (!from || !to) return;
  const bed = new Set(shore.water.map(([x, z]) => columnKey(x, z)));
  const { along, across } = axes(to[0] - from[0], to[1] - from[1]);
  const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
  // The line's columns, three wide, each at the least distance along it
  const line = new Map<number, { x: number; z: number; s: number; side: number }>();
  for (let s = 0; s <= length; s += 0.5) {
    for (const side of [-1, 0, 1]) {
      const [x, z] = [Math.floor(from[0] + along[0] * s + across[0] * side), Math.floor(from[1] + along[1] * s + across[1] * side)];
      const key = columnKey(x, z);
      const had = line.get(key);
      if (!had || Math.abs(side) < Math.abs(had.side)) line.set(key, { x, z, s, side });
    }
  }
  const on = [...line.values()].filter((c) => bed.has(columnKey(c.x, c.z)));
  if (!on.length) return;
  const [s0, s1] = [Math.min(...on.map((c) => c.s)), Math.max(...on.map((c) => c.s))];
  marks.crossing = [(from[0] + to[0]) / 2, level, (from[1] + to[1]) / 2];
  for (const c of line.values()) {
    const g = ground(c.x, c.z);
    if (bed.has(columnKey(c.x, c.z))) {
      // Two abreast down the middle every other cell, and between them to one side or the other, now and then both
      const k = Math.round(c.s);
      const set = c.side >= 0 && k % 2 === 0 ? true : k % 2 !== 0 && (random() < 0.55 || (c.side === (Math.floor(k / 2) % 2 === 0 ? 1 : -1) && random() < 0.8));
      if (!set) continue;
      for (let y = Math.min(g, level - 1); y < level - 1; y++) lay(c.x, y, c.z, stone(), Mode.all);
      lay(c.x, level - 1, c.z, paleTop, Mode.all);
      continue;
    }
    // A bank: cut down to a cell over the stones for each cell out from them
    const out = c.s < s0 ? s0 - c.s : c.s - s1;
    const top = Math.min(g, level + Math.ceil(out));
    for (let y = top; y < g; y++) lay(c.x, y, c.z, Kind.air, Mode.all);
    lay(c.x, top - 1, c.z, Kind.path, Mode.coat);
  }
}

/**
 * The cut's dressing: across it at the lip a sill of stones at the new level, or a spillway's
 * notch faced in stone; the channel below floored in scoured rock and strewn with boulders; the
 * drained bed and the rim up to the old level pale, its top line dark.
 */
function outfall({ shore, ground, lay, rows, random, marks, stone, scoured, wetTop }: Site) {
  const { lip, out, level } = shore;
  if (!lip || !out) return;
  const was = shore.was ?? level;
  const spill = was - level > SILL;
  const { along, across } = axes(out[0], out[1]);
  const half = spill ? 1 : 3;
  const reach = spill ? 14 : 8;
  const at = (s: number, side: number) => [Math.floor(lip[0] + 0.5 + along[0] * s + across[0] * side), Math.floor(lip[1] + 0.5 + along[1] * s + across[1] * side)] as const;
  marks.lip = [lip[0] + 0.5, level, lip[1] + 0.5];
  marks.channel = [lip[0] + 0.5 + along[0] * 5, level - 2, lip[1] + 0.5 + along[1] * 5];
  const done = new Set<number>();
  const once = (x: number, z: number) => {
    const key = columnKey(x, z);
    if (done.has(key)) return false;
    done.add(key);
    return true;
  };
  for (let s = 0; s <= reach; s++) {
    for (let side = -half - 1; side <= half + 1; side++) {
      const [x, z] = at(s, side);
      if (!once(x, z)) continue;
      const g = ground(x, z);
      const wall = Math.abs(side) > half;
      if (s <= 1) {
        if (!spill) {
          // The sill: a course of stones across the cut, its crest at the new level, some standing proud
          if (wall) continue;
          for (let y = Math.min(g, level - 1); y < level; y++) lay(x, y, z, stone(), Mode.all);
          if (random() < 0.3) lay(x, level, z, stone(), Mode.fill);
          else wet(rows, x, level, z, wetTop);
          continue;
        }
        // The spillway's notch: its sides faced in coursed stone from its floor to the rim, its floor worn bare
        if (wall) for (let y = level - 1; y < g; y++) lay(x, y, z, stone(), Mode.coat);
        else {
          lay(x, g - 1, z, scoured, Mode.coat);
          wet(rows, x, g, z, wetTop);
        }
        continue;
      }
      if (wall) {
        if (spill) for (let y = g - 2; y < g; y++) lay(x, y, z, stone(), Mode.coat);
        continue;
      }
      // The channel: scoured to rock, a spillway's deeper down its middle, and boulders left in it
      const scour = spill && side === 0 && s > 2 && s < reach - 1 ? 1 : 0;
      for (let y = g - scour; y < g; y++) lay(x, y, z, Kind.air, Mode.all);
      lay(x, g - scour - 1, z, scoured, Mode.coat);
      if (random() < (spill ? 0.3 : 0.18)) {
        lay(x, g - scour, z, stone(), Mode.fill);
        if (spill && random() < 0.35) lay(x, g - scour + 1, z, stone(), Mode.fill);
      } else wet(rows, x, g - scour, z, wetTop);
    }
  }
  // The old shore: the drained bed and the rim up to the old level pale, the old waterline's top dark
  const bed = new Set(shore.water.map(([x, z]) => columnKey(x, z)));
  const rim = new Map<number, V2>();
  for (const [x, z] of shore.water) for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) if (!bed.has(columnKey(x + dx, z + dz))) rim.set(columnKey(x + dx, z + dz), [x + dx, z + dz]);
  for (const [x, z] of [...shore.water, ...rim.values()]) {
    if (done.has(columnKey(x, z))) continue;
    const g = ground(x, z);
    if (g < level || g > was + 1) continue;
    lay(x, g - 1, z, g >= was ? Kind.soil : Kind.sand, Mode.coat);
  }
}

/**
 * The pond's edge: its margin a cell or two wide dark and wet, a stone dipping step on the side
 * nearest the town and a plank jetty on posts a few cells along it, clumps of reeds in the shallows,
 * and young trees on the margin, one every few days, growing.
 */
function pond({ shore, ground, lay, rows, random, marks, stone, paleTop }: Site) {
  const { level, toward } = shore;
  const water = new Set(shore.water.map(([x, z]) => columnKey(x, z)));
  const isWater = (x: number, z: number) => water.has(columnKey(x, z));
  const ring = (from: readonly V2[], not: (x: number, z: number) => boolean) => {
    const found = new Map<number, V2>();
    for (const [x, z] of from) for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) if (!not(x + dx, z + dz)) found.set(columnKey(x + dx, z + dz), [x + dx, z + dz]);
    return [...found.values()];
  };
  const shoreline = ring(shore.water, isWater).filter(([x, z]) => Math.abs(ground(x, z) - level) <= 2);
  const inner = new Set(shoreline.map(([x, z]) => columnKey(x, z)));
  const outer = ring(shoreline, (x, z) => isWater(x, z) || inner.has(columnKey(x, z))).filter(([x, z]) => Math.abs(ground(x, z) - level) <= 3);
  // The margin: the shoreline dark and wet, grass taking the ring past it in patches
  for (const [x, z] of shoreline) if (ground(x, z) >= level) wet(rows, x, ground(x, z), z, WET_EARTH);
  for (const [x, z] of outer) if (random() < 0.55) lay(x, ground(x, z) - 1, z, Kind.grass, Mode.coat);
  if (!shoreline.length) return;
  const by = (p: V2) => Math.hypot(p[0] + 0.5 - toward[0], p[1] + 0.5 - toward[1]);
  const nearest = [...shoreline].sort((a, b) => by(a) - by(b));
  /** The way from a shore column straight into the water, on the grid, or none. */
  const into = ([x, z]: V2) => ([[1, 0], [-1, 0], [0, 1], [0, -1]] as const).find(([dx, dz]) => isWater(x + dx, z + dz) && isWater(x + dx * 2, z + dz * 2));
  const taken = new Set<number>();
  // The dipping step: a flat stone on the bank and one in front of it, its top at the waterline
  const step = nearest.find((p) => into(p));
  if (step) {
    const [dx, dz] = into(step)!;
    const [x, z] = step;
    lay(x, ground(x, z) - 1, z, paleTop, Mode.coat);
    for (let y = ground(x + dx, z + dz); y < level - 1; y++) lay(x + dx, y, z + dz, stone(), Mode.all);
    lay(x + dx, level - 1, z + dz, paleTop, Mode.all);
    marks.step = [x + 0.5 + dx * 0.5, level, z + 0.5 + dz * 0.5];
    for (let k = -2; k <= 2; k++) taken.add(columnKey(x + dz * k, z + dx * k)).add(columnKey(x + dx + dz * k, z + dz + dx * k));
  }
  // The jetty: planks a cell over the water from the shore four cells out, on posts at its middle and end
  const foot = nearest.find((p) => into(p) && !taken.has(columnKey(p[0], p[1])) && (!step || Math.hypot(p[0] - step[0], p[1] - step[1]) >= 4));
  if (foot) {
    const [dx, dz] = into(foot)!;
    const [x, z] = foot;
    marks.jetty = [x + 0.5 + dx * 2, level, z + 0.5 + dz * 2];
    if (ground(x, z) <= level + 1) lay(x, level, z, Kind.plank, Mode.fill);
    taken.add(columnKey(x, z));
    for (let n = 1; n <= 4 && isWater(x + dx * n, z + dz * n); n++) {
      const [px, pz] = [x + dx * n, z + dz * n];
      lay(px, level, pz, Kind.plank, Mode.all);
      taken.add(columnKey(px, pz));
      if (n % 2 === 0 || !isWater(x + dx * (n + 1), z + dz * (n + 1))) for (let y = ground(px, pz); y < level; y++) lay(px, y, pz, Kind.wood, Mode.all);
    }
  }
  // Reeds in clumps in the shallows and on the shore, none in the way of the step or jetty
  const shallows = shore.water.filter(([x, z]) => level - ground(x, z) <= 2 && ring([[x, z]], isWater).length > 0);
  const spots = [...shallows, ...shoreline].filter(([x, z]) => !taken.has(columnKey(x, z)));
  const clumps = Math.min(spots.length, 6 + Math.floor(spots.length / 6));
  for (let n = 0; n < clumps; n++) {
    const [x, z] = spots[Math.floor(random() * spots.length)]!;
    if (taken.has(columnKey(x, z))) continue;
    taken.add(columnKey(x, z));
    const base = ground(x, z);
    const above = Math.max(0, level - base);
    for (let k = 6 + Math.floor(random() * 5); k > 0; k--) {
      const h = above + 0.8 + random() * 1.1;
      const [ox, oz] = [x + 0.15 + random() * 0.7, z + 0.15 + random() * 0.7];
      rows.push({ at: [ox, base + h / 2, oz], size: [0.09, h, 0.09], yaw: 0, color: random() < 0.25 ? REED_DRY : REED, roughness: 0.9 });
      if (random() < 0.25) rows.push({ at: [ox, base + h - 0.25, oz], size: [0.16, 0.36, 0.16], yaw: 0, color: CATTAIL, roughness: 0.9 });
    }
  }
  // Young trees taking the edge, one every few days on the outer margin, their crowns of leaf blocks
  const age = shore.age ?? 0;
  const grown = Math.min(1, age / GROWN_DAYS);
  const places = outer.filter(([x, z]) => !taken.has(columnKey(x, z)) && ground(x, z) >= level).sort((a, b) => by(b) - by(a));
  const trees: V2[] = [];
  for (const p of places) {
    if (trees.length >= Math.min(5, Math.floor(age / TREE_DAYS))) break;
    if (trees.every((t) => Math.hypot(t[0] - p[0], t[1] - p[1]) >= 4)) trees.push(p);
  }
  // A sapling a cell of leaf on a stem, a young tree a cross of leaf on a trunk of two or three
  for (const [n, [x, z]] of trees.entries()) {
    const g = ground(x, z);
    // The first come first and grow most
    const own = Math.max(0, grown - n * (TREE_DAYS / GROWN_DAYS));
    const trunk = 1 + Math.round(own * 2);
    for (let y = g; y < g + trunk; y++) lay(x, y, z, Kind.wood, Mode.fill);
    lay(x, g + trunk, z, Kind.leaf, Mode.fill);
    if (own < 0.4) continue;
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) lay(x + dx, g + trunk, z + dz, Kind.leaf, Mode.fill);
    lay(x, g + trunk + 1, z, Kind.leaf, Mode.fill);
  }
}
