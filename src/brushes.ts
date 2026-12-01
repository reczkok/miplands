import { cameras, type Frame as Recording, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { type Blocks, Mode, type Rewrite, type Shape, stampIndex, type Unadmitted } from './blocks.ts';
import { boxOf, brickKey, CELLS, compose, type Delta, IDENTITY, meets, SIDE } from './bricks.ts';
import { BEDROCK, CEILING, Kind } from './cells.ts';
import type { Fluid } from './fluid.ts';
import * as ghostOf from './ghost.ts';
import { aimAlong, type Target } from './player.ts';
import { cellsOf, columnCell, ditherAt, FINE, held as heldBy, LEAVE, meanOf, raised, RATE, reaches, RING, RISE, noiseAt, share as shareOf, smoothed, spanned, sphere as sphereCell, UNIT, WALK, WIDEST } from './rules.ts';
import { BRUSH_NAMES, inverseOf } from './tools.ts';

/**
 * Brush mode: tools that shape the land where the eye looks, far past the player's reach. A
 * stroke runs from a button's press to its release and applies its brush a steady number of times
 * a second; undo takes back whole strokes.
 */

/** How far along the view the brushes reach, in cells. */
const REACH = 320;
/** How many times a second a held stroke applies its brush, whatever the frame rate. */
export const TICKS = 20;
/**
 * The most ticks a slow frame folds into one, past which a stroke loses time rather than catching
 * up; and the most a land stroke folds in while its last tick is still going in, which bounds the
 * work a held stroke asks for to what the frames give the shapes.
 */
const CATCH_UP = 4;
const FOLDED = TICKS;
/** The strokes undo keeps. */
const KEPT = 20;
/** The radii and strengths the wheel steps between, and where they start. */
const SIZES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, WIDEST] as const;
const STRENGTHS = [0.1, 0.25, 0.5, 0.75, 1] as const;
const START = { radius: 6, strength: 1 };
/** Points around the ring that marks the face aimed at. */
const POINTS = 48;
/** The milliseconds a frame gives the fill's search for its basins, which answers the aim in that frame when they are small. */
const SEARCH = 2;
/** Rows or cells a brush's or a ghost's work runs between yields. */
const BATCH = 512;
/** The most ticks a fast stroke spaces along its path between two frames' aims, one each half radius: as many as a ghost shows. */
const SPACED = ghostOf.SEQUENCE;
/** How fast the water brush pours or drains each column under its ring at full strength, in cells a second. */
const FLOW = 8;
/** How long a water stroke's pour runs past its last tick, so a slow frame does not break it and a lost lift ends it. */
const LINGERS = 3 / TICKS;
const { BASIN } = ghostOf;
/**
 * How fast the fill brush pours or drains the columns it fills from, in cells a second; the most
 * seconds it runs; how near its level, in cells, every column of the basin the CPU knows must stand
 * for it to end; and how often, in seconds, it looks.
 */
const FILL = { rate: 40, seconds: 90, near: 0.05, every: 0.5 };

/** One application of a brush: all a replay needs to do it again. */
export interface Tick {
  readonly brush: string;
  readonly target: Target;
  readonly radius: number;
  readonly strength: number;
  /** Whether it is the brush's inverse: carves, lowers, roughens or drains. */
  readonly inverse: boolean;
  /** The kind adding lays. */
  readonly kind: number;
  /** How many ticks this one does, folded together; one where missing. */
  readonly times?: number;
}

/** What the brushes read of the world and tell it. */
export interface Land {
  readonly blocks: Blocks;
  solid(x: number, y: number, z: number): boolean;
  /** The kind of the land's top at a column from the levels' maps. */
  kindAt(x: number, z: number): number | undefined;
  /** The water's depth in the interval on `floor`, or on the ground when omitted. */
  waterAt(x: number, z: number, floor?: number): number | undefined;
  /** The cells that must stay open, those the player stands in: from the least corner up to, not including, the greatest. */
  player(): Box;
  /** Whether the land takes no more changes now, which says why. */
  refused(): boolean;
  /** Hears that an edit waits for room, or was refused whole. */
  told(answer: Unadmitted): void;
  /** Hears that bricks were put back, so the volume's cells must follow them. */
  restored(): void;
  /** Starts a pour the water brushes move and end. */
  stream: Fluid['stream'];
  /** The land as the ghost reads it on the GPU, the same land as these answers. */
  readonly ground: ghostOf.Ground;
}

type Stream = NonNullable<ReturnType<Fluid['stream']>>;

/** A box of cells from its least corner up to, not including, its greatest. */
export type Box = readonly [x0: number, y0: number, z0: number, x1: number, y1: number, z1: number];

/**
 * A column's top as a stroke moves it: in `UNIT`ths of a cell; the whole cells it holds; the kinds
 * of its top and of what lies under it; and the whole cells it held when the stroke met it. A
 * column is a row of cells along a frame's axis, and its top the land's face across it.
 */
interface Column {
  height: number;
  cells: number;
  top: number;
  body: number;
  readonly met: number;
  readonly u: number;
  readonly v: number;
  /** Whether it was met or moved since `changed` last handed it on. */
  changed: boolean;
}

/** A column as a stroke first meets it: the whole cells it holds, and the kinds of its top and of what lies under it. */
type Met = Pick<Column, 'cells' | 'top' | 'body'>;

/** The open cell before the face a tick aims at, which the brushes but carving work from. */
export const openOf = ({ x, y, z, nx, ny, nz }: Target) => [x + nx, y + ny, z + nz] as const;

/**
 * How the column brushes see the land from a face: rows of cells along the face's axis, `sign`
 * the way out of the land, each row at a place on the other two axes, `across`, its height counted
 * outwards. Up from a top is the land's own columns; from a wall the rows run sideways and from
 * under a roof down.
 */
export interface Frame {
  readonly axis: number;
  readonly sign: number;
  readonly across: readonly [number, number];
  /** Which of the six it is, for keys. */
  readonly index: number;
}
const FRAMES: readonly Frame[] = [0, 1, 2].flatMap((axis) =>
  [1, -1].map((sign) => ({ axis, sign, across: [0, 1, 2].filter((other) => other !== axis) as [number, number], index: axis * 2 + (sign < 0 ? 1 : 0) })),
);
/** The frame up from the land's tops. */
export const UP = FRAMES[2]!;
/** The frame of the face a target looks out of, up where it names none. */
export const frameOf = ({ nx, ny, nz }: Target) => FRAMES[nx ? (nx > 0 ? 0 : 1) : nz ? (nz > 0 ? 4 : 5) : ny < 0 ? 3 : 2]!;
/** The world cell at height `k` in the row at `u, v` of a frame. */
export function cellIn({ axis, sign, across }: Frame, u: number, v: number, k: number, out = [0, 0, 0]) {
  out[axis] = sign > 0 ? k : -k - 1;
  out[across[0]] = u;
  out[across[1]] = v;
  return out as [number, number, number];
}
/** A world cell's row and height in a frame. */
const placeIn = ({ axis, sign, across }: Frame, cell: readonly number[]) => [cell[across[0]]!, cell[across[1]]!, sign > 0 ? cell[axis]! : -cell[axis]! - 1] as const;

/**
 * The columns a stroke moves. `meet` finds each one in the land the first time the stroke reaches
 * it; from then on only the stroke moves its top, a fraction of a cell at a time, and it holds a
 * cell more or less as its top crosses a cell's middle.
 */
export function columnsOf(meet: (u: number, v: number, k: number, frame: Frame) => Met | undefined) {
  const met = new Map<number, Column | null>();
  const keyOf = (u: number, v: number, frame: Frame) => ((u + 2 ** 20) * 2 ** 21 + v + 2 ** 20) * 8 + frame.index;
  /** The columns met or moved since `changed` last handed them on, and the places met with no land. */
  const moved: Column[] = [];
  const bare: (readonly [u: number, v: number])[] = [];
  return {
    /** The column at `u, v` of a frame, met the first time by height `k`, the open cell the tick aimed at. */
    at(u: number, v: number, k: number, frame = UP) {
      const key = keyOf(u, v, frame);
      let column = met.get(key);
      if (column === undefined) {
        const found = meet(u, v, k, frame);
        met.set(key, (column = found ? { ...found, height: found.cells * UNIT, met: found.cells, u, v, changed: true } : null));
        if (column) moved.push(column);
        else bare.push([u, v]);
      }
      return column ?? undefined;
    },
    /** Hands `take` the columns met or moved since it last did, and the places met with no land, then forgets them. */
    changed(take: (columns: readonly Column[], bare: readonly (readonly [u: number, v: number])[]) => void) {
      take(moved, bare);
      for (const column of moved) column.changed = false;
      moved.length = 0;
      bare.length = 0;
    },
    /** The column at `u, v` of a frame as the stroke met it: undefined before it reaches it, null where it found no land there. */
    peek(u: number, v: number, frame = UP) {
      return met.get(keyOf(u, v, frame));
    },
    /** Moves a column's top to `height` parts, and returns the cells it held before. */
    move(column: Column, height: number) {
      const was = column.cells;
      if (height !== column.height && !column.changed) {
        column.changed = true;
        moved.push(column);
      }
      column.height = height;
      column.cells = cellsOf(height);
      return was;
    },
  };
}

/** Runs a brush's work to its end at once. */
export function finish<T>(work: Generator<void, T>) {
  for (;;) {
    const step = work.next();
    if (step.done) return step.value;
  }
}

type Columns = ReturnType<typeof columnsOf>;

/** The newest `most` things done, and those undone since the last new one, for undo and redo. */
export function historyOf<T>(most: number) {
  const done: T[] = [];
  const undone: T[] = [];
  return {
    push(item: T) {
      done.push(item);
      if (done.length > most) done.shift();
      undone.length = 0;
    },
    undo() {
      const item = done.pop();
      if (item !== undefined) undone.push(item);
      return item;
    },
    redo() {
      const item = undone.pop();
      if (item !== undefined) done.push(item);
      return item;
    },
    /** Calls `visit` for each thing kept, done or undone. */
    each(visit: (item: T) => void) {
      for (const item of done) visit(item);
      for (const item of undone) visit(item);
    },
    /** The thing undo takes back next, and the one redo does again next. */
    get last() {
      return done.at(-1);
    },
    get lastUndone() {
      return undone.at(-1);
    },
    /** Whether there is a thing to undo, or to redo. */
    get undoable() {
      return done.length > 0;
    },
    get redoable() {
      return undone.length > 0;
    },
  };
}

/** A stroke's edit: the land and its columns, which its ticks' shapes are made from. */
export interface Edit {
  readonly land: Land;
  readonly columns: Columns;
  /** The ticks applied so far. */
  ticks: number;
}

/**
 * The cells of a brick a stroke wrote, each marked in `wrote`, with its rule just before the
 * stroke first wrote it and just after it last did; and the rules others laid over it from its
 * first write to its last, `between`, and since, `since`, made when a rule is first laid there.
 * Undo sets a cell to `before`, `between` and `since` in turn, and redo to `after` and `since`:
 * the land as every rule laid but the stroke's, or with them.
 */
interface Written {
  readonly at: readonly [bx: number, by: number, bz: number];
  readonly wrote: Uint32Array;
  readonly before: Uint16Array;
  readonly after: Uint16Array;
  between: Uint16Array | undefined;
  since: Uint16Array | undefined;
}

/** A stroke as undo keeps it: its number, the cells it wrote by brick, and how many of its ticks are queued. */
interface Kept {
  readonly stroke: number;
  readonly bricks: Map<number, Written>;
  queued: number;
}

const wrote = (written: Written, cell: number) => ((written.wrote[cell >> 5]! >>> (cell & 31)) & 1) === 1;

/** A tool for the land: what one tick of a stroke lays, worked out a batch at a time. */
interface Brush {
  readonly name: string;
  shapes(tick: Tick, stroke: Edit): Generator<void, Shape[]>;
}

/** The half side of the square smooth takes each column's mean over, for a ring of `radius`. */
const nearOf = (radius: number) => Math.max(1, Math.round(radius / 4));

/** How strong a tick is, its folded ticks counted. */
const strengthOf = (tick: Tick) => tick.strength * (tick.times ?? 1);
/** A ring's radius squared, in the `RING`ths the column rules count it in. */
const ringOf = (radius: number) => Math.round(radius * radius * RING);
/** How far raise moves the centre in a tick of a stroke that applied `ticks`, in `FINE`ths of a part: on the first, a whole cell at least, so a tap shows. */
const stepOf = (tick: Tick, ticks: number) => {
  const step = Math.round(((strengthOf(tick) * Math.max(RISE, tick.radius)) / TICKS) * UNIT * FINE);
  return ticks === 0 ? Math.max(UNIT * FINE, step) : step;
};
/** A tick's share of a second at full strength, in the `RATE`ths smooth counts it in. */
const rateOf = (tick: Tick) => Math.round((strengthOf(tick) / TICKS) * RATE);

/** The cells a tick marks in a box, by the kind each becomes, as shapes of one mode. */
function marker(min: readonly [number, number, number], size: readonly [number, number, number]) {
  const bits = new Map<number, Uint32Array>();
  return {
    mark(x: number, y: number, z: number, kind: number) {
      let marks = bits.get(kind);
      if (!marks) bits.set(kind, (marks = new Uint32Array(Math.ceil((size[0] * size[1] * size[2]) / 32))));
      const bit = stampIndex(x - min[0], y - min[1], z - min[2], size[0], size[2]);
      marks[bit >> 5]! |= 1 << (bit & 31);
    },
    shapes: (mode: number): Shape[] => [...bits].map(([kind, marks]) => ({ min, size, kind, mode, bits: marks })),
  };
}

/** The level a fill aimed at a face fills to: the top of the cell aimed at, or under a roof its underside. */
const levelOf = ({ y, ny }: Target) => (ny < 0 ? y : y + 1);

/** A run of columns a fill fills, with their ground, and its lowest. */
interface Basin {
  readonly columns: Map<number, readonly [x: number, z: number, ground: number]>;
  readonly lowest: readonly [x: number, z: number, ground: number];
}

/** A column's key in the maps of columns. */
const columnKey = (x: number, z: number) => (x + 2 ** 20) * 2 ** 21 + z + 2 ** 20;

/** The offsets of the columns within `reach` of a column. */
function* disc(reach: number) {
  const most = Math.floor(reach);
  for (let dz = -most; dz <= most; dz++) for (let dx = -most; dx <= most; dx++) if (dx * dx + dz * dz <= reach * reach) yield [dx, dz] as const;
}

/**
 * The columns a column brush's tick reaches: the rows of the frame of the face it aims at, about
 * the open cell before it, and only those whose tops met it within a cell more than the radius of
 * the centre's, so that a corner or a drop beside the ring stays as it is.
 */
function reached(tick: Tick, stroke: Edit) {
  const frame = frameOf(tick.target);
  const [cu, cv, k] = placeIn(frame, openOf(tick.target));
  const centre = stroke.columns.at(cu, cv, k, frame);
  return {
    frame,
    centre: [cu, cv] as const,
    at(u: number, v: number) {
      const column = stroke.columns.at(u, v, k, frame);
      return column && (!centre || reaches(column.met, centre.met, tick.radius) === 1) ? column : undefined;
    },
  };
}

/**
 * The shapes a column brush's tick lays: each column under the ring moved to where `to` says, kept
 * to the heights the brush can change, all of them judged before any moves, and its cells filled or emptied to match, the bottom of
 * the world and its ceiling left as they are. A raised column keeps its top's kind on top, over
 * cells of the kind that lay under it.
 */
function* reshape(tick: Tick, stroke: Edit, to: (column: Column, u: number, v: number, share: number) => number): Generator<void, Shape[]> {
  const { radius } = tick;
  const reach = Math.ceil(radius);
  const columns = reached(tick, stroke);
  const { frame } = columns;
  const [cu, cv] = columns.centre;
  const ring = ringOf(radius);
  const goals: [u: number, v: number, column: Column, height: number][] = [];
  for (let v = cv - reach; v <= cv + reach; v++) {
    for (let u = cu - reach; u <= cu + reach; u++) {
      const share = shareOf(u - cu, v - cv, ring);
      const column = share > 0 ? columns.at(u, v) : undefined;
      if (column) goals.push([u, v, column, spanned(to(column, u, v, share), column.met, frame.axis, frame.sign)]);
    }
    yield;
  }
  const moved: [u: number, v: number, was: number, column: Column][] = [];
  let [low, high] = [Infinity, -Infinity];
  for (const [u, v, column, height] of goals) {
    const was = stroke.columns.move(column, height);
    if (was === column.cells) continue;
    moved.push([u, v, was, column]);
    low = Math.min(low, Math.min(was, column.cells) - 1);
    high = Math.max(high, Math.max(was, column.cells));
  }
  if (moved.length === 0) return [];
  // The box of the world the rows' changed cells lie in, under the ceiling and over the bottom
  const min = [0, 0, 0];
  const size = [0, 0, 0];
  min[frame.axis] = frame.sign > 0 ? low : -high;
  size[frame.axis] = high - low;
  for (const [n, centre] of [cu, cv].entries()) {
    min[frame.across[n]!] = centre - reach;
    size[frame.across[n]!] = reach * 2 + 1;
  }
  const floor = Math.max(BEDROCK, min[1]!);
  size[1] = Math.min(CEILING, min[1]! + size[1]!) - floor;
  min[1] = floor;
  if (size[1]! <= 0) return [];
  const marks = marker(min as [number, number, number], size as [number, number, number]);
  const cell = [0, 0, 0];
  const [x0, y0, z0, x1, y1, z1] = stroke.land.player();
  for (const [n, [u, v, was, { cells, top, body }]] of moved.entries()) {
    for (let k = Math.min(was, cells) - 1; k < Math.max(was, cells); k++) {
      const [x, y, z] = cellIn(frame, u, v, k, cell);
      const becomes = columnCell(k, y, was, cells, top, body, heldBy(x, y, z, x0, y0, z0, x1, y1, z1));
      if (becomes !== LEAVE) marks.mark(x, y, z, becomes);
    }
    if (n % BATCH === 0) yield;
  }
  return marks.shapes(Mode.all);
}

/**
 * The plane a land stroke keeps to: the face its first tick aimed at, square to `axis` through the
 * cell at `at` along it, looking out along `normal`.
 */
export interface Plane {
  readonly axis: number;
  readonly at: number;
  readonly normal: readonly [number, number, number];
}

/** The plane of the face a target looks out of, up where it names none. */
export function planeOf(target: Target): Plane {
  const { axis, sign } = frameOf(target);
  const normal: [number, number, number] = [0, 0, 0];
  normal[axis] = sign;
  return { axis, at: [target.x, target.y, target.z][axis]!, normal };
}

/**
 * Aims `out` at the cell of the plane the view from `eye` crosses its face at, looking out of it,
 * and says whether the face lies ahead within `reach`.
 */
export function cross({ axis, at, normal }: Plane, eye: readonly number[], along: readonly number[], reach: number, out: Target) {
  const t = (at + (normal[axis]! > 0 ? 1 : 0) - eye[axis]!) / along[axis]!;
  if (!(t > 0 && t * Math.hypot(along[0]!, along[1]!, along[2]!) <= reach)) return false;
  const [x, y, z] = [0, 1, 2].map((n) => (n === axis ? at : Math.floor(eye[n]! + along[n]! * t)));
  Object.assign(out, { x, y, z, nx: normal[0], ny: normal[1], nz: normal[2] });
  return true;
}

/** How deep a held sphere's stroke bit each spot of its plane, by the spot's key. */
type Spots = { get(key: string): number | undefined };

/**
 * A held sphere's tick on its plane, sunk under the plane when carving or raised off it when
 * adding by as deep as the spot it lands on has bitten: a fresh spot at the plane, then `step`
 * deeper a tick, as far as the radius. A spot is a square of the plane a quarter radius wide, and
 * one already stamped as deep as the tick reaches is skipped.
 */
export function sunk(spots: Spots & { set(key: string, depth: number): unknown }, plane: Plane, tick: Tick, step: number): Tick | undefined {
  const key = spotOf(plane, tick);
  const was = spots.get(key);
  const depth = was === undefined ? 0 : Math.min(tick.radius, was + step * (tick.times ?? 1));
  spots.set(key, depth);
  if (was !== undefined && Math.floor(depth) === Math.floor(was)) return undefined;
  return sunkBy(plane, tick, depth);
}

/** The tick a held sphere's stroke stamps next at the spot `tick` lands on, as `sunk` will give it a tick of `step` at a time. */
export function nextSunk(spots: Spots, plane: Plane, tick: Tick, step: number) {
  const was = spots.get(spotOf(plane, tick));
  if (was === undefined) return sunkBy(plane, tick, 0);
  const ticks = Math.max(1, Math.ceil((Math.floor(was) + 1 - was) / step));
  return sunkBy(plane, tick, Math.min(tick.radius, was + step * ticks));
}

/** The spot of its plane a sphere's tick lands on, a square a quarter radius wide. */
const spotOf = ({ axis }: Plane, { target, radius }: Tick) => {
  const wide = Math.max(1, Math.round(radius / 4));
  return [target.x, target.y, target.z].map((value, n) => (n === axis ? '' : Math.floor(value / wide))).join();
};
/** A sphere's tick moved off its plane by `depth` cells, rounded down: into the land carving, out of it adding. */
const sunkBy = ({ normal }: Plane, tick: Tick, depth: number): Tick => {
  const off = Math.floor(depth) * (tick.inverse ? -1 : 1);
  const { target } = tick;
  return { ...tick, target: { ...target, x: target.x + normal[0] * off, y: target.y + normal[1] * off, z: target.z + normal[2] * off } };
};

/**
 * The plan the GPU builds a frame's ghost from: the ticks of its sequence, in order, which share a
 * brush, a frame and a reach, and the cells `player` stands in, which stay open; `applied`, the
 * ticks the stroke applied before them, and `stroke`, the held stroke whose columns the ghost
 * `know`s, or 0.
 */
export function planOf(ticks: readonly Tick[], player: Box, applied = 0, stroke = 0): ghostOf.Plan {
  if (ticks.length === 0 || ticks.length > ghostOf.SEQUENCE) throw new Error(`a plan holds 1 to ${ghostOf.SEQUENCE} ticks, not ${ticks.length}`);
  const first = ticks[0]!;
  const { brush, radius, inverse, kind } = first;
  const frame = brush === 'raise' || brush === 'smooth' ? frameOf(first.target) : UP;
  const reach = Math.ceil(radius);
  const near = brush === 'smooth' ? nearOf(radius) : 0;
  const steps = Array.from({ length: ghostOf.SEQUENCE }, (_, n) => {
    const tick = ticks[Math.min(n, ticks.length - 1)]!;
    const { target } = tick;
    const [u, v, k] = placeIn(frame, brush === 'sphere' && inverse ? [target.x, target.y, target.z] : openOf(target));
    return { centre: d.vec3i(u, k, v), columns: d.vec3i(u - reach - near, v - reach - near, 2 * (reach + near) + 1), step: stepOf(tick, applied + n), applied: applied + n };
  });
  return {
    tool: ghostOf.Tool[brush as keyof typeof ghostOf.Tool] ?? ghostOf.Tool.none,
    inverse: inverse ? 1 : 0,
    kind,
    reach2: Math.floor(radius * radius),
    ring: ringOf(radius),
    frame: d.vec4i(frame.axis, frame.sign, ...frame.across),
    radius,
    reach,
    low: d.vec3i(player[0], player[1], player[2]),
    high: d.vec3i(player[3], player[4], player[5]),
    rate: rateOf(first),
    near,
    stroke,
    count: ticks.length,
    steps,
  };
}

/** A ball: adding lays the kind into the air beside the target, carving clears it around the target. */
const sphere: Brush = {
  name: 'sphere',
  *shapes({ target, radius, inverse, kind }, { land }) {
    const [cx, cy, cz] = inverse ? [target.x, target.y, target.z] : openOf(target);
    const reach = Math.ceil(radius);
    const reach2 = Math.floor(radius * radius);
    const carve = inverse ? 1 : 0;
    const [x0, y0, z0, x1, y1, z1] = land.player();
    const marks = marker([cx - reach, cy - reach, cz - reach], [reach * 2 + 1, reach * 2 + 1, reach * 2 + 1]);
    // The rule leaves every cell past the ball, the bedrock and the ceiling, so only the run of each
    // row inside them is asked; along a run it answers by the row and whether the player stands there
    for (let y = Math.max(cy - reach, BEDROCK); y <= Math.min(cy + reach, CEILING - 1); y++) {
      for (let z = cz - reach; z <= cz + reach; z++) {
        const across = (y - cy) ** 2 + (z - cz) ** 2;
        if (across > reach2) continue;
        const span = Math.floor(Math.sqrt(reach2 - across));
        const [free, kept] = [sphereCell(0, y - cy, z - cz, y, reach2, carve, kind, 0), sphereCell(0, y - cy, z - cz, y, reach2, carve, kind, 1)];
        for (let x = cx - span; x <= cx + span; x++) {
          const becomes = free === kept || heldBy(x, y, z, x0, y0, z0, x1, y1, z1) === 0 ? free : kept;
          if (becomes !== LEAVE) marks.mark(x, y, z, becomes);
        }
      }
      yield;
    }
    return marks.shapes(inverse ? Mode.all : Mode.fill);
  },
};

/** Raises the land's face under the ring with a soft edge, out of the face aimed at, or lowers it into it. */
const raise: Brush = {
  name: 'raise',
  shapes(tick, stroke) {
    const step = stepOf(tick, stroke.ticks);
    const inverse = tick.inverse ? 1 : 0;
    return reshape(tick, stroke, (column, u, v, share) => raised(column.height, share, step, ditherAt(u, stroke.ticks, v), inverse));
  },
};

/**
 * Moves each column's top towards the mean of its neighbours' about it, or away from it and at
 * random, in the frame of the face aimed at: the means from sums over the square about the ring.
 */
const smooth: Brush = {
  name: 'smooth',
  *shapes(tick, stroke) {
    const near = nearOf(tick.radius);
    const rate = rateOf(tick);
    const columns = reached(tick, stroke);
    const [cu, cv] = columns.centre;
    // Sums of the tops and of the columns over each square from the corner, a row and a column more each way
    const reach = Math.ceil(tick.radius) + near;
    const side = reach * 2 + 1;
    const sums = new Float64Array((side + 1) ** 2);
    const counts = new Uint32Array((side + 1) ** 2);
    for (let j = 1; j <= side; j++) {
      for (let i = 1; i <= side; i++) {
        const column = columns.at(cu - reach + i - 1, cv - reach + j - 1);
        const at = j * (side + 1) + i;
        const [up, back, both] = [at - side - 1, at - 1, at - side - 2];
        sums[at] = (column?.height ?? 0) + sums[up]! + sums[back]! - sums[both]!;
        counts[at] = (column ? 1 : 0) + counts[up]! + counts[back]! - counts[both]!;
      }
      yield;
    }
    /** The sum over the square of columns from `i0, j0` to `i1, j1` of the grid, inclusive. */
    const over = (table: Float64Array | Uint32Array, i0: number, j0: number, i1: number, j1: number) =>
      table[(j1 + 1) * (side + 1) + i1 + 1]! - table[j0 * (side + 1) + i1 + 1]! - table[(j1 + 1) * (side + 1) + i0]! + table[j0 * (side + 1) + i0]!;
    const inverse = tick.inverse ? 1 : 0;
    return yield* reshape(tick, stroke, (column, u, v, share) => {
      const [i, j] = [u - cu + reach, v - cv + reach];
      const count = over(counts, i - near, j - near, i + near, j + near);
      const mean = meanOf(over(sums, i - near, j - near, i + near, j + near), count);
      return smoothed(column.height, mean, share, rate, noiseAt(u, stroke.ticks, v), inverse);
    });
  },
};

/** The brushes that shape the land. */
export const BRUSHES: readonly Brush[] = [sphere, raise, smooth];
/**
 * The brushes: the land's, then the water's. Water pours or drains under the ring while held;
 * fill, at a press, fills each closed basin beside the target up to the target cell's top, or
 * drains it down to there.
 */
const NAMES = BRUSH_NAMES;

const Ring = d.struct({
  /** The loop's points, `w` 1 where it is shown. */
  points: d.arrayOf(d.vec4f, POINTS),
  /** The surface's size in pixels, and the line's width. */
  size: d.vec4f,
  color: d.vec4f,
});
const Strip = d.struct({ position: d.vec4f, across: d.f32 });
const Seen = d.struct({ color: d.vec4f });

/** What the brushes read of the land on the CPU: tops, kinds and columns as a stroke meets them. */
export function readsOf(land: Land) {
  const { blocks } = land;
  /**
   * The top of a column's stretch by height `y`: in the volume, of the stretch that holds `y`, else
   * the highest under it, so a ring aimed under a deck lies on the floor and one on the deck on the
   * deck; past it, the maps' highest top.
   */
  const topAt = (x: number, z: number, y: number) => (blocks.holds(x, z) ? blocks.groundNear(x, z, y) : blocks.top(x, z));

  /** A cell's kind where the volume holds it, else the maps' top's. */
  const kindOf = (x: number, y: number, z: number) => (blocks.holds(x, z) ? blocks.get(x, y, z) : (land.kindAt(x, z) ?? Kind.soil));
  const cell = [0, 0, 0];

  /**
   * A column as a stroke first meets it by height `k`: its face's height and the kinds there. Up,
   * the top of its stretch by `k`, where the volume holds it, else from the maps; in another frame
   * the face along the row from `k`, out of the land or in to it, as far as `WALK`.
   */
  function meet(u: number, v: number, k: number, frame: Frame): Met | undefined {
    let height: number | undefined;
    if (frame === UP) height = topAt(u, v, k);
    else {
      const solidAt = (at: number) => land.solid(...cellIn(frame, u, v, at, cell));
      height = k;
      if (solidAt(height)) while (height < k + WALK && solidAt(height)) height++;
      else while (height > k - WALK && !solidAt(height - 1)) height--;
      if (solidAt(height) || !solidAt(height - 1)) return undefined;
    }
    if (height === undefined) return undefined;
    const top = kindOf(...cellIn(frame, u, v, height - 1, cell));
    const under = kindOf(...cellIn(frame, u, v, height - 2, cell));
    return { cells: height, top: top === Kind.air ? Kind.soil : top, body: under === Kind.air ? top : under };
  }

  return { topAt, kindOf, meet };
}

/** The plane a land stroke keeps to once its first tick aims, with the cell on it the view last crossed. */
type Course = Plane & { readonly target: Target };

/**
 * A held press, of the brush's inverse or not: the ticks applied and due, the land ticks queued to
 * go in, where the last tick aimed, from which a fast stroke spaces its next ones, its plane with how
 * deep a sphere bit each spot, and the plane the last stroke kept to.
 */
type Held = { readonly is: 'held'; readonly inverse: boolean; applied: number; due: number; queued: number; last?: Target; plane?: Course & { readonly spots: Map<string, number> }; left?: Course };

/**
 * The press: idle, with the plane the last land stroke kept to, which the ring keeps to while the
 * aim stays about where the stroke ended, as in the dent it carved; held; or settling, lifted or
 * put back with land ticks still queued, which go in before it is idle. The ghost reads the land
 * and the stroke's columns only while no land tick is queued, so it never sees half a tick.
 */
type Stroke = { readonly is: 'idle'; left?: Course } | Held | { readonly is: 'settling'; queued: number; left?: Course };

/** The ticks a held stroke lays next, and the stroke as they leave it: its due and applied ticks, its last aim, its plane and the spots they sink. */
interface Sequence {
  readonly ticks: readonly Tick[];
  readonly due: number;
  readonly applied: number;
  readonly last: Target | undefined;
  readonly plane: Held['plane'];
  readonly spots: ReadonlyMap<string, number>;
}

/** The box of columns a search has read so far, which grows as it reads. */
type Read = [x0: number, y0: number, z0: number, x1: number, y1: number, z1: number];

/**
 * The fill's answer for the column it would start from and its level: still searching, a batch
 * a frame, with whether a press waits on it; the closed basins it would fill, with their columns;
 * open, where it spills over; or over budget, where a basin runs past the columns a fill takes.
 * Each holds the box of the columns its search read, which a change to the land there drops it by.
 */
type Answer = { readonly key: string; readonly level: number; readonly read: Box } & (
  | { readonly is: 'searching'; readonly at: readonly [x: number, z: number]; readonly search: Generator<void, Answer>; pressed: boolean }
  | { readonly is: 'closed'; readonly basins: readonly Basin[]; readonly columns: number }
  | { readonly is: 'open' | 'overBudget' }
);

/**
 * What the ghost shows, made again from the aim, the settings and the stroke every frame no land
 * tick is queued: nothing; the plan the GPU builds a brush's ticks from; or a fill's answer, whose
 * level shows once closed.
 */
type Preview = { readonly at: 'none' } | { readonly at: 'live'; readonly plan: ghostOf.Plan } | { readonly at: 'basin'; readonly answer: Answer };
const NOTHING: Preview = { at: 'none' };

/**
 * Creates brush mode, off. Off, it costs a frame nothing but the tests of `on`; on, it walks the
 * view to the land each frame and draws its ring over the finished picture.
 */
export function create(root: TgpuRoot, land: Land) {
  const { blocks } = land;
  const ring = root.createUniform(Ring);
  const points = Array.from({ length: POINTS }, () => d.vec4f());
  const ghost = ghostOf.create(root, land.ground);
  let stroke: Stroke = { is: 'idle' };
  let preview: Preview = NOTHING;
  /** The fill's answer where it last aimed, while it aims or presses. */
  let answer: Answer | undefined;
  /** The kind adding lays, as the last frame's ticks were asked for. */
  let adding: number = Kind.stone;
  const shown = { points, size: d.vec4f(), color: d.vec4f() };
  const target: Target & { found: boolean } = { x: 0, y: 0, z: 0, nx: 0, ny: 0, nz: 0, found: false };
  const strokes = historyOf<Kept>(KEPT);
  /** The strokes whose ticks are still queued, which the history may not hold yet. */
  const unsettled = new Set<Kept>();
  /** The journal, read for the cells the kept strokes wrote and the rules laid over them since. */
  const journal = blocks.bricks.reader();
  /**
   * The cells the kept strokes wrote, by brick, whose every rule laid the journal hears: one that
   * leaves a written cell as it is now still lies over it once undo takes the stroke back.
   */
  const written = new Uint32Array(CELLS / 32);
  blocks.bricks.keep((bx, by, bz) => {
    sync();
    const key = brickKey(bx, by, bz);
    let any = false;
    const add = (kept: Kept) => {
      const marks = kept.bricks.get(key)?.wrote;
      if (!marks) return;
      if (!any) written.fill(0);
      any = true;
      for (let n = 0; n < marks.length; n++) written[n]! |= marks[n]!;
    };
    for (const kept of unsettled) add(kept);
    strokes.each(add);
    return any ? written : undefined;
  });
  let on = false;
  let chosen = 0;
  let radius: number = START.radius;
  let strength: number = START.strength;
  /** Each brush's radius and strength as it was left, which taking it again brings back. */
  const kept: (readonly [radius: number, strength: number])[] = [];
  /** The edit the ticks applied since the last lift go into, what undo keeps of it, and its number from 1, which the ghost knows its columns by. */
  let edit: Edit | undefined;
  let keeping: Kept | undefined;
  let edits = 0;
  /** The sequence the frame's ghost was made from, by what it was made from, which `ticks` lays when they agree. */
  let made: { readonly held: Held; readonly key: string; readonly sequence: Sequence } | undefined;
  /** The pour a water stroke moves with its ticks. */
  let stream: Stream | undefined;
  /** What the last fill did, for the readout. */
  let filled = '';
  /** The fills that run: the basin's columns with their ground, its level, its pours and the seconds it has run. */
  const fills: { columns: Map<number, readonly [number, number, number]>; level: number; streams: Stream[] }[] = [];
  let looked = 0;

  const reads = readsOf(land);
  const { topAt, meet } = reads;

  /** Lays the ring's points about a centre, flat across the plane square to the axis `normal`, a little off it. */
  function loop([x, y, z]: readonly number[], reach: number, [nx, ny, nz]: readonly number[]) {
    // Two axes across the plane
    const [ux, uy, vy, vz] = nx !== 0 ? [0, 1, 0, 1] : nz !== 0 ? [1, 0, 1, 0] : [1, 0, 0, 1];
    for (let n = 0; n < POINTS; n++) {
      const turn = (n / POINTS) * Math.PI * 2;
      const [cos, sin] = [Math.cos(turn) * reach, Math.sin(turn) * reach];
      const point = points[n]!;
      point.x = x + ux * cos + nx * 0.06;
      point.y = y + uy * cos + vy * sin + ny * 0.06;
      point.z = z + vz * sin + nz * 0.06;
      point.w = 1;
    }
  }

  /**
   * Searches for the basins a fill from the column `x, z` would fill to `level`, then lays their
   * level and sends it, a batch at a time.
   */
  function* search(key: string, x: number, z: number, level: number, read: Read): Generator<void, Answer> {
    const { basins, over } = yield* basinsAt(x, z, level, read);
    if (basins.length === 0) return { is: over ? 'overBudget' : 'open', key, level, read };
    const sheets = new Map<number, readonly [number, number, number]>();
    for (const { columns } of basins) {
      for (const [at, [cx, cz]] of columns) {
        sheets.set(at, [cx, cz, level]);
        if (sheets.size % 1024 === 0) yield;
      }
    }
    ghost.clear();
    yield* ghost.sheets(sheets, columnKey, ghostOf.Tone.level);
    ghost.send();
    return { is: 'closed', key, level, basins, columns: sheets.size, read };
  }

  /** A search for the fill's answer from the column `x, z` to `level`, which has read its columns' whole height. */
  const searching = (x: number, z: number, level: number, pressed = false): Answer => {
    const key = `${x},${z},${level}`;
    const read: Read = [x, -Infinity, z, x + 1, Infinity, z + 1];
    return { is: 'searching', key, at: [x, z], level, read, search: search(key, x, z, level, read), pressed };
  };

  /**
   * Runs the fill's search for this frame's share, and fills what it found if a press waits on
   * it: so a press never searches all at once in the frame it comes. A press's search runs in
   * `settle`, brush mode shown or not; the aim's in the ghost's `record`.
   */
  function advance() {
    if (answer?.is !== 'searching') return;
    const { pressed } = answer;
    const began = performance.now();
    while (answer.is === 'searching' && performance.now() - began < SEARCH) {
      const step = answer.search.next();
      if (step.done) answer = step.value;
    }
    if (pressed && answer.is !== 'searching') pour(answer);
  }

  /** Lets the fill's answer go, which the land changed under or the ghost no longer shows: a press waiting on its search waits on a new one. */
  function forget() {
    answer = answer?.is === 'searching' && answer.pressed ? searching(...answer.at, answer.level, true) : undefined;
  }

  /** Whether a press waits on the fill's search. */
  const pressed = () => answer?.is === 'searching' && answer.pressed;

  /** The fill's answer where it aims: the one it has, or one it starts, unless a press waits on another; searched for this frame's share. */
  function answerAt(): Answer {
    sync();
    const [x, , z] = openOf(target);
    const level = levelOf(target);
    if (answer?.key !== `${x},${z},${level}` && !pressed()) answer = searching(x, z, level);
    if (!pressed()) advance();
    return (answer ??= searching(x, z, level));
  }

  /** How far a held sphere sinks into its plane a tick. */
  const sinking = () => (strength * Math.max(RISE, radius)) / TICKS;

  /**
   * The ticks a held stroke lays after `dt` seconds more at the cell aimed at, adding `kind`, and
   * the stroke as they leave it, which this leaves as it is: the ticks due folded into one, or for
   * a land stroke that moved far, shared among a few spaced along the way; and none while a land
   * tick before is still queued, which folds into the next as many as `FOLDED`. A land stroke's
   * first tick fixes the plane it keeps to, and a sphere's ticks sink into it as `sunk` says. With
   * `next`, a frame none is due in gives the one that comes next, for the ghost.
   */
  function sequenceOf(held: Held, dt: number, kind: number, next = false): Sequence {
    const brush = NAMES[chosen]!;
    const shaping = brush !== 'water' && brush !== 'fill';
    const waits = shaping && held.queued > 0;
    let due = Math.min(held.due + dt, Math.max(held.due, (waits ? FOLDED : CATCH_UP) / TICKS));
    const none: Sequence = { ticks: [], due, applied: held.applied, last: held.last, plane: held.plane, spots: new Map() };
    if (waits) return none;
    // A fill is one tick a press
    let times = brush !== 'fill' ? Math.floor(due * TICKS) : held.applied === 0 ? Math.min(1, Math.floor(due * TICKS)) : 0;
    if (times === 0 && next && (brush !== 'fill' || held.applied === 0)) times = 1;
    if (times === 0) return none;
    due -= times / TICKS;
    const { x, y, z, nx, ny, nz } = target;
    const plane = held.plane ?? (shaping ? { ...planeOf(target), target: { x, y, z, nx, ny, nz }, spots: new Map<string, number>() } : undefined);
    const from = held.last;
    const last = { x, y, z, nx, ny, nz };
    const tickAt = (at: Target, share: number): Tick => ({ brush, target: at, radius, strength, inverse: held.inverse, kind, ...(share !== 1 ? { times: share } : {}) });
    // A land stroke that moved far since its last tick lays ticks spaced along the way, on the same face, sharing its ticks
    const along = from && shaping && from.nx === nx && from.ny === ny && from.nz === nz ? Math.hypot(x - from.x, y - from.y, z - from.z) : 0;
    const steps = Math.min(SPACED, Math.ceil(along / Math.max(1, radius / 2)));
    const spaced =
      steps <= 1
        ? [tickAt(last, times)]
        : Array.from({ length: steps }, (_, n) => {
            const t = (n + 1) / steps;
            const at = (a: number, b: number) => Math.round(a + (b - a) * t);
            return tickAt({ x: at(from!.x, x), y: at(from!.y, y), z: at(from!.z, z), nx, ny, nz }, times / steps);
          });
    const made = { due, applied: held.applied + times, last, plane };
    if (brush !== 'sphere') return { ...made, ticks: spaced, spots: new Map() };
    // The spots the ticks sink, kept apart from the stroke's until they are laid
    const spots = new Map<string, number>();
    const depths = { get: (key: string) => (spots.has(key) ? spots.get(key) : plane!.spots.get(key)), set: (key: string, depth: number) => spots.set(key, depth) };
    const ticks = spaced.flatMap((tick) => sunk(depths, plane!, tick, sinking()) ?? []);
    if (next && ticks.length === 0) ticks.push(nextSunk(depths, plane!, spaced.at(-1)!, sinking()));
    return { ...made, ticks, spots };
  }

  /** The sequence a held stroke lays after `dt` seconds more, made once for the ghost and `ticks` alike while the stroke, the aim and the settings stay. */
  function sequenceFor(held: Held, dt: number) {
    const key = [dt, held.due, held.applied, held.queued, chosen, radius, strength, target.x, target.y, target.z, target.nx, target.ny, target.nz].join();
    if (made?.held !== held || made.key !== key) made = { held, key, sequence: sequenceOf(held, dt, adding) };
    return made.sequence;
  }

  /**
   * The ghost the aim, the settings and the stroke ask for this frame of `dt` seconds. At rest, a
   * stroke's first tick, or the water the water brush would pour on the tops or drain; held, the
   * ticks the frame lays, which `ticks` gives, or where none is due the next.
   */
  function previewOf(dt: number): Preview {
    if (!target.found) return NOTHING;
    const brush = NAMES[chosen]!;
    const held = stroke.is === 'held' ? stroke : undefined;
    if (brush === 'fill') return held ? NOTHING : { at: 'basin', answer: answerAt() };
    const { x, y, z, nx, ny, nz } = target;
    if (!held) return { at: 'live', plan: planOf([{ brush, target: { x, y, z, nx, ny, nz }, radius, strength, inverse: inverseOf(brush, false), kind: adding }], land.player()) };
    const { ticks } = sequenceFor(held, dt);
    const shown = ticks.length > 0 ? ticks : sequenceOf(held, dt, adding, true).ticks;
    if (shown.length === 0) return NOTHING;
    const columns = (brush === 'raise' || brush === 'smooth') && edit;
    return { at: 'live', plan: planOf(shown, land.player(), columns ? edit!.ticks : 0, columns ? edits : 0) };
  }

  /** The kept stroke of a number, while undo keeps it or its ticks are queued. */
  function keptOf(number: number) {
    let found: Kept | undefined;
    for (const kept of unsettled) if (kept.stroke === number) found = kept;
    strokes.each((kept) => {
      if (kept.stroke === number) found = kept;
    });
    return found;
  }

  /** Marks the cells a tick of a kept stroke changed as written, with their rules before its first write and after its last. */
  function write(kept: Kept, delta: Delta) {
    const key = brickKey(delta.bx, delta.by, delta.bz);
    let written = kept.bricks.get(key);
    if (!written) {
      written = { at: [delta.bx, delta.by, delta.bz], wrote: new Uint32Array(CELLS / 32), before: new Uint16Array(CELLS), after: new Uint16Array(CELLS), between: undefined, since: undefined };
      kept.bricks.set(key, written);
    }
    const { since } = written;
    for (let n = 0; n < delta.cells.length; n++) {
      const cell = delta.cells[n]!;
      if (!wrote(written, cell)) {
        written.wrote[cell >> 5]! |= 1 << (cell & 31);
        written.before[cell] = delta.before[n]!;
      } else if (since && since[cell] !== IDENTITY) {
        // What others laid since the stroke last wrote the cell now lies between its writes
        written.between ??= new Uint16Array(CELLS).fill(IDENTITY);
        written.between[cell] = compose(written.between[cell]!, since[cell]!);
        since[cell] = IDENTITY;
      }
      written.after[cell] = delta.after[n]!;
    }
  }

  /** Lays a delta's rule over what was laid since at each cell a kept stroke wrote. */
  function layOver(kept: Kept, delta: Delta, op: number) {
    const written = kept.bricks.get(brickKey(delta.bx, delta.by, delta.bz));
    if (!written) return;
    for (const cell of delta.cells) {
      if (!wrote(written, cell)) continue;
      written.since ??= new Uint16Array(CELLS).fill(IDENTITY);
      written.since[cell] = compose(written.since[cell]!, op);
    }
  }

  /**
   * Reads the journal up to now into the kept strokes: a tick's cells into its stroke, and every
   * other rule laid, but an undo's or a redo's, over the cells each wrote. Ticks of other strokes
   * stay out, as history: a newer stroke is undone before an older one is.
   */
  function sync() {
    journal.take((deltas) => {
      for (const delta of deltas) {
        if (answer && meets(answer.read, boxOf(delta))) forget();
        if (delta.by < 0 || delta.cause === 'undo' || delta.cause === 'redo') continue;
        if (delta.cause === 'tick') {
          const kept = keptOf(delta.stroke);
          if (kept) write(kept, delta);
          continue;
        }
        const op = delta.op;
        if (op === undefined) continue;
        for (const kept of unsettled) layOver(kept, delta, op);
        strokes.each((kept) => {
          if (!unsettled.has(kept)) layOver(kept, delta, op);
        });
      }
    });
  }

  /** The rules undo sets the cells a stroke wrote to, or redo, by brick. */
  function rewritesOf(kept: Kept, redo: boolean): Rewrite[] {
    const rewrites: Rewrite[] = [];
    for (const written of kept.bricks.values()) {
      const cells: number[] = [];
      const rules: number[] = [];
      for (let cell = 0; cell < CELLS; cell++) {
        if (!wrote(written, cell)) continue;
        const since = written.since?.[cell] ?? IDENTITY;
        cells.push(cell);
        rules.push(redo ? compose(written.after[cell]!, since) : compose(written.before[cell]!, compose(written.between?.[cell] ?? IDENTITY, since)));
      }
      rewrites.push([...written.at, Uint16Array.from(cells), Uint16Array.from(rules)]);
    }
    return rewrites;
  }

  /**
   * Queues a land edit to go in after those queued before it: `ask` hands the blocks the edit and
   * what it hears. The stroke counts it queued until it goes in, `then` hearing it, or is refused,
   * and settles once nothing it queued is left.
   */
  function queue(ask: (asked: { told(answer: Unadmitted): void; then(): void }) => void, then: () => void, ended?: () => void) {
    if (stroke.is === 'idle') stroke = { is: 'settling', queued: 0, left: stroke.left };
    stroke.queued++;
    const settled = () => {
      ended?.();
      if (stroke.is === 'idle') return;
      stroke.queued--;
      if (stroke.is === 'settling' && stroke.queued === 0) stroke = { is: 'idle', left: stroke.left };
    };
    ask({
      told(answer) {
        land.told(answer);
        if (answer.kind === 'refused') settled();
      },
      then() {
        then();
        settled();
      },
    });
  }

  /**
   * Undoes the last stroke kept, or redoes the last undone, once the edits queued before have gone
   * in, if the water admits it: its cells take the rules `rewritesOf` gives over the land as it is
   * then, and the history moves.
   */
  function putBack(redo: boolean) {
    let taking: Kept | undefined;
    // An undo takes back the newest stroke, though its ticks are still queued: those waiting for room
    // it drops, and it takes back what of the stroke went in, if any
    const newest = redo ? undefined : ([...unsettled].at(-1) ?? strokes.last);
    queue(
      ({ told, then }) =>
        blocks.rewrite(
          () => {
            sync();
            taking = redo ? strokes.lastUndone : strokes.last === newest ? newest : undefined;
            return taking ? rewritesOf(taking, redo) : [];
          },
          { source: { cause: redo ? 'redo' : 'undo', edit: 0, stroke: 0 }, told, then },
        ),
      () => {
        if (!taking) return;
        if (redo) strokes.redo();
        else strokes.undo();
        land.restored();
      },
    );
  }

  /**
   * Pours water on the columns under the ring, or drains them with `inverse`, by the column before
   * the face aimed at, moving the stroke's one pour rather than starting one a tick.
   */
  function pourOn({ target, radius, strength, inverse }: Tick) {
    const [ox, oy, oz] = openOf(target);
    const [x, z] = [ox + 0.5, oz + 0.5];
    const at = { seconds: LINGERS, reach: radius, water: (inverse ? -FLOW : FLOW) * strength, y: oy + 0.5, top: 0 };
    if (!stream?.move(x, z, at)) stream = land.stream(x, z, at);
  }

  /**
   * The basins a surface at `level` fills by a column: each run of columns, joined side to side,
   * whose ground lies under the level, from the column and those beside it. Each gives its columns
   * and its lowest; one past `BASIN` columns is left out, `over` saying so, as is one the maps hold
   * no land for, which is open.
   */
  function* basinsAt(x0: number, z0: number, level: number, read: Read): Generator<void, { basins: Basin[]; over: boolean }> {
    const keyOf = columnKey;
    const topAt = (x: number, z: number, y: number) => {
      read[0] = Math.min(read[0], x);
      read[2] = Math.min(read[2], z);
      read[3] = Math.max(read[3], x + 1);
      read[5] = Math.max(read[5], z + 1);
      return reads.topAt(x, z, y);
    };
    const seen = new Set<number>();
    const basins: Basin[] = [];
    let popped = 0;
    let over = false;
    for (const [sx, sz] of [[x0, z0], [x0 + 1, z0], [x0 - 1, z0], [x0, z0 + 1], [x0, z0 - 1]] as const) {
      const ground = topAt(sx, sz, level - 1);
      if (seen.has(keyOf(sx, sz)) || ground === undefined || ground >= level) continue;
      const columns = new Map([[keyOf(sx, sz), [sx, sz, ground] as const]]);
      seen.add(keyOf(sx, sz));
      const lowest: [number, number, number] = [sx, sz, ground];
      const frontier: [number, number][] = [[sx, sz]];
      let [open, big] = [false, false];
      while (frontier.length && !open && !big) {
        const [x, z] = frontier.pop()!;
        for (const [nx, nz] of [[x + 1, z], [x - 1, z], [x, z + 1], [x, z - 1]] as const) {
          const key = keyOf(nx, nz);
          if (seen.has(key)) continue;
          const under = topAt(nx, nz, level - 1);
          if (under === undefined) open = true;
          if (under === undefined || under >= level) continue;
          seen.add(key);
          columns.set(key, [nx, nz, under]);
          frontier.push([nx, nz]);
          if (under < lowest[2]) lowest.splice(0, 3, nx, nz, under);
          if (columns.size > BASIN) big = true;
        }
        if (++popped % 16 === 0) yield;
      }
      over ||= big && !open;
      if (!open && !big) basins.push({ columns, lowest });
    }
    return { basins, over };
  }

  /**
   * Fills each closed basin beside the column before the face aimed at up to the aimed cell's top,
   * or drains it down to there where its water stands higher: from the answer the ghost found, or
   * once a search for one ends.
   */
  function fillTo({ target }: Tick) {
    sync();
    const [x, , z] = openOf(target);
    const level = levelOf(target);
    if (answer?.key !== `${x},${z},${level}`) answer = searching(x, z, level);
    if (answer.is === 'searching') answer.pressed = true;
    else pour(answer);
  }

  /**
   * Fills the basins of an answer from their lowest columns and those about them that the basin
   * holds, and lets the answer go, so its level is found again over the water.
   */
  function pour(found: Exclude<Answer, { is: 'searching' }>) {
    answer = undefined;
    if (found.is !== 'closed') {
      filled = found.is === 'open' ? 'spills over, aim lower' : 'too big to fill';
      return;
    }
    const { basins, level } = found;
    const keyOf = columnKey;
    let started = 0;
    for (const { columns, lowest } of basins) {
      const [x, z, ground] = lowest;
      // A new level takes over from the fills running in the basin
      for (let n = fills.length - 1; n >= 0; n--) if (fills[n]!.columns.has(keyOf(x, z))) end(n);
      let reach = 0.5;
      while (reach < 3 && [...disc(reach + 1)].every(([dx, dz]) => columns.has(keyOf(x + dx, z + dz)))) reach++;
      // One pour fills up to the level and one draws down to it, so the water sloshing past it either way comes back
      const streams = [FILL.rate, -FILL.rate].flatMap((rate) => land.stream(x + 0.5, z + 0.5, { seconds: FILL.seconds, reach, water: rate, y: ground + 0.5, top: level }) ?? []);
      if (streams.length) fills.push({ columns, level, streams });
      started += streams.length;
    }
    filled = started ? `${found.columns} columns` : 'too many pours';
  }

  /** Ends the `n`th fill's pours and forgets it. */
  function end(n: number) {
    for (const stream of fills[n]!.streams) stream.stop();
    fills.splice(n, 1);
  }

  return {
    /**
     * Runs the search a fill's press waits on, while no land tick is queued, and pours once it
     * ends. Ends a granted fill when the sampled basin reaches its level or its streams end.
     */
    settle(dt: number) {
      sync();
      if (pressed() && (stroke.is === 'idle' || stroke.queued === 0)) advance();
      if (fills.length === 0) return;
      if ((looked += dt) < FILL.every) return;
      looked = 0;
      for (let n = fills.length - 1; n >= 0; n--) {
        const { columns, level, streams } = fills[n]!;
        if (streams.every((stream) => stream.state.kind === 'ended')) {
          end(n);
          continue;
        }
        if (streams.some((stream) => stream.state.kind === 'blocked')) continue;
        let [known, off] = [0, 0];
        for (const [x, z, ground] of columns.values()) {
          const water = land.waterAt(x, z, ground);
          if (water === undefined) continue;
          known++;
          off = Math.max(off, Math.abs(ground + water - level));
        }
        if (known === columns.size && off < FILL.near) end(n);
      }
    },

    /** How many faces of the fill's level show. */
    get ghostFaces() {
      return ghost.count;
    },
    /** Whether the ghost shows this frame: a brush's live plan, or a fill's closed basins. */
    get ghostShows() {
      return preview.at === 'live' || ghost.count > 0;
    },
    /** The face the brush aims at, as the last `show` found it. */
    get target(): Readonly<Target & { found: boolean }> {
      return target;
    },
    /** The plan the GPU builds the ghost from this frame, if any. */
    get plan() {
      return preview.at === 'live' ? preview.plan : undefined;
    },
    /**
     * Makes the ghost from the aim `show` found, once the frame's land work is in, so a held
     * stroke's ticks follow the ones that just went in; and records the passes that build it.
     * While land ticks are queued the ghost stays as it was, and the fill's searches wait.
     */
    record(frame: Recording) {
      if (stroke.is !== 'idle' && stroke.queued > 0) return;
      preview = previewOf(frame.dt);
      // The fill's level goes once the ghost shows something else, unless a press waits on it
      if (preview.at !== 'basin' && stroke.is !== 'held' && !pressed()) answer = undefined;
      // A fill's level shows from when its answer closes until the aim moves off it
      if (preview.at === 'live') {
        const { stroke: known } = preview.plan;
        if (known !== 0) edit!.columns.changed((columns, bare) => ghost.know(known, columns, bare));
        ghost.plan(preview.plan);
      } else if (preview.at === 'none' || preview.answer.is !== 'closed') ghost.plan(undefined);
      if (preview.at !== 'live') return;
      ghost.mirror(blocks.bricks, blocks.corner);
      ghost.record(frame);
    },
    /** How many faces the ghost last drew, and the faces, read back: for tests and timing. */
    ghostDrawn: () => ghost.drawn(),
    ghostRead: () => ghost.read(),
    /** The land the brushes read and change. */
    land,
    /** How many fills run. */
    get filling() {
      return fills.length;
    },
    /** Whether the fill's answer where it aims is still being searched for. */
    get laying() {
      return answer?.is === 'searching';
    },

    /** The chosen brush's name. */
    get brush() {
      return NAMES[chosen]!;
    },
    get on() {
      return on;
    },
    /** Turns brush mode on or off, and says which. */
    toggle() {
      this.lift();
      on = !on;
      return on;
    },

    /** Takes the next brush, and says which. */
    cycle() {
      return this.choose(NAMES[(chosen + 1) % NAMES.length]!);
    },

    /** Takes the brush named, and says which. */
    choose(name: string) {
      this.lift();
      kept[chosen] = [radius, strength];
      chosen = Math.max(0, NAMES.indexOf(name));
      [radius, strength] = kept[chosen] ?? [START.radius, START.strength];
      return NAMES[chosen]!;
    },

    /** The chosen brush's radius, in cells, and its strength, from 0 to 1. */
    get radius() {
      return radius;
    },
    get strength() {
      return strength;
    },

    /**
     * Steps the radius, or with `strength` the strength, to the next of its values, or the one
     * before with a negative `step`; from between two it lands on the nearer one past it. Past the
     * last it stays, or with `round` goes round to the first.
     */
    turn(step: number, which: 'radius' | 'strength', round = false) {
      const values: readonly number[] = which === 'radius' ? SIZES : STRENGTHS;
      const value = which === 'radius' ? radius : strength;
      const at = step > 0 ? values.findIndex((each) => each > value + 1e-6) : values.findLastIndex((each) => each < value - 1e-6);
      if (at < 0 && !round) return;
      const to = at < 0 ? values.at(step > 0 ? 0 : -1)! : values[Math.min(values.length - 1, Math.max(0, at + step - Math.sign(step)))]!;
      if (which === 'radius') radius = to;
      else strength = to;
    },

    /** Sets the radius, in cells, between the wheel's steps or on one. */
    setRadius(to: number) {
      radius = Math.min(SIZES.at(-1)!, Math.max(SIZES[0], to));
    },

    /** Starts a stroke, of the brush's inverse with `inverse`: carving, lowering, roughening or draining; after the land ticks still queued. */
    press(inverse: boolean) {
      this.lift();
      stroke = { is: 'held', inverse, applied: 0, due: 1 / TICKS, queued: stroke.is === 'idle' ? 0 : stroke.queued, left: stroke.left };
    },

    /** Ends the stroke, if one runs, its edit and its pour; it settles while its land ticks go in. */
    lift() {
      if (stroke.is === 'held') {
        const left = stroke.plane ?? stroke.left;
        stroke = stroke.queued > 0 ? { is: 'settling', queued: stroke.queued, left } : { is: 'idle', left };
        // Its level went while held, and is searched for again, unless a press waits on it
        if (!pressed()) answer = undefined;
      }
      edit = undefined;
      keeping = undefined;
      stream?.stop();
      stream = undefined;
    },

    /** Whether a stroke runs. */
    get stroking() {
      return stroke.is === 'held';
    },

    /**
     * Aims along the view from the eye, and lays the ring over the land where it lands: the
     * brush's footprint on the ground and a mark on the face it looks at. A land stroke aims at
     * its plane instead, where the view crosses it, or where it last did.
     */
    show(eye: readonly number[], along: readonly number[], width: number, height: number) {
      const plane = stroke.is === 'held' ? stroke.plane : undefined;
      if (plane) {
        if (!cross(plane, eye, along, REACH, target)) Object.assign(target, plane.target);
        Object.assign(plane.target, target);
        target.found = true;
      } else aimAlong(eye, along, REACH, land, target, 'last');
      // The ring outlines the brush's reach on the face aimed at, or marks the cell a fill takes its level from
      const { left } = stroke;
      if (left && (!target.found || Math.hypot(target.x - left.target.x, target.y - left.target.y, target.z - left.target.z) > radius * 2 + 2)) stroke.left = undefined;
      if (target.found) {
        const [nx, ny, nz] = stroke.left?.normal ?? [target.nx, target.ny, target.nz];
        loop([target.x + 0.5 + nx * 0.5, target.y + 0.5 + ny * 0.5, target.z + 0.5 + nz * 0.5], NAMES[chosen] === 'fill' ? 0.4 : radius, nx || ny || nz ? [nx, ny, nz] : [0, 1, 0]);
      } else for (const point of points) point.w = 0;
      shown.size = d.vec4f(width, height, Math.max(3, width / 640), 0);
      shown.color = stroke.is === 'held' && stroke.inverse ? d.vec4f(1, 0.55, 0.35, 1) : d.vec4f(0.95, 0.97, 1, 1);
      ring.write(shown);
    },

    /**
     * The ticks a held stroke is due after `dt` seconds more, at the cell the view lands on, adding
     * `kind`, as `sequenceOf` says: the ones the ghost showed this frame where it was made for the
     * same `dt`. They are the stroke's from then on.
     */
    ticks(dt: number, kind: number): Tick[] {
      adding = kind;
      if (stroke.is !== 'held' || !target.found) return [];
      const held = stroke;
      const { ticks, due, applied, last, plane, spots } = sequenceFor(held, dt);
      Object.assign(held, { due, applied, last, plane });
      for (const [key, depth] of spots) plane!.spots.set(key, depth);
      made = undefined;
      return ticks.map((tick) => (tick.kind === kind ? tick : { ...tick, kind }));
    },

    /**
     * Applies a tick of the stroke that runs, or starts one: its shapes are made and go in after
     * the shapes before them, and undo keeps the cells they change as the journal tells them. Says
     * whether the land took the tick.
     */
    apply(tick: Tick): boolean {
      if (tick.brush === 'water') return (pourOn(tick), true);
      if (tick.brush === 'fill') return (fillTo(tick), true);
      if (land.refused()) return false;
      const brush = BRUSHES.find((each) => each.name === tick.brush);
      if (!brush) return false;
      if (!edit || !keeping) {
        edit = { land, columns: columnsOf(meet), ticks: 0 };
        keeping = { stroke: ++edits, bricks: new Map(), queued: 0 };
      }
      const into = edit;
      const kept = keeping;
      kept.queued++;
      unsettled.add(kept);
      queue(
        ({ told, then }) =>
          blocks.stamp(
            (function* () {
              const shapes = yield* brush.shapes(tick, into);
              into.ticks++;
              return shapes;
            })(),
            then,
            { source: { cause: 'tick', edit: 0, stroke: kept.stroke }, told },
          ),
        () => {
          // A stroke joins the history once its first tick goes in
          if (strokes.last !== kept) strokes.push(kept);
        },
        () => {
          if (--kept.queued === 0) unsettled.delete(kept);
        },
      );
      return true;
    },

    /** Takes back the last stroke kept, if any, and says whether there was one. Water is not taken back. */
    undo() {
      this.lift();
      if (!strokes.undoable && unsettled.size === 0) return false;
      putBack(false);
      return true;
    },

    /** Whether a land stroke can be taken back, a stroke still queued too, or done again. */
    get undoable() {
      return strokes.undoable || unsettled.size > 0;
    },
    get redoable() {
      return strokes.redoable;
    },

    /**
     * What the fill would do where the eye lands, as the ghost last found: the level and the
     * columns of the basins it would fill, none where the water would spill; or nothing in reach.
     */
    get aimed() {
      return { found: target.found, level: answer?.level ?? levelOf(target), columns: answer?.is === 'closed' ? answer.columns : 0 };
    },

    /** Does the last stroke undone again, if any, and says whether there was one. */
    redo() {
      this.lift();
      if (!strokes.redoable) return false;
      putBack(true);
      return true;
    },

    /** The brush, its radius and strength, and the column under the target, for the readout. */
    describe() {
      const [x, y, z] = openOf(target);
      const named = (kind: number | undefined) => Object.keys(Kind).find((name) => Kind[name as keyof typeof Kind] === kind) ?? '?';
      // Numbers keep their width, so the line holds still as they change
      const wide = (value: number | string, width: number) => String(value).padStart(width);
      const brush =
        NAMES[chosen] === 'fill'
          ? `fill to ${wide(levelOf(target), 3)} · ${answer?.is === 'closed' ? `${wide(answer.columns, 5)} columns` : answer?.is === 'searching' ? 'searching    ' : answer?.is === 'overBudget' ? 'too big      ' : 'spills over  '}${filled ? ` · last ${filled}` : ''}`
          : `${NAMES[chosen]!.padEnd(6)} r ${wide(radius.toFixed(1), 4)} s ${strength.toFixed(2)}`;
      if (!target.found) return `${brush} · no land in reach`;
      const column = meet(x, z, y, UP);
      const water = land.waterAt(x, z);
      return `${brush} · column ${wide(x, 6)}, ${wide(z, 6)}: ground ${wide(column?.cells ?? '?', 3)}, ${named(column?.top).padEnd(6)}${water ? `, water ${wide(water.toFixed(1), 4)}` : ''}${blocks.holds(x, z) ? '' : ' (maps)'}`;
    },

    /** The ring, which a pass over the finished picture draws while brush mode is on. */
    drawing: passes.drawing({
      label: 'brush ring',
      Vertex: Strip,
      at: (vertexIndex: number, _instanceIndex: number) => {
        'use gpu';
        const segment = std.intdiv(vertexIndex, 6);
        const corner = vertexIndex - segment * 6;
        const first = std.intdiv(segment, POINTS) * POINTS;
        const a = ring.$.points[segment];
        const b = ring.$.points[first + ((segment - first + 1) % POINTS)];
        const ca = cameras.current.$.viewProjection * d.vec4f(a.xyz, 1);
        const cb = cameras.current.$.viewProjection * d.vec4f(b.xyz, 1);
        const half = ring.$.size.xy * 0.5;
        const along = (cb.xy / cb.w - ca.xy / ca.w) * half;
        const way = along / std.max(std.length(along), 1e-4);
        const side = std.select(d.f32(-1), d.f32(1), corner === 2 || corner === 4 || corner === 5);
        const end = std.select(ca, cb, corner === 1 || corner === 2 || corner === 4);
        const offset = (d.vec2f(-way.y, way.x) * side * ring.$.size.z * 0.5) / half;
        // A segment with an end behind the eye is left out
        const kept = std.select(d.f32(0), a.w * b.w, ca.w > 0.05 && cb.w > 0.05);
        return Strip({ position: d.vec4f(end.xy + offset * end.w, end.w * 0.5, end.w) * kept, across: side });
      },
      pixelOf: (strip) => {
        'use gpu';
        const edge = std.abs(strip.across);
        const core = 1 - std.smoothstep(0.3, 0.55, edge);
        const alpha = 1 - std.smoothstep(0.75, 1, edge);
        return Seen({ color: d.vec4f(std.mix(d.vec3f(0.04), ring.$.color.xyz, core), alpha * 0.92) });
      },
      color: passes.shaded,
      translucent: true,
      draw: (pass) => pass.draw(POINTS * 6),
    }),
    /** The ghost of what the brush would do, which the same pass draws under the ring. */
    ghost: ghost.drawing,

    /** Frees the ghost's buffers. */
    destroy() {
      ghost.destroy();
      journal.close();
      blocks.bricks.keep(undefined);
    },
  };
}
