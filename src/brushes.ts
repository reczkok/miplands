import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { cellNoise } from './blasts.ts';
import { type Blocks, Mode, type Shape, stampIndex } from './blocks.ts';
import { type Brick, SIDE } from './bricks.ts';
import { CEILING, Kind } from './cells.ts';
import type { Fluid } from './fluid.ts';
import * as ghostOf from './ghost.ts';
import { aimAlong, type Target } from './player.ts';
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
const SIZES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48] as const;
const STRENGTHS = [0.1, 0.25, 0.5, 0.75, 1] as const;
const START = { radius: 6, strength: 1 };
/** How fast raise moves a column's top at the ring's centre at full strength, in cells a second, and at least as fast as its radius. */
const RISE = 10;
/** The share of the way to its neighbours' mean smooth moves a column's top in a second at full strength. */
const SETTLE = 6;
/** How far roughen pushes a column's top at random at full strength, in cells a second. */
const ROUGH = 3;
/** Points around the ring that marks the face aimed at. */
const POINTS = 48;
/**
 * The milliseconds a frame gives a ghost to lay, and how long, in milliseconds, the aim and the
 * brush must rest before one is laid: until then the ring alone shows where the brush reaches.
 */
const GHOSTING = 1.5;
const REST = 150;
/** How far a column brush's row is followed from the open cell to find the land's face, in cells. */
const WALK = SIZES.at(-1)! + 2;
/** Rows or cells a brush's or a ghost's work runs between yields. */
const BATCH = 512;
/** The most ticks a fast stroke spaces along its path between two frames' aims, one each half radius. */
const SPACED = 4;
/** How fast the water brush pours or drains each column under its ring at full strength, in cells a second. */
const FLOW = 8;
/** How long a water stroke's pour runs past its last tick, so a slow frame does not break it and a lost lift ends it. */
const LINGERS = 3 / TICKS;
/** The most columns a basin the fill brush fills holds; one that runs on past them is open. */
const BASIN = 16384;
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
  /** The water's depth over a column where the CPU knows it. */
  waterAt(x: number, z: number): number | undefined;
  /** Whether a cell must stay open, as one the player stands in. */
  clear(x: number, y: number, z: number): boolean;
  /** Whether the land takes no more changes now, which says why. */
  refused(): boolean;
  /** Hears that a tick's shapes went in. */
  changed(): void;
  /** Hears that bricks were put back, so the volume's cells must follow them. */
  restored(): void;
  /** Starts a pour the water brushes move and end. */
  stream: Fluid['stream'];
}

type Stream = NonNullable<ReturnType<Fluid['stream']>>;

/**
 * A column's top as a stroke moves it: in cells, with a fraction; the whole cells it holds; the
 * kinds of its top and of what lies under it; and its top as the stroke met it. A column is a row
 * of cells along a frame's axis, and its top the land's face across it.
 */
interface Column {
  height: number;
  cells: number;
  top: number;
  body: number;
  readonly met: number;
}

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
export function columnsOf(meet: (u: number, v: number, k: number, frame: Frame) => Omit<Column, 'met'> | undefined) {
  const met = new Map<number, Column | null>();
  return {
    /** The column at `u, v` of a frame, met the first time by height `k`, the open cell the tick aimed at. */
    at(u: number, v: number, k: number, frame = UP) {
      const key = ((u + 2 ** 20) * 2 ** 21 + v + 2 ** 20) * 8 + frame.index;
      let column = met.get(key);
      if (column === undefined) {
        const found = meet(u, v, k, frame);
        met.set(key, (column = found ? { ...found, met: found.height } : null));
      }
      return column ?? undefined;
    },
    /** Moves a column's top to `height`, and returns the cells it held before. */
    move(column: Column, height: number) {
      const was = column.cells;
      column.height = height;
      column.cells = Math.round(column.height);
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
    /** Whether there is a thing to undo, or to redo. */
    get undoable() {
      return done.length > 0;
    },
    get redoable() {
      return undone.length > 0;
    },
  };
}

/** A brick's place and a copy of it, or undefined where none was laid. */
type Kept = readonly [bx: number, by: number, bz: number, brick: Brick | undefined];

/** A stroke: its columns, and copies of the bricks it changed as they were before it and, once undone, after it. */
export interface Stroke {
  readonly land: Land;
  readonly columns: Columns;
  readonly before: Map<number, Kept>;
  after: Kept[] | undefined;
  /** The ticks applied so far. */
  ticks: number;
}

/** A tool for the land: what one tick of a stroke lays, worked out a batch at a time. */
interface Brush {
  readonly name: string;
  shapes(tick: Tick, stroke: Stroke): Generator<void, Shape[]>;
}

/** How strong a tick is, its folded ticks counted. */
const strengthOf = (tick: Tick) => tick.strength * (tick.times ?? 1);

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

/** How much of a brush reaches a column a share `t` of the radius out: all at the centre, softly to none at the ring. */
const falloff = (t: number) => (t >= 1 ? 0 : (1 - t * t) ** 2);

/**
 * The columns a column brush's tick reaches: the rows of the frame of the face it aims at, about
 * the open cell before it, and only those whose tops met it within a cell more than the radius of
 * the centre's, so that a corner or a drop beside the ring stays as it is.
 */
function reached(tick: Tick, stroke: Stroke) {
  const frame = frameOf(tick.target);
  const [cu, cv, k] = placeIn(frame, openOf(tick.target));
  const centre = stroke.columns.at(cu, cv, k, frame);
  return {
    frame,
    centre: [cu, cv] as const,
    at(u: number, v: number) {
      const column = stroke.columns.at(u, v, k, frame);
      return column && (!centre || Math.abs(column.met - centre.met) <= tick.radius + 1) ? column : undefined;
    },
  };
}

/**
 * The shapes a column brush's tick lays: each column under the ring moved to where `to` says,
 * all of them judged before any moves, and its cells filled or emptied to match, the bottom of
 * the world and its ceiling left as they are. A raised column keeps its top's kind on top, over
 * cells of the kind that lay under it.
 */
function* reshape(tick: Tick, stroke: Stroke, to: (column: Column, u: number, v: number, share: number) => number): Generator<void, Shape[]> {
  const { radius } = tick;
  const reach = Math.ceil(radius);
  const columns = reached(tick, stroke);
  const { frame } = columns;
  const [cu, cv] = columns.centre;
  const goals: [u: number, v: number, column: Column, height: number][] = [];
  for (let v = cv - reach; v <= cv + reach; v++) {
    for (let u = cu - reach; u <= cu + reach; u++) {
      const share = falloff(Math.hypot(u - cu, v - cv) / radius);
      const column = share > 0 ? columns.at(u, v) : undefined;
      if (column) goals.push([u, v, column, to(column, u, v, share)]);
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
  const floor = Math.max(1, min[1]!);
  size[1] = Math.min(CEILING, min[1]! + size[1]!) - floor;
  min[1] = floor;
  if (size[1]! <= 0) return [];
  const marks = marker(min as [number, number, number], size as [number, number, number]);
  const cell = [0, 0, 0];
  for (const [n, [u, v, was, { cells, top, body }]] of moved.entries()) {
    for (let k = Math.min(was, cells) - 1; k < Math.max(was, cells); k++) {
      const [x, y, z] = cellIn(frame, u, v, k, cell);
      if (y < floor || y >= floor + size[1]!) continue;
      if (k >= cells) marks.mark(x, y, z, Kind.air);
      else if (!stroke.land.clear(x, y, z)) marks.mark(x, y, z, k === cells - 1 ? top : body);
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

/**
 * A held sphere's tick on its plane, sunk under the plane when carving or raised off it when
 * adding by as deep as the spot it lands on has bitten: a fresh spot at the plane, then `step`
 * deeper a tick, as far as the radius. A spot is a square of the plane a quarter radius wide, and
 * one already stamped as deep as the tick reaches is skipped.
 */
export function sunk(spots: Map<string, number>, { axis, normal }: Plane, tick: Tick, step: number): Tick | undefined {
  const { target, radius } = tick;
  const at = [target.x, target.y, target.z];
  const wide = Math.max(1, Math.round(radius / 4));
  const key = at.map((value, n) => (n === axis ? '' : Math.floor(value / wide))).join();
  const was = spots.get(key);
  const depth = was === undefined ? 0 : Math.min(radius, was + step * (tick.times ?? 1));
  spots.set(key, depth);
  if (was !== undefined && Math.floor(depth) === Math.floor(was)) return undefined;
  const off = Math.floor(depth) * (tick.inverse ? -1 : 1);
  const [x, y, z] = at.map((value, n) => value + normal[n]! * off);
  return { ...tick, target: { ...target, x: x!, y: y!, z: z! } };
}

/** A ball: adding lays the kind into the air beside the target, carving clears it around the target. */
const sphere: Brush = {
  name: 'sphere',
  *shapes({ target, radius, inverse, kind }, { land }) {
    const [cx, cy, cz] = inverse ? [target.x, target.y, target.z] : openOf(target);
    const reach = Math.ceil(radius);
    const marks = marker([cx - reach, cy - reach, cz - reach], [reach * 2 + 1, reach * 2 + 1, reach * 2 + 1]);
    for (let y = Math.max(cy - reach, 0); y <= Math.min(cy + reach, CEILING - 1); y++) {
      for (let z = cz - reach; z <= cz + reach; z++) {
        // The run of the row inside the ball
        const left = radius * radius - (y - cy) ** 2 - (z - cz) ** 2;
        if (left < 0) continue;
        const span = Math.floor(Math.sqrt(left));
        for (let x = cx - span; x <= cx + span; x++) if (inverse || !land.clear(x, y, z)) marks.mark(x, y, z, inverse ? Kind.air : kind);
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
    // A stroke's first tick moves the centre a whole cell at least, so a tap shows
    const step = (strengthOf(tick) * Math.max(RISE, tick.radius)) / TICKS;
    const centre = stroke.ticks === 0 ? Math.max(1, step) : step;
    return reshape(tick, stroke, (column, _u, _v, share) => column.height + (tick.inverse ? -1 : 1) * centre * share);
  },
};

/**
 * Moves each column's top towards the mean of its neighbours' about it, or away from it and at
 * random, in the frame of the face aimed at: the means from sums over the square about the ring.
 */
const smooth: Brush = {
  name: 'smooth',
  *shapes(tick, stroke) {
    const near = Math.max(1, Math.round(tick.radius / 4));
    const rate = strengthOf(tick) / TICKS;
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
    return yield* reshape(tick, stroke, (column, u, v, share) => {
      const [i, j] = [u - cu + reach, v - cv + reach];
      const count = over(counts, i - near, j - near, i + near, j + near);
      const off = over(sums, i - near, j - near, i + near, j + near) / count - column.height;
      if (!tick.inverse) return column.height + off * Math.min(1, SETTLE * rate * share);
      return column.height - off * SETTLE * rate * share + (cellNoise(u, stroke.ticks, v, 0x5eed) - 0.5) * 2 * ROUGH * rate * share;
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

/**
 * Creates brush mode, off. Off, it costs a frame nothing but the tests of `on`; on, it walks the
 * view to the land each frame and draws its ring over the finished picture.
 */
export function create(root: TgpuRoot, land: Land) {
  const { blocks } = land;
  const ring = root.createUniform(Ring);
  const points = Array.from({ length: POINTS }, () => d.vec4f());
  const ghost = ghostOf.create(root);
  /** What the ghost was laid for, or is being laid for; what the aim and brush were last frame, and since when. */
  let ghosted = '';
  let aimed = '';
  /** The kind of ghost and the cell aimed at last frame, and the cells the ghost being laid and the one shown were laid at. */
  let aimedKind = '';
  let aimedSpot = '';
  let laidAt: readonly number[] = [0, 0, 0];
  let sentAt: readonly number[] = [0, 0, 0];
  let rested = 0;
  let shownAt = 0;
  /** Whether a ghost waits for the aim to rest before it is laid. */
  let waiting = false;
  /** The ghost being laid, a slice a frame, while the last one shows. */
  let laying: Generator<void, void> | undefined;
  /** How many land ticks are waiting to go in. */
  let busy = 0;
  /** The kind adding lays, as the last frame's ticks were asked for. */
  let adding: number = Kind.stone;
  /** How many columns the fill aimed at would fill, as the ghost last found, or 0 where it spills, and the level it found them under. */
  let basin = 0;
  let basinLevel = 0;
  const shown = { points, size: d.vec4f(), color: d.vec4f() };
  const target: Target & { found: boolean } = { x: 0, y: 0, z: 0, nx: 0, ny: 0, nz: 0, found: false };
  const strokes = historyOf<Stroke>(KEPT);
  let on = false;
  let chosen = 0;
  let radius: number = START.radius;
  let strength: number = START.strength;
  /** Each brush's radius and strength as it was left, which taking it again brings back. */
  const kept: (readonly [radius: number, strength: number])[] = [];
  let held: { inverse: boolean; applied: number } | undefined;
  /** The plane a land stroke keeps to once its first tick aims, the cell on it the view last crossed, and how deep a sphere bit each spot. */
  let plane: (Plane & { readonly target: Target; readonly spots: Map<string, number> }) | undefined;
  /** The last land stroke's plane once it ends, which the ring keeps to while the aim stays about where the stroke ended, as in the dent it carved. */
  let left: (Plane & { readonly target: Target }) | undefined;
  let stroke: Stroke | undefined;
  let due = 0;
  /** Where the stroke's last tick aimed, from which a fast stroke spaces its next ones. */
  let last: Target | undefined;
  /** The pour a water stroke moves with its ticks. */
  let stream: Stream | undefined;
  /** What the last fill did, for the readout. */
  let filled = '';
  /** The fills that run: the basin's columns with their ground, its level, its pours and the seconds it has run. */
  const fills: { columns: Map<number, readonly [number, number, number]>; level: number; streams: Stream[]; age: number }[] = [];
  let looked = 0;
  /** The basins the ghost last found, by the column and level, for a fill aimed there to take. */
  let lastBasins: { key: string; basins: Basin[] } | undefined;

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
  function meet(u: number, v: number, k: number, frame: Frame): Omit<Column, 'met'> | undefined {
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
    return { height, cells: height, top: top === Kind.air ? Kind.soil : top, body: under === Kind.air ? top : under };
  }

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
   * Lays the ghost of what the chosen brush would do at the target, with the button held or else
   * the first, a batch at a time: a land brush's own shapes for one tick, laid nowhere, a raise's as
   * strong as the ticks its centre takes to cross a cell and a smooth's as a second's ticks; the
   * water the water brush would pour on the column tops, or the water it would drain; and the
   * level a fill would lay over its basins.
   */
  function* lay(): Generator<void, void> {
    ghost.clear();
    const brush = NAMES[chosen]!;
    const inverse = held?.inverse ?? inverseOf(brush, false);
    const { x, y, z, nx, ny, nz } = target;
    const [ox, oy, oz] = openOf(target);
    const shaping = BRUSHES.find((each) => each.name === brush);
    if (shaping) {
      const dry: Stroke = { land, columns: columnsOf(meet), before: new Map(), after: undefined, ticks: 0 };
      const times = brush === 'sphere' || brush === 'raise' ? 1 : TICKS;
      const tick: Tick = { brush, target: { x, y, z, nx, ny, nz }, radius, strength, inverse, kind: adding, times };
      const shapes = yield* shaping.shapes(tick, dry);
      if (shapes.length === 0) return;
      // A box one cell larger each way than the shapes, toned where a shape changes a cell
      const low = [0, 1, 2].map((axis) => Math.min(...shapes.map((shape) => shape.min[axis]!)) - 1);
      const size = [0, 1, 2].map((axis) => Math.max(...shapes.map((shape) => shape.min[axis]! + shape.size[axis]!)) + 1 - low[axis]!);
      const tones = new Uint8Array(size[0]! * size[1]! * size[2]!);
      for (const shape of shapes) {
        for (let cy = 0; cy < shape.size[1]; cy++) {
          toneLayer(shape, cy, low, size, tones);
          yield;
        }
      }
      yield* ghost.cells(low, size, tones, land.solid);
    } else if (brush === 'water') {
      const sheets = new Map<number, readonly [number, number, number]>();
      let row = Number.NaN;
      for (const [dx, dz] of disc(radius)) {
        if (dz !== row) {
          row = dz;
          yield;
        }
        const [cx, cz] = [ox + dx, oz + dz];
        const ground = topAt(cx, cz, oy);
        if (ground === undefined) continue;
        const water = land.waterAt(cx, cz) ?? 0;
        if (inverse ? water > 0.02 : ground <= oy + 1) sheets.set(columnKey(cx, cz), [cx, cz, ground + (inverse ? water : 0)]);
      }
      yield* ghost.sheets(sheets, columnKey, inverse ? ghostOf.Tone.drain : ghostOf.Tone.water);
    } else {
      const level = levelOf(target);
      const sheets = new Map<number, readonly [number, number, number]>();
      for (const { columns } of yield* basinsAt(ox, oz, level)) {
        for (const [key, [cx, cz]] of columns) {
          sheets.set(key, [cx, cz, level]);
          if (sheets.size % 1024 === 0) yield;
        }
      }
      basin = sheets.size;
      basinLevel = level;
      yield* ghost.sheets(sheets, columnKey, ghostOf.Tone.level);
    }
  }

  /** Tones the cells one layer of a shape changes, in a box from `low` across `size`. */
  function toneLayer({ min, size: [wx, , wz], kind, bits }: Shape, cy: number, low: readonly number[], size: readonly number[], tones: Uint8Array) {
    const [sx, , sz] = size as [number, number, number];
    for (let cz = 0; cz < wz; cz++) {
      for (let cx = 0; cx < wx; cx++) {
        const bit = stampIndex(cx, cy, cz, wx, wz);
        if (((bits[bit >> 5]! >>> (bit & 31)) & 1) === 0) continue;
        const [x, y, z] = [min[0] + cx, min[1] + cy, min[2] + cz];
        const solid = land.solid(x, y, z);
        tones[x - low[0]! + sx * (z - low[2]! + sz * (y - low[1]!))] = kind === Kind.air ? (solid ? ghostOf.Tone.remove : 0) : solid ? 0 : ghostOf.Tone.add;
      }
    }
  }

  /** Copies the bricks a stroke's shapes reach into it, each the first time, before they go in. */
  function* keep(into: Stroke, shapes: readonly Shape[]) {
    for (const { min, size } of shapes) {
      for (let by = Math.floor(min[1] / SIDE); by * SIDE < min[1] + size[1]; by++) {
        for (let bz = Math.floor(min[2] / SIDE); bz * SIDE < min[2] + size[2]; bz++) {
          for (let bx = Math.floor(min[0] / SIDE); bx * SIDE < min[0] + size[0]; bx++) {
            const key = ((bx + 2 ** 16) * 2 ** 17 + bz + 2 ** 16) * 2 ** 8 + by;
            if (into.before.has(key)) continue;
            into.before.set(key, [bx, by, bz, blocks.brickAt(bx, by, bz)]);
            yield;
          }
        }
      }
    }
  }

  /** Puts back the bricks `kept` gives once the shapes asked for before have gone in. */
  function putBack(kept: () => Iterable<Kept>) {
    lastBasins = undefined;
    blocks.stamp(
      (function* () {
        blocks.restore(kept());
        return [];
      })(),
      land.restored,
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
   * and its lowest; one past `BASIN` columns is open and left out, as is one the maps hold no land
   * for.
   */
  function* basinsAt(x0: number, z0: number, level: number): Generator<void, Basin[]> {
    const key = `${x0},${z0},${level}`;
    if (lastBasins?.key === key) return lastBasins.basins;
    const keyOf = columnKey;
    const seen = new Set<number>();
    const basins: Basin[] = [];
    let popped = 0;
    for (const [sx, sz] of [[x0, z0], [x0 + 1, z0], [x0 - 1, z0], [x0, z0 + 1], [x0, z0 - 1]] as const) {
      const ground = topAt(sx, sz, level - 1);
      if (seen.has(keyOf(sx, sz)) || ground === undefined || ground >= level) continue;
      const columns = new Map([[keyOf(sx, sz), [sx, sz, ground] as const]]);
      seen.add(keyOf(sx, sz));
      const lowest: [number, number, number] = [sx, sz, ground];
      const queue: [number, number][] = [[sx, sz]];
      let open = false;
      while (queue.length && !open) {
        const [x, z] = queue.pop()!;
        for (const [nx, nz] of [[x + 1, z], [x - 1, z], [x, z + 1], [x, z - 1]] as const) {
          const key = keyOf(nx, nz);
          if (seen.has(key)) continue;
          const under = topAt(nx, nz, level - 1);
          if (under === undefined) open = true;
          if (under === undefined || under >= level) continue;
          seen.add(key);
          columns.set(key, [nx, nz, under]);
          queue.push([nx, nz]);
          if (under < lowest[2]) lowest.splice(0, 3, nx, nz, under);
          if (columns.size > BASIN) open = true;
        }
        if (++popped % 16 === 0) yield;
      }
      if (!open) basins.push({ columns, lowest });
    }
    lastBasins = { key, basins };
    return basins;
  }

  /**
   * Fills each closed basin beside the column before the face aimed at up to the aimed cell's top,
   * or drains it down to there where its water stands higher, from its lowest column and those
   * about it that the basin holds.
   */
  function fillTo({ target }: Tick) {
    const level = levelOf(target);
    const [ox, , oz] = openOf(target);
    const basins = finish(basinsAt(ox, oz, level));
    const keyOf = columnKey;
    if (basins.length === 0) {
      filled = 'spills over, aim lower';
      return;
    }
    let started = 0;
    for (const { columns, lowest } of basins) {
      const [x, z, ground] = lowest;
      // A new level takes over from the fills running in the basin
      for (let n = fills.length - 1; n >= 0; n--) if (fills[n]!.columns.has(keyOf(x, z))) end(n);
      let reach = 0.5;
      while (reach < 3 && [...disc(reach + 1)].every(([dx, dz]) => columns.has(keyOf(x + dx, z + dz)))) reach++;
      // One pour fills up to the level and one draws down to it, so the water sloshing past it either way comes back
      const streams = [FILL.rate, -FILL.rate].flatMap((rate) => land.stream(x + 0.5, z + 0.5, { seconds: FILL.seconds, reach, water: rate, y: ground + 0.5, top: level }) ?? []);
      if (streams.length) fills.push({ columns, level, streams, age: 0 });
      started += streams.length;
    }
    const size = basins.reduce((sum, { columns }) => sum + columns.size, 0);
    filled = started ? `${size} columns` : 'too many pours';
  }

  /** Ends the `n`th fill's pours and forgets it. */
  function end(n: number) {
    for (const stream of fills[n]!.streams) stream.stop();
    fills.splice(n, 1);
  }

  return {
    /**
     * Ends each fill whose basin stands at its level in every column the CPU knows the water of,
     * or that ran its time, looking twice a second while any runs.
     */
    settle(dt: number) {
      if (fills.length === 0) return;
      for (const fill of fills) fill.age += dt;
      if ((looked += dt) < FILL.every) return;
      looked = 0;
      for (let n = fills.length - 1; n >= 0; n--) {
        const { columns, level, age } = fills[n]!;
        let [known, off] = [0, 0];
        for (const [x, z, ground] of columns.values()) {
          const water = land.waterAt(x, z);
          if (water === undefined) continue;
          known++;
          off = Math.max(off, Math.abs(ground + water - level));
        }
        if (age >= FILL.seconds || (known > 0 && off < FILL.near)) end(n);
      }
    },

    /** How many faces the ghost shows. */
    get ghostFaces() {
      return ghost.count;
    },
    /** How many fills run. */
    get filling() {
      return fills.length;
    },
    /** Whether a ghost is being laid, or waits for the aim to rest. */
    get laying() {
      return laying !== undefined || waiting;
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

    /** Starts a stroke, of the brush's inverse with `inverse`: carving, lowering, roughening or draining. */
    press(inverse: boolean) {
      this.lift();
      held = { inverse, applied: 0 };
      due = 1 / TICKS;
      last = undefined;
      plane = undefined;
    },

    /** Ends the stroke, if one runs, and its pour. */
    lift() {
      held = undefined;
      if (plane) left = plane;
      plane = undefined;
      stroke = undefined;
      stream?.stop();
      stream = undefined;
    },

    /** Whether a stroke runs. */
    get stroking() {
      return held !== undefined;
    },

    /**
     * Aims along the view from the eye, and lays the ring over the land where it lands: the
     * brush's footprint on the ground and a mark on the face it looks at. A land stroke aims at
     * its plane instead, where the view crosses it, or where it last did.
     */
    show(eye: readonly number[], along: readonly number[], width: number, height: number) {
      if (plane) {
        if (!cross(plane, eye, along, REACH, target)) Object.assign(target, plane.target);
        Object.assign(plane.target, target);
        target.found = true;
      } else aimAlong(eye, along, REACH, land, target, 'last');
      // The ring outlines the brush's reach on the face aimed at, or marks the cell a fill takes its level from
      if (left && (!target.found || Math.hypot(target.x - left.target.x, target.y - left.target.y, target.z - left.target.z) > radius * 2 + 2)) left = undefined;
      if (target.found) {
        const [nx, ny, nz] = left?.normal ?? [target.nx, target.ny, target.nz];
        loop([target.x + 0.5 + nx * 0.5, target.y + 0.5 + ny * 0.5, target.z + 0.5 + nz * 0.5], NAMES[chosen] === 'fill' ? 0.4 : radius, nx || ny || nz ? [nx, ny, nz] : [0, 1, 0]);
      } else for (const point of points) point.w = 0;
      // The ghost goes as the brush changes or a stroke is held, and comes back once they rest,
      // laid in slices of a frame's share. As the aim moves, the ghost shown moves with it until the
      // next is laid there once the aim rests; a new size or strength keeps it while the next one
      // is laid, which starts at once.
      const { x, y, z, nx, ny, nz, found } = target;
      const kind = `${NAMES[chosen]}|${held?.inverse}|${adding}`;
      const spot = found ? `${x},${y},${z},${nx},${ny},${nz}` : '-';
      const wanted = `${kind}|${spot}|${radius}|${strength}`;
      const now = performance.now();
      if (wanted !== aimed) {
        const kept = !held && found && kind === aimedKind;
        const moved = spot !== aimedSpot;
        [aimed, aimedKind, aimedSpot] = [wanted, kind, spot];
        laying = undefined;
        ghosted = '';
        rested = kept && !moved ? -REST : now;
        if (!kept && ghost.count) {
          ghost.clear();
          ghost.send();
        }
      }
      waiting = !held && found && !laying && wanted !== ghosted;
      if (waiting && now - rested >= REST) {
        waiting = false;
        ghosted = wanted;
        laidAt = [x, y, z];
        laying = lay();
      }
      const began = performance.now();
      const budget = Math.min(8, Math.max(GHOSTING, (now - shownAt) * 0.1));
      shownAt = now;
      while (laying && performance.now() - began < budget) {
        if (!laying.next().done) continue;
        laying = undefined;
        sentAt = laidAt;
        ghost.send();
      }
      ghost.shift(x - sentAt[0]!, y - sentAt[1]!, z - sentAt[2]!);
      shown.size = d.vec4f(width, height, Math.max(3, width / 640), 0);
      shown.color = held?.inverse ? d.vec4f(1, 0.55, 0.35, 1) : d.vec4f(0.95, 0.97, 1, 1);
      ring.write(shown);
    },

    /**
     * The ticks a held stroke is due after `dt` seconds more, at the cell the view lands on, adding
     * `kind`: the ticks due folded into one, or for a land stroke that moved far, shared among a
     * few spaced along the way; and none while a land tick before is still going in, which folds
     * into the next as many as `FOLDED`. A land stroke's first tick fixes the plane it keeps to,
     * and a sphere's ticks sink into it as `sunk` says.
     */
    ticks(dt: number, kind: number): Tick[] {
      adding = kind;
      if (!held || !target.found) return [];
      const brush = NAMES[chosen]!;
      const shaping = brush !== 'water' && brush !== 'fill';
      due = Math.min(due + dt, Math.max(due, (shaping && busy > 0 ? FOLDED : CATCH_UP) / TICKS));
      if (shaping && busy > 0) return [];
      // A fill is one tick a press
      const times = brush !== 'fill' ? Math.floor(due * TICKS) : held.applied === 0 ? Math.min(1, Math.floor(due * TICKS)) : 0;
      if (times === 0) return [];
      due -= times / TICKS;
      held.applied += times;
      const { x, y, z, nx, ny, nz } = target;
      if (shaping && !plane) plane = { ...planeOf(target), target: { x, y, z, nx, ny, nz }, spots: new Map() };
      const from = last;
      last = { x, y, z, nx, ny, nz };
      const tickAt = (at: Target, share: number): Tick => ({ brush, target: at, radius, strength, inverse: held!.inverse, kind, ...(share !== 1 ? { times: share } : {}) });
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
      if (brush !== 'sphere') return spaced;
      const step = (strength * Math.max(RISE, radius)) / TICKS;
      return spaced.flatMap((tick) => sunk(plane!.spots, plane!, tick, step) ?? []);
    },

    /**
     * Applies a tick of the stroke that runs, or starts one: its shapes are made and go in after
     * the shapes before them, and the bricks they reach are copied first, for undo.
     */
    apply(tick: Tick) {
      if (tick.brush === 'water') return pourOn(tick);
      if (tick.brush === 'fill') return fillTo(tick);
      if (land.refused()) return;
      const brush = BRUSHES.find((each) => each.name === tick.brush);
      if (!brush) return;
      if (!stroke) {
        stroke = { land, columns: columnsOf(meet), before: new Map(), after: undefined, ticks: 0 };
        strokes.push(stroke);
      }
      const into = stroke;
      busy++;
      blocks.stamp(
        (function* () {
          const shapes = yield* brush.shapes(tick, into);
          into.ticks++;
          yield* keep(into, shapes);
          return shapes;
        })(),
        () => {
          busy--;
          lastBasins = undefined;
          land.changed();
        },
      );
    },

    /** Takes back the last stroke kept, if any, and says whether there was one. Water is not taken back. */
    undo() {
      this.lift();
      const undone = strokes.undo();
      if (!undone) return false;
      putBack(() => {
        undone.after = [...undone.before.values()].map(([bx, by, bz]) => [bx, by, bz, blocks.brickAt(bx, by, bz)] as const);
        return undone.before.values();
      });
      return true;
    },

    /** Whether a land stroke can be taken back, or done again. */
    get undoable() {
      return strokes.undoable;
    },
    get redoable() {
      return strokes.redoable;
    },

    /**
     * What the fill would do where the eye lands, as the ghost last found: the level and the
     * columns of the basins it would fill, none where the water would spill; or nothing in reach.
     */
    get aimed() {
      return { found: target.found, level: basinLevel, columns: basin };
    },

    /** Does the last stroke undone again, if any, and says whether there was one. */
    redo() {
      this.lift();
      const redone = strokes.redo();
      if (!redone) return false;
      putBack(() => redone.after!);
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
          ? `fill to ${wide(levelOf(target), 3)} · ${basin ? `${wide(basin, 5)} columns` : 'spills over  '}${filled ? ` · last ${filled}` : ''}`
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
  };
}
