import { bindings, cameras, type Frame as Recording, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { type Blocks, Mode, type Rewrite, type Shape, stampIndex, type Unadmitted } from './blocks.ts';
import * as basinOf from './basin.ts';
import { brickKey, CELLS, compose, type Delta, IDENTITY } from './bricks.ts';
import { BEDROCK, CEILING, Kind, STOREYS } from './cells.ts';
import type { Fluid } from './fluid.ts';
import * as ghostOf from './ghost.ts';
import { aimAlong, type Target } from './player.ts';
import * as padOf from './level.ts';
import { held as heldBy, LEAVE, RISE, sphere as sphereCell, WIDEST } from './rules.ts';
import * as shelfOf from './shelf.ts';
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
/** The size of `sizes` nearest `to`, the smaller of two as near: a brush's radius is always one of its sizes. */
const stopOf = (sizes: readonly number[], to: number) => sizes.reduce((best, each) => (Math.abs(each - to) < Math.abs(best - to) ? each : best));
const STRENGTHS = [0.1, 0.25, 0.5, 0.75, 1] as const;
const START = { radius: 6, strength: 1, width: 9, grade: 3 };
/** Points around the ring that marks the face aimed at. */
const POINTS = 48;
/** How far a ring lying on a surface stands off it, and how strongly a ring shows where the land hides it. */
const LIFT = 0.06;
const HIDDEN = 0.45;
/** The most ticks a fast stroke spaces along its path between two frames' aims, one each half radius: as many as a ghost shows. */
const SPACED = ghostOf.SEQUENCE;
/** How fast the water brush pours or drains each column under its ring at full strength, in cells a second. */
const FLOW = 8;
/** How long a water stroke's pour runs past its last tick, so a slow frame does not break it and a lost lift ends it. */
const LINGERS = 3 / TICKS;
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
  /** Whether it is the brush's inverse: carves or drains. */
  readonly inverse: boolean;
  /** The kind adding lays. */
  readonly kind: number;
  /** How many ticks this one does, folded together; one where missing. */
  readonly times?: number;
  /** The height Level levels to, the top of the cells it leaves. */
  readonly level?: number;
  /** Grade's ends, each a column and the height its step ends at: `x, top, z` of the start, then of the end. */
  readonly ends?: readonly [number, number, number, number, number, number];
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

/** The open cell before the face a tick aims at, which the brushes but carving work from. */
export const openOf = ({ x, y, z, nx, ny, nz }: Target) => [x + nx, y + ny, z + nz] as const;

/** Runs a brush's work to its end at once. */
export function finish<T>(work: Generator<void, T>) {
  for (;;) {
    const step = work.next();
    if (step.done) return step.value;
  }
}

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

/** A stroke's edit: the land its ticks' shapes are made from. */
export interface Edit {
  readonly land: Land;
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

/** The columns of a pad `width` wide about a column, by `x,z`. */
function footprintOf(cx: number, cz: number, width: number) {
  const half = (width - 1) >> 1;
  const keys: string[] = [];
  for (let z = cz - half; z <= cz + half; z++) for (let x = cx - half; x <= cx + half; x++) keys.push(`${x},${z}`);
  return keys;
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
export function planeOf({ x, y, z, nx, ny, nz }: Target): Plane {
  const axis = nx ? 0 : nz ? 2 : 1;
  const normal: [number, number, number] = [0, 0, 0];
  normal[axis] = nx || nz || (ny < 0 ? -1 : 1);
  return { axis, at: [x, y, z][axis]!, normal };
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
 * brush and a reach, and the cells `player` stands in, which stay open.
 */
export function planOf(ticks: readonly Tick[], player: Box): ghostOf.Plan {
  if (ticks.length === 0 || ticks.length > ghostOf.SEQUENCE) throw new Error(`a plan holds 1 to ${ghostOf.SEQUENCE} ticks, not ${ticks.length}`);
  const { brush, radius, inverse, kind } = ticks[0]!;
  const reach = Math.ceil(radius);
  const steps = Array.from({ length: ghostOf.SEQUENCE }, (_, n) => {
    const { target } = ticks[Math.min(n, ticks.length - 1)]!;
    const [x, y, z] = brush === 'sphere' && inverse ? [target.x, target.y, target.z] : openOf(target);
    return { centre: d.vec3i(x, y, z), columns: d.vec3i(x - reach, z - reach, 2 * reach + 1) };
  });
  return {
    tool: ghostOf.Tool[brush as keyof typeof ghostOf.Tool] ?? ghostOf.Tool.none,
    inverse: inverse ? 1 : 0,
    kind,
    reach2: Math.floor(radius * radius),
    reach,
    low: d.vec3i(player[0], player[1], player[2]),
    high: d.vec3i(player[3], player[4], player[5]),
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

/** What Level reads of the land: the volume's cells and floors, the water over them and the bricks' revisions. */
export const padReadsOf = ({ blocks, waterAt, player }: Land): padOf.Reads => ({
  holds: blocks.holds,
  within: (y) => y >= blocks.corner[1] && y < blocks.corner[1] + STOREYS,
  knows: blocks.knows,
  groundNear: blocks.groundNear,
  get: blocks.get,
  grown: blocks.grown,
  waterAt: (x, z) => waterAt(x, z),
  player,
  changedAt: blocks.bricks.changedAt,
});

/** Levels a pad about the column aimed at to its tick's level, as `level.ts` plans it from the land as it is when the stamp goes in. */
const pad: Brush = {
  name: 'level',
  *shapes({ target, radius, level }, { land }) {
    if (level === undefined) return [];
    const reads = padReadsOf(land);
    const plan = padOf.planOf(reads, target.x, target.z, target.y, radius, level);
    yield;
    return shapesOf(plan, reads);
  },
};

/** Grades a strip between its tick's ends, as `level.ts` plans it from the land as it is when the stamp goes in. */
const grade: Brush = {
  name: 'grade',
  *shapes({ radius, ends }, { land }) {
    if (!ends) return [];
    const reads = padReadsOf(land);
    const plan = padOf.gradeOf(reads, [ends[0], ends[1], ends[2]], [ends[3], ends[4], ends[5]], radius);
    yield;
    return shapesOf(plan, reads);
  },
};

/** The shapes that lay a plan, none where it is blocked or waits for the volume. */
function shapesOf(plan: padOf.Plan, reads: padOf.Reads) {
  if (plan.blocked || plan.waiting) return [];
  const marks = marker([plan.x0, plan.low, plan.z0], [plan.width, plan.high - plan.low, plan.depth]);
  padOf.eachCell(plan, reads, marks.mark);
  return marks.shapes(Mode.all);
}

/** The brushes that shape the land. */
export const BRUSHES: readonly Brush[] = [sphere, pad, grade];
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
/** The scene's depth, the sea's surface in it, which the ring is drawn over and tested against. */
export const behind = bindings.layout({ depth: { texture: d.textureDepth2d() } });
const Seen = d.struct({ color: d.vec4f });

/** What the brushes read of the land on the CPU: tops and kinds. */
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
  return { topAt, kindOf };
}

/** The plane a land stroke keeps to once its first tick aims, with the cell on it the view last crossed. */
type Course = Plane & { readonly target: Target };

/**
 * A held press, of the brush's inverse or not: the ticks applied and due, the land ticks queued to
 * go in, where the last tick aimed, from which a fast stroke spaces its next ones, and its plane with
 * how deep a sphere bit each spot; or Level's, painting pads at its height, with the columns its
 * pads levelled by `x,z`.
 */
type Held = { readonly is: 'held'; readonly inverse: boolean; applied: number; due: number; queued: number; last?: Target; plane?: Course & { readonly spots: Map<string, number> }; readonly levelled?: Set<string> };

/**
 * The press: idle; held; or settling, lifted or put back with land ticks still queued, which go in
 * before it is idle. The ghost reads the land and the stroke's columns only while no land tick is
 * queued, so it never sees half a tick.
 */
type Stroke = { readonly is: 'idle' } | Held | { readonly is: 'settling'; queued: number };

/** The ticks a held stroke lays next, and the stroke as they leave it: its due and applied ticks, its last aim, its plane and the spots they sink. */
interface Sequence {
  readonly ticks: readonly Tick[];
  readonly due: number;
  readonly applied: number;
  readonly last: Target | undefined;
  readonly plane: Held['plane'];
  readonly spots: ReadonlyMap<string, number>;
}

type FillAt = Omit<basinOf.Aim, 'ticket'>;
type FillRequest = { readonly aim: basinOf.Aim; readonly revision: string; readonly fills: number };
type FillAnswer = ReturnType<typeof basinOf.answerOf>;
type Fill = basinOf.Running & { readonly streams: Stream[] };
type Preview = { readonly at: 'none' } | { readonly at: 'live'; readonly plan: ghostOf.Plan };

function fillResult(state: number) {
  if (state & basinOf.State.open) return 'spills over, aim lower';
  if (state & basinOf.State.beyond) return 'beyond loaded land';
  if (state & basinOf.State.waiting) return 'water backing pending';
  if (state & basinOf.State.cold) return 'outside active water';
  return 'no basin beside aim';
}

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
  const basin = ghost.basin;
  const basinGround = land.ground.basin;
  let field = '';
  let basinFacesDirty = false;
  let nextTicket = 0;
  let request: FillRequest | undefined;
  let answer: FillAnswer | undefined;
  let pending: FillAt | undefined;
  let fillVersion = 0;
  let aimedHere = false;
  let sampling = 0;
  let sampleWanted = false;
  let sampleVersion = 0;
  /** The kind adding lays, as the last frame's ticks were asked for. */
  let adding: number = Kind.stone;
  const shown = { points, size: d.vec4f(), color: d.vec4f() };
  /** Whether the ring shows: brush mode is on and the aim gives it a place. */
  let ringed = false;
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
  /** The edit the ticks applied since the last lift go into, what undo keeps of it, and its number from 1. */
  let edit: Edit | undefined;
  let keeping: Kept | undefined;
  let edits = 0;
  /** The sequence the frame's ghost was made from, by what it was made from, which `ticks` lays when they agree. */
  let made: { readonly held: Held; readonly key: string; readonly sequence: Sequence } | undefined;
  /** The pour a water stroke moves with its ticks. */
  let stream: Stream | undefined;
  /** What the last fill did, for the readout. */
  let filled = '';
  const fills = new Map<number, Fill>();
  let looked = 0;
  const { topAt, kindOf } = readsOf(land);
  /**
   * Level's height, the top of the cells it levels to, once sampled while it is in hand; Grade's
   * ends as they are set; the plan either shows, what it was made for and how it was last shown;
   * and the tick a click on a ready grade asks for, which `ticks` hands on.
   */
  let pinned: number | undefined;
  const ends: { a?: padOf.End; b?: padOf.End } = {};
  let firing: Tick | undefined;
  let padPlan: padOf.Plan | undefined;
  let padKey = '';
  let padMade = 0;
  let padShown = '';
  const padReads = padReadsOf(land);
  const shelf = shelfOf.create(root);

  /** Where Level stands: nothing aimed at, aiming before a height is sampled, waiting for land work to go in, blocked and why, or ready to apply. */
  function padState(): { readonly is: 'none' | 'aiming' | 'pending' | 'blocked' | 'ready'; readonly reason?: string } {
    if (!target.found) return { is: 'none' };
    if (target.ny < 0) return { is: 'blocked', reason: 'Aim at ground' };
    if (pinned === undefined) return { is: 'aiming' };
    if ((stroke.is !== 'idle' && stroke.queued > 0) || !padPlan || padPlan.waiting) return { is: 'pending' };
    return padPlan.blocked ? { is: 'blocked', reason: padPlan.blocked } : { is: 'ready' };
  }

  /**
   * Where Grade stands: nothing aimed at; aiming for its start, or for its end with the strip to
   * the aim shown, blocked and why; waiting for land work to go in, blocked and why, or ready to
   * apply, both ends set.
   */
  function gradeState(): { readonly is: 'none' | 'start' | 'end' | 'pending' | 'blocked' | 'ready'; readonly reason?: string } {
    if (!ends.b) {
      if (!target.found) return { is: 'none' };
      if (target.ny < 0) return { is: 'blocked', reason: 'Aim at ground' };
      return ends.a ? { is: 'end', reason: padPlan?.blocked } : { is: 'start' };
    }
    if ((stroke.is !== 'idle' && stroke.queued > 0) || firing || !padPlan || padPlan.waiting) return { is: 'pending' };
    return padPlan.blocked ? { is: 'blocked', reason: padPlan.blocked } : { is: 'ready' };
  }

  /** The end of a grade the aim would set: its column and the top of the cell aimed at. */
  const endAt = (): padOf.End => [target.x, target.y + 1, target.z];

  /**
   * Makes Level's or Grade's plan again where what it is made from changed, the land under it too,
   * and shows it as its state says: Level's pad at the aim; Grade's footprint at the aim before its
   * start, then its strip from the start to the aim or the end set.
   */
  function padUpdate() {
    const brush = NAMES[chosen];
    const fixed = brush === 'grade' && ends.b !== undefined;
    if (!on || (brush !== 'level' && brush !== 'grade') || !(fixed || (target.found && target.ny >= 0))) {
      padPlan = undefined;
      padKey = '';
    } else {
      const to = ends.b ?? endAt();
      const aimed = fixed ? [] : [target.x, target.z, target.y];
      const key = [brush, ...aimed, radius, pinned, ...(ends.a ?? []), ...to, blocks.adopted, ...padReads.player()].join();
      if (key !== padKey || !padPlan || padOf.staleOf(padPlan, padReads)) {
        if (brush === 'level' || !ends.a) padPlan = padOf.planOf(padReads, target.x, target.z, target.y, radius, brush === 'level' ? pinned : undefined);
        else padPlan = padOf.gradeOf(padReads, ends.a, to, radius);
        padKey = key;
        padMade++;
      }
    }
    const state = brush === 'grade' ? gradeState().is : padState().is;
    const look = state === 'ready' ? 1 : state === 'aiming' || state === 'start' || state === 'end' ? 0.8 : 0.45;
    const shown = padPlan ? `${padMade}/${look}` : '';
    if (shown === padShown) return;
    padShown = shown;
    shelf.show(padPlan, look);
  }

  /**
   * Where the ring lies, always flat, and how wide: Sphere's round the ball's middle; the water's on
   * the water's surface over the column it pours on, or on its top where dry; the fill's at the
   * level it fills to. Level and Grade show their pads instead.
   */
  function ringOf(): readonly [x: number, y: number, z: number, reach: number] | undefined {
    const brush = NAMES[chosen]!;
    if (!target.found || brush === 'level' || brush === 'grade') return undefined;
    const { x, y, z } = target;
    const [ox, oy, oz] = openOf(target);
    if (brush === 'sphere') {
      const carving = stroke.is === 'held' ? stroke.inverse : inverseOf(brush, false);
      return carving ? [x + 0.5, y + 0.5, z + 0.5, radius] : [ox + 0.5, oy + 0.5, oz + 0.5, radius];
    }
    if (brush === 'water') return [ox + 0.5, (topAt(ox, oz, oy) ?? oy) + (land.waterAt(ox, oz) ?? 0) + LIFT, oz + 0.5, radius];
    return [ox + 0.5, levelOf(target) + LIFT, oz + 0.5, 0.75];
  }

  /** Lays the ring's points flat about a centre, or hides it. */
  function loop(at: ReturnType<typeof ringOf>) {
    for (let n = 0; n < POINTS; n++) {
      const turn = (n / POINTS) * Math.PI * 2;
      const point = points[n]!;
      if (!at) {
        point.w = 0;
        continue;
      }
      const [x, y, z, reach] = at;
      point.x = x + Math.cos(turn) * reach;
      point.y = y;
      point.z = z + Math.sin(turn) * reach;
      point.w = 1;
    }
  }

  function fillAt(aim: Target): FillAt {
    const [x, , z] = openOf(aim);
    return { x, z, level: levelOf(aim) };
  }

  function matches(at: FillAt, revision: string) {
    return request?.revision === revision && request.fills === fillVersion && request.aim.x === at.x && request.aim.z === at.z && request.aim.level === at.level;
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
    const { x, y, z, nx, ny, nz } = target;
    if (brush === 'level') {
      // A pad once the one before went in and the plan is ready, where the footprint reaches columns the stroke has not levelled
      if (!held.levelled || padState().is !== 'ready' || !footprintOf(x, z, radius).some((key) => !held.levelled!.has(key))) return none;
      const last = { x, y, z, nx, ny, nz };
      return { ...none, ticks: [{ brush, target: last, radius, strength: 1, inverse: false, kind, level: pinned }], applied: held.applied + 1, last };
    }
    // A fill is one tick a press
    let times = brush !== 'fill' ? Math.floor(due * TICKS) : held.applied === 0 ? Math.min(1, Math.floor(due * TICKS)) : 0;
    if (times === 0 && next && (brush !== 'fill' || held.applied === 0)) times = 1;
    if (times === 0) return none;
    due -= times / TICKS;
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
    if (brush === 'fill' || brush === 'level' || brush === 'grade') return NOTHING;
    const { x, y, z, nx, ny, nz } = target;
    if (!held) return { at: 'live', plan: planOf([{ brush, target: { x, y, z, nx, ny, nz }, radius, strength, inverse: inverseOf(brush, false), kind: adding }], land.player()) };
    const { ticks } = sequenceFor(held, dt);
    const shown = ticks.length > 0 ? ticks : sequenceOf(held, dt, adding, true).ticks;
    if (shown.length === 0) return NOTHING;
    return { at: 'live', plan: planOf(shown, land.player()) };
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
    if (stroke.is === 'idle') stroke = { is: 'settling', queued: 0 };
    stroke.queued++;
    const settled = () => {
      ended?.();
      if (stroke.is === 'idle') return;
      stroke.queued--;
      if (stroke.is === 'settling' && stroke.queued === 0) stroke = { is: 'idle' };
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

  function end(slot: number) {
    const fill = fills.get(slot);
    if (!fill) return;
    for (const stream of fill.streams) stream.stop();
    fills.delete(slot);
    fillVersion++;
  }

  function pour(found: FillAnswer, level: number, corner: readonly [number, number]) {
    for (const slot of fills.keys()) if (found.components.some(({ replaces }) => (replaces & (1 << slot)) !== 0)) end(slot);
    const retained: number[] = [];
    for (const { x, z, ground, reach } of found.components) {
      let slot = 0;
      while (slot < basinOf.SLOTS && fills.has(slot)) slot++;
      const streams = slot < basinOf.SLOTS ? [FILL.rate, -FILL.rate].flatMap((water) =>
        land.stream(x + 0.5, z + 0.5, { seconds: FILL.seconds, reach, water, y: ground + 0.5, top: level }) ?? [],
      ) : [];
      retained.push(streams.length ? slot : basinOf.SLOTS);
      if (streams.length) {
        fills.set(slot, { slot, corner, level, streams });
        fillVersion++;
      }
    }
    filled = retained.some((slot) => slot < basinOf.SLOTS) ? `${found.count} columns` : 'too many pours';
    return retained;
  }

  return {
    settle(dt: number) {
      sync();
      const packet = basin?.read();
      if (packet) {
        if (packet[0] === request?.aim.ticket) answer = basinOf.answerOf(packet);
        const sample = basinOf.settledOf(packet);
        if (sampling !== 0 && sample.ticket === sampling) {
          sampling = 0;
          if (sampleVersion === fillVersion) for (const [slot, fill] of fills) {
            if (sample.max[slot]! < FILL.near && !fill.streams.some((stream) => stream.state.kind === 'blocked')) end(slot);
          }
        }
      }
      for (const [slot, fill] of fills) if (fill.streams.every((stream) => stream.state.kind === 'ended')) end(slot);
      if (fills.size === 0) {
        looked = 0;
        sampleWanted = false;
      }
      else if ((looked += dt) >= FILL.every && sampling === 0) sampleWanted = true;
    },
    initFill: () => basin?.initAsync(),
    get needsFillFrame() { return pending !== undefined || fills.size > 0; },
    get ghostFaces() { return aimedHere ? 2 * (answer?.count ?? 0) : 0; },
    get ghostShows() { return preview.at === 'live' || aimedHere; },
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
      preview = on ? previewOf(frame.dt) : NOTHING;
      aimedHere = !!basin && on && target.found && NAMES[chosen] === 'fill' && stroke.is !== 'held';
      ghost.showBasin(aimedHere);
      let retained: number[] | undefined;
      if (basin && basinGround && (aimedHere || pending || sampleWanted || sampling !== 0)) {
        const revision = basinGround.revision();
        if (pending && matches(pending, revision) && answer?.ticket === request?.aim.ticket && answer) {
          if (answer.state === basinOf.State.closed) retained = pour(answer, pending.level, basinGround.origin());
          else filled = fillResult(answer.state);
          pending = undefined;
        }
        const wanted = pending ?? (aimedHere ? fillAt(target) : undefined);
        let aim: basinOf.Aim | undefined;
        let cold = false;
        const repaint = aimedHere && basinFacesDirty;
        if (wanted && (!matches(wanted, revision) || repaint)) {
          const layout = `${revision}/${wanted.level}`;
          cold = layout !== field;
          field = layout;
          aim = { ...wanted, ticket: ++nextTicket };
          request = { aim, revision, fills: fillVersion };
          answer = undefined;
          basinFacesDirty = false;
        }
        let sample = 0;
        if (sampleWanted && sampling === 0 && fills.size > 0) {
          sample = sampling = ++nextTicket;
          sampleVersion = fillVersion;
          looked = 0;
          sampleWanted = false;
        }
        if (aim || retained || sample) basin.record(frame, aim, cold, [...fills.values()], retained, sample, repaint);
        else basin.capture(frame);
      }
      if (preview.at !== 'live') {
        ghost.plan(undefined);
        return;
      }
      ghost.plan(preview.plan);
      ghost.record(frame);
      basinFacesDirty = true;
    },

    /** How many faces the ghost last drew, and the faces, read back: for tests and timing. */
    ghostDrawn: () => ghost.drawn(),
    ghostRead: () => ghost.read(),
    /** The land the brushes read and change. */
    land,
    /** How many fills run. */
    get filling() {
      return fills.size;
    },
    /** Whether the fill's answer where it aims is still being searched for. */
    get laying() {
      return (aimedHere || pending !== undefined) && answer === undefined;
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
      padUpdate();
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
      const was = chosen;
      chosen = Math.max(0, NAMES.indexOf(name));
      [radius, strength] = kept[chosen] ?? (NAMES[chosen] === 'level' ? [START.width, 1] : NAMES[chosen] === 'grade' ? [START.grade, 1] : [START.radius, START.strength]);
      radius = stopOf(this.sizes, radius);
      if (chosen !== was) {
        pinned = undefined;
        ends.a = ends.b = undefined;
      }
      padUpdate();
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
      if (which === 'strength' && !this.strong) return;
      const values: readonly number[] = which === 'strength' ? STRENGTHS : this.sizes;
      const value = which === 'radius' ? radius : strength;
      const at = step > 0 ? values.findIndex((each) => each > value + 1e-6) : values.findLastIndex((each) => each < value - 1e-6);
      if (at < 0 && !round) return;
      const to = at < 0 ? values.at(step > 0 ? 0 : -1)! : values[Math.min(values.length - 1, Math.max(0, at + step - Math.sign(step)))]!;
      if (which === 'radius') radius = to;
      else strength = to;
    },

    /** Sets the radius, in cells, to the chosen brush's size nearest it. */
    setRadius(to: number) {
      radius = stopOf(this.sizes, to);
    },

    /** The sizes the chosen brush steps between: Level's widths, the others' radii. */
    get sizes(): readonly number[] {
      return NAMES[chosen] === 'level' || NAMES[chosen] === 'grade' ? padOf.WIDTHS : SIZES;
    },
    /** Whether the chosen brush has a strength: Level and fill do not. */
    get strong() {
      return NAMES[chosen] !== 'level' && NAMES[chosen] !== 'grade' && NAMES[chosen] !== 'fill';
    },

    /**
     * Level as the HUD tells it: its state and why it is blocked, the height sampled, the cells it
     * cuts and fills, and whether the level lies under the water over the column aimed at.
     */
    get pad() {
      const state = padState();
      const plan = padPlan;
      const centre = plan ? ((plan.width - 1) >> 1) * (plan.width + 1) : 0;
      const lake = !!plan && pinned !== undefined && plan.waters[centre]! > plan.tops[centre]! && pinned < plan.waters[centre]!;
      return { ...state, level: pinned, cut: plan?.cut ?? 0, fill: plan?.fill ?? 0, lake };
    },

    /** Where Grade stands, as Level's `pad` says for it, with its ends, the strip's rise over its run and the risers it leaves taller than a jump. */
    get grade() {
      const state = gradeState();
      const plan = state.is === 'start' ? undefined : padPlan;
      const [a, b] = [ends.a, ends.b ?? (target.found ? endAt() : undefined)];
      const [rise, run] = a && b ? [b[1] - a[1], Math.round(Math.hypot(b[0] - a[0], b[2] - a[2]))] : [0, 0];
      return { ...state, start: ends.a, end: ends.b, rise, run, cut: plan?.cut ?? 0, fill: plan?.fill ?? 0, steep: plan?.steep ?? 0 };
    },

    /**
     * Starts a stroke, of the brush's inverse with `inverse`: carving or draining; after
     * the land ticks still queued. Level's first click samples the height aimed at, and `inverse`
     * samples again; once sampled, a press paints pads at that height while held, the first where
     * it aims. Grade's clicks set its start, its end, then grade, and `inverse` steps back. Returns
     * why a press does nothing yet, for the HUD to tell.
     */
    press(inverse: boolean): string | undefined {
      this.lift();
      if (NAMES[chosen] === 'level') {
        const state = padState();
        if (state.is === 'none') return 'No land in reach';
        if (target.ny < 0) return 'Aim at ground';
        if (inverse || pinned === undefined) {
          pinned = target.y + 1;
          padUpdate();
          return undefined;
        }
        stroke = { is: 'held', inverse: false, applied: 0, due: 0, queued: stroke.is === 'idle' ? 0 : stroke.queued, levelled: new Set() };
        return state.is === 'blocked' ? state.reason : undefined;
      }
      if (NAMES[chosen] === 'grade') {
        // Second steps back, from the end set to the start, from the start to nothing
        if (inverse) {
          if (ends.b) ends.b = undefined;
          else ends.a = undefined;
          padUpdate();
          return undefined;
        }
        const state = gradeState();
        if (state.is === 'none') return 'No land in reach';
        if (state.is === 'start' || state.is === 'end') {
          if (target.ny < 0) return 'Aim at ground';
          if (state.is === 'end' && state.reason) return state.reason;
          if (state.is === 'start') ends.a = endAt();
          else ends.b = endAt();
          padUpdate();
          return undefined;
        }
        if (state.is !== 'ready') return state.reason ?? 'Wait for the land';
        const [a, b] = [ends.a!, ends.b!];
        firing = { brush: 'grade', target: { x: b[0], y: b[1] - 1, z: b[2], nx: 0, ny: 1, nz: 0 }, radius, strength: 1, inverse: false, kind: adding, ends: [...a, ...b] };
        ends.a = ends.b = undefined;
        return undefined;
      }
      stroke = { is: 'held', inverse, applied: 0, due: 1 / TICKS, queued: stroke.is === 'idle' ? 0 : stroke.queued };
      return undefined;
    },

    /** Ends the stroke, if one runs, its edit and its pour; it settles while its land ticks go in. */
    lift() {
      if (stroke.is === 'held') stroke = stroke.queued > 0 ? { is: 'settling', queued: stroke.queued } : { is: 'idle' };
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
     * Aims along the view from the eye, and lays the ring flat where it lands, as `ringOf` says. A
     * land stroke aims at its plane instead, where the view crosses it, or where it last did.
     */
    show(eye: readonly number[], along: readonly number[], width: number, height: number) {
      const plane = stroke.is === 'held' ? stroke.plane : undefined;
      if (plane) {
        if (!cross(plane, eye, along, REACH, target)) Object.assign(target, plane.target);
        Object.assign(plane.target, target);
        target.found = true;
      } else aimAlong(eye, along, REACH, land, target, 'last');
      const at = ringOf();
      ringed = at !== undefined;
      loop(at);
      padUpdate();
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
      if (firing) {
        const fired = { ...firing, kind };
        firing = undefined;
        return [fired];
      }
      if (stroke.is !== 'held' || !target.found) return [];
      const held = stroke;
      const { ticks, due, applied, last, plane, spots } = sequenceFor(held, dt);
      Object.assign(held, { due, applied, last, plane });
      for (const [key, depth] of spots) plane!.spots.set(key, depth);
      for (const { target: at } of held.levelled ? ticks : []) for (const key of footprintOf(at.x, at.z, radius)) held.levelled!.add(key);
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
      if (tick.brush === 'fill') {
        if (!basin) return false;
        pending = fillAt(tick.target);
        return true;
      }
      if (land.refused()) return false;
      const brush = BRUSHES.find((each) => each.name === tick.brush);
      if (!brush) return false;
      if (!edit || !keeping) {
        edit = { land };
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
              return yield* brush.shapes(tick, into);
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
      // A grade is a stroke of its own, which undo takes back whole
      if (tick.brush === 'grade') {
        edit = undefined;
        keeping = undefined;
      }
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
      const at = fillAt(target);
      const found = request?.aim.x === at.x && request.aim.z === at.z && request.aim.level === at.level ? answer : undefined;
      return { found: target.found, level: at.level, columns: found?.count ?? 0, status: found ? (found.count ? '' : fillResult(found.state)) : 'searching' };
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
          ? `fill to ${wide(levelOf(target), 3)} · ${this.aimed.columns ? `${wide(this.aimed.columns, 5)} columns` : this.aimed.status}${filled ? ` · last ${filled}` : ''}`
          : `${NAMES[chosen]!.padEnd(6)} r ${wide(radius.toFixed(1), 4)} s ${strength.toFixed(2)}`;
      if (!target.found) return `${brush} · no land in reach`;
      const ground = topAt(x, z, y);
      const water = land.waterAt(x, z);
      return `${brush} · column ${wide(x, 6)}, ${wide(z, 6)}: ground ${wide(ground ?? '?', 3)}, ${named(ground === undefined ? undefined : kindOf(x, ground - 1, z)).padEnd(6)}${water ? `, water ${wide(water.toFixed(1), 4)}` : ''}${blocks.holds(x, z) ? '' : ' (maps)'}`;
    },

    /**
     * The ring, which a pass over the finished picture draws while brush mode is on, reading the
     * scene's depth through `behind`: fainter where the land or the sea's surface hides it.
     */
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
        return Strip({ position: d.vec4f(end.xy + offset * end.w, end.z, end.w) * kept, across: side });
      },
      pixelOf: (strip) => {
        'use gpu';
        const edge = std.abs(strip.across);
        const core = 1 - std.smoothstep(0.3, 0.55, edge);
        // The scene's depth, drawn at its own size, under this pixel of the picture; nearer is greater
        const size = std.textureDimensions(behind.$.depth);
        const texel = std.min(d.vec2i(strip.position.xy * d.vec2f(size) / ring.$.size.xy), d.vec2i(size) - 1);
        const hidden = strip.position.z < std.textureLoad(behind.$.depth, texel, 0);
        const alpha = (1 - std.smoothstep(0.75, 1, edge)) * 0.92 * std.select(d.f32(1), d.f32(HIDDEN), hidden);
        return Seen({ color: d.vec4f(std.mix(d.vec3f(0.04), ring.$.color.xyz, core) * alpha, alpha) });
      },
      color: passes.shaded,
      translucent: true,
      draw: (pass) => {
        if (ringed) pass.draw(POINTS * 6);
      },
    }),
    /** The ghost of what the brush would do, which the pass over the finished picture draws. */
    ghost: ghost.drawing,
    /** Level's preview: under each column's water in the scene's pass, over it in the pass over the water. */
    shelf: { under: shelf.under, over: shelf.over },

    /** Frees the ghost's buffers. */
    destroy() {
      ghost.destroy();
      journal.close();
      blocks.bricks.keep(undefined);
    },
  };
}
