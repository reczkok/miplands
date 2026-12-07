import { bindings, cameras, type Frame as Recording, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { type Blocks, Mode, type Rewrite, type Shape, stampIndex, type Unadmitted } from '../world/blocks.ts';
import { brickKey, CELLS, compose, type Delta, IDENTITY } from '../world/bricks.ts';
import { BEDROCK, CEILING, Kind, STOREYS } from '../world/cells.ts';
import type { Fluid } from '../water/fluid.ts';
import * as fillOf from './fill-state.ts';
import * as ghostOf from './ghost.ts';
import { aimAlong, type Target } from '../sim/player.ts';
import * as padOf from './level.ts';
import * as handOf from './level-state.ts';
import { held as heldBy, LEAVE, RISE, sphere as sphereCell, WIDEST } from '../world/rules.ts';
import * as shelfOf from './shelf.ts';
import { BRUSH_NAMES, inverseOf } from './tools.ts';

const REACH = 320;
const TICKS = 20;
// Drop excess catch-up time on a slow frame. While a land edit waits,
// fold at most FOLDED ticks into the next stamp
const CATCH_UP = 4;
const FOLDED = TICKS;

const KEPT = 20;
const SIZES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, WIDEST] as const;
const stopOf = (sizes: readonly number[], to: number) =>
  sizes.reduce((best, each) => (Math.abs(each - to) < Math.abs(best - to) ? each : best));
const STRENGTHS = [0.1, 0.25, 0.5, 0.75, 1] as const;
const START = { radius: 6, strength: 1, width: 9, grade: 3 };

const POINTS = 48;
const LIFT = 0.06;
const HIDDEN = 0.45;
/** The ring's tint, warmer while a held stroke removes */
const RING = { adds: d.vec4f(0.95, 0.97, 1, 1), removes: d.vec4f(1, 0.55, 0.35, 1) };
const SPACED = ghostOf.SEQUENCE;

const FLOW = 8;
// Allow slow frames to renew a stream, but bound its lifetime if the release is lost
const LINGERS = 3 / TICKS;

// A resolved tick contains everything needed for replay
export interface Tick {
  readonly brush: string;
  readonly target: Target;
  readonly radius: number;
  readonly strength: number;
  readonly inverse: boolean;
  readonly kind: number;
  // A missing repeat count represents one tick
  readonly times?: number;
  readonly level?: number;
  // Start and end, each packed as (x, top, z)
  readonly ends?: readonly [number, number, number, number, number, number];
}

export interface Land {
  readonly blocks: Blocks;
  solid(x: number, y: number, z: number): boolean;
  kindAt(x: number, z: number): number | undefined;
  // Omit the floor to read water on the ground
  waterAt(x: number, z: number, floor?: number): number | undefined;
  // Player bounds are half-open
  player(): Box;
  refused(): boolean;
  told(answer: Unadmitted): void;
  restored(): void;
  stream: Fluid['stream'];
  readonly ground: ghostOf.Ground;
}

type Stream = NonNullable<ReturnType<Fluid['stream']>>;

export type Box = readonly [x0: number, y0: number, z0: number, x1: number, y1: number, z1: number];

export const openOf = ({ x, y, z, nx, ny, nz }: Target) => [x + nx, y + ny, z + nz] as const;

export function finish<T>(work: Generator<void, T>) {
  for (;;) {
    const step = work.next();
    if (step.done) return step.value;
  }
}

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
    each(visit: (item: T) => void) {
      for (const item of done) visit(item);
      for (const item of undone) visit(item);
    },
    get last() {
      return done.at(-1);
    },
    get lastUndone() {
      return undone.at(-1);
    },
    get undoable() {
      return done.length > 0;
    },
    get redoable() {
      return undone.length > 0;
    },
  };
}

export interface Edit {
  readonly land: Land;
}

// For each touched cell, keep its rule before the first write and after the last.
// Undo reapplies intervening and subsequent rules to the original. Redo reapplies
// only subsequent rules to the final write
interface Written {
  readonly at: readonly [bx: number, by: number, bz: number];
  readonly wrote: Uint32Array;
  readonly before: Uint16Array;
  readonly after: Uint16Array;
  between: Uint16Array | undefined;
  since: Uint16Array | undefined;
}

interface Kept {
  readonly stroke: number;
  readonly bricks: Map<number, Written>;
  queued: number;
}

const wrote = (written: Written, cell: number) => ((written.wrote[cell >> 5]! >>> (cell & 31)) & 1) === 1;

interface Brush {
  readonly name: string;
  shapes(tick: Tick, stroke: Edit): Generator<void, Shape[]>;
}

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

// Aim at the underside of a ceiling to fill up to that face
const levelOf = ({ y, ny }: Target) => (ny < 0 ? y : y + 1);

function footprintOf(cx: number, cz: number, width: number) {
  const half = (width - 1) >> 1;
  const keys: string[] = [];
  for (let z = cz - half; z <= cz + half; z++) for (let x = cx - half; x <= cx + half; x++) keys.push(`${x},${z}`);
  return keys;
}

interface Plane {
  readonly axis: number;
  readonly at: number;
  readonly normal: readonly [number, number, number];
}

export function planeOf({ x, y, z, nx, ny, nz }: Target): Plane {
  const axis = nx ? 0 : nz ? 2 : 1;
  const normal: [number, number, number] = [0, 0, 0];
  normal[axis] = nx || nz || (ny < 0 ? -1 : 1);
  return { axis, at: [x, y, z][axis]!, normal };
}

export function cross({ axis, at, normal }: Plane, eye: readonly number[], along: readonly number[], reach: number, out: Target) {
  const t = (at + (normal[axis]! > 0 ? 1 : 0) - eye[axis]!) / along[axis]!;
  if (!(t > 0 && t * Math.hypot(along[0]!, along[1]!, along[2]!) <= reach)) return false;
  const [x, y, z] = [0, 1, 2].map((n) => (n === axis ? at : Math.floor(eye[n]! + along[n]! * t)));
  Object.assign(out, { x, y, z, nx: normal[0], ny: normal[1], nz: normal[2] });
  return true;
}

type Spots = { get(key: string): number | undefined };

// Track penetration in quarter-radius squares on the original stroke plane.
// Repeated ticks at one spot deepen the cut or raise the addition up to the radius
export function sunk(
  spots: Spots & { set(key: string, depth: number): unknown },
  plane: Plane,
  tick: Tick,
  step: number,
): Tick | undefined {
  const key = spotOf(plane, tick);
  const was = spots.get(key);
  const depth = was === undefined ? 0 : Math.min(tick.radius, was + step * (tick.times ?? 1));
  spots.set(key, depth);
  if (was !== undefined && Math.floor(depth) === Math.floor(was)) return undefined;
  return sunkBy(plane, tick, depth);
}

function nextSunk(spots: Spots, plane: Plane, tick: Tick, step: number) {
  const was = spots.get(spotOf(plane, tick));
  if (was === undefined) return sunkBy(plane, tick, 0);
  const ticks = Math.max(1, Math.ceil((Math.floor(was) + 1 - was) / step));
  return sunkBy(plane, tick, Math.min(tick.radius, was + step * ticks));
}

const spotOf = ({ axis }: Plane, { target, radius }: Tick) => {
  const wide = Math.max(1, Math.round(radius / 4));
  return [target.x, target.y, target.z].map((value, n) => (n === axis ? '' : Math.floor(value / wide))).join();
};
const sunkBy = ({ normal }: Plane, tick: Tick, depth: number): Tick => {
  const off = Math.floor(depth) * (tick.inverse ? -1 : 1);
  const { target } = tick;
  return { ...tick, target: { ...target, x: target.x + normal[0] * off, y: target.y + normal[1] * off, z: target.z + normal[2] * off } };
};

export function planOf(ticks: readonly Tick[], player: Box): ghostOf.Plan {
  if (ticks.length === 0 || ticks.length > ghostOf.SEQUENCE)
    throw new Error(`a plan holds 1 to ${ghostOf.SEQUENCE} ticks, not ${ticks.length}`);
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

const sphere: Brush = {
  name: 'sphere',
  *shapes({ target, radius, inverse, kind }, { land }) {
    const [cx, cy, cz] = inverse ? [target.x, target.y, target.z] : openOf(target);
    const reach = Math.ceil(radius);
    const reach2 = Math.floor(radius * radius);
    const carve = inverse ? 1 : 0;
    const [x0, y0, z0, x1, y1, z1] = land.player();
    const marks = marker([cx - reach, cy - reach, cz - reach], [reach * 2 + 1, reach * 2 + 1, reach * 2 + 1]);
    // Limit the scan to row spans inside the sphere, between bedrock and ceiling
    for (let y = Math.max(cy - reach, BEDROCK); y <= Math.min(cy + reach, CEILING - 1); y++) {
      for (let z = cz - reach; z <= cz + reach; z++) {
        const across = (y - cy) ** 2 + (z - cz) ** 2;
        if (across > reach2) continue;
        const span = Math.floor(Math.sqrt(reach2 - across));
        const [free, kept] = [
          sphereCell(0, y - cy, z - cz, y, reach2, carve, kind, 0),
          sphereCell(0, y - cy, z - cz, y, reach2, carve, kind, 1),
        ];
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

function shapesOf(plan: padOf.Plan, reads: padOf.Reads) {
  if (plan.blocked || plan.waiting) return [];
  const marks = marker([plan.x0, plan.low, plan.z0], [plan.width, plan.high - plan.low, plan.depth]);
  padOf.eachCell(plan, reads, marks.mark);
  return marks.shapes(Mode.all);
}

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

export const BRUSHES: readonly Brush[] = [sphere, pad, grade];
const NAMES = BRUSH_NAMES;

const Ring = d.struct({
  points: d.arrayOf(d.vec4f, POINTS),
  size: d.vec4f,
  color: d.vec4f,
});
const Strip = d.struct({ position: d.vec4f, across: d.f32 });
export const behind = bindings.layout({ depth: { texture: d.textureDepth2d() } });
const Seen = d.struct({ color: d.vec4f });

function readsOf(land: Land) {
  const { blocks } = land;
  // Use the interval under the aim so a ring beneath a deck stays on the floor
  const topAt = (x: number, z: number, y: number) => (blocks.holds(x, z) ? blocks.groundNear(x, z, y) : blocks.top(x, z));
  const kindOf = (x: number, y: number, z: number) => (blocks.holds(x, z) ? blocks.get(x, y, z) : (land.kindAt(x, z) ?? Kind.soil));
  return { topAt, kindOf };
}

type Course = Plane & { readonly target: Target };

type Held = {
  readonly is: 'held';
  readonly inverse: boolean;
  applied: number;
  due: number;
  queued: number;
  last?: Target;
  plane?: Course & { readonly spots: Map<string, number> };
  readonly levelled?: Set<string>;
};

// A released stroke can still have queued edits. Hold its preview until all of them settle
type Stroke = { readonly is: 'idle' } | Held | { readonly is: 'settling'; queued: number };

interface Sequence {
  readonly ticks: readonly Tick[];
  readonly due: number;
  readonly applied: number;
  readonly last: Target | undefined;
  readonly plane: Held['plane'];
  readonly spots: ReadonlyMap<string, number>;
}

type Preview = { readonly at: 'none' } | { readonly at: 'live'; readonly plan: ghostOf.Plan };

const fillAt = (aim: Target): fillOf.FillAt => {
  const [x, , z] = openOf(aim);
  return { x, z, level: levelOf(aim) };
};

const gradeTick = ({ a, b, width }: handOf.Fired, kind: number): Tick => ({
  brush: 'grade',
  target: { x: b[0], y: b[1] - 1, z: b[2], nx: 0, ny: 1, nz: 0 },
  radius: width,
  strength: 1,
  inverse: false,
  kind,
  ends: [...a, ...b],
});

const NOTHING: Preview = { at: 'none' };

interface BrushOptions {
  readonly previewRow?: { readonly ready: boolean; readonly now: { readonly state: string } };
  readonly fillRow?: { readonly ready: boolean; readonly now: { readonly state: string } };
  readonly tell?: (words: string) => void;
}

export function create(root: TgpuRoot, land: Land, { previewRow, fillRow, tell }: BrushOptions = {}) {
  const { blocks } = land;
  const ring = root.createUniform(Ring);
  const points = Array.from({ length: POINTS }, () => d.vec4f());
  const ghost = ghostOf.create(root, land.ground);

  let stroke: Stroke = { is: 'idle' };
  let preview: Preview = NOTHING;
  const fill = ghost.basin && land.ground.basin ? fillOf.create(ghost.basin, land.ground.basin, land.stream) : undefined;
  let adding: number = Kind.stone;
  const shown = { points, size: d.vec4f(), color: d.vec4f() };
  let ringed = false;
  const target: Target & { found: boolean } = { x: 0, y: 0, z: 0, nx: 0, ny: 0, nz: 0, found: false };

  const strokes = historyOf<Kept>(KEPT);
  const unsettled = new Set<Kept>();
  const journal = blocks.bricks.reader();
  // Track writes even when their value already matches. Undo can expose those later rules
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
  const kept: (readonly [radius: number, strength: number])[] = [];

  let edit: Edit | undefined;
  let keeping: Kept | undefined;
  let edits = 0;
  let made: { readonly held: Held; readonly key: string; readonly sequence: Sequence } | undefined;
  let stream: Stream | undefined;

  const { topAt, kindOf } = readsOf(land);
  const shelf = shelfOf.create(root);
  const pads = handOf.create(padReadsOf(land), shelf, () => blocks.adopted, {
    get on() {
      return on;
    },
    get brush() {
      return NAMES[chosen]!;
    },
    target,
    get radius() {
      return radius;
    },
    get busy() {
      return stroke.is !== 'idle' && stroke.queued > 0;
    },
  });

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

  const sinking = () => (strength * Math.max(RISE, radius)) / TICKS;

  // Plan without changing the held stroke. The ghost can request the next tick even
  // when none is due. Only ticks() commits the resulting time and penetration
  function sequenceOf(held: Held, dt: number, kind: number, next = false): Sequence {
    const brush = NAMES[chosen]!;
    const shaping = brush !== 'water' && brush !== 'fill';
    const waits = shaping && held.queued > 0;
    let due = Math.min(held.due + dt, Math.max(held.due, (waits ? FOLDED : CATCH_UP) / TICKS));
    const none: Sequence = { ticks: [], due, applied: held.applied, last: held.last, plane: held.plane, spots: new Map() };
    if (waits) return none;
    const { x, y, z, nx, ny, nz } = target;
    if (brush === 'level') {
      if (!held.levelled || pads.levelStanding().is !== 'ready' || !footprintOf(x, z, radius).some((key) => !held.levelled!.has(key)))
        return none;
      const last = { x, y, z, nx, ny, nz };
      return {
        ...none,
        ticks: [{ brush, target: last, radius, strength: 1, inverse: false, kind, level: pads.level }],
        applied: held.applied + 1,
        last,
      };
    }
    let times = brush !== 'fill' ? Math.floor(due * TICKS) : held.applied === 0 ? Math.min(1, Math.floor(due * TICKS)) : 0;
    if (times === 0 && next && (brush !== 'fill' || held.applied === 0)) times = 1;
    if (times === 0) return none;
    due -= times / TICKS;

    const plane =
      held.plane ?? (shaping ? { ...planeOf(target), target: { x, y, z, nx, ny, nz }, spots: new Map<string, number>() } : undefined);
    const from = held.last;
    const last = { x, y, z, nx, ny, nz };
    const tickAt = (at: Target, share: number): Tick => ({
      brush,
      target: at,
      radius,
      strength,
      inverse: held.inverse,
      kind,
      ...(share !== 1 ? { times: share } : {}),
    });
    // Distribute ticks along the same face to avoid gaps during fast drags
    const along =
      from && shaping && from.nx === nx && from.ny === ny && from.nz === nz ? Math.hypot(x - from.x, y - from.y, z - from.z) : 0;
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

    // Keep speculative depths separate until the planned ticks are applied
    const spots = new Map<string, number>();
    const depths = {
      get: (key: string) => (spots.has(key) ? spots.get(key) : plane!.spots.get(key)),
      set: (key: string, depth: number) => spots.set(key, depth),
    };
    const ticks = spaced.flatMap((tick) => sunk(depths, plane!, tick, sinking()) ?? []);
    if (next && ticks.length === 0) ticks.push(nextSunk(depths, plane!, spaced.at(-1)!, sinking()));
    return { ...made, ticks, spots };
  }

  function sequenceFor(held: Held, dt: number) {
    const key = [
      dt,
      held.due,
      held.applied,
      held.queued,
      chosen,
      radius,
      strength,
      target.x,
      target.y,
      target.z,
      target.nx,
      target.ny,
      target.nz,
    ].join();
    if (made?.held !== held || made.key !== key) made = { held, key, sequence: sequenceOf(held, dt, adding) };
    return made.sequence;
  }

  function previewOf(dt: number): Preview {
    if (!target.found) return NOTHING;
    const brush = NAMES[chosen]!;
    const held = stroke.is === 'held' ? stroke : undefined;
    if (brush === 'fill' || brush === 'level' || brush === 'grade') return NOTHING;
    const { x, y, z, nx, ny, nz } = target;
    if (!held)
      return {
        at: 'live',
        plan: planOf(
          [{ brush, target: { x, y, z, nx, ny, nz }, radius, strength, inverse: inverseOf(brush, false), kind: adding }],
          land.player(),
        ),
      };
    const { ticks } = sequenceFor(held, dt);
    const shown = ticks.length > 0 ? ticks : sequenceOf(held, dt, adding, true).ticks;
    if (shown.length === 0) return NOTHING;
    return { at: 'live', plan: planOf(shown, land.player()) };
  }

  function keptOf(number: number) {
    let found: Kept | undefined;
    for (const kept of unsettled) if (kept.stroke === number) found = kept;
    strokes.each((kept) => {
      if (kept.stroke === number) found = kept;
    });
    return found;
  }

  function write(kept: Kept, delta: Delta) {
    const key = brickKey(delta.bx, delta.by, delta.bz);
    let written = kept.bricks.get(key);
    if (!written) {
      written = {
        at: [delta.bx, delta.by, delta.bz],
        wrote: new Uint32Array(CELLS / 32),
        before: new Uint16Array(CELLS),
        after: new Uint16Array(CELLS),
        between: undefined,
        since: undefined,
      };
      kept.bricks.set(key, written);
    }
    const { since } = written;
    for (let n = 0; n < delta.cells.length; n++) {
      const cell = delta.cells[n]!;
      if (!wrote(written, cell)) {
        written.wrote[cell >> 5]! |= 1 << (cell & 31);
        written.before[cell] = delta.before[n]!;
      } else if (since && since[cell] !== IDENTITY) {
        // A new stroke write turns subsequent rules into intervening rules
        written.between ??= new Uint16Array(CELLS).fill(IDENTITY);
        written.between[cell] = compose(written.between[cell]!, since[cell]!);
        since[cell] = IDENTITY;
      }
      written.after[cell] = delta.after[n]!;
    }
  }

  function layOver(kept: Kept, delta: Delta, op: number) {
    const written = kept.bricks.get(brickKey(delta.bx, delta.by, delta.bz));
    if (!written) return;
    for (const cell of delta.cells) {
      if (!wrote(written, cell)) continue;
      written.since ??= new Uint16Array(CELLS).fill(IDENTITY);
      written.since[cell] = compose(written.since[cell]!, op);
    }
  }

  // Other brush strokes have their own history entries and will be undone newest first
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

  function rewritesOf(kept: Kept, redo: boolean): Rewrite[] {
    const rewrites: Rewrite[] = [];
    for (const written of kept.bricks.values()) {
      const cells: number[] = [];
      const rules: number[] = [];
      for (let cell = 0; cell < CELLS; cell++) {
        if (!wrote(written, cell)) continue;
        const since = written.since?.[cell] ?? IDENTITY;
        cells.push(cell);
        rules.push(
          redo ? compose(written.after[cell]!, since) : compose(written.before[cell]!, compose(written.between?.[cell] ?? IDENTITY, since)),
        );
      }
      rewrites.push([...written.at, Uint16Array.from(cells), Uint16Array.from(rules)]);
    }
    return rewrites;
  }

  function queue(ask: (asked: { told(answer: Unadmitted): void; after(): void }) => void, then: () => void, ended?: () => void) {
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
      after() {
        then();
        settled();
      },
    });
  }

  function putBack(redo: boolean) {
    let taking: Kept | undefined;
    // Cancel unadmitted ticks, then undo the part of the newest stroke that committed
    const newest = redo ? undefined : ([...unsettled].at(-1) ?? strokes.last);
    queue(
      ({ told, after }) =>
        blocks.rewrite(
          () => {
            sync();
            taking = redo ? strokes.lastUndone : strokes.last === newest ? newest : undefined;
            return taking ? rewritesOf(taking, redo) : [];
          },
          { source: { cause: redo ? 'redo' : 'undo', edit: 0, stroke: 0 }, told, after },
        ),
      () => {
        if (!taking) return;
        if (redo) strokes.redo();
        else strokes.undo();
        land.restored();
      },
    );
  }

  function pourOn({ target, radius, strength, inverse }: Tick) {
    const [ox, oy, oz] = openOf(target);
    const [x, z] = [ox + 0.5, oz + 0.5];
    const at = { seconds: LINGERS, reach: radius, water: (inverse ? -FLOW : FLOW) * strength, y: oy + 0.5, top: 0 };
    if (!stream?.move(x, z, at)) stream = land.stream(x, z, at);
  }

  return {
    settle(dt: number) {
      sync();
      fill?.settle(dt);
    },
    initFill: () => fill?.initAsync() ?? Promise.resolve(),
    get needsFillFrame() {
      return fill?.busy ?? false;
    },
    get ghostFaces() {
      return fill?.faces ?? 0;
    },
    get ghostShows() {
      return preview.at === 'live' || (fill?.shows ?? false);
    },

    get target(): Readonly<Target & { found: boolean }> {
      return target;
    },
    get plan() {
      return preview.at === 'live' ? preview.plan : undefined;
    },
    // Record after land edits. While a tick is queued, a new preview could show a partial stamp
    record(frame: Recording) {
      if (stroke.is !== 'idle' && stroke.queued > 0) return;
      const fillReady = !fillRow || fillRow.ready;
      const previewReady = !previewRow || previewRow.ready;
      preview = on && previewReady ? previewOf(frame.dt) : NOTHING;
      if (fillReady)
        fill?.record(frame, on && target.found && NAMES[chosen] === 'fill' && stroke.is !== 'held' ? fillAt(target) : undefined);
      if (!previewReady) return;
      ghost.showBasin(fillReady && (fill?.shows ?? false));
      if (preview.at !== 'live') {
        ghost.plan(undefined);
        return;
      }
      ghost.plan(preview.plan);
      ghost.record(frame);
      fill?.overdraw();
    },

    // GPU readback for tests and profiling
    ghostDrawn: () => ghost.drawn(),
    ghostRead: () => ghost.read(),
    land,
    get filling() {
      return fill?.running ?? 0;
    },
    get laying() {
      return fill?.laying ?? false;
    },

    get brush() {
      return NAMES[chosen]!;
    },
    get on() {
      return on;
    },
    toggle() {
      this.lift();
      on = !on;
      pads.update();
      return on;
    },

    cycle() {
      return this.choose(NAMES[(chosen + 1) % NAMES.length]!);
    },

    choose(name: string) {
      this.lift();
      kept[chosen] = [radius, strength];
      const was = chosen;
      chosen = Math.max(0, NAMES.indexOf(name));
      [radius, strength] =
        kept[chosen] ??
        (NAMES[chosen] === 'level' ? [START.width, 1] : NAMES[chosen] === 'grade' ? [START.grade, 1] : [START.radius, START.strength]);
      radius = stopOf(this.sizes, radius);
      if (chosen !== was) pads.reset();
      pads.update();
      return NAMES[chosen]!;
    },

    get radius() {
      return radius;
    },
    get strength() {
      return strength;
    },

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

    setRadius(to: number) {
      radius = stopOf(this.sizes, to);
    },

    get sizes(): readonly number[] {
      return NAMES[chosen] === 'level' || NAMES[chosen] === 'grade' ? padOf.WIDTHS : SIZES;
    },
    get strong() {
      return NAMES[chosen] !== 'level' && NAMES[chosen] !== 'grade' && NAMES[chosen] !== 'fill';
    },

    get pad() {
      return pads.pad;
    },

    get grade() {
      return pads.grade;
    },

    press(inverse: boolean): string | undefined {
      this.lift();
      if (NAMES[chosen] === 'level') {
        const state = pads.levelStanding();
        if (state.is === 'none') return 'No land in reach';
        if (target.ny < 0) return 'Aim at ground';
        if (inverse || pads.level === undefined) return void pads.sample();
        stroke = { is: 'held', inverse: false, applied: 0, due: 0, queued: stroke.is === 'idle' ? 0 : stroke.queued, levelled: new Set() };
        return state.is === 'blocked' ? state.reason : undefined;
      }
      if (NAMES[chosen] === 'grade') return pads.press(inverse);
      stroke = { is: 'held', inverse, applied: 0, due: 1 / TICKS, queued: stroke.is === 'idle' ? 0 : stroke.queued };
      return undefined;
    },

    lift() {
      if (stroke.is === 'held') stroke = stroke.queued > 0 ? { is: 'settling', queued: stroke.queued } : { is: 'idle' };
      edit = undefined;
      keeping = undefined;
      stream?.stop();
      stream = undefined;
    },

    get stroking() {
      return stroke.is === 'held';
    },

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
      pads.update();
      shown.size.x = width;
      shown.size.y = height;
      shown.size.z = Math.max(3, width / 640);
      shown.color = stroke.is === 'held' && stroke.inverse ? RING.removes : RING.adds;
      ring.write(shown);
    },

    ticks(dt: number, kind: number): Tick[] {
      adding = kind;
      const fired = pads.take();
      if (fired) return [gradeTick(fired, kind)];
      if (stroke.is !== 'held' || !target.found) return [];
      const held = stroke;
      const { ticks, due, applied, last, plane, spots } = sequenceFor(held, dt);
      Object.assign(held, { due, applied, last, plane });
      for (const [key, depth] of spots) plane!.spots.set(key, depth);
      for (const { target: at } of held.levelled ? ticks : []) for (const key of footprintOf(at.x, at.z, radius)) held.levelled!.add(key);
      made = undefined;
      return ticks.map((tick) => (tick.kind === kind ? tick : { ...tick, kind }));
    },

    apply(tick: Tick): boolean {
      if (tick.brush === 'water') return (pourOn(tick), true);
      if (tick.brush === 'fill') {
        if (fillRow && !fillRow.ready) {
          tell?.(fillRow.now.state === 'failed' ? 'Fill is unavailable on this graphics session' : 'Fill is still getting ready');
          return false;
        }
        fill?.press(fillAt(tick.target));
        return fill !== undefined;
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
        ({ told, after }) =>
          blocks.stamp(
            (function* () {
              return yield* brush.shapes(tick, into);
            })(),
            after,
            { source: { cause: 'tick', edit: 0, stroke: kept.stroke }, told },
          ),
        () => {
          // Record the stroke on its first committed tick
          if (strokes.last !== kept) strokes.push(kept);
        },
        () => {
          if (--kept.queued === 0) unsettled.delete(kept);
        },
      );
      if (tick.brush === 'grade') {
        edit = undefined;
        keeping = undefined;
      }
      return true;
    },

    undo() {
      this.lift();
      if (!strokes.undoable && unsettled.size === 0) return false;
      putBack(false);
      return true;
    },

    get undoable() {
      return strokes.undoable || unsettled.size > 0;
    },
    get redoable() {
      return strokes.redoable;
    },

    get aimed() {
      const at = fillAt(target);
      const found = fill?.answerAt(at);
      return { found: target.found, level: at.level, columns: found?.columns ?? 0, status: found?.status ?? 'searching' };
    },

    redo() {
      this.lift();
      if (!strokes.redoable) return false;
      putBack(true);
      return true;
    },

    describe() {
      const [x, y, z] = openOf(target);
      const named = (kind: number | undefined) => Object.keys(Kind).find((name) => Kind[name as keyof typeof Kind] === kind) ?? '?';
      const wide = (value: number | string, width: number) => String(value).padStart(width);
      const brush =
        NAMES[chosen] === 'fill'
          ? `fill to ${wide(levelOf(target), 3)} · ${this.aimed.columns ? `${wide(this.aimed.columns, 5)} columns` : this.aimed.status}${fill?.last ? ` · last ${fill.last}` : ''}`
          : `${NAMES[chosen]!.padEnd(6)} r ${wide(radius.toFixed(1), 4)} s ${strength.toFixed(2)}`;
      if (!target.found) return `${brush} · no land in reach`;
      const ground = topAt(x, z, y);
      const water = land.waterAt(x, z);
      return `${brush} · column ${wide(x, 6)}, ${wide(z, 6)}: ground ${wide(ground ?? '?', 3)}, ${named(ground === undefined ? undefined : kindOf(x, ground - 1, z)).padEnd(6)}${water ? `, water ${wide(water.toFixed(1), 4)}` : ''}${blocks.holds(x, z) ? '' : ' (maps)'}`;
    },

    drawing: passes.drawing({
      label: 'brush ring',
      Vertex: Strip,
      at: (vertexIndex: number, _instanceIndex: number) => {
        'use gpu';
        const segment = std.intdiv(vertexIndex, 6);
        const corner = vertexIndex % 6;
        const first = std.intdiv(segment, POINTS) * POINTS;
        const a = ring.$.points[segment];
        const b = ring.$.points[first + ((segment - first + 1) % POINTS)];
        const ca = cameras.current.$.viewProjection * d.vec4f(a.xyz, 1);
        const cb = cameras.current.$.viewProjection * d.vec4f(b.xyz, 1);
        const half = ring.$.size.xy * 0.5;
        const along = (cb.xy / cb.w - ca.xy / ca.w) * half;
        const way = along / std.max(std.length(along), 1e-4);
        const side = std.select(d.f32(-1), 1, corner === 2 || corner === 4 || corner === 5);
        const end = std.select(ca, cb, corner === 1 || corner === 2 || corner === 4);
        const offset = (d.vec2f(-way.y, way.x) * side * ring.$.size.z * 0.5) / half;
        const kept = std.select(0, a.w * b.w, ca.w > 0.05 && cb.w > 0.05);
        return Strip({ position: d.vec4f(end.xy + offset * end.w, end.zw) * kept, across: side });
      },
      pixelOf: (strip) => {
        'use gpu';
        const edge = std.abs(strip.across);
        const core = 1 - std.smoothstep(0.3, 0.55, edge);
        // Sample at scene resolution. Reversed depth puts nearer values higher
        const size = std.textureDimensions(behind.$.depth);
        const texel = std.min(d.vec2i((strip.position.xy * d.vec2f(size)) / ring.$.size.xy), d.vec2i(size) - 1);
        const hidden = strip.position.z < std.textureLoad(behind.$.depth, texel, 0);
        const alpha = (1 - std.smoothstep(0.75, 1, edge)) * 0.92 * std.select(d.f32(1), HIDDEN, hidden);
        return Seen({ color: d.vec4f(std.mix(d.vec3f(0.04), ring.$.color.xyz, core) * alpha, alpha) });
      },
      color: passes.shaded,
      translucent: true,
      draw: (pass) => {
        if (ringed) pass.draw(POINTS * 6);
      },
    }),

    ghost: ghost.drawing,
    // Split the shelf at the water surface so its submerged portion is composited with the bed
    shelf: { under: shelf.under, over: shelf.over },

    destroy() {
      ghost.destroy();
      shelf.destroy();
      ring.buffer.destroy();
      journal.close();
      blocks.bricks.keep(undefined);
    },
  };
}
