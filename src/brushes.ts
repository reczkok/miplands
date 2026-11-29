import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { cellNoise } from './blasts.ts';
import { type Blocks, Mode, type Shape, stampIndex } from './blocks.ts';
import { type Brick, SIDE } from './bricks.ts';
import { CEILING, Kind } from './cells.ts';
import type { Fluid } from './fluid.ts';
import { aimAlong, type Target } from './player.ts';

/**
 * Brush mode: tools that shape the land where the eye looks, far past the player's reach. A
 * stroke runs from a button's press to its release and applies its brush a steady number of times
 * a second; undo takes back whole strokes.
 */

/** How far along the view the brushes reach, in cells. */
const REACH = 320;
/** How many times a second a held stroke applies its brush, whatever the frame rate. */
export const TICKS = 20;
/** The most ticks a slow frame applies, past which a stroke loses time rather than catching up. */
const CATCH_UP = 4;
/** The strokes undo keeps. */
const KEPT = 20;
/** The radii and strengths the wheel moves between, and where they start. */
const RADIUS = { least: 1, most: 48, start: 5 };
const STRENGTH = { least: 0.05, most: 1, start: 0.5 };
/** How fast raise moves a column's top at the ring's centre at full strength, in cells a second. */
const RISE = 10;
/** The share of the way to its neighbours' mean smooth moves a column's top in a second at full strength. */
const SETTLE = 6;
/** How far roughen pushes a column's top at random at full strength, in cells a second. */
const ROUGH = 3;
/** Points around each of the ring's two loops: the footprint and the mark at the target. */
const POINTS = 96;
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
  /** Whether the right button applies it: carves, lowers or roughens. */
  readonly inverse: boolean;
  /** The kind the left button adds. */
  readonly kind: number;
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
 * kinds of its top and of what lies under it; and its top as the stroke met it.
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
 * The columns a stroke moves. `meet` finds each one in the land the first time the stroke reaches
 * it; from then on only the stroke moves its top, a fraction of a cell at a time, and it holds a
 * cell more or less as its top crosses a cell's middle.
 */
export function columnsOf(meet: (x: number, z: number, y: number) => Omit<Column, 'met'> | undefined) {
  const met = new Map<number, Column | null>();
  return {
    /** The column at `x, z`, met the first time on its stretch by height `y`, the open cell the tick aimed at. */
    at(x: number, z: number, y: number) {
      const key = (x + 2 ** 20) * 2 ** 21 + z + 2 ** 20;
      let column = met.get(key);
      if (column === undefined) {
        const found = meet(x, z, y);
        met.set(key, (column = found ? { ...found, met: found.height } : null));
      }
      return column ?? undefined;
    },
    /** Moves a column's top to `height`, and returns the cells it held before. */
    move(column: Column, height: number) {
      const was = column.cells;
      column.height = Math.min(CEILING - 1, Math.max(1, height));
      column.cells = Math.round(column.height);
      return was;
    },
  };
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

/** A tool for the land: what one tick of a stroke lays. */
interface Brush {
  readonly name: string;
  shapes(tick: Tick, stroke: Stroke): Shape[];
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

/** The offsets of the columns within `reach` of a column. */
function* disc(reach: number) {
  const most = Math.floor(reach);
  for (let dz = -most; dz <= most; dz++) for (let dx = -most; dx <= most; dx++) if (dx * dx + dz * dz <= reach * reach) yield [dx, dz] as const;
}

/** How much of a brush reaches a column a share `t` of the radius out: all at the centre, softly to none at the ring. */
const falloff = (t: number) => (t >= 1 ? 0 : (1 - t * t) ** 2);

/**
 * The columns a column brush's tick reaches: those of the stretches by the open cell before the
 * face it aims at, the ground under that cell, and only those whose tops met it within a cell more
 * than the radius of the centre's, so that a wall or a drop beside the ring stays as it is.
 */
function reached({ target, radius }: Tick, stroke: Stroke) {
  const [cx, cy, cz] = openOf(target);
  const centre = stroke.columns.at(cx, cz, cy);
  return {
    centre: [cx, cz] as const,
    at(x: number, z: number) {
      const column = stroke.columns.at(x, z, cy);
      return column && (!centre || Math.abs(column.met - centre.met) <= radius + 1) ? column : undefined;
    },
  };
}

/**
 * The shapes a column brush's tick lays: each column under the ring moved to where `to` says,
 * all of them judged before any moves, and its cells filled or emptied to match. A raised column
 * keeps its top's kind on top, over cells of the kind that lay under it.
 */
function reshape(tick: Tick, stroke: Stroke, to: (column: Column, x: number, z: number, share: number) => number): Shape[] {
  const { radius } = tick;
  const reach = Math.ceil(radius);
  const columns = reached(tick, stroke);
  const [cx, cz] = columns.centre;
  const goals: [x: number, z: number, column: Column, height: number][] = [];
  for (let z = cz - reach; z <= cz + reach; z++) {
    for (let x = cx - reach; x <= cx + reach; x++) {
      const share = falloff(Math.hypot(x - cx, z - cz) / radius);
      const column = share > 0 ? columns.at(x, z) : undefined;
      if (column) goals.push([x, z, column, to(column, x, z, share)]);
    }
  }
  const moved: [x: number, z: number, was: number, column: Column][] = [];
  let [low, high] = [CEILING, 0];
  for (const [x, z, column, height] of goals) {
    const was = stroke.columns.move(column, height);
    if (was === column.cells) continue;
    moved.push([x, z, was, column]);
    low = Math.min(low, Math.min(was, column.cells) - 1);
    high = Math.max(high, Math.max(was, column.cells));
  }
  if (moved.length === 0) return [];
  low = Math.max(0, low);
  const marks = marker([cx - reach, low, cz - reach], [reach * 2 + 1, high - low, reach * 2 + 1]);
  for (const [x, z, was, { cells, top, body }] of moved) {
    for (let y = Math.max(low, Math.min(was, cells) - 1); y < Math.max(was, cells); y++) {
      if (y >= cells) marks.mark(x, y, z, Kind.air);
      else if (!stroke.land.clear(x, y, z)) marks.mark(x, y, z, y === cells - 1 ? top : body);
    }
  }
  return marks.shapes(Mode.all);
}

/** A ball: the left button adds the kind into the air beside the target, the right carves it out around the target. */
const sphere: Brush = {
  name: 'sphere',
  shapes({ target, radius, inverse, kind }, { land }) {
    const [cx, cy, cz] = inverse ? [target.x, target.y, target.z] : [target.x + target.nx, target.y + target.ny, target.z + target.nz];
    const reach = Math.ceil(radius);
    const marks = marker([cx - reach, cy - reach, cz - reach], [reach * 2 + 1, reach * 2 + 1, reach * 2 + 1]);
    for (let y = cy - reach; y <= cy + reach; y++) {
      for (let z = cz - reach; z <= cz + reach; z++) {
        for (let x = cx - reach; x <= cx + reach; x++) {
          if (Math.hypot(x - cx, y - cy, z - cz) > radius || y < 0 || y >= CEILING) continue;
          if (!inverse && land.clear(x, y, z)) continue;
          marks.mark(x, y, z, inverse ? Kind.air : kind);
        }
      }
    }
    return marks.shapes(inverse ? Mode.all : Mode.fill);
  },
};

/** Raises the ground under the ring with a soft edge, or lowers it. */
const raise: Brush = {
  name: 'raise',
  shapes: (tick, stroke) =>
    reshape(tick, stroke, (column, _x, _z, share) => column.height + (tick.inverse ? -1 : 1) * tick.strength * share * (RISE / TICKS)),
};

/** Moves each column's top towards its neighbours' mean, or away from it and at random. */
const smooth: Brush = {
  name: 'smooth',
  shapes(tick, stroke) {
    const near = Math.max(1, Math.round(tick.radius / 4));
    const rate = tick.strength / TICKS;
    const columns = reached(tick, stroke);
    return reshape(tick, stroke, (column, x, z, share) => {
      let [sum, count] = [0, 0];
      for (let dz = -near; dz <= near; dz++) {
        for (let dx = -near; dx <= near; dx++) {
          const other = columns.at(x + dx, z + dz);
          if (!other) continue;
          sum += other.height;
          count++;
        }
      }
      const off = sum / count - column.height;
      if (!tick.inverse) return column.height + off * Math.min(1, SETTLE * rate * share);
      return column.height - off * SETTLE * rate * share + (cellNoise(x, stroke.ticks, z, 0x5eed) - 0.5) * 2 * ROUGH * rate * share;
    });
  },
};

/** The brushes that shape the land. */
export const BRUSHES: readonly Brush[] = [sphere, raise, smooth];
/**
 * The brushes in the order the key cycles through them: the land's, then the water's. Water pours
 * or drains under the ring while held; fill, at a press, fills each closed basin beside the target
 * up to the target cell's top, or drains it down to there.
 */
const NAMES = [...BRUSHES.map((brush) => brush.name), 'water', 'fill'];

const Ring = d.struct({
  /** Each loop's points, `w` 1 where it is shown. */
  points: d.arrayOf(d.vec4f, POINTS * 2),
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
  const points = Array.from({ length: POINTS * 2 }, () => d.vec4f());
  const shown = { points, size: d.vec4f(), color: d.vec4f() };
  const target: Target & { found: boolean } = { x: 0, y: 0, z: 0, nx: 0, ny: 0, nz: 0, found: false };
  const strokes = historyOf<Stroke>(KEPT);
  let on = false;
  let chosen = 0;
  let radius = RADIUS.start;
  let strength = STRENGTH.start;
  let held: { inverse: boolean; applied: number } | undefined;
  let stroke: Stroke | undefined;
  let due = 0;
  /** The pour a water stroke moves with its ticks. */
  let stream: Stream | undefined;
  /** What the last fill did, for the readout. */
  let filled = '';
  /** The fills that run: the basin's columns with their ground, its level, its pours and the seconds it has run. */
  const fills: { columns: Map<number, readonly [number, number, number]>; level: number; streams: Stream[]; age: number }[] = [];
  let looked = 0;

  /**
   * The top of a column's stretch by height `y`: in the volume, of the stretch that holds `y`, else
   * the highest under it, so a ring aimed under a deck lies on the floor and one on the deck on the
   * deck; past it, the maps' highest top.
   */
  const topAt = (x: number, z: number, y: number) => (blocks.holds(x, z) ? blocks.groundNear(x, z, y) : blocks.top(x, z));

  /** A column as a stroke first meets it by height `y`: its stretch's top and the kinds there, where the volume holds it, else from the maps. */
  function meet(x: number, z: number, y: number): Omit<Column, 'met'> | undefined {
    const height = topAt(x, z, y);
    if (height === undefined) return undefined;
    if (!blocks.holds(x, z)) {
      const kind = land.kindAt(x, z) ?? Kind.soil;
      return { height, cells: height, top: kind, body: kind };
    }
    const top = blocks.get(x, height - 1, z);
    const under = blocks.get(x, height - 2, z);
    return { height, cells: height, top: top === Kind.air ? Kind.soil : top, body: under === Kind.air ? top : under };
  }

  /**
   * Lays a loop of points about a centre: flat across the plane square to the axis `normal`, a
   * little off it, or with `drape` on the column tops by its height, shown where it keeps them.
   */
  function loop(first: number, [x, y, z]: readonly number[], reach: number, [nx, ny, nz]: readonly number[], drape?: { y: number; kept: (top: number) => boolean }) {
    // Two axes across the plane
    const [ux, uy, vy, vz] = nx !== 0 ? [0, 1, 0, 1] : nz !== 0 ? [1, 0, 1, 0] : [1, 0, 0, 1];
    for (let n = 0; n < POINTS; n++) {
      const turn = (n / POINTS) * Math.PI * 2;
      const [cos, sin] = [Math.cos(turn) * reach, Math.sin(turn) * reach];
      const point = points[first + n]!;
      point.x = x + ux * cos + nx * 0.06;
      point.y = y + uy * cos + vy * sin + ny * 0.06;
      point.z = z + vz * sin + nz * 0.06;
      point.w = 1;
      if (!drape) continue;
      const top = topAt(Math.floor(point.x), Math.floor(point.z), drape.y);
      point.y = (top ?? 0) + 0.06;
      point.w = top !== undefined && drape.kept(top) ? 1 : 0;
    }
  }

  /** Copies the bricks a stroke's shapes reach into it, each the first time, before they go in. */
  function keep(into: Stroke, shapes: readonly Shape[]) {
    for (const { min, size } of shapes) {
      for (let by = Math.floor(min[1] / SIDE); by * SIDE < min[1] + size[1]; by++) {
        for (let bz = Math.floor(min[2] / SIDE); bz * SIDE < min[2] + size[2]; bz++) {
          for (let bx = Math.floor(min[0] / SIDE); bx * SIDE < min[0] + size[0]; bx++) {
            const key = ((bx + 2 ** 16) * 2 ** 17 + bz + 2 ** 16) * 2 ** 8 + by;
            if (!into.before.has(key)) into.before.set(key, [bx, by, bz, blocks.brickAt(bx, by, bz)]);
          }
        }
      }
    }
  }

  /** Puts back the bricks `kept` gives once the shapes asked for before have gone in. */
  function putBack(kept: () => Iterable<Kept>) {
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
  function basinsAt(x0: number, z0: number, level: number) {
    const keyOf = (x: number, z: number) => (x + 2 ** 20) * 2 ** 21 + z + 2 ** 20;
    const seen = new Set<number>();
    const basins: { columns: Map<number, readonly [number, number, number]>; lowest: [number, number, number] }[] = [];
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
      }
      if (!open) basins.push({ columns, lowest });
    }
    return { basins, keyOf };
  }

  /**
   * Fills each closed basin beside the column before the face aimed at up to the aimed cell's top,
   * or drains it down to there where its water stands higher, from its lowest column and those
   * about it that the basin holds.
   */
  function fillTo({ target }: Tick) {
    const level = levelOf(target);
    const [ox, , oz] = openOf(target);
    const { basins, keyOf } = basinsAt(ox, oz, level);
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
      chosen = Math.max(0, NAMES.indexOf(name));
      return NAMES[chosen]!;
    },

    /** Grows or shrinks the radius, or with `strength` the strength, by a wheel's turn. */
    turn(delta: number, which: 'radius' | 'strength') {
      const scale = Math.exp(-delta * 0.002);
      if (which === 'radius') radius = Math.min(RADIUS.most, Math.max(RADIUS.least, radius * scale));
      else strength = Math.min(STRENGTH.most, Math.max(STRENGTH.least, strength * scale));
    },

    /** Starts a stroke with a button: the left adds or raises, the right does the inverse. */
    press(inverse: boolean) {
      this.lift();
      held = { inverse, applied: 0 };
      due = 1 / TICKS;
    },

    /** Ends the stroke, if one runs, and its pour. */
    lift() {
      held = undefined;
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
     * brush's footprint on the ground and a mark on the face it looks at.
     */
    show(eye: readonly number[], along: readonly number[], width: number, height: number) {
      aimAlong(eye, along, REACH, land, target, 'last');
      if (target.found) {
        const { nx, ny, nz } = target;
        const normal = nx || ny || nz ? [nx, ny, nz] : [0, 1, 0];
        const face = [target.x + 0.5 + nx * 0.5, target.y + 0.5 + ny * 0.5, target.z + 0.5 + nz * 0.5];
        const [ox, oy, oz] = openOf(target);
        const brush = NAMES[chosen]!;
        const centre = topAt(ox, oz, oy);
        // The ball lies on the face it aims at; a level flat at its height; the columns' brushes on the tops they move
        if (brush === 'sphere') loop(0, face, radius, normal);
        else if (brush === 'fill') loop(0, [ox + 0.5, levelOf(target), oz + 0.5], 2, [0, 1, 0]);
        else {
          const kept = brush === 'water' ? (top: number) => top <= oy + 1 : (top: number) => centre !== undefined && Math.abs(top - centre) <= radius + 1;
          loop(0, [ox + 0.5, 0, oz + 0.5], radius, [0, 1, 0], { y: oy, kept });
        }
        loop(POINTS, face, 0.4, normal);
      } else for (const point of points) point.w = 0;
      shown.size = d.vec4f(width, height, Math.max(3, width / 640), 0);
      shown.color = held?.inverse ? d.vec4f(1, 0.55, 0.35, 1) : d.vec4f(0.95, 0.97, 1, 1);
      ring.write(shown);
    },

    /** The ticks a held stroke is due after `dt` seconds more, at the cell the view lands on, adding `kind`. */
    ticks(dt: number, kind: number): Tick[] {
      if (!held || !target.found) return [];
      due = Math.min(due + dt, CATCH_UP / TICKS);
      // A fill is one tick a press
      const count = NAMES[chosen] !== 'fill' ? Math.floor(due * TICKS) : held.applied === 0 ? Math.min(1, Math.floor(due * TICKS)) : 0;
      due -= count / TICKS;
      held.applied += count;
      const { x, y, z, nx, ny, nz } = target;
      const tick: Tick = { brush: NAMES[chosen]!, target: { x, y, z, nx, ny, nz }, radius, strength, inverse: held.inverse, kind };
      return Array.from({ length: count }, () => tick);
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
      blocks.stamp(
        (function* () {
          const shapes = brush.shapes(tick, into);
          into.ticks++;
          keep(into, shapes);
          return shapes;
        })(),
        land.changed,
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
      const brush = NAMES[chosen] === 'fill' ? `fill to ${levelOf(target)}${filled ? ` · ${filled}` : ''}` : `${NAMES[chosen]!} r ${radius.toFixed(1)} s ${strength.toFixed(2)}`;
      if (!target.found) return `${brush} · no land in reach`;
      const column = meet(x, z, y);
      const water = land.waterAt(x, z);
      return `${brush} · column ${x}, ${z}: ground ${column?.cells ?? '?'}, ${named(column?.top)}${water ? `, water ${water.toFixed(2)}` : ''}${blocks.holds(x, z) ? '' : ' (maps)'}`;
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
      draw: (pass) => pass.draw(POINTS * 2 * 6),
    }),
  };
}
