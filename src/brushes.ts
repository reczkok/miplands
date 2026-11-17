import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { cellNoise } from './blasts.ts';
import { type Blocks, Mode, type Shape } from './blocks.ts';
import { type Brick, SIDE } from './bricks.ts';
import { CEILING, Kind } from './cells.ts';

/**
 * Brush mode: tools that shape the land where the eye looks, far past the player's reach. A
 * stroke runs from a button's press to its release and applies its brush a steady number of times
 * a second; undo takes back whole strokes.
 */

/** How far along the view the brushes reach, in cells. */
export const REACH = 320;
/** How many times a second a held stroke applies its brush, whatever the frame rate. */
export const TICKS = 20;
/** The most ticks a slow frame applies, past which a stroke loses time rather than catching up. */
const CATCH_UP = 4;
/** The strokes undo keeps. */
export const KEPT = 20;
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

/** The solid cell a tick lands on, and the side of it that faces the eye. */
export interface Target {
  x: number;
  y: number;
  z: number;
  nx: number;
  ny: number;
  nz: number;
}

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
  /** The land's height at a column from the levels' maps, for where the volume does not reach. */
  landAt(x: number, z: number): number | undefined;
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
}

/** A column's top as a stroke moves it: in cells, with a fraction; the whole cells it holds; and the kinds of its top and of what lies under it. */
export interface Column {
  height: number;
  cells: number;
  top: number;
  body: number;
}

/**
 * The columns a stroke moves. `meet` finds each one in the land the first time the stroke reaches
 * it; from then on only the stroke moves its top, a fraction of a cell at a time, and it holds a
 * cell more or less as its top crosses a cell's middle.
 */
export function columnsOf(meet: (x: number, z: number, y: number) => Column | undefined) {
  const met = new Map<number, Column | null>();
  return {
    /** The column at `x, z`, met the first time on its stretch by height `y`, the cell the tick aimed at. */
    at(x: number, z: number, y: number) {
      const key = (x + 2 ** 20) * 2 ** 21 + z + 2 ** 20;
      let column = met.get(key);
      if (column === undefined) met.set(key, (column = meet(x, z, y) ?? null));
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

export type Columns = ReturnType<typeof columnsOf>;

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
export interface Brush {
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
      const bit = x - min[0] + size[0] * (z - min[2] + size[2] * (y - min[1]));
      marks[bit >> 5]! |= 1 << (bit & 31);
    },
    shapes: (mode: number): Shape[] => [...bits].map(([kind, marks]) => ({ min, size, kind, mode, bits: marks })),
  };
}

/** How much of a brush reaches a column a share `t` of the radius out: all at the centre, softly to none at the ring. */
const falloff = (t: number) => (t >= 1 ? 0 : (1 - t * t) ** 2);

/**
 * The shapes a column brush's tick lays: each column under the ring moved to where `to` says,
 * all of them judged before any moves, and its cells filled or emptied to match. A raised column
 * keeps its top's kind on top, over cells of the kind that lay under it.
 */
function reshape(tick: Tick, stroke: Stroke, to: (column: Column, x: number, z: number, share: number) => number): Shape[] {
  const { target, radius } = tick;
  const reach = Math.ceil(radius);
  const goals: [x: number, z: number, column: Column, height: number][] = [];
  for (let z = target.z - reach; z <= target.z + reach; z++) {
    for (let x = target.x - reach; x <= target.x + reach; x++) {
      const share = falloff(Math.hypot(x - target.x, z - target.z) / radius);
      const column = share > 0 ? stroke.columns.at(x, z, target.y) : undefined;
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
  const marks = marker([target.x - reach, low, target.z - reach], [reach * 2 + 1, high - low, reach * 2 + 1]);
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
    return reshape(tick, stroke, (column, x, z, share) => {
      let [sum, count] = [0, 0];
      for (let dz = -near; dz <= near; dz++) {
        for (let dx = -near; dx <= near; dx++) {
          const other = stroke.columns.at(x + dx, z + dz, tick.target.y);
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

/** The brushes, in the order the key cycles through them. */
export const BRUSHES: readonly Brush[] = [sphere, raise, smooth];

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
  let held: { inverse: boolean } | undefined;
  let stroke: Stroke | undefined;
  let due = 0;

  /**
   * The top of a column's stretch by height `y`: in the volume, of the stretch that holds `y`, else
   * the highest under it, so a ring aimed under a deck lies on the floor and one on the deck on the
   * deck; past it, the maps' highest top.
   */
  const topAt = (x: number, z: number, y: number) => (blocks.holds(x, z) ? blocks.groundNear(x, z, y) : land.landAt(x, z));
  const solid = (x: number, y: number, z: number) =>
    blocks.holds(x, z) ? blocks.solid(x, y, z) : y < (land.landAt(x, z) ?? Number.NEGATIVE_INFINITY);

  /** A column as a stroke first meets it by height `y`: its stretch's top and the kinds there, where the volume holds it, else from the maps. */
  function meet(x: number, z: number, y: number): Column | undefined {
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

  /** Walks the cells along a ray until a solid one, as far as `REACH`. */
  function aim(from: readonly number[], along: readonly number[]) {
    const cell = from.map(Math.floor);
    const side = along.map((a) => (a >= 0 ? 1 : -1));
    const stride = along.map((a) => Math.abs(1 / a));
    const next = from.map((at, axis) => (side[axis]! > 0 ? cell[axis]! + 1 - at : at - cell[axis]!) * stride[axis]!);
    let entered = -1;
    target.found = false;
    for (let distance = 0; distance <= REACH; ) {
      if (solid(cell[0]!, cell[1]!, cell[2]!)) {
        [target.x, target.y, target.z] = cell as [number, number, number];
        target.nx = entered === 0 ? -side[0]! : 0;
        target.ny = entered === 1 ? -side[1]! : 0;
        target.nz = entered === 2 ? -side[2]! : 0;
        target.found = true;
        return;
      }
      entered = next[0]! < next[1]! ? (next[0]! < next[2]! ? 0 : 2) : next[1]! < next[2]! ? 1 : 2;
      distance = next[entered]!;
      next[entered]! += stride[entered]!;
      cell[entered]! += side[entered]!;
    }
  }

  /** Lays a loop of points around a centre: on the ground by height `near` under it, or flat at the centre's height `y`. */
  function loop(first: number, x: number, y: number | undefined, z: number, reach: number, near: number) {
    for (let n = 0; n < POINTS; n++) {
      const turn = (n / POINTS) * Math.PI * 2;
      const [px, pz] = [x + Math.cos(turn) * reach, z + Math.sin(turn) * reach];
      const py = y ?? topAt(Math.floor(px), Math.floor(pz), near);
      const point = points[first + n]!;
      point.x = px;
      point.y = (py ?? 0) + 0.06;
      point.z = pz;
      point.w = py === undefined ? 0 : 1;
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

  return {
    get on() {
      return on;
    },
    get brush() {
      return BRUSHES[chosen]!;
    },
    get radius() {
      return radius;
    },
    get strength() {
      return strength;
    },
    /** The cell the view lands on while brush mode is on. */
    target: target as Readonly<typeof target>,

    /** Turns brush mode on or off, and says which. */
    toggle() {
      this.lift();
      on = !on;
      return on;
    },

    /** Takes the next brush, and says which. */
    cycle() {
      this.lift();
      chosen = (chosen + 1) % BRUSHES.length;
      return BRUSHES[chosen]!.name;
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
      held = { inverse };
      due = 1 / TICKS;
    },

    /** Ends the stroke, if one runs. */
    lift() {
      held = undefined;
      stroke = undefined;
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
      aim(eye, along);
      const [x, y, z] = [target.x + 0.5, target.y + 0.5, target.z + 0.5];
      if (target.found) {
        loop(0, x, undefined, z, radius, target.y);
        loop(POINTS, x + target.nx * 0.5, y + target.ny * 0.5, z + target.nz * 0.5, 0.4, target.y);
      } else for (const point of points) point.w = 0;
      shown.size = d.vec4f(width, height, Math.max(3, width / 640), 0);
      shown.color = held?.inverse ? d.vec4f(1, 0.55, 0.35, 1) : d.vec4f(0.95, 0.97, 1, 1);
      ring.write(shown);
    },

    /** The ticks a held stroke is due after `dt` seconds more, at the cell the view lands on, adding `kind`. */
    ticks(dt: number, kind: number): Tick[] {
      if (!held || !target.found) return [];
      due = Math.min(due + dt, CATCH_UP / TICKS);
      const count = Math.floor(due * TICKS);
      due -= count / TICKS;
      const { x, y, z, nx, ny, nz } = target;
      const tick: Tick = { brush: BRUSHES[chosen]!.name, target: { x, y, z, nx, ny, nz }, radius, strength, inverse: held.inverse, kind };
      return Array.from({ length: count }, () => tick);
    },

    /**
     * Applies a tick of the stroke that runs, or starts one: its shapes are made and go in after
     * the shapes before them, and the bricks they reach are copied first, for undo.
     */
    apply(tick: Tick) {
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
      const { x, z } = target;
      const named = (kind: number | undefined) => Object.keys(Kind).find((name) => Kind[name as keyof typeof Kind] === kind) ?? '?';
      const brush = `${BRUSHES[chosen]!.name} r ${radius.toFixed(1)} s ${strength.toFixed(2)}`;
      if (!target.found) return `${brush} · no land in reach`;
      const column = meet(x, z, target.y);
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

export type Brushes = ReturnType<typeof create>;
