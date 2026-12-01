import { cameras, type Frame, frames, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import { SIDE, SIDE_SHIFT } from './bricks.ts';
import { BEDROCK, CEILING, Kind, STOREYS, VOLUME, woody } from './cells.ts';
import { AXES, cornerOf, sidesOf, towards } from './faces.ts';
import { cellsOf, columnCell, ditherAt, held, LEAVE, meanOf, raised, reaches, noiseAt, share, sheet, smoothed, spanned, sphere, toneOf, UNIT, WALK, WIDEST } from './rules.ts';

/**
 * A brush's ghost: the faces of the cells a stroke would change and the sheets of water it would
 * pour, drawn over the finished picture, each face outlined dark and light where the faces beside
 * it do not go on, so it reads on bright and dark ground and through the land.
 *
 * The GPU builds it every frame from the brush's plan, running the brush's rule from rules.ts: a
 * column brush first meets its columns in the land and finds where each one's top goes; then a
 * pass appends a record for each column whose cells the rule changes, from the lowest to the
 * highest, under the sphere's balls or where the column brush moves its top. Another finds each
 * record's faces, a side of a cell the rule changes whose neighbour the rule changes otherwise,
 * and lists them where the list has room for all of them. The drawing draws the faces listed;
 * past them, each record's box, where each pixel walks the column along its ray and shows the
 * faces of the cells it meets in order. So the ghost shows every face, at the face list's cost
 * until it fills. The water brush lays a sheet a column instead, on the space its stream pours
 * into or drains there as the water picks it, and the fill's level one on the CPU, which the
 * drawing draws as faces.
 */

/** The most ticks a plan shows together: a frame's sequence, folded or spaced along a fast stroke. */
export const SEQUENCE = 4;
/** The most columns a basin the fill brush fills holds; one that runs on past them is open. */
export const BASIN = 16384;
/**
 * The most faces the list holds: past them a column's faces are walked. It holds two sheets a
 * column of the water's square or of a fill's basins, four at most, one beside each side of the
 * column aimed at.
 */
export const FACES = 2 * 4 * BASIN;
/** The most columns' records a plan makes: a column of the sequence's balls or squares about its ring at most. */
const RECORDS = SEQUENCE * (2 * WIDEST + 1) ** 2;
/** Words of a column's record's mask: two bits for each of its 128 blocks, whether a cell of it shows a face across the column and along it. */
const MASK = 8;
/** The most faces a column's record lists, as many as its workgroup holds: past them it is walked. */
const STASH = 768;
/** The most columns a column brush's plan reads: the widest smooth's square of means about its ring. */
const COLUMNS = (2 * (WIDEST + Math.round(WIDEST / 4)) + 1) ** 2;
/** A height no cell lies under, for a column the land holds nothing about. */
export const NONE = -1 << 30;
/** The volume's bricks across and up, which `mirror` keeps a slot each for. */
const BRICKS = VOLUME / SIDE;
const LAYERS = STOREYS / SIDE;
const SLOTS = BRICKS * BRICKS * LAYERS;
/** Words of a brick's cells a bit each. */
const PLANE = SIDE ** 3 / 32;

/** Width-two indices, four per byte, projected onto each possible wood-answer mask. */
const woodBits = Array.from({ length: 16 }, (_, answers) => Uint8Array.from({ length: 256 }, (_, packed) => {
  let bits = 0;
  for (let cell = 0; cell < 4; cell++) bits |= ((answers >>> ((packed >>> (2 * cell)) & 3)) & 1) << cell;
  return bits;
}));

/** What a ghost face shows: cells added or taken away, water to come or to go, and a level. */
export const Tone = { add: 1, remove: 2, water: 3, drain: 4, level: 5 } as const;
/** The brushes a plan draws, by its `tool`. */
export const Tool = { none: 0, sphere: 1, raise: 2, smooth: 3, water: 4 } as const;
/** Each tone's colour and fill's opacity, and how far its face stands off its plane. */
const LOOKS = tgpu.const(d.arrayOf(d.vec4f, 6), [
  d.vec4f(0),
  d.vec4f(0.95, 0.97, 1, 0.14),
  d.vec4f(1, 0.32, 0.22, 0.22),
  d.vec4f(0.35, 0.72, 1, 0.32),
  d.vec4f(1, 0.6, 0.3, 0.25),
  d.vec4f(0.35, 0.72, 1, 0.26),
]);
/**
 * How far each tone's faces stand off their planes, sheets up off the land. The land's lie on
 * theirs, as a walked column's do: the ghost draws over the finished picture, with nothing to
 * stand off.
 */
const LIFTS = tgpu.const(d.arrayOf(d.f32, 6), [0, 0, 0, 0.2, 0.02, 0]);

/** A step to the neighbour each way, by direction. */
const STEPPED = tgpu.const(d.arrayOf(d.vec3i, 6), [d.vec3i(1, 0, 0), d.vec3i(-1, 0, 0), d.vec3i(0, 1, 0), d.vec3i(0, -1, 0), d.vec3i(0, 0, 1), d.vec3i(0, 0, -1)]);

/**
 * One tick of a plan's sequence, in the plan's frame: its centre, the sphere's or the open cell
 * before the face it aims at, as `u, k, v`; the square of columns it meets, from `u, v`, `z` a
 * side; how far raise moves the centre, in the column rules' parts; and the ticks its stroke
 * applied before it, for roughen's noise.
 */
export const Step = d.struct({ centre: d.vec3i, columns: d.vec3i, step: d.i32, applied: d.i32 });
export type Step = d.Infer<typeof Step>;

/**
 * A brush's plan as the GPU reads it: the ticks a frame's sequence applies, in order. Its cells
 * are counted in the frame of the face it aims at: `u` and `v` across the face, `k` out of it, as
 * `brushes.ts` counts a column brush's rows.
 *
 * - `tool`, `inverse` and `kind`: the brush, its direction and the kind it lays.
 * - `frame`: the axis out of the face, the way out along it, and the two axes across; up for the
 *   sphere and the water, whose `u, k, v` are the world's `x, y, z`.
 * - `radius`, its ceiling `reach`, its square rounded down `reach2` and its square in the
 *   column rules' parts, `ring`.
 * - `rate` and `near`: smooth's share of a second, in the column rules' parts, and the half side
 *   of its square of means.
 * - `low` and `high`: the cells the player stands in, in the world.
 * - `stroke`: the stroke whose columns `know` sent, which the plan takes, or 0 for none.
 * - `count` and `steps`: the ticks.
 */
export const Plan = d.struct({
  tool: d.u32,
  inverse: d.i32,
  kind: d.i32,
  reach2: d.i32,
  frame: d.vec4i,
  low: d.vec3i,
  ring: d.i32,
  high: d.vec3i,
  radius: d.f32,
  reach: d.i32,
  rate: d.i32,
  near: d.i32,
  stroke: d.i32,
  count: d.u32,
  steps: d.arrayOf(Step, SEQUENCE),
});
export type Plan = d.Infer<typeof Plan>;

/**
 * A column as a tick of a column brush's plan meets it: its top's height in the column rules'
 * parts and whole cells, before the tick; the height a stroke first met it at; its top's and
 * body's kinds and whether it is met, reached by the tick and changed by the sequence so far,
 * packed; then its top after the tick, in parts and whole cells; or the height of a water
 * brush's sheet over it, -1 for none.
 */
const Column = d.struct({ height: d.i32, met: d.i32, cells: d.i32, kinds: d.u32, after: d.i32, goal: d.i32, sheet: d.f32 });
type ColumnOf = d.Infer<typeof Column>;
const MET = 1 << 16;
const REACHED = 1 << 17;
const CHANGED = 1 << 18;
/** What a column carries from one tick of a sequence to the next: its kinds, and whether it is met and changed, but not reached. */
const CARRIED = MET | CHANGED | 0xffff;
/**
 * A column a held stroke already met, as the CPU sends it, by its place modulo `KNOWN`: its top's
 * height, met height and whole cells, its kinds packed as a column's, met or not, and which column
 * of which stroke it is.
 */
const Known = d.struct({ height: d.i32, met: d.i32, cells: d.i32, kinds: d.u32, u: d.i32, v: d.i32, stroke: d.i32, unused: d.i32 });
/** The columns across that `know` keeps, a power of two past any sequence's squares. */
const KNOWN = 256;

/** A column as a held stroke met it, for `know`: its place, its top's height in the column rules' parts, the height it met it at, its whole cells and its top's and body's kinds. */
export interface Met {
  readonly u: number;
  readonly v: number;
  readonly height: number;
  readonly met: number;
  readonly cells: number;
  readonly top: number;
  readonly body: number;
}

/** The draw the face passes count their faces into. */
const Draw = d.struct({ vertexCount: d.u32, instanceCount: d.atomic(d.u32), firstVertex: d.u32, firstInstance: d.u32 });
const EMPTY = { vertexCount: 6, instanceCount: 0, firstVertex: 0, firstInstance: 0 };

/**
 * What the ghost reads of the land on the GPU, as the CPU's blocks and brushes read it on theirs:
 * the volume and, past it, the levels' maps; and the water.
 */
export interface Ground {
  /** The volume's least corner column and its floor. */
  readonly origin: () => d.v3i;
  /** The kind of a cell of the volume, by its place in it. */
  readonly voxel: (local: d.v3i) => number;
  /** The land's height at a column from the levels' maps, as `blocks.top` reads it, or `NONE`. */
  readonly top: (xz: d.v2i) => number;
  /** The kind of the land's top at a column from the maps, as `Land.kindAt` reads it, or -1. */
  readonly surface: (xz: d.v2i) => number;
  /**
   * The space a stream at height `y` pours into over a column of the water's window, as its
   * `intervalAt` picks it: its floor, the water standing on it, and which, 0 for the ground's; -1
   * for which where the cell at `y` is solid, -2 where the window does not hold the column.
   */
  readonly space: (xz: d.v2i, y: number) => d.v3f;
  /** How many tiles past the window the water keeps awake at most, by index. */
  readonly tiles: number;
  /** An awake tile's place in tiles, and 1 where its water is laid, else 0, by its index. */
  readonly tileOf: (index: number) => d.v3i;
  /** The space at height `y` over a column of the awake tile at `index`, as `space` gives the window's. */
  readonly farSpace: (index: number, xz: d.v2i, y: number) => d.v3f;
}

/** A brick of rules as `mirror` reads it. */
export interface Rules {
  readonly width: number;
  readonly palette: readonly number[];
  readonly words: Uint32Array;
}

/** The bricks `mirror` follows: each brick of rules, the revision it last changed at, and the last revision. */
export interface Mirrored {
  brick(bx: number, by: number, bz: number): Rules | undefined;
  changedAt(bx: number, by: number, bz: number): number;
  readonly revision: number;
}

/** A vertex of a face or of a column's box: for a face where along its sides it lies, its outlined sides and tone; for a box its world place and record. */
const Face = d.struct({ position: d.vec4f, across: d.vec2f, edges: d.vec4f, tone: d.f32, world: d.vec3f, record: d.f32 });
const Seen = d.struct({ color: d.vec4f });

/**
 * Creates an empty ghost over the land `ground` reads. `room` is the most faces of columns' records
 * the list takes before it walks them, `FACES` unless a test asks fewer to see the walk.
 */
export function create(root: TgpuRoot, ground: Ground, room = FACES) {
  /** The faces the ghost lists: each its cell, and its direction, tone and outlined sides packed in `w`; and their draw. */
  const faces = root.createBuffer(d.arrayOf(d.vec4f, FACES)).$usage('storage');
  const [read, written] = [faces.as('readonly'), faces.as('mutable')];
  const draws = root.createBuffer(Draw).$usage('storage', 'indirect');
  const counted = draws.as('mutable');
  /**
   * The columns' records: each its place `u, v` and the cells from `k0` to `k1` its faces lie on,
   * none where the list holds its faces; their blocks that show a face, across and along the
   * column, `MASK` words each; and the draw of the boxes the walk draws them by, 36 vertices from
   * the sixth.
   */
  const records = root.createBuffer(d.arrayOf(d.vec4f, RECORDS)).$usage('storage');
  const [recorded, recordRead] = [records.as('mutable'), records.as('readonly')];
  const masks = root.createBuffer(d.arrayOf(d.u32, RECORDS * MASK)).$usage('storage');
  const [masked, maskRead] = [masks.as('mutable'), masks.as('readonly')];
  const boxes = root.createBuffer(Draw).$usage('storage', 'indirect');
  const boxed = boxes.as('mutable');
  const NO_BOXES = { vertexCount: 36, instanceCount: 0, firstVertex: 6, firstInstance: 0 };
  /** Each tick's square of columns, one after another. */
  const columns = root.createBuffer(d.arrayOf(Column, COLUMNS * SEQUENCE)).$usage('storage');
  const met = columns.as('mutable');
  /** The columns a held stroke met, by their place modulo `KNOWN`, which the GPU takes rather than meeting them again; and the CPU's copy. */
  const knowns = root.createBuffer(d.arrayOf(Known, KNOWN * KNOWN)).$usage('storage');
  const knownRead = knowns.as('readonly');
  const sending = new ArrayBuffer(KNOWN * KNOWN * 32);
  const [sentI32, sentU32] = [new Int32Array(sending), new Uint32Array(sending)];
  /** Which tick of the sequence a pass works on, a bind group each. */
  const Index = tgpu.bindGroupLayout({ index: { uniform: d.u32 } });
  const indices = Array.from({ length: SEQUENCE }, (_, tick) => root.createBindGroup(Index, { index: root.createUniform(d.u32, tick) }));
  /**
   * Of each of the volume's bricks, by its place modulo the volume's bricks, which brick its slot
   * holds and a bit a cell where its rule decides what wood becomes: wood there was placed, not
   * grown. `blocks.groundNear` asks the bricks the same.
   */
  const tags = root.createBuffer(d.arrayOf(d.vec4i, SLOTS)).$usage('storage');
  const placed = root.createBuffer(d.arrayOf(d.u32, SLOTS * PLANE)).$usage('storage');
  const [tagged, placedRead] = [tags.as('readonly'), placed.as('readonly')];
  const plan = root.createUniform(Plan);
  /** Whether the plan's faces come from columns' records. */
  let walking = false;
  /** The plan the GPU builds the ghost from, if any. */
  let planned: Plan | undefined;
  /** The fill's sheets the CPU lays: each face's cell, and its direction, tone and outlined sides packed in `w`; those laid, and those sent. */
  const laid = new Float32Array(FACES * 4);
  let count = 0;
  let shown = 0;
  const face = (x: number, y: number, z: number, direction: number, tone: number, edges: number) => {
    if (count >= FACES) return;
    laid.set([x, y, z, direction | (tone << 3) | (edges << 6)], count++ * 4);
  };
  /** The place of the brick each slot of the mirror holds. */
  const sent = new Float64Array(SLOTS).fill(Number.NaN);
  const bits = new Uint32Array(PLANE);

  /** Whether the volume holds a column. */
  const holds = (x: number, z: number) => {
    'use gpu';
    const corner = ground.origin();
    return x >= corner.x && z >= corner.z && x < corner.x + VOLUME && z < corner.z + VOLUME;
  };
  /** A cell's kind as `blocks.get` gives it: the volume's, the maps' land over and under it, air past it. */
  const kindAt = (cell: d.v3i) => {
    'use gpu';
    if (cell.y < 0) return d.i32(Kind.bedrock);
    if (cell.y >= CEILING || !holds(cell.x, cell.z)) return d.i32(Kind.air);
    const corner = ground.origin();
    if (cell.y < corner.y || cell.y >= corner.y + STOREYS) {
      if (cell.y < BEDROCK) return d.i32(Kind.bedrock);
      let land = d.i32(ground.top(cell.xz));
      if (land === NONE) land = corner.y;
      if (cell.y < land) return d.i32(Kind.stone);
      return d.i32(Kind.air);
    }
    return d.i32(ground.voxel(cell - corner));
  };
  /** Whether a cell is solid as the brushes' `Land.solid` says: in the volume its cell's, past it under the maps' land: 1 or 0. */
  const solidAt = (cell: d.v3i) => {
    'use gpu';
    if (holds(cell.x, cell.z)) {
      if (kindAt(cell) !== Kind.air) return d.i32(1);
      return d.i32(0);
    }
    if (cell.y < d.i32(ground.top(cell.xz))) return d.i32(1);
    return d.i32(0);
  };
  /** A cell's kind as the column brushes read it: the volume's, else the maps' top's, soil where they hold none. */
  const kindOf = (cell: d.v3i) => {
    'use gpu';
    if (holds(cell.x, cell.z)) return kindAt(cell);
    const surface = d.i32(ground.surface(cell.xz));
    if (surface < 0) return d.i32(Kind.soil);
    return surface;
  };
  /** Whether a wood cell of the volume grew there, which a column's top lies under: no edit's rule decided its wood. */
  const grownAt = (kind: number, cell: d.v3i) => {
    'use gpu';
    if (!woody(kind)) return false;
    const brick = d.vec3i(cell.x >> 4, cell.y >> 4, cell.z >> 4);
    const slot = (brick.x & (BRICKS - 1)) + BRICKS * ((brick.z & (BRICKS - 1)) + BRICKS * (brick.y & (LAYERS - 1)));
    const tag = tagged.$[slot];
    if (tag.x !== brick.x || tag.y !== brick.y || tag.z !== brick.z || tag.w === 0) return true;
    const bit = d.u32((cell.x & 15) + SIDE * ((cell.z & 15) + SIDE * (cell.y & 15)));
    return ((placedRead.$[d.u32(slot) * PLANE + (bit >>> 5)] >>> (bit & 31)) & 1) === 0;
  };
  /** A column's top as `blocks.settled` finds it from its search, where it lies at the volume's top or under its floor. */
  const settled = (xz: d.v2i, found: number) => {
    'use gpu';
    const floor = ground.origin().y;
    const land = d.i32(ground.top(xz));
    if (found === floor + STOREYS) {
      if (land === NONE) return found;
      return std.max(found, land);
    }
    if (found < 0) {
      if (land === NONE) return floor;
      return std.min(land, floor);
    }
    return found;
  };
  /**
   * The top of a column's stretch by height `y`, as `blocks.groundNear` finds it under trees the
   * land grew; past the volume the maps' top, `NONE` where they hold none.
   */
  const topAt = (xz: d.v2i, y: number) => {
    'use gpu';
    if (!holds(xz.x, xz.y)) return d.i32(ground.top(xz));
    const corner = ground.origin();
    let top = d.i32(-1);
    let over = d.i32(-1);
    for (let cy = corner.y + STOREYS - 1; cy >= corner.y; cy--) {
      const cell = d.vec3i(xz.x, cy, xz.y);
      const kind = d.i32(ground.voxel(cell - corner));
      if (kind === Kind.air || grownAt(kind, cell)) {
        if (top >= 0) over = top;
        top = -1;
        continue;
      }
      if (top < 0) top = cy + 1;
      if (cy <= y) return settled(xz, top);
    }
    if (top >= 0) return settled(xz, top);
    return settled(xz, over);
  };

  /** The world cell at `u, k, v` of the plan's frame, as `brushes.cellIn` places it. */
  const cellIn = (place: d.v3i) => {
    'use gpu';
    const frame = plan.$.frame;
    let along = place.y;
    if (frame.y < 0) along = -place.y - 1;
    return AXES.$[frame.x] * along + AXES.$[frame.z] * place.x + AXES.$[frame.w] * place.z;
  };
  /** A step in the world as a step in the plan's frame, `u, k, v`. */
  const framed = (step: d.v3i) => {
    'use gpu';
    const frame = plan.$.frame;
    return d.vec3i(std.dot(step, AXES.$[frame.z]), std.dot(step, AXES.$[frame.x]) * frame.y, std.dot(step, AXES.$[frame.w]));
  };

  /**
   * A column as a stroke first meets it by height `k`, as `brushes.meet` does: up, the top of its
   * stretch by `k`; in another frame the face along the row from `k`, out of the land or in to it,
   * as far as `WALK`; with the kinds of its top and of what lies under it.
   */
  const meet = (u: number, v: number, k: number) => {
    'use gpu';
    const found = Column({ height: 0, met: 0, cells: 0, kinds: 0, after: 0, goal: 0, sheet: -1 });
    let height = d.i32(k);
    if (plan.$.frame.x === 1 && plan.$.frame.y > 0) {
      height = topAt(d.vec2i(u, v), k);
      if (height === NONE) return found;
    } else {
      if (solidAt(cellIn(d.vec3i(u, height, v))) === 1) {
        while (height < k + WALK && solidAt(cellIn(d.vec3i(u, height, v))) === 1) height++;
      } else {
        while (height > k - WALK && solidAt(cellIn(d.vec3i(u, height - 1, v))) === 0) height--;
      }
      if (solidAt(cellIn(d.vec3i(u, height, v))) === 1 || solidAt(cellIn(d.vec3i(u, height - 1, v))) === 0) return found;
    }
    const top = kindOf(cellIn(d.vec3i(u, height - 1, v)));
    const under = kindOf(cellIn(d.vec3i(u, height - 2, v)));
    let shown = top;
    if (top === Kind.air) shown = Kind.soil;
    let body = under;
    if (under === Kind.air) body = top;
    found.height = height * UNIT;
    found.met = height;
    found.cells = height;
    found.kinds = d.u32(shown) | (d.u32(body) << 8) | MET;
    return found;
  };

  /** The place of the column `u, v` in the columns of tick `tick`'s square, or -1 outside it. */
  const columnIn = (tick: number, u: number, v: number) => {
    'use gpu';
    const square = plan.$.steps[tick].columns;
    const at = d.vec2i(u, v) - square.xy;
    if (at.x < 0 || at.y < 0 || at.x >= square.z || at.y >= square.z) return d.i32(-1);
    return tick * COLUMNS + at.x + square.z * at.y;
  };

  /**
   * The column `u, v` as tick `tick` meets it, by height `k`: as the sequence's last tick before it
   * that met it left it, else as the held stroke met it, else met now.
   */
  const metAt = (tick: number, u: number, v: number, k: number) => {
    'use gpu';
    for (let before = tick - 1; before >= 0; before--) {
      const at = columnIn(before, u, v);
      if (at >= 0) {
        const was = met.$[at];
        return Column({ height: was.after, met: was.met, cells: was.goal, kinds: was.kinds & CARRIED, after: was.after, goal: was.goal, sheet: -1 });
      }
    }
    let found = Column({ height: 0, met: 0, cells: 0, kinds: 0, after: 0, goal: 0, sheet: -1 });
    const known = knownRead.$[(u & (KNOWN - 1)) + KNOWN * (v & (KNOWN - 1))];
    if (plan.$.stroke !== 0 && known.u === u && known.v === v && known.stroke === plan.$.stroke) {
      found.height = known.height;
      found.met = known.met;
      found.cells = known.cells;
      found.kinds = known.kinds;
    } else found = meet(u, v, k);
    found.after = found.height;
    found.goal = found.cells;
    return found;
  };

  /** The tick of the sequence a pass works on. */
  const tickOf = () => {
    'use gpu';
    return d.i32(Index.$.index);
  };

  /** Meets each column of the tick's square. */
  const meetPass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const tick = tickOf();
      const step = plan.$.steps[tick];
      const side = step.columns.z;
      if (d.i32(id.x) >= side || d.i32(id.y) >= side) return;
      const u = step.columns.x + d.i32(id.x);
      const v = step.columns.y + d.i32(id.y);
      const centre = step.centre;
      met.$[columnIn(tick, u, v)] = std.copy(metAt(tick, u, v, centre.y));
    }),
  });

  /** The awake tiles' indices under a workgroup's columns, which span two tiles each way at most, -1 for none. */
  const awake = tgpu.workgroupVar(d.arrayOf(d.atomic(d.i32), 4));
  /**
   * The space a stream at height `y` pours into over a column: in the water's window, else in the
   * awake tile the workgroup found under it. Past the window a pour wakes the tile it reaches and
   * lays its water from the maps, so before then it lands on the maps' top.
   */
  const spaceOf = (xz: d.v2i, y: number, tile: number) => {
    'use gpu';
    const space = ground.space(xz, y);
    if (space.z > -2) return space;
    const index = std.atomicLoad(awake.$[tile]);
    if (index >= 0) {
      const far = ground.farSpace(d.u32(index), xz, y);
      if (far.z > -2) return far;
    }
    const top = ground.top(xz);
    if (top === NONE || d.f32(top) > y) return d.vec3f(0, 0, -1);
    return d.vec3f(d.f32(top), 0, 0);
  };
  /**
   * Finds the water brush's sheet over each column of its square, on the space its stream pours
   * into, apart from the land the meet reads: the water's spaces take a stage's storage buffers.
   */
  const spacePass = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [8, 8],
      in: { id: d.builtin.globalInvocationId, wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
    })(({ id, wid, lid }) => {
      'use gpu';
      const step = plan.$.steps[0];
      const side = step.columns.z;
      const least = std.bitShiftRight(step.columns.xy + d.vec2i(wid.xy * 8), d.vec2u(SIDE_SHIFT));
      if (lid < 4) std.atomicStore(awake.$[lid], -1);
      std.workgroupBarrier();
      for (let index = lid; index < ground.tiles; index += 64) {
        const tile = ground.tileOf(index);
        const at = tile.xy - least;
        if (tile.z !== 0 && std.all(std.ge(at, d.vec2i())) && std.all(std.lt(at, d.vec2i(2)))) std.atomicStore(awake.$[at.x + 2 * at.y], d.i32(index));
      }
      std.workgroupBarrier();
      if (d.i32(id.x) >= side || d.i32(id.y) >= side) return;
      const u = step.columns.x + d.i32(id.x);
      const v = step.columns.y + d.i32(id.y);
      const centre = step.centre;
      const tile = std.bitShiftRight(d.vec2i(u, v), d.vec2u(SIDE_SHIFT)) - least;
      // The stream pours at the open cell's middle, as `stream` gives it its `y`
      met.$[columnIn(0, u, v)].sheet = d.f32(sheet(u - centre.x, v - centre.z, plan.$.reach2, spaceOf(d.vec2i(u, v), d.f32(centre.y) + 0.5, d.u32(tile.x + 2 * tile.y)), plan.$.inverse));
    }),
  });

  /** Marks the met columns of the tick's square it reaches: within a cell more than the radius of its centre column's met height. */
  const reachPass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const tick = tickOf();
      const step = plan.$.steps[tick];
      const side = step.columns.z;
      if (d.i32(id.x) >= side || d.i32(id.y) >= side) return;
      const at = tick * COLUMNS + d.i32(id.x) + side * d.i32(id.y);
      const column = met.$[at];
      if ((column.kinds & MET) === 0) return;
      const middle = met.$[columnIn(tick, step.centre.x, step.centre.z)];
      if ((middle.kinds & MET) === 0 || reaches(d.f32(column.met), d.f32(middle.met), plan.$.radius) === 1) met.$[at].kinds = column.kinds | REACHED;
    }),
  });

  /** Finds where the tick moves each column under its ring it reaches, all judged before any moves. */
  const goalPass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const reach = plan.$.reach;
      if (d.i32(id.x) > 2 * reach || d.i32(id.y) > 2 * reach) return;
      const tick = tickOf();
      const step = plan.$.steps[tick];
      const du = d.i32(id.x) - reach;
      const dv = d.i32(id.y) - reach;
      const centre = step.centre;
      const at = columnIn(tick, centre.x + du, centre.z + dv);
      const column = met.$[at];
      const part = share(du, dv, plan.$.ring);
      if (part <= 0 || (column.kinds & REACHED) === 0) return;
      let goal = d.i32(0);
      if (plan.$.tool === Tool.raise) goal = raised(column.height, part, step.step, ditherAt(centre.x + du, step.applied, centre.z + dv), plan.$.inverse);
      else {
        // The mean of the reached columns' tops over the square about the column, summed from its own
        // top: a wall's tops are world places, whose sum over the square would overflow far out
        const near = plan.$.near;
        let sum = d.i32(0);
        let count = d.i32(0);
        for (let j = -near; j <= near; j++) {
          for (let i = -near; i <= near; i++) {
            const beside = met.$[columnIn(tick, centre.x + du + i, centre.z + dv + j)];
            if ((beside.kinds & REACHED) !== 0) {
              sum += beside.height - column.height;
              count += 1;
            }
          }
        }
        const noise = d.i32(noiseAt(d.u32(centre.x + du), d.u32(step.applied), d.u32(centre.z + dv)));
        goal = smoothed(column.height, column.height + meanOf(sum, count), part, plan.$.rate, noise, plan.$.inverse);
      }
      const after = spanned(goal, column.met, plan.$.frame.x, plan.$.frame.y);
      met.$[at].after = after;
      met.$[at].goal = cellsOf(after);
      met.$[at].kinds = column.kinds | CHANGED;
    }),
  });

  /** The last tick of the sequence whose square holds the column `u, v`, or -1 for none. */
  const lastWith = (u: number, v: number) => {
    'use gpu';
    for (let tick = d.i32(plan.$.count) - 1; tick >= 0; tick--) if (columnIn(tick, u, v) >= 0) return tick;
    return d.i32(-1);
  };

  /** The column `u, v` as the sequence leaves it, unchanged where no tick's square holds it or the brush is the sphere. */
  const columnOf = (u: number, v: number) => {
    'use gpu';
    let tick = d.i32(-1);
    if (plan.$.tool !== Tool.sphere) tick = lastWith(u, v);
    if (tick < 0) return Column({ height: 0, met: 0, cells: 0, kinds: 0, after: 0, goal: 0, sheet: -1 });
    return std.copy(met.$[columnIn(tick, u, v)]);
  };
  /**
   * What a column brush's sequence makes of the cell at `u, k, v`, at world height `y`, its
   * column's top and body of the kinds `kinds` packs: what the last tick that changes it makes of
   * it, as the ticks go in one after another. So a column lowered and raised again fills the cells
   * its lowering emptied or topped, a cave's among them, and one raised and lowered again empties
   * those its raise filled.
   */
  const columnBecomes = (place: d.v3i, y: number, kinds: number, clear: number) => {
    'use gpu';
    for (let tick = d.i32(plan.$.count) - 1; tick >= 0; tick--) {
      const at = columnIn(tick, place.x, place.z);
      if (at < 0) continue;
      const column = met.$[at];
      const becomes = columnCell(place.y, y, column.cells, column.goal, d.i32(kinds & 0xff), d.i32((kinds >>> 8) & 0xff), clear);
      if (becomes !== LEAVE) return becomes;
    }
    return d.i32(LEAVE);
  };
  /** The tone the plan gives the cell at `u, k, v` of the column `column` holds: what its brush's rule makes of it over the sequence, against what it holds. */
  const toneIn = (place: d.v3i, column: ColumnOf) => {
    'use gpu';
    const cell = cellIn(place);
    const low = plan.$.low;
    const high = plan.$.high;
    const clear = held(cell.x, cell.y, cell.z, low.x, low.y, low.z, high.x, high.y, high.z);
    let becomes = d.i32(LEAVE);
    if (plan.$.tool === Tool.sphere) {
      for (let tick = d.u32(0); tick < plan.$.count; tick++) {
        const at = place - plan.$.steps[tick].centre;
        const ball = sphere(at.x, at.y, at.z, cell.y, plan.$.reach2, plan.$.inverse, plan.$.kind, clear);
        if (ball !== LEAVE) becomes = ball;
      }
    } else {
      if ((column.kinds & CHANGED) === 0) return d.u32(0);
      becomes = columnBecomes(place, cell.y, column.kinds, clear);
      // A column brush lays its kinds over a tree's cells as over air: they show added
      const was = kindAt(cell);
      if (becomes !== LEAVE && becomes !== Kind.air && becomes !== was && woody(was)) return d.u32(Tone.add);
    }
    return d.u32(toneOf(becomes, solidAt(cell)));
  };
  /** The tone the plan gives the cell at `u, k, v`. */
  const toneAt = (place: d.v3i) => {
    'use gpu';
    return toneIn(place, columnOf(place.x, place.z));
  };

  /**
   * The face of the cell at `u, k, v`, of the tone `tone`, towards `direction` as the CPU laid it,
   * or 0 where it shows none: its direction, tone and outlined sides packed, a side outlined where the face beside it
   * does not go on. A cell shows a face where its neighbour has another tone, but a cell added
   * none against land that stays, which would show through it.
   */
  const faceWith = (place: d.v3i, direction: number, tone: number) => {
    'use gpu';
    const out = framed(STEPPED.$[direction]);
    const facing = toneAt(place + out);
    if (facing === tone) return d.u32(0);
    if (tone === Tone.add && facing === 0 && solidAt(cellIn(place) + STEPPED.$[direction]) === 1) return d.u32(0);
    const axis = direction >>> 1;
    const against = direction & 1;
    const sideA = framed(AXES.$[(axis + 1 + against) % 3]);
    const sideB = framed(AXES.$[(axis + 2 - against) % 3]);
    let edges = d.u32(0);
    if (toneAt(place - sideA) !== tone || toneAt(place - sideA + out) === tone) edges = edges | 1;
    if (toneAt(place + sideA) !== tone || toneAt(place + sideA + out) === tone) edges = edges | 2;
    if (toneAt(place - sideB) !== tone || toneAt(place - sideB + out) === tone) edges = edges | 4;
    if (toneAt(place + sideB) !== tone || toneAt(place + sideB + out) === tone) edges = edges | 8;
    return direction | (tone << 3) | (edges << 6);
  };
  /** `faceWith` for a cell of any tone. */
  const faceAt = (place: d.v3i, direction: number) => {
    'use gpu';
    const tone = toneAt(place);
    if (tone === 0) return d.u32(0);
    return faceWith(place, direction, tone);
  };

  /** The cells of each of a column's 128 blocks, from `k0` to `k1`: a cell each up to 128, else its cells split as evenly as whole cells go. */
  const blockOf = (k0: number, k1: number) => {
    'use gpu';
    return std.max(std.intdiv(k1 - k0 + 127, 128), 1);
  };
  /** Whether the block `at` of the record `record` holds a cell that shows a face across its column, bit 0, or along it, bit 1. */
  const shownIn = (record: number, at: number) => {
    'use gpu';
    return (maskRead.$[d.u32(record * MASK + (at >> 4))] >>> d.u32((at & 15) * 2)) & 3;
  };
  /** Appends a column's record: its place `u, v` and the cells from `k0` to `k1` its faces lie on. */
  const recordOf = (u: number, v: number, k0: number, k1: number) => {
    'use gpu';
    const slot = std.atomicAdd(boxed.$.instanceCount, 1);
    if (slot < RECORDS) recorded.$[slot] = d.vec4f(d.f32(u), d.f32(v), d.f32(k0), d.f32(k1));
  };

  /** A record's mask as its workgroup gathers it, a block's two bits at a time; its faces, how many it found and where they go in the list. */
  const gathered = tgpu.workgroupVar(d.arrayOf(d.atomic(d.u32), MASK));
  const stash = tgpu.workgroupVar(d.arrayOf(d.vec4f, STASH));
  const found = tgpu.workgroupVar(d.atomic(d.u32));
  const listed = tgpu.workgroupVar(d.u32);
  /**
   * Finds each record's faces, a workgroup a record and a thread a block of its cells, and lists
   * them where the list has room for them all; else its mask, whether a cell of each block shows a
   * face across the column and along it, which the walk draws it by.
   */
  const facePass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [128], in: { group: d.builtin.workgroupId, at: d.builtin.localInvocationIndex } })(({ group, at }) => {
      'use gpu';
      if (at < MASK) std.atomicStore(gathered.$[at], 0);
      if (at === 0) std.atomicStore(found.$, 0);
      std.workgroupBarrier();
      const slot = group.x;
      const kept = slot < std.min(std.atomicLoad(boxed.$.instanceCount), RECORDS);
      if (kept) {
        // Read through the binding the pass writes by, as a pass may not bind one buffer two ways
        const record = recorded.$[slot];
        const u = d.i32(record.x);
        const v = d.i32(record.y);
        const k0 = d.i32(record.z);
        const k1 = d.i32(record.w);
        const column = columnOf(u, v);
        const block = blockOf(k0, k1);
        let shows = d.u32(0);
        for (let k = k0 + d.i32(at) * block; k < std.min(k0 + (d.i32(at) + 1) * block, k1); k++) {
          const place = d.vec3i(u, k, v);
          const tone = toneIn(place, column);
          if (tone === 0) continue;
          for (let direction = d.u32(0); direction < 6; direction++) {
            const code = faceWith(place, direction, tone);
            if (code === 0) continue;
            shows = shows | std.select(d.u32(1), 2, direction >>> 1 === d.u32(plan.$.frame.x));
            const n = std.atomicAdd(found.$, 1);
            if (n < STASH) stash.$[n] = d.vec4f(d.vec3f(cellIn(place)), d.f32(code));
          }
        }
        if (shows !== 0) std.atomicOr(gathered.$[at >>> 4], shows << ((at & 15) * 2));
      }
      std.workgroupBarrier();
      const many = std.atomicLoad(found.$);
      if (at === 0) {
        // The faces go in the list where they all fit, else the column is walked. A workgroup takes
        // its room only where it fits, never more to give back, so the list's count is always the
        // faces written: a room taken and given back would let another's land past the count
        listed.$ = FACES;
        if (many <= STASH) {
          let start = std.atomicLoad(counted.$.instanceCount);
          while (start + many <= room) {
            const taken = std.atomicCompareExchangeWeak(counted.$.instanceCount, start, start + many);
            if (taken.exchanged) {
              listed.$ = start;
              break;
            }
            start = taken.old_value;
          }
        }
      }
      std.workgroupBarrier();
      if (!kept) return;
      const start = listed.$;
      if (start < FACES) {
        for (let n = at; n < many; n += 128) written.$[start + n] = d.vec4f(stash.$[n]);
        if (at === 0) recorded.$[slot].w = recorded.$[slot].z;
      } else if (at < MASK) masked.$[slot * MASK + at] = std.atomicLoad(gathered.$[at]);
    }),
  });

  /**
   * Appends a record for each column the sphere's balls cross, a thread a column of the square
   * about each tick's ball, the squares one after another along `z`: by the first ball over it,
   * from the lowest cell of the balls in it to the highest.
   */
  const ballPass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const reach = plan.$.reach;
      const tick = d.i32(id.z);
      if (tick >= d.i32(plan.$.count) || d.i32(id.x) > 2 * reach || d.i32(id.y) > 2 * reach) return;
      const u = plan.$.steps[tick].centre.x - reach + d.i32(id.x);
      const v = plan.$.steps[tick].centre.z - reach + d.i32(id.y);
      let low = -NONE;
      let high = d.i32(NONE);
      for (let each = 0; each < d.i32(plan.$.count); each++) {
        const centre = plan.$.steps[each].centre;
        const rest = plan.$.reach2 - (u - centre.x) * (u - centre.x) - (v - centre.z) * (v - centre.z);
        if (rest < 0) {
          if (each === tick) return;
          continue;
        }
        if (each < tick) return;
        // The ball's half height over the column, its square no more than the rest
        let half = d.i32(std.sqrt(d.f32(rest)));
        while ((half + 1) * (half + 1) <= rest) half++;
        while (half * half > rest) half--;
        low = std.min(low, centre.y - half);
        high = std.max(high, centre.y + half + 1);
      }
      recordOf(u, v, low, high);
    }),
  });

  /**
   * Appends a record for each column a column brush changes, a thread a column of the tick's
   * square, over the cells any of the sequence's ticks changes, from a cell under the lowest top
   * the column passes to the highest; a column a later tick's square holds is that tick's.
   */
  const columnPass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const tick = tickOf();
      const square = plan.$.steps[tick].columns;
      if (d.i32(id.x) >= square.z || d.i32(id.y) >= square.z) return;
      const u = square.x + d.i32(id.x);
      const v = square.y + d.i32(id.y);
      if (lastWith(u, v) !== tick) return;
      if ((met.$[columnIn(tick, u, v)].kinds & CHANGED) === 0) return;
      let low = d.i32(-NONE);
      let high = d.i32(NONE);
      for (let each = 0; each <= tick; each++) {
        const at = columnIn(each, u, v);
        if (at < 0) continue;
        const column = met.$[at];
        if (column.goal === column.cells) continue;
        low = std.min(low, std.min(column.cells, column.goal) - 1);
        high = std.max(high, std.max(column.cells, column.goal));
      }
      if (low < high) recordOf(u, v, low, high);
    }),
  });

  /** Where `expandPass` lists the faces of the columns' records, and how many it found. */
  const Expanded = tgpu.bindGroupLayout({ faces: { storage: d.arrayOf(d.vec4f), access: 'mutable' }, found: { storage: d.atomic(d.u32), access: 'mutable' } });
  /** Lists the faces of each column's record the walk draws, a thread a record, as many as the list holds: for tests, never a frame. */
  const expandPass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [64], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      if (id.x >= std.min(std.atomicLoad(boxed.$.instanceCount), RECORDS)) return;
      const record = recordRead.$[id.x];
      const k0 = d.i32(record.z);
      const k1 = d.i32(record.w);
      const block = blockOf(k0, k1);
      for (let k = k0; k < k1; k++) {
        // As a ray does, it passes by the blocks the record shows no face in, across the column or along it
        const shown = shownIn(d.i32(id.x), std.intdiv(k - k0, block));
        const place = d.vec3i(d.i32(record.x), k, d.i32(record.y));
        for (let direction = d.u32(0); direction < 6; direction++) {
          if ((shown & std.select(d.u32(1), 2, direction >>> 1 === d.u32(plan.$.frame.x))) === 0) continue;
          const code = faceAt(place, direction);
          if (code === 0) continue;
          const slot = std.atomicAdd(Expanded.$.found, 1);
          if (slot < Expanded.$.faces.length) Expanded.$.faces[slot] = d.vec4f(d.vec3f(cellIn(place)), d.f32(code));
        }
      }
    }),
  });

  /** A face's colour, premultiplied: its tone's fill, outlined dark and light along the outlined sides of `edges`, by where along its sides `across` it lies and its pixels' `width` there. */
  const lookOf = (across: d.v2f, width: d.v2f, edges: d.v4f, tone: number) => {
    'use gpu';
    // Pixels to each outlined side, the others far off
    const apart = d.vec4f(across.x / width.x, (1 - across.x) / width.x, across.y / width.y, (1 - across.y) / width.y) + (1 - edges) * 1e4;
    const near = std.min(std.min(apart.x, apart.y), std.min(apart.z, apart.w));
    const dark = 1 - std.smoothstep(1.2, 2.2, near);
    const light = 1 - std.smoothstep(2.6, 4.2, near);
    const look = LOOKS.$[tone];
    const alpha = std.max(look.w, std.max(light * 0.85, dark * 0.9));
    return d.vec4f(std.mix(look.xyz, d.vec3f(0.03), dark) * alpha, alpha);
  };
  /** A face's outlined sides, a 1 each. */
  const edgesOf = (edges: number) => {
    'use gpu';
    return d.vec4f(d.f32(edges & 1), d.f32((edges >>> 1) & 1), d.f32((edges >>> 2) & 1), d.f32((edges >>> 3) & 1));
  };
  /**
   * The colour of the face `code` of the cell at `u, k, v` where the eye's ray `ray` meets it at
   * `t`, `ddx` and `ddy` the ray's change to the next pixels: where along its sides it lies, and
   * how far a pixel moves along them, from how the point on the face's plane moves with the ray.
   * Land's faces lie on their planes, as the list draws them.
   */
  const shadeOf = (code: number, place: d.v3i, t: number, ray: d.v3f, ddx: d.v3f, ddy: d.v3f) => {
    'use gpu';
    const direction = code & 7;
    const along = sidesOf(direction);
    const normal = d.vec3f(AXES.$[direction >>> 1]);
    const sideA = d.vec3f(AXES.$[along.x]);
    const sideB = d.vec3f(AXES.$[along.y]);
    // A ray along the face's plane moves along it as far as a pixel's change goes, never past
    const toward = std.dot(ray, normal);
    const facing = std.select(std.min(toward, -1e-6), std.max(toward, 1e-6), toward >= 0);
    const dx = (ddx - ray * (std.dot(ddx, normal) / facing)) * t;
    const dy = (ddy - ray * (std.dot(ddy, normal) / facing)) * t;
    const off = cameras.current.$.position + ray * t - d.vec3f(cellIn(place));
    const width = d.vec2f(std.abs(std.dot(dx, sideA)) + std.abs(std.dot(dy, sideA)), std.abs(std.dot(dx, sideB)) + std.abs(std.dot(dy, sideB)));
    return lookOf(d.vec2f(std.dot(off, sideA), std.dot(off, sideB)), std.max(width, d.vec2f(1e-5)), edgesOf(code >>> 6), (code >>> 3) & 7);
  };

  /**
   * What the eye sees of a column's record along its ray to `world`, on the far side of the
   * column's box from it, `ddx` and `ddy` how `world` moves to the next pixels: the faces of the
   * column's cells it meets, nearest first, each over those behind it. A ray meets the face it
   * enters the column by, then one at each cell it crosses into along the column whose tone is
   * not the one before; the faces it leaves by turn away from it, and the column beside shows them.
   */
  const walked = (world: d.v3f, index: number, ddx: d.v3f, ddy: d.v3f) => {
    'use gpu';
    const record = recordRead.$[d.u32(index + 0.5)];
    const u = d.i32(record.x);
    const v = d.i32(record.y);
    const k0 = d.i32(record.z);
    const k1 = d.i32(record.w);
    const frame = plan.$.frame;
    const eye = cameras.current.$.position;
    const ray = world - eye;
    const up = d.vec3f(AXES.$[frame.x]) * d.f32(frame.y);
    const across = d.vec3f(AXES.$[frame.z]);
    const onward = d.vec3f(AXES.$[frame.w]);
    // The ray in the plan's frame, `u, k, v`, from the column's least corner
    const from = d.vec3f(std.dot(eye, across), std.dot(eye, up), std.dot(eye, onward)) - d.vec3f(d.f32(u), d.f32(k0), d.f32(v));
    const way = d.vec3f(std.dot(ray, across), std.dot(ray, up), std.dot(ray, onward));
    const safe = std.select(way, d.vec3f(1e-9), std.lt(std.abs(way), d.vec3f(1e-9)));
    const t0 = (d.vec3f() - from) / safe;
    const t1 = (d.vec3f(1, d.f32(k1 - k0), 1) - from) / safe;
    const near = std.min(t0, t1);
    const far = std.max(t0, t1);
    const enter = std.max(near.x, std.max(near.y, near.z));
    const leave = std.min(far.x, std.min(far.y, far.z));
    let seen = d.vec4f();
    if (leave <= std.max(enter, 0)) return seen;
    const start = std.max(enter, 0);
    const last = k1 - k0 - 1;
    const at = d.i32(index + 0.5);
    const block = blockOf(k0, k1);
    let k = std.clamp(d.i32(std.floor(from.y + way.y * start)), 0, last);
    // Each face the ray meets is the one of its cell turned towards the eye: across the column
    // where it enters by a side, else along it
    const ends = d.u32(2 * frame.x + std.select(d.i32(0), 1, way.y * d.f32(frame.y) > 0));
    let entry = ends;
    if (near.x >= enter) entry = d.u32(2 * frame.z + std.select(d.i32(0), 1, way.x > 0));
    else if (near.z >= enter) entry = d.u32(2 * frame.w + std.select(d.i32(0), 1, way.z > 0));
    else if (enter >= 0) k = std.select(last, d.i32(0), way.y > 0);
    if (enter >= 0 && (shownIn(at, std.intdiv(k, block)) & std.select(d.u32(1), 2, entry === ends)) !== 0) {
      const code = faceAt(d.vec3i(u, k0 + k, v), entry);
      if (code !== 0) seen = shadeOf(code, d.vec3i(u, k0 + k, v), start, ray, ddx, ddy);
    }
    if (std.abs(way.y) < 1e-9) return seen;
    const step = std.select(d.i32(-1), 1, way.y > 0);
    // Into each cell along the column while the ray is in it, past a block that shows no face at once
    for (let n = 0; n < last + 33 && seen.w < 0.99; n++) {
      const next = k + step;
      if (next < 0 || next > last) break;
      if ((d.f32(next + std.select(d.i32(1), 0, step > 0)) - from.y) / way.y >= leave) break;
      const into = std.intdiv(next, block);
      if ((shownIn(at, into) & 2) === 0) {
        k = std.select(into * block, std.min(into * block + block - 1, last), step > 0);
        continue;
      }
      const code = faceAt(d.vec3i(u, k0 + next, v), ends);
      if (code !== 0) seen += shadeOf(code, d.vec3i(u, k0 + next, v), (d.f32(next + std.select(d.i32(1), 0, step > 0)) - from.y) / way.y, ray, ddx, ddy) * (1 - seen.w);
      k = next;
    }
    return seen;
  };

  /** The water brush's sheet over a column of its square, -1 for none. */
  const sheetAt = (u: number, v: number) => {
    'use gpu';
    const at = columnIn(0, u, v);
    if (at < 0) return d.f32(-1);
    return met.$[at].sheet;
  };
  /**
   * Appends a sheet over each column the water brush pours on or drains, outlined where the column
   * beside holds none at that height: a top and, for the eye under it, a bottom.
   */
  const sheetPass = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [8, 8], in: { id: d.builtin.globalInvocationId } })(({ id }) => {
      'use gpu';
      const square = plan.$.steps[0].columns;
      if (d.i32(id.x) >= square.z || d.i32(id.y) >= square.z) return;
      const u = square.x + d.i32(id.x);
      const v = square.y + d.i32(id.y);
      const height = sheetAt(u, v);
      if (height < 0) return;
      let edges = d.u32(0);
      // A top's sides run along z, then x
      for (let n = 0; n < 4; n++) {
        const way = d.vec2i(std.select(0, 1, n >= 2), std.select(1, 0, n >= 2)) * std.select(-1, 1, (n & 1) === 1);
        const beside = sheetAt(u + way.x, v + way.y);
        if (beside < 0 || std.abs(beside - height) > 0.01) edges = edges | (d.u32(1) << d.u32(n));
      }
      let tone = d.u32(Tone.water);
      if (plan.$.inverse === 1) tone = Tone.drain;
      const slot = std.atomicAdd(counted.$.instanceCount, 2);
      if (slot + 1 < FACES) {
        written.$[slot] = d.vec4f(d.f32(u), height - 1, d.f32(v), d.f32(2 | (tone << 3) | (edges << 6)));
        // The bottom's sides run along x, then z
        written.$[slot + 1] = d.vec4f(d.f32(u), height, d.f32(v), d.f32(3 | (tone << 3) | ((((edges & 3) << 2) | (edges >>> 2)) << 6)));
      }
    }),
  });

  /** The bricks the mirror follows, and the volume's least corner, as `mirror` last gave them. */
  let source: { bricks: Mirrored; corner: readonly number[] } | undefined;
  /** The revision of the bricks and the volume's least brick when the mirror last sent them. */
  const synced = { revision: -1, corner: [Number.NaN, Number.NaN, Number.NaN] };

  /** Sends each of the volume's bricks that changed since the mirror last sent them, or whose slot held another brick. */
  function sync({ bricks, corner }: { bricks: Mirrored; corner: readonly number[] }) {
    const [cx, cy, cz] = corner.map((along) => Math.floor(along / SIDE)) as [number, number, number];
    if (bricks.revision === synced.revision && cx === synced.corner[0] && cy === synced.corner[1] && cz === synced.corner[2]) return;
    for (let by = cy; by < cy + LAYERS; by++) {
      for (let bz = cz; bz < cz + BRICKS; bz++) {
        for (let bx = cx; bx < cx + BRICKS; bx++) {
          const slot = (bx & (BRICKS - 1)) + BRICKS * ((bz & (BRICKS - 1)) + BRICKS * (by & (LAYERS - 1)));
          const at = ((bx + 2 ** 15) * 2 ** 16 + bz + 2 ** 15) * 2 ** 8 + by;
          if (sent[slot] === at && bricks.changedAt(bx, by, bz) <= synced.revision) continue;
          sent[slot] = at;
          const brick = bricks.brick(bx, by, bz);
          tags.write(new Int32Array([bx, by, bz, brick ? 1 : 0]), { startOffset: slot * 16 });
          if (!brick) continue;
          // Each palette entry either decides the fate of grown wood, or leaves it alone.
          const { width, palette, words } = brick;
          const decides = (rule: number) => ((rule >>> 5) & LEAVE) !== LEAVE;
          const answers = palette.map(decides);
          if (width !== 16 && answers.every((answer) => answer === answers[0])) {
            bits.fill(answers[0] ? 0xffffffff : 0);
          } else if (width === 1) {
            if (answers[0]) for (let word = 0; word < PLANE; word++) bits[word] = ~words[word]!;
            else bits.set(words);
          } else if (width === 2) {
            const lookup = woodBits[answers.reduce((pattern, answer, index) => pattern | (Number(answer) << index), 0)]!;
            const pack = (word: number) => lookup[word & 255]! | (lookup[(word >>> 8) & 255]! << 4) |
              (lookup[(word >>> 16) & 255]! << 8) | (lookup[word >>> 24]! << 12);
            for (let word = 0; word < PLANE; word++) bits[word] = pack(words[word * 2]!) | (pack(words[word * 2 + 1]!) << 16);
          } else {
            bits.fill(0);
            const mask = (1 << width) - 1;
            for (let cell = 0; cell < SIDE ** 3; cell++) {
              const bit = cell * width;
              const index = (words[bit >>> 5]! >>> (bit & 31)) & mask;
              if (width === 16 ? decides(index) : answers[index]) bits[cell >>> 5]! |= 1 << (cell & 31);
            }
          }
          placed.write(bits, { startOffset: slot * PLANE * 4 });
        }
      }
    }
    synced.revision = bricks.revision;
    synced.corner = [cx, cy, cz];
  }

  /** Each row of `knowns` sent since the last upload: the least and greatest place along it. */
  const rows = new Map<number, [number, number]>();
  /** Puts the column `u, v` of the stroke `stroke` in its place in the CPU's copy of `knowns`. */
  function put(stroke: number, u: number, v: number, column: Met | null) {
    const [i, j] = [u & (KNOWN - 1), v & (KNOWN - 1)];
    const at = (i + KNOWN * j) * 8;
    sentI32[at] = column?.height ?? 0;
    sentI32[at + 1] = column?.met ?? 0;
    sentI32[at + 2] = column?.cells ?? 0;
    sentU32[at + 3] = column ? column.top | (column.body << 8) | MET : 0;
    [sentI32[at + 4], sentI32[at + 5], sentI32[at + 6]] = [u, v, stroke];
    const row = rows.get(j);
    if (row) [row[0], row[1]] = [Math.min(row[0], i), Math.max(row[1], i)];
    else rows.set(j, [i, i]);
  }
  /** The column the CPU's copy of `knowns` holds at `at`, as `know` heard it. */
  const sentColumn = (at: number): Met | null =>
    (sentU32[at + 3]! & MET) === 0 ? null : { u: sentI32[at + 4]!, v: sentI32[at + 5]!, height: sentI32[at]!, met: sentI32[at + 1]!, cells: sentI32[at + 2]!, top: sentU32[at + 3]! & 0xff, body: (sentU32[at + 3]! >>> 8) & 0xff };
  /** The stroke `know` last heard. */
  let sentStroke = 0;
  /** Uploads the rows of `knowns` put since the last upload. */
  function upload() {
    for (const [j, [i0, i1]] of rows) root.device.queue.writeBuffer(root.unwrap(knowns), (i0 + KNOWN * j) * 32, sending, (i0 + KNOWN * j) * 32, (i1 - i0 + 1) * 32);
    rows.clear();
  }
  /** The columns of the stroke `know` last heard that another of its columns took the place of, by place: `u, v` and the column. */
  const evicted = new Map<number, readonly [u: number, v: number, column: Met | null]>();

  return {
    /**
     * Keeps the GPU's copy of which wood the edits placed, for the bricks of the volume with its
     * least corner at `corner`, `x, y, z`: each frame a plan meets its columns up from their tops,
     * which is when the GPU reads it, it sends the bricks changed since the revision it last sent,
     * and those that came into the volume.
     */
    mirror(bricks: Mirrored, corner: readonly number[]) {
      if (source && source.bricks !== bricks) synced.revision = -1;
      source = { bricks, corner };
    },

    /**
     * Sends the columns of the held stroke `stroke`, a number from 1, that its ticks met or moved
     * since it last sent them, and the places `bare` where it found no land. A plan of that stroke
     * takes them rather than meeting them again.
     */
    know(stroke: number, columns: Iterable<Met>, bare: Iterable<readonly [u: number, v: number]>) {
      if (sentStroke !== stroke) evicted.clear();
      sentStroke = stroke;
      const send = (u: number, v: number, column: Met | null) => {
        const key = (u + 2 ** 20) * 2 ** 21 + v + 2 ** 20;
        if (evicted.size > 0) evicted.delete(key);
        const at = ((u & (KNOWN - 1)) + KNOWN * (v & (KNOWN - 1))) * 8;
        const [was, wasU, wasV] = [sentI32[at + 6], sentI32[at + 4]!, sentI32[at + 5]!];
        if (was === stroke && (wasU !== u || wasV !== v)) evicted.set((wasU + 2 ** 20) * 2 ** 21 + wasV + 2 ** 20, [wasU, wasV, sentColumn(at)]);
        put(stroke, u, v, column);
      };
      for (const [u, v] of bare) send(u, v, null);
      for (const column of columns) send(column.u, column.v, column);
      upload();
    },

    /**
     * Builds the ghost from `next` each frame from now on, or shows none with undefined; the fill's
     * sheets go.
     */
    plan(next: Plan | undefined) {
      if (!next && (planned || shown)) {
        draws.write(EMPTY);
        boxes.write(NO_BOXES);
      }
      planned = next;
      shown = 0;
      if (!next) return;
      plan.write(next);
      // A column of the stroke another took the place of goes back where a tick's square needs it
      if (evicted.size === 0 || next.stroke !== sentStroke) return;
      for (const [key, [u, v, column]] of [...evicted]) {
        const inside = next.steps.slice(0, next.count).some(({ columns: { x, y, z } }) => u >= x && v >= y && u < x + z && v < y + z);
        if (!inside) continue;
        evicted.delete(key);
        const at = ((u & (KNOWN - 1)) + KNOWN * (v & (KNOWN - 1))) * 8;
        const [wasU, wasV] = [sentI32[at + 4]!, sentI32[at + 5]!];
        evicted.set((wasU + 2 ** 20) * 2 ** 21 + wasV + 2 ** 20, [wasU, wasV, sentColumn(at)]);
        put(sentStroke, u, v, column);
      }
      upload();
    },

    /** How many faces of the fill's sheets show. */
    get count() {
      return shown;
    },
    /** Forgets the fill's sheets laid so far. */
    clear() {
      count = 0;
    },
    /**
     * Lays a sheet over each column of a fill's basins at its level, outlined where the column
     * beside holds none at that height: a top and, for the eye under it, a bottom.
     */
    *sheets(laid: ReadonlyMap<number, readonly [x: number, z: number, height: number]>, keyOf: (x: number, z: number) => number, tone: number) {
      let n = 0;
      for (const [x, z, height] of laid.values()) {
        if (++n % 256 === 0) yield;
        let edges = 0;
        // A top's sides run along z, then x
        [[0, 1], [1, 0]].forEach(([dx, dz], side) => {
          for (const [bit, sign] of [[0, -1], [1, 1]] as const) {
            const beside = laid.get(keyOf(x + sign * dx!, z + sign * dz!));
            if (!beside || Math.abs(beside[2] - height) > 0.01) edges |= 1 << (side * 2 + bit);
          }
        });
        face(x, height - 1, z, 2, tone, edges);
        // The bottom's sides run along x, then z
        face(x, height, z, 3, tone, ((edges & 3) << 2) | (edges >> 2));
      }
    },
    /** Sends the fill's sheets laid, which frames draw from then on in place of a plan's. */
    send() {
      planned = undefined;
      if (count > 0) root.device.queue.writeBuffer(root.unwrap(faces), 0, laid, 0, count * 4);
      shown = count;
      draws.write({ ...EMPTY, instanceCount: shown });
      boxes.write(NO_BOXES);
      walking = false;
    },

    /** Records the passes that build the ghost from its plan, if it has one. */
    record(target: Frame | TgpuCommandEncoder) {
      if (!planned) return;
      if (source && planned.tool !== Tool.sphere && planned.frame.x === 1 && planned.frame.y > 0) sync(source);
      walking = planned.tool !== Tool.water;
      draws.write(EMPTY);
      boxes.write(NO_BOXES);
      const encoder = frames.encoderOf(target);
      const pass = encoder.beginComputePass({ label: 'brush ghost' });
      const ring = Math.ceil((2 * planned.reach + 1) / 8);
      if (planned.tool === Tool.sphere) ballPass.with(pass).dispatchWorkgroups(ring, ring, planned.count);
      else if (planned.tool === Tool.water) {
        const side = Math.ceil(planned.steps[0]!.columns.z / 8);
        spacePass.with(pass).dispatchWorkgroups(side, side);
        sheetPass.with(pass).dispatchWorkgroups(side, side);
      } else {
        // Each tick moves the columns the one before it left
        for (let tick = 0; tick < planned.count; tick++) {
          const side = Math.ceil(planned.steps[tick]!.columns.z / 8);
          meetPass.with(indices[tick]!).with(pass).dispatchWorkgroups(side, side);
          reachPass.with(indices[tick]!).with(pass).dispatchWorkgroups(side, side);
          goalPass.with(indices[tick]!).with(pass).dispatchWorkgroups(ring, ring);
        }
        for (let tick = 0; tick < planned.count; tick++) {
          const side = Math.ceil(planned.steps[tick]!.columns.z / 8);
          columnPass.with(indices[tick]!).with(pass).dispatchWorkgroups(side, side);
        }
      }
      // A record a column of each tick's square about its ring at most
      if (walking) facePass.with(pass).dispatchWorkgroups(planned.count * (2 * planned.reach + 1) ** 2);
      pass.end();
    },

    /** How many faces the last frame listed, and how many columns' records it walks, read back: for tests and timing, never a frame. */
    async drawn() {
      const [listed, walked] = (await Promise.all([draws.read(), boxes.read()])) as { instanceCount: number }[];
      return { faces: listed!.instanceCount, walked: walked!.instanceCount };
    },
    /** Where the last frame's first tick moves each column it changes, in parts, read back: for tests, never a frame. */
    async goals() {
      const all = (await columns.read()) as { kinds: number; after: number }[];
      const square = planned?.steps[0]?.columns;
      if (!square) return [];
      return all.slice(0, square.z * square.z).flatMap(({ kinds, after }, at) => ((kinds & CHANGED) === 0 ? [] : [[square.x + (at % square.z), square.y + Math.floor(at / square.z), after] as const]));
    },
    /**
     * The faces the last frame drew, read back: those it listed and those of the columns' records it
     * walks. For tests and timing, never a frame. Faces or records past their lists' room would
     * throw, which no plan reaches.
     */
    async read() {
      const { faces: drawn, walked } = await this.drawn();
      if (drawn > FACES || walked > RECORDS) throw new Error(`the ghost has ${drawn} faces and ${walked} records, past the ${FACES} and ${RECORDS} its lists hold`);
      const list = ((await faces.read()) as d.v4f[]).slice(0, drawn).map(({ x, y, z, w }) => [x, y, z, w] as const);
      if (!walking || walked === 0) return list;
      // Counted into a list of one, then listed into a list of their number
      const found = root.createBuffer(d.atomic(d.u32)).$usage('storage');
      let listed = root.createBuffer(d.arrayOf(d.vec4f, 1)).$usage('storage');
      const expand = async () => {
        found.write(0);
        const encoder = root.createCommandEncoder();
        const pass = encoder.beginComputePass({ label: 'brush ghost faces' });
        expandPass.with(root.createBindGroup(Expanded, { faces: listed, found })).with(pass).dispatchWorkgroups(Math.ceil(walked / 64));
        pass.end();
        encoder.submit();
        return (await found.read()) as number;
      };
      const total = await expand();
      if (total > 1) {
        listed.destroy();
        listed = root.createBuffer(d.arrayOf(d.vec4f, total)).$usage('storage');
        await expand();
      }
      const all = ((await listed.read()) as d.v4f[]).slice(0, total);
      [found, listed].forEach((made) => made.destroy());
      return [...list, ...all.map(({ x, y, z, w }) => [x, y, z, w] as const)];
    },

    drawing: passes.drawing({
      label: 'brush ghost',
      Vertex: Face,
      at: (vertexIndex: number, instanceIndex: number) => {
        'use gpu';
        if (vertexIndex >= 6) {
          // A walked column's box, from the sixth vertex, each side wound from inside so the side away from the eye draws
          const record = recordRead.$[std.min(instanceIndex, RECORDS - 1)];
          const vertex = vertexIndex - 6;
          const direction = std.intdiv(vertex, d.u32(6));
          const across = cornerOf(5 - (vertex % 6));
          const along = sidesOf(direction);
          const unit = (d.vec3f(towards(direction)) + 1) * 0.5 * d.vec3f(AXES.$[direction >>> 1]) + d.vec3f(AXES.$[along.x]) * across.x + d.vec3f(AXES.$[along.y]) * across.y;
          const low = d.vec3f(cellIn(d.vec3i(d.i32(record.x), d.i32(record.z), d.i32(record.y))));
          const high = d.vec3f(cellIn(d.vec3i(d.i32(record.x), d.i32(record.w) - 1, d.i32(record.y))));
          const least = std.min(low, high) - 0.01;
          const world = least + unit * (std.max(low, high) + 1.01 - least);
          // A record whose faces the list holds, and one past the most the buffer holds, are left out
          const kept = std.select(d.f32(0), d.f32(1), instanceIndex < RECORDS && record.w > record.z);
          return Face({ position: cameras.current.$.viewProjection * d.vec4f(world, 1) * kept, across, edges: d.vec4f(), tone: 0, world, record: d.f32(instanceIndex) });
        }
        const record = read.$[std.min(instanceIndex, FACES - 1)];
        const code = d.u32(record.w);
        const direction = code & 7;
        const tone = (code >>> 3) & 7;
        const across = cornerOf(vertexIndex);
        const along = sidesOf(direction);
        const normal = d.vec3f(towards(direction));
        const out = (normal + 1) * 0.5 * d.vec3f(AXES.$[direction >>> 1]) + d.vec3f(AXES.$[along.x]) * across.x + d.vec3f(AXES.$[along.y]) * across.y;
        // Sheets stand up off their plane whichever way they face
        const world = record.xyz + out + std.select(normal, d.vec3f(0, 1, 0), tone >= Tone.water) * LIFTS.$[tone];
        // Faces past the most the buffer holds are left out
        const kept = std.select(d.f32(0), d.f32(1), instanceIndex < FACES);
        return Face({ position: cameras.current.$.viewProjection * d.vec4f(world, 1) * kept, across, edges: edgesOf(code >>> 6), tone: d.f32(tone), world, record: -1 });
      },
      pixelOf: (face) => {
        'use gpu';
        // Every pixel's neighbours' changes, before a pixel takes its own way
        const width = std.max(std.fwidth(face.across), d.vec2f(1e-5));
        const ddx = std.dpdx(face.world);
        const ddy = std.dpdy(face.world);
        if (face.record >= 0) {
          const seen = walked(face.world, face.record, ddx, ddy);
          if (seen.w <= 0) std.discard();
          return Seen({ color: seen });
        }
        // The pass blends premultiplied colour
        return Seen({ color: lookOf(face.across, width, face.edges, d.u32(face.tone + 0.5)) });
      },
      color: passes.shaded,
      translucent: true,
      primitive: { cullMode: 'back' },
      draw: (pass) => {
        pass.drawIndirect(draws);
        pass.drawIndirect(boxes);
      },
    }),

    destroy() {
      for (const made of [faces, draws, records, masks, boxes, columns, knowns, tags, placed]) made.destroy();
    },
  };
}
