import { cameras, type Frame, frames, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuCommandEncoder, type TgpuRoot } from 'typegpu';
import { SIDE_SHIFT } from '../world/bricks.ts';
import * as basinOf from './basin.ts';
import { BEDROCK, CEILING, Kind, STOREYS, VOLUME } from '../world/cells.ts';
import { AXES, cornerOf, sidesOf, towards } from '../render/faces.ts';
import { held, LEAVE, sheet, sphere, toneOf, WIDEST } from '../world/rules.ts';

/**
 * A brush's ghost: the faces of the cells a stroke would change and the sheets of water it would
 * pour, drawn over the finished picture, each face outlined dark and light where the faces beside
 * it do not go on, so it reads on bright and dark ground and through the land.
 *
 * The GPU builds it every frame from the brush's plan, running the brush's rule from rules.ts: a
 * pass appends a record for each column whose cells the rule changes, from the lowest to the
 * highest, under the sphere's balls. Another finds each record's faces, a side of a cell the rule changes whose neighbour the rule changes otherwise,
 * and lists them where the list has room for all of them. The drawing draws the faces listed;
 * past them, each record's box, where each pixel walks the column along its ray and shows the
 * faces of the cells it meets in order. So the ghost shows every face, at the face list's cost
 * until it fills. The water brush lays a sheet a column instead, on the space its stream pours
 * into or drains there as the water picks it. A fill's sheets come from its GPU basin mask.
 */

/** The most ticks a plan shows together: a frame's sequence, folded or spaced along a fast stroke. */
export const SEQUENCE = 4;
/** The sculpt face list's capacity before it starts walking columns. */
export const FACES = 131072;
/** The most columns' records a plan makes: a column of the sequence's squares about its balls at most. */
const RECORDS = SEQUENCE * (2 * WIDEST + 1) ** 2;
/** Words of a column's record's mask: two bits for each of its 128 blocks, whether a cell of it shows a face across the column and along it. */
const MASK = 8;
/** The most faces a column's record lists, as many as its workgroup holds: past them it is walked. */
const STASH = 768;
/** The most columns the water brush's square about its ring holds. */
const SQUARE = (2 * WIDEST + 1) ** 2;
/** A height no cell lies under, for a column the land holds nothing about. */
export const NONE = -1 << 30;
/** What a ghost face shows: cells added or taken away, water to come or to go, and a level. */
export const Tone = { add: 1, remove: 2, water: 3, drain: 4, level: 5 } as const;
/** The brushes a plan draws, by its `tool`. */
export const Tool = { none: 0, sphere: 1, water: 2 } as const;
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
 * One tick of a plan's sequence: its centre, the sphere's or the open cell before the face it aims
 * at; and the square of columns about it, from `x, z` as `x, y`, `z` a side.
 */
export const Step = d.struct({ centre: d.vec3i, columns: d.vec3i });
export type Step = d.Infer<typeof Step>;

/**
 * A brush's plan as the GPU reads it: the ticks a frame's sequence applies, in order.
 *
 * - `tool`, `inverse` and `kind`: the brush, its direction and the kind it lays.
 * - `reach`, the radius's ceiling, and `reach2`, its square rounded down.
 * - `low` and `high`: the cells the player stands in.
 * - `count` and `steps`: the ticks.
 */
export const Plan = d.struct({
  tool: d.u32,
  inverse: d.i32,
  kind: d.i32,
  reach2: d.i32,
  low: d.vec3i,
  reach: d.i32,
  high: d.vec3i,
  count: d.u32,
  steps: d.arrayOf(Step, SEQUENCE),
});
export type Plan = d.Infer<typeof Plan>;

/** The draw the face passes count their faces into. */
/** An indirect draw, and after it the start of the first record refused room in the list, `NONE_CUT` if none. */
const Draw = d.struct({ vertexCount: d.u32, instanceCount: d.atomic(d.u32), firstVertex: d.u32, firstInstance: d.u32, cut: d.atomic(d.u32) });
const NONE_CUT = 0xffffffff;
const EMPTY = { vertexCount: 6, instanceCount: 0, firstVertex: 0, firstInstance: 0, cut: NONE_CUT };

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
  readonly basin?: basinOf.Ground;
  /** An awake tile's place in tiles, and 1 where its water is laid, else 0, by its index. */
  readonly tileOf: (index: number) => d.v3i;
  /** The space at height `y` over a column of the awake tile at `index`, as `space` gives the window's. */
  readonly farSpace: (index: number, xz: d.v2i, y: number) => d.v3f;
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
  const faceCapacity = Math.max(FACES, 2 * (ground.basin?.side ?? 0) ** 2);
  const faces = root.createBuffer(d.arrayOf(d.vec4f, faceCapacity)).$usage('storage');
  const [read, written] = [faces.as('readonly'), faces.as('mutable')];
  const draws = root.createBuffer(Draw).$usage('storage', 'indirect');
  const counted = draws.as('mutable');
  const basin = ground.basin && basinOf.create(root, ground.basin, written, Tone.level);
  let basinShown = false;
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
  const NO_BOXES = { vertexCount: 36, instanceCount: 0, firstVertex: 6, firstInstance: 0, cut: NONE_CUT };
  /** The height of the water brush's sheet over each column of its square, -1 for none. */
  const sheets = root.createBuffer(d.arrayOf(d.f32, SQUARE)).$usage('storage');
  const sheeted = sheets.as('mutable');
  const plan = root.createUniform(Plan);
  /** Whether the plan's faces come from columns' records. */
  let walking = false;
  /** The plan the GPU builds the ghost from, if any. */
  let planned: Plan | undefined;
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
      sheeted.$[d.i32(id.x) + side * d.i32(id.y)] = d.f32(sheet(u - centre.x, v - centre.z, plan.$.reach2, spaceOf(d.vec2i(u, v), d.f32(centre.y) + 0.5, d.u32(tile.x + 2 * tile.y)), plan.$.inverse));
    }),
  });

  /** The tone the plan gives the cell at `cell`: what the sphere's balls make of it over the sequence, against what it holds. */
  const toneAt = (cell: d.v3i) => {
    'use gpu';
    const low = plan.$.low;
    const high = plan.$.high;
    const clear = held(cell.x, cell.y, cell.z, low.x, low.y, low.z, high.x, high.y, high.z);
    let becomes = d.i32(LEAVE);
    for (let tick = d.u32(0); tick < plan.$.count; tick++) {
      const at = cell - plan.$.steps[tick].centre;
      const ball = sphere(at.x, at.y, at.z, cell.y, plan.$.reach2, plan.$.inverse, plan.$.kind, clear);
      if (ball !== LEAVE) becomes = ball;
    }
    return d.u32(toneOf(becomes, solidAt(cell)));
  };

  /**
   * The face of the cell at `cell`, of the tone `tone`, towards `direction` as the CPU laid it,
   * or 0 where it shows none: its direction, tone and outlined sides packed, a side outlined where the face beside it
   * does not go on. A cell shows a face where its neighbour has another tone, but a cell added
   * none against land that stays, which would show through it.
   */
  const faceWith = (place: d.v3i, direction: number, tone: number) => {
    'use gpu';
    const out = STEPPED.$[direction];
    const facing = toneAt(place + out);
    if (facing === tone) return d.u32(0);
    if (tone === Tone.add && facing === 0 && solidAt(place + out) === 1) return d.u32(0);
    const axis = direction >>> 1;
    const against = direction & 1;
    const sideA = AXES.$[(axis + 1 + against) % 3];
    const sideB = AXES.$[(axis + 2 - against) % 3];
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
        const block = blockOf(k0, k1);
        let shows = d.u32(0);
        for (let k = k0 + d.i32(at) * block; k < std.min(k0 + (d.i32(at) + 1) * block, k1); k++) {
          const place = d.vec3i(u, k, v);
          const tone = toneAt(place);
          if (tone === 0) continue;
          for (let direction = d.u32(0); direction < 6; direction++) {
            const code = faceWith(place, direction, tone);
            if (code === 0) continue;
            shows = shows | std.select(d.u32(1), 2, direction >>> 1 === 1);
            const n = std.atomicAdd(found.$, 1);
            if (n < STASH) stash.$[n] = d.vec4f(d.vec3f(place), d.f32(code));
          }
        }
        if (shows !== 0) std.atomicOr(gathered.$[at >>> 4], shows << ((at & 15) * 2));
      }
      std.workgroupBarrier();
      const many = std.atomicLoad(found.$);
      if (at === 0) {
        // The faces go in the list where they all fit, else the column is walked. Safari 27.2
        // cannot compile a compare-exchange, so a refused room stays taken and every later one is
        // refused too: the rooms given tile the list up to the first refused, where `settle` cuts
        // the count, so it is always the faces written
        listed.$ = std.select(d.u32(0), FACES, many > STASH);
        if (many > 0 && many <= STASH) {
          const start = std.atomicAdd(counted.$.instanceCount, many);
          listed.$ = start;
          if (start + many > room) {
            std.atomicMin(counted.$.cut, start);
            listed.$ = FACES;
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

  /** Cuts the list's count to the first room `facePass` refused, from one thread after it. */
  const settle = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      std.atomicMin(counted.$.instanceCount, std.atomicLoad(counted.$.cut));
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
          if ((shown & std.select(d.u32(1), 2, direction >>> 1 === 1)) === 0) continue;
          const code = faceAt(place, direction);
          if (code === 0) continue;
          const slot = std.atomicAdd(Expanded.$.found, 1);
          if (slot < Expanded.$.faces.length) Expanded.$.faces[slot] = d.vec4f(d.vec3f(place), d.f32(code));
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
    const off = cameras.current.$.position + ray * t - d.vec3f(place);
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
    const eye = cameras.current.$.position;
    const ray = world - eye;
    // The ray from the column's least corner
    const from = eye - d.vec3f(d.f32(u), d.f32(k0), d.f32(v));
    const way = ray;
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
    const ends = d.u32(2 + std.select(d.i32(0), 1, way.y > 0));
    let entry = ends;
    if (near.x >= enter) entry = d.u32(std.select(d.i32(0), 1, way.x > 0));
    else if (near.z >= enter) entry = d.u32(4 + std.select(d.i32(0), 1, way.z > 0));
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
    const square = plan.$.steps[0].columns;
    const at = d.vec2i(u, v) - square.xy;
    if (at.x < 0 || at.y < 0 || at.x >= square.z || at.y >= square.z) return d.f32(-1);
    return sheeted.$[at.x + square.z * at.y];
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

  return {
    /**
     * Builds the ghost from `next` each frame from now on, or shows none with undefined; the fill's
     * sheets go.
     */
    plan(next: Plan | undefined) {
      if (!next && planned) {
        draws.write(EMPTY);
        boxes.write(NO_BOXES);
      }
      planned = next;
      if (next) plan.write(next);
    },

    basin,
    showBasin(show: boolean) { basinShown = show; },

    /** Records the passes that build the ghost from its plan, if it has one. */
    record(target: Frame | TgpuCommandEncoder) {
      if (!planned) return;
      walking = planned.tool === Tool.sphere;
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
      }
      // A record a column of each tick's square about its ring at most
      if (walking) {
        facePass.with(pass).dispatchWorkgroups(planned.count * (2 * planned.reach + 1) ** 2);
        settle.with(pass).dispatchWorkgroups(1);
      }
      pass.end();
    },

    /** How many faces the last frame listed, and how many columns' records it walks, read back: for tests and timing, never a frame. */
    async drawn() {
      const [listed, walked] = (await Promise.all([(basinShown && basin ? basin.draws : draws).read(), boxes.read()])) as { instanceCount: number }[];
      return { faces: listed!.instanceCount, walked: walked!.instanceCount };
    },
    /**
     * The faces the last frame drew, read back: those it listed and those of the columns' records it
     * walks. For tests and timing, never a frame. Faces or records past their lists' room would
     * throw, which no plan reaches.
     */
    async read() {
      const { faces: drawn, walked } = await this.drawn();
      if (drawn > (basinShown ? faceCapacity : FACES) || walked > RECORDS) throw new Error(`the ghost has ${drawn} faces and ${walked} records, past the ${FACES} and ${RECORDS} its lists hold`);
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
          const least = d.vec3f(record.x, record.z, record.y) - 0.01;
          const world = least + unit * (d.vec3f(record.x, record.w - 1, record.y) + 1.01 - least);
          // A record whose faces the list holds, and one past the most the buffer holds, are left out
          const kept = std.select(d.f32(0), d.f32(1), instanceIndex < RECORDS && record.w > record.z);
          return Face({ position: cameras.current.$.viewProjection * d.vec4f(world, 1) * kept, across, edges: d.vec4f(), tone: 0, world, record: d.f32(instanceIndex) });
        }
        const record = read.$[std.min(instanceIndex, faceCapacity - 1)];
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
        const kept = std.select(d.f32(0), d.f32(1), instanceIndex < faceCapacity);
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
        if (basinShown && basin) pass.drawIndirect(basin.draws);
        else {
          pass.drawIndirect(draws);
          pass.drawIndirect(boxes);
        }
      },
    }),

    destroy() {
      basin?.destroy();
      for (const made of [faces, draws, records, masks, boxes, sheets]) made.destroy();
    },
  };
}
