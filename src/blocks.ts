import * as bricksOf from './bricks.ts';
import { answerOf, CELLS, LEAVE, lutOf, Mode, ruleOf, SIDE } from './bricks.ts';
import { BEDROCK, CEILING, Kind, LEVEL, STOREYS, VOLUME, woody } from './cells.ts';

export { Mode } from './bricks.ts';

/**
 * A shape put into the cells at once: a box from `min` whose cells it marks with a bit each, x
 * fastest, then z, then y. The marked cells become `kind` as `mode` says.
 */
export interface Shape {
  readonly min: readonly [number, number, number];
  readonly size: readonly [number, number, number];
  readonly kind: number;
  readonly mode: number;
  readonly bits: Uint32Array;
}

/** A box of cells from its least corner up to, not including, its greatest. */
type Box = readonly [x0: number, y0: number, z0: number, x1: number, y1: number, z1: number];

/** The parts of box `a` outside box `b`, as boxes cut along x, then z, then y. */
function outside(a: Box, b: Box): Box[] {
  const parts: Box[] = [];
  const left = [...a];
  for (const axis of [0, 2, 1]) {
    if (b[axis]! > left[axis]!) {
      const part = [...left];
      part[axis + 3] = Math.min(b[axis]!, left[axis + 3]!);
      parts.push(part as unknown as Box);
      left[axis] = part[axis + 3]!;
    }
    if (b[axis + 3]! < left[axis + 3]!) {
      const part = [...left];
      part[axis] = Math.max(b[axis + 3]!, left[axis]!);
      parts.push(part as unknown as Box);
      left[axis + 3] = part[axis]!;
    }
  }
  return parts.filter((part) => part[0] < part[3] && part[1] < part[4] && part[2] < part[5]);
}

export const stampIndex = (x: number, y: number, z: number, width: number, depth: number) => x + width * (z + depth * y);

/** Whether a shape marks the cell `x, y, z` of its box, counted from its least corner. */
const marks = (shape: Shape, x: number, y: number, z: number) => {
  const bit = stampIndex(x, y, z, shape.size[0], shape.size[2]);
  return ((shape.bits[bit >> 5]! >>> (bit & 31)) & 1) === 1;
};

/** Calls `visit` for each cell a shape marks, in world cells. */
export function eachMarked(shape: Shape, visit: (x: number, y: number, z: number) => void) {
  const [sx, sy, sz] = shape.size;
  for (let y = 0; y < sy; y++) {
    for (let z = 0; z < sz; z++) for (let x = 0; x < sx; x++) if (marks(shape, x, y, z)) visit(shape.min[0] + x, shape.min[1] + y, shape.min[2] + z);
  }
}

const REACH = 2 ** 20;
const cellKey = (x: number, y: number, z: number) => ((x + REACH) * (2 * REACH) + z + REACH) * CEILING + y;
/** The highest cell edited is kept for square chunks of this many columns. */
const CHUNK = 128;
const chunkKey = (x: number, z: number) => (Math.floor(x / CHUNK) + REACH) * 2 * REACH + Math.floor(z / CHUNK) + REACH;

type Edit = [x: number, y: number, z: number, kind: number];

/**
 * Creates the CPU's view of the cells near the player: the voxel volume as the GPU generated it,
 * with the rules of the edits' bricks laid over it, and the land's height at a column from
 * `landAt`, the levels' maps as last read, where the volume does not reach it. The bricks are kept for the session; the cells set
 * since the last hand-over go to the GPU as words to patch too, so it shows them before it lays
 * the bricks again. Shapes go in a step at a time over the frames, as `work` gives them time.
 */
export function create(landAt: (x: number, z: number) => number | undefined = () => undefined) {
  const bricks = bricksOf.create();
  /** The cells set since the GPU last took them. */
  const freshEdits = new Map<number, Edit>();
  /** The top of the highest cell set or shaped in each chunk, for `raisedWithin`. */
  const raised = new Map<number, number>();
  /** How many volumes the blocks took from the GPU. */
  let adopted = 0;
  /** The shapes waiting to go in, each a step at a time. */
  const jobs: Generator<void, void>[] = [];
  /** Whether a shape went in since the GPU last laid the bricks. */
  let landed = false;
  /** Who hears where the cells changed, as a box of columns from x0, z0 up to x1, z1, once they are in. */
  const hearers = new Set<(x0: number, z0: number, x1: number, z1: number) => void>();
  /** A brick's cells a shape marks, by their place in it. */
  const marked = new Uint16Array(CELLS);
  let voxels: Uint8Array | undefined;
  let cornerX = 0;
  let cornerZ = 0;
  let floor = 0;
  let stale = false;
  /** Whether the next volume from the GPU is taken whole, the bricks laid over all of it, as after bricks were put back. */
  let renew = false;
  /** Each column's top as `ground` found it, or -1 until it is asked for again. */
  let tops = new Int16Array(VOLUME * VOLUME).fill(-1);
  let spareTops = new Int16Array(tops.length);

  const inside = (x: number, z: number) => x >= 0 && z >= 0 && x < VOLUME && z < VOLUME;
  const within = (x: number, y: number, z: number) => inside(x - cornerX, z - cornerZ) && y >= floor && y < floor + STOREYS;
  /**
   * A column's top as the volume's search found it, -1 for none: where it lies at the volume's top
   * or under its floor, the land's.
   */
  const settled = (x: number, z: number, found: number) => {
    if (found === floor + STOREYS) return Math.max(found, landAt(x, z) ?? found);
    if (found < 0) return Math.min(landAt(x, z) ?? floor, floor);
    return found;
  };
  function get(x: number, y: number, z: number): number {
    if (y < 0) return Kind.bedrock;
    if (y >= CEILING || !voxels || !inside(x - cornerX, z - cornerZ)) return Kind.air;
    // Over and under the volume the land is solid up to its height, on the bedrock
    if (y < floor || y >= floor + STOREYS) return y < BEDROCK ? Kind.bedrock : y < (landAt(x, z) ?? floor) ? Kind.stone : Kind.air;
    return voxels[voxelOf(x, y, z)]!;
  }

  function put(x: number, y: number, z: number, kind: number) {
    if (voxels && within(x, y, z)) voxels[voxelOf(x, y, z)] = kind;
  }

  /** The place of a cell in the volume, which must hold it. */
  const voxelOf = (x: number, y: number, z: number) => x - cornerX + VOLUME * (z - cornerZ + VOLUME * (y - floor));

  /** Whether a cell is a tree the land grew, which a column's top lies under: its rule leaves trees be. */
  const grownAt = (kind: number, x: number, y: number, z: number) => woody(kind) && answerOf(bricks.ruleAt(x, y, z), kind) === LEAVE;

  /**
   * Lays shapes' rules into the bricks and the volume a brick a step, so the two never differ
   * between steps, a tile at a time from the middle out: each shape in order over the tile's
   * bricks, an open shape then opening the columns it marks at its top. A tile so changes over a
   * frame or two, not once for every layer of bricks.
   */
  function* laying(shapes: readonly Shape[]) {
    const [x0, z0] = [0, 2].map((axis) => Math.min(...shapes.map(({ min }) => Math.floor(min[axis]! / SIDE)))) as [number, number];
    const [x1, z1] = [0, 2].map((axis) => Math.max(...shapes.map(({ min, size }) => Math.ceil((min[axis]! + size[axis]!) / SIDE)))) as [number, number];
    const tiles: [number, number][] = [];
    for (let bz = z0; bz < z1; bz++) for (let bx = x0; bx < x1; bx++) tiles.push([bx, bz]);
    const [cx, cz] = [(x0 + x1 - 1) / 2, (z0 + z1 - 1) / 2];
    tiles.sort(([ax, az], [bx, bz]) => Math.hypot(ax - cx, az - cz) - Math.hypot(bx - cx, bz - cz));
    for (const [bx, bz] of tiles) for (const shape of shapes) yield* layingTile(shape, bx, bz);
  }

  /** Lays a shape's rule into one tile's bricks, from the lowest, then opens the columns an open shape marks there. */
  function* layingTile(shape: Shape, bx: number, bz: number) {
    const [sx, sy, sz] = shape.size;
    const [mx, my, mz] = shape.min;
    if (bx * SIDE >= mx + sx || (bx + 1) * SIDE <= mx || bz * SIDE >= mz + sz || (bz + 1) * SIDE <= mz) return;
    const rule = ruleOf(shape.kind, shape.mode);
    const lut = lutOf(rule);
    const [y0, y1] = [Math.max(my, BEDROCK), Math.min(my + sy, CEILING)];
    const [xs, xe, zs, ze] = [Math.max(mx, bx * SIDE), Math.min(mx + sx, (bx + 1) * SIDE), Math.max(mz, bz * SIDE), Math.min(mz + sz, (bz + 1) * SIDE)];
    for (let by = Math.floor(y0 / SIDE); by * SIDE < y1; by++) {
      let count = 0;
      for (let y = Math.max(y0, by * SIDE); y < Math.min(y1, (by + 1) * SIDE); y++) {
        for (let z = zs; z < ze; z++) {
          for (let x = xs; x < xe; x++) {
            if (!marks(shape, x - mx, y - my, z - mz)) continue;
            marked[count++] = x - bx * SIDE + SIDE * (z - bz * SIDE + SIDE * (y - by * SIDE));
            if (voxels && within(x, y, z)) voxels[voxelOf(x, y, z)] = lut[voxels[voxelOf(x, y, z)]!]!;
          }
        }
      }
      bricks.lay(bx, by, bz, marked, count, rule);
      forget(bx * SIDE, bz * SIDE, (bx + 1) * SIDE, (bz + 1) * SIDE);
      if (count) yield;
    }
    if (shape.mode !== Mode.open) return;
    const roof = Math.max(my + sy, BEDROCK);
    const from = new Uint16Array(SIDE * SIDE).fill(bricksOf.CLOSED);
    for (let z = zs; z < ze; z++) {
      for (let x = xs; x < xe; x++) {
        if (!marks(shape, x - mx, sy - 1, z - mz)) continue;
        from[x - bx * SIDE + SIDE * (z - bz * SIDE)] = roof;
        if (voxels && inside(x - cornerX, z - cornerZ)) for (let y = Math.max(roof, floor); y < floor + STOREYS; y++) voxels[voxelOf(x, y, z)] = Kind.air;
      }
    }
    bricks.open(bx, bz, from);
    forget(bx * SIDE, bz * SIDE, (bx + 1) * SIDE, (bz + 1) * SIDE);
    yield;
  }

  /** Lays the bricks' rules, and before them the columns' openings, over the volume's cells in `box`. */
  function layBricks([x0, y0, z0, x1, y1, z1]: Box) {
    const cells = voxels!;
    for (let bz = Math.floor(z0 / SIDE); bz * SIDE < z1; bz++) {
      for (let bx = Math.floor(x0 / SIDE); bx * SIDE < x1; bx++) {
        const tile = bricks.tile(bx, bz);
        if (!tile) continue;
        const [left, back, right, front] = [Math.max(x0, bx * SIDE), Math.max(z0, bz * SIDE), Math.min(x1, (bx + 1) * SIDE), Math.min(z1, (bz + 1) * SIDE)];
        const { open } = tile;
        if (open) {
          for (let z = back; z < front; z++) {
            for (let x = left; x < right; x++) for (let y = Math.max(y0, open[x - bx * SIDE + SIDE * (z - bz * SIDE)]!); y < y1; y++) cells[voxelOf(x, y, z)] = Kind.air;
          }
        }
        for (let by = Math.floor(y0 / SIDE); by * SIDE < y1; by++) {
          const brick = tile.bricks[by];
          if (!brick) continue;
          const { width, words } = brick;
          const luts = width === 16 ? [] : brick.palette.map(lutOf);
          const mask = (1 << width) - 1;
          for (let y = Math.max(y0, by * SIDE); y < Math.min(y1, (by + 1) * SIDE); y++) {
            for (let z = back; z < front; z++) {
              const row = SIDE * (z - bz * SIDE + SIDE * (y - by * SIDE)) - bx * SIDE;
              const at = voxelOf(0, y, z);
              if (width === 0) {
                const lut = luts[0]!;
                for (let x = left; x < right; x++) cells[at + x] = lut[cells[at + x]!]!;
                continue;
              }
              for (let x = left; x < right; x++) {
                const bit = (row + x) * width;
                const index = (words[bit >>> 5]! >>> (bit & 31)) & mask;
                cells[at + x] = (width === 16 ? lutOf(index) : luts[index]!)[cells[at + x]!]!;
              }
            }
          }
        }
      }
    }
  }

  /** The top surface of a column, under any tree: the land's own trees, not the ones placed. */
  function ground(x: number, z: number) {
    if (!voxels || !inside(x - cornerX, z - cornerZ)) return 0;
    const at = x - cornerX + VOLUME * (z - cornerZ);
    if (tops[at]! < 0) {
      let found = -1;
      for (let y = floor + STOREYS - 1; y >= floor && found < 0; y--) {
        const cell = voxels[at + VOLUME * VOLUME * (y - floor)]!;
        if (cell !== Kind.air && !grownAt(cell, x, y, z)) found = y + 1;
      }
      // A top past the volume's floor or roof is the maps', which read a change back frames after it
      if (found < 0 || found === floor + STOREYS) return settled(x, z, found);
      tops[at] = found;
    }
    return tops[at]!;
  }

  /** The top of a column's highest filled cell, trees and all; out of the volume, the land's height. */
  function roof(x: number, z: number) {
    if (!voxels || !inside(x - cornerX, z - cornerZ)) return landAt(x, z);
    const at = x - cornerX + VOLUME * (z - cornerZ);
    for (let y = floor + STOREYS - 1; y >= floor; y--) if (voxels[at + VOLUME * VOLUME * (y - floor)] !== Kind.air) return settled(x, z, y + 1);
    return settled(x, z, -1);
  }

  /**
   * The top surface of the stretch of a column that holds height `y`, else of the highest stretch
   * under it, else of the lowest over it, under any tree as `ground` finds tops: a deck over the
   * column is its own stretch, apart from the ground under it.
   */
  function groundNear(x: number, z: number, y: number) {
    if (!voxels || !inside(x - cornerX, z - cornerZ)) return 0;
    const at = x - cornerX + VOLUME * (z - cornerZ);
    let top = -1;
    let over = -1;
    for (let cy = floor + STOREYS - 1; cy >= floor; cy--) {
      const cell = voxels[at + VOLUME * VOLUME * (cy - floor)]!;
      if (cell === Kind.air || grownAt(cell, x, cy, z)) {
        if (top >= 0) over = top;
        top = -1;
        continue;
      }
      if (top < 0) top = cy + 1;
      if (cy <= y) return settled(x, z, top);
    }
    // The lowest stretch reaches on under the volume's floor
    if (top >= 0) return settled(x, z, top);
    return settled(x, z, over);
  }

  /** Forgets the tops of the volume's columns from `x0, z0` up to `x1, z1`, for `ground` to find again. */
  function forget(x0: number, z0: number, x1: number, z1: number) {
    for (let z = Math.max(z0, cornerZ); z < Math.min(z1, cornerZ + VOLUME); z++) {
      for (let x = Math.max(x0, cornerX); x < Math.min(x1, cornerX + VOLUME); x++) tops[x - cornerX + VOLUME * (z - cornerZ)] = -1;
    }
  }

  return {
    get,
    ground,
    groundNear,
    roof,
    /** The land's height at any column, as the levels' maps were last read. */
    top: landAt,
    /** The volume's least corner, `x, y, z`: its corner column and its floor. */
    get corner() {
      return [cornerX, floor, cornerZ] as const;
    },
    /** How many volumes the blocks took from the GPU, which a change to says the volume moved. */
    get adopted() {
      return adopted;
    },
    /** Whether the volume holds a column. */
    holds: (x: number, z: number) => voxels !== undefined && inside(x - cornerX, z - cornerZ),
    solid: (x: number, y: number, z: number) => get(x, y, z) !== Kind.air,
    /** Whether a point is in the sea: open, and under its surface. */
    wet: (x: number, y: number, z: number) =>
      y < LEVEL && get(Math.floor(x), Math.floor(y), Math.floor(z)) === Kind.air,
    /** Whether the volume around the player has arrived from the GPU. */
    get ready() {
      return voxels !== undefined;
    },
    /** The bricks of rules the edits laid. */
    bricks,

    set(x: number, y: number, z: number, kind: number) {
      if (y < BEDROCK || y >= CEILING) return;
      const [bx, by, bz] = [Math.floor(x / SIDE), Math.floor(y / SIDE), Math.floor(z / SIDE)];
      marked[0] = x - bx * SIDE + SIDE * (z - bz * SIDE + SIDE * (y - by * SIDE));
      bricks.lay(bx, by, bz, marked, 1, ruleOf(kind, Mode.all));
      freshEdits.set(cellKey(x, y, z), [x, y, z, kind]);
      put(x, y, z, kind);
      forget(x, z, x + 1, z + 1);
      if (kind !== Kind.air) raised.set(chunkKey(x, z), Math.max(raised.get(chunkKey(x, z)) ?? 0, y + 1));
      stale = true;
      for (const hear of hearers) hear(x, z, x + 1, z + 1);
    },

    /** Calls `hear` with each box of columns the cells changed in, once they are in; returns a call that stops it. */
    listen(hear: (x0: number, z0: number, x1: number, z1: number) => void) {
      hearers.add(hear);
      return () => hearers.delete(hear);
    },

    /** The top of the highest cell set or shaped from `x0, z0` up to `x1, z1`, or 0. */
    raisedWithin(x0: number, z0: number, x1: number, z1: number) {
      let top = 0;
      for (const [chunk, high] of raised) {
        const [x, z] = [(Math.floor(chunk / (2 * REACH)) - REACH) * CHUNK, ((chunk % (2 * REACH)) - REACH) * CHUNK];
        if (x < x1 && z < z1 && x + CHUNK > x0 && z + CHUNK > z0) top = Math.max(top, high);
      }
      return top;
    },

    /**
     * Lays the shapes `shaping` makes over the cells, in order, after the shapes asked for before:
     * into the bricks and the volume a step at a time, as `work` runs. `then` hears them once they
     * are in. `shaping` may yield to spread its own work over the frames too.
     */
    stamp(shaping: Generator<void, readonly Shape[]> | readonly Shape[], then?: (shapes: readonly Shape[]) => void) {
      jobs.push(
        (function* () {
          const shapes = 'next' in shaping ? yield* shaping : shaping;
          yield* laying(shapes);
          for (const { min, size } of shapes) {
            for (let z = Math.floor(min[2] / CHUNK) * CHUNK; z < min[2] + size[2]; z += CHUNK) {
              for (let x = Math.floor(min[0] / CHUNK) * CHUNK; x < min[0] + size[0]; x += CHUNK) {
                raised.set(chunkKey(x, z), Math.max(raised.get(chunkKey(x, z)) ?? 0, min[1] + size[1]));
              }
            }
          }
          stale = true;
          landed = true;
          then?.(shapes);
          for (const hear of hearers) for (const { min, size } of shapes) hear(min[0], min[2], min[0] + size[0], min[2] + size[2]);
        })(),
      );
    },

    /**
     * Puts back bricks as they were, each a place in bricks and a copy of the brick there or
     * undefined for none, as an undo does. The GPU lays them at once; the volume here takes the
     * cells from the next volume the GPU copies out, which `then` should ask for.
     */
    restore(kept: Iterable<readonly [bx: number, by: number, bz: number, brick: bricksOf.Brick | undefined]>) {
      for (const [bx, by, bz, brick] of kept) {
        bricks.replace(bx, by, bz, brick);
        const chunk = chunkKey(bx * SIDE, bz * SIDE);
        raised.set(chunk, Math.max(raised.get(chunk) ?? 0, (by + 1) * SIDE));
      }
      renew = true;
      stale = true;
      landed = true;
    },

    /** A copy of the brick of rules at a place in bricks, or undefined where none is laid. */
    brickAt: (bx: number, by: number, bz: number) => bricksOf.copyOf(bricks.brick(bx, by, bz)),

    /** Runs the shapes' steps waiting for as long as `budget` milliseconds, or until none is left. */
    work(budget = Number.POSITIVE_INFINITY) {
      const began = performance.now();
      while (jobs.length && performance.now() - began < budget) if (jobs[0]!.next().done) jobs.shift();
    },

    /** Whether shapes are waiting to go in. */
    get working() {
      return jobs.length > 0;
    },

    /**
     * Takes the volume the GPU generated with its corner at a column and its floor at a height, and
     * lays the bricks' rules over it: the cells both volumes hold come from the one before, which
     * has them already.
     */
    adopt(generated: Uint8Array, x: number, y: number, z: number) {
      adopted++;
      const [dx, dy, dz] = [x - cornerX, y - floor, z - cornerZ];
      const held = !renew && voxels !== undefined && Math.abs(dx) < VOLUME && Math.abs(dy) < STOREYS && Math.abs(dz) < VOLUME;
      // A column's top stays known while the floor does, for the columns both volumes hold
      const kept = held && dy === 0 ? tops : undefined;
      if (kept) {
        tops = spareTops;
        spareTops = kept;
      }
      renew = false;
      tops.fill(-1);
      if (held) {
        const [from, to] = [Math.max(0, dx), Math.min(VOLUME, VOLUME + dx)];
        const previous = voxels!;
        // The clipmap moves by whole words. Copy those without making a view for every row
        const aligned = previous.buffer !== generated.buffer &&
          (dx | previous.byteOffset | generated.byteOffset | previous.byteLength | generated.byteLength) % 4 === 0;
        const source = aligned ? new Uint32Array(previous.buffer, previous.byteOffset, previous.byteLength / 4) : undefined;
        const target = aligned ? new Uint32Array(generated.buffer, generated.byteOffset, generated.byteLength / 4) : undefined;
        for (let row = Math.max(0, dz); row < Math.min(VOLUME, VOLUME + dz); row++) {
          if (kept) for (let column = from; column < to; column++) tops[(row - dz) * VOLUME + column - dx] = kept[row * VOLUME + column]!;
          for (let layer = Math.max(0, dy); layer < Math.min(STOREYS, STOREYS + dy); layer++) {
            const old = VOLUME * (row + VOLUME * layer) + from;
            const next = VOLUME * (row - dz + VOLUME * (layer - dy)) + from - dx;
            if (source && target) {
              const start = old / 4;
              const end = start + (to - from) / 4;
              const offset = (next - old) / 4;
              for (let word = start; word < end; word++) target[word + offset] = source[word]!;
            } else generated.set(previous.subarray(old, old + to - from), next);
          }
        }
      }
      const was: Box = [cornerX, floor, cornerZ, cornerX + VOLUME, floor + STOREYS, cornerZ + VOLUME];
      voxels = generated;
      [cornerX, floor, cornerZ] = [x, y, z];
      // The rest is laid anew from the bricks, over the cells the old volume did not hold
      const now: Box = [x, y, z, x + VOLUME, y + STOREYS, z + VOLUME];
      for (const box of held ? outside(now, was) : [now]) layBricks(box);
    },

    /** Takes the next volume the GPU copies out whole, the bricks laid over it, as after the land generated anew where the volume stands. */
    renew() {
      renew = true;
    },

    /** Whether an edit was made since the last call. */
    changed() {
      const was = stale;
      stale = false;
      return was;
    },

    /** Whether a shape went in since the last call, so the volume's cells take the bricks again. */
    landed() {
      const was = landed;
      landed = false;
      return was;
    },

    /**
     * Writes the cells set since the last call inside the volume with its corner and floor at
     * `corner` as words to patch, three numbers each: the word, the bytes of it to keep and the
     * kinds to put in the others. Returns how many.
     */
    voxelEdits(corner: readonly [x: number, y: number, z: number], out: Uint32Array) {
      const words = new Map<number, number>();
      for (const [ex, ey, ez, kind] of freshEdits.values()) {
        const [x, y, z] = [ex - corner[0], ey - corner[1], ez - corner[2]];
        if (x < 0 || z < 0 || y < 0 || x >= VOLUME || z >= VOLUME || y >= STOREYS) continue;
        const cell = x + VOLUME * (z + VOLUME * y);
        let at = words.get(cell >> 2);
        if (at === undefined) {
          if (words.size * 3 >= out.length) continue;
          at = words.size * 3;
          words.set(cell >> 2, at);
          out[at] = cell >> 2;
          out[at + 1] = 0xffffffff;
          out[at + 2] = 0;
        }
        const shift = (cell & 3) * 8;
        out[at + 1]! &= ~(0xff << shift);
        out[at + 2] = (out[at + 2]! & ~(0xff << shift)) | (kind << shift);
      }
      freshEdits.clear();
      return words.size;
    },

  };
}

export type Blocks = ReturnType<typeof create>;
