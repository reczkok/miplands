import { CEILING, HEIGHT_MASK, Kind, KIND_SHIFT, SEA, STOREYS, VOLUME, woody } from './cells.ts';

/** How far under a sea-level block's top the water lies, so a shore keeps a lip. */
export const DRAFT = 0.15;

/** Stamps kept for the session, and the words of their cells' bits. */
export const STAMPS = 512;
export const STAMP_WORDS = 1 << 18;

/** How a stamp changes the cells it marks: all of them, only the solid ones, or only the air. */
export const Mode = { all: 0, coat: 1, fill: 2 } as const;

/**
 * A shape put into the cells at once: a box from `min` whose cells it marks with a bit each, x
 * fastest, then z, then y, from word `first` of the stamps' bits. The marked cells become `kind`
 * as `mode` says.
 */
export interface Stamp {
  readonly min: readonly [number, number, number];
  readonly size: readonly [number, number, number];
  readonly kind: number;
  readonly mode: number;
  readonly bits: Uint32Array;
  first: number;
}
export type Shape = Omit<Stamp, 'first'>;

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

/** Calls `visit` for each cell a stamp marks, in world cells, layer by layer up, inside `box` if given. */
export function eachMarked(stamp: Shape, visit: (x: number, y: number, z: number) => void, box?: Box) {
  for (const _ of marking(stamp, visit, box));
}

/** Visits the cells a stamp marks as `eachMarked` does, yielding after each layer. */
function* marking(stamp: Shape, visit: (x: number, y: number, z: number) => void, box?: Box) {
  const [sx, sy, sz] = stamp.size;
  const [mx, my, mz] = stamp.min;
  const [x0, y0, z0, x1, y1, z1] = box ?? [mx, my, mz, mx + sx, my + sy, mz + sz];
  for (let y = Math.max(y0, my); y < Math.min(y1, my + sy); y++) {
    for (let z = Math.max(z0, mz); z < Math.min(z1, mz + sz); z++) {
      for (let x = Math.max(x0, mx); x < Math.min(x1, mx + sx); x++) {
        const bit = x - mx + sx * (z - mz + sz * (y - my));
        if ((stamp.bits[bit >> 5]! >>> (bit & 31)) & 1) visit(x, y, z);
      }
    }
    yield;
  }
}

/** The bit of a map patch's cell that has the cell take its column whole. */
export const WHOLE = 0x80000000;
/** The bit of a map patch's cell that has the cell sink to its column, never rise. */
export const SINKS = 0x40000000;

const REACH = 2 ** 20;
const cellKey = (x: number, y: number, z: number) => ((x + REACH) * (2 * REACH) + z + REACH) * CEILING + y;
/**
 * Edits and edited columns are kept in square chunks of this many columns, so those near a place
 * are found without passing over the rest; a chunk holds whole cells of every level's map.
 */
const CHUNK = 128;
const chunkKey = (x: number, z: number) => (Math.floor(x / CHUNK) + REACH) * 2 * REACH + Math.floor(z / CHUNK) + REACH;
/** A chunk's column not edited. */
const UNEDITED = 0xffffffff;

type Edit = [x: number, y: number, z: number, kind: number];

/** Runs a generator to its end a step at a time, yielding as it yields, and returns its value. */
function* through<T>(steps: Iterator<void, T>) {
  for (let step = steps.next(); ; step = steps.next()) {
    if (step.done) return step.value;
    yield;
  }
}

/**
 * Creates the CPU's view of the cells near the player: the voxel volume as the GPU generated it,
 * with the player's edits laid over it, and the land's height at a column from `landAt` where the
 * volume does not reach it. Edits are kept for the session and handed back to the GPU
 * as words to patch, those made since the last hand-over unless the GPU filled its cells again.
 * Stamps go in a step at a time over the frames, as `work` gives them time.
 */
export function create(landAt: (x: number, z: number) => number | undefined = () => undefined) {
  /** Every edited cell's kind, air included, by chunk. */
  const edits = new Map<number, Map<number, Edit>>();
  let editCount = 0;
  /** Every edited column's packed top, for the levels' maps, by chunk, `UNEDITED` where none was. */
  const columns = new Map<number, Uint32Array>();
  /** Every edited column's top before its first edit, by chunk, -1 where it was not in the volume. */
  const bases = new Map<number, Int16Array>();
  /** The edits and columns changed since the GPU last took them. */
  const freshEdits = new Map<number, Edit>();
  /** For each chunk with columns noted since, a flag to each of its columns noted. */
  const freshColumns = new Map<number, Uint8Array>();
  /** The shapes stamped, in order, laid under the edits. */
  const stamps: Stamp[] = [];
  /** The top of the highest cell set in each chunk, for `raisedWithin`. */
  const raised = new Map<number, number>();
  let stampWords = 0;
  /** The stamps waiting to go in, each a step at a time. */
  const jobs: Generator<void, void>[] = [];
  let voxels: Uint8Array | undefined;
  /** The same cells four at a time, to pass over open air quickly. */
  let words: Uint32Array | undefined;
  let cornerX = 0;
  let cornerZ = 0;
  let floor = 0;
  let stale = false;
  /** Each column's top as `ground` found it, or -1 until it is asked for. */
  const tops = new Int16Array(VOLUME * VOLUME).fill(-1);

  const inside = (x: number, z: number) => x >= 0 && z >= 0 && x < VOLUME && z < VOLUME;
  const within = (x: number, y: number, z: number) => inside(x - cornerX, z - cornerZ) && y >= floor && y < floor + STOREYS;
  /** The land's height at a column the volume does not reach: its top as last edited, else `landAt`'s. */
  const landOf = (x: number, z: number) => {
    const column = columns.get(chunkKey(x, z))?.[columnAt(x, z)] ?? UNEDITED;
    return column === UNEDITED ? landAt(x, z) : column & HEIGHT_MASK;
  };
  /**
   * A column's top as the volume's search found it, -1 for none: where it lies at the volume's top
   * or under its floor, the land's.
   */
  const settled = (x: number, z: number, found: number) => {
    if (found === floor + STOREYS) return Math.max(found, landOf(x, z) ?? found);
    if (found < 0) return Math.min(landOf(x, z) ?? floor, floor);
    return found;
  };
  const editAt = (x: number, y: number, z: number) => edits.get(chunkKey(x, z))?.get(cellKey(x, y, z));

  function edit(x: number, y: number, z: number, kind: number) {
    const chunk = chunkKey(x, z);
    let held = edits.get(chunk);
    if (!held) edits.set(chunk, (held = new Map()));
    const key = cellKey(x, y, z);
    if (!held.has(key)) editCount++;
    const made: Edit = [x, y, z, kind];
    held.set(key, made);
    freshEdits.set(key, made);
  }

  function get(x: number, y: number, z: number): number {
    if (y < 0) return Kind.stone;
    if (y >= CEILING || !voxels || !inside(x - cornerX, z - cornerZ)) return Kind.air;
    // Over and under the volume the land is solid up to its height
    if (y < floor || y >= floor + STOREYS) return y < (landOf(x, z) ?? floor) ? Kind.stone : Kind.air;
    return voxels[x - cornerX + VOLUME * (z - cornerZ + VOLUME * (y - floor))]!;
  }

  function put(x: number, y: number, z: number, kind: number) {
    if (voxels && within(x, y, z)) voxels[x - cornerX + VOLUME * (z - cornerZ + VOLUME * (y - floor))] = kind;
  }

  /**
   * Puts a stamp into the volume, as the GPU's kernel does, a layer a step, telling `changed` of
   * each cell it takes; inside `box` alone if given.
   */
  function pressing(stamp: Shape, changed?: (x: number, y: number, z: number) => void, box?: Box) {
    return marking(
      stamp,
      (x, y, z) => {
        if (y < 0 || y >= CEILING) return;
        const was = get(x, y, z);
        // A coat lies on the ground it bares, not on the trees beside it
        if ((stamp.mode === Mode.coat && (was === Kind.air || woody(was))) || (stamp.mode === Mode.fill && was !== Kind.air)) return;
        put(x, y, z, stamp.kind);
        changed?.(x, y, z);
      },
      box,
    );
  }

  /** Whether a cell is a tree the land grew, which a column's top lies under. */
  const grownAt = (kind: number, x: number, y: number, z: number) => woody(kind) && !editAt(x, y, z);

  const columnAt = (x: number, z: number) => (z - Math.floor(z / CHUNK) * CHUNK) * CHUNK + x - Math.floor(x / CHUNK) * CHUNK;

  /** Keeps the tops of the columns from `x0, z0` up to `x1, z1` not yet edited, before an edit. */
  function noteBases(x0: number, z0: number, x1: number, z1: number) {
    for (let z = z0; z < z1; z++) {
      for (let x = x0; x < x1; x++) {
        const chunk = chunkKey(x, z);
        let base = bases.get(chunk);
        if (!base) bases.set(chunk, (base = new Int16Array(CHUNK * CHUNK).fill(-1)));
        const at = columnAt(x, z);
        const edited = (columns.get(chunk)?.[at] ?? UNEDITED) !== UNEDITED;
        if (!edited && voxels && inside(x - cornerX, z - cornerZ)) base[at] = ground(x, z);
      }
    }
  }

  /**
   * Notes the tops of the columns from `x0, z0` up to `x1, z1` for the levels' maps, as they now
   * stand, none higher than `under`: each is sought down its column from there, or from its top
   * before if that was higher.
   */
  function noteColumns(x0: number, z0: number, x1: number, z1: number, under = CEILING) {
    for (let z = z0; z < z1; z++) {
      for (let x = x0; x < x1; x++) {
        let top = 0;
        if (voxels && inside(x - cornerX, z - cornerZ)) {
          const at = x - cornerX + VOLUME * (z - cornerZ);
          const was = tops[at]!;
          let found = -1;
          for (let y = Math.min(floor + STOREYS, was < 0 ? CEILING : Math.max(was, under)) - 1; y >= floor && found < 0; y--) {
            const kind = voxels[at + VOLUME * VOLUME * (y - floor)]!;
            if (kind !== Kind.air && !grownAt(kind, x, y, z)) found = y + 1;
          }
          tops[at] = top = settled(x, z, found);
        }
        const chunk = chunkKey(x, z);
        let held = columns.get(chunk);
        if (!held) columns.set(chunk, (held = new Uint32Array(CHUNK * CHUNK).fill(UNEDITED)));
        let fresh = freshColumns.get(chunk);
        if (!fresh) freshColumns.set(chunk, (fresh = new Uint8Array(CHUNK * CHUNK)));
        const at = columnAt(x, z);
        held[at] = top | (get(x, top - 1, z) << KIND_SHIFT);
        fresh[at] = 1;
      }
    }
  }

  /**
   * Finds the tops of the volume's columns not yet known, all at once: a column runs through
   * memory a layer apart, so the layers are read in order from the top instead, four cells at a
   * time over open air.
   */
  function findTops(cells: Uint8Array, words: Uint32Array) {
    let left = 0;
    for (const top of tops) if (top < 0) left++;
    for (let y = STOREYS - 1; y >= 0 && left > 0; y--) {
      const layer = VOLUME * VOLUME * y;
      for (let word = 0; word < (VOLUME * VOLUME) >> 2; word++) {
        if (words[(layer >> 2) + word] === 0) continue;
        for (let at = word * 4; at < word * 4 + 4; at++) {
          const kind = cells[layer + at]!;
          if (kind === Kind.air || tops[at]! >= 0) continue;
          const [x, z] = [cornerX + (at % VOLUME), cornerZ + Math.floor(at / VOLUME)];
          if (grownAt(kind, x, floor + y, z)) continue;
          tops[at] = settled(x, z, floor + y + 1);
          left--;
        }
      }
    }
    for (let at = 0; at < tops.length; at++) if (tops[at]! < 0) tops[at] = settled(cornerX + (at % VOLUME), cornerZ + Math.floor(at / VOLUME), -1);
  }

  /** The top surface of a column, under any tree: the land's own trees, not the ones placed. */
  function ground(x: number, z: number) {
    if (!voxels || !words || !inside(x - cornerX, z - cornerZ)) return 0;
    const at = x - cornerX + VOLUME * (z - cornerZ);
    if (tops[at]! < 0) findTops(voxels, words);
    return tops[at]!;
  }

  /**
   * The patch of a level's map cell from the edited columns under it: a cell most of whose
   * columns were edited, as a crater's are, takes their mean height whole; one they lowered
   * by half a cell or more on the whole, as a small crater does, sinks by that much from the
   * height they stood at; one with columns built up rises to the tallest of them; any other is
   * left as it is. Each carries the kind of the edited column nearest its height.
   */
  function patchOf(level: number, cx: number, cz: number) {
    const side = 1 << level;
    const [x0, z0] = [cx * side, cz * side];
    const chunk = chunkKey(x0, z0);
    const [held, base] = [columns.get(chunk)!, bases.get(chunk)];
    const [lx, lz] = [x0 - Math.floor(x0 / CHUNK) * CHUNK, z0 - Math.floor(z0 / CHUNK) * CHUNK];
    let [count, sum, tallest, known, stood, lowered] = [0, 0, 0, 0, 0, 0];
    let risen: number | undefined;
    for (let z = lz; z < lz + side; z++) {
      for (let x = lx; x < lx + side; x++) {
        const column = held[z * CHUNK + x]!;
        if (column === UNEDITED) continue;
        const height = column & HEIGHT_MASK;
        count++;
        sum += height;
        if (height >= (tallest & HEIGHT_MASK)) tallest = column;
        const was = base?.[z * CHUNK + x] ?? -1;
        if (height > was && height >= ((risen ?? 0) & HEIGHT_MASK)) risen = column;
        if (was < 0) continue;
        known++;
        stood += was;
        lowered += was - height;
      }
    }
    const nearest = (height: number) => {
      let near = tallest;
      for (let z = lz; z < lz + side; z++) {
        for (let x = lx; x < lx + side; x++) {
          const column = held[z * CHUNK + x]!;
          if (column !== UNEDITED && Math.abs((column & HEIGHT_MASK) - height) < Math.abs((near & HEIGHT_MASK) - height)) near = column;
        }
      }
      return (near & ~HEIGHT_MASK) | height;
    };
    if (level === 0) return { column: tallest, mode: 0 };
    if (count * 2 >= side * side) return { column: nearest(Math.round(sum / count)), mode: WHOLE };
    const sunk = lowered / (side * side);
    if (known > 0 && sunk >= 0.5) return { column: nearest(Math.max(0, Math.round(stood / known - sunk))), mode: SINKS };
    return risen === undefined ? undefined : { column: risen, mode: 0 };
  }

  return {
    get,
    ground,
    solid: (x: number, y: number, z: number) => get(x, y, z) !== Kind.air,
    /** Whether a point is in the sea: open, and under its surface. */
    wet: (x: number, y: number, z: number) =>
      y < SEA - DRAFT && get(Math.floor(x), Math.floor(y), Math.floor(z)) === Kind.air,
    /** Whether the volume around the player has arrived from the GPU. */
    get ready() {
      return voxels !== undefined;
    },
    get edited() {
      return editCount;
    },

    set(x: number, y: number, z: number, kind: number) {
      if (y < 0 || y >= CEILING) return;
      noteBases(x, z, x + 1, z + 1);
      edit(x, y, z, kind);
      put(x, y, z, kind);
      noteColumns(x, z, x + 1, z + 1, y + 1);
      if (kind !== Kind.air) raised.set(chunkKey(x, z), Math.max(raised.get(chunkKey(x, z)) ?? 0, y + 1));
      stale = true;
    },

    /** The top of the highest cell set or stamped from `x0, z0` up to `x1, z1`, or 0. */
    raisedWithin(x0: number, z0: number, x1: number, z1: number) {
      let top = 0;
      for (const { min, size } of stamps) {
        if (min[0] < x1 && min[2] < z1 && min[0] + size[0] > x0 && min[2] + size[2] > z0) top = Math.max(top, min[1] + size[1]);
      }
      for (const [chunk, high] of raised) {
        const [x, z] = [(Math.floor(chunk / (2 * REACH)) - REACH) * CHUNK, ((chunk % (2 * REACH)) - REACH) * CHUNK];
        if (x < x1 && z < z1 && x + CHUNK > x0 && z + CHUNK > z0) top = Math.max(top, high);
      }
      return top;
    },

    /** The shapes stamped so far, in order. */
    stamps: stamps as readonly Stamp[],

    /**
     * Stamps the shapes `shaping` makes into the cells, over the edits made before them, which
     * they replace where they mark a cell: a step at a time, as `work` runs, after the stamps
     * asked for before. `then` hears whether they went in, which they do not once the session's
     * stamps are full. `shaping` may yield to spread its own work over the frames too.
     */
    stamp(shaping: Iterator<void, readonly Shape[]> | readonly Shape[], then?: (stamped: boolean) => void) {
      jobs.push(
        (function* () {
          const shapes = Array.isArray(shaping) ? (shaping as readonly Shape[]) : yield* through(shaping as Iterator<void, readonly Shape[]>);
          const needed = shapes.reduce((sum, shape) => sum + shape.bits.length, 0);
          if (stamps.length + shapes.length > STAMPS || stampWords + needed > STAMP_WORDS) return then?.(false);
          for (const shape of shapes) noteBases(shape.min[0], shape.min[2], shape.min[0] + shape.size[0], shape.min[2] + shape.size[2]);
          for (const shape of shapes) {
            // An edit the stamp takes over becomes what the stamp made it: the land generated under
            // it may differ, and the stamp's mode would read it otherwise
            yield* pressing(shape, (x, y, z) => {
              if (editAt(x, y, z)) edit(x, y, z, shape.kind);
            });
          }
          for (const shape of shapes) {
            stamps.push({ ...shape, first: stampWords });
            stampWords += shape.bits.length;
            noteColumns(shape.min[0], shape.min[2], shape.min[0] + shape.size[0], shape.min[2] + shape.size[2], shape.min[1] + shape.size[1]);
          }
          stale = true;
          then?.(true);
        })(),
      );
    },

    /** Runs the stamps' steps waiting for as long as `budget` milliseconds, or until none is left. */
    work(budget = Number.POSITIVE_INFINITY) {
      const began = performance.now();
      while (jobs.length && performance.now() - began < budget) if (jobs[0]!.next().done) jobs.shift();
    },

    /** Whether stamps are waiting to go in. */
    get working() {
      return jobs.length > 0;
    },

    /**
     * Takes the volume the GPU generated with its corner at a column and its floor at a height, and
     * lays the edits over it: the cells both volumes hold come from the one before, which has them
     * already.
     */
    adopt(generated: Uint8Array, x: number, y: number, z: number) {
      const [dx, dy, dz] = [x - cornerX, y - floor, z - cornerZ];
      const held = voxels !== undefined && Math.abs(dx) < VOLUME && Math.abs(dy) < STOREYS && Math.abs(dz) < VOLUME;
      // A column's top stays known while the floor does, for the columns both volumes hold
      const kept = held && dy === 0 ? tops.slice() : undefined;
      tops.fill(-1);
      if (held) {
        const [from, to] = [Math.max(0, dx), Math.min(VOLUME, VOLUME + dx)];
        for (let row = Math.max(0, dz); row < Math.min(VOLUME, VOLUME + dz); row++) {
          if (kept) for (let column = from; column < to; column++) tops[(row - dz) * VOLUME + column - dx] = kept[row * VOLUME + column]!;
          for (let layer = Math.max(0, dy); layer < Math.min(STOREYS, STOREYS + dy); layer++) {
            const old = VOLUME * (row + VOLUME * layer);
            generated.set(voxels!.subarray(old + from, old + to), VOLUME * (row - dz + VOLUME * (layer - dy)) + from - dx);
          }
        }
      }
      const was: Box = [cornerX, floor, cornerZ, cornerX + VOLUME, floor + STOREYS, cornerZ + VOLUME];
      voxels = generated;
      words = new Uint32Array(generated.buffer, generated.byteOffset, generated.length >> 2);
      [cornerX, floor, cornerZ] = [x, y, z];
      // The rest is laid anew, each stamp and edit over the cells the old volume did not hold
      const now: Box = [x, y, z, x + VOLUME, y + STOREYS, z + VOLUME];
      const boxes = held ? outside(now, was) : [now];
      const fresh = (cx: number, cy: number, cz: number) =>
        !held || cx < was[0] || cy < was[1] || cz < was[2] || cx >= was[3] || cy >= was[4] || cz >= was[5];
      for (const stamp of stamps) for (const box of boxes) for (const _ of pressing(stamp, undefined, box));
      for (let cz = Math.floor(z / CHUNK) * CHUNK; cz < z + VOLUME; cz += CHUNK) {
        for (let cx = Math.floor(x / CHUNK) * CHUNK; cx < x + VOLUME; cx += CHUNK) {
          for (const [ex, ey, ez, kind] of edits.get(chunkKey(cx, cz))?.values() ?? []) if (fresh(ex, ey, ez)) put(ex, ey, ez, kind);
        }
      }
    },

    /** Whether an edit was made since the last call. */
    changed() {
      const was = stale;
      stale = false;
      return was;
    },

    /**
     * Writes the edits inside the volume with its corner and floor at `corner` as words to patch,
     * three numbers each: the word, the bytes of it to keep and the kinds to put in the others;
     * every edit there with `all`, as after the volume was filled again, or else those made since
     * the last call. Returns how many.
     */
    voxelEdits(corner: readonly [x: number, y: number, z: number], out: Uint32Array, all = false) {
      const words = new Map<number, number>();
      const write = ([ex, ey, ez, kind]: Edit) => {
        const [x, y, z] = [ex - corner[0], ey - corner[1], ez - corner[2]];
        if (x < 0 || z < 0 || y < 0 || x >= VOLUME || z >= VOLUME || y >= STOREYS) return;
        const cell = x + VOLUME * (z + VOLUME * y);
        let at = words.get(cell >> 2);
        if (at === undefined) {
          if (words.size * 3 >= out.length) return;
          at = words.size * 3;
          words.set(cell >> 2, at);
          out[at] = cell >> 2;
          out[at + 1] = 0xffffffff;
          out[at + 2] = 0;
        }
        const shift = (cell & 3) * 8;
        out[at + 1]! &= ~(0xff << shift);
        out[at + 2] = (out[at + 2]! & ~(0xff << shift)) | (kind << shift);
      };
      if (all) {
        for (let cz = Math.floor(corner[2] / CHUNK) * CHUNK; cz < corner[2] + VOLUME; cz += CHUNK) {
          for (let cx = Math.floor(corner[0] / CHUNK) * CHUNK; cx < corner[0] + VOLUME; cx += CHUNK) {
            for (const made of edits.get(chunkKey(cx, cz))?.values() ?? []) write(made);
          }
        }
      } else for (const made of freshEdits.values()) write(made);
      freshEdits.clear();
      return words.size;
    },

    /**
     * Writes the edited columns as cells of the levels' maps to patch, two numbers each: the cell
     * and its packed column, as `patchOf` makes it, with `WHOLE` or `SINKS` set as it takes it.
     * Every edited cell goes for each level `refilled` has a bit for, as after its map was filled
     * again; those changed since the last call go for the others. Returns how many.
     */
    columnEdits(origins: readonly { x: number; y: number }[], span: number, out: Uint32Array, refilled = 0) {
      let count = 0;
      for (let level = 0; level < origins.length; level++) {
        const all = ((refilled >> level) & 1) !== 0;
        const side = 1 << level;
        const [left, back, reach] = [origins[level]!.x, origins[level]!.y, span << level];
        for (const [chunk, marks] of all ? columns : freshColumns) {
          const held = columns.get(chunk)!;
          const [x0, z0] = [(Math.floor(chunk / (2 * REACH)) - REACH) * CHUNK, ((chunk % (2 * REACH)) - REACH) * CHUNK];
          if (x0 + CHUNK <= left || z0 + CHUNK <= back || x0 >= left + reach || z0 >= back + reach) continue;
          for (let z = 0; z < CHUNK; z += side) {
            for (let x = 0; x < CHUNK; x += side) {
              let marked = false;
              for (let dz = 0; dz < side && !marked; dz++) {
                for (let dx = 0; dx < side && !marked; dx++) marked = all ? held[(z + dz) * CHUNK + x + dx] !== UNEDITED : marks[(z + dz) * CHUNK + x + dx] !== 0;
              }
              const [cx, cz] = [(x0 + x - left) >> level, (z0 + z - back) >> level];
              if (!marked || cx < 0 || cz < 0 || cx >= span || cz >= span || count * 2 >= out.length) continue;
              const cell = (level * span + cz) * span + cx;
              const patch = patchOf(level, (x0 + x) >> level, (z0 + z) >> level);
              if (!patch) continue;
              out[count * 2] = (cell | patch.mode) >>> 0;
              out[count * 2 + 1] = patch.column;
              count++;
            }
          }
        }
      }
      freshColumns.clear();
      return count;
    },
  };
}

export type Blocks = ReturnType<typeof create>;
