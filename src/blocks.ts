import { CEILING, HEIGHT_MASK, Kind, KIND_SHIFT, SEA, VOLUME } from './cells.ts';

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

/** Calls `visit` for each cell a stamp marks, in world cells. */
export function eachMarked(stamp: Omit<Stamp, 'first'>, visit: (x: number, y: number, z: number) => void) {
  const [sx, sy, sz] = stamp.size;
  for (let bit = 0; bit < sx * sy * sz; bit++) {
    if (((stamp.bits[bit >> 5]! >>> (bit & 31)) & 1) === 0) continue;
    visit(stamp.min[0] + (bit % sx), stamp.min[1] + Math.floor(bit / (sx * sz)), stamp.min[2] + (Math.floor(bit / sx) % sz));
  }
}

/** The bit of a map patch's cell that has the cell take its column whole. */
export const WHOLE = 0x80000000;

const REACH = 2 ** 20;
const cellKey = (x: number, y: number, z: number) =>
  ((x + REACH) * (2 * REACH) + z + REACH) * CEILING + y;

/**
 * Creates the CPU's view of the cells near the player: the voxel volume as the GPU generated it,
 * with the player's edits laid over it. Edits are kept for the session and handed back to the GPU
 * as words to patch.
 */
export function create() {
  /** Every edited cell's kind, air included. */
  const edits = new Map<number, [x: number, y: number, z: number, kind: number]>();
  /** Every edited column's packed top, for the levels' maps. */
  const columns = new Map<number, [x: number, z: number, column: number]>();
  /** The shapes stamped, in order, laid under the edits. */
  const stamps: Stamp[] = [];
  let stampWords = 0;
  let voxels: Uint8Array | undefined;
  /** The same cells four at a time, to pass over open air quickly. */
  let words: Uint32Array | undefined;
  let cornerX = 0;
  let cornerZ = 0;
  let stale = false;
  /** Each column's top as `ground` found it, or -1 until it is asked for. */
  const tops = new Int16Array(VOLUME * VOLUME).fill(-1);

  const inside = (x: number, z: number) => x >= 0 && z >= 0 && x < VOLUME && z < VOLUME;

  function get(x: number, y: number, z: number): number {
    if (y < 0) return Kind.stone;
    if (y >= CEILING || !voxels || !inside(x - cornerX, z - cornerZ)) return Kind.air;
    return voxels[x - cornerX + VOLUME * (z - cornerZ + VOLUME * y)]!;
  }

  function put(x: number, y: number, z: number, kind: number) {
    if (voxels && inside(x - cornerX, z - cornerZ)) {
      voxels[x - cornerX + VOLUME * (z - cornerZ + VOLUME * y)] = kind;
    }
  }

  /** Puts a stamp into the volume, as the GPU's kernel does, telling `changed` of each cell it takes. */
  function press(stamp: Stamp, changed?: (x: number, y: number, z: number) => void) {
    eachMarked(stamp, (x, y, z) => {
      if (y < 0 || y >= CEILING) return;
      const was = get(x, y, z);
      if ((stamp.mode === Mode.coat && was === Kind.air) || (stamp.mode === Mode.fill && was !== Kind.air)) return;
      put(x, y, z, stamp.kind);
      changed?.(x, y, z);
    });
  }

  /** Whether a cell is a tree the land grew, which a column's top lies under. */
  const grownAt = (kind: number, x: number, y: number, z: number) =>
    (kind === Kind.wood || kind === Kind.leaf || (kind >= Kind.fir && kind <= Kind.bark)) && !edits.has(cellKey(x, y, z));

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
          for (let y = Math.min(CEILING, was < 0 ? CEILING : Math.max(was, under)) - 1; y >= 0 && top === 0; y--) {
            const kind = voxels[at + VOLUME * VOLUME * y]!;
            if (kind !== Kind.air && !grownAt(kind, x, y, z)) top = y + 1;
          }
          tops[at] = top;
        }
        columns.set(cellKey(x, 0, z), [x, z, top | (get(x, top - 1, z) << KIND_SHIFT)]);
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
    for (let y = CEILING - 1; y >= 0 && left > 0; y--) {
      const layer = VOLUME * VOLUME * y;
      for (let word = 0; word < (VOLUME * VOLUME) >> 2; word++) {
        if (words[(layer >> 2) + word] === 0) continue;
        for (let at = word * 4; at < word * 4 + 4; at++) {
          const kind = cells[layer + at]!;
          if (kind === Kind.air || tops[at]! >= 0) continue;
          if (grownAt(kind, cornerX + (at % VOLUME), y, cornerZ + Math.floor(at / VOLUME))) continue;
          tops[at] = y + 1;
          left--;
        }
      }
    }
    for (let at = 0; at < tops.length; at++) if (tops[at]! < 0) tops[at] = 0;
  }

  /** The top surface of a column, under any tree: the land's own trees, not the ones placed. */
  function ground(x: number, z: number) {
    if (!voxels || !words || !inside(x - cornerX, z - cornerZ)) return 0;
    const at = x - cornerX + VOLUME * (z - cornerZ);
    if (tops[at]! < 0) findTops(voxels, words);
    return tops[at]!;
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
      return edits.size;
    },

    set(x: number, y: number, z: number, kind: number) {
      if (y < 0 || y >= CEILING) return;
      edits.set(cellKey(x, y, z), [x, y, z, kind]);
      put(x, y, z, kind);
      noteColumns(x, z, x + 1, z + 1, y + 1);
      stale = true;
    },

    /** The shapes stamped so far, in order. */
    stamps: stamps as readonly Stamp[],

    /**
     * Stamps a shape into the cells, over the edits made before it, which it replaces where it
     * marks a cell. Returns false when the session's stamps are full.
     */
    stamp(made: Omit<Stamp, 'first'>) {
      const words = made.bits.length;
      if (stamps.length >= STAMPS || stampWords + words > STAMP_WORDS) return false;
      const stamp = { ...made, first: stampWords };
      stampWords += words;
      stamps.push(stamp);
      // An edit the stamp takes over becomes what the stamp made it: the land generated under it
      // may differ, and the stamp's mode would read it otherwise
      press(stamp, (x, y, z) => {
        if (edits.has(cellKey(x, y, z))) edits.set(cellKey(x, y, z), [x, y, z, stamp.kind]);
      });
      noteColumns(stamp.min[0], stamp.min[2], stamp.min[0] + stamp.size[0], stamp.min[2] + stamp.size[2], stamp.min[1] + stamp.size[1]);
      stale = true;
      return true;
    },

    /** Takes the volume the GPU generated with its corner at a column, and lays the edits over it. */
    adopt(generated: Uint8Array, x: number, z: number) {
      // The columns both volumes hold keep their tops
      const [dx, dz] = [x - cornerX, z - cornerZ];
      const kept = voxels ? tops.slice() : undefined;
      tops.fill(-1);
      for (let row = 0; kept && row < VOLUME; row++) {
        if (!inside(0, row + dz)) continue;
        for (let column = Math.max(0, -dx); column < Math.min(VOLUME, VOLUME - dx); column++) {
          tops[row * VOLUME + column] = kept[(row + dz) * VOLUME + column + dx]!;
        }
      }
      voxels = generated;
      words = new Uint32Array(generated.buffer, generated.byteOffset, generated.length >> 2);
      cornerX = x;
      cornerZ = z;
      for (const stamp of stamps) press(stamp);
      for (const [ex, ey, ez, kind] of edits.values()) put(ex, ey, ez, kind);
    },

    /** Whether an edit was made since the last call. */
    changed() {
      const was = stale;
      stale = false;
      return was;
    },

    /**
     * Writes the edits inside a volume as words to patch, three numbers each: the word, the bytes
     * of it to keep and the kinds to put in the others. Returns how many.
     */
    voxelEdits(corner: readonly [number, number], side: number, out: Uint32Array) {
      const words = new Map<number, number>();
      for (const [ex, y, ez, kind] of edits.values()) {
        const x = ex - corner[0];
        const z = ez - corner[1];
        if (x < 0 || z < 0 || x >= side || z >= side) continue;
        const cell = x + side * (z + side * y);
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
        out[at + 2]! |= kind << shift;
      }
      return words.size;
    },

    /**
     * Writes the edited columns as cells of the levels' maps to patch, two numbers each: the cell
     * and its packed column, the tallest where several fall in one cell. A wider cell whose
     * columns were all edited, as under a crater, has its top bit set: it takes the column whole
     * rather than only rising to it. Returns how many.
     */
    columnEdits(origins: readonly { x: number; y: number }[], span: number, out: Uint32Array) {
      const cells = new Map<number, { at: number; count: number; level: number }>();
      for (const [ex, ez, column] of columns.values()) {
        for (let level = 0; level < origins.length; level++) {
          const x = (ex - origins[level]!.x) >> level;
          const z = (ez - origins[level]!.y) >> level;
          if (x < 0 || z < 0 || x >= span || z >= span) continue;
          const cell = (level * span + z) * span + x;
          let found = cells.get(cell);
          if (found === undefined) {
            if (cells.size * 2 >= out.length) continue;
            found = { at: cells.size * 2, count: 0, level };
            cells.set(cell, found);
            out[found.at] = cell;
            out[found.at + 1] = 0;
          }
          found.count++;
          if ((column & HEIGHT_MASK) >= (out[found.at + 1]! & HEIGHT_MASK)) out[found.at + 1] = column;
        }
      }
      for (const { at, count, level } of cells.values()) if (level > 0 && count === 4 ** level) out[at]! |= WHOLE;
      return cells.size;
    },
  };
}

export type Blocks = ReturnType<typeof create>;
