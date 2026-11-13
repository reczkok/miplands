import { CEILING, HEIGHT_MASK, Kind, KIND_SHIFT, SEA, VOLUME } from './cells.ts';

/** How far under a sea-level block's top the water lies, so a shore keeps a lip. */
export const DRAFT = 0.15;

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
  let voxels: Uint8Array | undefined;
  let cornerX = 0;
  let cornerZ = 0;
  let stale = false;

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

  /** Whether a cell is open or part of a tree the land grew, which a column's top passes over. */
  function passed(x: number, y: number, z: number) {
    const kind = get(x, y, z);
    if (kind === Kind.air) return true;
    const grown = kind === Kind.wood || kind === Kind.leaf || (kind >= Kind.fir && kind <= Kind.bark);
    return grown && !edits.has(cellKey(x, y, z));
  }

  /** The top surface of a column, under any tree. */
  function ground(x: number, z: number) {
    let y = CEILING - 1;
    while (y >= 0 && passed(x, y, z)) y--;
    return y + 1;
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
      const top = ground(x, z);
      columns.set(cellKey(x, 0, z), [x, z, top | (get(x, top - 1, z) << KIND_SHIFT)]);
      stale = true;
    },

    /** Takes the volume the GPU generated with its corner at a column, and lays the edits over it. */
    adopt(generated: Uint8Array, x: number, z: number) {
      voxels = generated;
      cornerX = x;
      cornerZ = z;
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
     * and its packed column, the tallest where several fall in one cell. Returns how many.
     */
    columnEdits(origins: readonly { x: number; y: number }[], span: number, out: Uint32Array) {
      const cells = new Map<number, number>();
      for (const [ex, ez, column] of columns.values()) {
        for (let level = 0; level < origins.length; level++) {
          const x = (ex - origins[level]!.x) >> level;
          const z = (ez - origins[level]!.y) >> level;
          if (x < 0 || z < 0 || x >= span || z >= span) continue;
          const cell = (level * span + z) * span + x;
          let at = cells.get(cell);
          if (at === undefined) {
            if (cells.size * 2 >= out.length) continue;
            at = cells.size * 2;
            cells.set(cell, at);
            out[at] = cell;
            out[at + 1] = 0;
          }
          if ((column & HEIGHT_MASK) >= (out[at + 1]! & HEIGHT_MASK)) out[at + 1] = column;
        }
      }
      return cells.size;
    },
  };
}

export type Blocks = ReturnType<typeof create>;
