import { readback, type Frame } from '@typegpu/kit';
import type { d, TgpuRoot } from 'typegpu';
import { GROVE } from '../../world/land.ts';
import { HEIGHT_MASK, KIND_MASK, KIND_SHIFT, SEA, TREE_SHIFT, VOLUME } from '../../world/cells.ts';
import type { Recipes } from '../../world/recipes.ts';
import type { Editor } from './editing.ts';
import { LEVELS, REACH_SLOPE, SPAN, WATERS } from './layout.ts';
import type { Levels } from './levels.ts';
import type { Maps } from './maps.ts';

/** The CPU keeps each level's highest column over tiles of this many of its cells a side. */
const TILE = 16;
const TILES = SPAN / TILE;
/** How far a tree and a cell's rise on it may stand over the column a map holds. */
const TREETOP = 16;

export interface Surface {
  height: number;
  kind: number;
}

/** No rectangle yet: the first one grown into it replaces it. */
const empty = () => [Infinity, Infinity, -Infinity, -Infinity];

/** What the CPU's copy of the levels reads: the maps, where the levels lie, the recipes' trees and the editor. */
export interface FarInputs {
  readonly maps: Maps;
  readonly levels: Levels;
  readonly recipes: Recipes;
  readonly editor: Editor | undefined;
}

/**
 * The CPU's copy of every level's columns, read back as the maps move and as edits are laid over
 * them, for the lay of the land out to the farthest: surfaces, heights and each level's highest
 * land over tiles.
 */
export function create(root: TgpuRoot, { maps, levels, recipes, editor }: FarInputs) {
  const { origins } = levels;
  // Every level's columns, for the CPU to know the lay of the land out to the farthest
  const columnCopies = Array.from({ length: 3 }, () => new Uint32Array(WATERS));
  let farColumns: Uint32Array | undefined;
  const far = readback.create(root, maps.maps, {
    bytes: true,
    size: WATERS * 4,
    decode(bytes): Uint32Array {
      const latest = far.latest;
      const copy = columnCopies.find((columns) => columns !== farColumns && columns !== latest)!;
      copy.set(new Uint32Array(bytes));
      return copy;
    },
  });
  /** Each level's highest column in each tile of `TILE` of its cells a side, worked out as asked. */
  const tileTops = Array.from({ length: LEVELS }, () => new Uint16Array(TILES * TILES));
  const oldTops = new Uint16Array(TILES * TILES);
  /** The levels whose tile tops wait for the columns read last, a bit each. */
  let untiled = 0;
  /** Each level's corner when its tile tops were worked out. */
  const tiledAt = Array.from({ length: LEVELS }, () => [Number.NaN, Number.NaN]);
  /** The levels filled again since the last read was asked for, and since the last one came, a bit each: their every tile works out again. */
  let refilledAsked = 0;
  let refilled = 0;
  /** The columns edits patched in each level's map, in world columns, since the last read was asked for and since the last one came: their tiles work out again. */
  const patchedAsked = Array.from({ length: LEVELS }, empty);
  const patched = Array.from({ length: LEVELS }, empty);
  /** Each level's corner when its columns were read. */
  const farCorners = Array.from({ length: LEVELS }, () => [0, 0]);
  /**
   * What each frame since a read was asked for copied out, by the frame's index: each level's
   * corner and the revision of the bricks laid over the maps. A read takes those of the frame its
   * copy was made in, whichever frame asked for it.
   */
  const copied = new Map<number, { readonly corners: readonly (readonly [number, number])[]; readonly revision: number }>();
  /** The frame the last read was asked for in and the revision laid then, and the frame the last copy read was made in. */
  let askedFrame = -1;
  let askedRevision = 0;
  let readFrame = -1;
  /** The revision of the bricks the columns read last were laid over. */
  let farRevision = 0;

  /**
   * Works out a level's tile tops from the columns read last, its corner at `left, back` and its
   * tiles `tile` cells a side.
   */
  function retile(level: number, left: number, back: number, tile: number) {
    const columns = farColumns!;
    // A level that moved keeps the tops of its tiles inside its old border, as a fill writes only
    // the columns that came in; one that stayed keeps them all
    const origin = tiledAt[level]!;
    const dx = (left - origin[0]!) / tile;
    const dz = (back - origin[1]!) / tile;
    const kept = Math.abs(dx) < TILES && Math.abs(dz) < TILES && ((refilled >> level) & 1) === 0;
    refilled &= ~(1 << level);
    const edges = patched[level]!;
    const [px0, pz0] = [Math.floor((edges[0]! - left) / tile), Math.floor((edges[1]! - back) / tile)];
    const [px1, pz1] = [Math.floor((edges[2]! - 1 - left) / tile), Math.floor((edges[3]! - 1 - back) / tile)];
    edges.splice(0, 4, ...empty());
    if (kept && dx === 0 && dz === 0 && px0 > px1) return;
    const tops = tileTops[level]!;
    if (kept) oldTops.set(tops);
    origin[0] = left;
    origin[1] = back;
    for (let tz = 0; tz < TILES; tz++) {
      for (let tx = 0; tx < TILES; tx++) {
        const ox = tx + dx;
        const oz = tz + dz;
        const fresh = tx >= px0 && tx <= px1 && tz >= pz0 && tz <= pz1;
        if (kept && !fresh && ox > 0 && oz > 0 && ox < TILES - 1 && oz < TILES - 1) {
          tops[tz * TILES + tx] = oldTops[oz * TILES + ox]!;
          continue;
        }
        let top = 0;
        for (let cz = tz * TILE; cz < (tz + 1) * TILE; cz++) {
          const row = (level * SPAN + cz) * SPAN + tx * TILE;
          for (let at = row; at < row + TILE; at++) {
            const height = columns[at]! & HEIGHT_MASK;
            if (height > top) top = height;
          }
        }
        tops[tz * TILES + tx] = top;
      }
    }
  }

  /**
   * The packed column at a point as the finest level that holds it read last, from level 2 out, or
   * undefined before the levels reach the CPU or past the farthest.
   */
  function packedAt(x: number, z: number, finest = 2) {
    if (!farColumns) return undefined;
    for (let level = finest; level < LEVELS; level++) {
      const cx = Math.floor((x - farCorners[level]![0]!) / 2 ** level);
      const cz = Math.floor((z - farCorners[level]![1]!) / 2 ** level);
      if (cx >= 0 && cz >= 0 && cx < SPAN && cz < SPAN) return farColumns[(level * SPAN + cz) * SPAN + cx]!;
    }
    return undefined;
  }

  return {
    far,

    /** The revision of the bricks the maps the CPU reads were laid over. */
    get revision() {
      return farRevision;
    },
    /** The revision of the bricks laid when the last read was asked for. */
    get askedRevision() {
      return askedRevision;
    },

    /** Takes the columns of a read that came, with the corners and revision of the frame it copied in. */
    take() {
      const columns = far.take();
      if (!columns) return;
      farColumns = columns;
      const copy = copied.get(far.latestFrame)!;
      copy.corners.forEach(([x, z], level) => farCorners[level]!.splice(0, 2, x, z));
      farRevision = copy.revision;
      readFrame = far.latestFrame;
      for (const frame of copied.keys()) if (frame <= readFrame) copied.delete(frame);
      untiled = (1 << LEVELS) - 1;
      refilled |= refilledAsked;
      refilledAsked = 0;
      patchedAsked.forEach((asked, level) => {
        const edges = patched[level]!;
        edges.splice(0, 4, Math.min(edges[0]!, asked[0]!), Math.min(edges[1]!, asked[1]!), Math.max(edges[2]!, asked[2]!), Math.max(edges[3]!, asked[3]!));
        asked.splice(0, 4, ...empty());
      });
    },

    /** Notes that `level`'s columns `rect`, from x and y to z and w, filled again, so the next read works their tiles out again. */
    patch(level: number, rect: d.v4i) {
      if (rect.x >= rect.z || rect.y >= rect.w) return;
      const [origin, asked] = [origins[level]!, patchedAsked[level]!];
      const [x0, z0, x1, z1] = [origin.x + (rect.x << level), origin.y + (rect.y << level), origin.x + (rect.z << level), origin.y + (rect.w << level)];
      asked.splice(0, 4, Math.min(asked[0]!, x0), Math.min(asked[1]!, z0), Math.max(asked[2]!, x1), Math.max(asked[3]!, z1));
    },

    /** Asks for a read of the maps as this frame leaves them, the levels in `whole` filled again, with the bricks of revision `laid` laid over them. */
    ask(frame: Frame, whole: number, laid: number) {
      refilledAsked |= whole;
      far.request();
      askedFrame = frame.index;
      askedRevision = laid;
    },

    /** Copies the maps out if a read was asked for, noting what the frame copies: a copy asked for and not yet read is made in this frame or a later one. */
    capture(frame: Frame) {
      if (askedFrame > readFrame) copied.set(frame.index, { corners: origins.map(({ x, y }) => [x, y] as const), revision: editor?.laid ?? 0 });
      far.capture(frame);
    },

    /**
     * The highest land under the volume's columns, its corner at `cornerX, cornerZ`, by level 2's
     * map, with a tree and a cell's rise on it; unbounded until the levels reach the CPU.
     */
    landUnder(cornerX: number, cornerZ: number) {
      if (!farColumns) return Number.POSITIVE_INFINITY;
      let highest = 0;
      for (let z = cornerZ; z < cornerZ + VOLUME; z += 4) {
        for (let x = cornerX; x < cornerX + VOLUME; x += 4) {
          const column = packedAt(x, z);
          if (column === undefined) return Number.POSITIVE_INFINITY;
          highest = Math.max(highest, column & HEIGHT_MASK);
        }
      }
      return highest + TREETOP;
    },

    /**
     * The highest land `level` may draw within `reach` of `x, z` either way, with a tree on it, and
     * the shapes and cells set there; undefined until the levels reach the CPU, or past the
     * columns `level` read last.
     */
    highestWithin(level: number, x: number, z: number, reach: number) {
      if (!farColumns) return undefined;
      const tile = TILE << level;
      const [left, back] = farCorners[level]!;
      const [x0, z0] = [Math.floor((x - reach - left!) / tile), Math.floor((z - reach - back!) / tile)];
      const [x1, z1] = [Math.floor((x + reach - left!) / tile), Math.floor((z + reach - back!) / tile)];
      if (x0 < 0 || z0 < 0 || x1 >= TILES || z1 >= TILES) return undefined;
      if ((untiled >> level) & 1) {
        untiled &= ~(1 << level);
        retile(level, left!, back!, tile);
      }
      let top = 0;
      const tops = tileTops[level]!;
      for (let tz = z0; tz <= z1; tz++) for (let tx = x0; tx <= x1; tx++) top = Math.max(top, tops[tz * TILES + tx]!);
      return Math.max(top + Math.max(TREETOP, recipes.tallest + REACH_SLOPE), editor?.raisedWithin(x - reach, z - reach, x + reach, z + reach) ?? 0);
    },

    /**
     * The surface at a point, the land's or the sea's over water, and the kind of the land's top,
     * to the finest level's cells from level 2 out; undefined until the levels are read back.
     */
    surfaceAt(x: number, z: number): Surface | undefined {
      const column = packedAt(x, z);
      return column === undefined ? undefined : { height: Math.max(column & HEIGHT_MASK, SEA), kind: (column >>> KIND_SHIFT) & KIND_MASK };
    },

    /** Whether a tree stands in the grove at a column, from the level whose cells are groves, or undefined before it is read back. */
    treeAt(x: number, z: number) {
      const column = packedAt(x, z, Math.log2(GROVE));
      return column === undefined ? undefined : column >>> TREE_SHIFT !== 0;
    },

    /** `surfaceAt`'s height alone, with no object made. */
    heightAt(x: number, z: number) {
      const column = packedAt(x, z);
      return column === undefined ? undefined : Math.max(column & HEIGHT_MASK, SEA);
    },

    /** The land's height at a column from the finest level read back, or undefined before any is. */
    landAt(x: number, z: number) {
      const column = packedAt(x, z, 0);
      return column === undefined ? undefined : column & HEIGHT_MASK;
    },
  };
}
