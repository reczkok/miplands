import type { Shape } from './blocks.ts';
import { Kind } from './cells.ts';
import { boxShape, columnKey, mark, type House } from './houses.ts';

type V3 = [number, number, number];

/** The square's level part, a square this many cells out from the hearth, with a band of wall a cell wide round it. */
const PLATFORM = 4;
/** The least the land round the square must rise or fall before the square is terraced. */
const RELIEF = 2;
/** How far the steps run out past the square, at most. */
const REACH = 12;

/** A level square's size, its level part `platform` cells out from its middle; and whether a hearth's ring and coals stand at that middle. */
export interface Square {
  platform: number;
  hearth: boolean;
}

/**
 * A level square on sloping ground: the cobbles at the hearth's own level, the bank above cut back
 * behind a stone face and the fall below held by a stone wall with a parapet, and flights of steps
 * from the square out to each door and the shore, so the square opens onto a flat place and every
 * way leaves it by steps. Nothing on ground that rises or falls less than `RELIEF` round the square.
 * The same cut, smaller and without the ring, levels a pad for a common building on a slope, its
 * middle standing where `hearth` stands.
 */
export function terraceOf(hearth: V3, groundAt: (x: number, z: number) => number, houses: readonly House[], toward: readonly (readonly [number, number])[], square: Square = { platform: PLATFORM, hearth: true }): Shape[] {
  const [hx, hz] = [Math.floor(hearth[0]), Math.floor(hearth[2])];
  const level = Math.floor(hearth[1]) - 1;
  const top = (x: number, z: number) => groundAt(x, z) - 1;
  const platform = square.platform;
  const wall = platform + 1;
  let relief = 0;
  for (let n = 0; n < 48; n++) {
    const b = (n / 48) * Math.PI * 2;
    relief = Math.max(relief, Math.abs(top(Math.floor(hx + 0.5 + Math.cos(b) * (wall + 0.3)), Math.floor(hz + 0.5 + Math.sin(b) * (wall + 0.3))) - level));
  }
  if (relief < RELIEF) return [];

  const taken = new Set<number>();
  for (const house of houses) for (const key of house.columns) taken.add(key);
  const span = platform + REACH + 2;
  const min: V3 = [hx - span, level - 24, hz - span];
  const size: V3 = [2 * span + 1, 40, 2 * span + 1];
  const stone = boxShape(min, size, Kind.stone);
  const cobble = boxShape(min, size, Kind.cobble);
  const air = boxShape(min, size, Kind.air);

  // The steps first, so the wall and its parapet leave them open
  const stepped = new Set<number>();
  for (const [tx, tz] of toward) {
    const b = Math.atan2(tz - (hz + 0.5), tx - (hx + 0.5));
    const [cx, cz] = [Math.cos(b), Math.sin(b)];
    for (const side of [-0.5, 0.5]) {
      let at = level;
      let last = -1;
      for (let r = platform + 0.3; r < platform + REACH; r += 0.25) {
        const [x, z] = [Math.floor(hx + 0.5 + cx * r - cz * side), Math.floor(hz + 0.5 + cz * r + cx * side)];
        const key = columnKey(x, z);
        if (key === last) continue;
        last = key;
        if (taken.has(key)) break;
        const ground = top(x, z);
        at = Math.max(at - 1, Math.min(at + 1, ground));
        stepped.add(key);
        for (let y = ground + 1; y <= at; y++) mark(stone, x, y, z);
        for (let y = at + 1; y <= at + 3; y++) mark(air, x, y, z);
        if (at === ground && Math.hypot(x - hx, z - hz) > wall) break;
      }
    }
  }

  // Square, so its walls run straight between their corners
  for (let dz = -wall; dz <= wall; dz++) {
    for (let dx = -wall; dx <= wall; dx++) {
      const r = Math.max(Math.abs(dx), Math.abs(dz));
      const [x, z] = [hx + dx, hz + dz];
      const key = columnKey(x, z);
      if (r > wall || taken.has(key)) continue;
      const ground = top(x, z);
      if (r <= platform) {
        // The level: filled up to it from below, cleared above it, cobbled, but for the hearth's ring and coals
        for (let y = ground + 1; y < level; y++) mark(stone, x, y, z);
        const ring = square.hearth && Math.abs(dx) <= 1 && Math.abs(dz) <= 1;
        if (!square.hearth || dx !== 0 || dz !== 0) mark(cobble, x, level, z);
        for (let y = level + (ring ? 2 : 1); y <= Math.max(level + 6, ground + 1); y++) mark(air, x, y, z);
        continue;
      }
      if (stepped.has(key)) continue;
      if (ground < level) {
        // The wall holding the square up, a parapet on it where the fall is a storey
        for (let y = ground + 1; y <= level; y++) mark(stone, x, y, z);
        if (level - ground >= 2) mark(stone, x, level + 1, z);
      } else if (ground > level) {
        // The bank cut back behind a stone face
        for (let y = level; y <= ground; y++) mark(stone, x, y, z);
      }
    }
  }
  return [air, stone, cobble];
}
