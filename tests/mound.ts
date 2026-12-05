import { Mode, type Shape, stampIndex } from '../src/world/blocks.ts';

/** A dome of `kind` on the ground at a point that fills only the air: the tests' stamp of a fill, as a brush lays one. */
export function mound(at: readonly number[], radius: number, kind: number): Shape {
  const reach = Math.ceil(radius) + 1;
  const side = reach * 2 + 1;
  const min = [Math.floor(at[0]!) - reach, Math.floor(at[1]!) - reach, Math.floor(at[2]!) - reach] as const;
  const bits = new Uint32Array(Math.ceil((side * side * side) / 32));
  for (let y = 0; y < side; y++) {
    for (let z = 0; z < side; z++) {
      for (let x = 0; x < side; x++) {
        const [dx, dy, dz] = [min[0] + x + 0.5 - at[0]!, min[1] + y + 0.5 - at[1]!, min[2] + z + 0.5 - at[2]!];
        if (dy <= -radius * 0.6 || Math.sqrt(dx * dx + dy * dy * 2.56 + dz * dz) >= radius) continue;
        const bit = stampIndex(x, y, z, side, side);
        bits[bit >> 5]! |= 1 << (bit & 31);
      }
    }
  }
  return { min, size: [side, side, side], kind, mode: Mode.fill, bits };
}
