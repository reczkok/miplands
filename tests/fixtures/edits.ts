import type { Tick } from '../../src/tools/brushes.ts';
import { Kind } from '../../src/world/cells.ts';

export function stoneBall(x: number, y: number, z: number, radius: number, inverse = false): Tick {
  return {
    brush: 'sphere',
    target: { x, y, z, nx: 0, ny: 0, nz: 0 },
    radius,
    strength: 0.5,
    inverse,
    kind: Kind.stone,
  };
}
