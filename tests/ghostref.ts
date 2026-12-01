import { Mode, stampIndex } from '../src/blocks.ts';
import { BRUSHES, columnsOf, finish, type Land, openOf, readsOf, type Edit, type Tick } from '../src/brushes.ts';
import { Kind, woody } from '../src/cells.ts';
import { Tone } from '../src/ghost.ts';

/**
 * The ghost as rc 937a1d6 laid it on the CPU, frozen here for the face-set tests: its `lay`,
 * `toneLayer` and the ghost's `layer` and `sheets`, unchanged but for returning the faces as
 * strings, `x,y,z,code` each, where `code` packs the direction, tone and outlined sides, for
 * laying a sequence of ticks as one, and for showing a tree's cells a shape laying all replaces
 * with another kind as added, as the commit replaces them.
 */

const STEPS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as const;
const sidesOn = (direction: number) => {
  const [axis, against] = [direction >> 1, direction & 1];
  return [(axis + 1 + against) % 3, (axis + 2 - against) % 3] as const;
};

/**
 * The faces a land brush's ticks' ghost showed, as `lay` laid them, the ticks applied in order to
 * `stroke`, a fresh stroke's edit where missing, a later tick's cell over an earlier's: what the
 * land holds against what the ticks leave.
 */
export function laidFaces(ticks: Tick | readonly Tick[], land: Land, stroke?: Edit): string[] {
  const faces: string[] = [];
  const face = (x: number, y: number, z: number, direction: number, tone: number, edges: number) => faces.push(`${x},${y},${z},${direction | (tone << 3) | (edges << 6)}`);
  const { meet } = readsOf(land);
  const dry: Edit = stroke ?? { land, columns: columnsOf(meet), ticks: 0 };
  const shapes = ('brush' in ticks ? [ticks] : ticks).flatMap((tick) => {
    const laid = finish(BRUSHES.find((each) => each.name === tick.brush)!.shapes(tick, dry));
    dry.ticks++;
    return laid;
  });
  if (shapes.length === 0) return faces;
  const low = [0, 1, 2].map((axis) => Math.min(...shapes.map((shape) => shape.min[axis]!)) - 1);
  const size = [0, 1, 2].map((axis) => Math.max(...shapes.map((shape) => shape.min[axis]! + shape.size[axis]!)) + 1 - low[axis]!);
  const [sx, sy, sz] = size as [number, number, number];
  const tones = new Uint8Array(sx * sy * sz);
  for (const { min, size: [wx, wy, wz], kind, mode, bits } of shapes) {
    for (let cy = 0; cy < wy; cy++) {
      for (let cz = 0; cz < wz; cz++) {
        for (let cx = 0; cx < wx; cx++) {
          const bit = stampIndex(cx, cy, cz, wx, wz);
          if (((bits[bit >> 5]! >>> (bit & 31)) & 1) === 0) continue;
          const [x, y, z] = [min[0] + cx, min[1] + cy, min[2] + cz];
          const solid = land.solid(x, y, z);
          // Laying all, as the column brushes do, a kind over a tree's cell replaces it as it fills air
          const was = land.blocks.holds(x, z) ? land.blocks.get(x, y, z) : Kind.air;
          const fills = !solid || (mode === Mode.all && woody(was) && was !== kind);
          tones[x - low[0]! + sx * (z - low[2]! + sz * (y - low[1]!))] = kind === Kind.air ? (solid ? Tone.remove : 0) : fills ? Tone.add : 0;
        }
      }
    }
  }
  const strides = [1, sx * sz, sx];
  for (let y = 1; y < sy - 1; y++) {
    for (let z = 1; z < sz - 1; z++) {
      for (let x = 1; x < sx - 1; x++) {
        const at = x + sx * (z + sz * y);
        const tone = tones[at]!;
        if (!tone) continue;
        for (let direction = 0; direction < 6; direction++) {
          const out = (direction & 1 ? -1 : 1) * strides[direction >> 1]!;
          if (tones[at + out] === tone) continue;
          const [dx, dy, dz] = STEPS[direction]!;
          if (tone === Tone.add && !tones[at + out] && land.solid(low[0]! + x + dx, low[1]! + y + dy, low[2]! + z + dz)) continue;
          let edges = 0;
          sidesOn(direction).forEach((axis, n) => {
            for (const [bit, sign] of [[0, -1], [1, 1]] as const) {
              const beside = at + sign * strides[axis]!;
              if (tones[beside] !== tone || tones[beside + out] === tone) edges |= 1 << (n * 2 + bit);
            }
          });
          face(low[0]! + x, low[1]! + y, low[2]! + z, direction, tone, edges);
        }
      }
    }
  }
  return faces;
}

/**
 * The faces a water brush's tick's ghost shows: a sheet a column, outlined as `sheets` laid them,
 * over the space the stream pours into there, as `spaceAt` gives it: a pour's on its floor, a
 * drain's on that space's water.
 */
export function sheetFaces(tick: Tick, spaceAt: (x: number, z: number, y: number) => readonly [floor: number, water: number, which: number]): string[] {
  const faces: string[] = [];
  const face = (x: number, y: number, z: number, direction: number, tone: number, edges: number) => faces.push(`${x},${Math.fround(y)},${z},${direction | (tone << 3) | (edges << 6)}`);
  const [ox, oy, oz] = openOf(tick.target);
  const keyOf = (x: number, z: number) => (x + 2 ** 20) * 2 ** 21 + z + 2 ** 20;
  const sheets = new Map<number, readonly [number, number, number]>();
  const most = Math.floor(tick.radius);
  for (let dz = -most; dz <= most; dz++) {
    for (let dx = -most; dx <= most; dx++) {
      if (dx * dx + dz * dz > tick.radius * tick.radius) continue;
      const [cx, cz] = [ox + dx, oz + dz];
      const [floor, water, which] = spaceAt(cx, cz, oy + 0.5);
      if (which < 0) continue;
      if (!tick.inverse) sheets.set(keyOf(cx, cz), [cx, cz, floor]);
      else if (water > 0.02) sheets.set(keyOf(cx, cz), [cx, cz, floor + water]);
    }
  }
  const tone = tick.inverse ? Tone.drain : Tone.water;
  for (const [x, z, height] of sheets.values()) {
    let edges = 0;
    [[0, 1], [1, 0]].forEach(([dx, dz], n) => {
      for (const [bit, sign] of [[0, -1], [1, 1]] as const) {
        const beside = sheets.get(keyOf(x + sign * dx!, z + sign * dz!));
        if (!beside || Math.abs(beside[2] - height) > 0.01) edges |= 1 << (n * 2 + bit);
      }
    });
    face(x, height - 1, z, 2, tone, edges);
    face(x, height, z, 3, tone, ((edges & 3) << 2) | (edges >> 2));
  }
  return faces;
}
