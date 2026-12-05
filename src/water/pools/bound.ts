import { type Brick, CLOSED, LEAVE, SIDE, type Tile } from '../../world/bricks.ts';
import { CEILING, Kind, STOREYS, VOLUME } from '../../world/cells.ts';
import { COLUMNS, openToWater } from './schema.ts';

/** The voxels the CPU holds for the generated volume, placed at `x, y, z`. */
export type KnownVoxels = { x: number; y: number; z: number; voxels: Uint8Array };

const FULL_BRICK = (1 << SIDE) - 1;
const brickBands = new WeakMap<Brick, { version: number; columns: Uint16Array }>();

// The three possible inputs to a brick rule: air, tree and other material.
const kinds = Uint8Array.from({ length: 256 }, (_, kind) => kind === Kind.air ? 0 : openToWater(kind) ? 1 : 2);
const solidAnswers = Uint8Array.from({ length: 1 << 15 }, (_, rule) => {
  let packed = 0;
  for (let input = 0; input < 3; input++) {
    const answer = (rule >>> (5 * input)) & LEAVE;
    if (answer === LEAVE ? input === 2 : kinds[answer] === 2) packed |= 1 << input;
  }
  return packed;
});

/** A solid-cell mask per column, for each of the three possible inputs to the rule. */
function bandsOf(brick: Brick) {
  const cached = brickBands.get(brick);
  if (cached?.version === brick.version) return cached.columns;
  const columns = new Uint16Array(COLUMNS * 3);
  const palette = brick.palette.map((rule) => solidAnswers[rule]!);
  const { width, words } = brick;
  if (width === 0) {
    for (let input = 0; input < 3; input++) if ((palette[0]! >>> input) & 1) columns.fill(FULL_BRICK, input * COLUMNS, (input + 1) * COLUMNS);
  } else {
    const mask = (1 << width) - 1;
    for (let y = 0; y < SIDE; y++) {
      for (let column = 0; column < COLUMNS; column++) {
        const bit = (y * COLUMNS + column) * width;
        const value = (words[bit >>> 5]! >>> (bit & 31)) & mask;
        const packed = width === 16 ? solidAnswers[value]! : palette[value]!;
        columns[column]! |= (packed & 1) << y;
        columns[COLUMNS + column]! |= ((packed >>> 1) & 1) << y;
        columns[2 * COLUMNS + column]! |= (packed >>> 2) << y;
      }
    }
  }
  brickBands.set(brick, { version: brick.version, columns });
  return columns;
}

function edgesIn(bits: number) {
  bits -= (bits >>> 1) & 0x5555;
  bits = (bits & 0x3333) + ((bits >>> 2) & 0x3333);
  bits = (bits + (bits >>> 4)) & 0x0f0f;
  return (bits + (bits >>> 8)) & 31;
}

const plane = VOLUME * VOLUME;
const below = (height: number, within: number) => (1 << Math.max(0, Math.min(height, within))) - 1;
const voxelBands = new WeakMap<KnownVoxels, Map<number, Uint16Array>>();

/** Store the tree and material masks of each held brick once per volume. */
function knownBands(base: KnownVoxels, x: number, z: number, floor: number, top: number) {
  const first = x + VOLUME * z + plane * (floor - base.y);
  let cache = voxelBands.get(base);
  if (!cache) voxelBands.set(base, cache = new Map());
  const cached = cache.get(first);
  if (cached) return cached;
  const columns = new Uint16Array(COLUMNS * 2);
  for (let y = 0; y < top - floor; y++) for (let dz = 0; dz < SIDE; dz++) for (let dx = 0; dx < SIDE; dx++) {
    const kind = kinds[base.voxels[first + plane * y + VOLUME * dz + dx]!]!;
    if (kind) columns[(kind - 1) * COLUMNS + dz * SIDE + dx]! |= 1 << y;
  }
  cache.set(first, columns);
  return columns;
}

/** Bounds the full-height directory and every slice, using the generated kinds the CPU holds. */
export function intervalBound(tile: Pick<Tile, 'bricks' | 'open'> | undefined, at?: { x: number; z: number; base: KnownVoxels }) {
  const x = at ? at.x - at.base.x : -1;
  const z = at ? at.z - at.base.z : -1;
  const base = x >= 0 && z >= 0 && x + SIDE <= VOLUME && z + SIDE <= VOLUME ? at?.base : undefined;
  const parts: { floor: number; top: number; bands: Uint16Array; known?: Uint16Array }[] = [];
  tile?.bricks.forEach((brick, storey) => {
    const floor = storey * SIDE;
    if (!brick || floor >= CEILING) return;
    const top = Math.min(floor + SIDE, CEILING);
    const known = base && floor >= base.y && top <= base.y + STOREYS ? knownBands(base, x, z, floor, top) : undefined;
    parts.push({ floor, top, bands: bandsOf(brick), known });
  });
  // An opening cut into generated ground without any rules leaves a single ground interval.
  if (parts.length === 0) return 0;
  const first = parts[0]!.floor;
  const last = parts.at(-1)!.top;
  const exact = base && (first > base.y || (first === 0 && base.y === 0)) && (last < base.y + STOREYS || last === CEILING) && parts.every((part) => part.known);
  let bound = 0;
  for (let column = 0; column < COLUMNS; column++) {
    const opening = tile?.open?.[column] ?? CLOSED;
    const lane = x + (column % SIDE) + VOLUME * (z + Math.floor(column / SIDE));
    if (exact) {
      // Untouched land between and outside the edited bricks is monotone, even with an opening.
      const groundAt = (y: number) => y < opening && kinds[base.voxels[lane + plane * (y - base.y)]!] === 2;
      let previous = first > 0 && groundAt(first - 1);
      let groundRun = first > 0 && opening > 0;
      let runs = Number(groundRun && !previous);
      let from = first;
      for (const { floor, top, bands, known } of parts) {
        if (from < floor) {
          const starts = groundAt(from);
          const ends = groundAt(floor - 1);
          runs += Number((previous || starts) && !ends);
          groundRun ||= starts;
          previous = ends;
        }
        const material = known![COLUMNS + column]!;
        const closed = below(opening - floor, top - floor);
        const tree = known![column]! & closed;
        const other = material & closed;
        const filled = ((bands[column]! & ~(tree | other)) | (bands[COLUMNS + column]! & tree) | (bands[2 * COLUMNS + column]! & other)) & below(top - floor, SIDE);
        groundRun ||= (filled & material) !== 0;
        runs += Number(previous && (filled & 1) === 0);
        runs += edgesIn(filled & ~(filled >>> 1) & below(top - floor - 1, SIDE));
        previous = (filled >>> (top - floor - 1)) !== 0;
        from = top;
      }
      const above = last < CEILING && groundAt(last);
      runs += Number(previous || above);
      bound += Math.max(0, runs - Number(groundRun || above));
      continue;
    }
    let from = 0;
    let lowerSolid = 0;
    let upperSolid = 0;
    let edges = 0;
    let changed = false;
    for (const { floor, top, bands, known } of parts) {
      if (from < floor) {
        edges += upperSolid + (from >= opening ? lowerSolid : Number(opening < floor));
        lowerSolid = Number(floor <= opening);
        upperSolid = 0;
      }
      const length = top - floor;
      const full = below(length, SIDE);
      const closed = below(opening - floor, length);
      const opened = full ^ closed;
      const air = bands[column]!;
      const tree = bands[COLUMNS + column]!;
      const material = bands[2 * COLUMNS + column]!;
      let lower = (material & closed) | (air & opened);
      let upper = ((air | tree) & closed) | (air & opened);
      let upperOpen = full ^ (((air & tree) & closed) | (air & opened));
      if (known) {
        const inTree = known[column]! & closed;
        const inGround = known[COLUMNS + column]! & closed;
        lower = ((air & ~(inTree | inGround)) | (tree & inTree) | (material & inGround)) & full;
        upper = lower;
        upperOpen = full ^ lower;
      }
      const lowerOpen = full ^ lower;
      changed ||= lower !== closed || upper !== 0 || upperOpen !== full;
      edges += (lowerSolid & lowerOpen) | (upperSolid & upperOpen);
      edges += edgesIn((lower & (lowerOpen >>> 1)) | (upper & (upperOpen >>> 1)));
      lowerSolid = lower >>> (length - 1);
      upperSolid = upper >>> (length - 1);
      from = top;
    }
    if (changed) {
      if (from < CEILING) edges += from >= opening ? lowerSolid : Number(opening < CEILING);
      // The sky is above the generated ground. The one edge across the ground height is separate.
      bound += edges + upperSolid + 1;
    }
  }
  return bound;
}
