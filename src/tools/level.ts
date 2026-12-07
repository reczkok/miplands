import { SIDE } from '../world/bricks.ts';
import { BEDROCK, CEILING, Kind } from '../world/cells.ts';

// Odd widths keep a centre column under the crosshair
export const WIDTHS = [1, 3, 5, 7, 9, 13, 17, 25, 33] as const;
export const WIDEST = WIDTHS.at(-1)!;
export const RUN = 64;
// Include the end corners of a diagonal strip in its bounding box
export const SPAN = RUN + WIDEST + 3;
export const LEAP = 1;

export const Class = { keep: 0, cut: 1, fill: 2, roofed: 3, player: 4, far: 5, drape: 6, out: 7 } as const;
const DRAPE = -1;
export const OUT = -2;

export interface Reads {
  holds(x: number, z: number): boolean;
  within(y: number): boolean;
  // A restored brick can be newer than the CPU volume mirror
  knows(x: number, y: number, z: number): boolean;
  groundNear(x: number, z: number, y: number): number;
  get(x: number, y: number, z: number): number;
  grown(x: number, y: number, z: number): boolean;
  waterAt(x: number, z: number): number | undefined;
  // Half-open bounds of the cells occupied by the player
  player(): readonly [number, number, number, number, number, number];
  changedAt(bx: number, by: number, bz: number): number;
}

export interface Shape {
  readonly x0: number;
  readonly z0: number;
  readonly width: number;
  readonly depth: number;
  // Row-major target heights, or DRAPE for a footprint and OUT beyond its edge
  readonly levels: Int32Array;
  // Select the interval containing this height, or the highest interval beneath it
  readonly aims: Int32Array;
  readonly done: string;
}

export interface Plan extends Shape {
  readonly tops: Int32Array;
  readonly classes: Uint8Array;
  readonly waters: Int32Array;

  readonly cut: number;
  readonly fill: number;
  readonly steep: number;

  readonly blocked: string | undefined;
  readonly waiting: boolean;
  // Vertical change bounds are half-open
  readonly low: number;
  readonly high: number;

  readonly bricks: readonly (readonly [number, number, number])[];
  readonly made: number;
}

const Cell = { open: 0, tree: 1, solid: 2 } as const;
const cellOf = (reads: Pick<Reads, 'get' | 'grown'>, x: number, y: number, z: number) =>
  reads.get(x, y, z) === Kind.air ? Cell.open : reads.grown(x, y, z) ? Cell.tree : Cell.solid;

// Resolve the floor at the aimed height so a stroke under a deck preserves the deck
function shapedOf(reads: Reads, shape: Shape, blocked?: string): Plan {
  const { x0, z0, width, depth, levels, aims, done } = shape;
  const count = width * depth;
  const tops = new Int32Array(count);
  const classes = new Uint8Array(count);
  const waters = new Int32Array(count);
  const [px0, py0, pz0, px1, py1, pz1] = reads.player();
  let [cut, fill, far, waiting, roofs, stands] = [0, 0, false, false, false, false];
  let [low, high] = [CEILING, BEDROCK];

  for (let n = 0; n < count; n++) {
    const level = levels[n]!;
    if (level === OUT) {
      classes[n] = Class.out;
      continue;
    }
    const [x, z] = [x0 + (n % width), z0 + Math.floor(n / width)];
    const top = reads.holds(x, z) ? reads.groundNear(x, z, aims[n]!) : -1;
    tops[n] = top;
    const water = top >= 0 ? reads.waterAt(x, z) : undefined;
    waters[n] = water ? top + Math.ceil(water) : top;
    const span = level === DRAPE ? [top, top] : [Math.min(top, level), Math.max(top, level)];
    if (top < BEDROCK || !reads.within(span[0]! - 1) || !reads.within(span[1]!)) {
      classes[n] = Class.far;
      far = true;
      continue;
    }
    waiting ||= !reads.knows(x, span[0]! - 1, z);
    low = Math.min(low, span[0]! - 1);
    high = Math.max(high, span[1]! + 1);
    if (level === DRAPE) classes[n] = Class.drape;
    else if (top === level) classes[n] = Class.keep;
    else if (top > level) {
      classes[n] = Class.cut;
      cut += top - level;
    } else {
      let roofed = false;
      let stood = false;
      let open = 0;
      for (let y = top; y < level; y++) {
        const cell = cellOf(reads, x, y, z);
        roofed ||= cell === Cell.solid;
        stood ||= x >= px0 && x < px1 && y >= py0 && y < py1 && z >= pz0 && z < pz1;
        if (cell === Cell.open) open++;
      }
      classes[n] = roofed ? Class.roofed : stood ? Class.player : Class.fill;
      roofs ||= roofed;
      stands ||= stood && !roofed;
      if (!roofed && !stood) fill += open;
    }
  }

  let steep = 0;
  const leftAt = (n: number) =>
    classes[n] === Class.keep || classes[n] === Class.cut || classes[n] === Class.fill ? levels[n]! : tops[n]!;
  const shaped = (n: number) => classes[n] !== Class.out && classes[n] !== Class.far && classes[n] !== Class.drape;
  for (let n = 0; n < count; n++) {
    if (!shaped(n)) continue;
    if (n % width < width - 1 && shaped(n + 1) && Math.abs(leftAt(n) - leftAt(n + 1)) > LEAP) steep++;
    if (n + width < count && shaped(n + width) && Math.abs(leftAt(n) - leftAt(n + width)) > LEAP) steep++;
  }

  low = Math.max(BEDROCK, Math.min(low, high));
  high = Math.min(CEILING, high);
  const bricks: [number, number, number][] = [];
  let made = 0;
  for (let bz = Math.floor(z0 / SIDE); bz * SIDE < z0 + depth; bz++) {
    for (let bx = Math.floor(x0 / SIDE); bx * SIDE < x0 + width; bx++) {
      for (let by = Math.floor(low / SIDE); by * SIDE < high; by++) {
        bricks.push([bx, by, bz]);
        made = Math.max(made, reads.changedAt(bx, by, bz));
      }
    }
  }

  const draped = levels.every((level) => level === DRAPE || level === OUT);
  const held = stands ? 'Stand clear' : roofs ? 'Roofed over' : done;
  blocked ??= far ? 'Move closer' : !draped && cut + fill === 0 ? held : undefined;
  return { ...shape, tops, classes, waters, cut, fill, steep, blocked, waiting, low, high, bricks, made };
}

export function planOf(reads: Reads, cx: number, cz: number, aim: number, width: number, level?: number): Plan {
  const half = (width - 1) >> 1;
  const count = width * width;
  return shapedOf(reads, {
    x0: cx - half,
    z0: cz - half,
    width,
    depth: width,
    levels: new Int32Array(count).fill(level ?? DRAPE),
    aims: new Int32Array(count).fill(aim),
    done: 'Already level',
  });
}

export type End = readonly [x: number, top: number, z: number];

// Test the footprint of each grid cell against the strip. A diagonal grade one cell wide
// must stay face-connected, and its rounded heights must agree with both endpoints
export function gradeOf(reads: Reads, a: End, b: End, width: number): Plan {
  const [dx, dz] = [b[0] - a[0], b[2] - a[2]];
  const length = Math.hypot(dx, dz);
  const reach = Math.ceil(width / 2) + 1;
  const [x0, z0] = [Math.min(a[0], b[0]) - reach, Math.min(a[2], b[2]) - reach];
  const [cols, rows] = [Math.abs(dx) + 1 + reach * 2, Math.abs(dz) + 1 + reach * 2];
  const blocked = length === 0 ? 'Same column' : length > RUN ? 'Too far apart' : undefined;
  const levels = new Int32Array(cols * rows).fill(OUT);
  const aims = new Int32Array(cols * rows);
  if (!blocked) {
    const [nx, nz] = [dx / length, dz / length];
    const [across, along] = [(Math.abs(nz) + Math.abs(nx)) / 2, (Math.abs(nx) + Math.abs(nz)) / 2];
    for (let n = 0; n < cols * rows; n++) {
      const [ox, oz] = [x0 + (n % cols) - a[0], z0 + Math.floor(n / cols) - a[2]];
      const [on, off] = [ox * nx + oz * nz, oz * nx - ox * nz];
      if (Math.abs(off) >= width / 2 + across - 1e-6 || on <= -along + 1e-6 || on >= length + along - 1e-6) continue;
      const t = Math.min(1, Math.max(0, on / length));
      levels[n] = Math.round(a[1] + (b[1] - a[1]) * t);
      aims[n] = levels[n]! - 1;
    }
  }
  return shapedOf(reads, { x0, z0, width: cols, depth: rows, levels, aims, done: 'Already graded' }, blocked);
}

export const staleOf = (plan: Plan, reads: Pick<Reads, 'changedAt'>) =>
  plan.bricks.some(([bx, by, bz]) => reads.changedAt(bx, by, bz) > plan.made);

// Carry the old surface material to the new top. Fill around standing trees
export function eachCell(plan: Plan, reads: Pick<Reads, 'get' | 'grown'>, mark: (x: number, y: number, z: number, kind: number) => void) {
  const { x0, z0, width, depth, levels, tops, classes } = plan;
  for (let n = 0; n < width * depth; n++) {
    const kind = classes[n]!;
    if (kind !== Class.cut && kind !== Class.fill) continue;
    const [x, z, top, level] = [x0 + (n % width), z0 + Math.floor(n / width), tops[n]!, levels[n]!];
    const topKind = cellOf(reads, x, top - 1, z) === Cell.solid ? reads.get(x, top - 1, z) : Kind.soil;
    const body = cellOf(reads, x, top - 2, z) === Cell.solid ? reads.get(x, top - 2, z) : topKind;
    if (kind === Class.cut) {
      for (let y = level; y < top; y++) mark(x, y, z, Kind.air);
      if (level - 1 >= BEDROCK) mark(x, level - 1, z, topKind);
    } else {
      for (let y = Math.max(top - 1, BEDROCK); y < level; y++)
        if (cellOf(reads, x, y, z) !== Cell.tree) mark(x, y, z, y === level - 1 ? topKind : body);
    }
  }
}
