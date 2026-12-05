import { SIDE } from '../world/bricks.ts';
import { BEDROCK, CEILING, Kind } from '../world/cells.ts';

/**
 * Level and Grade: land cut and filled to a height each column of a shape is given, a square pad
 * at one sampled height or a strip of steps between two. One plan, made on the CPU from the
 * volume, is both what the preview draws and what the stamp lays: `shapedOf` reads each column's
 * floor and classes it, and the brushes' shapes make the plan again as the stamp goes in, so the
 * land takes what the player saw unless it changed in between.
 */

/** The pad's and the strip's widths, odd so each has a centre column. */
export const WIDTHS = [1, 3, 5, 7, 9, 13, 17, 25, 33] as const;
export const WIDEST = WIDTHS.at(-1)!;
/** The longest strip Grade lays, in columns between its ends. */
export const RUN = 64;
/** The most columns across or along a plan's box: a strip's run and width, and the cells either side its corners reach. */
export const SPAN = RUN + WIDEST + 3;
/** The tallest step the player climbs, by a jump: a riser taller than this is flagged. */
export const LEAP = 1;

/**
 * What a plan does to a column: leaves it, already at its height; cuts it down to it; fills it up
 * to it; holds it as it is, under a roof the fill would meet or where the player stands; or, out
 * of the volume, cannot know it. Before a height is set every column drapes the footprint, and a
 * column of the box outside the shape is out.
 */
export const Class = { keep: 0, cut: 1, fill: 2, roofed: 3, player: 4, far: 5, drape: 6, out: 7 } as const;
/** A column's height in a shape when it only drapes the footprint, and outside the shape. */
export const DRAPE = -1;
export const OUT = -2;

/** What a plan reads of the land: the volume and the cells the player stands in. */
export interface Reads {
  holds(x: number, z: number): boolean;
  /** Whether the volume's storeys hold a height. */
  within(y: number): boolean;
  /** Whether the volume holds a cell as the bricks leave it now, not waiting for the GPU's next copy after bricks were put back. */
  knows(x: number, y: number, z: number): boolean;
  groundNear(x: number, z: number, y: number): number;
  get(x: number, y: number, z: number): number;
  /** Whether a cell is a tree the land grew, which a column's top lies under. */
  grown(x: number, y: number, z: number): boolean;
  /** The water's depth over a column's ground, if any. */
  waterAt(x: number, z: number): number | undefined;
  /** The player's cells, from the least corner up to, not including, the greatest. */
  player(): readonly [number, number, number, number, number, number];
  /** When a brick last changed, by the journal's revision. */
  changedAt(bx: number, by: number, bz: number): number;
}

/** A shape: a box of columns from its corner, row by row, with the height each goes to and the height its floor is found by. */
export interface Shape {
  readonly x0: number;
  readonly z0: number;
  readonly width: number;
  readonly depth: number;
  /** Each column's height, the top of the cells it ends at, or `DRAPE` or `OUT`. */
  readonly levels: Int32Array;
  /** Each column's floor is the stretch that holds this height, or the highest under it. */
  readonly aims: Int32Array;
  /** What it says where it would change nothing, the land being as it asks already. */
  readonly done: string;
}

export interface Plan extends Shape {
  /** Each column's top before, its class, and the top of the water over it. */
  readonly tops: Int32Array;
  readonly classes: Uint8Array;
  readonly waters: Int32Array;
  /** The cells from each cut column's level to its top, the open cells the fill lays, and the risers between columns it leaves taller than `LEAP`. */
  readonly cut: number;
  readonly fill: number;
  readonly steep: number;
  /** Why it cannot be applied, or undefined where it can; and whether the volume is still taking bricks put back, so the plan waits for it. */
  readonly blocked: string | undefined;
  readonly waiting: boolean;
  /** The cells it changes lie from `low` up to, not including, `high`. */
  readonly low: number;
  readonly high: number;
  /** The bricks it read, and the newest revision among them when it was made. */
  readonly bricks: readonly (readonly [number, number, number])[];
  readonly made: number;
}

/**
 * What a cell is to a pad, as to Sphere: open, which the fill lays into; a tree the land grew,
 * which the fill builds round, leaving it standing, and the cut takes, the tree crumbling once its
 * foot or trunk goes; or solid, which roofs a fill and gives the kinds it lays.
 */
const Cell = { open: 0, tree: 1, solid: 2 } as const;
const cellOf = (reads: Pick<Reads, 'get' | 'grown'>, x: number, y: number, z: number) =>
  reads.get(x, y, z) === Kind.air ? Cell.open : reads.grown(x, y, z) ? Cell.tree : Cell.solid;

/**
 * The plan for a shape: each column's floor found by its aim, so under a deck the floor changes
 * and the deck stays, then classed by its height. Any column past the volume's backing blocks it.
 */
export function shapedOf(reads: Reads, shape: Shape, blocked?: string): Plan {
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
  // The risers the land is left with between neighbours, along x and along z
  let steep = 0;
  const leftAt = (n: number) => (classes[n] === Class.keep || classes[n] === Class.cut || classes[n] === Class.fill ? levels[n]! : tops[n]!);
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
  // Nothing to change: the player or a roof holds every column that would, else the land is as asked
  const draped = levels.every((level) => level === DRAPE || level === OUT);
  const held = stands ? 'Stand clear' : roofs ? 'Roofed over' : done;
  blocked ??= far ? 'Move closer' : !draped && cut + fill === 0 ? held : undefined;
  return { ...shape, tops, classes, waters, cut, fill, steep, blocked, waiting, low, high, bricks, made };
}

/**
 * Level's plan: a pad `width` wide about column `cx, cz` at `level`, each floor the stretch that
 * holds the aimed cell's height `aim`, or the highest under it. Without a level, the footprint
 * draped on those floors.
 */
export function planOf(reads: Reads, cx: number, cz: number, aim: number, width: number, level?: number): Plan {
  const half = (width - 1) >> 1;
  const count = width * width;
  return shapedOf(reads, { x0: cx - half, z0: cz - half, width, depth: width, levels: new Int32Array(count).fill(level ?? DRAPE), aims: new Int32Array(count).fill(aim), done: 'Already level' });
}

/** An end of a grade: a column and the height its step ends at, the top of the cell marked. */
export type End = readonly [x: number, top: number, z: number];

/**
 * Grade's plan: a strip `width` wide of whole steps from end `a` to end `b`. A column is in the
 * strip where its square meets the band about the line between the ends' middles, so even an
 * oblique strip one wide is joined face to face; its height is the ends' heights at its place
 * along the line, rounded once, so each end keeps its own. Its floor is found from under that
 * height. Ends in one column, or farther apart than `RUN`, cannot be joined.
 */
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
    // How far a cell's square reaches across the line and along it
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

/** Whether a brick the plan read changed since it was made. */
export const staleOf = (plan: Plan, reads: Pick<Reads, 'changedAt'>) => plan.bricks.some(([bx, by, bz]) => reads.changedAt(bx, by, bz) > plan.made);

/**
 * Calls `mark` for each cell the plan changes and the kind it becomes: a cut column's cells over
 * its height emptied and the cell under it given the old top's kind; a filled one's cells up to
 * its height laid with the kind under its old top, the old top's kind on top, round the trees it
 * meets. Where the old top or the cell under it is not solid, soil and then the top's kind stand in.
 */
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
      for (let y = Math.max(top - 1, BEDROCK); y < level; y++) if (cellOf(reads, x, y, z) !== Cell.tree) mark(x, y, z, y === level - 1 ? topKind : body);
    }
  }
}
