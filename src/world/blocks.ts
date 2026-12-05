import * as bricksOf from './bricks.ts';
import { answerOf, type BrickReplacement, brickKey, CELLS, type Delta, LEAVE, lutOf, Mode, NOBODY, type OpeningReplacement, ruleOf, SIDE, type Source } from './bricks.ts';
import { BEDROCK, CEILING, Kind, LEVEL, STOREYS, VOLUME, withKindInWord, woody } from './cells.ts';

export { Mode } from './bricks.ts';

/**
 * A shape put into the cells at once: a box from `min` whose cells it marks with a bit each, x
 * fastest, then z, then y. The marked cells become `kind` as `mode` says.
 */
export interface Shape {
  readonly min: readonly [number, number, number];
  readonly size: readonly [number, number, number];
  readonly kind: number;
  readonly mode: number;
  readonly bits: Uint32Array;
}

/** A box of cells from its least corner up to, not including, its greatest. */
type Box = readonly [x0: number, y0: number, z0: number, x1: number, y1: number, z1: number];

/** The parts of box `a` outside box `b`, as boxes cut along x, then z, then y. */
function outside(a: Box, b: Box): Box[] {
  const parts: Box[] = [];
  const left = [...a];
  for (const axis of [0, 2, 1]) {
    if (b[axis]! > left[axis]!) {
      const part = [...left];
      part[axis + 3] = Math.min(b[axis]!, left[axis + 3]!);
      parts.push(part as unknown as Box);
      left[axis] = part[axis + 3]!;
    }
    if (b[axis + 3]! < left[axis + 3]!) {
      const part = [...left];
      part[axis] = Math.max(b[axis + 3]!, left[axis]!);
      parts.push(part as unknown as Box);
      left[axis + 3] = part[axis]!;
    }
  }
  return parts.filter((part) => part[0] < part[3] && part[1] < part[4] && part[2] < part[5]);
}

/** A cell and the kind to put in it. */
export type Cell = readonly [x: number, y: number, z: number, kind: number];

/** Cells of a brick, by their place in it, and the rules to set them to, as an undo sets them. */
export type Rewrite = readonly [bx: number, by: number, bz: number, cells: Uint16Array, rules: Uint16Array];

/**
 * An edit as the water is asked to admit it, before any of it goes in: the revision it was made
 * over, and the bricks and tiles' openings it would leave where it changes them.
 */
export interface EditDraft {
  readonly revision: number;
  readonly bricks: readonly BrickReplacement[];
  readonly openings: readonly OpeningReplacement[];
}

/**
 * The water's answer to an edit's draft: granted, with the pages it holds for it until `commit`
 * spends them as the edit goes in or `cancel` gives them back; waiting for records room, which
 * leaves the land as it is; or refused whole, the window's listing past its spaces.
 */
export type EditAdmission =
  | { readonly kind: 'granted'; readonly pages: number; commit(): void; cancel(): void }
  | { readonly kind: 'waiting'; readonly reason: 'records-room' }
  | { readonly kind: 'refused'; readonly reason: 'window-spaces' };

/** The point every edit asks before any of it goes in. */
export type Admission = (draft: EditDraft) => Promise<EditAdmission>;

/**
 * The answers an edit hears besides going in: it waits for room, or is refused whole, by the water
 * or because the player asked for another while it waited.
 */
export type Unadmitted = Exclude<EditAdmission, { kind: 'granted' }> | { readonly kind: 'refused'; readonly reason: 'superseded' };

/** The changes the world makes of itself, which no command of the player's supersedes. */
const WORLD: ReadonlySet<Source['cause']> = new Set(['reaction', 'fell', 'sweep']);

/**
 * An edit waiting to go in: its steps, who asked for it, whether its admission is being asked and
 * the answer once it came, whether it has waited for room, whether it was dropped while asked, and
 * whether it is in the bricks, the volume following.
 */
interface Job {
  readonly steps: Generator<Step, unknown, EditAdmission | undefined>;
  readonly asked: Asked<never>;
  asking: boolean;
  answer: EditAdmission | undefined;
  waited: boolean;
  dropped: boolean;
  installed: boolean;
}

/**
 * Who asks for an edit, and what they hear of it: `source` for the journal; `told` when it first
 * waits for room and when it is refused, which ends it; `after` once it is in.
 */
export interface Asked<T = void> {
  readonly source?: Source;
  told?(answer: Unadmitted): void;
  after?(done: T): void;
}

/**
 * A step an edit yields to the work that runs it: a batch done, a wait for the next frame, its
 * draft's admission asked for, or the edit put in the bricks, which nothing drops after.
 */
const HOLD = Symbol('hold');
const INSTALLED = Symbol('installed');
type Step = void | typeof HOLD | typeof INSTALLED | Promise<EditAdmission>;

export const stampIndex = (x: number, y: number, z: number, width: number, depth: number) => x + width * (z + depth * y);

/** Whether a shape marks the cell `x, y, z` of its box, counted from its least corner. */
const marks = (shape: Shape, x: number, y: number, z: number) => {
  const bit = stampIndex(x, y, z, shape.size[0], shape.size[2]);
  return ((shape.bits[bit >> 5]! >>> (bit & 31)) & 1) === 1;
};

/** Calls `visit` for each cell a shape marks, in world cells. */
export function eachMarked(shape: Shape, visit: (x: number, y: number, z: number) => void) {
  const [sx, sy, sz] = shape.size;
  for (let y = 0; y < sy; y++) {
    for (let z = 0; z < sz; z++) for (let x = 0; x < sx; x++) if (marks(shape, x, y, z)) visit(shape.min[0] + x, shape.min[1] + y, shape.min[2] + z);
  }
}

const REACH = 2 ** 20;
/** Offsets of a brick's cells in the CPU volume. */
const brickOffsets = Uint32Array.from({ length: CELLS }, (_, cell) => cell % SIDE + VOLUME * (((cell >> 4) % SIDE) + VOLUME * (cell >> 8)));

/** The highest cell edited is kept for square chunks of this many columns. */
const CHUNK = 128;
const chunkKey = (x: number, z: number) => (Math.floor(x / CHUNK) + REACH) * 2 * REACH + Math.floor(z / CHUNK) + REACH;

/**
 * Creates the CPU's view of the cells near the player: the voxel volume as the GPU generated it,
 * with the rules of the edits' bricks laid over it, and the land's height at a column from
 * `landAt`, the levels' maps as last read, where the volume does not reach it. The bricks are kept
 * for the session, and every change to them goes into their journal. Shapes go in a step at a time
 * over the frames, as `work` gives them time.
 */
export function create(landAt: (x: number, z: number) => number | undefined = () => undefined, admit?: Admission) {
  const bricks = bricksOf.create();
  /** The top of the highest cell set or shaped in each chunk, for `raisedWithin`. */
  const raised = new Map<number, number>();
  /** How many volumes the blocks took from the GPU. */
  let adopted = 0;
  /** How many sliced installs finished applying to the CPU volume. */
  let applied = 0;
  /** The edits waiting to go in, in order, each a step at a time, and the one whose step runs now. */
  let jobs: Job[] = [];
  let running: Job | undefined;
  /** The changes of the edit put in last, and how many of them the volume has taken. */
  let behind: readonly Delta[] = [];
  let taken = 0;
  /**
   * The milliseconds of work left to the frame: `work` gives them, and the edits' steps spend them
   * there, in an edit queued while none waits, and in the microtasks their admissions settle in.
   */
  let left = 0;
  /** A brick's cells a shape marks, by their place in it. */
  const marked = new Uint16Array(CELLS);
  let voxels: Uint8Array | undefined;
  let cornerX = 0;
  let cornerZ = 0;
  let floor = 0;
  /** Whether the next volume from the GPU is taken whole, the bricks laid over all of it, as after bricks were put back. */
  let renew = false;
  /** Each column's top as `ground` found it, or -1 until it is asked for again. */
  let tops = new Int16Array(VOLUME * VOLUME).fill(-1);
  let spareTops = new Int16Array(tops.length);

  const inside = (x: number, z: number) => x >= 0 && z >= 0 && x < VOLUME && z < VOLUME;
  const within = (x: number, y: number, z: number) => inside(x - cornerX, z - cornerZ) && y >= floor && y < floor + STOREYS;
  /**
   * A column's top as the volume's search found it, -1 for none: where it lies at the volume's top
   * or under its floor, the land's.
   */
  const settled = (x: number, z: number, found: number) => {
    if (found === floor + STOREYS) return Math.max(found, landAt(x, z) ?? found);
    if (found < 0) return Math.min(landAt(x, z) ?? floor, floor);
    return found;
  };
  function get(x: number, y: number, z: number): number {
    if (y < 0) return Kind.bedrock;
    if (y >= CEILING || !voxels || !inside(x - cornerX, z - cornerZ)) return Kind.air;
    // Over and under the volume the land is solid up to its height, on the bedrock
    if (y < floor || y >= floor + STOREYS) return y < BEDROCK ? Kind.bedrock : y < (landAt(x, z) ?? floor) ? Kind.stone : Kind.air;
    return voxels[voxelOf(x, y, z)]!;
  }

  /** The place of a cell in the volume, which must hold it. */
  const voxelOf = (x: number, y: number, z: number) => x - cornerX + VOLUME * (z - cornerZ + VOLUME * (y - floor));

  /** Whether a cell is a tree the land grew, which a column's top lies under: its rule leaves trees be. */
  const grownAt = (kind: number, x: number, y: number, z: number) => woody(kind) && answerOf(bricks.ruleAt(x, y, z), kind) === LEAVE;

  /**
   * Lays shapes' rules into a draft's bricks a brick a step, a tile at a time from the middle out:
   * each shape in order over the tile's bricks, an open shape then opening the columns it marks at
   * its top.
   */
  function* laying(shapes: readonly Shape[], source: Source, draft: Draft) {
    const [x0, z0] = [0, 2].map((axis) => Math.min(...shapes.map(({ min }) => Math.floor(min[axis]! / SIDE)))) as [number, number];
    const [x1, z1] = [0, 2].map((axis) => Math.max(...shapes.map(({ min, size }) => Math.ceil((min[axis]! + size[axis]!) / SIDE)))) as [number, number];
    const tiles: [number, number][] = [];
    for (let bz = z0; bz < z1; bz++) for (let bx = x0; bx < x1; bx++) tiles.push([bx, bz]);
    const [cx, cz] = [(x0 + x1 - 1) / 2, (z0 + z1 - 1) / 2];
    tiles.sort(([ax, az], [bx, bz]) => Math.hypot(ax - cx, az - cz) - Math.hypot(bx - cx, bz - cz));
    for (const [bx, bz] of tiles) for (const shape of shapes) yield* layingTile(shape, bx, bz, source, draft);
  }

  /** Lays a shape's rule into one tile of a draft's bricks, from the lowest, then opens the columns an open shape marks there. */
  function* layingTile(shape: Shape, bx: number, bz: number, source: Source, draft: Draft) {
    const store = draft.bricks;
    const [sx, sy, sz] = shape.size;
    const [mx, my, mz] = shape.min;
    if (bx * SIDE >= mx + sx || (bx + 1) * SIDE <= mx || bz * SIDE >= mz + sz || (bz + 1) * SIDE <= mz) return;
    const rule = ruleOf(shape.kind, shape.mode);
    const [y0, y1] = [Math.max(my, BEDROCK), Math.min(my + sy, CEILING)];
    const [xs, xe, zs, ze] = [Math.max(mx, bx * SIDE), Math.min(mx + sx, (bx + 1) * SIDE), Math.max(mz, bz * SIDE), Math.min(mz + sz, (bz + 1) * SIDE)];
    const run = xe - xs;
    const mask = (1 << run) - 1;
    const bx0 = xs - bx * SIDE;
    for (let by = Math.floor(y0 / SIDE); by * SIDE < y1; by++) {
      let count = 0;
      for (let y = Math.max(y0, by * SIDE); y < Math.min(y1, (by + 1) * SIDE); y++) {
        const layer = (y - by * SIDE) * SIDE * SIDE;
        for (let z = zs; z < ze; z++) {
          const bit = stampIndex(xs - mx, y - my, z - mz, sx, sz);
          const word = bit >> 5;
          const shift = bit & 31;
          let row = shape.bits[word]! >>> shift;
          if (shift + run > 32) row |= shape.bits[word + 1]! << (32 - shift);
          row &= mask;
          const first = layer + (z - bz * SIDE) * SIDE + bx0;
          while (row !== 0) {
            marked[count++] = first + 31 - Math.clz32(row & -row);
            row &= row - 1;
          }
        }
      }
      draft.seed(bx, by, bz);
      store.lay(bx, by, bz, marked, count, rule, source);
      if (count) yield;
    }
    if (shape.mode !== Mode.open) return;
    const roof = Math.max(my + sy, BEDROCK);
    const from = new Uint16Array(SIDE * SIDE).fill(bricksOf.CLOSED);
    for (let z = zs; z < ze; z++) {
      for (let x = xs; x < xe; x++) {
        if (!marks(shape, x - mx, sy - 1, z - mz)) continue;
        from[x - bx * SIDE + SIDE * (z - bz * SIDE)] = roof;
      }
    }
    draft.seedTile(bx, bz);
    store.open(bx, bz, from, source);
    yield;
  }

  /**
   * A draft of an edit: copies of the bricks it reaches, and the openings of their tiles, taken as
   * it first reaches each, to lay over without changing the land; the changes it lays, read from
   * its own journal; and what it would leave.
   */
  function draftOf() {
    const revision = bricks.revision;
    const store = bricksOf.create();
    store.keep(bricks.kept);
    const journal = store.reader();
    const seeded = new Set<number>();
    const reached: [number, number, number][] = [];
    const seed = (bx: number, by: number, bz: number) => {
      const key = brickKey(bx, by, bz);
      if (seeded.has(key)) return;
      seeded.add(key);
      reached.push([bx, by, bz]);
      store.seed(bx, by, bz, bricks.brick(bx, by, bz), bricks.tile(bx, bz)?.open);
    };
    const changed = () => reached.filter(([bx, by, bz]) => store.changedAt(bx, by, bz) > 0);
    return {
      bricks: store,
      seed,
      /** Takes every brick of a tile and its opening, which an opening changes. */
      seedTile(bx: number, bz: number) {
        seed(bx, -1, bz);
        bricks.tile(bx, bz)?.bricks.forEach((_, by) => seed(bx, by, bz));
      },
      /** The edit as the water is asked to admit it, copies of what it would leave. */
      asked(): EditDraft {
        const reaches = changed();
        return {
          revision,
          bricks: reaches.filter(([, by]) => by >= 0).map(([bx, by, bz]) => [bx, by, bz, bricksOf.copyOf(store.brick(bx, by, bz))] as const),
          openings: reaches.filter(([, by]) => by < 0).map(([bx, , bz]) => [bx, bz, store.tile(bx, bz)!.open!.slice()] as const),
        };
      },
      /** The changes laid, in order, and the bricks and openings they leave, to put in. */
      staged() {
        const deltas: Delta[] = [];
        journal.take((laid) => void deltas.push(...laid));
        const reaches = changed();
        return {
          deltas,
          bricks: reaches.filter(([, by]) => by >= 0).map(([bx, by, bz]) => [bx, by, bz, store.brick(bx, by, bz)] as const),
          openings: reaches.filter(([, by]) => by < 0).map(([bx, , bz]) => [bx, bz, store.tile(bx, bz)!.open!] as const),
        };
      },
      /** Whether the land changed under the draft since it was begun, so it no longer holds. */
      moved: () => reached.some(([bx, by, bz]) => bricks.changedAt(bx, by, bz) > revision),
    };
  }
  type Draft = ReturnType<typeof draftOf>;

  /**
   * An edit's steps: its draft, made over the land as it is, asked of the admission point before
   * any of it goes in; waiting, the land stays as it is and it asks again a frame later; refused,
   * none of it goes in; granted, it goes in whole, as one revision. A grant whose draft the land
   * changed under since is given back and the draft made again. Returns whether it went in.
   */
  function* admitted(drafting: (draft: Draft) => Generator<void, void>, asked: Asked<never>): Generator<Step, boolean, EditAdmission | undefined> {
    let waited = false;
    for (;;) {
      const draft = draftOf();
      yield* drafting(draft);
      if (!admit) {
        yield* install(draft);
        return true;
      }
      const asking = draft.asked();
      let answer = (yield admit(asking))!;
      while (answer.kind === 'waiting' && !draft.moved()) {
        if (!waited) asked.told?.(answer);
        waited = true;
        yield HOLD;
        if (draft.moved()) break;
        answer = (yield admit(asking))!;
      }
      if (answer.kind === 'refused') {
        asked.told?.(answer);
        return false;
      }
      if (answer.kind === 'granted' && !draft.moved()) {
        answer.commit();
        yield* install(draft);
        return true;
      }
      if (answer.kind === 'granted') answer.cancel();
    }
  }

  /**
   * Puts a draft's edit into the bricks whole, as one revision; then the volume takes its changes
   * a brick a step: each rule laid over the cells it changed, each opening's air, a cell set
   * outright waiting for the next volume the GPU copies out, which the volume then takes whole.
   * Until it has, a read of the volume finds each brick as it was before the edit or after.
   */
  function* install(draft: Draft): Generator<Step, void, EditAdmission | undefined> {
    const { deltas, bricks: staged, openings } = draft.staged();
    bricks.install(deltas, staged, openings);
    yield INSTALLED;
    [behind, taken] = [deltas, 0];
    while (taken < behind.length) {
      take(behind[taken++]!);
      yield;
    }
    behind = [];
    if (deltas.length > 0) applied++;
  }

  /** Lets the volume take every change of the edit put in last, as a volume that moves does first. */
  function catchUp() {
    if (taken >= behind.length) return;
    while (taken < behind.length) take(behind[taken++]!);
    behind = [];
    applied++;
  }

  /** Lays a change of the bricks into the volume. */
  function take(delta: Delta) {
    const [x0, z0] = [delta.bx * SIDE, delta.bz * SIDE];
    forget(x0, z0, x0 + SIDE, z0 + SIDE);
    if (!voxels) return;
    if (delta.opened) {
      const { before, after } = delta.opened;
      for (let column = 0; column < SIDE * SIDE; column++) {
        const [x, z] = [x0 + (column % SIDE), z0 + Math.floor(column / SIDE)];
        if (after[column]! >= before[column]! || !inside(x - cornerX, z - cornerZ)) continue;
        for (let y = Math.max(after[column]!, floor); y < Math.min(before[column]!, floor + STOREYS); y++) voxels[voxelOf(x, y, z)] = Kind.air;
      }
    } else if (delta.op === undefined) renew = true;
    else {
      const y0 = delta.by * SIDE;
      if (x0 + SIDE <= cornerX || z0 + SIDE <= cornerZ || x0 >= cornerX + VOLUME || z0 >= cornerZ + VOLUME || y0 + SIDE <= floor || y0 >= floor + STOREYS) return;
      const lut = lutOf(delta.op);
      if (x0 >= cornerX && x0 + SIDE <= cornerX + VOLUME && z0 >= cornerZ && z0 + SIDE <= cornerZ + VOLUME && y0 >= floor && y0 + SIDE <= floor + STOREYS) {
        const base = voxelOf(x0, y0, z0);
        for (const cell of delta.cells) {
          const at = base + brickOffsets[cell]!;
          voxels[at] = lut[voxels[at]!]!;
        }
      } else {
        for (const cell of delta.cells) {
          const [x, y, z] = [x0 + (cell % SIDE), y0 + (cell >> 8), z0 + ((cell >> 4) % SIDE)];
          if (within(x, y, z)) {
            const at = voxelOf(x, y, z);
            voxels[at] = lut[voxels[at]!]!;
          }
        }
      }
    }
  }

  /**
   * Queues an edit's steps after those before it; one queued while none waits runs at once, as the
   * frame's work left allows. A command of the player's while an edit waits for room drops the
   * player's edits queued, but the earlier ticks of the stroke it is a tick of, and goes before the
   * world's own.
   */
  function queue(steps: Generator<Step, unknown, EditAdmission | undefined>, asked: Asked<never>) {
    const job: Job = { steps, asked, asking: false, answer: undefined, waited: false, dropped: false, installed: false };
    const source = asked.source ?? NOBODY;
    if (WORLD.has(source.cause) || !jobs.some(({ waited }) => waited)) jobs.push(job);
    else supersede(job, source);
    if (admit && jobs.length === 1) advance();
  }

  /**
   * Queues a command after the edit running or asked for now, if that stays, and the earlier ticks
   * of the stroke it is a tick of, and before the world's own edits; and drops the player's others.
   */
  function supersede(job: Job, source: Source) {
    const world = (queued: Job) => WORLD.has((queued.asked.source ?? NOBODY).cause);
    const tick = (queued: Job) => source.cause === 'tick' && queued.asked.source?.cause === 'tick' && queued.asked.source.stroke === source.stroke;
    const stays = (queued: Job) => queued === running || queued.installed || world(queued) || tick(queued);
    const dropped = jobs.filter((queued) => !stays(queued));
    // Keep a dropped asking head in front for one microtask so its tentative reservation cancels before the next edit asks
    const kept = jobs.filter((queued) => stays(queued) || queued.asking);
    const head = kept[0] === jobs[0] && (jobs[0]?.asking || jobs[0] === running || jobs[0]?.installed) ? kept.slice(0, 1) : [];
    const rest = kept.slice(head.length);
    jobs = [...head, ...rest.filter((queued) => !world(queued)), job, ...rest.filter(world)];
    for (const queued of dropped) drop(queued);
  }

  /** Ends a queued edit unlaid, refused as superseded: one whose admission is being asked gives its grant back once it comes. */
  function drop(job: Job) {
    job.dropped = true;
    if (!job.asking) job.steps.return(undefined);
    job.asked.told?.({ kind: 'refused', reason: 'superseded' });
  }

  /**
   * Runs the edits' steps while the frame's work lasts, until none is left or the first waits on its
   * admission, which runs them on as it settles: an admission costs a microtask, not a frame.
   */
  function advance() {
    const end = performance.now() + left;
    try {
      steps(end);
    } finally {
      left = Math.max(0, end - performance.now());
    }
  }

  function steps(end: number) {
    while (jobs.length && performance.now() < end) {
      const job = jobs[0]!;
      if (job.asking) return;
      const answer = job.answer;
      job.answer = undefined;
      running = job;
      let step: IteratorResult<Step, unknown>;
      try {
        step = job.steps.next(answer);
      } finally {
        running = undefined;
      }
      if (step.done) {
        jobs = jobs.filter((queued) => queued !== job);
        continue;
      }
      if (step.value === HOLD) {
        job.waited = true;
        return;
      }
      if (step.value === INSTALLED) {
        job.installed = true;
        continue;
      }
      if (step.value) {
        job.asking = true;
        step.value.then(
          (given) => {
            job.asking = false;
            if (job.dropped) {
              if (given.kind === 'granted') given.cancel();
              job.steps.return(undefined);
              jobs = jobs.filter((queued) => queued !== job);
            } else job.answer = given;
            advance();
          },
          (error: unknown) => {
            // A failed ask drops its job, so the edits queued behind it still run
            console.error('An edit was dropped: its reservation failed.', error);
            job.asking = false;
            job.steps.return(undefined);
            jobs = jobs.filter((queued) => queued !== job);
            advance();
          },
        );
        return;
      }
    }
  }

  /** Marks the chunks a box of cells reaches as edited up to its top, for `raisedWithin`. */
  function raise(min: readonly number[], size: readonly number[]) {
    for (let z = Math.floor(min[2]! / CHUNK) * CHUNK; z < min[2]! + size[2]!; z += CHUNK) {
      for (let x = Math.floor(min[0]! / CHUNK) * CHUNK; x < min[0]! + size[0]!; x += CHUNK) {
        raised.set(chunkKey(x, z), Math.max(raised.get(chunkKey(x, z)) ?? 0, min[1]! + size[1]!));
      }
    }
  }

  /** Lays the bricks' rules, and before them the columns' openings, over the volume's cells in `box`. */
  function layBricks([x0, y0, z0, x1, y1, z1]: Box) {
    const cells = voxels!;
    for (let bz = Math.floor(z0 / SIDE); bz * SIDE < z1; bz++) {
      for (let bx = Math.floor(x0 / SIDE); bx * SIDE < x1; bx++) {
        const tile = bricks.tile(bx, bz);
        if (!tile) continue;
        const [left, back, right, front] = [Math.max(x0, bx * SIDE), Math.max(z0, bz * SIDE), Math.min(x1, (bx + 1) * SIDE), Math.min(z1, (bz + 1) * SIDE)];
        const { open } = tile;
        if (open) {
          for (let z = back; z < front; z++) {
            for (let x = left; x < right; x++) for (let y = Math.max(y0, open[x - bx * SIDE + SIDE * (z - bz * SIDE)]!); y < y1; y++) cells[voxelOf(x, y, z)] = Kind.air;
          }
        }
        for (let by = Math.floor(y0 / SIDE); by * SIDE < y1; by++) {
          const brick = tile.bricks[by];
          if (!brick) continue;
          const { width, words } = brick;
          const luts = width === 16 ? [] : brick.palette.map(lutOf);
          const mask = (1 << width) - 1;
          for (let y = Math.max(y0, by * SIDE); y < Math.min(y1, (by + 1) * SIDE); y++) {
            for (let z = back; z < front; z++) {
              const row = SIDE * (z - bz * SIDE + SIDE * (y - by * SIDE)) - bx * SIDE;
              const at = voxelOf(0, y, z);
              if (width === 0) {
                const lut = luts[0]!;
                for (let x = left; x < right; x++) cells[at + x] = lut[cells[at + x]!]!;
                continue;
              }
              for (let x = left; x < right; x++) {
                const bit = (row + x) * width;
                const index = (words[bit >>> 5]! >>> (bit & 31)) & mask;
                cells[at + x] = (width === 16 ? lutOf(index) : luts[index]!)[cells[at + x]!]!;
              }
            }
          }
        }
      }
    }
  }

  /** The top surface of a column, under any tree: the land's own trees, not the ones placed. */
  function ground(x: number, z: number) {
    if (!voxels || !inside(x - cornerX, z - cornerZ)) return 0;
    const at = x - cornerX + VOLUME * (z - cornerZ);
    if (tops[at]! < 0) {
      let found = -1;
      for (let y = floor + STOREYS - 1; y >= floor && found < 0; y--) {
        const cell = voxels[at + VOLUME * VOLUME * (y - floor)]!;
        if (cell !== Kind.air && !grownAt(cell, x, y, z)) found = y + 1;
      }
      // A top past the volume's floor or roof is the maps', which read a change back frames after it
      if (found < 0 || found === floor + STOREYS) return settled(x, z, found);
      tops[at] = found;
    }
    return tops[at]!;
  }

  /** The top of a column's highest filled cell, trees and all; out of the volume, the land's height. */
  function roof(x: number, z: number) {
    if (!voxels || !inside(x - cornerX, z - cornerZ)) return landAt(x, z);
    const at = x - cornerX + VOLUME * (z - cornerZ);
    for (let y = floor + STOREYS - 1; y >= floor; y--) if (voxels[at + VOLUME * VOLUME * (y - floor)] !== Kind.air) return settled(x, z, y + 1);
    return settled(x, z, -1);
  }

  /**
   * The top surface of the stretch of a column that holds height `y`, else of the highest stretch
   * under it, else of the lowest over it, under any tree as `ground` finds tops: a deck over the
   * column is its own stretch, apart from the ground under it.
   */
  function groundNear(x: number, z: number, y: number) {
    if (!voxels || !inside(x - cornerX, z - cornerZ)) return 0;
    const at = x - cornerX + VOLUME * (z - cornerZ);
    const roofed = floor + STOREYS;
    const solid = (cy: number) => {
      const cell = voxels![at + VOLUME * VOLUME * (cy - floor)]!;
      return cell !== Kind.air && !grownAt(cell, x, cy, z);
    };
    /** The top of the stretch whose lowest known cell is `cy`; one reaching the roof is the maps'. */
    const topOver = (cy: number) => {
      let top = cy + 1;
      while (top < roofed && solid(top)) top++;
      return settled(x, z, top);
    };
    // Down from `y` to the stretch that holds it or the highest under it, walking only the cells between
    let cy = Math.min(Math.max(y, floor - 1), roofed - 1);
    while (cy >= floor && !solid(cy)) cy--;
    if (cy >= floor) return topOver(cy);
    // None at or under it: the lowest over it, which reaches on under the volume's floor
    cy = Math.min(Math.max(y + 1, floor), roofed);
    while (cy < roofed && !solid(cy)) cy++;
    return cy < roofed ? topOver(cy) : settled(x, z, -1);
  }

  /** Forgets the tops of the volume's columns from `x0, z0` up to `x1, z1`, for `ground` to find again. */
  function forget(x0: number, z0: number, x1: number, z1: number) {
    for (let z = Math.max(z0, cornerZ); z < Math.min(z1, cornerZ + VOLUME); z++) {
      for (let x = Math.max(x0, cornerX); x < Math.min(x1, cornerX + VOLUME); x++) tops[x - cornerX + VOLUME * (z - cornerZ)] = -1;
    }
  }

  return {
    get,
    ground,
    groundNear,
    roof,
    /** The land's height at any column, as the levels' maps were last read. */
    top: landAt,
    /** The volume's least corner, `x, y, z`: its corner column and its floor. */
    get corner() {
      return [cornerX, floor, cornerZ] as const;
    },
    /** How many volumes the blocks took from the GPU, which a change to says the volume moved. */
    get adopted() {
      return adopted;
    },
    /** How many sliced edits finished applying to the CPU volume. */
    get settled() {
      return applied;
    },
    /** Whether the volume holds a column. */
    holds: (x: number, z: number) => voxels !== undefined && inside(x - cornerX, z - cornerZ),
    /** Whether the volume holds a cell as its rules leave it now, not waiting on the GPU's next copy or a sliced install. */
    knows: (x: number, y: number, z: number) => voxels !== undefined && !renew && taken >= behind.length && within(x, y, z),
    solid: (x: number, y: number, z: number) => get(x, y, z) !== Kind.air,
    /** Whether a cell holds a tree's wood or leaves as the land grew them, which no edit set. */
    grown: (x: number, y: number, z: number) => grownAt(get(x, y, z), x, y, z),
    /** Whether a point is in the sea: open, and under its surface. */
    wet: (x: number, y: number, z: number) =>
      y < LEVEL && get(Math.floor(x), Math.floor(y), Math.floor(z)) === Kind.air,
    /** Whether the volume around the player has arrived from the GPU. */
    get ready() {
      return voxels !== undefined;
    },
    /** The bricks of rules the edits laid, to read: only an admitted edit changes them. */
    bricks: bricks as Omit<typeof bricks, 'lay' | 'assign' | 'open' | 'reopen' | 'replace' | 'seed' | 'install'>,

    /** The top of the highest cell set or shaped from `x0, z0` up to `x1, z1`, or 0. */
    raisedWithin(x0: number, z0: number, x1: number, z1: number) {
      let top = 0;
      for (const [chunk, high] of raised) {
        const [x, z] = [(Math.floor(chunk / (2 * REACH)) - REACH) * CHUNK, ((chunk % (2 * REACH)) - REACH) * CHUNK];
        if (x < x1 && z < z1 && x + CHUNK > x0 && z + CHUNK > z0) top = Math.max(top, high);
      }
      return top;
    },

    /**
     * Lays the shapes `shaping` makes over the cells, in order, after the shapes asked for before:
     * into the bricks and the volume a step at a time, as `work` runs. `then` hears them once they
     * are in, and the journal hears them as `source`'s. `shaping` may yield to spread its own work
     * over the frames too.
     */
    stamp(shaping: Generator<void, readonly Shape[]> | readonly Shape[], then?: (shapes: readonly Shape[]) => void, asked: Asked<never> = {}) {
      const source = asked.source ?? NOBODY;
      queue(
        (function* (): Generator<Step, void, EditAdmission | undefined> {
          const shapes = 'next' in shaping ? yield* shaping : shaping;
          if (!(yield* admitted((draft) => laying(shapes, source, draft), asked))) return;
          for (const { min, size } of shapes) raise(min, size);
          then?.(shapes);
        })(),
        asked,
      );
    },

    /**
     * Puts kinds in cells once admitted, all of them as one edit, a later cell over an earlier one:
     * as the player places or digs, and as the world changes, such as trees felled.
     * The journal hears each cell as a change of one cell. `asked.after` hears them in.
     */
    place(cells: readonly Cell[], asked: Asked = {}) {
      const source = asked.source ?? NOBODY;
      const putting = cells.filter(([, y]) => y >= BEDROCK && y < CEILING);
      const one = new Uint16Array(1);
      queue(
        (function* (): Generator<Step, void, EditAdmission | undefined> {
          const laid = yield* admitted(function* (draft) {
            for (let n = 0; n < putting.length; n++) {
              const [x, y, z, kind] = putting[n]!;
              const [bx, by, bz] = [Math.floor(x / SIDE), Math.floor(y / SIDE), Math.floor(z / SIDE)];
              one[0] = x - bx * SIDE + SIDE * (z - bz * SIDE + SIDE * (y - by * SIDE));
              draft.seed(bx, by, bz);
              draft.bricks.lay(bx, by, bz, one, 1, ruleOf(kind, Mode.all), source, 'cell');
              if (n % CELLS === CELLS - 1) yield;
            }
          }, asked);
          if (!laid) return;
          for (const [x, y, z, kind] of putting) if (kind !== Kind.air) raised.set(chunkKey(x, z), Math.max(raised.get(chunkKey(x, z)) ?? 0, y + 1));
          asked.after?.();
        })(),
        asked,
      );
    },

    /**
     * Sets cells to rules once admitted, as an undo or a redo does: `rewriting` gives them, over the
     * land as it is when the edit's draft is made, and `asked.after` hears the edit in, whether it
     * set any. The GPU lays them at once; the volume here takes the cells from the next volume the
     * GPU copies out.
     */
    rewrite(rewriting: () => readonly Rewrite[], asked: Asked = {}) {
      const source = asked.source ?? NOBODY;
      let putting: readonly Rewrite[] = [];
      queue(
        (function* (): Generator<Step, void, EditAdmission | undefined> {
          const laid = yield* admitted(function* (draft) {
            putting = rewriting();
            for (let n = 0; n < putting.length; n++) {
              const [bx, by, bz, cells, rules] = putting[n]!;
              draft.seed(bx, by, bz);
              draft.bricks.assign(bx, by, bz, cells, rules, cells.length, source);
              if (n + 1 < putting.length) yield;
            }
          }, asked);
          if (!laid) return;
          for (const [bx, by, bz] of putting) {
            const chunk = chunkKey(bx * SIDE, bz * SIDE);
            raised.set(chunk, Math.max(raised.get(chunk) ?? 0, (by + 1) * SIDE));
          }
          asked.after?.();
        })(),
        asked,
      );
    },

    /** Replays a snapshot of committed bricks and openings into a fresh scene, publishing deltas for GPU and source projections. */
    restore(snapshot: bricksOf.Snapshot) {
      if (snapshot.bricks.length === 0 && snapshot.openings.length === 0) return;
      const deltas: Delta[] = [];
      for (const [bx, bz, open] of snapshot.openings) {
        const before = new Uint16Array(SIDE * SIDE).fill(bricksOf.CLOSED);
        deltas.push({ ...NOBODY, revision: 0, bx, by: -1, bz, op: undefined, laid: 'shape', cells: new Uint16Array(0), before: new Uint16Array(0), after: new Uint16Array(0), opened: { before, after: open.slice() } });
      }
      const scratchCells = new Uint16Array(CELLS);
      const scratchAfter = new Uint16Array(CELLS);
      for (const [bx, by, bz, brick] of snapshot.bricks) {
        if (!brick) continue;
        let count = 0;
        for (let cell = 0; cell < CELLS; cell++) {
          const rule = bricksOf.ruleIn(brick, cell);
          if (rule === bricksOf.IDENTITY) continue;
          scratchCells[count] = cell;
          scratchAfter[count++] = rule;
        }
        if (count === 0) continue;
        const before = new Uint16Array(count).fill(bricksOf.IDENTITY);
        deltas.push({ ...NOBODY, revision: 0, bx, by, bz, op: undefined, laid: 'assign', cells: scratchCells.slice(0, count), before, after: scratchAfter.slice(0, count) });
        const chunk = chunkKey(bx * SIDE, bz * SIDE);
        raised.set(chunk, Math.max(raised.get(chunk) ?? 0, (by + 1) * SIDE));
      }
      if (deltas.length === 0) return;
      bricks.install(deltas, snapshot.bricks, snapshot.openings);
      renew = true;
    },

    /** Runs the edits' steps waiting for as long as `budget` milliseconds, until none is left or the first waits on its admission. */
    work(budget = Number.POSITIVE_INFINITY) {
      left = budget;
      advance();
    },

    /** Whether edits are waiting to go in. */
    get working() {
      return jobs.length > 0;
    },
    /** Whether an edit waits for the water's room. */
    get waiting() {
      return jobs.some(({ waited }) => waited);
    },

    /**
     * Takes the volume the GPU generated with its corner at a column and its floor at a height, and
     * lays the bricks' rules over it: the cells both volumes hold come from the one before, which
     * has them already.
     */
    adopt(generated: Uint8Array, x: number, y: number, z: number) {
      catchUp();
      adopted++;
      const [dx, dy, dz] = [x - cornerX, y - floor, z - cornerZ];
      const held = !renew && voxels !== undefined && Math.abs(dx) < VOLUME && Math.abs(dy) < STOREYS && Math.abs(dz) < VOLUME;
      // A column's top stays known while the floor does, for the columns both volumes hold
      const kept = held && dy === 0 ? tops : undefined;
      if (kept) {
        tops = spareTops;
        spareTops = kept;
      }
      renew = false;
      tops.fill(-1);
      if (held) {
        const [from, to] = [Math.max(0, dx), Math.min(VOLUME, VOLUME + dx)];
        const previous = voxels!;
        // The clipmap moves by whole words. Copy those without making a view for every row
        const aligned = previous.buffer !== generated.buffer &&
          (dx | previous.byteOffset | generated.byteOffset | previous.byteLength | generated.byteLength) % 4 === 0;
        const source = aligned ? new Uint32Array(previous.buffer, previous.byteOffset, previous.byteLength / 4) : undefined;
        const target = aligned ? new Uint32Array(generated.buffer, generated.byteOffset, generated.byteLength / 4) : undefined;
        for (let row = Math.max(0, dz); row < Math.min(VOLUME, VOLUME + dz); row++) {
          if (kept) for (let column = from; column < to; column++) tops[(row - dz) * VOLUME + column - dx] = kept[row * VOLUME + column]!;
          for (let layer = Math.max(0, dy); layer < Math.min(STOREYS, STOREYS + dy); layer++) {
            const old = VOLUME * (row + VOLUME * layer) + from;
            const next = VOLUME * (row - dz + VOLUME * (layer - dy)) + from - dx;
            if (source && target) {
              const start = old / 4;
              const end = start + (to - from) / 4;
              const offset = (next - old) / 4;
              for (let word = start; word < end; word++) target[word + offset] = source[word]!;
            } else generated.set(previous.subarray(old, old + to - from), next);
          }
        }
      }
      const was: Box = [cornerX, floor, cornerZ, cornerX + VOLUME, floor + STOREYS, cornerZ + VOLUME];
      voxels = generated;
      [cornerX, floor, cornerZ] = [x, y, z];
      // The rest is laid anew from the bricks, over the cells the old volume did not hold
      const now: Box = [x, y, z, x + VOLUME, y + STOREYS, z + VOLUME];
      for (const box of held ? outside(now, was) : [now]) layBricks(box);
    },

    /** Takes the next volume the GPU copies out whole, the bricks laid over it, as after the land generated anew where the volume stands. */
    renew() {
      renew = true;
    },

    /**
     * Takes the revisions waiting for `cursor` as the GPU's patches inside the volume with its
     * corner and floor at `corner`: each cell set as a word to patch into `out`, three numbers each,
     * the word, the bytes of it to keep and the kinds to put in the others. A revision whose words
     * `out` has no room left for waits, with those after it, for the next call, unless it is the
     * first, which then goes in as its tiles laid again. Returns how many words, the tiles changed
     * and whether a shape or an assignment went in, so the volume takes the bricks again.
     */
    patches(cursor: bricksOf.Cursor, corner: readonly [x: number, y: number, z: number], out: Uint32Array, tiles: Set<number>) {
      const words = new Map<number, number>();
      let landed = false;
      const cellOf = (delta: Delta) => {
        const index = delta.cells[0]!;
        const [x, y, z] = [delta.bx * SIDE + (index % SIDE) - corner[0], delta.by * SIDE + (index >> 8) - corner[1], delta.bz * SIDE + ((index >> 4) % SIDE) - corner[2]];
        return x >= 0 && z >= 0 && y >= 0 && x < VOLUME && z < VOLUME && y < STOREYS ? x + VOLUME * (z + VOLUME * y) : -1;
      };
      cursor.take((deltas) => {
        const fresh = new Set<number>();
        for (const delta of deltas) {
          if (delta.laid !== 'cell') continue;
          const cell = cellOf(delta);
          if (cell >= 0 && !words.has(cell >> 2)) fresh.add(cell >> 2);
        }
        const fits = (words.size + fresh.size) * 3 <= out.length;
        if (!fits && words.size > 0) return false;
        for (const delta of deltas) {
          tiles.add(bricksOf.tileKey(delta.bx, delta.bz));
          if (delta.laid !== 'cell' || !fits) {
            landed = true;
            continue;
          }
          const cell = cellOf(delta);
          if (cell < 0) continue;
          let at = words.get(cell >> 2);
          if (at === undefined) {
            at = words.size * 3;
            words.set(cell >> 2, at);
            out[at] = cell >> 2;
            out[at + 1] = 0xffffffff;
            out[at + 2] = 0;
          }
          out[at + 1] = withKindInWord(out[at + 1]!, cell & 3, 0);
          out[at + 2] = withKindInWord(out[at + 2]!, cell & 3, delta.op! & LEAVE);
        }
      });
      return { words: words.size, landed };
    },

  };
}

export type Blocks = ReturnType<typeof create>;
