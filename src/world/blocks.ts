import * as bricksOf from './bricks.ts';
import {
  answerOf,
  type BrickReplacement,
  brickKey,
  CELLS,
  type Delta,
  LEAVE,
  lutOf,
  Mode,
  NOBODY,
  type OpeningReplacement,
  ruleOf,
  SIDE,
  SIDE_SHIFT,
  type Source,
} from './bricks.ts';
import { BEDROCK, CEILING, Kind, LEVEL, STOREYS, VOLUME, withKindInWord, woody } from './cells.ts';

export { Mode } from './bricks.ts';

/** Shape mask relative to min. Bits advance along x, then z, then y */
export interface Shape {
  readonly min: readonly [number, number, number];
  readonly size: readonly [number, number, number];
  readonly kind: number;
  readonly mode: number;
  readonly bits: Uint32Array;
}

export type Cell = readonly [x: number, y: number, z: number, kind: number];
export type Rewrite = readonly [bx: number, by: number, bz: number, cells: Uint16Array, rules: Uint16Array];

/** Proposed replacements and the revision they were drafted against */
export interface EditDraft {
  readonly revision: number;
  readonly bricks: readonly BrickReplacement[];
  readonly openings: readonly OpeningReplacement[];
}

/** A grant reserves water pages until commit or cancel. Waiting and refused edits leave the bricks untouched */
export type EditAdmission =
  | { readonly kind: 'granted'; readonly pages: number; commit(): void; cancel(): void }
  | { readonly kind: 'waiting'; readonly reason: 'records-room' }
  | { readonly kind: 'refused'; readonly reason: 'window-spaces' };

export type Admission = (draft: EditDraft) => Promise<EditAdmission>;
export type Unadmitted = Exclude<EditAdmission, { kind: 'granted' }> | { readonly kind: 'refused'; readonly reason: 'superseded' };

/** told runs on the first wait and on refusal. after runs once the edit is installed */
export interface Asked<T = void> {
  readonly source?: Source;
  told?(answer: Unadmitted): void;
  after?(done: T): void;
}

/** HOLD waits for a new frame. After INSTALLED a queued edit cannot be dropped */
const HOLD = Symbol('hold');
const INSTALLED = Symbol('installed');
type Step = void | typeof HOLD | typeof INSTALLED | Promise<EditAdmission>;

/** Player commands cannot supersede these edits */
const WORLD: ReadonlySet<Source['cause']> = new Set(['reaction', 'fell', 'sweep']);

interface Job {
  readonly steps: Generator<Step, unknown, EditAdmission | undefined>;
  readonly asked: Asked<never>;
  asking: boolean;
  answer: EditAdmission | undefined;
  waited: boolean;
  dropped: boolean;
  installed: boolean;
}

/** Cell bounds with an exclusive upper corner */
type Box = readonly [x0: number, y0: number, z0: number, x1: number, y1: number, z1: number];

function outside(a: Box, b: Box): Box[] {
  const parts: Box[] = [];
  const left: [...Box] = [...a];
  for (const axis of [0, 2, 1]) {
    if (b[axis]! > left[axis]!) {
      const part: [...Box] = [...left];
      part[axis + 3] = Math.min(b[axis]!, left[axis + 3]!);
      parts.push(part);
      left[axis] = part[axis + 3]!;
    }
    if (b[axis + 3]! < left[axis + 3]!) {
      const part: [...Box] = [...left];
      part[axis] = Math.max(b[axis + 3]!, left[axis]!);
      parts.push(part);
      left[axis + 3] = part[axis]!;
    }
  }
  return parts.filter((part) => part[0] < part[3] && part[1] < part[4] && part[2] < part[5]);
}

export const stampIndex = (x: number, y: number, z: number, width: number, depth: number) => x + width * (z + depth * y);

const marks = (shape: Shape, x: number, y: number, z: number) => {
  const bit = stampIndex(x, y, z, shape.size[0], shape.size[2]);
  return ((shape.bits[bit >> 5]! >>> (bit & 31)) & 1) === 1;
};

export function eachMarked(shape: Shape, visit: (x: number, y: number, z: number) => void) {
  const [sx, sy, sz] = shape.size;
  for (let y = 0; y < sy; y++) {
    for (let z = 0; z < sz; z++) {
      for (let x = 0; x < sx; x++) {
        if (marks(shape, x, y, z)) visit(shape.min[0] + x, shape.min[1] + y, shape.min[2] + z);
      }
    }
  }
}

/** Offsets into the CPU volume for brick-local cell indices */
const brickOffsets = Uint32Array.from(
  { length: CELLS },
  (_, cell) => (cell % SIDE) + VOLUME * (((cell >> SIDE_SHIFT) % SIDE) + VOLUME * (cell >> (2 * SIDE_SHIFT))),
);

const REACH = 2 ** 20;
/** Track the highest edited cell per horizontal chunk */
const CHUNK = 128;
const chunkKey = (x: number, z: number) => (Math.floor(x / CHUNK) + REACH) * 2 * REACH + Math.floor(z / CHUNK) + REACH;

/** Overlay committed brick rules on the GPU volume. Outside it, read heights from the last map copy */
export function create(landAt: (x: number, z: number) => number | undefined = () => undefined, admit?: Admission) {
  const bricks = bricksOf.create();
  /** Highest edited top per chunk */
  const raised = new Map<number, number>();
  let adopted = 0;
  let applied = 0;

  let jobs: Job[] = [];
  let running: Job | undefined;
  /** Committed deltas still being applied to the CPU volume */
  let behind: readonly Delta[] = [];
  let taken = 0;
  /** Enqueuing and admission callbacks share the current frame's remaining millisecond budget */
  let left = 0;

  const marked = new Uint16Array(CELLS);
  let voxels: Uint8Array | undefined;
  let cornerX = 0;
  let cornerZ = 0;
  let floor = 0;
  /** Force a full replay of brick rules on the next volume copy */
  let renew = false;
  /** Cached ground heights, -1 until queried */
  let tops = new Int16Array(VOLUME * VOLUME).fill(-1);
  let spareTops = new Int16Array(tops.length);

  const inside = (x: number, z: number) => x >= 0 && z >= 0 && x < VOLUME && z < VOLUME;
  const within = (x: number, y: number, z: number) => inside(x - cornerX, z - cornerZ) && y >= floor && y < floor + STOREYS;
  /** At the floor or roof the volume can only bound the height. Consult the map for the rest */
  const settled = (x: number, z: number, found: number) => {
    if (found === floor + STOREYS) return Math.max(found, landAt(x, z) ?? found);
    if (found < 0) return Math.min(landAt(x, z) ?? floor, floor);
    return found;
  };
  function get(x: number, y: number, z: number): number {
    if (y < 0) return Kind.bedrock;
    if (y >= CEILING || !voxels || !inside(x - cornerX, z - cornerZ)) return Kind.air;
    if (y < floor || y >= floor + STOREYS) return y < BEDROCK ? Kind.bedrock : y < (landAt(x, z) ?? floor) ? Kind.stone : Kind.air;
    return voxels[voxelOf(x, y, z)]!;
  }

  const voxelOf = (x: number, y: number, z: number) => x - cornerX + VOLUME * (z - cornerZ + VOLUME * (y - floor));

  /** A tree counts as generated only if its rule preserves that material */
  const grownAt = (kind: number, x: number, y: number, z: number) => woody(kind) && answerOf(bricks.ruleAt(x, y, z), kind) === LEAVE;

  /** Visit tiles from the centre out, preserving shape order within each tile */
  function* laying(shapes: readonly Shape[], source: Source, draft: Draft) {
    const [x0, z0] = [0, 2].map((axis) => Math.min(...shapes.map(({ min }) => Math.floor(min[axis]! / SIDE)))) as [number, number];
    const [x1, z1] = [0, 2].map((axis) => Math.max(...shapes.map(({ min, size }) => Math.ceil((min[axis]! + size[axis]!) / SIDE)))) as [
      number,
      number,
    ];
    const tiles: [number, number][] = [];
    for (let bz = z0; bz < z1; bz++) for (let bx = x0; bx < x1; bx++) tiles.push([bx, bz]);
    const [cx, cz] = [(x0 + x1 - 1) / 2, (z0 + z1 - 1) / 2];
    tiles.sort(([ax, az], [bx, bz]) => Math.hypot(ax - cx, az - cz) - Math.hypot(bx - cx, bz - cz));
    for (const [bx, bz] of tiles) for (const shape of shapes) yield* layingTile(shape, bx, bz, source, draft);
  }

  function* layingTile(shape: Shape, bx: number, bz: number, source: Source, draft: Draft) {
    const store = draft.bricks;
    const [sx, sy, sz] = shape.size;
    const [mx, my, mz] = shape.min;

    if (bx * SIDE >= mx + sx || (bx + 1) * SIDE <= mx || bz * SIDE >= mz + sz || (bz + 1) * SIDE <= mz) return;
    const rule = ruleOf(shape.kind, shape.mode);
    const [y0, y1] = [Math.max(my, BEDROCK), Math.min(my + sy, CEILING)];
    const [xs, xe, zs, ze] = [
      Math.max(mx, bx * SIDE),
      Math.min(mx + sx, (bx + 1) * SIDE),
      Math.max(mz, bz * SIDE),
      Math.min(mz + sz, (bz + 1) * SIDE),
    ];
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

  /** Seed bricks lazily from the live store. A private journal records the proposed edit */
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
      /** Opening a tile can affect all its bricks */
      seedTile(bx: number, bz: number) {
        seed(bx, -1, bz);
        bricks.tile(bx, bz)?.bricks.forEach((_, by) => seed(bx, by, bz));
      },
      asked(): EditDraft {
        const reaches = changed();
        return {
          revision,
          bricks: reaches
            .filter(([, by]) => by >= 0)
            .map(([bx, by, bz]) => [bx, by, bz, bricksOf.copyOf(store.brick(bx, by, bz))] as const),
          openings: reaches.filter(([, by]) => by < 0).map(([bx, , bz]) => [bx, bz, store.tile(bx, bz)!.open!.slice()] as const),
        };
      },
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
      moved: () => reached.some(([bx, by, bz]) => bricks.changedAt(bx, by, bz) > revision),
    };
  }
  type Draft = ReturnType<typeof draftOf>;

  /**
   * Retry waiting edits next frame. If a touched brick changes while admission is pending,
   * cancel any reservation and rebuild the draft against the new revision
   */
  function* admitted(
    drafting: (draft: Draft) => Generator<void, void>,
    asked: Asked<never>,
  ): Generator<Step, boolean, EditAdmission | undefined> {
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
   * Install one journal revision before updating the CPU volume a brick at a time.
   * Direct rule assignments take effect in the next GPU volume copy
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

  /** Finish applying the committed revision before adopting a new volume */
  function catchUp() {
    if (taken >= behind.length) return;
    while (taken < behind.length) take(behind[taken++]!);
    behind = [];
    applied++;
  }

  function take(delta: Delta) {
    const [x0, z0] = [delta.bx * SIDE, delta.bz * SIDE];
    forget(x0, z0, x0 + SIDE, z0 + SIDE);
    if (!voxels) return;
    if (delta.opened) {
      const { before, after } = delta.opened;
      for (let column = 0; column < SIDE * SIDE; column++) {
        const [x, z] = [x0 + (column % SIDE), z0 + Math.floor(column / SIDE)];
        if (after[column]! >= before[column]! || !inside(x - cornerX, z - cornerZ)) continue;
        for (let y = Math.max(after[column]!, floor); y < Math.min(before[column]!, floor + STOREYS); y++)
          voxels[voxelOf(x, y, z)] = Kind.air;
      }
    } else if (delta.op === undefined) renew = true;
    else {
      const y0 = delta.by * SIDE;
      if (
        x0 + SIDE <= cornerX ||
        z0 + SIDE <= cornerZ ||
        x0 >= cornerX + VOLUME ||
        z0 >= cornerZ + VOLUME ||
        y0 + SIDE <= floor ||
        y0 >= floor + STOREYS
      )
        return;
      const lut = lutOf(delta.op);
      if (
        x0 >= cornerX &&
        x0 + SIDE <= cornerX + VOLUME &&
        z0 >= cornerZ &&
        z0 + SIDE <= cornerZ + VOLUME &&
        y0 >= floor &&
        y0 + SIDE <= floor + STOREYS
      ) {
        const base = voxelOf(x0, y0, z0);
        for (const cell of delta.cells) {
          const at = base + brickOffsets[cell]!;
          voxels[at] = lut[voxels[at]!]!;
        }
      } else {
        for (const cell of delta.cells) {
          const [x, y, z] = [x0 + (cell % SIDE), y0 + (cell >> (2 * SIDE_SHIFT)), z0 + ((cell >> SIDE_SHIFT) % SIDE)];
          if (within(x, y, z)) {
            const at = voxelOf(x, y, z);
            voxels[at] = lut[voxels[at]!]!;
          }
        }
      }
    }
  }

  function queue(steps: Generator<Step, unknown, EditAdmission | undefined>, asked: Asked<never>) {
    const job: Job = { steps, asked, asking: false, answer: undefined, waited: false, dropped: false, installed: false };
    const source = asked.source ?? NOBODY;
    if (WORLD.has(source.cause) || !jobs.some(({ waited }) => waited)) jobs.push(job);
    else supersede(job, source);
    if (admit && jobs.length === 1) advance();
  }

  /** Keep the current edit and earlier ticks of the same stroke. Queue the new command before world edits */
  function supersede(job: Job, source: Source) {
    const world = (queued: Job) => WORLD.has((queued.asked.source ?? NOBODY).cause);
    const tick = (queued: Job) =>
      source.cause === 'tick' && queued.asked.source?.cause === 'tick' && queued.asked.source.stroke === source.stroke;
    const stays = (queued: Job) => queued === running || queued.installed || world(queued) || tick(queued);
    const dropped = jobs.filter((queued) => !stays(queued));

    // An outstanding grant must be cancelled before the next job asks for pages
    const kept = jobs.filter((queued) => stays(queued) || queued.asking);
    const head = kept[0] === jobs[0] && (jobs[0]?.asking || jobs[0] === running || jobs[0]?.installed) ? kept.slice(0, 1) : [];
    const rest = kept.slice(head.length);
    jobs = [...head, ...rest.filter((queued) => !world(queued)), job, ...rest.filter(world)];
    for (const queued of dropped) drop(queued);
  }

  function drop(job: Job) {
    job.dropped = true;
    if (!job.asking) job.steps.return(undefined);
    job.asked.told?.({ kind: 'refused', reason: 'superseded' });
  }

  /** Resume in the admission microtask while the frame still has budget */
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

  function raise(min: readonly number[], size: readonly number[]) {
    for (let z = Math.floor(min[2]! / CHUNK) * CHUNK; z < min[2]! + size[2]!; z += CHUNK) {
      for (let x = Math.floor(min[0]! / CHUNK) * CHUNK; x < min[0]! + size[0]!; x += CHUNK) {
        raised.set(chunkKey(x, z), Math.max(raised.get(chunkKey(x, z)) ?? 0, min[1]! + size[1]!));
      }
    }
  }

  /** Apply column openings before brick rules */
  function layBricks([x0, y0, z0, x1, y1, z1]: Box) {
    const cells = voxels!;
    for (let bz = Math.floor(z0 / SIDE); bz * SIDE < z1; bz++) {
      for (let bx = Math.floor(x0 / SIDE); bx * SIDE < x1; bx++) {
        const tile = bricks.tile(bx, bz);
        if (!tile) continue;
        const [left, back, right, front] = [
          Math.max(x0, bx * SIDE),
          Math.max(z0, bz * SIDE),
          Math.min(x1, (bx + 1) * SIDE),
          Math.min(z1, (bz + 1) * SIDE),
        ];
        const { open } = tile;
        if (open) {
          for (let z = back; z < front; z++) {
            for (let x = left; x < right; x++)
              for (let y = Math.max(y0, open[x - bx * SIDE + SIDE * (z - bz * SIDE)]!); y < y1; y++) cells[voxelOf(x, y, z)] = Kind.air;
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

  /** Ground excludes generated trees but includes wood placed by edits */
  function ground(x: number, z: number) {
    if (!voxels || !inside(x - cornerX, z - cornerZ)) return 0;
    const at = x - cornerX + VOLUME * (z - cornerZ);
    if (tops[at]! < 0) {
      let found = -1;
      for (let y = floor + STOREYS - 1; y >= floor && found < 0; y--) {
        const cell = voxels[at + VOLUME * VOLUME * (y - floor)]!;
        if (cell !== Kind.air && !grownAt(cell, x, y, z)) found = y + 1;
      }
      // Map heights can lag edits by several frames, so only cache heights resolved inside the volume
      if (found < 0 || found === floor + STOREYS) return settled(x, z, found);
      tops[at] = found;
    }
    return tops[at]!;
  }

  /** Unlike ground, roof includes tree crowns */
  function roof(x: number, z: number) {
    if (!voxels || !inside(x - cornerX, z - cornerZ)) return landAt(x, z);
    const at = x - cornerX + VOLUME * (z - cornerZ);
    for (let y = floor + STOREYS - 1; y >= floor; y--)
      if (voxels[at + VOLUME * VOLUME * (y - floor)] !== Kind.air) return settled(x, z, y + 1);
    return settled(x, z, -1);
  }

  /**
   * Prefer the solid run containing y, then the nearest below, then the nearest above.
   * A deck and the ground beneath it have separate surfaces
   */
  function groundNear(x: number, z: number, y: number) {
    if (!voxels || !inside(x - cornerX, z - cornerZ)) return 0;
    const at = x - cornerX + VOLUME * (z - cornerZ);
    const roofed = floor + STOREYS;
    const solid = (cy: number) => {
      const cell = voxels![at + VOLUME * VOLUME * (cy - floor)]!;
      return cell !== Kind.air && !grownAt(cell, x, cy, z);
    };
    const topOver = (cy: number) => {
      let top = cy + 1;
      while (top < roofed && solid(top)) top++;
      return settled(x, z, top);
    };

    let cy = Math.min(Math.max(y, floor - 1), roofed - 1);
    while (cy >= floor && !solid(cy)) cy--;
    if (cy >= floor) return topOver(cy);

    cy = Math.min(Math.max(y + 1, floor), roofed);
    while (cy < roofed && !solid(cy)) cy++;
    return cy < roofed ? topOver(cy) : settled(x, z, -1);
  }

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
    /** Height from the last map readback */
    top: landAt,
    get corner() {
      return [cornerX, floor, cornerZ] as const;
    },
    /** Increments on every volume adoption */
    get adopted() {
      return adopted;
    },
    /** Increments when a sliced edit finishes updating the CPU volume */
    get settled() {
      return applied;
    },
    holds: (x: number, z: number) => voxels !== undefined && inside(x - cornerX, z - cornerZ),
    /** True only after pending volume replacement and sliced installation have finished */
    knows: (x: number, y: number, z: number) => voxels !== undefined && !renew && taken >= behind.length && within(x, y, z),
    solid: (x: number, y: number, z: number) => get(x, y, z) !== Kind.air,
    /** Only wood or leaves preserved by the cell's edit rule */
    grown: (x: number, y: number, z: number) => grownAt(get(x, y, z), x, y, z),
    /** Open water below sea level */
    wet: (x: number, y: number, z: number) => y < LEVEL && get(Math.floor(x), Math.floor(y), Math.floor(z)) === Kind.air,
    get ready() {
      return voxels !== undefined;
    },
    /** All writes must pass admission */
    bricks: bricks as Omit<typeof bricks, 'lay' | 'assign' | 'open' | 'reopen' | 'replace' | 'seed' | 'install'>,

    /** Upper bound from the intersecting chunks, or zero */
    raisedWithin(x0: number, z0: number, x1: number, z1: number) {
      let top = 0;
      for (const [chunk, high] of raised) {
        const [x, z] = [(Math.floor(chunk / (2 * REACH)) - REACH) * CHUNK, ((chunk % (2 * REACH)) - REACH) * CHUNK];
        if (x < x1 && z < z1 && x + CHUNK > x0 && z + CHUNK > z0) top = Math.max(top, high);
      }
      return top;
    },

    /** The shape generator can yield across frames. Apply shapes in order and notify after installation */
    stamp(
      shaping: Generator<void, readonly Shape[]> | readonly Shape[],
      then?: (shapes: readonly Shape[]) => void,
      asked: Asked<never> = {},
    ) {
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

    /** One revision for the batch, one delta per cell. Later writes to a cell win */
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
          for (const [x, y, z, kind] of putting)
            if (kind !== Kind.air) raised.set(chunkKey(x, z), Math.max(raised.get(chunkKey(x, z)) ?? 0, y + 1));
          asked.after?.();
        })(),
        asked,
      );
    },

    /** Evaluate rewriting against the current draft. The CPU volume picks up assignments on the next GPU copy */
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

    /** Replays a snapshot of committed bricks and openings into a fresh scene, publishing deltas for GPU and source projections */
    restore(snapshot: bricksOf.Snapshot) {
      if (snapshot.bricks.length === 0 && snapshot.openings.length === 0) return;
      const deltas: Delta[] = [];
      for (const [bx, bz, open] of snapshot.openings) {
        const before = new Uint16Array(SIDE * SIDE).fill(bricksOf.CLOSED);
        deltas.push({
          ...NOBODY,
          revision: 0,
          bx,
          by: -1,
          bz,
          op: undefined,
          laid: 'shape',
          cells: new Uint16Array(0),
          before: new Uint16Array(0),
          after: new Uint16Array(0),
          opened: { before, after: open.slice() },
        });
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
        deltas.push({
          ...NOBODY,
          revision: 0,
          bx,
          by,
          bz,
          op: undefined,
          laid: 'assign',
          cells: scratchCells.slice(0, count),
          before,
          after: scratchAfter.slice(0, count),
        });
        const chunk = chunkKey(bx * SIDE, bz * SIDE);
        raised.set(chunk, Math.max(raised.get(chunk) ?? 0, (by + 1) * SIDE));
      }
      if (deltas.length === 0) return;
      bricks.install(deltas, snapshot.bricks, snapshot.openings);
      renew = true;
    },

    /** Run queued work for up to budget milliseconds */
    work(budget = Number.POSITIVE_INFINITY) {
      left = budget;
      advance();
    },

    get working() {
      return jobs.length > 0;
    },
    get waiting() {
      return jobs.some(({ waited }) => waited);
    },

    /** Reuse edited cells in the overlap and apply brick rules to newly exposed cells */
    adopt(generated: Uint8Array, x: number, y: number, z: number) {
      catchUp();
      adopted++;
      const [dx, dy, dz] = [x - cornerX, y - floor, z - cornerZ];
      const held = !renew && voxels !== undefined && Math.abs(dx) < VOLUME && Math.abs(dy) < STOREYS && Math.abs(dz) < VOLUME;

      // Cached column tops survive horizontal scrolls only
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
        const aligned =
          previous.buffer !== generated.buffer &&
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
      const now: Box = [x, y, z, x + VOLUME, y + STOREYS, z + VOLUME];
      for (const box of held ? outside(now, was) : [now]) layBricks(box);
    },

    /** Replay all brick rules when adopting the next generated volume */
    renew() {
      renew = true;
    },

    /**
     * Each patch is a word index, a mask of bytes to keep, and replacement bytes. Consume whole revisions.
     * Defer one that exceeds the remaining capacity, or relay its tiles if it cannot fit even on its own
     */
    patches(cursor: bricksOf.Cursor, corner: readonly [x: number, y: number, z: number], out: Uint32Array, tiles: Set<number>) {
      const words = new Map<number, number>();
      let landed = false;
      const cellOf = (delta: Delta) => {
        const index = delta.cells[0]!;
        const [x, y, z] = [
          delta.bx * SIDE + (index % SIDE) - corner[0],
          delta.by * SIDE + (index >> (2 * SIDE_SHIFT)) - corner[1],
          delta.bz * SIDE + ((index >> SIDE_SHIFT) % SIDE) - corner[2],
        ];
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
