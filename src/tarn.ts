import { sequence } from './blasts.ts';
import type { Blocks } from './blocks.ts';
import type { Land } from './buildings.ts';
import { plan, type Edge, type EdgeKind, type Shore } from './edges.ts';
import { columnKey } from './houses.ts';
import { layOut, STAGE, type Layout } from './tarnstage.ts';

/**
 * A grey-box toy behind `?light&town&water`, "Tarn and basin": a perched tarn on a red-rock tier
 * over a dry town's bench, holding a fixed store of water with no source. A cut through its lip
 * lets the water run, and the depth of the cut decides how much: a shallow sill keeps a reserve,
 * a deep spillway empties it to its floor. A basin blasted beside the town fills from a cut, and
 * stops sending carriers up to the tarn; it stays fed while the tarn stands at the cut's floor, a
 * thin run down the gully, and shrinks away over days once the tarn drops below it. A deeper cut
 * drains the tarn's south arm off a stone shelf, a ford the quarry's barrows take, and leaves the
 * basin's run dry. A star that falls in the tarn swells it: the surge spills at its lowest point
 * unless a cut sends it elsewhere, and while it stands over a basin's cut it feeds the basin again.
 *
 * The fluid shows the water running; what lasts is the settled level the CPU works out from the
 * volume and the land, a flood over the heightmap, which the town reads. Nothing is read back.
 */

export { STAGE };

/**
 * What the staged town needs of its water and stone: it looks for water out to the lake's near
 * shore, some 92 cells up the slope; sinks its well, and sows three strips along the margin, only
 * once water lies within 50, as a pond by the town does; builds its new houses of its quarry's
 * stone; and takes stone by barrow no farther than 150, which the way over the ford is (131) and
 * the way round the bay is not (172): round the bay, it comes by hand.
 */
export const TOWN = { shoreReach: 110, wellReach: 50, walls: 'stone', haulReach: 150, margin: 3 } as const;

/** The square of land the settle rule floods over, around the stage. */
const GRID = 256;
const ORIGIN = [4150, 7840] as const;
/** The lowest ground the rule floods over, the first of its height stacks. */
const FLOOR = -64;
/** The least depth water stands at to count as standing: thinner, it soaks in and is gone. */
const SHEET = 0.12;
/** The most columns one body may spread over: past it, the water ran out over open land and soaked away. */
const SPREAD = 9000;
/** How many cells a second the water's drop reaches a body: the town learns a level once the fluid has had time to carry it there. */
const CARRIES = 25;
/** A star's swelling of the tarn: the volume it adds, over how many seconds, and the steam. */
const SURGE = { volume: 3700, seconds: 24, puffs: 0.25 };
/** The pours that fill the tarn when it is staged: how many, their seconds, and how much over its volume they pour, each stopping at the level. */
const FILL = { discs: 7, seconds: 10, over: 1.4 };
/** The least seconds a body new or risen below the tarn is topped up over, to the rule's level, and the most of its volume poured. */
const TOPS = { seconds: 20, over: 1.5 };
/** Days an unfed pond takes to soak away into the red rock, a share of its full volume each day. */
const SHRINK = 3.5;
/** How far under a pond's feeding lip the tarn may stand and still feed it, for the rounding of levels. */
const FED = 0.05;
/** Seconds a star's swelling takes to run off over the tarn's lowest lip. */
const SWELL = 120;
/**
 * The thin run from a feeding lip down to its pond: seconds a pour lasts, cells a second, and how
 * many steps down the lip it starts, clear of a tarn standing level with it.
 */
const RUN = { seconds: 4, rate: 40, down: 3 };

export interface Needs {
  blocks: Pick<Blocks, 'ready' | 'holds' | 'ground' | 'stamp' | 'working'>;
  /** The land's height at a column past the volume. */
  landAt: (x: number, z: number) => number | undefined;
  /** Pours water on a column and round it, as the fluid does; says whether it runs. */
  pour: (x: number, z: number, options: { seconds: number; reach?: number; water?: number; top?: number; dropped?: () => unknown; ended?: () => unknown }) => boolean;
  /** A puff of steam at a point. */
  steam: (at: readonly [number, number, number]) => void;
  /** The land as it stands, for the edges the water leaves. */
  land: Land;
  /** The hour of the day, for the days a pond has stood. */
  hour: () => number;
  /** Hands the edges laid so far to be dressed. */
  edges?: (laid: readonly Edge[]) => void;
}

/**
 * A body of still water: the column it fills from, its volume, and as last settled its surface,
 * columns and their bounds on the grid. A body the tarn spilled into keeps the level of the lip it
 * spilled over, the column the run starts down from past it, the most it has held, and whether its
 * run is pouring.
 */
interface Body {
  seed: number;
  volume: number;
  level: number;
  cells: Int32Array;
  box: readonly [number, number, number, number];
  fedAt?: number;
  fedFrom?: number;
  full?: number;
  running?: boolean;
}

/** One settling of the water: the bodies standing, the volume run off or soaked, and how long the rule took. */
export interface Settled {
  bodies: { middle: [number, number]; level: number; volume: number; columns: number; fed?: boolean }[];
  lost: number;
  ms: number;
}

export type Tarn = ReturnType<typeof create>;

/** Creates the toy: it stages the tarn once the volume holds the tier, then keeps the settled water as the land changes. */
export function create({ blocks, landAt, pour, steam, land, hour, edges: dress }: Needs) {
  const ground = new Float32Array(GRID * GRID);
  /** The settled surface over each column, NaN where none stands, as the town was last told. */
  const told = new Float32Array(GRID * GRID).fill(NaN);
  /** The same as the rule last settled it, before the town is told. */
  const settledAt = new Float32Array(GRID * GRID).fill(NaN);
  const owner = new Int32Array(GRID * GRID).fill(-1);
  let bodies: Body[] = [];
  let lost = 0;
  let stage: 'waiting' | 'carving' | 'filling' | 'standing' = 'waiting';
  let layout: Layout | undefined;
  /** The lake's water as laid, by grid index. */
  const inWater = new Uint8Array(GRID * GRID);
  let fillLeft = 0;
  /** Seconds until the town is told the last settling, the time the fluid takes to carry the water there. */
  let tellIn = Infinity;
  let changed = false;
  let dirty = false;
  let last: Settled = { bodies: [], lost: 0, ms: 0 };
  const settles: number[] = [];
  const history: { lost: number; levels: number[][] }[] = [];
  let surging = 0;
  /** A star's swelling of the tarn over its settled level still to run off, in cells of water. */
  let swell = 0;
  let surgeAt: readonly [number, number, number] | undefined;
  let puffIn = 0;

  const indexOf = (x: number, z: number) => {
    const [gx, gz] = [Math.floor(x) - ORIGIN[0], Math.floor(z) - ORIGIN[1]];
    return gx < 0 || gz < 0 || gx >= GRID || gz >= GRID ? -1 : gz * GRID + gx;
  };
  /** A column's ground: the volume's where it holds it, else as the stage laid it, else the land's. */
  const groundOf = (x: number, z: number) => (blocks.holds(x, z) ? blocks.ground(x, z) : (layout?.grounds.get(columnKey(x, z))?.ground ?? landAt(x, z) ?? NaN));
  /** Whether a body stands in the lake or its bay. */
  const isTarn = (body: Body) => body.cells.some((cell) => inWater[cell] === 1);
  const xzOf = (key: number): [number, number] => [Math.floor(key / 65536) - 32768, (key % 65536) - 32768];

  /** The widest discs inside some columns, greedily, each clear of those before it: their middles and reach. */
  function discsOf(columns: ReadonlySet<number>, count: number) {
    const steps = new Map<number, number>();
    let front = [...columns].filter((key) => [1, -1, 65536, -65536].some((d) => !columns.has(key + d)));
    for (const key of front) steps.set(key, 1);
    for (let step = 2; front.length; step++) {
      const next: number[] = [];
      for (const key of front) {
        for (const d of [1, -1, 65536, -65536]) {
          if (!columns.has(key + d) || steps.has(key + d)) continue;
          steps.set(key + d, step);
          next.push(key + d);
        }
      }
      front = next;
    }
    const discs: [number, number, number][] = [];
    const byDepth = [...steps].sort((a, b) => b[1] - a[1]);
    for (const [key, step] of byDepth) {
      if (discs.length >= count) break;
      const [x, z] = xzOf(key);
      const reach = Math.max(1.5, step - 1);
      if (discs.some(([dx, dz, r]) => Math.hypot(dx - x, dz - z) < r + reach)) continue;
      discs.push([x + 0.5, z + 0.5, reach]);
    }
    return discs;
  }

  function readGround() {
    for (let gz = 0; gz < GRID; gz++) for (let gx = 0; gx < GRID; gx++) ground[gz * GRID + gx] = groundOf(ORIGIN[0] + gx, ORIGIN[1] + gz);
  }

  /**
   * The columns a flood has still to look at, lowest ground first: a stack for each whole cell of
   * height, as the ground is whole cells, so taking the lowest costs nothing however many wait.
   */
  function heap() {
    const stacks: number[][] = [];
    let [lowest, size] = [Infinity, 0];
    return {
      get size() {
        return size;
      },
      push(cell: number, key: number) {
        const at = Math.floor(key) - FLOOR;
        (stacks[at] ??= []).push(cell);
        if (at < lowest) lowest = at;
        size++;
      },
      pop() {
        while (!stacks[lowest]?.length) lowest++;
        size--;
        return stacks[lowest]!.pop()!;
      },
    };
  }
  /** Which flood last saw each column and which took it, so no flood clears a grid of its own. */
  const seenBy = new Int32Array(GRID * GRID);
  const takenBy = new Int32Array(GRID * GRID);
  let floods = 0;
  /** The floods waiting on a hollow below them: their columns are shut to the water running on down. */
  const waiting = new Set<number>();

  const NEIGHBOURS = [[1, 0], [-1, 0], [0, 1], [0, -1]] as const;
  /** The column beside another, or -1 off the stage. */
  const besideOf = (cell: number, [dx, dz]: readonly [number, number]) => {
    const [nx, nz] = [(cell % GRID) + dx, Math.floor(cell / GRID) + dz];
    return nx < 0 || nz < 0 || nx >= GRID || nz >= GRID ? -1 : nz * GRID + nx;
  };

  /** The bounds of some columns on the grid. */
  const boxOf = (cells: ArrayLike<number>): Body['box'] => {
    let [x0, z0, x1, z1] = [GRID, GRID, -1, -1];
    for (let n = 0; n < cells.length; n++) {
      const x = cells[n]! % GRID;
      const z = (cells[n]! - x) / GRID;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (z < z0) z0 = z;
      if (z > z1) z1 = z;
    }
    return [x0, z0, x1, z1];
  };

  /** A body standing at a level over its columns, with the volume that takes. */
  function lakeOf(seed: number, level: number, cells: readonly number[]): Body {
    let [count, volume] = [0, 0];
    for (const cell of cells) if (ground[cell]! < level) count++;
    const under = new Int32Array(count);
    for (const cell of cells) {
      if (ground[cell]! >= level) continue;
      under[--count] = cell;
      volume += level - ground[cell]!;
    }
    return { seed, level, cells: under, box: boxOf(under), volume };
  }

  /** Runs down from a column to the lowest it reaches, over columns not `closed` nor a waiting flood's, or `steps` steps down. */
  function descend(cell: number, closed?: Uint8Array, steps = Infinity) {
    for (let taken = 0; taken < steps; taken++) {
      let lowest = cell;
      for (const step of NEIGHBOURS) {
        const next = besideOf(cell, step);
        if (next >= 0 && !closed?.[next] && !waiting.has(takenBy[next]!) && ground[next]! < ground[lowest]!) lowest = next;
      }
      if (lowest === cell) return cell;
      cell = lowest;
    }
    return cell;
  }

  /**
   * Floods from a column with a volume, the lowest columns joined first, as still water finds its
   * level, over columns not `closed` and never past `cap`. Met with a hollow below the level, it
   * floods that first, capped at the level: a hollow that fills to it with water over is part of
   * this lake, which rises on; else the lake spills there, and what spills runs on down. It ends
   * with the volume spent, held below or run off; drained, off the stage or spread past `SPREAD`;
   * or at the cap with water left. Returns the bodies made, the water left at `cap`, and the water
   * lost off the stage or soaked in.
   */
  function cascade(seed: number, volume: number, closed: Uint8Array, cap: number): { lakes: Body[]; left: number; lost: number } {
    const seen = ++floods;
    const open = heap();
    const cells: number[] = [];
    let [level, left, lost] = [ground[seed]!, volume, 0];
    open.push(seed, level);
    seenBy[seed] = seen;
    const lake = () => lakeOf(seed, level, cells);
    /** The lake with its volume spent: thinner than `SHEET` over its lowest column, it soaks in. */
    const spent = () => {
      let lowest = Infinity;
      for (const cell of cells) lowest = Math.min(lowest, ground[cell]!);
      const made = lake();
      return level - lowest < SHEET ? { lakes: [], left: 0, lost: lost + made.volume } : { lakes: [made], left: 0, lost };
    };
    while (open.size) {
      const cell = open.pop();
      if (takenBy[cell] === seen) continue;
      const h = ground[cell]!;
      if (h < level - 1e-6 && cells.length) {
        // Brimming at the lip with next to nothing over: what runs on soaks in on the way
        if (left < 1) return { lakes: [lake()], left: 0, lost: lost + left };
        // Below the lip, the lake's own columns shut to the water running on down
        waiting.add(seen);
        const down = cascade(descend(cell, closed), left, closed, level);
        waiting.delete(seen);
        if (down.left <= 0) {
          // What the tarn spills feeds the hollows below for as long as it stands at the lip
          if (cells.some((taken) => inWater[taken] === 1)) for (const below of down.lakes) [below.fedAt, below.fedFrom] = [below.fedAt ?? level, below.fedFrom ?? cell];
          return { lakes: [lake(), ...down.lakes], left: 0, lost: lost + down.lost };
        }
        // The hollow filled to the lip: its columns join this lake, which rises on from there
        [left, lost] = [down.left, lost + down.lost];
        for (const below of down.lakes) for (const taken of below.cells) take(taken);
        if (takenBy[cell] !== seen && ground[cell]! < level) take(cell);
        continue;
      }
      if (h > level) {
        const most = Math.min(h, cap);
        const raise = (most - level) * cells.length;
        if (cells.length && left <= raise) {
          level += left / cells.length;
          return spent();
        }
        left -= raise;
        level = most;
        if (h > cap) return { lakes: [lake()], left, lost };
      } else left -= level - h;
      if (!take(cell)) return { lakes: [lake()], left: 0, lost: lost + left };
    }
    level += cells.length ? left / cells.length : 0;
    return spent();

    /** Takes a column into the lake and looks past it; says false where the water runs off the stage or spreads too thin to stand. */
    function take(cell: number) {
      takenBy[cell] = seen;
      cells.push(cell);
      const x = cell % GRID;
      if (cells.length > SPREAD || x === 0 || x === GRID - 1 || cell < GRID || cell >= GRID * (GRID - 1)) return false;
      look(cell + 1);
      look(cell - 1);
      look(cell + GRID);
      look(cell - GRID);
      return true;
    }
    function look(next: number) {
      const h = ground[next]!;
      if (seenBy[next] === seen || takenBy[next] === seen || closed[next] || waiting.has(takenBy[next]!) || h !== h) return;
      seenBy[next] = seen;
      open.push(next, h);
    }
  }

  /** Boxes of the land, from corner to corner, changed since their ground was read. */
  const stale: (readonly [number, number, number, number])[] = [];
  /** Bodies whose volume changed, to settle again whatever the land did. */
  const moved = new Set<Body>();
  /** Ponds that soaked away, kept so the run can fill them again. */
  const dried: Body[] = [];

  /**
   * Settles again the bodies a change touched, over the land as it stands: those whose bounds the
   * changed land meets or whose volume moved, and any lower body what they spill runs into. Highest
   * first, each floods from its seed with its volume, and what spills runs on down; one whose seed
   * now lies under one settled before it joins that one. Water that spreads thinner than `SHEET` or
   * runs off the stage is lost. The ground is read only over the changed boxes. Says whether any
   * body settled.
   */
  function settle() {
    const started = performance.now();
    const boxes = stale.splice(0).map(([x0, z0, x1, z1]) => [Math.max(0, x0 - ORIGIN[0]), Math.max(0, z0 - ORIGIN[1]), Math.min(GRID - 1, x1 - ORIGIN[0]), Math.min(GRID - 1, z1 - ORIGIN[1])] as const);
    for (const [x0, z0, x1, z1] of boxes) for (let gz = z0; gz <= z1; gz++) for (let gx = x0; gx <= x1; gx++) ground[gz * GRID + gx] = groundOf(ORIGIN[0] + gx, ORIGIN[1] + gz);
    const meets = (body: Body) => boxes.some(([x0, z0, x1, z1]) => x0 <= body.box[2] + 1 && x1 >= body.box[0] - 1 && z0 <= body.box[3] + 1 && z1 >= body.box[1] - 1);
    const touched = bodies.filter((body) => moved.has(body) || meets(body));
    moved.clear();
    if (!touched.length) return false;
    const top = Math.max(...touched.map((body) => body.level));
    const settling = bodies.filter((body) => touched.includes(body) || body.level < top);
    const kept = bodies.filter((body) => !settling.includes(body));
    const placed: Body[] = [];
    const closed = new Uint8Array(GRID * GRID);
    for (const body of kept) for (const cell of body.cells) closed[cell] = 1;
    const place = (lake: Body) => {
      for (const cell of lake.cells) closed[cell] = 1;
      placed.push(lake);
    };
    for (const body of settling.sort((a, b) => b.level - a.level)) {
      // A body below that nothing new ran into stands as it was
      if (!touched.includes(body) && !body.cells.some((cell) => closed[cell] === 1)) {
        place(body);
        continue;
      }
      let { seed, volume } = body;
      let from = body;
      const under = placed.find((lake) => lake.cells.includes(seed));
      if (under) {
        placed.splice(placed.indexOf(under), 1);
        for (const cell of under.cells) closed[cell] = 0;
        [seed, volume, from] = [under.seed, under.volume + volume, under.fedAt === undefined ? body : under];
      }
      const run = cascade(seed, volume, closed, Infinity);
      lost += run.lost + run.left;
      // The body goes on as the lake that holds most of its water, wherever in its hollow that now lies
      const own = run.lakes.reduce<Body | undefined>((most, lake) => (lake.volume > (most?.volume ?? 1) ? lake : most), undefined);
      if (own) [own.fedAt, own.fedFrom, own.full] = [own.fedAt ?? from.fedAt, own.fedFrom ?? from.fedFrom, from.full ?? body.full];
      else if (body.fedAt !== undefined && !isTarn(body)) dried.push({ ...body, volume: 0 });
      run.lakes.filter((lake) => lake.volume > 1).forEach(place);
    }
    bodies = [...kept, ...placed];
    // A pond its run feeds is full with whatever it holds; one unfed keeps what it held when last fed
    for (const body of bodies) if (body.fedAt !== undefined && (body.full === undefined || fed(body))) body.full = body.volume;
    owner.fill(-1);
    settledAt.fill(NaN);
    bodies.forEach((lake, n) => {
      for (const cell of lake.cells) {
        owner[cell] = n;
        settledAt[cell] = lake.level;
      }
    });
    const ms = performance.now() - started;
    settles.push(ms);

    history.push({ lost: Math.round(lost), levels: bodies.map((body) => [Number(body.level.toFixed(2)), Math.round(body.volume), body.cells.length]) });
    last = {
      bodies: bodies.map((body) => {
        let [sx, sz] = [0, 0];
        for (const cell of body.cells) [sx, sz] = [sx + (cell % GRID), sz + Math.floor(cell / GRID)];
        const n = Math.max(1, body.cells.length);
        return { middle: [ORIGIN[0] + sx / n, ORIGIN[1] + sz / n], level: body.level, volume: Math.round(body.volume), columns: body.cells.length, fed: body.fedAt === undefined ? undefined : fed(body) };
      }),
      lost: Math.round(lost),
      ms,
    };
    return true;
  }

  /** The tarn's columns, and the surface it stands at with a star's swelling still to run off. */
  const tarnCells = () => bodies.filter(isTarn).reduce((sum, body) => sum + body.cells.length, 0);
  const swollen = () => lakeLevel() + swell / Math.max(1, tarnCells());
  /** Whether the tarn stands at the lip a body below it was filled over, and its run still feeds it. */
  const fed = (body: Body) => body.fedAt !== undefined && swollen() >= body.fedAt - FED;

  /** Stages the tarn: lays the lake, its rim, the slope and the channels over the land, then fills the lake with pours holding its volume. */
  function update(dt: number) {
    if (stage === 'waiting') {
      const { lake, shelf, bay } = STAGE;
      if (!blocks.ready || !blocks.holds(lake.x, lake.z) || !blocks.holds(shelf.x1, bay.z)) return;
      layout = layOut((x, z) => (Number.isNaN(groundOf(x, z)) ? STAGE.bench : groundOf(x, z)));
      blocks.stamp(layout.shapes);
      for (const key of layout.water) inWater[indexOf(...xzOf(key))] = 1;
      rim = [...layout.rim].map(xzOf);
      stage = 'carving';
      return;
    }
    if (stage === 'carving') {
      // Until the lake and its rim have landed, every column reading as laid
      const laidOut = layout!;
      if (blocks.working || [...laidOut.water, ...laidOut.rim].some((key) => groundOf(...xzOf(key)) !== laidOut.grounds.get(key)!.ground)) return;
      readGround();
      // The lake's store: its level plus the rise, over every column of its water
      const level = STAGE.water + STAGE.rise;
      const cells: number[] = [];
      let volume = 0;
      for (const key of laidOut.water) {
        const cell = indexOf(...xzOf(key));
        if (level <= ground[cell]!) continue;
        volume += level - ground[cell]!;
        cells.push(cell);
      }
      bodies = [{ seed: indexOf(STAGE.lake.x, STAGE.lake.z), volume, level, cells: Int32Array.from(cells), box: boxOf(cells) }];
      moved.add(bodies[0]!);
      settle();
      firstGround = ground.slice();
      told.set(settledAt);
      changed = true;
      was = level;
      fillLeft = volume;
      stage = 'filling';
      return;
    }
    if (stage === 'filling') {
      // Pours over the widest discs inside the water, each topping its columns up to the level
      const spots = discsOf(layout!.water, FILL.discs);
      const area = spots.reduce((sum, [, , reach]) => sum + Math.PI * reach * reach, 0);
      const water = (FILL.over * fillLeft) / (area * FILL.seconds);
      for (const [x, z, reach] of spots) pour(x, z, { seconds: FILL.seconds, reach, water, top: STAGE.water + STAGE.rise });
      stage = 'standing';
      return;
    }
    // A star's swelling runs off; while it stands over a dry pond's lip, the run fills the pond again
    swell = Math.max(0, swell - (dt * SURGE.volume) / SWELL);
    for (const body of [...bodies, ...dried]) {
      if (!fed(body) || body.volume >= (body.full ?? 0) - 1) continue;
      body.volume = body.full!;
      if (dried.includes(body)) {
        dried.splice(dried.indexOf(body), 1);
        bodies.push({ ...body, level: ground[body.seed]!, cells: Int32Array.of(body.seed), box: boxOf([body.seed]) });
        moved.add(bodies.at(-1)!);
      } else moved.add(body);
      dirty = true;
    }
    const now = hour();
    // Each day an unfed pond soaks a share of what it held into the red rock
    const shrinking: Body[] = [];
    if (now < hourWas) {
      for (const body of bodies) {
        if (isTarn(body) || body.fedAt === undefined || fed(body)) continue;
        body.volume = Math.max(0, body.volume - body.full! / SHRINK);
        shrinking.push({ ...body });
        moved.add(body);
        dirty = true;
      }
    }
    if (dirty && !blocks.working) {
      dirty = false;
      const [was, from] = [held(), lakeLevel()];
      if (settle()) {
        // The town learns the new levels once the water has had time to run there
        const takes = Math.max(4, Math.min(120, Math.abs(was - held()) / CARRIES));
        tellIn = Number.isFinite(tellIn) ? Math.max(tellIn, takes) : takes;
        topUp(Math.max(TOPS.seconds, tellIn));
        if (lakeLevel() < from - SHEET) drawDown(lakeLevel(), Math.max(TOPS.seconds, tellIn));
        // The fluid follows a shrinking pond down, or out of its hollow
        for (const pond of shrinking) {
          const now = bodies.find((body) => body.cells.includes(pond.seed));
          let floor = Infinity;
          for (const cell of pond.cells) floor = Math.min(floor, ground[cell]!);
          lower(pond.cells, pond.level, now?.level ?? floor - 1, Math.max(TOPS.seconds, tellIn));
        }
      }
    }
    // While a pond is fed, a thin run comes down to it from the tarn's lip, one pour after another on
    // the fluid's clock, and it holds its level. A run the fluid turns away tries again the next frame
    for (const body of bodies) {
      if (body.running || isTarn(body) || body.fedFrom === undefined || !fed(body)) continue;
      const done = () => (body.running = false);
      if (!pour(...xz(descend(body.fedFrom, undefined, RUN.down)), { seconds: RUN.seconds, reach: 1, water: RUN.rate / Math.PI, dropped: done, ended: done })) continue;
      body.running = true;
      const [middle, reach] = innerOf(body);
      pour(...xz(middle), { seconds: RUN.seconds, reach, top: body.level, water: -RUN.rate / (Math.PI * reach * reach) });
    }
    // A pond's edge grows a day at a time
    if (now < hourWas) {
      for (const pond of ponds) {
        pond.age++;
        const at = laid.indexOf(pond.edge);
        pond.edge = edgeOf('pond', { ...pond.shore, age: pond.age }, pond.seed);
        laid[at] = pond.edge;
        blocks.stamp(pond.edge.shapes);
      }
      if (ponds.length) dress?.(laid.slice());
    }
    hourWas = now;
    if (surging > 0) {
      surging -= dt;
      if ((puffIn -= dt) <= 0 && surgeAt) {
        puffIn = SURGE.puffs;
        const turn = ++puffs * 2.4;
        steam([surgeAt[0] + Math.cos(turn) * (puffs % 5), surgeAt[1] + 1, surgeAt[2] + Math.sin(turn) * (puffs % 5)]);
      }
    }
    if ((tellIn -= dt) <= 0) {
      tellIn = Infinity;
      told.set(settledAt);
      changed = true;
      leave();
    }
  }
  /**
   * Draws the lake's water in the fluid down to the rule's lower level over `seconds`, from the widest
   * discs inside what still stands, as the cut drains it: the thin last of it runs out over a sill
   * far slower than the fluid's flow carries the rest, and would leave a ford awash for minutes.
   */
  function drawDown(level: number, seconds: number) {
    const standing = new Set([...layout!.water].filter((key) => groundOf(...xzOf(key)) < level));
    drain(standing, lakeLevel(told) - level, level, seconds);
  }
  /** Draws the fluid over some columns down by a depth to a surface, over `seconds`, from the widest discs inside them. */
  function drain(columns: ReadonlySet<number>, depth: number, level: number, seconds: number) {
    const spots = discsOf(columns, FILL.discs);
    const area = spots.reduce((sum, [, , reach]) => sum + Math.PI * reach * reach, 0);
    const volume = TOPS.over * depth * columns.size;
    for (const [x, z, reach] of spots) pour(x, z, { seconds, reach, top: level, water: -volume / (area * seconds) });
  }
  /** Draws a pond's water in the fluid down from its old surface to a lower one, over `seconds`. */
  function lower(cells: Int32Array, from: number, to: number, seconds: number) {
    drain(new Set([...cells].map((cell) => columnKey(...xz(cell)))), from - to, to, seconds);
  }
  /** A body's column farthest from its shore, and the reach of the widest disc round it inside the body. */
  function innerOf(body: Body): [number, number] {
    const n = owner[body.cells[0]!]!;
    const away = new Map<number, number>();
    let front: number[] = [];
    for (const cell of body.cells) {
      const [x, z] = [cell % GRID, Math.floor(cell / GRID)];
      if ([cell - 1, cell + 1, cell - GRID, cell + GRID].some((next, side) => (side === 0 && x === 0) || (side === 1 && x === GRID - 1) || (side === 2 && z === 0) || (side === 3 && z === GRID - 1) || owner[next] !== n)) {
        away.set(cell, 1);
        front.push(cell);
      }
    }
    for (let steps = 2; front.length; steps++) {
      const next: number[] = [];
      for (const cell of front) {
        for (const there of [cell - 1, cell + 1, cell - GRID, cell + GRID]) {
          if (owner[there] !== n || away.has(there)) continue;
          away.set(there, steps);
          next.push(there);
        }
      }
      front = next;
    }
    let [middle, most] = [body.cells[0]!, 0];
    for (const [cell, steps] of away) if (steps > most) [middle, most] = [cell, steps];
    return [middle, Math.max(0.5, most - 1)];
  }
  /**
   * Holds the fluid to the rule below the tarn: each body that is new or stands higher than the town
   * was told is topped up to its level from the widest disc inside it, as the water running down
   * would fill it, over `seconds`. The tarn's own level is left to the fluid draining through the cut.
   */
  function topUp(seconds: number) {
    for (const body of bodies) {
      if (isTarn(body) || body.cells.length === 0) continue;
      const [middle, reach] = innerOf(body);
      const before = told[middle]!;
      if (!Number.isNaN(before) && before >= body.level - SHEET) continue;
      pour(ORIGIN[0] + (middle % GRID), ORIGIN[1] + Math.floor(middle / GRID), { seconds, reach, top: body.level, water: (TOPS.over * body.volume) / (Math.PI * reach * reach * seconds) });
    }
  }
  /** The tarn's rim as carved, its surface when the town was last told, and the edges the water has left. */
  let rim: [number, number][] = [];
  let was = 0;
  const laid: Edge[] = [];
  const lips: [number, number][] = [];
  const ponds: { cells: Set<number>; shore: Shore; seed: number; edge: Edge; age: number }[] = [];
  let forded = false;
  /** The ford's crossing, its columns by grid index. */
  const crossing = new Set<number>();
  let hourWas = 0;
  const hearth: [number, number] = [STAGE.hearth.x, STAGE.hearth.z];
  const xz = (cell: number): [number, number] => [ORIGIN[0] + (cell % GRID), ORIGIN[1] + Math.floor(cell / GRID)];
  const edgeOf = (kind: EdgeKind, shore: Shore, seed: number) => plan(kind, shore, sequence(seed));
  const lay = (edge: Edge) => {
    blocks.stamp(edge.shapes);
    laid.push(edge);
    dress?.(laid.slice());
  };

  /**
   * Lays what the water left as the town is told it: an outfall at each cut through the rim, a
   * pond's edge round each new body below the tarn, and a ford once the shelf is dry.
   */
  function leave() {
    const top = Math.round(was);
    // The rim's cut columns, in runs: each run not yet dressed is an outfall from the old level to the water beside it
    const cut = rim.filter(([x, z]) => !crossing.has(indexOf(x, z)) && groundOf(x, z) < top);
    const runs: [number, number][][] = [];
    for (const column of cut) {
      const run = runs.find((one) => one.some(([x, z]) => Math.abs(x - column[0]) <= 1 && Math.abs(z - column[1]) <= 1));
      if (run) run.push(column);
      else runs.push([column]);
    }
    for (const run of runs) {
      if (run.some(([x, z]) => lips.some(([lx, lz]) => Math.hypot(lx - x, lz - z) < 4))) continue;
      const [sx, sz] = run.reduce(([ax, az], [x, z]) => [ax + x / run.length, az + z / run.length], [0, 0]);
      const lip = run.reduce((best, c) => (groundOf(c[0], c[1]) < groundOf(best[0], best[1]) || (groundOf(c[0], c[1]) === groundOf(best[0], best[1]) && Math.hypot(c[0] - sx, c[1] - sz) < Math.hypot(best[0] - sx, best[1] - sz)) ? c : best));
      // Out of the tarn: from the tarn's columns beside the lip
      let [ox, oz, n] = [0, 0, 0];
      for (let dz = -3; dz <= 3; dz++) for (let dx = -3; dx <= 3; dx++) if (inWater[indexOf(lip[0] + dx, lip[1] + dz)]) [ox, oz, n] = [ox - dx, oz - dz, n + 1];
      if (!n) continue;
      const beside = bodies.filter(isTarn).flatMap((body) => [...body.cells].map((cell) => [cell, body.level] as const)).reduce((best, [cell, level]) => {
        const [x, z] = xz(cell);
        const away = Math.hypot(x - lip[0], z - lip[1]);
        return away < best.away ? { away, level } : best;
      }, { away: Infinity, level: groundOf(lip[0], lip[1]) });
      const water: [number, number][] = [];
      for (const key of layout!.water) if (groundOf(...xzOf(key)) < top) water.push(xzOf(key));
      lips.push(lip);
      lay(edgeOf('outfall', { land, water, level: Math.round(beside.level), was: top, lip, out: [ox / n, oz / n], toward: hearth }, lips.length * 7919));
    }
    // Each new body below the tarn standing over enough columns gets its pond's edge
    for (const body of bodies) {
      if (isTarn(body) || body.cells.length < 60 || ponds.some((pond) => body.cells.some((cell) => pond.cells.has(cell)))) continue;
      const shore: Shore = { land, water: [...body.cells].map(xz), level: Math.round(body.level), toward: hearth, age: 0 };
      const seed = body.seed * 31 + 17;
      const edge = edgeOf('pond', shore, seed);
      ponds.push({ cells: new Set(body.cells), shore, seed, edge, age: 0 });
      lay(edge);
    }
    // The shelf come up dry, all its stones, is a ford: stepping stones a cell over it, a hollow way cut through the rim on either bank
    const { from, to } = layout!.ford;
    if (!forded && [...layout!.shelf].every((key) => Number.isNaN(told[indexOf(...xzOf(key))]!))) {
      forded = true;
      for (let z = from[1]; z <= to[1]; z++) for (let x = from[0] - 1; x <= from[0] + 1; x++) crossing.add(indexOf(x, z));
      lay(edgeOf('ford', { land, water: [...layout!.shelf].map(xzOf), level: STAGE.water, toward: hearth, from, to }, 104729));
    }
    was = Math.max(...bodies.filter(isTarn).map((body) => body.level), 0) || was;
  }
  let puffs = 0;
  let firstGround = ground;
  /** The volume the tarn itself holds now. */
  const held = () => bodies.filter(isTarn).reduce((sum, body) => sum + body.volume, 0);
  /** The lake's level as last settled, or as the town was last told; 0 with none standing. */
  const lakeLevel = (levels?: Float32Array) => {
    const at = indexOf(STAGE.lake.x, STAGE.lake.z);
    if (levels) return Number.isNaN(levels[at]!) ? 0 : levels[at]!;
    return Math.max(0, ...bodies.filter(isTarn).map((body) => body.level));
  };

  return {
    update,

    /** The settled surface of standing water over a column, as the town was last told, or undefined. */
    waterAt(x: number, z: number) {
      const cell = indexOf(x, z);
      if (cell < 0) return undefined;
      const level = told[cell]!;
      return Number.isNaN(level) ? undefined : level;
    },

    /** Tells the toy the land changed from `x0, z0` up to `x1, z1`: a cut or a basin on the stage settles the water again. */
    edited(x0: number, z0: number, x1: number, z1: number) {
      if (stage !== 'standing') return;
      if (x1 < ORIGIN[0] || z1 < ORIGIN[1] || x0 >= ORIGIN[0] + GRID || z0 >= ORIGIN[1] + GRID) return;
      stale.push([x0, z0, x1, z1]);
      dirty = true;
    },

    /** Whether a column is on the ford's crossing, which people walk however wet. */
    crossing(x: number, z: number) {
      return crossing.has(indexOf(x, z));
    },

    /** The edges the water has left, for shots. */
    get edges(): readonly Edge[] {
      return laid;
    },

    /** Whether still water stands over a point's column, as the rule last settled it. */
    holds(at: readonly number[]) {
      const cell = indexOf(at[0]!, at[2]!);
      return cell >= 0 && !Number.isNaN(settledAt[cell]!);
    },

    /** Tells the toy a star struck at a point: in the tarn, it swells it, and the water settles again with its surge. */
    struck(at: readonly number[]) {
      const cell = indexOf(at[0]!, at[2]!);
      const body = bodies.find((one) => cell >= 0 && one.cells.includes(cell));
      if (!body) return false;
      body.volume += SURGE.volume;
      swell += SURGE.volume;
      moved.add(body);
      const reach = 10;
      pour(at[0]!, at[2]!, { seconds: SURGE.seconds, reach, water: SURGE.volume / (Math.PI * reach * reach * SURGE.seconds) });
      surging = SURGE.seconds;
      surgeAt = [at[0]!, body.level, at[2]!];
      dirty = true;
      return true;
    },

    /** Whether the town's levels changed since this was last read; reading it clears it. */
    get changed() {
      const was = changed;
      changed = false;
      return was;
    },

    /** Whether the tarn stands, carved and filled. */
    get standing() {
      return stage === 'standing';
    },

    /** The rule's heightmap and settled surfaces over its square, from its corner, for shots. */
    get grids() {
      return { origin: ORIGIN, side: GRID, ground, settled: settledAt, told, first: firstGround };
    },

    /** The water as it last settled, and every settling's cost in ms, for shots. */
    get laid() {
      return { stage, water: STAGE.water, ...last, settles: [...settles], history, telling: Number.isFinite(tellIn) ? tellIn : 0 };
    },
  };
}
