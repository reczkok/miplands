import { Mode, type Blocks, type Shape } from './blocks.ts';
import { Kind } from './cells.ts';
import { boxShape, mark } from './houses.ts';

/**
 * A grey-box toy behind `?light&town&water`, "Tarn and basin": a perched tarn on a red-rock tier
 * over a dry town's bench, holding a fixed store of water with no source. A cut through its lip
 * lets the water run, and the depth of the cut decides how much: a shallow sill keeps a reserve,
 * a deep spillway empties it to its floor. Where the water lands it stands for good: in a basin
 * blasted beside the town, which then stops sending carriers up to the tarn; or it drains the
 * tarn's south arm off a stone shelf, a ford the quarry's barrows take. A star that falls in the
 * tarn swells it, and the surge spills at its lowest point unless a cut sends it elsewhere.
 *
 * The fluid shows the water running; what lasts is the settled level the CPU works out from the
 * volume and the land, a flood over the heightmap, which the town reads. Nothing is read back.
 */

/** The stage, in canyon country: a flat tier of red rock and the bench 29 cells under it, joined by a walkable slope. */
export const STAGE = {
  /** The tier's ground and the bench's, as the generator lays them. */
  tier: 269,
  bench: 240,
  /** The town's hearth on the bench, under the tarn. */
  hearth: { x: 4282, z: 8008 },
  /** The first monument, on the tier's edge west of the tarn, over the town. */
  monument: [4176, 7928] as const,
  /** The tarn's two deep lobes, each an ellipse of its half-widths and deepest under the tier. */
  lobes: [
    { x: 4228, z: 7906, rx: 16, rz: 20, deep: 6 },
    { x: 4322, z: 7904, rx: 11, rz: 18, deep: 5 },
  ],
  /** The shallow arm joining them along the tier's edge, its bed 2 under the tier. */
  arm: { x0: 4228, x1: 4322, z0: 7921, z1: 7934, deep: 2 },
  /** The stone shelf across the arm, its top 1 under the tier: the ford once the arm is drained. */
  shelf: { x0: 4268, x1: 4286 },
  /** Where the quarry is cut: on the peninsula the lobes and the arm close in. */
  quarry: { x: 4278, z: 7896 },
  /** The lip's low saddle, a cell lower than the rest: where a swollen tarn spills unless a cut is lower. */
  saddle: { x: 4323, z: 7930, reach: 2 },
  /** How high the still water stands over the tier, under the lip's saddle. */
  rise: 0.6,
  /**
   * The dry wash from the saddle: a gully down the slope, then a sandy channel across the bench to
   * its east cliff, its bed this deep under the land at each point.
   */
  wash: [
    [4329, 7931, 1],
    [4336, 7946, 1.5],
    [4342, 7992, 2],
    [4400, 8010, 2],
    [4470, 8030, 2],
    [4548, 8044, 2],
  ],
  /** Where the player starts: on the slope between the town and the tier, facing up at the tarn. */
  spawn: { position: [4282.5, 262, 7962.5], yaw: 0, pitch: 0.12 },
} as const;

/** The square of land the settle rule floods over, around the stage. */
const GRID = 256;
const ORIGIN = [4150, 7840] as const;
/** The least depth water stands at to count as standing: thinner, it soaks in and is gone. */
const SHEET = 0.12;
/** The most columns one body may spread over: past it, the water ran out over open land and soaked away. */
const SPREAD = 9000;
/** How many cells a second the water's drop reaches a body: the town learns a level once the fluid has had time to carry it there. */
const CARRIES = 25;
/** A star's swelling of the tarn: the volume it adds, over how many seconds, and the steam. */
const SURGE = { volume: 2600, seconds: 24, puffs: 0.25 };
/** The pours that fill the tarn when it is staged: their reach and seconds. */
const FILL = { reach: 9, arm: 5, seconds: 8 };
/** The least seconds a body new or risen below the tarn is topped up over, to the rule's level, and the most of its volume poured. */
const TOPS = { seconds: 20, over: 1.5 };

export interface Needs {
  blocks: Pick<Blocks, 'ready' | 'holds' | 'ground' | 'stamp' | 'working'>;
  /** The land's height at a column past the volume. */
  landAt: (x: number, z: number) => number | undefined;
  /** Pours water on a column and round it, as the fluid does; says whether it runs. */
  pour: (x: number, z: number, options: { seconds: number; reach?: number; water?: number; top?: number }) => boolean;
  /** A puff of steam at a point. */
  steam: (at: readonly [number, number, number]) => void;
}

/** A body of still water: the column it fills from, its volume, and as last settled its surface and columns. */
interface Body {
  seed: number;
  volume: number;
  level: number;
  cells: Int32Array;
}

/** One settling of the water: the bodies standing, the volume run off or soaked, and how long the rule took. */
export interface Settled {
  bodies: { middle: [number, number]; level: number; volume: number; columns: number }[];
  lost: number;
  ms: number;
}

export type Tarn = ReturnType<typeof create>;

/** The site of a structure the water leaves behind, as the edges' `plan` takes it. */
interface Shore {
  /** The ground of a column as it stands. */
  land: (x: number, z: number) => number;
  /** The columns the water covered: a ford's shelf. */
  water: [number, number][];
  /** The settled level, as its first air cell. */
  level: number;
  /** The town, and a ford's ends on either bank. */
  toward: [number, number];
  from: [number, number];
  to: [number, number];
}

/**
 * Plain blocks standing in for the edges' `plan(kind, shore, random)` until look/town is merged:
 * a ford is a causeway of stone three wide a cell proud of the drained shelf, cut through the lip
 * to that height from bank to bank.
 */
function plan(kind: 'ford', shore: Shore, random: () => number): { shapes: Shape[] } {
  void kind;
  void random;
  const top = shore.level + 1;
  const [x0, z0] = [shore.from[0] - 1, Math.min(shore.from[1], shore.to[1])];
  const z1 = Math.max(shore.from[1], shore.to[1]);
  const min: [number, number, number] = [x0, top - 8, z0];
  const size: [number, number, number] = [3, 16, z1 - z0 + 1];
  const stone = boxShape(min, size, Kind.stone, Mode.all);
  const air = boxShape(min, size, Kind.air, Mode.all);
  for (let z = z0; z <= z1; z++) {
    for (let x = x0; x < x0 + 3; x++) {
      const ground = shore.land(x, z);
      for (let y = ground; y < top; y++) mark(stone, x, y, z);
      for (let y = top; y < ground; y++) mark(air, x, y, z);
    }
  }
  return { shapes: [air, stone] };
}

/** The tarn's columns: each lobe's and the arm's depth under the tier at a column, 0 outside. */
function depthAt(x: number, z: number) {
  let deep = 0;
  for (const lobe of STAGE.lobes) {
    const e = ((x + 0.5 - lobe.x) / lobe.rx) ** 2 + ((z + 0.5 - lobe.z) / lobe.rz) ** 2;
    if (e < 1) deep = Math.max(deep, Math.max(1, Math.round(lobe.deep * Math.sqrt(1 - e) + 0.3)));
  }
  const { arm, shelf } = STAGE;
  if (x >= arm.x0 && x < arm.x1 && z >= arm.z0 && z < arm.z1) deep = Math.max(deep, x >= shelf.x0 && x < shelf.x1 ? 1 : arm.deep);
  return deep;
}

/**
 * The shapes that cut the tarn into the tier: its bed, the stone shelf, and a lip two cells high
 * with its saddle one; and each column's ground once they land.
 */
function carve(tier: number, groundAt: (x: number, z: number) => number): { shapes: Shape[]; grounds: [number, number, number][] } {
  const [x0, z0, x1, z1] = [4205, 7880, 4340, 7940];
  const size: [number, number, number] = [x1 - x0, 12, z1 - z0];
  const min: [number, number, number] = [x0, tier - 8, z0];
  const air = boxShape(min, size, Kind.air, Mode.all);
  const stone = boxShape(min, size, Kind.stone, Mode.all);
  const lip = boxShape(min, size, Kind.clay, Mode.all);
  const inTarn = (x: number, z: number) => depthAt(x, z) > 0;
  const grounds: [number, number, number][] = [];
  for (let z = z0; z < z1; z++) {
    for (let x = x0; x < x1; x++) {
      const deep = depthAt(x, z);
      if (deep > 0) {
        for (let y = tier - deep; y < tier + 4; y++) mark(air, x, y, z);
        if (deep === 1) mark(stone, x, tier - 2, z);
        grounds.push([x, z, tier - deep]);
        continue;
      }
      let near = false;
      for (let dz = -2; dz <= 2 && !near; dz++) for (let dx = -2; dx <= 2 && !near; dx++) if (dx * dx + dz * dz <= 5 && inTarn(x + dx, z + dz)) near = true;
      if (!near) continue;
      const low = Math.hypot(x - STAGE.saddle.x, z - STAGE.saddle.z) <= STAGE.saddle.reach;
      for (let y = Math.max(groundAt(x, z), tier - 8); y <= tier + (low ? 0 : 1); y++) mark(lip, x, y, z);
      grounds.push([x, z, Math.max(groundAt(x, z), tier + (low ? 1 : 2))]);
    }
  }
  return { shapes: [air, stone, lip], grounds };
}

/** The shapes that cut the dry wash: its bed falling all the way, sand over it, the banks cleared above. */
function washOf(groundAt: (x: number, z: number) => number): Shape[] {
  const points = STAGE.wash;
  const columns = new Map<number, { x: number; z: number; bed: number; top: number }>();
  let bed = Infinity;
  for (let n = 1; n < points.length; n++) {
    const [[ax, az, ad], [bx, bz, bd]] = [points[n - 1]!, points[n]!];
    const steps = Math.ceil(Math.hypot(bx - ax, bz - az) * 2);
    for (let k = 0; k <= steps; k++) {
      const t = k / steps;
      const [x, z] = [ax + (bx - ax) * t, az + (bz - az) * t];
      bed = Math.min(bed, Math.floor(groundAt(Math.floor(x), Math.floor(z)) - (ad + (bd - ad) * t)));
      for (let dz = -3; dz <= 3; dz++) {
        for (let dx = -3; dx <= 3; dx++) {
          const off = Math.hypot(dx, dz);
          if (off > 2.6) continue;
          const [cx, cz] = [Math.floor(x + dx), Math.floor(z + dz)];
          const key = cx * 65536 + cz;
          // The banks slope up from the bed's middle
          const floor = bed + (off > 1.6 ? 1 : 0);
          const was = columns.get(key);
          if (!was || floor < was.bed) columns.set(key, { x: cx, z: cz, bed: floor, top: groundAt(cx, cz) });
        }
      }
    }
  }
  const all = [...columns.values()];
  const [x0, z0] = [Math.min(...all.map((c) => c.x)), Math.min(...all.map((c) => c.z))];
  const [x1, z1] = [Math.max(...all.map((c) => c.x)) + 1, Math.max(...all.map((c) => c.z)) + 1];
  const [y0, y1] = [Math.min(...all.map((c) => c.bed)) - 1, Math.max(...all.map((c) => c.top)) + 2];
  const air = boxShape([x0, y0, z0], [x1 - x0, y1 - y0, z1 - z0], Kind.air, Mode.all);
  const sand = boxShape([x0, y0, z0], [x1 - x0, y1 - y0, z1 - z0], Kind.sand, Mode.all);
  for (const { x, z, bed: floor, top } of all) {
    for (let y = floor; y < top + 2; y++) mark(air, x, y, z);
    if (floor < top) mark(sand, x, floor - 1, z);
  }
  return [air, sand];
}

/** Creates the toy: it stages the tarn once the volume holds the tier, then keeps the settled water as the land changes. */
export function create({ blocks, landAt, pour, steam }: Needs) {
  const ground = new Float32Array(GRID * GRID);
  /** The settled surface over each column, NaN where none stands, as the town was last told. */
  const told = new Float32Array(GRID * GRID).fill(NaN);
  /** The same as the rule last settled it, before the town is told. */
  const settledAt = new Float32Array(GRID * GRID).fill(NaN);
  const owner = new Int32Array(GRID * GRID).fill(-1);
  let bodies: Body[] = [];
  let lost = 0;
  let stage: 'waiting' | 'carving' | 'filling' | 'standing' = 'waiting';
  let tier: number = STAGE.tier;
  let fillLeft = 0;
  let grounds: [number, number, number][] = [];
  /** Seconds until the town is told the last settling, the time the fluid takes to carry the water there. */
  let tellIn = Infinity;
  let changed = false;
  let dirty = false;
  let last: Settled = { bodies: [], lost: 0, ms: 0 };
  const settles: number[] = [];
  const history: { lost: number; levels: number[][] }[] = [];
  let surging = 0;
  let surgeAt: readonly [number, number, number] | undefined;
  let puffIn = 0;

  const indexOf = (x: number, z: number) => {
    const [gx, gz] = [Math.floor(x) - ORIGIN[0], Math.floor(z) - ORIGIN[1]];
    return gx < 0 || gz < 0 || gx >= GRID || gz >= GRID ? -1 : gz * GRID + gx;
  };
  const groundOf = (x: number, z: number) => (blocks.holds(x, z) ? blocks.ground(x, z) : (landAt(x, z) ?? NaN));

  function readGround() {
    for (let gz = 0; gz < GRID; gz++) for (let gx = 0; gx < GRID; gx++) ground[gz * GRID + gx] = groundOf(ORIGIN[0] + gx, ORIGIN[1] + gz);
  }

  /** A min-heap of columns by ground height. */
  function heap() {
    const keys: number[] = [];
    const at: number[] = [];
    return {
      get size() {
        return at.length;
      },
      push(cell: number, key: number) {
        let n = at.length;
        at.push(cell);
        keys.push(key);
        while (n > 0) {
          const up = (n - 1) >> 1;
          if (keys[up]! <= keys[n]!) break;
          [keys[up], keys[n]] = [keys[n]!, keys[up]!];
          [at[up], at[n]] = [at[n]!, at[up]!];
          n = up;
        }
      },
      pop() {
        const top = at[0]!;
        const [lastAt, lastKey] = [at.pop()!, keys.pop()!];
        if (at.length) {
          at[0] = lastAt;
          keys[0] = lastKey;
          let n = 0;
          for (;;) {
            const [l, r] = [n * 2 + 1, n * 2 + 2];
            let least = n;
            if (l < at.length && keys[l]! < keys[least]!) least = l;
            if (r < at.length && keys[r]! < keys[least]!) least = r;
            if (least === n) break;
            [keys[least], keys[n]] = [keys[n]!, keys[least]!];
            [at[least], at[n]] = [at[n]!, at[least]!];
            n = least;
          }
        }
        return top;
      },
    };
  }

  const NEIGHBOURS = [[1, 0], [-1, 0], [0, 1], [0, -1]] as const;
  /** The column beside another, or -1 off the stage. */
  const besideOf = (cell: number, [dx, dz]: readonly [number, number]) => {
    const [nx, nz] = [(cell % GRID) + dx, Math.floor(cell / GRID) + dz];
    return nx < 0 || nz < 0 || nx >= GRID || nz >= GRID ? -1 : nz * GRID + nx;
  };

  /** A body standing at a level over its columns, with the volume that takes. */
  function lakeOf(seed: number, level: number, cells: readonly number[]): Body {
    const under = cells.filter((cell) => ground[cell]! < level);
    return { seed, level, cells: Int32Array.from(under), volume: under.reduce((sum, cell) => sum + level - ground[cell]!, 0) };
  }

  /**
   * Floods from a column with a volume, the lowest columns joined first, as still water finds its
   * level, over columns not `closed` and never past `cap`. Columns in `pocket` already hold water
   * to the level reached, so going down into one is no spill. It ends with the volume spent; or
   * drained, off the stage or spread past `SPREAD`; or at the cap with water left; or spilling at
   * a lip, over the column past it.
   */
  function flood(seed: number, volume: number, closed: Uint8Array, pocket: Uint8Array, cap: number) {
    const seen = new Uint8Array(GRID * GRID);
    const open = heap();
    const cells: number[] = [];
    let level = ground[seed]!;
    let left = volume;
    open.push(seed, level);
    seen[seed] = 1;
    while (open.size) {
      const cell = open.pop();
      const h = ground[cell]!;
      if (h < level - 1e-6 && cells.length && !pocket[cell]) return { end: 'spill' as const, level, cells, left, at: cell };
      if (h > level) {
        const most = Math.min(h, cap);
        const raise = (most - level) * cells.length;
        if (cells.length && left <= raise) return { end: 'spent' as const, level: level + left / cells.length, cells, left: 0, at: -1 };
        left -= raise;
        level = most;
        if (h > cap) return { end: 'capped' as const, level, cells, left, at: -1 };
      } else left -= level - h;
      cells.push(cell);
      if (cells.length > SPREAD) return { end: 'drained' as const, level, cells, left, at: -1 };
      for (const step of NEIGHBOURS) {
        const next = besideOf(cell, step);
        if (next < 0) return { end: 'drained' as const, level, cells, left, at: -1 };
        if (seen[next] || closed[next] || Number.isNaN(ground[next]!)) continue;
        seen[next] = 1;
        open.push(next, ground[next]!);
      }
    }
    return { end: 'spent' as const, level: level + (cells.length ? left / cells.length : 0), cells, left: 0, at: -1 };
  }

  /** Runs down from a column to the lowest it reaches, over columns not `closed`. */
  function descend(cell: number, closed: Uint8Array) {
    for (;;) {
      let lowest = cell;
      for (const step of NEIGHBOURS) {
        const next = besideOf(cell, step);
        if (next >= 0 && !closed[next] && ground[next]! < ground[lowest]!) lowest = next;
      }
      if (lowest === cell) return cell;
      cell = lowest;
    }
  }

  /**
   * Floods from a column, and what spills at the lip runs down to the next hollow and floods it in
   * turn, never past the lip; a hollow filled to the lip joins the lake above, which rises on.
   * Returns the bodies made, the water left at `cap`, and the water lost off the stage or soaked in.
   */
  function cascade(seed: number, volume: number, closed: Uint8Array, cap: number): { lakes: Body[]; left: number; lost: number } {
    const pocket = new Uint8Array(GRID * GRID);
    for (let merged = 0; merged < 32; merged++) {
      const made = flood(seed, volume, closed, pocket, cap);
      if (made.end === 'capped') return { lakes: [lakeOf(seed, made.level, made.cells)], left: made.left, lost: 0 };
      if (made.end === 'drained') return { lakes: [lakeOf(seed, made.level, made.cells)], left: 0, lost: made.left };
      if (made.end === 'spent') {
        const lowest = made.cells.reduce((low, cell) => Math.min(low, ground[cell]!), Infinity);
        return made.level - lowest < SHEET ? { lakes: [], left: 0, lost: volume } : { lakes: [lakeOf(seed, made.level, made.cells)], left: 0, lost: 0 };
      }
      const below = closed.slice();
      for (const cell of made.cells) below[cell] = 1;
      const down = cascade(descend(made.at, below), made.left, below, made.level);
      if (down.left <= 0) return { lakes: [lakeOf(seed, made.level, made.cells), ...down.lakes], left: 0, lost: down.lost };
      // The hollow below filled to the lip: it is part of this lake now, and all the volume rises together
      for (const lake of down.lakes) for (const cell of lake.cells) pocket[cell] = 1;
    }
    return { lakes: [], left: 0, lost: volume };
  }

  /**
   * Settles every body again over the land as it stands, highest first: each floods from its seed
   * with its volume, and what spills runs on down. A body whose seed now lies under one settled
   * before it joins that one. Water that spreads thinner than `SHEET` or runs off the stage is lost.
   */
  function settle() {
    const started = performance.now();
    readGround();
    owner.fill(-1);
    settledAt.fill(NaN);
    const placed: Body[] = [];
    const closed = new Uint8Array(GRID * GRID);
    const place = (lake: Body) => {
      for (const cell of lake.cells) closed[cell] = 1;
      placed.push(lake);
    };
    for (const body of [...bodies].sort((a, b) => b.level - a.level)) {
      let { seed, volume } = body;
      const under = placed.find((lake) => lake.cells.includes(seed));
      if (under) {
        placed.splice(placed.indexOf(under), 1);
        for (const cell of under.cells) closed[cell] = 0;
        [seed, volume] = [under.seed, under.volume + volume];
      }
      const run = cascade(seed, volume, closed, Infinity);
      lost += run.lost + run.left;
      run.lakes.filter((lake) => lake.volume > 1).forEach(place);
    }
    placed.forEach((lake, n) => {
      for (const cell of lake.cells) {
        owner[cell] = n;
        settledAt[cell] = lake.level;
      }
    });
    bodies = placed;
    const ms = performance.now() - started;
    settles.push(ms);
    history.push({ lost: Math.round(lost), levels: bodies.map((body) => [Number(body.level.toFixed(2)), Math.round(body.volume), body.cells.length]) });
    last = {
      bodies: bodies.map((body) => {
        let [sx, sz] = [0, 0];
        for (const cell of body.cells) [sx, sz] = [sx + (cell % GRID), sz + Math.floor(cell / GRID)];
        const n = Math.max(1, body.cells.length);
        return { middle: [ORIGIN[0] + sx / n, ORIGIN[1] + sz / n], level: body.level, volume: Math.round(body.volume), columns: body.cells.length };
      }),
      lost: Math.round(lost),
      ms,
    };
  }

  /** Stages the tarn: cuts it into the tier, then fills it with pours holding its volume. */
  function update(dt: number) {
    if (stage === 'waiting') {
      const [x, z] = [STAGE.lobes[0].x, STAGE.lobes[0].z];
      if (!blocks.ready || !blocks.holds(x, z) || !blocks.holds(STAGE.lobes[1].x, STAGE.lobes[1].z)) return;
      tier = blocks.ground(x, z);
      const carved = carve(tier, (x, z) => blocks.ground(x, z));
      blocks.stamp([...carved.shapes, ...washOf((x, z) => (Number.isNaN(groundOf(x, z)) ? STAGE.bench : groundOf(x, z)))]);
      grounds = carved.grounds;
      stage = 'carving';
      return;
    }
    if (stage === 'carving') {
      // Until the whole carve has landed, every column reading as cut
      if (blocks.working || grounds.some(([x, z, at]) => groundOf(x, z) !== at)) return;
      readGround();
      // The tarn's volume: the tier's level plus its rise, over every column the carve opened
      const level = tier + STAGE.rise;
      let volume = 0;
      const seed = indexOf(STAGE.lobes[0].x, STAGE.lobes[0].z);
      const cells: number[] = [];
      for (let z = 7880; z < 7940; z++) {
        for (let x = 4205; x < 4340; x++) {
          const cell = indexOf(x, z);
          if (depthAt(x, z) > 0 && level > ground[cell]!) {
            volume += level - ground[cell]!;
            cells.push(cell);
          }
        }
      }
      bodies = [{ seed, volume, level, cells: Int32Array.from(cells) }];
      settle();
      firstGround = ground.slice();
      told.set(settledAt);
      changed = true;
      fillLeft = volume;
      stage = 'filling';
      return;
    }
    if (stage === 'filling') {
      // Pours spread over the tarn, each one's share of the volume over its seconds
      const spots = [...STAGE.lobes.map((lobe) => [lobe.x, lobe.z, FILL.reach] as const), ...[4250, 4276, 4300].map((x) => [x, 7927, FILL.arm] as const)];
      const area = spots.reduce((sum, [, , reach]) => sum + Math.PI * reach * reach, 0);
      const water = fillLeft / (area * FILL.seconds);
      for (const [x, z, reach] of spots) pour(x, z, { seconds: FILL.seconds, reach, water });
      stage = 'standing';
      return;
    }
    if (dirty && !blocks.working) {
      dirty = false;
      const was = held();
      settle();
      // The town learns the new levels once the water has had time to run there
      const takes = Math.max(4, Math.min(120, Math.abs(was - held()) / CARRIES));
      tellIn = Number.isFinite(tellIn) ? Math.max(tellIn, takes) : takes;
      topUp(Math.max(TOPS.seconds, tellIn));
    }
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
      // The shelf come up dry is a ford
      const [fx, fz] = [Math.floor((STAGE.shelf.x0 + STAGE.shelf.x1) / 2), Math.floor((STAGE.arm.z0 + STAGE.arm.z1) / 2)];
      if (!forded && Number.isNaN(told[indexOf(fx, fz)]!)) {
        forded = true;
        const water: [number, number][] = [];
        for (let z = STAGE.arm.z0; z < STAGE.arm.z1; z++) for (let x = STAGE.shelf.x0; x < STAGE.shelf.x1; x++) water.push([x, z]);
        const shore: Shore = { land: groundOf, water, level: tier - 1, toward: [STAGE.hearth.x, STAGE.hearth.z], from: [fx, STAGE.arm.z0 - 4], to: [fx, STAGE.arm.z1 + 3] };
        blocks.stamp(plan('ford', shore, () => 0.5).shapes);
      }
    }
  }
  /**
   * Holds the fluid to the rule below the tarn: each body that is new or stands higher than the town
   * was told is topped up to its level from the widest disc inside it, as the water running down
   * would fill it, over `seconds`. The tarn's own level is left to the fluid draining through the cut.
   */
  function topUp(seconds: number) {
    const tarnSeeds = STAGE.lobes.map((lobe) => indexOf(lobe.x, lobe.z));
    for (const body of bodies) {
      if (tarnSeeds.some((seed) => body.cells.includes(seed)) || body.cells.length === 0) continue;
      // Each column's steps to the nearest column outside the body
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
      const before = told[middle]!;
      if (!Number.isNaN(before) && before >= body.level - SHEET) continue;
      const reach = Math.max(0.5, most - 1);
      pour(ORIGIN[0] + (middle % GRID), ORIGIN[1] + Math.floor(middle / GRID), { seconds, reach, top: body.level, water: (TOPS.over * body.volume) / (Math.PI * reach * reach * seconds) });
    }
  }
  let forded = false;
  let puffs = 0;
  let firstGround = ground;
  /** The volume the tarn itself holds now: the body over the first lobe's middle. */
  const held = () => {
    const seed = indexOf(STAGE.lobes[0].x, STAGE.lobes[0].z);
    return bodies.find((body) => body.cells.includes(seed))?.volume ?? 0;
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
      dirty = true;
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
      return { stage, tier, ...last, settles: [...settles], history, telling: Number.isFinite(tellIn) ? tellIn : 0 };
    },
  };
}
