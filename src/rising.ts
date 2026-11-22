import { instances, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import type { TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import type { Blocks, Shape } from './blocks.ts';
import { Mode } from './bricks.ts';
import { Kind } from './cells.ts';
import { COLORS } from './land.ts';

/**
 * A monument or a relay standing up where it was set, drawn as blocks until it stands and then laid
 * into the land at once with the rubble round its foot. It grows out of the ground, pushing up
 * through turf that splits and tumbles off its shoulders with dust rolling out at its foot, the core
 * riding up inside it.
 */

type V3 = [number, number, number];

/** The most blocks drawn at once, standing up, tumbling or in flight. */
const CUBES = 3072;
/** How fast loose blocks fall, in cells a second a second. */
const GRAVITY = 32;
/** How long a monument and a relay take to stand, in seconds. */
const SECONDS = { big: 7, small: 1.6 } as const;
/**
 * Growing: the column's top climbs as `1 - (1 - t) ** ease` of the way; the turf over it comes loose,
 * each block slipping off between `slips` of the way up, sliding out over the shoulder at `slide`
 * cells a second, hopping `hop` up and tumbling `spin` turns a second, to come to rest `skirt` cells
 * past the footprint's edge, the nearer rings likelier; the column shudders `shudder` cells, dying
 * away as it tops out; and dust rolls out at its foot every `dust` seconds.
 */
const GROW = { ease: 1.7, slips: [0.02, 0.16], slide: [1.4, 2.4], hop: [0.4, 1.4], spin: [0.4, 1.6], skirt: 3, shudder: 0.06, dust: 0.18 } as const;
/** How much bigger than a cell a moving block is drawn, so it covers the land's cell it stands in. */
const PROUD = 1.004;
const STONE = COLORS[Kind.stone]!;
const colorOf = (kind: number): V3 => {
  const c = COLORS[kind] ?? STONE;
  return [c.x, c.y, c.z];
};

export interface Needs {
  blocks: Pick<Blocks, 'get' | 'ground' | 'holds'>;
  /** The land's height at a column, read from the levels where the volume no longer holds it. */
  ground: (x: number, z: number) => number;
  /** Rolls dust out over the ground round a point, `radius` cells round, of the ground's kind, `puffs` of it. */
  dust?: (at: readonly number[], radius: number, kind: number, puffs: number) => void;
}

/** What stands up: its cells, the footprint round its middle, and how it is laid. */
export interface Job {
  /** The column at its middle, and how many cells its footprint reaches out either side, and its pushing column's. */
  x: number;
  z: number;
  half: number;
  pit: number;
  /** Whether it is a monument rather than a relay, which sets its time. */
  big: boolean;
  /** Every cell it holds once it stands. */
  cells: readonly { at: V3; kind: number }[];
  /** Where its core shines once it stands. */
  crown: V3;
  /** Lays its cells into the land with the rubble come to rest round it, calling back once they are in. */
  lay: (rubble: readonly { at: V3; kind: number }[], laid: () => void) => void;
  /** Hears it stand, laid. */
  stood: () => void;
}

interface Cube {
  id: instances.Id;
  at: V3;
}

interface Loose {
  id: instances.Id;
  at: V3;
  kind: number;
  /** The cell it sat in, which it rides up from, and when it slips off the column's top. */
  rest: number;
  slip: number;
  velocity?: V3;
  /** The cell it comes to rest in once off the shoulder, and whether it lies there. */
  to?: V3;
  lies?: boolean;
  axis: V3;
  spin: number;
  turned: number;
}

/** Shapes that fill air with the cells given, one a kind, to lay in one stamp. */
export function shapesOf(cells: readonly { at: V3; kind: number }[]): Shape[] {
  const kinds = new Map<number, { ats: V3[]; min: V3; max: V3 }>();
  for (const { at, kind } of cells) {
    let one = kinds.get(kind);
    if (!one) kinds.set(kind, (one = { ats: [], min: [...at], max: [...at] }));
    one.ats.push(at);
    for (let axis = 0; axis < 3; axis++) {
      one.min[axis] = Math.min(one.min[axis]!, at[axis]!);
      one.max[axis] = Math.max(one.max[axis]!, at[axis]!);
    }
  }
  return [...kinds].map(([kind, { ats, min, max }]) => {
    const size: V3 = [max[0] - min[0] + 1, max[1] - min[1] + 1, max[2] - min[2] + 1];
    const bits = new Uint32Array(Math.ceil((size[0] * size[1] * size[2]) / 32));
    for (const [x, y, z] of ats) {
      const bit = x - min[0] + size[0] * (z - min[2] + size[2] * (y - min[1]));
      bits[bit >> 5]! |= 1 << (bit & 31);
    }
    return { min, size, kind, mode: Mode.fill, bits };
  });
}

interface Standing {
  job: Job;
  start: number;
  seconds: number;
  cubes: Cube[];
  /** The lowest cell drawn, the floor of the pit it pushes out of, and the column's top. */
  floor: number;
  top: number;
  dusted: number;
  laying: boolean;
}

export function create(root: TgpuRoot, needs: Needs) {
  const { blocks } = needs;
  const cube = meshes.box();
  const pool = meshPool.create(root, meshPool.roomFor([cube]));
  const box = pool.add(cube);
  const set = instances.create(root, pool, { capacity: CUBES });
  const turning = quat.create();
  let standing: Standing | undefined;
  let loose: Loose[] = [];
  /** How many blocks lie on each column of the skirt, while one stands up. */
  const piled = new Map<string, number>();
  let time = 0;
  let state = 0x2545f491;
  const random = () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const between = (range: readonly [number, number]) => range[0] + (range[1] - range[0]) * random();
  const unit = (): V3 => {
    const [a, b] = [random() * Math.PI * 2, random() * 2 - 1];
    const r = Math.sqrt(1 - b * b);
    return [Math.cos(a) * r, b, Math.sin(a) * r];
  };
  /** A little of each block's own shade, as the land's cells vary. */
  const shaded = (color: V3): V3 => {
    const k = 0.94 + random() * 0.1;
    return [color[0] * k, color[1] * k, color[2] * k];
  };
  const groundOf = (x: number, z: number) => needs.ground(Math.floor(x), Math.floor(z));
  const topKind = (x: number, z: number) => (blocks.holds(x, z) ? blocks.get(x, blocks.ground(x, z) - 1, z) : Kind.grass);
  const count = () => (standing?.cubes.length ?? 0) + loose.length;

  /** The cells of a job that ever show: on its surface, and over the pit or the ground round it. */
  function shown(job: Job, floor: number) {
    const held = new Set(job.cells.map(({ at }) => `${at[0]},${at[1]},${at[2]}`));
    const out = (x: number, y: number, z: number) => !held.has(`${x},${y},${z}`);
    return job.cells.filter(({ at: [x, y, z] }) => {
      const inPit = Math.abs(x - job.x) <= job.pit && Math.abs(z - job.z) <= job.pit;
      if (y < (inPit ? floor : blocks.ground(x, z) - 1)) return false;
      return out(x + 1, y, z) || out(x - 1, y, z) || out(x, y + 1, z) || out(x, y - 1, z) || out(x, y, z + 1) || out(x, y, z - 1);
    });
  }

  /** Starts a job standing up. Says whether it could: one stands at a time. */
  function start(job: Job) {
    if (standing) return false;
    const seconds = SECONDS[job.big ? 'big' : 'small'];
    // The pit the column pushes out of: one under the lowest ground over it
    let floor = Infinity;
    for (let dz = -job.pit; dz <= job.pit; dz++) for (let dx = -job.pit; dx <= job.pit; dx++) floor = Math.min(floor, blocks.ground(job.x + dx, job.z + dz) - 1);
    const top = Math.max(...job.cells.map(({ at }) => at[1] + 1));
    const cells = shown(job, floor);
    if (cells.length + count() > CUBES) return false;
    piled.clear();
    const one: Standing = { job, start: time, seconds, cubes: [], floor, top, dusted: 0, laying: false };
    // The turf over the column comes loose; the land under it stays until the stamp lays the column over it
    for (let dz = -job.pit; dz <= job.pit; dz++) {
      for (let dx = -job.pit; dx <= job.pit; dx++) {
        const [x, z] = [job.x + dx, job.z + dz];
        const y = blocks.ground(x, z) - 1;
        const kind = blocks.get(x, y, z);
        if (kind === Kind.air || count() >= CUBES) continue;
        const edge = Math.max(Math.abs(dx), Math.abs(dz)) / Math.max(1, job.pit);
        loose.push({
          id: set.add(box, { position: [x + 0.5, y + 0.5, z + 0.5], scale: [PROUD, PROUD, PROUD], color: shaded(colorOf(kind)), roughness: 0.95 }),
          at: [x + 0.5, y + 0.5, z + 0.5],
          kind,
          rest: y,
          // The edge's blocks slip first, the middle's ride higher
          slip: one.start + seconds * (GROW.slips[0] + (GROW.slips[1] - GROW.slips[0]) * (1 - edge) * random()),
          axis: unit(),
          spin: between(GROW.spin) * Math.PI * 2,
          turned: 0,
        });
      }
    }
    // The blocks it is made of, out of sight under the land until it pushes up
    for (const { at, kind } of cells) {
      const color = shaded(colorOf(kind));
      one.cubes.push({ id: set.add(box, { position: [at[0] + 0.5, at[1] - top - 9999, at[2] + 0.5], scale: [PROUD, PROUD, PROUD], color, roughness: 0.9 }), at });
    }
    standing = one;
    return true;
  }
  /** Where the growing column's cells stand now: how far under their places, and the shudder. */
  const growth = (one: Standing, t: number) => {
    const climbed = 1 - (1 - t) ** GROW.ease;
    const under = (one.top - one.floor) * (1 - climbed);
    const shake = GROW.shudder * (1 - t);
    return { under, dx: shake * Math.sin(time * 37), dz: shake * Math.cos(time * 41) };
  };

  function stepGrow(one: Standing, t: number) {
    const { under, dx, dz } = growth(one, t);
    for (const made of one.cubes) set.write(made.id, { position: [made.at[0] + 0.5 + dx, made.at[1] + 0.5 - under, made.at[2] + 0.5 + dz] });
    const top = one.top - under;
    // Dust rolling out at its foot while it pushes
    if (needs.dust && t < 1 && time - one.dusted > GROW.dust) {
      one.dusted = time;
      const { x, z, half } = one.job;
      needs.dust([x + 0.5, groundOf(x + half + 1, z), z + 0.5], half + 1.5, topKind(x + half + 1, z), Math.round(3 + 5 * (1 - t) * Math.min(1, one.job.half / 2)));
    }
    return top;
  }

  /** Where a block slipping off the column at `at` comes to rest: a cell in the skirt round the footprint, on any already lying there. */
  function restOf(job: Job, at: V3): V3 {
    const [ox, oz] = [at[0] - job.x - 0.5, at[2] - job.z - 0.5];
    const far = Math.max(Math.abs(ox), Math.abs(oz)) || 1;
    const ring = job.half + 1 + Math.floor(random() ** 1.6 * GROW.skirt);
    const [x, z] = [job.x + Math.round((ox / far) * ring), job.z + Math.round((oz / far) * ring)];
    const key = `${x},${z}`;
    const y = groundOf(x, z) + (piled.get(key) ?? 0);
    piled.set(key, (piled.get(key) ?? 0) + 1);
    return [x, y, z];
  }

  /**
   * The turf tumbling off: riding the column's top until it slips, sliding out over the shoulder,
   * then falling to land in the skirt round the foot and lying there, until the stamp lays it.
   */
  function stepLoose(dt: number, top: number | undefined) {
    const job = standing?.job;
    for (const one of loose) {
      if (one.lies) continue;
      if (!one.velocity) {
        if (!job || top === undefined || time < one.slip) {
          one.at[1] = Math.max(one.rest + 0.5, (top ?? 0) + 0.5);
          set.write(one.id, { position: one.at });
          continue;
        }
        // Out from the middle, the middle's own block any way
        const away = random() * Math.PI * 2;
        let [ox, oz] = [one.at[0] - job.x - 0.5, one.at[2] - job.z - 0.5];
        if (!ox && !oz) [ox, oz] = [Math.cos(away), Math.sin(away)];
        const out = Math.hypot(ox, oz);
        const slide = between(GROW.slide);
        one.velocity = [(ox / out) * slide, between(GROW.hop), (oz / out) * slide];
      }
      const v = one.velocity;
      const over = job && Math.abs(one.at[0] - job.x - 0.5) < job.pit + 0.5 && Math.abs(one.at[2] - job.z - 0.5) < job.pit + 0.5;
      if (job && !over && !one.to) {
        // Off the shoulder: it falls to its place in the skirt, its way out set to land there
        one.to = restOf(job, one.at);
        const drop = one.at[1] - (one.to[1] + 0.5);
        const fall = (v[1] + Math.sqrt(Math.max(0, v[1] * v[1] + 2 * GRAVITY * drop))) / GRAVITY || 0.1;
        v[0] = (one.to[0] + 0.5 - one.at[0]) / fall;
        v[2] = (one.to[2] + 0.5 - one.at[2]) / fall;
      }
      v[1] -= GRAVITY * dt;
      for (let axis = 0; axis < 3; axis++) one.at[axis]! += v[axis]! * dt;
      one.turned += one.spin * dt;
      if (over && top !== undefined && one.at[1] - 0.5 <= top) {
        // On the column's shoulder: it skips and slides on outwards
        one.at[1] = top + 0.5;
        v[1] = Math.abs(v[1]) * 0.3;
      } else if (one.to && one.at[1] - 0.5 <= one.to[1]) {
        one.lies = true;
        one.at = [one.to[0] + 0.5, one.to[1] + 0.5, one.to[2] + 0.5];
        needs.dust?.(one.at, 0.6, one.kind, 1);
        set.write(one.id, { position: one.at, rotation: [0, 0, 0, 1] });
        continue;
      }
      quat.fromAxisAngle(one.axis, one.turned, turning);
      set.write(one.id, { position: one.at, rotation: [...turning] as [number, number, number, number] });
    }
  }

  return {
    renderer: set.renderer(),
    start,

    /** Whether something is standing up now. */
    get busy() {
      return standing !== undefined;
    },

    /**
     * Steps what stands up by `dt` seconds. Returns where its core shines now, riding its top, or
     * none.
     */
    update(dt: number) {
      time += dt;
      const one = standing;
      let top: number | undefined;
      let core: V3 | undefined;
      if (one && !one.laying) {
        const t = Math.min(1, (time - one.start) / one.seconds);
        const { crown } = one.job;
        top = stepGrow(one, t);
        core = [crown[0], Math.min(crown[1], top + 0.6), crown[2]];
        if (t >= 1 && loose.every((block) => block.lies)) {
          // It stands: the column and the rubble lying round it go into the land in one edit
          one.laying = true;
          const lying = loose;
          loose = [];
          one.job.lay(
            lying.map((block) => ({ at: [block.to![0], block.to![1], block.to![2]] as V3, kind: block.kind })),
            () => {
              for (const made of one.cubes) set.remove(made.id);
              for (const block of lying) set.remove(block.id);
              if (standing === one) standing = undefined;
              one.job.stood();
            },
          );
        }
      } else if (one) core = one.job.crown;
      stepLoose(dt, top);
      set.flush();
      return core;
    },

    destroy() {
      set.destroy();
      pool.destroy();
    },
  };
}
