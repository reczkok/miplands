/**
 * The town's people as plain state. The town hands each a task: to walk a line and back carrying
 * one thing out and another home, or to walk a line once and stand at its end, working or waiting.
 * The figures are posed from it.
 */

/**
 * What a person carries: a beam or a log on the shoulder, a stone in both arms, a sheaf of reed,
 * a bucket, a lantern, a basket or a catch of fish; or the tool of a trade, an axe, a pick, a hoe,
 * a sickle, a rod or a hammer.
 */
export type Carry = 'none' | 'beam' | 'log' | 'stone' | 'barrow' | 'sheaf' | 'bucket' | 'yoke' | 'lantern' | 'basket' | 'fish' | 'axe' | 'pick' | 'hoe' | 'sickle' | 'rod' | 'hammer';

export interface Figure {
  x: number;
  y: number;
  z: number;
  /** The way it faces, as an angle from +z towards +x. */
  heading: number;
  /** How far through its stride, in radians, and how fast it moves from 0 standing to 1 walking. */
  phase: number;
  moving: number;
  /** Whether its arms work, as at the hearth's fire or a wall going up. */
  working: boolean;
  carry: Carry;
  /** Which look it has, from 0 to 1. */
  seed: number;
  /** Whether it is indoors, out of sight. */
  inside: boolean;
}

export type Line = readonly (readonly [number, number])[];

/**
 * Walk `lead` to the start of `line`, then `line` out and back for good, carrying `out` on the way
 * out and `home` on the way back. At the start it works `work` seconds with `tool`, facing `face`,
 * then takes a load with `pick`: none yet, and it waits there; `'again'`, and it works again
 * first. At the end it leaves the load with `drop` and rests `rest` seconds, or a while. A load
 * taken and never left goes back by `lost` when the task changes. `pace` walks it at one speed,
 * so people sent out together stay together.
 */
export interface Shuttle {
  kind: 'shuttle';
  line: Line;
  lead?: Line;
  out: Carry;
  home: Carry;
  work?: number | (() => number);
  tool?: Carry;
  face?: readonly [number, number];
  pick?: () => boolean | 'again';
  drop?: () => void;
  lost?: () => void;
  rest?: number;
  pace?: number;
}

/** Walk `line` once, then stand at its end, `y` up if given, facing `face`, working or not; or go `inside`, as through a door. */
export interface Stand {
  kind: 'stand';
  line: Line;
  y?: number;
  face: readonly [number, number];
  working: boolean;
  carry: Carry;
  inside?: boolean;
  /** Walks it at one speed, as a party in file keeps its spacing. */
  pace?: number;
}

export type Task = Shuttle | Stand;

interface Walker {
  figure: Figure;
  task?: Task;
  /** The line it walks now, a shuttle's lead until it reaches its line, and that line's lengths. */
  line: Line;
  leading: boolean;
  lengths: number[];
  along: number;
  /** +1 walking out along its line, -1 walking back. */
  way: 1 | -1;
  wait: number;
  speed: number;
  /** At a shuttle's start: the work left there before its next load, and whether it carries one. */
  start: boolean;
  work: number;
  loaded: boolean;
}

/** Walking speed in cells a second, the stride a cycle covers, and how long a turn at a line's end takes. */
const SPEED = [1.05, 1.45] as const;
const STRIDE = 1.3;
const RESTS = [1.5, 4.5] as const;
/** How lit the dusk is when people who carry nothing take up lanterns. */
const LANTERNS = 0.35;
/** How often someone waiting at an empty pile looks again, in seconds. */
const RECHECK = 1;

const speedOf = (walker: Walker) => walker.task?.pace || walker.speed;
const workOf = (task: Shuttle) => (typeof task.work === 'function' ? task.work() : (task.work ?? 0));

const lengthsOf = (line: Line) => {
  const lengths = [0];
  for (let n = 1; n < line.length; n++) lengths.push(lengths[n - 1]! + Math.hypot(line[n]![0] - line[n - 1]![0], line[n]![1] - line[n - 1]![1]));
  return lengths;
};

export function create(random: () => number) {
  const walkers: Walker[] = [];
  const figures: Figure[] = [];

  /** Where along its line a walker is, and the way the line runs there. */
  const pointOn = (walker: Walker): [number, number, number] => {
    const { line, lengths } = walker;
    if (line.length < 2) return [line[0]![0], line[0]![1], walker.figure.heading];
    let n = 1;
    while (n < lengths.length - 1 && lengths[n]! < walker.along) n++;
    const [a, b] = [line[n - 1]!, line[n]!];
    const t = Math.min(1, Math.max(0, (walker.along - lengths[n - 1]!) / Math.max(1e-6, lengths[n]! - lengths[n - 1]!)));
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, Math.atan2(b[0] - a[0], b[1] - a[1])];
  };

  return {
    figures,

    /** Adds a person standing at a point, with no task yet. */
    add(at: readonly number[]) {
      const figure: Figure = { x: at[0]!, y: at[1]!, z: at[2]!, heading: random() * 6.28, phase: random() * 6.28, moving: 0, working: false, carry: 'none', seed: random(), inside: false };
      walkers.push({ figure, line: [[figure.x, figure.z]], leading: false, lengths: [0], along: 0, way: 1, wait: 0, speed: SPEED[0] + random() * (SPEED[1] - SPEED[0]), start: false, work: 0, loaded: false });
      figures.push(figure);
    },

    /** Gives person `n` a task; a shuttle starts somewhere along its line, `spread` over it. */
    assign(n: number, task: Task, spread = false) {
      const walker = walkers[n]!;
      if (walker.loaded && walker.task?.kind === 'shuttle') walker.task.lost?.();
      walker.loaded = false;
      walker.task = task;
      walker.leading = task.kind === 'shuttle' && (task.lead?.length ?? 0) > 1;
      walker.line = walker.leading && task.kind === 'shuttle' ? task.lead! : task.line;
      if (walker.line.length === 0) walker.line = [[walker.figure.x, walker.figure.z]];
      walker.lengths = lengthsOf(walker.line);
      walker.way = 1;
      walker.wait = random() * 1.5;
      walker.along = spread && !walker.leading ? random() * walker.lengths.at(-1)! : 0;
      walker.figure.working = false;
      walker.start = task.kind === 'shuttle' && !walker.leading && walker.along === 0;
      walker.work = walker.start && task.kind === 'shuttle' ? workOf(task) : 0;
    },

    /** Whether person `n` stands where its task asked, working or waiting. */
    standing(n: number) {
      const walker = walkers[n]!;
      return walker.task?.kind === 'stand' && walker.along >= walker.lengths.at(-1)!;
    },

    /** Moves everyone on by `dt`, lanterns taken up as `dusk` rises, standing where `standOn` finds a floor near their height. */
    update(dt: number, dusk: number, standOn: (x: number, z: number, from: number) => number) {
      for (const walker of walkers) {
        const { figure, task } = walker;
        if (!task) continue;
        const total = walker.lengths.at(-1)!;
        const lit = dusk > LANTERNS && figure.seed < 0.85;
        const there = task.kind === 'stand' && walker.along >= total;
        let working = false;
        if (there) {
          working = task.working;
        } else if (task.kind === 'shuttle' && walker.start) {
          // At the start: work, then take a load, or wait for one
          if (walker.work > 0) {
            walker.work -= dt;
            working = task.work !== undefined;
          } else if (walker.wait > 0) {
            walker.wait -= dt;
          } else {
            const took = task.pick ? task.pick() : true;
            if (took === true) {
              walker.start = false;
              walker.loaded = true;
              walker.way = 1;
            } else if (took === 'again') walker.work = workOf(task);
            else walker.wait = RECHECK;
          }
        } else if (walker.wait > 0) {
          walker.wait -= dt;
          // Rested at the line's end: back along it
          if (walker.wait <= 0 && task.kind === 'shuttle' && !walker.leading && walker.along >= total) walker.way = -1;
        } else {
          walker.along += walker.way * speedOf(walker) * dt;
          if (walker.leading && walker.along >= total) {
            // At the start of its line: on to it
            walker.leading = false;
            walker.line = task.line.length ? task.line : walker.line;
            walker.lengths = lengthsOf(walker.line);
            walker.along = 0;
            if (task.kind === 'shuttle') [walker.start, walker.work] = [true, workOf(task)];
          } else if (task.kind === 'shuttle' && walker.way === -1 && walker.along <= 0) {
            walker.along = 0;
            walker.start = true;
            walker.work = task.work === undefined ? RESTS[0] + random() * (RESTS[1] - RESTS[0]) : workOf(task);
          } else if (task.kind === 'shuttle' && walker.way === 1 && walker.along >= total) {
            walker.along = total;
            if (walker.loaded) task.drop?.();
            walker.loaded = false;
            walker.wait = task.rest ?? RESTS[0] + random() * (RESTS[1] - RESTS[0]);
          } else if (walker.along >= total) {
            walker.along = total;
          }
        }
        const moving = !there && !walker.start && walker.wait <= 0 && !(task.kind === 'stand' && walker.along >= total);
        figure.moving = moving ? Math.min(1, figure.moving + dt * 4) : Math.max(0, figure.moving - dt * 4);
        figure.working = working;
        figure.inside = there && task.kind === 'stand' && task.inside === true;
        if (working) figure.phase += dt * 5;
        figure.phase += ((speedOf(walker) * dt) / STRIDE) * Math.PI * 2 * figure.moving;
        const [x, z, heading] = pointOn(walker);
        figure.x = x;
        figure.z = z;
        figure.y = there && task.kind === 'stand' && task.y !== undefined ? task.y : standOn(Math.floor(x), Math.floor(z), figure.y);
        const face = there && task.kind === 'stand' ? task.face : task.kind === 'shuttle' && walker.start && task.face ? task.face : undefined;
        const facing = face ? Math.atan2(face[0] - x, face[1] - z) : walker.way === 1 ? heading : heading + Math.PI;
        let turn = facing - figure.heading;
        turn = Math.atan2(Math.sin(turn), Math.cos(turn));
        figure.heading += turn * Math.min(1, dt * 6);
        let carry: Carry;
        if (task.kind === 'stand') carry = task.carry;
        else if (walker.start) carry = working ? (task.tool ?? 'none') : walker.work > 0 || walker.wait > 0 ? (task.tool ?? task.home) : task.home;
        else carry = walker.leading ? (task.tool ?? 'none') : walker.loaded ? task.out : task.home;
        figure.carry = carry === 'none' && lit ? 'lantern' : carry;
      }
    },
  };
}
