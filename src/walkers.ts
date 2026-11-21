import { cellOf, type House } from './houses.ts';

/**
 * The town's people as plain state: each has a job that walks a route and back, or stands at the
 * hearth or on the scaffold, and carries what the job needs. The figures are posed from it.
 */

/** What a person carries: a beam on the shoulder, a bucket, a lantern or a basket. */
export type Carry = 'none' | 'beam' | 'bucket' | 'lantern' | 'basket';

export interface Figure {
  x: number;
  y: number;
  z: number;
  /** The way it faces, as an angle from +z towards +x. */
  heading: number;
  /** How far through its stride, in radians, and how fast it moves from 0 standing to 1 walking. */
  phase: number;
  moving: number;
  /** Whether its arms work, as at the hearth's fire or the scaffold. */
  working: boolean;
  carry: Carry;
  /** Which look it has, from 0 to 1. */
  seed: number;
}

type Line = readonly (readonly [number, number])[];

interface Walker {
  figure: Figure;
  job: 'beam' | 'water' | 'errand' | 'build' | 'hearth';
  line?: Line;
  lengths?: number[];
  along: number;
  /** +1 walking out along its line, -1 walking back. */
  way: 1 | -1;
  wait: number;
  speed: number;
}

/** Walking speed in cells a second, the stride a cycle covers, and how long a turn at a route's end takes. */
const SPEED = [1.05, 1.45] as const;
const STRIDE = 1.3;
const RESTS = [1.5, 4.5] as const;

export interface Routes {
  doors: Line[];
  shore: Line;
  work: Line;
}

export function create(count: number, random: () => number) {
  const walkers: Walker[] = [];
  const figures: Figure[] = [];
  const lengthsOf = (line: Line) => {
    const lengths = [0];
    for (let n = 1; n < line.length; n++) lengths.push(lengths[n - 1]! + Math.hypot(line[n]![0] - line[n - 1]![0], line[n]![1] - line[n - 1]![1]));
    return lengths;
  };
  const pointOn = (walker: Walker): [number, number, number] => {
    const { line, lengths } = walker;
    let n = 1;
    while (n < lengths!.length - 1 && lengths![n]! < walker.along) n++;
    const [a, b] = [line![n - 1]!, line![n]!];
    const t = Math.min(1, Math.max(0, (walker.along - lengths![n - 1]!) / Math.max(1e-6, lengths![n]! - lengths![n - 1]!)));
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, Math.atan2(b[0] - a[0], b[1] - a[1])];
  };

  return {
    figures,
    /** Gives each person a job about a laid-out town. */
    start(routes: Routes, hearth: readonly number[], building: House) {
      const jobs: Walker['job'][] = ['beam', 'beam', 'beam', 'beam', 'water', 'water', 'water', 'errand', 'errand', 'errand', 'errand', 'build', 'build', 'hearth', 'hearth', 'hearth'];
      for (let n = 0; n < count; n++) {
        const job = jobs[n % jobs.length]!;
        const figure: Figure = { x: hearth[0]!, y: hearth[1]!, z: hearth[2]!, heading: 0, phase: random() * 6.28, moving: 0, working: false, carry: 'none', seed: random() };
        const line = job === 'beam' ? routes.work : job === 'water' ? routes.shore : job === 'errand' ? routes.doors[Math.floor(random() * routes.doors.length)] : undefined;
        const walker: Walker = { figure, job, line: line?.length ? line : undefined, along: 0, way: random() < 0.5 ? 1 : -1, wait: random() * 2, speed: SPEED[0] + random() * (SPEED[1] - SPEED[0]) };
        if (walker.line) {
          walker.lengths = lengthsOf(walker.line);
          walker.along = random() * walker.lengths.at(-1)!;
        }
        if (job === 'hearth') {
          const angle = (n / 3) * Math.PI * 2 + random() * 0.8;
          figure.x = hearth[0]! + Math.cos(angle) * 2.6;
          figure.z = hearth[2]! + Math.sin(angle) * 2.6;
          figure.heading = Math.atan2(hearth[0]! - figure.x, hearth[2]! - figure.z);
          figure.working = n % 3 === 0;
        }
        if (job === 'build') {
          const { plot, floor } = building;
          const u = n % 2 === 0 ? 1 : plot.width - 2;
          const [x, z] = cellOf(plot, u, -1);
          const [bx, bz] = cellOf(plot, u, 0);
          Object.assign(figure, { x: x + 0.5, y: floor + 3, z: z + 0.5, heading: Math.atan2(bx - x, bz - z), working: true });
        }
        walkers.push(walker);
        figures.push(figure);
      }
    },

    /** Moves everyone on by `dt`, lanterns lit as `dusk` rises, standing where `standOn` finds a floor near their height. */
    update(dt: number, dusk: number, standOn: (x: number, z: number, from: number) => number) {
      for (const walker of walkers) {
        const { figure } = walker;
        const lit = dusk > 0.35 && figure.seed < 0.85;
        if (walker.job === 'hearth') {
          figure.carry = lit && figure.seed < 0.5 ? 'lantern' : 'none';
          figure.y = standOn(Math.floor(figure.x), Math.floor(figure.z), figure.y);
        }
        if (walker.job === 'build') figure.carry = 'none';
        if (!walker.line) {
          figure.moving = 0;
          continue;
        }
        const total = walker.lengths!.at(-1)!;
        if (walker.wait > 0) {
          walker.wait -= dt;
          figure.moving = Math.max(0, figure.moving - dt * 4);
          if (walker.wait <= 0) walker.way = walker.way === 1 ? -1 : 1;
        } else {
          walker.along += walker.way * walker.speed * dt;
          figure.moving = Math.min(1, figure.moving + dt * 4);
          if (walker.along <= 0 || walker.along >= total) {
            walker.along = Math.min(total, Math.max(0, walker.along));
            walker.wait = RESTS[0] + random() * (RESTS[1] - RESTS[0]);
          }
        }
        figure.phase += ((walker.speed * dt) / STRIDE) * Math.PI * 2 * figure.moving;
        const [x, z, heading] = pointOn(walker);
        figure.x = x;
        figure.z = z;
        figure.y = standOn(Math.floor(x), Math.floor(z), figure.y);
        const facing = walker.way === 1 ? heading : heading + Math.PI;
        let turn = facing - figure.heading;
        turn = Math.atan2(Math.sin(turn), Math.cos(turn));
        figure.heading += turn * Math.min(1, dt * 6);
        // Beams go out to the site and come back empty; water comes home from the shore; errands carry a basket by day
        if (walker.job === 'beam') figure.carry = walker.way === 1 ? 'beam' : lit ? 'lantern' : 'none';
        if (walker.job === 'water') figure.carry = 'bucket';
        if (walker.job === 'errand') figure.carry = lit ? 'lantern' : figure.seed < 0.5 ? 'basket' : 'none';
      }
    },
  };
}
