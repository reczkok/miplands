/**
 * Finds the eye for a shot of a building: of candidate ground points round it, the one that sees it
 * whole, three-quarter on, with the sun from the side or behind, and nothing standing in the near
 * cells of its view, as the architect's stage 3 brief sets it.
 */
type V3 = [number, number, number];

/** The vertical field of view and the frame's shape, as `scene.ts` draws them. */
export const FOV = 1.05;
const ASPECT = 16 / 9;
/** The part of the frame the subject must stay inside. */
const MARGIN = 0.92;
/** How far from the eye anything standing in the view rules it out, and how far it still clutters the frame. */
const NEAR = 6;
const MID = 12;
const TAN_V = Math.tan(FOV / 2);
const TAN_H = TAN_V * ASPECT;

export interface World {
  /** Whether a cell is solid. */
  solid(x: number, y: number, z: number): boolean;
  /** Whether a thing that is not cells stands in a cell: a prop, a dressing row, a scaffold. */
  things?(x: number, y: number, z: number): boolean;
  /** The ground to stand on in a column, nearest `from`: the first air cell over it. */
  standOn(x: number, z: number, from: number): number;
  /** Where people stand, held still for the shot. */
  people: readonly { x: number; z: number }[];
  /** Columns that never count as standing in the view: the subject's own. */
  own?: (x: number, z: number) => boolean;
  /** A bonus for a stand, such as being on a path. */
  bonus?: (x: number, stand: number, z: number) => number;
}

export interface Subject {
  /** Points on its outline: corners at the foot and at the top. */
  outline: V3[];
  /** Its middle, aimed at. */
  middle: V3;
  /** The way its front faces, as an angle in x and z (`atan2(z, x)`); none for a subject without one. */
  front?: number;
  /** The level its ground is at. */
  floor: number;
}

export interface Options {
  /** The share of the frame the subject should fill. */
  fill?: number;
  /** The way to the sun. */
  toSun: readonly number[];
  /** The eye's height over its stand. */
  height?: number;
  /** The eye's height in the world, held in the open there rather than over a stand, for a subject seen from its own middle height. */
  level?: number;
  /** Where else the frame should take in, pulling the aim towards it by `pull`. */
  toward?: V3;
  pull?: number;
}

export interface Eye {
  eye: V3;
  target: V3;
  score: number;
  /** How far ahead of the eye the subject's nearest outline point lies, along the view. */
  near: number;
  why: Record<string, number>;
}

const normal = (v: V3): V3 => {
  const l = Math.hypot(...v) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** A camera at `eye` looking along `forward`: where points fall in the frame, -1 to 1 each way. */
function cameraOf(eye: V3, forward: V3) {
  const f = normal(forward);
  const r = normal(cross(f, [0, 1, 0]));
  const u = cross(r, f);
  return {
    f,
    r,
    project(p: V3) {
      const d: V3 = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]];
      const z = dot(d, f);
      if (z < 0.3) return undefined;
      return [dot(d, r) / z / TAN_H, dot(d, u) / z / TAN_V] as const;
    },
    ray(x: number, y: number): V3 {
      return normal([f[0] + r[0] * x * TAN_H + u[0] * y * TAN_V, f[1] + r[1] * x * TAN_H + u[1] * y * TAN_V, f[2] + r[2] * x * TAN_H + u[2] * y * TAN_V]);
    },
  };
}
type Camera = ReturnType<typeof cameraOf>;

/** The frame's extent over a set of points, or undefined if one falls behind the eye. */
function extentOf(camera: Camera, points: V3[]) {
  let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
  for (const p of points) {
    const at = camera.project(p);
    if (!at) return undefined;
    x0 = Math.min(x0, at[0]);
    x1 = Math.max(x1, at[0]);
    y0 = Math.min(y0, at[1]);
    y1 = Math.max(y1, at[1]);
  }
  return { x0, x1, y0, y1 };
}

/**
 * What stands in the view over the eye's feet, sampled across the frame: how many cells within
 * `NEAR`, and the share of the frame that something other than the subject fills within `MID`.
 */
function standingIn(world: World, eye: V3, camera: Camera, foot: number) {
  const near = new Set<string>();
  let rays = 0;
  let cluttered = 0;
  for (let gy = -0.9; gy <= 0.91; gy += 0.3) {
    for (let gx = -0.9; gx <= 0.91; gx += 0.3) {
      const ray = camera.ray(gx, gy);
      rays++;
      for (let r = 0.6; r <= MID; r += 0.3) {
        const [x, y, z] = [Math.floor(eye[0] + ray[0] * r), Math.floor(eye[1] + ray[1] * r), Math.floor(eye[2] + ray[2] * r)];
        // The ground under the view, falling away or a step up at the feet, is no screen; a thing on it is
        const ground = y < foot + 1;
        if (ground && world.solid(x, y, z)) break;
        if (y < foot) continue;
        if (world.own?.(x, z)) break;
        if ((!ground && world.solid(x, y, z)) || world.things?.(x, y, z)) {
          if (r <= NEAR) near.add(`${x},${y},${z}`);
          cluttered++;
          break;
        }
      }
    }
  }
  return { near: near.size, clutter: cluttered / rays };
}

/** The best of `candidates` for a shot of `subject`, as `rankEyes` ranks them. */
export const findEye = (world: World, subject: Subject, candidates: readonly (readonly [number, number])[], options: Options): Eye | undefined => rankEyes(world, subject, candidates, options)[0];

/**
 * `candidates` (ground points, x and z) for a shot of `subject`, best first: those breaking the
 * fewest hard rules first, then by score.
 */
export function rankEyes(world: World, subject: Subject, candidates: readonly (readonly [number, number])[], options: Options): Eye[] {
  const height = options.height ?? 1.7;
  const fill = options.fill ?? 0.7;
  const sun = normal([options.toSun[0]!, 0, options.toSun[2]!]);
  const ranked: Eye[] = [];
  for (const [cx, cz] of candidates) {
    const [x, z] = [Math.floor(cx), Math.floor(cz)];
    const filled = (y: number) => world.solid(x, y, z) || world.things?.(x, y, z) === true;
    // On walkable ground near the subject's level, with headroom; an eye at a set height, in the open
    const stand = options.level === undefined ? world.standOn(x, z, subject.floor) : Math.floor(options.level - height);
    if (options.level === undefined && (stand - subject.floor > 3 || subject.floor - stand > 4 || !world.solid(x, stand - 1, z))) continue;
    if (filled(stand) || filled(stand + 1) || filled(stand + 2)) continue;
    const eye: V3 = [x + 0.5, options.level ?? stand + height, z + 0.5];
    // Aimed at the subject's middle, pulled towards what else the frame takes in, else centred on its outline
    let aim: V3 = subject.middle;
    if (options.toward) {
      const pull = options.pull ?? 0.35;
      aim = [aim[0] + (options.toward[0] - aim[0]) * pull, aim[1] + (options.toward[1] - aim[1]) * pull, aim[2] + (options.toward[2] - aim[2]) * pull];
    }
    let camera = cameraOf(eye, [aim[0] - eye[0], aim[1] - eye[1], aim[2] - eye[2]]);
    let extent = extentOf(camera, subject.outline);
    if (!extent) continue;
    if (!options.toward) {
      camera = cameraOf(eye, camera.ray((extent.x0 + extent.x1) / 2, (extent.y0 + extent.y1) / 2));
      extent = extentOf(camera, subject.outline);
      if (!extent) continue;
    }
    let broken = 0;
    // The whole outline in frame
    const outside = Math.max(0, extent.x1 - MARGIN, -MARGIN - extent.x0, extent.y1 - MARGIN, -MARGIN - extent.y0);
    if (outside > 0) broken++;
    // Nothing standing in the near cells of the view, and no one in them
    const { near: standing, clutter } = standingIn(world, eye, camera, stand);
    if (standing > 0) broken++;
    // People in the near cells rule an eye out; further in, each one costs
    const seen = world.people.map((p) => {
      const d: V3 = [p.x - eye[0], 0, p.z - eye[2]];
      const along = dot(d, camera.f);
      return Math.hypot(d[0], d[2]) < 2 ? 0 : along > 0 && along < MID && Math.abs(dot(d, camera.r)) < along * TAN_H + 0.6 ? along : Infinity;
    });
    const people = seen.filter((along) => along < NEAR).length;
    const crowd = seen.filter((along) => along >= NEAR && along < MID).length;
    if (people > 0) broken++;
    // Three-quarter on to its front: about 45 degrees off it, never face-on or edge-on
    let quarter = 0;
    let off = 0;
    if (subject.front !== undefined) {
      const bearing = Math.atan2(eye[2] - subject.middle[2], eye[0] - subject.middle[0]);
      off = Math.abs(Math.atan2(Math.sin(bearing - subject.front), Math.cos(bearing - subject.front)));
      if (off < 0.35 || off > 1.15) broken++;
      quarter = -Math.abs(off - 0.78) * 6;
    }
    // The sun from the side or behind the eye, never in front of it
    const facing = dot(normal([camera.f[0], 0, camera.f[2]]), sun);
    if (facing > 0.5) broken++;
    const size = Math.max((extent.x1 - extent.x0) / 2, (extent.y1 - extent.y0) / 2);
    const score = quarter - Math.max(0, facing - 0.2) * 6 - Math.abs(size - fill) * 4 - outside * 10 - clutter * 10 - crowd * 0.4 + (world.bonus?.(x, stand, z) ?? 0);
    const target: V3 = [eye[0] + camera.f[0] * 20, eye[1] + camera.f[1] * 20, eye[2] + camera.f[2] * 20];
    const near = Math.min(...subject.outline.map((p) => dot([p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]], camera.f)));
    ranked.push({ eye, target, score, near, why: { broken, outside, standing, clutter, people, crowd, off, facing, fill: size } });
  }
  return ranked.sort((a, b) => a.why.broken! - b.why.broken! || b.score - a.score);
}

/** The share of the frame `points` take from `eye` looking at `target`, or undefined if one leaves the frame. */
export function spread(eye: V3, target: V3, points: V3[]) {
  const extent = extentOf(cameraOf(eye, [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]), points);
  if (!extent || extent.x0 < -MARGIN || extent.x1 > MARGIN || extent.y0 < -MARGIN || extent.y1 > MARGIN) return undefined;
  return Math.max((extent.x1 - extent.x0) / 2, (extent.y1 - extent.y0) / 2);
}
