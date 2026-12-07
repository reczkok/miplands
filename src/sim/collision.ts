export type Occupied = (x: number, y: number, z: number) => boolean;

/** Hit cell and the normal facing the ray origin */
export interface Target {
  x: number;
  y: number;
  z: number;
  nx: number;
  ny: number;
  nz: number;
}

/**
 * Position lies between the feet. Bounds are half-open on all axes, so touching a face
 * leaves the cell beyond it clear. A downward sweep stores the floor cell in cell
 */
export interface Body {
  position: number[];
  radius: number;
  height: number;
  cell: number[];
}

/** Yaw zero faces -z. Positive yaw turns left */
export function facing(yaw: number, pitch: number, out: [number, number, number] = [0, 0, 0]) {
  const level = Math.cos(pitch);
  out[0] = -Math.sin(yaw) * level;
  out[1] = Math.sin(pitch);
  out[2] = -Math.cos(yaw) * level;
  return out;
}

const firstAxis = (next: readonly number[]) => next.indexOf(Math.min(next[0]!, next[1]!, next[2]!));
const lastAxis = (next: readonly number[]) => {
  const [x, y, z] = next as [number, number, number];
  return x < y ? (x < z ? 0 : 2) : y < z ? 1 : 2;
};
export const rayScratch = () => ({
  cell: [0, 0, 0],
  side: [0, 0, 0],
  stride: [0, 0, 0],
  next: [0, 0, 0],
});

/** At an exact edge or corner crossing, tie determines which axis to advance first */
export function aimAlong(
  from: readonly number[],
  direction: readonly number[],
  reach: number,
  world: { solid: Occupied },
  hit: Target & { found: boolean },
  tie: 'first' | 'last' = 'first',
  { cell, side, stride, next } = rayScratch(),
) {
  const axisOf = tie === 'first' ? firstAxis : lastAxis;
  for (let axis = 0; axis < 3; axis++) {
    const at = from[axis]!;
    const along = direction[axis]!;
    const floor = Math.floor(at);
    cell[axis] = floor;
    side[axis] = along >= 0 ? 1 : -1;
    stride[axis] = Math.abs(1 / along);
    next[axis] = (side[axis] > 0 ? floor + 1 - at : at - floor) * stride[axis];
  }

  let entered = -1;
  hit.found = false;
  for (let distance = 0; distance <= reach;) {
    if (world.solid(cell[0]!, cell[1]!, cell[2]!)) {
      hit.x = cell[0]!;
      hit.y = cell[1]!;
      hit.z = cell[2]!;
      hit.nx = entered === 0 ? -side[0]! : 0;
      hit.ny = entered === 1 ? -side[1]! : 0;
      hit.nz = entered === 2 ? -side[2]! : 0;
      hit.found = true;
      return;
    }
    entered = axisOf(next);
    if (entered < 0) return;
    distance = next[entered]!;
    next[entered]! += stride[entered]!;
    cell[entered]! += side[entered]!;
  }
}

const bits = new Float64Array(1);
const word = new BigInt64Array(bits.buffer);
/** Adjacent representable double toward positive or negative infinity */
function nudge(x: number, up: boolean) {
  if (x === 0) return up ? Number.MIN_VALUE : -Number.MIN_VALUE;
  bits[0] = x;
  word[0]! += x > 0 === up ? 1n : -1n;
  return bits[0];
}
/** Largest p such that p + reach <= face after floating-point addition */
export function below(face: number, reach: number) {
  let p = face - reach;
  while (p + reach > face) p = nudge(p, false);
  while (nudge(p, true) + reach <= face) p = nudge(p, true);
  return p;
}
/** Smallest p such that p - reach >= face after floating-point subtraction */
export function above(face: number, reach: number) {
  let p = face + reach;
  while (p - reach < face) p = nudge(p, true);
  while (nudge(p, false) - reach >= face) p = nudge(p, false);
  return p;
}

const under = (body: Body, axis: number) => (axis === 1 ? 0 : body.radius);
const over = (body: Body, axis: number, height = body.height) => (axis === 1 ? height : body.radius);
export const least = (body: Body, axis: number) => Math.floor(body.position[axis]! - under(body, axis));
export const most = (body: Body, axis: number, height = body.height) => Math.ceil(body.position[axis]! + over(body, axis, height)) - 1;

export function blocked(body: Body, occupied: Occupied, height = body.height) {
  for (let x = least(body, 0); x <= most(body, 0); x++) {
    for (let y = least(body, 1); y <= most(body, 1, height); y++) {
      for (let z = least(body, 2); z <= most(body, 2); z++) if (occupied(x, y, z)) return true;
    }
  }
  return false;
}

/** Record the supporting cell when testing a slab below the feet */
function slab(body: Body, axis: number, index: number, occupied: Occupied) {
  const a = axis === 0 ? 1 : 0;
  const b = axis === 2 ? 1 : 2;
  const cell = [0, 0, 0];
  cell[axis] = index;
  for (let i = least(body, a); i <= most(body, a); i++) {
    for (let j = least(body, b); j <= most(body, b); j++) {
      cell[a] = i;
      cell[b] = j;
      if (!occupied(cell[0]!, cell[1]!, cell[2]!)) continue;
      if (axis === 1 && index < body.position[1]!) body.cell.splice(0, 3, cell[0]!, cell[1]!, cell[2]!);
      return true;
    }
  }
  return false;
}

/** Test every crossed slab to prevent tunnelling, even on large steps */
export function sweep(body: Body, axis: number, distance: number, occupied: Occupied) {
  const { position } = body;
  const from = position[axis]!;
  const high = over(body, axis);
  const low = under(body, axis);
  if (distance > 0) {
    const last = Math.ceil(from + distance + high) - 1;
    for (let index = Math.ceil(from + high); index <= last; index++) {
      if (!slab(body, axis, index, occupied)) continue;
      position[axis] = Math.max(from, below(index, high));
      return true;
    }
  } else if (distance < 0) {
    const last = Math.floor(from + distance - low);
    for (let index = Math.floor(from - low) - 1; index >= last; index--) {
      if (!slab(body, axis, index, occupied)) continue;
      position[axis] = Math.min(from, above(index + 1, low));
      return true;
    }
  }
  position[axis] = from + distance;
  return false;
}

function hopped(body: Body, hop: number, occupied: Occupied) {
  const from = body.position[1]!;
  for (let up = 1; up <= hop; up++) {
    body.position[1] = Math.floor(from) + up;
    if (!blocked(body, occupied)) return true;
  }
  body.position[1] = from;
  return false;
}

/** Sweep each axis in order. A set result bit means movement stopped on that axis */
export function travel(body: Body, move: readonly number[], occupied: Occupied, hop = 0) {
  const { position } = body;
  let stopped = 0;
  for (let axis = 0; axis < 3; axis++) {
    const from = position[axis]!;
    if (!sweep(body, axis, move[axis]!, occupied)) continue;
    if (axis !== 1 && hop > 0) {
      const stop = position[axis]!;
      position[axis] = from + move[axis]!;
      if (hopped(body, hop, occupied)) continue;
      position[axis] = stop;
    }
    stopped |= 1 << axis;
  }
  return stopped;
}
