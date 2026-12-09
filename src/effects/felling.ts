import { FELLED, INNER } from '../render/faces.ts';
import { glassy, Kind, leafy, woody } from '../world/cells.ts';
import { GROVE } from '../world/land.ts';
import type { LandTree } from '../world/trees.ts';

/**
 * How a felled tree's cells and thin wood become the boxes of one rigid body, each box keeping
 * what the volume's mesher or the world's twigs gave the cells where it stood: which faces show,
 * how deep in the crown a leaf face lies, the cells under and over it and the trunk it turns out
 * from, and the shade of a wood face's corners. The volume's rules are `mesher.ts`'s `listVolume`
 * and `crownOf`, read against the world as it stood before the cut.
 */

/** Floats a box takes on the GPU: `center`, `size`, `origin` and four words of `info` */
export const BOX = 16;
/** Bit places in a box's `info.x`: `FELLED`'s, and whether thin wood stands at any distance */
export const INFO = { ...FELLED, carries: 10 } as const;
/**
 * Where the trunk reaches under this share of the tree's height, as an oak's forks into boughs,
 * points this far apart along the line through its wood hold it up as its stem would
 */
const HOLDS = { trunk: 0.5, step: 1.5 } as const;
/**
 * The crown crushes from where it meets the ground first, along its fall and low, to its far top:
 * the share of a leaf's place in that wave, and how much the 2-cell clump it is in shifts it
 */
const CRUSH = { along: 0.7, up: 0.5, clumped: 0.25 } as const;
/** Leaf cells a crown's place counts under and over; a face shows through `INNER` leaves at most */
const PLACE = 7;

type Cell = readonly [x: number, y: number, z: number, kind: number];
type Point = readonly [x: number, y: number, z: number];

/** A side branch that snaps where it meets the ground as the tree sweeps down, rather than holding it up */
export interface Branch {
  /** Its box among the plan's rows */
  readonly boxIndex: number;
  readonly kind: number;
  /** Its middle from the pivot */
  readonly center: Point;
  /** Its two ends and middle along its length, from the pivot */
  readonly probes: readonly Point[];
}

/** What the world holds where a tree is cut, before the cut */
export interface Standing {
  get(x: number, y: number, z: number): number;
  /** The trunk of grove square `sx, sz`, and whether a recipe tree stands on it, if known */
  groveAt(sx: number, sz: number): { readonly trunk: readonly [number, number]; readonly recipe: boolean } | undefined;
}

export interface Plan {
  readonly tree: LandTree;
  /** Box rows, `BOX` floats each; `info` is read through a `Uint32Array` of the same buffer */
  readonly rows: Float32Array;
  readonly count: number;
  /** The hinge it turns about in world cells, at the edge of its lowest wood on the side it falls to */
  readonly pivot: readonly [number, number, number];
  /** The middle of the trunk at its lowest wood */
  readonly hinge: readonly [number, number, number];
  /** The way it falls along the ground, a unit */
  readonly away: readonly [number, number];
  /** Cells from its lowest wood to its top */
  readonly height: number;
  /** 0 for a sapling to 1 for a giant */
  readonly size: number;
  /** The kind of its wood at the cut */
  readonly wood: number;
  /** Its outer leaves, points from the pivot, their kinds, and when each breaks loose as the crown crushes, in that order */
  readonly leaves: { readonly at: Float32Array; readonly kinds: Uint8Array; readonly keys: Float32Array };
  /** Its wood, points from the pivot, kinds, when each breaks off, tip first, and the side branch each is, or -1 */
  readonly woods: { readonly at: Float32Array; readonly kinds: Uint8Array; readonly keys: Float32Array; readonly branches: Int32Array };
  /** Points from the pivot that meet the ground first: leaves, and the trunk's wood that holds it up */
  readonly reach: { readonly leaves: Float32Array; readonly wood: Float32Array };
  /** Its thin side branches, which snap on the ground */
  readonly branches: readonly Branch[];
}

const STEPS = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
] as const;
const UNITS = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
] as const;
/** As `pack.ts`'s `sidesOf`: the two axes along a face looking in `direction` */
const sidesOf = (direction: number) => {
  const [axis, against] = [direction >>> 1, direction & 1];
  return [UNITS[(axis + 1 + against) % 3]!, UNITS[(axis + 2 - against) % 3]!] as const;
};
const cornerShade = (a: boolean, b: boolean, diagonal: boolean) => (a && b ? 0 : 3 - +a - +b - +diagonal);

const keyOf = (x: number, y: number, z: number) => `${x},${y},${z}`;
/** A fixed 0 to 1 for a 2-cell clump of the crown */
const clumpOf = (x: number, y: number, z: number) => {
  let h = Math.imul(Math.floor(x / 2), 0x27d4eb2d) ^ Math.imul(Math.floor(y / 2), 0x165667b1) ^ Math.imul(Math.floor(z / 2), 0x9e3779b1);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 2 ** 32;
};

/** Up to `most` of `points`, three floats each, spread evenly through them */
function spread(points: number[], most: number) {
  const count = points.length / 3;
  if (count <= most) return Float32Array.from(points);
  const kept = new Float32Array(most * 3);
  for (let n = 0; n < most; n++) {
    const from = Math.floor((n * count) / most) * 3;
    kept.set(points.slice(from, from + 3), n * 3);
  }
  return kept;
}

/** The boxes of `tree` cut at `cy`, its `cells` over the cut as the world holds them, falling along `away` */
export function planOf(
  tree: LandTree,
  cy: number,
  cells: readonly Cell[],
  away: readonly [number, number],
  world: Standing,
): Plan | undefined {
  const { get } = world;
  const mine = new Map<string, number>();
  for (const [x, y, z, kind] of cells) mine.set(keyOf(x, y, z), kind);
  const twigs = (tree.twigs ?? []).filter((twig) => twig.high[1] > cy);
  if (mine.size === 0 && twigs.length === 0) return undefined;

  // Its lowest wood, over the cut, or higher where a blast took the trunk's foot
  let lowest = Infinity;
  for (const [, y, , kind] of cells) if (!leafy(kind)) lowest = Math.min(lowest, y);
  for (const twig of twigs) if (twig.stem && !leafy(twig.kind)) lowest = Math.min(lowest, Math.max(twig.low[1], cy));
  if (lowest === Infinity) lowest = cy;
  // The trunk's middle there, and the hinge at its edge on the side it falls to
  let [sx, sz, footing, top] = [0, 0, 0, lowest + 1];
  for (const [x, y, z, kind] of cells) {
    top = Math.max(top, y + 1);
    if (y !== lowest || leafy(kind)) continue;
    [sx, sz] = [sx + x + 0.5, sz + z + 0.5];
    footing++;
  }
  for (const twig of twigs) top = Math.max(top, twig.high[1]);
  const [cx, cz] = footing > 0 ? [sx / footing, sz / footing] : [tree.trunk[0] + 0.5, tree.trunk[1] + 0.5];
  let edge = 0.5;
  for (const [x, y, z, kind] of cells)
    if (y === lowest && !leafy(kind)) edge = Math.max(edge, (x + 0.5 - cx) * away[0] + (z + 0.5 - cz) * away[1] + 0.5);
  const pivot = [cx + away[0] * edge, lowest, cz + away[1] * edge] as const;
  const height = top - lowest;
  const size = Math.min(1, Math.max(0, (height - 6) / 30));
  const wood =
    cells.find(([, y, , kind]) => y === lowest && !leafy(kind))?.[3] ?? cells.find(([, , , kind]) => !leafy(kind))?.[3] ?? Kind.wood;

  const solid = (x: number, y: number, z: number) => {
    const kind = get(x, y, z);
    return kind !== Kind.air && kind !== Kind.lamp && !glassy(kind);
  };
  const ownSolid = (x: number, y: number, z: number) => mine.has(keyOf(x, y, z));
  const ownLeaf = (x: number, y: number, z: number) => leafy(mine.get(keyOf(x, y, z)) ?? Kind.air);
  const worldLeaf = (x: number, y: number, z: number) => leafy(get(x, y, z));
  /** As the mesher: how many leaf cells deep a face looks out through, or -1 where it is hidden */
  const depthOf = (
    x: number,
    y: number,
    z: number,
    kind: number,
    direction: number,
    isSolid: (x: number, y: number, z: number) => boolean,
    isLeaf: (x: number, y: number, z: number) => boolean,
  ) => {
    const step = STEPS[direction]!;
    const [u, v] = sidesOf(direction);
    let [tx, ty, tz] = [x + step[0], y + step[1], z + step[2]];
    let depth = 0;
    for (let n = 0; n <= INNER; n++) {
      if (!isSolid(tx, ty, tz)) break;
      if (n === INNER || !isLeaf(tx, ty, tz)) return -1;
      depth++;
      const surrounded =
        isSolid(tx + u[0], ty + u[1], tz + u[2]) &&
        isSolid(tx - u[0], ty - u[1], tz - u[2]) &&
        isSolid(tx + v[0], ty + v[1], tz + v[2]) &&
        isSolid(tx - v[0], ty - v[1], tz - v[2]);
      if (!woody(kind) && !surrounded) break;
      [tx, ty, tz] = [tx + step[0], ty + step[1], tz + step[2]];
    }
    return depth;
  };
  /** A wood face's corner shade from the cells round the one in front of it, as the mesher packs it */
  const occlusionOf = (x: number, y: number, z: number, direction: number) => {
    const step = STEPS[direction]!;
    const [u, v] = sidesOf(direction);
    const [fx, fy, fz] = [x + step[0], y + step[1], z + step[2]];
    const at = (a: number, b: number) => solid(fx + u[0] * a + v[0] * b, fy + u[1] * a + v[1] * b, fz + u[2] * a + v[2] * b);
    const [lowU, highU, lowV, highV] = [at(-1, 0), at(1, 0), at(0, -1), at(0, 1)];
    return (
      cornerShade(lowU, lowV, at(-1, -1)) |
      (cornerShade(highU, lowV, at(1, -1)) << 2) |
      (cornerShade(lowU, highV, at(-1, 1)) << 4) |
      (cornerShade(highU, highV, at(1, 1)) << 6)
    );
  };
  /** As the mesher's `crownOf` and `leafTrunk`: the trunk a leaf cell's faces turn out from, and whether it is a recipe tree's */
  const trunkOf = (x: number, z: number, kind: number) => {
    const [mx, mz] = [x + 0.5, z + 0.5];
    const [bx, bz] = [Math.floor(mx / GROVE - 0.5), Math.floor(mz / GROVE - 0.5)];
    const around = [0, 1, 2, 3].map((n) => world.groveAt(bx + (n & 1), bz + (n >>> 1)));
    const pointOf = (n: number) => {
      const found = around[n];
      return found ? ([found.trunk[0] + 0.5, found.trunk[1] + 0.5] as const) : undefined;
    };
    const far = (n: number) => {
      const point = pointOf(n);
      return point ? Math.hypot(point[0] - mx, point[1] - mz) : Infinity;
    };
    let grove = 0;
    for (let n = 1; n < 4; n++) if (far(n) < far(grove)) grove = n;
    let [chosen, grown] = [grove, false];
    if (kind === Kind.leaf || kind === Kind.rust) {
      let oak = 1e9;
      for (let k = 0; k < 4; k++) {
        const n = (grove + k) % 4;
        if (far(n) >= oak || !around[n]?.recipe) continue;
        [oak, chosen, grown] = [far(n), n, true];
        if (k === 0) break;
      }
    }
    return { trunk: pointOf(chosen) ?? ([tree.trunk[0] + 0.5, tree.trunk[1] + 0.5] as const), grown };
  };

  const rows: number[] = [];
  const words: number[] = [];
  const leafPoints: number[] = [];
  const leafKinds: number[] = [];
  const woodPoints: number[] = [];
  const woodKinds: number[] = [];
  const woodFar: number[] = [];
  const woodBranch: number[] = [];
  const branches: Branch[] = [];
  const reachLeaves: number[] = [];
  const reachWood: number[] = [];
  /** Each leaf row's place in the crushing wave and its clump, and which outer leaf it is, or -1 */
  const leafRows: { row: number; wave: number; clump: number; outer: number }[] = [];
  const crushOf = (lx: number, ly: number, lz: number) => (lx * away[0] + lz * away[1]) * CRUSH.along - ly * CRUSH.up;

  for (const [x, y, z, kind] of cells) {
    const leaf = leafy(kind);
    let shown = 0;
    let [shades, depths, outer] = [0, 0, false];
    for (let direction = 0; direction < 6; direction++) {
      let depth = depthOf(x, y, z, kind, direction, solid, worldLeaf);
      // A face the world hid only behind cells the tree leaves behind shows once it moves
      if (depth < 0) depth = depthOf(x, y, z, kind, direction, ownSolid, ownLeaf);
      if (depth < 0) continue;
      shown |= 1 << direction;
      depths |= depth << (direction * 2);
      if (depth === 0) outer = true;
      if (!leaf) shades += occlusionOf(x, y, z, direction) * 2 ** (direction * 8);
    }
    if (shown === 0) continue;
    const [ox, oy, oz] = [x + 0.5, y + 0.5, z + 0.5];
    const [lx, ly, lz] = [ox - pivot[0], oy - pivot[1], oz - pivot[2]];
    let info = kind << INFO.kind;
    let crown = 0;
    let trunk: readonly [number, number] = [0, 0];
    if (leaf) {
      let [under, over] = [0, 0];
      for (let n = 1; n <= PLACE; n++) {
        if (leafy(get(x, y - n, z))) under = n;
        if (leafy(get(x, y + n, z))) over = n;
      }
      crown = under | (over << 3);
      const found = trunkOf(x, z, kind);
      trunk = found.trunk;
      if (found.grown) info |= 1 << INFO.grown;
      leafRows.push({ row: rows.length / 12, wave: crushOf(lx, ly, lz), clump: clumpOf(x, y, z), outer: outer ? leafKinds.length : -1 });
      if (outer) {
        leafPoints.push(lx, ly, lz);
        leafKinds.push(kind);
      }
    } else {
      woodPoints.push(lx, ly, lz);
      woodKinds.push(kind);
      woodFar.push(Math.hypot(lx, ly, lz));
      woodBranch.push(-1);
    }
    rows.push(lx, ly, lz, 0, 1, 1, 1, trunk[0], ox, oy, oz, trunk[1]);
    // Wood: the corner shades of faces 0 to 3, then 4 and 5. Leaves: their place, and their faces' depths
    const low = leaf ? crown : shades % 2 ** 32;
    const high = leaf ? depths << 16 : Math.floor(shades / 2 ** 32);
    words.push(info, shown, low, high);
  }
  for (const twig of twigs) {
    const low = [twig.low[0], Math.max(twig.low[1], cy), twig.low[2]];
    const middle = [0, 1, 2].map((k) => (low[k]! + twig.high[k]!) * 0.5);
    const sizes = [0, 1, 2].map((k) => twig.high[k]! - low[k]!);
    const [lx, ly, lz] = [middle[0]! - pivot[0], middle[1]! - pivot[1], middle[2]! - pivot[2]];
    let info = (twig.kind << INFO.kind) | (1 << INFO.thin);
    if (twig.carries) info |= 1 << INFO.carries;
    const boxIndex = rows.length / 12;
    if (leafy(twig.kind)) {
      const clump = clumpOf(Math.floor(middle[0]!), Math.floor(middle[1]!), Math.floor(middle[2]!));
      leafRows.push({ row: boxIndex, wave: crushOf(lx, ly, lz), clump, outer: -1 });
    }
    rows.push(lx, ly, lz, 0, sizes[0]!, sizes[1]!, sizes[2]!, 0, middle[0]!, middle[1]!, middle[2]!, 0);
    words.push(info, 0x3f, 0, 0);
    if (leafy(twig.kind)) continue;
    woodPoints.push(lx, ly, lz);
    woodKinds.push(twig.kind);
    woodFar.push(Math.hypot(lx, ly, lz));
    // Both ends of a branch, where it reaches furthest, and its middle
    const long = sizes.indexOf(Math.max(...sizes));
    const probes = [-0.5, 0, 0.5].map((end) => {
      const point = [lx, ly, lz];
      point[long] = point[long]! + sizes[long]! * end;
      return [point[0]!, point[1]!, point[2]!] as const;
    });
    // Only the stem holds the tree up; a side branch snaps where it meets the ground
    if (!twig.stem) {
      woodBranch.push(branches.length);
      branches.push({ boxIndex, kind: twig.kind, center: [lx, ly, lz], probes });
      continue;
    }
    woodBranch.push(-1);
    for (const point of [probes[0]!, probes[2]!]) if (Math.hypot(...point) > 2.5) reachWood.push(...point);
  }
  const count = rows.length / 12;
  if (count === 0) return undefined;

  // Wood breaks off tip first, the furthest from the hinge
  const farthest = Math.max(1, ...woodFar);
  const order = woodFar.map((_, n) => n).sort((a, b) => woodFar[b]! - woodFar[a]!);
  const keyOfFar = (far: number) => 0.02 + 0.96 * (1 - far / farthest);
  const packed = new Float32Array(count * BOX);
  const info = new Uint32Array(packed.buffer);
  let woodRow = 0;
  for (let n = 0; n < count; n++) {
    packed.set(rows.slice(n * 12, n * 12 + 12), n * BOX);
    info.set(words.slice(n * 4, n * 4 + 4), n * BOX + 12);
    const kind = (words[n * 4]! >>> INFO.kind) & 0x1f;
    if (leafy(kind)) continue;
    packed[n * BOX + 3] = keyOfFar(woodFar[woodRow++]!);
  }
  // Leaves break loose as the crushing wave reaches them, from where the crown meets the ground first, in clumps
  let [first, last] = [Infinity, -Infinity];
  for (const { wave } of leafRows) [first, last] = [Math.min(first, wave), Math.max(last, wave)];
  const leafKeys = new Float32Array(leafKinds.length);
  for (const { row, wave, clump, outer } of leafRows) {
    const share = last > first ? (last - wave) / (last - first) : 0.5;
    const key = 0.02 + 0.96 * ((1 - CRUSH.clumped) * share + CRUSH.clumped * clump);
    packed[row * BOX + 3] = key;
    if (outer >= 0) leafKeys[outer] = key;
  }
  const leafOrder = Array.from(leafKeys, (_, n) => n).sort((a, b) => leafKeys[a]! - leafKeys[b]!);
  for (let n = 0; n < woodFar.length; n++) {
    if (woodBranch[n]! < 0 && Math.hypot(woodPoints[n * 3]!, woodPoints[n * 3 + 1]!, woodPoints[n * 3 + 2]!) > 2.5)
      reachWood.push(woodPoints[n * 3]!, woodPoints[n * 3 + 1]!, woodPoints[n * 3 + 2]!);
  }
  let trunkFar = 0;
  for (let n = 0; n < reachWood.length; n += 3)
    trunkFar = Math.max(trunkFar, Math.hypot(reachWood[n]!, reachWood[n + 1]!, reachWood[n + 2]!));
  // A short trunk lies along the line from its hinge through its wood's middle, so the tree lies flat rather than propped on a bough
  if (trunkFar < height * HOLDS.trunk && woodFar.length > 0) {
    const base = [cx - pivot[0], 0, cz - pivot[2]] as const;
    const fromBase = (n: number) => [0, 1, 2].map((k) => woodPoints[n * 3 + k]! - base[k]);
    const middle = [0, 0, 0];
    for (let n = 0; n < woodFar.length; n++) fromBase(n).forEach((v, k) => (middle[k]! += v / woodFar.length));
    const long = Math.hypot(...middle);
    const along = long > 0.5 ? middle.map((v) => v / long) : [0, 1, 0];
    let out = 0;
    for (let n = 0; n < woodFar.length; n++)
      out = Math.max(
        out,
        fromBase(n).reduce((sum, v, k) => sum + v * along[k]!, 0),
      );
    for (let t = Math.max(3, trunkFar); t <= out; t += HOLDS.step) reachWood.push(...base.map((v, k) => v + along[k]! * t));
  }
  for (let n = 0; n < leafPoints.length; n += 3) reachLeaves.push(leafPoints[n]!, leafPoints[n + 1]!, leafPoints[n + 2]!);

  return {
    tree,
    rows: packed,
    count,
    pivot,
    hinge: [cx, lowest, cz],
    away,
    height,
    size,
    wood,
    leaves: {
      at: Float32Array.from(leafOrder.flatMap((n) => [leafPoints[n * 3]!, leafPoints[n * 3 + 1]!, leafPoints[n * 3 + 2]!])),
      kinds: Uint8Array.from(leafOrder, (n) => leafKinds[n]!),
      keys: Float32Array.from(leafOrder, (n) => leafKeys[n]!),
    },
    woods: {
      at: Float32Array.from(order.flatMap((n) => [woodPoints[n * 3]!, woodPoints[n * 3 + 1]!, woodPoints[n * 3 + 2]!])),
      kinds: Uint8Array.from(order, (n) => woodKinds[n]!),
      keys: Float32Array.from(order, (n) => keyOfFar(woodFar[n]!)),
      branches: Int32Array.from(order, (n) => woodBranch[n]!),
    },
    reach: { leaves: spread(reachLeaves, 96), wood: spread(reachWood, 72) },
    branches,
  };
}
